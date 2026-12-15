// SPDX-License-Identifier: Apache-2.0
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_cooperative_groups.h>
#include <torch/library.h>

#include "attention_output.h"
#include "ep_exchange.h"
#include "hc_boundary.h"
#include "sparse_attention.h"

namespace {

using namespace dsv41_gfx936;
constexpr int Rows = dense::MaxRows, Hidden = dense::Hidden;
constexpr int Slots = expert::LocalExperts * ep::Capacity;
constexpr int Inter = dense::Inter;
constexpr int TileSlots = expert::LocalExperts * (ep::Capacity / expert::MatrixRows);
constexpr int Stages = 23;

struct alignas(256) Scratch {
    float mla_lse[Rows * sparse::Heads * sparse::MaxSplits];
    float mla_value[Rows * sparse::Heads * sparse::MaxSplits * sparse::Dim];
    bf16 mla[Rows * sparse::Heads * sparse::Dim], rotated[Rows * sparse::Heads * sparse::Dim];
    bf16 latent[Rows * dense::Latent];
    int8_t latent_q[Rows * dense::Latent];
    float latent_scale[Rows];
    bf16 attn[Rows * Hidden], mix[Rows * Hidden];
    // The same-input shadow passes this row buffer to DTK's fused gate.
    alignas(16) bf16 ffn[Rows * Hidden];
    bf16 shared[Rows * Hidden];
    float hc_stats[Rows * hc::Stats];
    float scores[Rows * ep::Experts], routes[Rows * ep::TopK];
    int counts[expert::LocalExperts], active_count, tile_count;
    int active_rows[Slots], tile_rows[TileSlots], return_rows[Slots];
    alignas(16) int8_t dispatched[Slots * Hidden];
    float dispatched_scale[Slots];
    bf16 activated[Slots * Inter];
    int8_t activated_q[Slots * Inter];
    float activated_scale[Slots];
    bf16 shared_activated[Rows * Inter];
    int8_t shared_activated_q[Rows * Inter];
    float shared_activated_scale[Rows];
};

struct Args {
    sparse::Args read;
    dense::OutputArgs project;
    hc::Args mhc;
    ep::Args exchange;
    expert::Args routed;
    dense::SharedArgs shared;
    int64_t* timeline;
    bool materialize_post;
    int source_rows;
    engram::Shard next;
};

template <bool Profile>
__global__ __launch_bounds__(Threads) void dsv41_k2(Args a) {
    auto grid = cooperative_groups::this_grid();
    __shared__ dense::Partials partials;
    __shared__ dense::OutputPartials wo_partials;
    unsigned activity = 0;
    auto boundary = [&](int stage, bool active) {
        if constexpr (Profile) activity |= static_cast<unsigned>(active) << stage;
        stage_barrier<Profile, Stages>(a.timeline, stage, grid);
    };
    // Unused stages have zero duration and require no grid synchronization.
    auto skip = [&](int first, int last) {
        if constexpr (Profile) {
            if (threadIdx.x == 0) {
                auto* marks = a.timeline + blockIdx.x * (1 + 2 * Stages) + 1;
                for (int i = 2 * first + 1; i <= 2 * last + 2; ++i) marks[i] = marks[2 * first];
            }
        }
    };
    const auto& ex = a.exchange;
    const bool parallel = ex.source >= 0, source = ex.rank == ex.source;
    // Read the sticky local result only on ranks that just waited, after
    // the grid sync. Every such read precedes the next wait by a grid sync.
    auto stopped = [&] { return ep::acquire(&ex.local->stopped) != 0; };
    const int tokens = a.project.tokens, block = blockIdx.x;
    const bool head = (tokens == 1 ? block : 2 * block) < tokens * sparse::Heads;
    const bool row = block < tokens;
    const bool hidden = block * dense::WaveSize * 2 < tokens * Hidden;
    begin_timeline<Profile, Stages>(a.timeline);
    ep::start_epoch(ex);
    const bool split_work = sparse::split(a.read);
    boundary(0, split_work || block == Blocks - 1);
    if (source && stopped()) return;
    const bool signal = block == Blocks - 1;
    // The DP source owns MLA and the KV pages. Scatter each group during
    // inverse RoPE so the other seven ranks can start WO_A immediately.
    auto rotate = [&](int h, int col, bf16 x, bf16 y) {
        constexpr int GroupHeads = dense::GroupDim / dense::HeadDim;
        bf16* dst = a.project.rotated + h * dense::HeadDim + col;
        if (parallel) {
            const int group = h % sparse::Heads / GroupHeads;
            const int local = h / sparse::Heads * GroupHeads + h % GroupHeads;
            dst = ep::peer(ex, group)->wo.rotated + local * dense::HeadDim + col;
        }
        dense::inverse_pair(a.project, h, col, x, y, dst);
    };
    if (tokens == 1) sparse::combine<64>(a.read, rotate);
    else sparse::combine<32>(a.read, rotate);
    if (parallel && tokens) __threadfence_system();
    if (!parallel || tokens) boundary(1, head);
    else skip(1, 1);

    if (parallel) {
        ep::projection_input(ex, &ep::Mailbox::wo_a_input, 2);
        boundary(2, signal);
        if (!source && stopped()) return;
        auto& origin = ep::peer(ex, ex.source)->wo;
        auto& local = ex.local->wo;
        if (a.source_rows == 1) {
            const int base = ex.rank * dense::Rank;
            dense::decode_wo_a<dense::Rank>(local.rotated, a.project.weight_a + base * dense::GroupDim,
                                            origin.latent + base);
        } else {
            dense::grouped_bf16<true>(local.rotated, a.project.weight_a, origin.latent, Rows, wo_partials, ex.rank);
        }
        __threadfence_system();
        boundary(3, block < dense::Rank / dense::Tile);
        ep::publish_and_wait(ex, &ep::Mailbox::wo_a_done, 4, true);
        boundary(4, signal);
        if (source && stopped()) return;

        // Quantize the complete latent once. Each peer reads one copy for
        // all of its output tiles instead of rereading it over the link.
        if (row)
            quantize_row<dense::Latent>(origin.latent + block * dense::Latent, origin.q + block * dense::Latent,
                                        origin.scale + block, true);
        if (tokens) {
            __threadfence_system();
            boundary(5, row);
        } else skip(5, 5);
        ep::projection_input(ex, &ep::Mailbox::wo_b_input, 6);
        boundary(6, signal);
        if (!source && stopped()) return;
        const int packs = a.source_rows * dense::Latent / sizeof(uint4);
        if (!source) {
            const int i = block * Threads + threadIdx.x;
            if (i < packs) reinterpret_cast<uint4*>(local.q)[i] = reinterpret_cast<const uint4*>(origin.q)[i];
            if (i < a.source_rows) local.scale[i] = origin.scale[i];
        }
        boundary(7, !source && block * Threads < packs);
        dense::parallel_wo_b(a.project.weight_b, local.q, local.scale, origin.attn, ex.rank, a.source_rows,
                             wo_partials, local.partial, [&] { boundary(8, true); });
        __threadfence_system();
        boundary(9, block < Blocks / 2);
        ep::publish_and_wait(ex, &ep::Mailbox::wo_b_done, 10, true);
        boundary(10, signal);
        if (source) {
            if (stopped()) return;
            // Restore the local shadow output before EP reuses the mailbox.
            const int col = block * hc::Slice + threadIdx.x % hc::Slice;
            for (int t = threadIdx.x / hc::Slice; t < tokens; t += Threads / hc::Slice)
                a.project.output[t * Hidden + col] = origin.attn[t * Hidden + col];
            __syncthreads();
        }
    } else {
        skip(2, 2);
        if (tokens == 1)
            dense::decode_wo_a(a.project.rotated, a.project.weight_a, a.project.latent);
        else if (tokens > 0)
            dense::grouped_bf16<false>(a.project.rotated, a.project.weight_a, a.project.latent, tokens, wo_partials);
        boundary(3, tokens > 0);
        skip(4, 4);
        if (row)
            quantize_row<dense::Latent>(a.project.latent + block * dense::Latent,
                                        a.project.quantized + block * dense::Latent, a.project.scale + block, true);
        boundary(5, row);
        skip(6, 7);
        if (tokens > 0)
            dense::int8_project<dense::Latent, Hidden, 2>(
                a.project.weight_b, a.project.quantized, a.project.scale, a.project.output, tokens, partials);
        // WO_B's two column tiles and the following mHC slice belong to the same CTA.
        static_assert(4 * dense::Tile == hc::Slice);
        if constexpr (Profile) activity |= static_cast<unsigned>(tokens > 0) << 8;
        stage_barrier<Profile, Stages>(a.timeline, 8, cooperative_groups::this_thread_block());
        skip(9, 10);
    }
    hc::partials(a.mhc);
    boundary(11, tokens > 0);
    hc::normalize(a.mhc);
    if (a.next.weights) engram::prepare(a.next, &ex.local->engram, tokens);
    boundary(12, row || (a.next.weights && (block * Threads < engram::Hashes * engram::MaxRows ||
                                            block * Threads < tokens * engram::Input / 4)));
    constexpr int CoeffBlock = ep::Experts / ep::RouterExpertsPerBlock;
    if (block >= CoeffBlock && block < CoeffBlock + tokens) {
        const int t = block - CoeffBlock;
        hc::sinkhorn(a.mhc, t, hc::logits(a.mhc, t));
    }
    const bool router_work = ep::router_scores(a.exchange);
    ep::dispatch_input(a.exchange, block - CoeffBlock - Rows);
    // The native FFN norm supplies the shared expert with ties-away INT8.
    // DeepEP uses ties-even. Reuse WO_B's dead activation buffer for the former.
    const int shared_row = block - CoeffBlock - 2 * Rows;
    if (shared_row >= 0 && shared_row < tokens)
        quantize_row<Hidden>(a.shared.input + shared_row * Hidden, a.project.quantized + shared_row * Hidden,
                             a.project.scale + shared_row, false);
    boundary(13, router_work || (block >= CoeffBlock && block < CoeffBlock + tokens) ||
                (block >= CoeffBlock + Rows && block < CoeffBlock + Rows + tokens) ||
                (shared_row >= 0 && shared_row < tokens));
    // The shared gate uses 72 CTAs. Six of the remaining eight select the routes.
    constexpr int GateBlocks = Inter / (2 * dense::Tile);
    static_assert(GateBlocks + ep::MaxRows <= Blocks);
    ep::select(a.exchange, block - GateBlocks);
    if (tokens > 0)
        dense::int8_project<Hidden, Inter, 1, true>(
            a.shared.gate_up, a.shared.input_q, a.shared.input_scale, a.shared.activated, tokens, partials);
    boundary(14, block < GateBlocks ? tokens > 0 : block < GateBlocks + ep::MaxRows);
    ep::publish_and_wait(ex, &ep::Mailbox::dispatch, 15);
    if (tokens > 0) dense::shared_activate(a.shared);
    boundary(15, block == Blocks - 1 || row);
    if (stopped()) return;
    ep::receive(a.exchange);
    if (a.next.weights) engram::gather<ep::Ranks, ep::Mailbox>(a.next, a.exchange.peers);
    boundary(16, block < expert::LocalExperts || a.next.weights);
    expert::make_work(a.routed);
    if (tokens > 0)
        dense::int8_project<Inter, Hidden, 2>(
            a.shared.down, a.shared.activated_q, a.shared.activated_scale, a.shared.output, tokens, partials);
    boundary(17, block == 0 || tokens > 0);
    expert::gate_up(a.routed);
    boundary(18, *a.routed.tile_count > 0);
    expert::activate(a.routed);
    boundary(19, block < *a.routed.active_count);
    expert::down(a.routed);
    __threadfence_system();
    boundary(20, *a.routed.tile_count > 0);
    ep::publish_and_wait(ex, &ep::Mailbox::combine, 21);
    boundary(21, block == Blocks - 1);
    if (stopped()) return;
    ep::combine(a.exchange, a.shared.output, a.mhc, a.materialize_post);
    if constexpr (Profile) {
        if (threadIdx.x == 0) {
            activity |= static_cast<unsigned>(hidden) << (Stages - 1);
            // Keep the hardware ID in the low half. The high half identifies
            // the CTA's assigned stages, with a flag for the trace decoder.
            a.timeline[block * (1 + 2 * Stages)] |= int64_t(activity | (1u << Stages)) << 32;
        }
    }
    end_timeline<Profile, Stages>(a.timeline);
}

const bf16* bf(const at::Tensor& t) { return static_cast<const bf16*>(t.data_ptr()); }
bf16* bf_out(const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); }

sparse::Cache prepare_cache(const at::Tensor& q, at::TensorList inputs, int page_size, int bytes) {
    if (inputs.empty()) return {};
    TORCH_CHECK(inputs.size() == 3 && (bytes == 584 || bytes == 528 || bytes == 288)
                && page_size > 0, "Invalid K2 sparse KV format");
    const auto &cache = inputs[0], &indices = inputs[1], &lengths = inputs[2];
    TORCH_CHECK(cache.dim() == 2 && indices.dim() == 2 && indices.stride(1) == 1
                && indices.size(0) >= q.size(0) && lengths.numel() >= q.size(0)
                && indices.device() == q.device() && indices.scalar_type() == at::kInt,
                "Invalid K2 sparse indices");
    TORCH_CHECK(cache.device() == q.device() && cache.element_size() == 1 && cache.is_contiguous(),
                "K2 sparse cache requires contiguous one-byte storage");
    dense::check(q, lengths, at::kInt, {lengths.numel()});
    TORCH_CHECK(cache.size(1) >= int64_t(page_size) * bytes, "K2 sparse cache page is too short");
    return {static_cast<const uint8_t*>(cache.data_ptr()), indices.data_ptr<int>(), lengths.data_ptr<int>(), cache.stride(0),
            indices.stride(0), page_size, int(cache.size(0)), int(indices.size(1)), bytes};
}

void launch_k2(
    const at::Tensor& q, const at::Tensor& positions, const at::Tensor& freqs, const at::Tensor& sink,
    at::TensorList swa, at::TensorList extra, int64_t swa_page, int64_t extra_page, int64_t extra_bytes,
    double softmax_scale, at::TensorList weights, at::TensorList hc_in, at::TensorList hc_out,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& hash,
    const at::Tensor& ids, const std::optional<at::Tensor>& valid_count, const at::Tensor& peer_addrs,
    const at::Tensor& local, const at::Tensor& scratch, int64_t rank, int64_t timeout,
    double routed_scale, bool scale_in_topk, double hc_eps, double mix_eps, double norm_eps,
    int64_t iters, bool materialize_post, const std::optional<at::Tensor>& timeline,
    const std::optional<at::Tensor>& hashes, at::IntArrayRef shard, int64_t source, int64_t source_rows) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(0) >= 0 && q.size(0) <= Rows &&
                weights.size() == 16 && hc_in.size() == 4 && hc_out.size() == 6 &&
                rank >= 0 && rank < ep::Ranks && iters > 0, "Invalid gfx936 K2 operands");
    const int m = q.size(0);
    TORCH_CHECK(source == -1 || (source >= 0 && source < ep::Ranks &&
                (source_rows == 1 || source_rows == Rows) && m == (rank == source ? source_rows : 0)),
                "Single-source K2 expects one or six rows on the source and zero on every peer");
    auto check = [&](const at::Tensor& t, at::ScalarType dt, at::IntArrayRef shape) {
        dense::check(q, t, dt, shape);
    };
    check(q, at::kBFloat16, {m, sparse::Heads, sparse::Dim});
    check(sink, at::kFloat, {sparse::Heads});
    TORCH_CHECK(positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong,
                "K2 positions must be integer");
    check(positions, positions.scalar_type(), {m});
    TORCH_CHECK(freqs.dim() == 2, "Invalid K2 RoPE table");
    check(freqs, at::kFloat, {freqs.size(0), dense::Rope});
    check(weights[0], at::kBFloat16, {dense::Groups, dense::Rank, dense::GroupDim});
    check(weights[1], at::kChar, {Hidden, dense::Latent});
    check(weights[2], at::kFloat, {Hidden});
    check(weights[3], at::kFloat, {hc::Mix, hc::Copies * Hidden});
    check(weights[4], at::kFloat, {3});
    check(weights[5], at::kFloat, {hc::Mix});
    check(weights[6], at::kBFloat16, {Hidden});
    TORCH_CHECK(weights[7].scalar_type() == at::kBFloat16 || weights[7].scalar_type() == at::kFloat,
                "Invalid K2 router dtype");
    check(weights[7], weights[7].scalar_type(), {ep::Experts, Hidden});
    check(weights[8], at::kChar, {expert::LocalExperts, 2 * Inter, Hidden / 2});
    check(weights[9], at::kFloat, {expert::LocalExperts, 2 * Inter, 1});
    check(weights[10], at::kChar, {expert::LocalExperts, Hidden, Inter / 2});
    check(weights[11], at::kFloat, {expert::LocalExperts, Hidden, 1});
    check(weights[12], at::kChar, {2 * Inter, Hidden});
    check(weights[13], at::kFloat, {2 * Inter});
    check(weights[14], at::kChar, {Hidden, Inter});
    check(weights[15], at::kFloat, {Hidden});
    check(hc_in[0], at::kBFloat16, {m, hc::Copies, Hidden});
    check(hc_in[1], at::kFloat, {m, hc::Copies});
    check(hc_in[2], at::kFloat, {m, hc::Copies});
    check(hc_in[3], at::kFloat, {m, hc::Copies, hc::Copies});
    check(hc_out[0], at::kBFloat16, {m, Hidden});
    check(hc_out[1], at::kBFloat16, {m, hc::Copies, Hidden});
    check(hc_out[2], at::kFloat, {m, hc::Copies});
    check(hc_out[3], at::kFloat, {m, hc::Copies});
    check(hc_out[4], at::kFloat, {m, hc::Copies, hc::Copies});
    check(hc_out[5], at::kBFloat16, {m, hc::Copies, Hidden});
    TORCH_CHECK(bool(bias) != bool(hash), "K2 requires a router bias or a token-to-expert lookup");
    if (bias) {
        TORCH_CHECK(bias->scalar_type() == at::kBFloat16 || bias->scalar_type() == at::kFloat,
                    "Invalid K2 router bias dtype");
        check(*bias, bias->scalar_type(), {ep::Experts});
    }
    if (hash) {
        TORCH_CHECK(hash->dim() == 2, "Invalid K2 token-to-expert lookup");
        check(*hash, at::kInt, {hash->size(0), ep::TopK});
    }
    TORCH_CHECK(ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong, "Invalid K2 token IDs");
    check(ids, ids.scalar_type(), {m});
    if (valid_count) {
        TORCH_CHECK(valid_count->numel() == 1 &&
                    (valid_count->scalar_type() == at::kInt || valid_count->scalar_type() == at::kLong),
                    "Invalid K2 valid row counter");
        check(*valid_count, valid_count->scalar_type(), valid_count->sizes());
    }
    check(peer_addrs, at::kLong, {ep::Ranks});
    check(local, at::kByte, {sizeof(ep::Mailbox)});
    check(scratch, at::kByte, {sizeof(Scratch)});
    if (timeline) check(*timeline, at::kLong, {Blocks, 1 + 2 * Stages});

    engram::Shard next{};
    if (hashes) {
        TORCH_CHECK(shard.size() == 4 && shard[0] && shard[1] && shard[2] >= 0 && shard[3] > 0 &&
                    shard[2] + shard[3] <= INT32_MAX && hashes->device() == q.device() &&
                    hashes->dim() == 2 && hashes->size(0) == m && hashes->size(1) == engram::Hashes &&
                    hashes->stride(1) == 1 && hashes->stride(0) <= INT32_MAX, "Invalid K2 Engram lookup");
        next = {hashes->data_ptr<int64_t>(), reinterpret_cast<const uint8_t*>(shard[0]),
                reinterpret_cast<const uint8_t*>(shard[1]), int(shard[2]), int(shard[3]), int(hashes->stride(0))};
    }
    auto sw = prepare_cache(q, swa, swa_page, 584);
    auto ex = prepare_cache(q, extra, extra_page, extra_bytes);
    int splits = (sw.width + sparse::Keys - 1) / sparse::Keys + (ex.width + sparse::Keys - 1) / sparse::Keys;
    TORCH_CHECK(splits <= sparse::MaxSplits && (!m || sw.width > 0), "Unsupported K2 sparse width");
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    auto* mailbox = reinterpret_cast<ep::Mailbox*>(local.data_ptr());
    Args a{
        {bf(q), sink.data_ptr<float>(), sw, ex, float(softmax_scale), s->mla_lse,
         s->mla_value, s->mla, m, splits},
        {bf(weights[0]), {weights[1].data_ptr(), weights[2].data_ptr()},
         positions.data_ptr(), freqs.data_ptr<float>(), m, int(freqs.size(0)),
         positions.scalar_type() == at::kLong, s->rotated, s->latent, s->attn, s->latent_q, s->latent_scale},
        {s->attn, bf(hc_in[0]), bf(weights[6]), hc_in[1].data_ptr<float>(),
         hc_in[2].data_ptr<float>(), hc_in[3].data_ptr<float>(), weights[3].data_ptr<float>(),
         weights[4].data_ptr<float>(), weights[5].data_ptr<float>(), s->hc_stats, hc_out[2].data_ptr<float>(),
         hc_out[3].data_ptr<float>(), hc_out[4].data_ptr<float>(), bf_out(hc_out[1]), bf_out(hc_out[5]),
         s->mix, s->ffn, float(mix_eps), float(hc_eps), float(norm_eps), m, int(iters)},
        {peer_addrs.data_ptr<int64_t>(), mailbox, weights[7].data_ptr(), bias ? bias->data_ptr() : nullptr, ids.data_ptr(),
         valid_count ? valid_count->data_ptr() : nullptr, hash ? hash->data_ptr<int>() : nullptr,
         s->ffn, bf_out(hc_out[0]), s->dispatched, s->dispatched_scale, s->scores, s->routes, s->counts,
         s->return_rows, int(rank), int(source), m, hash ? int(hash->size(0)) : 0, weights[7].scalar_type() == at::kFloat,
         bias && bias->scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
         valid_count && valid_count->scalar_type() == at::kLong, scale_in_topk, float(routed_scale), uint64_t(timeout)},
        {s->dispatched, s->dispatched_scale, s->counts,
         {weights[8].data_ptr(), weights[9].data_ptr()}, {weights[10].data_ptr(), weights[11].data_ptr()},
         ep::Capacity, &s->active_count, &s->tile_count, s->active_rows, s->tile_rows,
         s->activated, s->activated_scale, s->activated_q, &mailbox->output[0][0], s->return_rows},
        {s->ffn, s->latent_q, s->latent_scale,
         {weights[12].data_ptr(), weights[13].data_ptr()}, {weights[14].data_ptr(), weights[15].data_ptr()},
         s->shared_activated, s->shared, s->shared_activated_q, s->shared_activated_scale, m},
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        materialize_post, int(source_rows), next,
    };
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(q.get_device()).stream();
    void* params[] = {&a};
    C10_HIP_CHECK(launch_cooperative(
        reinterpret_cast<const void*>(timeline ? dsv41_k2<true> : dsv41_k2<false>), params, stream));
}

std::tuple<int64_t, int64_t, int64_t> sizes() {
    return {sizeof(ep::Mailbox), sizeof(Scratch), wall_clock_khz()};
}

std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t> shadow_offsets() {
    return {offsetof(Scratch, mla), offsetof(Scratch, attn), offsetof(Scratch, ffn), offsetof(Scratch, shared),
            offsetof(Scratch, routes), offsetof(ep::Mailbox, ids)};
}

}  // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("fault_offset() -> int", []() -> int64_t { return offsetof(ep::Mailbox, fault); });
    m.def("engram_offset() -> int", []() -> int64_t {
        return offsetof(ep::Mailbox, engram) + offsetof(engram::Exchange, values);
    });
    m.def("sizes() -> (int, int, int)", &sizes);
    m.def("shadow_offsets() -> (int, int, int, int, int, int)", &shadow_offsets);
    m.def("launch(Tensor q, Tensor positions, Tensor freqs, Tensor sink, Tensor[] swa, Tensor[] extra, "
          "int swa_page, int extra_page, int extra_bytes, float softmax_scale, Tensor[] weights, "
          "Tensor[] hc_in, Tensor(a!)[] hc_out, Tensor? bias, Tensor? hash, Tensor ids, "
          "Tensor? valid_count, Tensor peer_addrs, Tensor(b!) local, Tensor(c!) scratch, int rank, "
          "int timeout, float routed_scale, bool scale_in_topk, float hc_eps, float mix_eps, "
          "float norm_eps, int iters, bool materialize_post, Tensor(d!)? timeline, "
          "Tensor? hashes=None, int[] shard=[], int source=-1, int source_rows=6) -> ()");
    m.impl("launch", at::kCUDA, &launch_k2);
}
