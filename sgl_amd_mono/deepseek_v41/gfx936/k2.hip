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
constexpr int Stages = 15;

struct alignas(256) Scratch {
    float mla_max[Rows * sparse::Heads * sparse::MaxSplits];
    float mla_sum[Rows * sparse::Heads * sparse::MaxSplits];
    float mla_value[Rows * sparse::Heads * sparse::MaxSplits * sparse::Dim];
    bf16 mla[Rows * sparse::Heads * sparse::Dim], rotated[Rows * sparse::Heads * sparse::Dim];
    bf16 latent[Rows * dense::Latent];
    int8_t latent_q[Rows * dense::Latent];
    float latent_scale[Rows];
    bf16 attn[Rows * Hidden], mix[Rows * Hidden];
    // The same-input shadow passes this row buffer to DTK's fused gate.
    alignas(16) bf16 ffn[Rows * Hidden];
    bf16 shared[Rows * Hidden];
    float hc_stats[Rows * (hc::Copies * Hidden / 512) * (hc::Mix + 1)];
    float scores[Rows * ep::Experts], routes[Rows * ep::TopK];
    int counts[expert::LocalExperts], active_count, tile_count;
    int active_rows[Slots], tile_rows[TileSlots], return_rows[Slots];
    int8_t dispatched[Slots * Hidden];
    float dispatched_scale[Slots];
    bf16 activated[Slots * Inter];
    int8_t activated_q[Slots * Inter];
    float activated_scale[Slots];
    bf16 shared_activated[Rows * Inter];
    int8_t shared_input_q[Rows * Hidden], shared_activated_q[Rows * Inter];
    float shared_input_scale[Rows], shared_activated_scale[Rows];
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
};

template <bool Profile>
__global__ __launch_bounds__(Threads) void dsv41_k2(Args a) {
    auto grid = cooperative_groups::this_grid();
    unsigned activity = 0;
    auto boundary = [&](int stage, bool active) {
        if constexpr (Profile) activity |= static_cast<unsigned>(active) << stage;
        stage_barrier<Profile, Stages>(a.timeline, stage, grid);
    };
    const int tokens = a.project.tokens, block = blockIdx.x;
    const bool head = block < tokens * sparse::Heads;
    const bool row = block < tokens;
    const bool hidden = block < tokens * hc::Slices;
    begin_timeline<Profile, Stages>(a.timeline);
    ep::start_epoch(a.exchange);
    const bool split_work = sparse::split(a.read);
    boundary(0, split_work || block == 0);
    sparse::combine(a.read);
    boundary(1, head);
    dense::inverse_rope(a.project);
    boundary(2, head);
    if (tokens > 0) dense::grouped_bf16(a.project.rotated, a.project.weight_a, a.project.latent, tokens);
    boundary(3, tokens > 0);
    if (block < tokens)
        quantize(a.project.latent + block * dense::Latent, a.project.quantized + block * dense::Latent,
                 dense::Latent, a.project.scale + block, true, true);
    boundary(4, row);
    if (tokens > 0)
        dense::int8_project<dense::Latent, Hidden, 2>(
            a.project.weight_b, a.project.quantized, a.project.scale, a.project.output, tokens);
    boundary(5, tokens > 0);
    hc::attention_post(a.mhc);
    boundary(6, hidden);
    hc::partials(a.mhc);
    hc::normalize(a.mhc);
    boundary(7, block < tokens * (hc::Copies * Hidden / 512));
    hc::coefficients(a.mhc);
    ep::router_scores(a.exchange);
    ep::dispatch_input(a.exchange);
    dense::shared_input(a.shared);
    boundary(8, block < tokens * (ep::Experts / (Threads / 32)));
    ep::select(a.exchange);
    boundary(9, block < ep::MaxRows);
    ep::publish_and_wait(a.exchange, &ep::Mailbox::dispatch);
    if (tokens > 0) dense::shared_gate(a.shared);
    boundary(10, block == 0 || (tokens > 0 && block < Inter / (2 * expert::MatrixCols)));
    ep::receive(a.exchange);
    boundary(11, block < expert::LocalExperts);
    expert::make_work(a.routed);
    if (tokens > 0) dense::shared_activate(a.shared);
    boundary(12, block == 0 || row);
    expert::gate_up(a.routed);
    if (tokens > 0) dense::shared_down(a.shared);
    boundary(13,
             tokens > 0 || block * (Threads / 64) < *a.routed.tile_count * (Inter / (2 * expert::MatrixCols)));
    expert::activate(a.routed);
    grid.sync();
    expert::down(a.routed);
    __threadfence_system();
    grid.sync();
    ep::publish_and_wait(a.exchange, &ep::Mailbox::combine);
    grid.sync();
    ep::combine(a.exchange, a.shared.output);
    grid.sync();
    if (a.materialize_post) hc::expert_post(a.mhc);
    grid.sync();
    if (block == 0 && threadIdx.x == 0) {
        auto* own = ep::peer(a.exchange, a.exchange.rank);
        ep::publish(&own->consumed, ep::acquire(&own->epoch));
    }
    if constexpr (Profile) {
        if (threadIdx.x == 0) {
            const int first_wave = block * (Threads / 64);
            const bool work = block < *a.routed.active_count || first_wave < *a.routed.tile_count *
                (Hidden / (4 * expert::MatrixCols)) || hidden || block == 0;
            activity |= static_cast<unsigned>(work) << (Stages - 1);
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
    int64_t iters, bool materialize_post, const std::optional<at::Tensor>& timeline) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(0) >= 0 && q.size(0) <= Rows &&
                weights.size() == 16 && hc_in.size() == 4 && hc_out.size() == 6 &&
                rank >= 0 && rank < ep::Ranks && iters > 0, "Invalid gfx936 K2 operands");
    const int m = q.size(0);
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

    auto sw = prepare_cache(q, swa, swa_page, 584);
    auto ex = prepare_cache(q, extra, extra_page, extra_bytes);
    int splits = (sw.width + sparse::Keys - 1) / sparse::Keys + (ex.width + sparse::Keys - 1) / sparse::Keys;
    TORCH_CHECK(splits <= sparse::MaxSplits && (!m || sw.width > 0), "Unsupported K2 sparse width");
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    auto* mailbox = reinterpret_cast<ep::Mailbox*>(local.data_ptr());
    Args a{
        {bf(q), sink.data_ptr<float>(), sw, ex, float(softmax_scale), s->mla_max, s->mla_sum,
         s->mla_value, s->mla, m, splits},
        {s->mla, bf(weights[0]), {weights[1].data_ptr(), weights[2].data_ptr()},
         positions.data_ptr(), freqs.data_ptr<float>(), m, int(freqs.size(0)), 0, 0,
         positions.scalar_type() == at::kLong, s->rotated, s->latent, s->attn, s->latent_q, s->latent_scale, nullptr},
        {s->attn, bf(hc_in[0]), bf(weights[6]), bf(hc_out[0]), hc_in[1].data_ptr<float>(),
         hc_in[2].data_ptr<float>(), hc_in[3].data_ptr<float>(), weights[3].data_ptr<float>(),
         weights[4].data_ptr<float>(), weights[5].data_ptr<float>(), s->hc_stats, hc_out[2].data_ptr<float>(),
         hc_out[3].data_ptr<float>(), hc_out[4].data_ptr<float>(), bf_out(hc_out[1]), bf_out(hc_out[5]),
         s->mix, s->ffn, float(mix_eps), float(hc_eps), float(norm_eps), m, int(iters)},
        {peer_addrs.data_ptr<int64_t>(), weights[7].data_ptr(), bias ? bias->data_ptr() : nullptr, ids.data_ptr(),
         valid_count ? valid_count->data_ptr() : nullptr, hash ? hash->data_ptr<int>() : nullptr,
         s->ffn, bf_out(hc_out[0]), s->dispatched, s->dispatched_scale, s->scores, s->routes, s->counts,
         s->return_rows, int(rank), m, hash ? int(hash->size(0)) : 0, weights[7].scalar_type() == at::kFloat,
         bias && bias->scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
         valid_count && valid_count->scalar_type() == at::kLong, scale_in_topk, float(routed_scale), uint64_t(timeout)},
        {s->dispatched, s->dispatched_scale, s->counts,
         {weights[8].data_ptr(), weights[9].data_ptr()}, {weights[10].data_ptr(), weights[11].data_ptr()},
         ep::Capacity, &s->active_count, &s->tile_count, s->active_rows, s->tile_rows,
         s->activated, s->activated_scale, s->activated_q, &mailbox->output[0][0], nullptr, {}, s->return_rows},
        {s->ffn, s->shared_input_q, s->shared_input_scale,
         {weights[12].data_ptr(), weights[13].data_ptr()}, {weights[14].data_ptr(), weights[15].data_ptr()},
         s->shared_activated, s->shared, s->shared_input_q, s->shared_activated_q,
         s->shared_input_scale, s->shared_activated_scale, m},
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        materialize_post,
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
    m.def("sizes() -> (int, int, int)", &sizes);
    m.def("shadow_offsets() -> (int, int, int, int, int, int)", &shadow_offsets);
    m.def("launch(Tensor q, Tensor positions, Tensor freqs, Tensor sink, Tensor[] swa, Tensor[] extra, "
          "int swa_page, int extra_page, int extra_bytes, float softmax_scale, Tensor[] weights, "
          "Tensor[] hc_in, Tensor(a!)[] hc_out, Tensor? bias, Tensor? hash, Tensor ids, "
          "Tensor? valid_count, Tensor peer_addrs, Tensor(b!) local, Tensor(c!) scratch, int rank, "
          "int timeout, float routed_scale, bool scale_in_topk, float hc_eps, float mix_eps, "
          "float norm_eps, int iters, bool materialize_post, Tensor(d!)? timeline) -> ()");
    m.impl("launch", at::kCUDA, &launch_k2);
}
