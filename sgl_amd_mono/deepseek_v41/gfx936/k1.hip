// SPDX-License-Identifier: Apache-2.0
// The full target front on gfx936. One resident CTA per CU, six DSpark rows.
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <chrono>
#include <hip/hip_cooperative_groups.h>
#include <torch/library.h>

#include "engram.h"
#include "front_tiles.h"
#include "low_ratio.h"
#include "ep_exchange.h"

namespace {

using namespace dsv41_gfx936;
constexpr int MaxTokens = front::DSparkRows, H = front::Hidden, Q = front::QRank;
constexpr int RadixStart = 11, Stages = RadixStart + 4 + 1;

struct alignas(256) Scratch {
    float stats[MaxTokens * hc::Stats];
    bf16 mix[MaxTokens * H];
    int8_t xq[MaxTokens * engram::Input], qr_q[MaxTokens * Q];
    float x_scale[MaxTokens], qr_scale[MaxTokens];
    union {
        bf16 kv[MaxTokens * engram::Output];
        low::Scratch indexer;
    };
};

struct Args {
    front::Args front;
    hc::Args hc;
    low::Args low;
    const bf16* embeddings;
    Projection wkv;
    engram::Gate gate;
    bf16* aux;
    int aux_stride;
    const int64_t* peers;
    int rank;
};

template <bool Profile, int M, bool Graph, bool EngramWkv = false>
__device__ __forceinline__ void run_k1(const Args& a, ep::Grid grid) {
    const int b = blockIdx.x;
    const auto& f = a.front;
    const auto& l = a.low;
    auto gate = a.gate;
    ep::Mailbox* mailbox = nullptr;
    if constexpr (EngramWkv) {
        mailbox = reinterpret_cast<ep::Mailbox*>(a.peers[a.rank]);
        gate.kv = mailbox->engram_kv;
    }
    unsigned active = 0;
    auto finish = [&](int stage, bool worked, bool synchronize = true) {
        if constexpr (Profile) active |= unsigned(worked) << stage;
        if constexpr (Graph) {
            if constexpr (Profile) {
                if (synchronize || worked) __syncthreads();
                if (threadIdx.x == 0) {
                    auto* row = f.timeline + b * (1 + 2 * Stages);
                    row[2 + stage * 2] = wall_clock64();
                }
            }
            if (mailbox && stage == 1 && b == Blocks - 1 && threadIdx.x < ep::Ranks && threadIdx.x != a.rank) {
                ep::Args exchange{};
                exchange.local = mailbox;
                exchange.peers = a.peers;
                exchange.rank = a.rank;
                exchange.timeout = grid.timeout;
                const int peer = threadIdx.x;
                ep::wait(exchange, &ep::peer(exchange, peer)->engram_wkv_ready,
                         ep::acquire(&mailbox->epoch), peer, ep::EngramWkvWait);
            }
            const bool ok = !synchronize || grid.sync(a.peers, a.rank, 30);
            if constexpr (Profile) {
                if (threadIdx.x == 0) {
                    auto* row = f.timeline + b * (1 + 2 * Stages);
                    row[3 + stage * 2] = synchronize ? wall_clock64() : row[2 + stage * 2];
                }
            }
            return ok;
        }
        if (synchronize) stage_barrier<Profile, Stages>(f.timeline, stage, cooperative_groups::this_grid());
        else if constexpr (Profile) {
            if (worked) __syncthreads();
            if (threadIdx.x == 0) {
                auto* row = f.timeline + b * (1 + 2 * Stages);
                row[2 + stage * 2] = row[3 + stage * 2] = wall_clock64();
            }
        }
        return true;
    };

    begin_timeline<Profile, Stages>(f.timeline);
    const bool local_projection = a.embeddings && !EngramWkv;
    if (local_projection && b < M)
        quantize_row<engram::Input>(a.embeddings + b * engram::Input, f.input_scratch + b * engram::Input,
                                    f.input_scale_scratch + b, false);
    if (!finish(0, local_projection && b < M, local_projection)) return;
    if (local_projection) {
        constexpr int Tiles = engram::Output / (dense::Waves * front::MatrixColumns);
        static_assert(Tiles * dense::Waves * front::MatrixColumns == engram::Output);
        const int c = (b * Threads + threadIdx.x) / front::WaveSize * Tiles * front::MatrixColumns;
        front::project_verify_tiles<engram::Input, Tiles, false, M>(
            a.wkv, c, f.input_q, f.input_scale, gate.kv + c, engram::Output,
            threadIdx.x % front::WaveSize, f.scale_product_first, f.swa);
    }
    if (!finish(1, local_projection, a.embeddings)) return;
    if (mailbox && ep::acquire(&mailbox->stopped)) return;
    if (a.embeddings) engram::gate(gate, M);
    if (!finish(2, a.embeddings && b < M * hc::Copies, a.embeddings)) return;

    hc::partials(a.hc, a.aux, a.aux_stride);
    if (!finish(3, true)) return;
    hc::normalize(a.hc, f.input_scratch, f.input_scale_scratch);
    // The last six CTAs can reduce mHC coefficients alongside input
    // normalization, then run Sinkhorn while the other CUs project QKV.
    constexpr int ProjectionBlocks = Blocks - MaxTokens;
    const int t = b - ProjectionBlocks;
    const bool mix = t >= 0 && t < M;
    const float v = mix ? hc::logits(a.hc, t) : 0.f;
    if (!finish(4, b < M || mix)) return;
    if (b < ProjectionBlocks) front::project_a<ProjectionBlocks, M>(f, true);
    else if (mix) hc::sinkhorn(a.hc, t, v);
    if (!finish(5, b < ProjectionBlocks + M)) return;
    const bool score = l.ratio && low::scoring(l, M - 1);
    front::latent<true>(f);
    const bool projected = l.ratio && low::projections<M>(l, a.hc.ffn);
    if (!finish(6, b < M * 2 || projected)) return;

    // 2048 WQ_B tiles take 6 or 7 per wave. With 256 extra index tiles,
    // give each wave 7 or 8 and reserve the final 32 waves for the index.
    static_assert(dense::Waves == 320 && front::MatrixColumns == 16);
    const int wave = a.peers ? int(b * Threads + threadIdx.x) / 64 : dense::wave_index();
    if (l.compress && b < M) low::store(l, f.swa, b);
    const bool share = a.peers != nullptr;
    if (share && b < 64) {
        front::query_group<M>(a.rank, wave, f.wqb, f.qr_q, f.qr_scale, f.q, f.swa);
    } else if (share && b < 72) {
        const int rank = b - 64;
        if (rank != a.rank) {
            auto* dst = reinterpret_cast<ep::Mailbox*>(a.peers[rank]);
            auto* own = reinterpret_cast<ep::Mailbox*>(a.peers[a.rank]);
            for (int i = threadIdx.x; i < M * Q / 16; i += Threads)
                reinterpret_cast<uint4*>(dst->latent_q)[i] = reinterpret_cast<const uint4*>(f.qr_q)[i];
            if (threadIdx.x < M) {
                dst->latent_scale[threadIdx.x] = f.qr_scale[threadIdx.x];
                dst->positions[threadIdx.x] = rope_position(f.swa, threadIdx.x);
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) ep::publish(&dst->query_ready, ep::acquire(&own->epoch) + 1);
        }
    } else if (score && wave >= 288) {
        const int c = (wave - 288) * 8 * front::MatrixColumns;
        front::project_verify_tiles<Q, 8, false, M>(
            l.wq, c, f.qr_q, f.qr_scale, l.s->query[0][0] + c,
            low::Heads * low::IndexDim, threadIdx.x % 64, f.scale_product_first, f.swa);
    } else if (!share && score && wave >= 256) {
        const int c = (256 * 7 + (wave - 256) * 8) * front::MatrixColumns;
        front::project_verify_tiles<Q, 8, true, M>(
            f.wqb, c, f.qr_q, f.qr_scale, f.q + c, f.query_rows, threadIdx.x % 64, f.scale_product_first, f.swa);
    } else if (!share) {
        front::query_tiles<M>(f, wave, score);
    }
    if (!finish(7, !share || b < 64 || (b < 72 ? b - 64 != a.rank : score), l.ratio)) return;

    const bool key = l.wk && b < 8;
    const bool query = score && b >= 8 && b < 8 + 8 * M;
    if (key) low::project<low::Dim, M>(l.s->latent[0], l.wk, l.s->key[0], low::IndexDim, b);
    if (query) low::pack<false>(l, f.swa, (b - 8) / 8, (b % 8) * 4 + threadIdx.x / 64);
    if (!finish(8, key || query, l.wk)) return;
    if (l.ratio && b < M) {
        if (l.wk && threadIdx.x < 64) low::pack<true>(l, f.swa, b, 0);
        if (!low::scoring(l, b)) low::identity(l, b);
    }
    if (!finish(9, l.ratio && b < M && (l.wk || !low::scoring(l, b)), score)) return;
    bool scored = score && low::scores<M>(l);
    if constexpr (Profile) {
        // A later wave can score keys even when wave zero is below top-512.
        if (score) scored = __syncthreads_or(scored);
    }
    if (!finish(10, scored, score)) return;
    // Four grid barriers pay off only on long rows. A verify that crosses
    // the candidate boundary uses one CTA for each row that needs blocks.
    constexpr int ParallelKeys = 10 * 1024;
    const bool publish = l.candidates && l.compress && l.lengths[M - 1] > low::CandidateKeys;
    const bool wide = score && l.lengths[0] >= (publish ? low::CandidateKeys + 1 : ParallelKeys);
    bool select = false;
    if (wide) {
        // Block maxima have one eighth as many keys as the original row.
        constexpr int BlockCTAs = Blocks / (low::BlockKeys + 1);
        static_assert(BlockCTAs >= M);
        const int main = publish ? Blocks - BlockCTAs : Blocks;
        const bool blocks = b >= main;
        const int off = blocks ? main : 0, n = blocks ? Blocks - main : main;
        const int t = (b - off) * M / n;
        const int first = (t * n + M - 1) / M, last = ((t + 1) * n + M - 1) / M;
        select = true;
        low::select(l, t, blocks, first + off, last - first, [&](int pass) { return finish(RadixStart + pass, true); });
    } else {
        if constexpr (Profile) {
            if (threadIdx.x == 0) {
                auto* row = f.timeline + b * (1 + 2 * Stages);
                for (int i = 2 * RadixStart + 2; i < 2 * Stages; ++i) row[i] = row[2 * RadixStart + 1];
            }
        }
        const bool blocks = publish && b >= M && b < 2 * M && l.lengths[b - M] > low::CandidateKeys;
        select = blocks || (score && b < M && low::scoring(l, b));
        if (select) low::select(l, b % M, blocks, 0, 0, [](int) { return true; });
    }
    if constexpr (Profile) {
        active |= unsigned(select) << (Stages - 1);
        if (threadIdx.x == 0)
            f.timeline[b * (1 + 2 * Stages)] |= int64_t(active | (1u << Stages)) << 32;
    }
    end_timeline<Profile, Stages>(f.timeline);
}

template <bool Profile, int M>
__global__ __launch_bounds__(Threads) void dsv41_k1(Args a) {
    run_k1<Profile, M, false>(a, {});
}

template <bool Profile, int M, bool EngramWkv = false>
__global__ __launch_bounds__(Threads) void dsv41_k1_graph(Args a, ep::Grid grid) {
    run_k1<Profile, M, true, EngramWkv>(a, grid);
}

bf16* bf(const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); }

int64_t scratch_bytes(int64_t capacity) {
    TORCH_CHECK(capacity >= 0 && capacity <= INT_MAX / (MaxTokens * 2), "Invalid gfx936 K1 index capacity");
    return sizeof(Scratch) + MaxTokens * (capacity + capacity / low::BlockKeys) * sizeof(unsigned);
}

low::Args prepare_index(const at::Tensor& x, at::TensorList t, int ratio, int ring_size,
                        Scratch* s, int64_t bytes) {
    if (ratio == 0 && t.empty()) return {};
    low::Args a{};
    if (ratio == 1 && (t.size() == 8 || t.size() == 14)) {
        dense::check(x, t.back(), at::kInt, {MaxTokens, low::CandidateBlocks});
        a.candidates = t.back().data_ptr<int>();
        t = t.slice(0, t.size() - 1);
    }
    TORCH_CHECK((ratio == 1 && (t.size() == 7 || t.size() == 13)) || (ratio == 2 && t.size() == 16),
                "Invalid gfx936 low-ratio operands");
    const int M = x.size(0);
    a.s = &s->indexer;
    a.ratio = ratio;
    dense::check(x, t[0], at::kChar, {low::Heads * low::IndexDim, Q});
    dense::check(x, t[1], at::kFloat, {low::Heads * low::IndexDim});
    dense::check(x, t[2], at::kBFloat16, {low::Heads, H});
    TORCH_CHECK(t[3].dim() == 2 && t[4].dim() == 2 && t[4].size(1) > 0,
                "Unsupported gfx936 index page geometry");
    const auto required = scratch_bytes(t[4].size(1) * low::IndexPage);
    TORCH_CHECK(bytes >= required, "gfx936 K1 index needs ", required, " scratch bytes, got ", bytes);
    a.keys = reinterpret_cast<unsigned*>(s + 1);
    dense::check(x, t[3], at::kByte, {t[3].size(0), low::PageBytes});
    dense::check(x, t[4], at::kInt, {M, t[4].size(1)});
    dense::check(x, t[5], at::kInt, {M});
    dense::check(x, t[6], at::kInt, {M, low::TopK});
    a.wq = {t[0].data_ptr(), t[1].data_ptr()};
    a.head_weights = bf(t[2]);
    a.index = t[3].data_ptr<uint8_t>();
    a.table = t[4].data_ptr<int>();
    a.table_stride = t[4].size(1);
    a.lengths = t[5].data_ptr<int>();
    a.selected = t[6].data_ptr<int>();
    if (t.size() == 7) return a;

    dense::check(x, t[7], at::kBFloat16, {ratio * low::Dim, H});
    dense::check(x, t[8], at::kBFloat16, {low::Dim});
    dense::check(x, t[9], at::kBFloat16, {low::IndexDim, low::Dim});
    dense::check(x, t[10], at::kBFloat16, {low::IndexDim});
    dense::check(x, t[11], at::kLong, {M});
    a.compress = bf(t[7]);
    a.norm = bf(t[8]);
    a.wk = bf(t[9]);
    a.k_norm = bf(t[10]);
    a.out_loc = t[11].data_ptr<int64_t>();
    a.page_size = 256 / ratio;
    TORCH_CHECK(t[12].device() == x.device() && t[12].dim() == 2 && t[12].is_contiguous() &&
                t[12].element_size() == 1 && t[12].size(1) >= a.page_size * 584,
                "Expected V4 compressed cache pages");
    a.page_stride = t[12].size(1);
    a.cache = static_cast<uint8_t*>(t[12].data_ptr());
    if (ratio == 2) {
        TORCH_CHECK(ring_size > M && t[13].numel() > 0 && t[15].dim() == 2, "Invalid ratio-two ring");
        dense::check(x, t[13], at::kLong, {t[13].numel()});
        TORCH_CHECK(t[14].scalar_type() == at::kInt || t[14].scalar_type() == at::kLong,
                    "Invalid K1 raw cache slot dtype");
        dense::check(x, t[14], t[14].scalar_type(), {M});
        dense::check(x, t[15], at::kFloat, {t[15].size(0), 2 * low::Dim});
        a.ring_size = ring_size;
        a.request = t[13].data_ptr<int64_t>();
        a.raw_loc = t[14].data_ptr();
        a.raw_loc_i64 = t[14].scalar_type() == at::kLong;
        a.ring = t[15].data_ptr<float>();
    }
    return a;
}

void launch_k1(at::TensorList weights, const at::Tensor& residual, const std::optional<at::Tensor>& pre,
               at::TensorList pending, const at::Tensor& positions, const at::Tensor& freqs,
               const at::Tensor& slots, const at::Tensor& cache, int64_t page_size,
               at::TensorList embed, at::TensorList index, int64_t ratio, int64_t ring_size,
               at::TensorList out, const at::Tensor& scratch, const std::optional<at::Tensor>& aux,
               const std::optional<at::Tensor>& timeline,
               const std::optional<at::Tensor>& peers, int64_t rank,
               const std::optional<at::Tensor>& counter, bool engram_wkv_tp8) {
    TORCH_CHECK(residual.is_cuda() && weights.size() == 12 && out.size() == 8 &&
                (pending.empty() || (pending.size() == 3 && pre && embed.empty())) &&
                (embed.empty() || embed.size() == 5), "Invalid gfx936 target K1 operands");
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        dense::check(residual, t, dtype, shape);
    };
    constexpr auto B = at::kBFloat16, F = at::kFloat;
    TORCH_CHECK(positions.dim() == 1 && (positions.size(0) == 1 || positions.size(0) == MaxTokens),
                "gfx936 K1 expects a single decode row or a full DSpark block");
    const int M = positions.size(0);
    TORCH_CHECK(!engram_wkv_tp8 || (M == 1 && peers && counter && !embed.empty()),
                "Engram WKV TP8 requires a BS1 layer graph with Engram weights");
    check(residual, B, {M, 4, H});
    if (pre) check(*pre, F, {M, 4});
    if (!pending.empty()) {
        check(pending[0], B, {M, H});
        check(pending[1], F, {M, 4});
        check(pending[2], F, {M, 4, 4});
    }
    check(weights[0], B, {H});
    check(weights[1], F, {hc::Mix, hc::Copies * H});
    check(weights[2], F, {3});
    check(weights[3], F, {hc::Mix});
    check(weights[4], at::kChar, {Q, H});
    check(weights[5], F, {Q});
    check(weights[6], at::kChar, {front::HeadDim, H});
    check(weights[7], F, {front::HeadDim});
    check(weights[8], at::kChar, {front::MaxHeads * front::HeadDim, Q});
    check(weights[9], F, {front::MaxHeads * front::HeadDim});
    check(weights[10], B, {Q});
    check(weights[11], B, {front::HeadDim});
    check(out[0], B, {M, front::MaxHeads, front::HeadDim});
    check(out[1], B, {M, 4, H});
    check(out[2], F, {M, 4});
    check(out[3], F, {M, 4});
    check(out[4], F, {M, 4, 4});
    check(out[5], B, {M, H});
    check(out[6], B, {M, front::Latent});
    check(out[7], B, {M, Q});
    check(scratch, at::kByte, {scratch.numel()});
    TORCH_CHECK(scratch.numel() >= sizeof(Scratch), "Insufficient gfx936 K1 scratch storage");
    if (timeline) check(*timeline, at::kLong, {Blocks, 1 + 2 * Stages});
    if (aux) {
        dense::check(residual, *aux, B, {M, H}, false);
        TORCH_CHECK(aux->stride(1) == 1 && aux->stride(0) >= H, "Invalid DSpark output stride");
    }
    check(positions, at::kLong, {M});
    check(slots, at::kInt, {M});
    TORCH_CHECK(freqs.dim() == 2 && cache.dim() == 2 && page_size > 0 && page_size <= 256 &&
                cache.size(1) >= page_size * 584, "Invalid gfx936 K1 cache geometry");
    check(freqs, F, {freqs.size(0), RopeDim});
    check(cache, at::kByte, {cache.size(0), cache.size(1)});
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(residual.device());
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    const auto projection = [&](int i) { return Projection{weights[i].data_ptr(), weights[i + 1].data_ptr()}; };
    Args a{};
    // DTK's single-row INT8 projections scale the dot by the input first.
    a.front = {
        bf(out[5]), projection(4), projection(6), projection(8), bf(weights[10]), bf(weights[11]),
        bf(out[0]), nullptr, bf(out[7]), bf(out[6]), s->xq, s->x_scale, s->xq, s->qr_q,
        s->x_scale, s->qr_scale, M, front::MaxHeads * front::HeadDim, true, M != 1, true,
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        {positions.data_ptr(), freqs.data_ptr<float>(), slots.data_ptr<int>(), cache.data_ptr<uint8_t>(),
         cache.stride(0), int(cache.size(0)), int(page_size), int(freqs.size(0)), true},
    };
    a.hc = {
        pending.empty() ? nullptr : bf(pending[0]), embed.empty() ? bf(residual) : bf(out[1]), bf(weights[0]),
        pre ? pre->data_ptr<float>() : nullptr, pending.empty() ? nullptr : pending[1].data_ptr<float>(),
        pending.empty() ? nullptr : pending[2].data_ptr<float>(), weights[1].data_ptr<float>(),
        weights[2].data_ptr<float>(), weights[3].data_ptr<float>(), s->stats, out[2].data_ptr<float>(),
        out[3].data_ptr<float>(), out[4].data_ptr<float>(), bf(out[1]), nullptr, s->mix, bf(out[5]),
        1e-20f, 1e-6f, 1e-20f, M, 20,
    };
    if (!embed.empty()) {
        check(embed[0], B, {M, engram::Input});
        check(embed[1], at::kChar, {engram::Output, engram::Input});
        check(embed[2], F, {engram::Output});
        check(embed[3], B, {4, H});
        check(embed[4], B, {4, H});
        a.embeddings = bf(embed[0]);
        a.wkv = {embed[1].data_ptr(), embed[2].data_ptr()};
        a.gate = {bf(residual), s->kv, bf(embed[3]), bf(embed[4]), bf(out[1]), 1e-20f, 1e-6f};
    }
    a.low = prepare_index(residual, index, ratio, ring_size, s, scratch.numel());
    a.aux = aux ? bf(*aux) : nullptr;
    a.aux_stride = aux ? aux->stride(0) : 0;
    if (peers) {
        check(*peers, at::kLong, {ep::Ranks});
        TORCH_CHECK(rank >= 0 && rank < ep::Ranks, "Invalid query source");
        a.peers = peers->data_ptr<int64_t>();
        a.rank = rank;
    }
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(residual.get_device()).stream();
    void* params[] = {&a};
    auto kernel = M == 1 ? (timeline ? dsv41_k1<true, 1> : dsv41_k1<false, 1>)
                         : (timeline ? dsv41_k1<true, MaxTokens> : dsv41_k1<false, MaxTokens>);
    if (peers) {
        auto graph = M == 1 ? (timeline ? dsv41_k1_graph<true, 1> : dsv41_k1_graph<false, 1>)
                            : (timeline ? dsv41_k1_graph<true, MaxTokens> : dsv41_k1_graph<false, MaxTokens>);
        if (engram_wkv_tp8) graph = timeline ? dsv41_k1_graph<true, 1, true> : dsv41_k1_graph<false, 1, true>;
        ep::launch_target(kernel, graph, a, stream, counter);
    } else {
        C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), params, stream));
    }
}

#define TORCH_LIBRARY_EXPAND(NAME, m) TORCH_LIBRARY(NAME, m)
__global__ void sample_wall_clock_kernel(int64_t* sample) {
    *sample = wall_clock64();
}

std::tuple<int64_t, int64_t, int64_t> sample_wall_clock(const at::Tensor& sample, const at::Tensor& host) {
    TORCH_CHECK(sample.is_cuda() && sample.scalar_type() == at::kLong && sample.numel() == 1,
                "K1 clock sampling requires one HIP int64 element");
    TORCH_CHECK(host.device().is_cpu() && host.is_pinned() && host.scalar_type() == at::kLong &&
                host.numel() == 1, "K1 clock sampling requires one pinned host int64 element");
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(sample.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(sample.get_device()).stream();
    auto* device_tick = sample.data_ptr<int64_t>();
    auto* host_tick = host.data_ptr<int64_t>();
    auto now = [] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const auto start = now();
    hipLaunchKernelGGL(sample_wall_clock_kernel, dim3(1), dim3(1), 0, stream, device_tick);
    C10_HIP_CHECK(hipGetLastError());
    C10_HIP_CHECK(hipMemcpyAsync(host_tick, device_tick, sizeof(int64_t), hipMemcpyDeviceToHost, stream));
    C10_HIP_CHECK(hipStreamSynchronize(stream));
    return {start, now(), *host_tick};
}

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("sample_wall_clock(Tensor(a!) sample, Tensor(b!) host) -> (int, int, int)");
    m.impl("sample_wall_clock", at::kCUDA, &sample_wall_clock);
    m.def("wall_clock_khz() -> int", &wall_clock_khz);

    m.def("scratch_bytes(int capacity=2048) -> int", &scratch_bytes);
    m.def("launch(Tensor[] weights, Tensor residual, Tensor? pre, Tensor[] pending, Tensor positions, "
          "Tensor freqs, Tensor slots, Tensor(a!) cache, int page_size, Tensor[] embed, Tensor(b!)[] index, "
          "int ratio, int ring_size, Tensor(c!)[] out, Tensor(d!) scratch, Tensor(e!)? aux, Tensor(f!)? timeline, "
          "Tensor? peers=None, int rank=-1, Tensor(g!)? counter=None, bool engram_wkv_tp8=False) -> ()");
    m.impl("launch", at::kCUDA, &launch_k1);
}

}  // namespace
