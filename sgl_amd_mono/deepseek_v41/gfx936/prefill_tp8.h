// SPDX-License-Identifier: Apache-2.0
// The native router supplies local DP rows. Project the selected experts with
// K2's resident Gate/Up and output-row Down shards, then return local rows.
#pragma once

#include "routed_tp8.h"

namespace dsv41_gfx936::prefill_tp8 {

using routed_tp8::Hidden;
using routed_tp8::Inter;
using routed_tp8::Experts;
using routed_tp8::LocalHidden;
using routed_tp8::Shard;
using ep::PrefillRows;
using ep::TopK;
constexpr int Tile = expert::MatrixRows;
constexpr int Routes = PrefillRows * TopK;
constexpr int GateGroup = 2, DownGroup = 4;

struct TileRows {
    int expert, route[Tile];
};

struct Scratch {
    alignas(16) int8_t input[PrefillRows][Hidden];
    float scale[PrefillRows];
    int ids[Routes];
    float weights[Routes];
    int tile_count;
    TileRows tiles[Routes / Tile + Experts];
    alignas(16) int8_t activation[Routes][Inter];
    float activation_scale[Routes];
    alignas(16) bf16 down[Routes][LocalHidden];
};

struct Batch {
    int end[ep::Ranks];

    __device__ int owner(int row) const {
        int rank = 0;
#pragma unroll
        for (int i = 0; i < ep::Ranks - 1; ++i) rank += row >= end[i];
        return rank;
    }
};

__global__ void pack(const bf16* x, const void* ids, bool wide, const float* weights,
                     ep::Mailbox* local, int first, int offset, bool prefill) {
    const int t = first + blockIdx.x, row = offset + blockIdx.x;
    auto& dst = local->prefill;
    if (threadIdx.x < TopK) {
        const int i = row * TopK + threadIdx.x;
        dst.ids[t][threadIdx.x] = wide ? int(static_cast<const int64_t*>(ids)[i]) : static_cast<const int*>(ids)[i];
        dst.weights[t][threadIdx.x] = weights[i];
    }
    // Normal and low-latency DeepEP round the FP32 input scale differently.
    if (prefill) quantize_row<Hidden>(x + row * Hidden, dst.input[t], dst.scale + t, true);
    else quantize_row<Hidden, false>(x + row * Hidden, dst.input[t], dst.scale + t, true);
}

template <unsigned ep::Mailbox::*Phase, int Stage>
__global__ void barrier(ep::Args ex) {
    if constexpr (Phase == &ep::Mailbox::dispatch) {
        ep::start_epoch<1>(ex);
        __syncthreads();
    }
    ep::publish_and_wait<1>(ex, Phase, Stage);
}

__global__ void gather(ep::Args ex, Batch batch, Scratch* s) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const auto& src = ep::peer(ex, batch.owner(t))->prefill;
    for (int i = tid; i < Hidden / 16; i += Threads)
        reinterpret_cast<uint4*>(s->input[t])[i] = reinterpret_cast<const uint4*>(src.input[t])[i];
    if (tid < TopK) {
        s->ids[t * TopK + tid] = src.ids[t][tid];
        s->weights[t * TopK + tid] = src.weights[t][tid];
    }
    if (!tid) {
        s->scale[t] = src.scale[t];
        if (!t) s->tile_count = 0;
    }
}

// Bucket route IDs in LDS. Each wave below consumes one group of at most
// 16 rows for the same expert. No padding or permutation of the input tensor.
template <int Capacity>
__device__ inline void group_tiles(Scratch* s, int routes, int expert) {
    __shared__ int count, start, indices[Capacity];
    const int tid = threadIdx.x;
    if (!tid) count = 0;
    __syncthreads();
    for (int i = tid; i < routes; i += Threads)
        if (s->ids[i] == expert) indices[atomicAdd(&count, 1)] = i;
    __syncthreads();
    if (!count) return;
    const int tiles = (count + Tile - 1) / Tile;
    if (!tid) start = atomicAdd(&s->tile_count, tiles);
    __syncthreads();
    if (tid < tiles) s->tiles[start + tid].expert = expert;
    for (int i = tid; i < tiles * Tile; i += Threads)
        s->tiles[start + i / Tile].route[i % Tile] = i < count ? indices[i] : -1;
}

__global__ void group(Scratch* s, int routes) {
    group_tiles<Routes>(s, routes, blockIdx.x);
}

__device__ inline expert::Int4 mmac(expert::Int4 dot, expert::WeightPair w, I8x16 x) {
    dot = __builtin_hcu_mmac_i32_16x16x32_i8(expert::hipc_fragment(w.x), x.lo, dot);
    return __builtin_hcu_mmac_i32_16x16x32_i8(expert::hipc_fragment(w.y), x.hi, dot);
}

template <bool Gate, bool Decode>
constexpr int Columns = (Gate ? GateGroup : DownGroup) / (Decode ? 2 : 1) * Tile;

template <bool Gate, bool Decode = false>
__device__ inline void project_wave(Scratch* s, routed_tp8::Weights w, ep::Mailbox* local, int wave) {
    constexpr int K = Gate ? Hidden : Inter, N = Gate ? Shard : LocalHidden;
    constexpr int Group = Columns<Gate, Decode> / Tile;
    constexpr int Parts = N / (Group * Tile);
    static_assert(N % (Group * Tile) == 0 && K % 64 == 0);
    const auto& tile = s->tiles[wave / Parts];
    const int col = threadIdx.x % Tile, depth = threadIdx.x % 64 / Tile;
    const int first = wave % Parts * Group * Tile + col;
    const int route = tile.route[col];
    const int row = route >= 0 ? route : tile.route[0];
    const auto* input = reinterpret_cast<const I8x16*>(Gate ? s->input[row / TopK] : s->activation[row]);
    const int base = tile.expert * N + first;
    expert::Int4 dots[Group]{}, up[Gate ? Group : 1]{};
    if constexpr (Decode) {
        // Prefetch the next weight and input stripes before issuing the
        // current MMACs. A second channel tile takes the place of Up for Down.
        using Words = routed_tp8::Words;
        constexpr int Batch = Gate ? 4 : 3;
        static_assert(K % (128 * Batch) == 0 && Group == (Gate ? 1 : 2));
        struct Stripe {
            Words first, second;
            expert::Int4 lo, hi;
        };
        const auto* x = reinterpret_cast<const expert::Int4*>(input);
        const auto* first_weight = static_cast<const Words*>(Gate ? w.w1 : w.w2) + base * (K / 32);
        const auto* second_weight = Gate ? static_cast<const Words*>(w.w3) + base * (K / 32)
                                         : first_weight + Tile * (K / 32);
        auto load = [&](int k) {
            return Stripe{first_weight[k], second_weight[k], x[2 * k], x[2 * k + 1]};
        };
        expert::Int4 second{};
        auto accumulate = [&](const Stripe& z) {
            dots[0] = mmac(mmac(dots[0], z.first.lo, z.lo), z.first.hi, z.hi);
            second = mmac(mmac(second, z.second.lo, z.lo), z.second.hi, z.hi);
        };
        Stripe next[Batch];
#pragma unroll
        for (int i = 0; i < Batch; ++i) next[i] = load(4 * i + depth);
#pragma unroll 1
        for (int step = 4 * Batch; step < K / 32; step += 4 * Batch) {
            Stripe current[Batch];
#pragma unroll
            for (int i = 0; i < Batch; ++i) {
                current[i] = next[i];
                next[i] = load(step + 4 * i + depth);
            }
#pragma unroll
            for (int i = 0; i < Batch; ++i) accumulate(current[i]);
        }
#pragma unroll
        for (int i = 0; i < Batch; ++i) accumulate(next[i]);
        if constexpr (Gate) up[0] = second;
        else dots[1] = second;
    } else {
#pragma unroll 4
        for (int step = 0; step < K / 16; step += 4) {
            const auto x = input[step + depth];
#pragma unroll
            for (int j = 0; j < Group; ++j) {
                const int index = (base + j * Tile) * (K / 16) + step + depth;
                dots[j] = mmac(dots[j], static_cast<const expert::WeightPair*>(Gate ? w.w1 : w.w2)[index], x);
                if constexpr (Gate) up[j] = mmac(up[j], static_cast<const expert::WeightPair*>(w.w3)[index], x);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dest = __shfl(route, depth + 4 * i);
        if (dest < 0) continue;
        const float xs = Gate ? s->scale[dest / TopK] : s->activation_scale[dest];
#pragma unroll
        for (int j = 0; j < Group; ++j) {
            const int n = first + j * Tile, index = base + j * Tile;
            const float ws = float(static_cast<const bf16*>(Gate ? w.s1 : w.s2)[index]);
            const bf16 y = routed_tp8::scaled(dots[j][i], xs, ws);
            if constexpr (Gate) {
                const float us = float(static_cast<const bf16*>(w.s3)[index]);
                local->prefill.activated[dest][n] = dense::swiglu(y, routed_tp8::scaled(up[j][i], xs, us));
            } else {
                s->down[dest][n] = y;
            }
        }
    }
}

template <bool Gate, bool Decode = false>
__device__ inline int project_waves(int tiles) {
    return tiles * ((Gate ? Shard : LocalHidden) / Columns<Gate, Decode>);
}

template <bool Gate>
__global__ void project(Scratch* s, routed_tp8::Weights w, ep::Mailbox* local) {
    const int wave = (blockIdx.x * Threads + threadIdx.x) / 64;
    if (wave < project_waves<Gate>(s->tile_count)) project_wave<Gate>(s, w, local, wave);
}

__global__ void activate(ep::Args ex, Scratch* s) {
    const int i = blockIdx.x;
    if (unsigned(s->ids[i]) < Experts)
        routed_tp8::quantize<false, true>(ex, i, s->activation[0], s->activation_scale);
}

__global__ void combine(ep::Args ex, Batch batch, const Scratch* s, int group) {
    const int t = blockIdx.x;
    auto* dst = ep::peer(ex, batch.owner(t))->output[t] + ex.rank * LocalHidden;
    using Pair = bf16 __attribute__((ext_vector_type(2)));
    for (int col = threadIdx.x * 2; col < LocalHidden; col += 2 * Threads) {
        // Normal DeepEP rounds each owner's weighted subtotal to BF16.
        // Reproduce that boundary locally, in the original top-k order.
        hc::Pair sum{};
        for (int first = 0; first < Experts; first += group) {
            hc::Pair part{};
#pragma unroll
            for (int k = 0; k < TopK; ++k) {
                const int route = t * TopK + k;
                if (unsigned(s->ids[route]) - first < unsigned(group))
                    part = hc::add_product(hc::pair(s->down[route] + col), s->weights[route], part);
            }
            sum += hc::Pair{float(bf16(part[0])), float(bf16(part[1]))};
        }
        *reinterpret_cast<Pair*>(dst + col) = {bf16(sum[0]), bf16(sum[1])};
    }
    __threadfence_system();
}

inline at::Tensor launch(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& probabilities,
                         at::TensorList weights, at::IntArrayRef counts, bool prefill, const at::Tensor& peers,
                         const at::Tensor& local, const at::Tensor& scratch, int64_t rank, int64_t timeout) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && counts.size() == ep::Ranks && rank >= 0 && rank < ep::Ranks &&
                weights.size() == 6 && timeout > 0 && counts[rank] == x.size(0),
                "Invalid gfx936 TP8 expert batch");
    const int rows = x.size(0);
    dense::check(x, x, at::kBFloat16, {rows, Hidden});
    TORCH_CHECK(ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt, "Invalid gfx936 TP8 route IDs");
    dense::check(x, ids, ids.scalar_type(), {rows, TopK});
    dense::check(x, probabilities, at::kFloat, {rows, TopK});
    dense::check(x, peers, at::kLong, {ep::Ranks});
    dense::check(x, local, at::kByte, {sizeof(ep::Mailbox)});
    TORCH_CHECK(scratch.numel() >= sizeof(Scratch), "Insufficient gfx936 TP8 expert workspace");
    dense::check(x, scratch, at::kByte, {scratch.numel()});
    const auto w = routed_tp8::checked_weights(x, weights[0], weights[1], weights[2],
                                               weights[3], weights[4], weights[5]);
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.get_device()).stream();
    auto output = at::empty_like(x);
    ep::Args ex{};
    ex.local = static_cast<ep::Mailbox*>(local.data_ptr());
    ex.peers = peers.data_ptr<int64_t>();
    ex.rank = rank;
    ex.source = -1;
    ex.timeout = timeout;
    auto* s = static_cast<Scratch*>(scratch.data_ptr());
    int total = 0;
    for (auto n : counts) {
        TORCH_CHECK(n >= 0 && n <= (INT_MAX / Hidden - total), "Invalid gfx936 TP8 row count");
        total += n;
    }
    int offset = 0;
    for (int base = 0; base < total; base += PrefillRows) {
        Batch batch;
        int end = -base;
        for (int r = 0; r < ep::Ranks; ++r) {
            end += counts[r];
            batch.end[r] = std::clamp(end, 0, PrefillRows);
        }
        const int first = rank ? batch.end[rank - 1] : 0;
        const int count = batch.end[rank] - first;
        const int n = batch.end[ep::Ranks - 1];
        if (count) pack<<<count, Threads, 0, stream>>>(static_cast<const bf16*>(x.data_ptr()), ids.data_ptr(),
            ids.scalar_type() == at::kLong, probabilities.data_ptr<float>(), ex.local, first, offset, prefill);
        barrier<&ep::Mailbox::dispatch, 15><<<1, 64, 0, stream>>>(ex);
        gather<<<n, Threads, 0, stream>>>(ex, batch, s);
        group<<<Experts, Threads, 0, stream>>>(s, n * TopK);
        constexpr int Waves = Threads / 64;
        const int tiles = std::min(n * TopK, Experts + n * TopK / Tile);
        const int gate = tiles * (Shard / (GateGroup * Tile));
        const int down = tiles * (LocalHidden / (DownGroup * Tile));
        project<true><<<(gate + Waves - 1) / Waves, Threads, 0, stream>>>(s, w, ex.local);
        barrier<&ep::Mailbox::tp_gate, 18><<<1, 64, 0, stream>>>(ex);
        activate<<<n * TopK, Threads, 0, stream>>>(ex, s);
        project<false><<<(down + Waves - 1) / Waves, Threads, 0, stream>>>(s, w, ex.local);
        // All readers must finish before the returned rows replace the activation mailbox.
        barrier<&ep::Mailbox::wo_a_done, 20><<<1, 64, 0, stream>>>(ex);
        combine<<<n, Threads, 0, stream>>>(ex, batch, s, prefill ? expert::LocalExperts : Experts);
        barrier<&ep::Mailbox::combine, 21><<<1, 64, 0, stream>>>(ex);
        if (count) {
            auto* dst = static_cast<bf16*>(output.data_ptr()) + offset * Hidden;
            C10_HIP_CHECK(hipMemcpyAsync(dst, ex.local->output[first], count * Hidden * sizeof(bf16),
                                         hipMemcpyDeviceToDevice, stream));
            offset += count;
        }
        C10_HIP_CHECK(hipGetLastError());
    }
    return output;
}

}  // namespace dsv41_gfx936::prefill_tp8
