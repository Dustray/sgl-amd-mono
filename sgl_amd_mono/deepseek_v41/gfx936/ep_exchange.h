// SPDX-License-Identifier: Apache-2.0
// Same-node EP8 dispatch and combine for K2. Only the owning rank writes a mailbox.
#pragma once

#include "expert_tiles.h"

namespace dsv41_gfx936::ep {

constexpr int Ranks = 8, TopK = 6, MaxRows = dense::MaxRows;
constexpr int Hidden = dense::Hidden, Experts = Ranks * expert::LocalExperts;
constexpr int Capacity = Ranks * MaxRows, Routes = Capacity * TopK;

struct alignas(256) Mailbox {
    unsigned epoch, dispatch, combine, consumed, fault;
    int ids[MaxRows][TopK];
    float scale[MaxRows];
    alignas(256) int8_t input[MaxRows][Hidden];
    alignas(256) bf16 output[Routes][Hidden];
};

struct Args {
    const int64_t* peers;
    const void *router, *bias, *token_ids, *valid_count;
    const int* hash;
    const bf16* input;
    bf16* output;
    int8_t* dispatched;
    float *scales, *scores, *route_weights;
    int *counts, *return_rows;
    int rank, tokens, vocab_size;
    bool router_f32, bias_bf16, ids_i64, count_i64, scale_in_topk;
    float route_scale;
    uint64_t timeout;
};

__device__ inline Mailbox* peer(const Args& a, int rank) {
    return reinterpret_cast<Mailbox*>(a.peers[rank]);
}

__device__ inline unsigned acquire(const unsigned* ptr) {
    return __scoped_atomic_load_n(ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

__device__ inline void publish(unsigned* ptr, unsigned value) {
    __scoped_atomic_store_n(ptr, value, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

__device__ inline void wait(const Args& a, const unsigned* flag, unsigned value) {
    const uint64_t start = wall_clock64();
    while (acquire(flag) < value) {
        if (acquire(&peer(a, a.rank)->fault) || wall_clock64() - start >= a.timeout) {
            for (int r = 0; r < Ranks; ++r) publish(&peer(a, r)->fault, 1);
            __builtin_trap();
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

__device__ inline void start_epoch(const Args& a) {
    if (blockIdx.x != 0) return;
    Mailbox* own = peer(a, a.rank);
    const int tid = threadIdx.x;
    if (tid < Ranks) wait(a, &peer(a, tid)->consumed, acquire(&own->epoch));
    __syncthreads();
    if (tid == 0) publish(&own->epoch, acquire(&own->epoch) + 1);
}

__device__ inline int valid_rows(const Args& a) {
    if (!a.valid_count) return a.tokens;
    const int64_t n = a.count_i64 ? *static_cast<const int64_t*>(a.valid_count)
                                  : *static_cast<const int*>(a.valid_count);
    return min(a.tokens, static_cast<int>(max(int64_t(0), n)));
}

__device__ inline void router_scores(const Args& a) {
    constexpr int Width = 32, PerBlock = Threads / Width, ScoreBlocks = Experts / PerBlock;
    const int lane = threadIdx.x % Width;
    const int valid = valid_rows(a);
    for (int task = blockIdx.x; task < valid * ScoreBlocks; task += Blocks) {
        const int t = task / ScoreBlocks;
        const int e = task % ScoreBlocks * PerBlock + threadIdx.x / Width;
        const bf16* x = a.input + t * Hidden;
        float score = 0.f;
        for (int k = lane; k < Hidden; k += Width) {
            const int i = e * Hidden + k;
            const float w = a.router_f32 ? static_cast<const float*>(a.router)[i]
                                         : static_cast<float>(static_cast<const bf16*>(a.router)[i]);
            score = fmaf(static_cast<float>(x[k]), w, score);
        }
        score = sum_lanes<Width>(score);
        if (lane == 0)
            a.scores[t * Experts + e] = sqrtf(score > 20.f ? score : log1pf(expf(score)));
    }
}

__device__ inline void dispatch_input(const Args& a) {
    const int t = blockIdx.x;
    if (t >= valid_rows(a)) return;
    Mailbox* own = peer(a, a.rank);
    // DTK DeepEP's per-token channel INT8 send payload.
    quantize(a.input + t * Hidden, own->input[t], Hidden, own->scale + t, true, true);
    __threadfence_system();
}

__device__ inline bool better(float score, int expert, float best, int pick) {
    return score > best || (score == best && expert < pick);
}

__device__ inline void select(const Args& a) {
    // Each lane ranks its local candidates before the wave-wide selection.
    constexpr int Wave = 64;
    static_assert(Experts % Wave == 0);
    const int t = blockIdx.x, lane = threadIdx.x;
    if (t >= MaxRows || lane >= Wave) return;
    Mailbox* own = peer(a, a.rank);
    const int valid = valid_rows(a);
    if (t >= valid) {
        if (lane == 0) {
            for (int k = 0; k < TopK; ++k) own->ids[t][k] = -1;
            __threadfence_system();
        }
        return;
    }
    const float* scores = a.scores + t * Experts;
    int ids[TopK];
    if (a.hash) {
        if (lane != 0) return;
        const int64_t token = a.ids_i64 ? static_cast<const int64_t*>(a.token_ids)[t]
                                        : static_cast<const int*>(a.token_ids)[t];
        for (int k = 0; k < TopK; ++k)
            ids[k] = token >= 0 && token < a.vocab_size ? a.hash[token * TopK + k] : -1;
    } else {
        constexpr int PerLane = Experts / Wave;
        float biased[PerLane];
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            const int e = i * Wave + lane;
            const float bias = a.bias_bf16 ? static_cast<float>(static_cast<const bf16*>(a.bias)[e])
                                           : static_cast<const float*>(a.bias)[e];
            biased[i] = scores[e] + bias;
        }
        unsigned picked = 0;
        for (int k = 0; k < TopK; ++k) {
            float best = -INFINITY;
            int pick = Experts;
#pragma unroll
            for (int i = 0; i < PerLane; ++i) {
                const int e = i * Wave + lane;
                if (!(picked & (1u << i)) && better(biased[i], e, best, pick)) {
                    best = biased[i];
                    pick = e;
                }
            }
            for (int gap = Wave / 2; gap > 0; gap /= 2) {
                const int other = __shfl_xor(pick, gap);
                const float score = __shfl_xor(best, gap);
                if (better(score, other, best, pick)) {
                    best = score;
                    pick = other;
                }
            }
            ids[k] = pick;
            if (pick % Wave == lane) picked |= 1u << (pick / Wave);
        }
        if (lane != 0) return;
    }
    float weights[TopK], sum = 0.f;
    for (int k = 0; k < TopK; ++k) {
        const int pick = ids[k] >= 0 && ids[k] < Experts ? ids[k] : -1;
        own->ids[t][k] = pick;
        weights[k] = pick >= 0 ? scores[pick] : 0.f;
        sum += weights[k];
    }
    const float scale = (a.scale_in_topk ? a.route_scale : 1.f) / fmaxf(sum, 1e-20f);
    for (int k = 0; k < TopK; ++k) a.route_weights[t * TopK + k] = weights[k] * scale;
    // Only lane zero publishes IDs. The next grid barrier orders the weights.
    __threadfence_system();
}

__device__ inline void publish_and_wait(const Args& a, unsigned Mailbox::*phase) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x;
    Mailbox* own = peer(a, a.rank);
    const unsigned epoch = acquire(&own->epoch);
    if (tid == 0) publish(&(own->*phase), epoch);
    if (tid < Ranks) wait(a, &(peer(a, tid)->*phase), epoch);
}

__device__ inline void receive(const Args& a) {
    const int e = blockIdx.x, tid = threadIdx.x;
    if (e >= expert::LocalExperts) return;
    const int expert_id = a.rank * expert::LocalExperts + e;
    __shared__ int routes[Capacity], count;
    if (tid == 0) {
        int found = 0;
        for (int r = 0; r < Ranks; ++r) {
            const Mailbox* src = peer(a, r);
            for (int t = 0; t < MaxRows; ++t) {
                for (int k = 0; k < TopK; ++k) {
                    if (src->ids[t][k] != expert_id) continue;
                    // A top-k list visits an expert at most once per token.
                    if (found < Capacity) routes[found++] = (r * MaxRows + t) * TopK + k;
                }
            }
        }
        count = found;
        a.counts[e] = found;
    }
    __syncthreads();
    for (int j = 0; j < count; ++j) {
        const int route = routes[j], peer_token = route / TopK;
        const Mailbox* src = peer(a, peer_token / MaxRows);
        const int t = peer_token % MaxRows, row = e * Capacity + j;
        const auto* from = reinterpret_cast<const uint32_t*>(src->input[t]);
        auto* to = reinterpret_cast<uint32_t*>(a.dispatched + row * Hidden);
        for (int i = tid; i < Hidden / 4; i += Threads) to[i] = from[i];
        if (tid == 0) {
            a.scales[row] = src->scale[t];
            a.return_rows[row] = route;
        }
    }
}

__device__ inline void combine(const Args& a, const bf16* shared) {
    const int valid = valid_rows(a);
    constexpr int Tile = Threads, Tiles = Hidden / Tile;
    const Mailbox* own = peer(a, a.rank);
    for (int task = blockIdx.x; task < a.tokens * Tiles; task += Blocks) {
        const int t = task / Tiles, col = task % Tiles * Tile + threadIdx.x;
        float result = 0.f;
        if (t < valid) {
            for (int k = 0; k < TopK; ++k) {
                const int e = own->ids[t][k];
                if (e < 0) continue;
                const bf16 value = peer(a, e / expert::LocalExperts)->output[(a.rank * MaxRows + t) * TopK + k][col];
                result = fmaf(static_cast<float>(value), a.route_weights[t * TopK + k], result);
            }
        }
        const float routed = static_cast<float>(static_cast<bf16>(result));
        const float shared_value = static_cast<float>(shared[t * Hidden + col]);
        a.output[t * Hidden + col] = static_cast<bf16>(
            a.scale_in_topk ? shared_value + routed : fmaf(routed, a.route_scale, shared_value));
    }
}

}  // namespace dsv41_gfx936::ep
