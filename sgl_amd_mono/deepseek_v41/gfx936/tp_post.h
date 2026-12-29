// SPDX-License-Identifier: Apache-2.0
// The six-row K1 boundary, shared by the DP owner and its seven QKV peers.
#pragma once

#include "tp_cache.h"

namespace dsv41_gfx936::tp_post {

using tp_attention::cache;
using tp_attention::PostShard;
constexpr int Tokens = tp_attention::Tokens, Width = PostShard::Width;
constexpr int Columns = Width / Blocks, Parts = hc::Slice / Columns, Slices = Width / hc::Slice;
constexpr int GatherPerRank = 8, GatherEnd = Tokens + ep::Ranks * GatherPerRank;
constexpr int InputWait = 17, OutputWait = 19;
static_assert(Columns == 8 && Parts * Slices == Blocks && Tokens <= Parts);
static_assert(tp_attention::Window % ep::Ranks == 0 && Slices * ep::Ranks == Blocks);
static_assert(GatherPerRank >= Tokens && PostShard::Stats <= Threads);
static_assert(GatherEnd <= Blocks && Tokens * hc::Copies * Blocks <= GatherPerRank * Threads);

__device__ inline int global_vector(int rank, int i) {
    return (i / Blocks * ep::Ranks + rank) * Blocks + i % Blocks;
}

__device__ inline void coefficients(PostShard& dst, const float* pre, const float* post, const float* comb,
                                    bool capture) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        dst.pending = post;
        dst.mix = pre;
        dst.capture = capture;
    }
    if (tid < Tokens * hc::Copies) {
        if (pre) dst.pre[tid] = pre[tid];
        if (post) dst.post[tid] = post[tid];
    }
    if (comb && tid < Tokens * hc::Copies * hc::Copies) dst.comb[tid] = comb[tid];
}

// A deferred K2 already produces the next K1's inputs. Keep the owner's
// output identity so an independent K1 launch cannot consume stale shards.
__device__ inline void stage_coefficients(const ep::Args& ex, const int64_t* addresses, const hc::Args& a,
                                          int rank) {
    auto& dst = cache(addresses, rank)->post;
    coefficients(dst, a.pre_out, a.post_out, a.comb_out, false);
    if (rank == ex.rank && threadIdx.x == 0) {
        dst.staged = ex.output;
        dst.staged_epoch = ep::acquire(&ex.local->epoch);
    }
    __threadfence_system();
}

// EP8 has a full-width residual on the owner. Send the shards alongside
// RMSNorm. Routed TP8 keeps the corresponding columns on their producers.
__device__ inline void stage_residual(const int64_t* addresses, const bf16* residual) {
    const int b = blockIdx.x - Tokens, rank = b / GatherPerRank;
    const int i = (b % GatherPerRank) * Threads + threadIdx.x;
    if (i < Tokens * hc::Copies * Blocks) {
        auto& dst = cache(addresses, rank)->post;
        reinterpret_cast<uint4*>(dst.residual)[i] = reinterpret_cast<const uint4*>(residual)[global_vector(rank, i)];
        __threadfence_system();
    }
}

// On entry to the model and after Engram or an auxiliary capture, K1
// receives materialized streams instead of a deferred post from K2.
__device__ inline void scatter(const int64_t* addresses, const hc::Args& a, bool capture) {
    const int b = blockIdx.x, tid = threadIdx.x, rank = b / Slices, slice = b % Slices;
    auto& dst = cache(addresses, rank)->post;
    constexpr int Vectors = Tokens * hc::Copies * Parts;
    static_assert(Vectors + Tokens * Parts <= Threads);
    if (tid < Vectors) {
        const int i = slice * Vectors + tid;
        reinterpret_cast<uint4*>(dst.residual)[i] =
            reinterpret_cast<const uint4*>(a.residual_in)[global_vector(rank, i)];
    } else if (a.attn && tid < Vectors + Tokens * Parts) {
        const int i = slice * (Tokens * Parts) + tid - Vectors;
        reinterpret_cast<uint4*>(dst.input)[i] = reinterpret_cast<const uint4*>(a.attn)[global_vector(rank, i)];
    }
    if (slice == 0) coefficients(dst, a.pre_in, a.post_in, a.comb_in, capture);
    __threadfence_system();
}

// Only the DP owner can resolve the page table. Two waves per CU send
// packed rows while the other waves form the residual and prefetch mHC.
__device__ inline void scatter_history(const tp_attention::WindowArgs& window, const SwaStore& swa) {
    const int i = 1 + int(blockIdx.x) + (int(threadIdx.x / 64) - 1) * Blocks;
    const int rank = (i - 1) % ep::Ranks;
    auto& dst = cache(window.addresses, rank)->post;
    if (i <= ep::Ranks && threadIdx.x % 64 == 0) {
        dst.start = rope_position(swa, 0);
        dst.length = *window.length;
    }
    if (i < tp_attention::Window && i < *window.length) {
        const tp_attention::Payload row(swa.cache, window.slots[i], swa.page_size, swa.pages, swa.page_stride);
        row.store(dst.history[(i - 1) / ep::Ranks]);
    }
}

// Stripe rows across ranks, then split all valid words on each rank
// evenly across its CUs. A full 127-row history gives every CTA 6-8 words.
__device__ inline void history(const int64_t* addresses, int layer, int rank, const PostShard& src) {
    constexpr int Words = tp_attention::Words + 1;  // includes scales and validity
    static_assert((tp_attention::Window / ep::Ranks) * Words <= Blocks * 64);
    const int length = max(1, min(src.length, tp_attention::Window)) - 1;
    const int count = (length + ep::Ranks - 1 - rank) / ep::Ranks * Words;
    const int b = blockIdx.x, word = b * count / Blocks + int(threadIdx.x % 64);
    if (word >= (b + 1) * count / Blocks) return;
    const int row = word / Words, k = word % Words;
    const int i = 1 + row * ep::Ranks + rank;
    const int index = (src.start - i) & (tp_attention::Ring - 1);
    const tp_attention::Payload part(src.history[row], k);
    if (!part.changed(cache(addresses, rank)->window[layer][index], k)) return;
#pragma unroll
    for (int r = 0; r < ep::Ranks; ++r) part.store(cache(addresses, r)->window[layer][index], k);
    __threadfence_system();
}

__device__ inline void materialize(PostShard& src, bf16* residual, int rank, bool peer, bf16* mix_out) {
    const int tid = threadIdx.x % 64, t = tid / (Columns / 2);
    if (t >= Tokens) return;
    const int col = blockIdx.x * Columns + 2 * (tid % (Columns / 2));
    const int base = t * hc::Copies * Width + col;
    const int out = t * hc::Copies * hc::Hidden + rank * Width + col;
    const int xcol = t * Width + col;
    const bool pending = src.pending, capture = src.capture, mix = src.mix;
    const auto x = pending ? hc::pair(src.input + xcol) : hc::Pair{};
    // Load each four-wide row once, before overwriting the input streams.
    const auto pre = reinterpret_cast<const hc::Quad*>(src.pre)[t];
    const auto post = reinterpret_cast<const hc::Quad*>(src.post)[t];
    hc::Quad comb[hc::Copies];
    hc::Pair r[hc::Copies];
#pragma unroll
    for (int k = 0; k < hc::Copies; ++k) {
        comb[k] = reinterpret_cast<const hc::Quad*>(src.comb)[t * hc::Copies + k];
        r[k] = hc::pair(src.residual + base + k * Width);
    }
    hc::Pair mixed{}, total{};
    bf16 values[hc::Copies][2];
#pragma unroll
    for (int c = 0; c < hc::Copies; ++c) {
        const hc::Pair v = pending ? hc::inject(x, post[c], [&](int k) { return r[k]; },
                                                [&](int k) { return comb[k][c]; }) : r[c];
        values[c][0] = bf16(v[0]);
        values[c][1] = bf16(v[1]);
        const hc::Pair rounded{float(values[c][0]), float(values[c][1])};
        if (capture) total += rounded;
        if (mix) mixed = hc::add_product(rounded, pre[c], mixed);
        else if (c == 0) mixed = rounded;
    }
    // Issue the cross-device pair before the four local residual stores.
    using B2 = bf16 __attribute__((ext_vector_type(2)));
    auto* dst = reinterpret_cast<B2*>(mix_out + t * hc::Hidden + rank * Width + col);
    *dst = {bf16(mixed[0]), bf16(mixed[1])};
#pragma unroll
    for (int c = 0; c < hc::Copies; ++c) {
        residual[out + c * hc::Hidden] = values[c][0];
        residual[out + c * hc::Hidden + 1] = values[c][1];
        if (peer && pending) {
            src.residual[base + c * Width] = values[c][0];
            src.residual[base + c * Width + 1] = values[c][1];
        }
    }
    if (capture) {
        src.aux[xcol] = bf16(total[0] * .25f);
        src.aux[xcol + 1] = bf16(total[1] * .25f);
    }
}

__device__ inline bool compute(const ep::Args& ex, ep::Grid grid, const int64_t* addresses, int layer,
                               unsigned epoch, bf16* residual, const float* fn,
                               const tp_attention::WindowArgs* window = nullptr, const SwaStore* swa = nullptr,
                               float* stats = nullptr) {
    auto& local = cache(addresses, ex.rank)->post;
    const int block = blockIdx.x, tid = threadIdx.x, wave = tid / 64;
    const int slice = block / Parts, start = ex.rank * Width + slice * hc::Slice;
    hc::Shard<Columns> shard;
    if (wave == 0) shard.prefetch(fn + start, block % Parts);
    else if (wave == 3) materialize(local, residual, ex.rank, !window, ep::peer(ex, ex.source)->shared.output);
    else if (window) scatter_history(*window, *swa);
    __threadfence_system();
    if (!grid.sync(ex.peers, ex.rank, 30)) return false;

    // The same barrier releases the mixed rows towards the owner and
    // the history rows in the opposite direction.
    if (block == Blocks - 1) {
        if (window && tid < ep::Ranks && tid != ex.rank)
            ep::publish(&cache(addresses, tid)->post.mixed[ex.rank], epoch);
        if (!window && tid == 0) ep::publish(&cache(addresses, ex.source)->post.mixed[ex.rank], epoch);
    }
    if (wave == 3) {
        if (!window && tid % 64 == 0) ep::wait(ex, &local.mixed[ex.source], epoch, ex.source, InputWait);
        __builtin_amdgcn_wave_barrier();
        history(addresses, layer, ex.rank, local);
    }
    if (window) {
        // Wave 1 is free while waves 0 and 2 compute the local statistics.
        // Only the six RMSNorm CTAs need all mixed-input shards.
        const int peer = tid % 64;
        if (wave == 1 && block < Tokens && peer < ep::Ranks && peer != ex.rank)
            ep::wait(ex, &local.mixed[peer], epoch, peer, OutputWait);
        shard.partials(residual + start, stats + start / hc::Slice * (hc::Mix + 1),
                       block % Parts, Tokens, local.pending);
        if (block < Tokens) __syncthreads();
    } else {
        shard.partials<PostShard::Stats>(residual + start, local.stats + slice * (hc::Mix + 1),
                                         block % Parts, Tokens, local.pending);
    }
    return true;
}

// Interleave the seven remote ranks over the 74 CTAs left by RMSNorm.
// Each rank has 10 or 11 CTAs. The first six also fetch one row of mHC
// statistics each. Source-local residuals and statistics are already in place.
__device__ inline void gather(const ep::Args& ex, const int64_t* addresses, unsigned epoch, const hc::Args& a,
                              bf16* aux, int aux_stride) {
    constexpr int Peers = ep::Ranks - 1, Vectors = Tokens * hc::Copies * Blocks;
    static_assert((Blocks - Tokens) / Peers >= Tokens && (Blocks - Tokens) / Peers * Threads >= Vectors);
    const int b = blockIdx.x - Tokens, tid = threadIdx.x;
    const int peer = b % Peers, rank = peer + (peer >= ex.rank), t = b / Peers;
    const int count = (Blocks - Tokens + Peers - 1 - peer) / Peers;
    const int i = t * Vectors / count + tid;
    const auto& src = cache(addresses, rank)->post;
    if (tid == 0)
        ep::wait(ex, &cache(addresses, ex.rank)->post.done[rank], epoch, rank, OutputWait);
    __syncthreads();
    if (i < (t + 1) * Vectors / count)
        reinterpret_cast<uint4*>(a.residual)[global_vector(rank, i)] = reinterpret_cast<const uint4*>(src.residual)[i];
    if (t < Tokens && tid < PostShard::Stats)
        a.stats[(t * ep::Ranks + rank) * PostShard::Stats + tid] = src.stats[t * PostShard::Stats + tid];
    if (aux) {
        const int j = t * Threads + tid;
        if (j < Tokens * Blocks) {
            auto* dst = aux + j / Blocks * aux_stride + rank * Width + j % Blocks * Columns;
            __builtin_memcpy(dst, src.aux + j * Columns, sizeof(uint4));
        }
        const int k = b * Threads + tid;
        if (k < Tokens * Blocks) {
            auto* dst = aux + k / Blocks * aux_stride + ex.rank * Width + k % Blocks * Columns;
            __builtin_memcpy(dst, cache(addresses, ex.rank)->post.aux + k * Columns, sizeof(uint4));
        }
    }
}

}  // namespace dsv41_gfx936::tp_post
