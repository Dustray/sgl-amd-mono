// SPDX-License-Identifier: Apache-2.0
// Channelwise routed-expert TP8 projections.
//
// Each rank owns 288 Gate/Up channels and 640 Down output columns.
#pragma once

#include "tp_cache.h"

namespace dsv41_gfx936::routed_tp8 {

constexpr int Hidden = dense::Hidden;
constexpr int Inter = dense::Inter;
constexpr int Shard = Inter / ep::Ranks;
constexpr int Experts = ep::Experts;
constexpr int TopK = ep::TopK;
constexpr int LocalHidden = Hidden / ep::Ranks;
constexpr int Columns = LocalHidden / Blocks;
constexpr int Routes = dense::MaxRows * TopK;
static_assert(Columns * Blocks == LocalHidden && Shard * ep::Ranks == Inter);
using Words = uint32_t __attribute__((ext_vector_type(4)));

struct alignas(16) Tile {
    bf16 down[Routes][Columns];
};

struct Weights {
    const void* w1;
    const void* s1;
    const void* w3;
    const void* s3;
    const void* w2;
    const void* s2;
};

inline Weights checked_weights(const at::Tensor& x, const at::Tensor& w1, const at::Tensor& s1,
                               const at::Tensor& w3, const at::Tensor& s3,
                               const at::Tensor& w2, const at::Tensor& s2) {
    dense::check(x, w1, at::kInt, {Experts, Shard, Hidden / 8});
    dense::check(x, s1, at::kBFloat16, {Experts, Shard});
    dense::check(x, w3, at::kInt, {Experts, Shard, Hidden / 8});
    dense::check(x, s3, at::kBFloat16, {Experts, Shard});
    dense::check(x, w2, at::kInt, {Experts, LocalHidden, Inter / 8});
    dense::check(x, s2, at::kBFloat16, {Experts, LocalHidden});
    return {w1.data_ptr(), s1.data_ptr(), w3.data_ptr(), s3.data_ptr(), w2.data_ptr(), s2.data_ptr()};
}

struct Args {
    Weights weights;
    int expert;  // Lane i holds the expert for route i.
    const int8_t* input;
    const float* input_scale;
    bf16 (*activated)[Shard];
    int8_t* activated_q;
    float* activated_scale;

    __device__ int expert_for(int route) const { return __shfl(expert, route); }
};

constexpr int Rows = Threads / Lanes;
constexpr int TasksPerRoute = Shard / Rows;
static_assert(Shard % Rows == 0 && Columns % 2 == 0);

// WO_B needs the coefficients on every rank. A sharded K1 already
// left the corresponding residual columns in local activation scratch.
constexpr int WoBlocks = dense::Rank / dense::Tile;
static_assert(Blocks - WoBlocks == 2 * ep::Ranks && Columns == 8);

__device__ inline bool scatter_residual(const ep::Args& ex, const hc::Args& a, bool local_post) {
    const int job = int(blockIdx.x) - WoBlocks;
    if (job < 0 || ex.rank != ex.source || job / 2 == ex.rank) return false;
    const int rank = job / 2, half = job % 2, tid = threadIdx.x;
    auto& dst = ep::peer(ex, rank)->wo;
    const int vectors = local_post ? 0 : a.tokens * hc::Copies * (LocalHidden / Columns);
    for (int i = half * Threads + tid; i < vectors; i += 2 * Threads) {
        const int index = i / Blocks * (Hidden / Columns) + rank * Blocks + i % Blocks;
        reinterpret_cast<uint4*>(dst.residual)[index] = reinterpret_cast<const uint4*>(a.residual_in)[index];
    }
    if (half == 0 && tid < a.tokens * hc::Copies) {
        dst.pre[tid] = a.pre_in[tid];
        dst.post[tid] = a.post_in[tid];
    }
    if (half == 1 && tid < a.tokens * hc::Copies * hc::Copies) dst.comb[tid] = a.comb_in[tid];
    __threadfence_system();
    return true;
}

__device__ inline void attention_post(const ep::Args& ex, hc::Args a, int tokens,
                                      const dense::OutputPartials& wo, bf16* residual, bool local_post) {
    if (ex.rank != ex.source) {
        const auto& local = ex.local->wo;
        a.residual_in = local_post ? residual : local.residual;
        a.pre_in = local.pre;
        a.post_in = local.post;
        a.comb_in = local.comb;
    }
    // The two WO_B copies of a tile finish opposite eight-column halves.
    const int first = ex.rank * LocalHidden + blockIdx.x % (Blocks / 2) * dense::Tile
                    + blockIdx.x / (Blocks / 2) * Columns;
    const int tid = threadIdx.x;
    const int t = tid / (Columns / 2);
    if (t >= tokens) return;
    const int col = first + 2 * (tid % (Columns / 2));
    const int base = t * hc::Copies * Hidden + col;
    const auto x = hc::pair(wo.b.post[t] + col % Columns);
    const auto pre = reinterpret_cast<const hc::Quad*>(a.pre_in)[t];
    hc::Pair mixed{};
    bf16 values[hc::Copies][2];
#pragma unroll
    for (int c = 0; c < hc::Copies; ++c) {
        const auto y = hc::inject(a.residual_in + base, x, a.post_in + t * hc::Copies,
                                  a.comb_in + t * hc::Copies * hc::Copies, c);
        values[c][0] = bf16(y.x);
        values[c][1] = bf16(y.y);
        const hc::Pair rounded{float(values[c][0]), float(values[c][1])};
        mixed = hc::add_product(rounded, pre[c], mixed);
    }
#pragma unroll
    for (int c = 0; c < hc::Copies; ++c) {
        residual[base + c * Hidden] = values[c][0];
        residual[base + c * Hidden + 1] = values[c][1];
    }
    a.mix_input[t * Hidden + col] = bf16(mixed.x);
    a.mix_input[t * Hidden + col + 1] = bf16(mixed.y);
}

__device__ inline void ffn_partials(const ep::Args& ex, const hc::Args& a, int tokens, const bf16* residual,
                                    tp_attention::PostShard* next) {
    constexpr int Parts = hc::Slice / Columns;
    const int block = blockIdx.x, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int first = ex.rank * LocalHidden + block * Columns;
    const int part = block % Parts, slice = first / hc::Slice, start = slice * hc::Slice;
    auto& dst = ex.local->wo;
    float* stats = (ex.rank == ex.source ? a.stats : dst.stats) + slice * (hc::Mix + 1);
    hc::Shard<Columns> shard;
    shard.prefetch(a.fn + start, part);
    shard.partials(residual + start, stats, part, tokens, true);
    if (wave == 1) {
        const int row = part + (lane / Parts) * Parts;
        const int index = (row * Hidden + start) / Columns + lane % Parts;
        if (row < tokens * hc::Copies) {
            if (next)
                reinterpret_cast<uint4*>(next->residual)[row * Blocks + block / Parts * Parts + lane % Parts] =
                    reinterpret_cast<const uint4*>(residual)[index];
            else if (ex.rank != ex.source)
                reinterpret_cast<uint4*>(dst.residual)[index] = reinterpret_cast<const uint4*>(residual)[index];
        }
        if (row < tokens)
            reinterpret_cast<uint4*>(dst.attn)[index] = reinterpret_cast<const uint4*>(a.mix_input)[index];
    }
    __threadfence_system();
}

constexpr int FfnShardBegin = 2 * dense::MaxRows;
static_assert(FfnShardBegin + dense::MaxRows * ep::Ranks < Blocks - 1);

struct NormPart {
    float square, peak;
    unsigned square_ready, peak_ready;
};

// Keep the peer copies parallel, but release the row consumers as
// soon as their seven shards arrive.
__device__ inline bool gather_partials(const ep::Args& ex, const hc::Args& a, int rows,
                                       unsigned (*ready)[ep::Ranks]) {
    const int block = blockIdx.x, tid = threadIdx.x;
    if (block == Blocks - 1) {
        if (tid == 0) ep::publish(&ex.local->wo_b_done, ep::acquire(&ex.local->epoch));
        return true;
    }
    if (block < FfnShardBegin) {
        const int t = block % dense::MaxRows;
        if (t >= rows || (block < dense::MaxRows ? rows == dense::MaxRows : ex.rank != ex.source)) return false;
        if (tid < ep::Ranks && tid != ex.rank)
            ep::wait(ex, &ready[t][tid], 1, ex.rank, 11);
        __syncthreads();
        return true;
    }
    const int job = block - FfnShardBegin, rank = job % ep::Ranks, t = job / ep::Ranks;
    if (t >= rows || rank == ex.rank) return false;
    const auto& box = *ep::peer(ex, rank);
    if (tid == 0) ep::wait(ex, &box.wo_b_done, ep::acquire(&ex.local->epoch), rank, 11);
    __syncthreads();
    constexpr int Stats = hc::Stats / ep::Ranks;
    static_assert(Stats <= Threads && LocalHidden / Columns <= Threads);
    if (ex.rank == ex.source && tid < Stats) {
        const int i = t * hc::Stats + rank * Stats + tid;
        a.stats[i] = box.wo.stats[i];
    }
    if (tid < LocalHidden / Columns) {
        const int i = (t * Hidden + rank * LocalHidden) / Columns + tid;
        reinterpret_cast<uint4*>(a.mix_input)[i] = reinterpret_cast<const uint4*>(box.wo.attn)[i];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ep::publish(&ready[t][rank], 1);
    return true;
}

// Each CTA owns one original half-wave's K stripes for one verify row.
// Fold the eight half-wave sums in the same order as hc::normalize.
__device__ inline bool normalize_verify(const ep::Args& ex, const hc::Args& a, int8_t* q,
                                        float* scale, float* maxima, const unsigned (*ready)[ep::Ranks],
                                        NormPart (*parts)[ep::Ranks]) {
    const int job = int(blockIdx.x) - FfnShardBegin;
    if (job < 0 || job >= dense::MaxRows * ep::Ranks) return false;
    const int row = job / ep::Ranks, part = job % ep::Ranks, tid = threadIdx.x;
    constexpr int Lanes = Threads / ep::Ranks, Packs = Hidden / hc::NormWidth;
    constexpr int Stripes = (Packs + Threads - 1) / Threads, ShardPacks = Packs / ep::Ranks;
    static_assert(Lanes == 32 && ShardPacks >= Lanes && Stripes * Lanes <= Threads);
    const int start = part * Lanes;
    if (tid < 2 * Stripes) {
        const int pack = start + tid / 2 * Threads + (tid % 2) * (Lanes - 1);
        const int peer = pack / ShardPacks;
        if (pack < Packs && peer != ex.rank) ep::wait(ex, &ready[row][peer], 1, ex.rank, 11);
    }
    __syncthreads();

    const int pack = start + tid / Lanes * Threads + tid % Lanes;
    const bool active = tid < Stripes * Lanes && pack < Packs;
    const int index = row * Packs + pack;
    __shared__ hc::NormPack inputs[Stripes * Lanes];
    __shared__ float row_scale;
    hc::NormPack x{}, w{};
    if (active) {
        x = reinterpret_cast<const hc::NormPack*>(a.mix_input)[index];
        w = reinterpret_cast<const hc::NormPack*>(a.norm_weight)[pack];
    }
    if (tid < Stripes * Lanes) inputs[tid] = x;
    __syncthreads();
    auto* stats = parts[row];
    if (tid < Lanes) {
        hc::NormPack stripes[Stripes];
#pragma unroll
        for (int j = 0; j < Stripes; ++j) stripes[j] = inputs[j * Lanes + tid];
        const float square = hc::norm_squares(stripes);
        if (tid == 0) {
            stats[part].square = square;
            ep::publish(&stats[part].square_ready, 1);
        }
    }
    if (tid < ep::Ranks) ep::wait(ex, &stats[tid].square_ready, 1, ex.rank, 12);
    __syncthreads();
    if (tid == 0) {
        const float w0 = stats[0].square + stats[1].square;
        const float w1 = stats[2].square + stats[3].square;
        const float w2 = stats[4].square + stats[5].square;
        const float w3 = stats[6].square + stats[7].square;
        row_scale = 1.f / sqrtf(((w0 + w2) + (w1 + w3)) / Hidden + a.norm_eps);
    }
    __syncthreads();
    float peak = 0.f;
    hc::NormPack y{};
    if (active) {
        y = hc::norm_scale(x, w, row_scale);
        reinterpret_cast<hc::NormPack*>(a.ffn)[index] = y;
#pragma unroll
        for (int i = 0; i < hc::NormWidth; ++i) peak = fmaxf(peak, fabsf(float(y.v[i])));
    }
    peak = row_max(peak);
    if (tid == 0) {
        stats[part].peak = peak;
        ep::publish(&stats[part].peak_ready, 1);
    }
    if (tid < ep::Ranks) {
        ep::wait(ex, &stats[tid].peak_ready, 1, ex.rank, 12);
        peak = stats[tid].peak;
#pragma unroll
        for (int d = ep::Ranks / 2; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, ep::Ranks));
        if (tid == 0) {
            if (part == 0) {
                scale[row] = peak / 127.f;
                maxima[row] = peak;
            }
            row_scale = 127.f / peak;
        }
    }
    __syncthreads();
    if (active) reinterpret_cast<hc::NormBytes*>(q)[index] = hc::norm_quantize(y, row_scale);
    return true;
}

constexpr int ResidualBlocks = hc::Copies * Hidden / (Columns * Threads);
static_assert(ResidualBlocks * Columns * Threads == hc::Copies * Hidden);

__device__ inline bool collect_residual(const ep::Args& ex, const hc::Args& a, const int64_t* next) {
    const int block = int(blockIdx.x) - 2 * dense::MaxRows;
    if (block < 0 || block >= a.tokens * ResidualBlocks) return false;
    const int i = block * Threads + threadIdx.x;
    const int rank = i / Blocks % ep::Ranks;
    if (rank != ex.source) {
        const auto* src = next ? tp_attention::cache(next, rank)->post.residual : ep::peer(ex, rank)->wo.residual;
        const int local = i / (Blocks * ep::Ranks) * Blocks + i % Blocks;
        reinterpret_cast<uint4*>(a.residual)[i] = reinterpret_cast<const uint4*>(src)[next ? local : i];
    }
    return true;
}

constexpr int SharedSplits = 4;
constexpr int SharedBlocks = Shard / dense::Tile * SharedSplits;
static_assert((2 + ResidualBlocks) * dense::MaxRows == SharedBlocks);
constexpr int RouterBlocks = Blocks - SharedBlocks;
constexpr int RouterColumns = Experts / ep::Ranks / RouterBlocks;
static_assert(RouterColumns * RouterBlocks * ep::Ranks == Experts && RouterColumns <= ep::RouterExpertsPerBlock);

// While the router projects its 48 experts, four CTAs split the K dimension
// of each shared tile. Only integer partials cross the local grid barrier.
__device__ inline void project(const ep::Args& ex, const dense::SharedArgs& shared, int tokens,
                               dense::Partials& partials, int2* sums) {
    const int block = blockIdx.x;
    if (block < SharedBlocks) {
        dense::int8_project<Hidden, Shard, 1, true, 0, 4, true, Shard, SharedSplits>(
            shared.gate_up, shared.input_q, shared.input_scale, sums, tokens, partials);
        return;
    }
    const int tile = block - SharedBlocks;
    auto local = ex;
    local.scores = reinterpret_cast<float*>(partials);
    if (!ex.router_f32) ep::router_mmac<RouterColumns, true>(local, tokens, tile);
    else if (tokens == 1) ep::router_rows<1, RouterColumns, true>(local, tokens, tile);
    else ep::router_rows<dense::MaxRows, RouterColumns, true>(local, tokens, tile);
    __syncthreads();
    // The router CTAs can reuse the shared expert's LDS. Copy one pair
    // per lane to all ranks in parallel instead of issuing eight stores.
    constexpr int Pairs = RouterColumns / 2;
    static_assert(Pairs * 2 == RouterColumns && dense::MaxRows * Pairs * ep::Ranks <= Threads);
    static_assert(sizeof(partials) >= dense::MaxRows * RouterColumns * sizeof(float));
    const int tid = threadIdx.x, i = tid % (dense::MaxRows * Pairs);
    const int rank = tid / (dense::MaxRows * Pairs);
    if (tid < ep::Ranks * dense::MaxRows * Pairs && i < tokens * Pairs) {
        auto* dst = ep::peer(ex, (ex.rank + rank) % ep::Ranks)->tp.scores;
        const int col = (ex.rank * RouterBlocks + tile) * Pairs + i % Pairs;
        reinterpret_cast<float2*>(dst)[i / Pairs * (Experts / 2) + col] =
            float2{local.scores[2 * i], local.scores[2 * i + 1]};
    }
    __threadfence_system();
}

// Every rank already normalized the same BF16 input. Each CTA converts
// 64 columns locally, retaining DeepEP's scale rounding and ties-to-even.
__device__ inline void prepare_inputs(const ep::Args& ex, const dense::SharedArgs& shared, int tokens,
                                      const int2* sums, const float* maxima) {
    // Wave zero can run Sinkhorn or publish router scores independently.
    const int tid = int(threadIdx.x) - 64, block = blockIdx.x;
    if (tid < 0) return;
    if (tid >= 64 && tid < 64 + 8 * tokens) {
        const int t = (tid - 64) / 8, i = t * (Hidden / 8) + block * 8 + tid % 8;
        const float amax = maxima[t], inverse = 127.f / amax;
        if (block == 0 && tid % 8 == 0) ex.scales[t] = amax * (1.f / 127.f);
        using Input = bf16 __attribute__((ext_vector_type(8)));
        using Output = int8_t __attribute__((ext_vector_type(8)));
        const auto x = reinterpret_cast<const Input*>(ex.input)[i];
        Output q;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = quantized_byte(float(x[j]) * inverse, true);
        reinterpret_cast<Output*>(ex.dispatched)[i] = q;
    }
    // Wave one reduces four shared columns per row.
    constexpr int Width = Shard / SharedBlocks;
    static_assert(Width * SharedBlocks == Shard && Width * dense::MaxRows <= 64 && Hidden == Blocks * 64);
    if (block >= SharedBlocks || tid >= Width * tokens) return;
    const int t = tid / Width, n = block * Width + tid % Width;
    const auto* w = static_cast<const float*>(shared.gate_up.scale);
    const float x = shared.input_scale[t];
    int gate = 0, up = 0;
#pragma unroll
    for (int p = 0; p < SharedSplits; ++p) {
        const auto dot = sums[(p * dense::MaxRows + t) * Shard + n];
        gate += dot.x;
        up += dot.y;
    }
    ex.local->shared.activated[t * Shard + n] = dense::swiglu(
        dense::shared_scaled(gate, x, w[n], tokens), dense::shared_scaled(up, x, w[Shard + n], tokens));
    __threadfence_system();
}

// Slots are ordered by score, then by increasing expert ID. Six
// consecutive IDs per lane let one ballot break ties across all lanes.
__device__ inline void select(const ep::Args& ex, int row) {
    constexpr int Wave = 64, Width = Experts / Wave;
    static_assert(Width * Wave == Experts && TopK <= Wave);
    const int lane = threadIdx.x;
    if (lane >= Wave) return;
    const auto& tp = ex.local->tp;
    const auto* scores = ex.scores + row * Experts;
    int id = -1;
    float weight = 0.f, sum = 0.f;
    const bool valid = row < tp.valid;
    if (valid && ex.hash) {
        const auto token = tp.tokens[row];
        if (lane < TopK && token >= 0 && token < ex.vocab_size) {
            const int pick = ex.hash[token * TopK + lane];
            if (pick >= 0 && pick < Experts) {
                id = pick;
                weight = scores[pick];
            }
        }
#pragma unroll
        for (int k = 0; k < TopK; ++k) sum += __shfl(weight, k);
    } else if (valid) {
        float raw[Width], biased[Width];
#pragma unroll
        for (int i = 0; i < Width; ++i) {
            const int e = lane * Width + i;
            const float bias = ex.bias_bf16 ? float(static_cast<const bf16*>(ex.bias)[e])
                                            : static_cast<const float*>(ex.bias)[e];
            raw[i] = scores[e];
            biased[i] = raw[i] + bias;
        }
        unsigned picked = 0;
        for (int k = 0; k < TopK; ++k) {
            float best = -INFINITY;
#pragma unroll
            for (int i = 0; i < Width; ++i)
                if (!(picked & (1u << i))) best = fmaxf(best, biased[i]);
            best = fmaxf(best, hc::permute16<1>(best));
            best = fmaxf(best, hc::permute16<2>(best));
            best = fmaxf(best, hc::permute16<8>(best));
            best = fmaxf(best, hc::permute16<4>(best));
            best = fmaxf(best, __shfl_xor(best, 16));
            best = fmaxf(best, __shfl_xor(best, 32));
            int first = Width;
            float value = 0.f;
#pragma unroll
            for (int i = Width - 1; i >= 0; --i) {
                if (!(picked & (1u << i)) && biased[i] == best) {
                    first = i;
                    value = raw[i];
                }
            }
            const auto hits = __ballot(first < Width);
            if (!hits) break;
            const int winner = __ffsll(hits) - 1;
            const int pick = winner * Width + __shfl(first, winner);
            const float score = __shfl(value, winner);
            if (winner == lane) picked |= 1u << first;
            sum += score;
            if (k == lane) {
                id = pick;
                weight = score;
            }
        }
    }
    if (lane < TopK) {
        const int i = row * TopK + lane;
        if (ex.rank == ex.source) ex.local->ids[row][lane] = id;
        ex.return_rows[i] = id;
        ex.route_weights[i] = (weight / fmaxf(sum, 1e-20f)) * (ex.scale_in_topk ? ex.route_scale : 1.f);
    }
}

// Preserve HIPC's nibble order. The largest 5120-wide dot fits in
// INT32 with four spare low bits, removed before the FP32 scale.
__device__ inline int dot8(uint32_t word, dense::Int2 x, int acc) {
    const auto w = expert::hipc_fragment(word);
    acc = __builtin_amdgcn_sdot4(w.x, x.x, acc, false);
    return __builtin_amdgcn_sdot4(w.y, x.y, acc, false);
}

__device__ inline int dot16(expert::WeightPair w, I8x16 x, int acc) {
    return dot8(w.y, x.hi, dot8(w.x, x.lo, acc));
}

__device__ inline bf16 scaled(int dot, float input_scale, float weight_scale) {
    return bf16(((dot >> 4) * input_scale) * weight_scale);
}

__device__ inline void gate_up(const Args& a, int tokens) {
    constexpr int Packs = 5;
    static_assert(Hidden % (32 * Lanes * Packs) == 0 && Routes <= dense::WaveSize);
    const int lane = threadIdx.x % Lanes;
    const int row = threadIdx.x / Lanes;
    // One lane retains each tile's result. Drain the uncached peer stores
    // together so they don't delay the next tile's weight reads.
    static_assert(Routes * TasksPerRoute <= Blocks * Lanes);
    bf16 value{};
    bf16* dst = nullptr;
    for (int task = blockIdx.x, tile = 0; task < tokens * TopK * TasksPerRoute; task += Blocks, ++tile) {
        const int route = task / TasksPerRoute;
        const int col = (task % TasksPerRoute) * Rows + row;
        const int expert = a.expert_for(route);
        if (expert < 0) continue;
        const int token = route / TopK;
        const int index = expert * Shard + col;
        const auto* input = reinterpret_cast<const I8x16*>(a.input + token * Hidden);
        const auto* gate = static_cast<const Words*>(a.weights.w1) + index * (Hidden / 32);
        const auto* up = static_cast<const Words*>(a.weights.w3) + index * (Hidden / 32);
        const float s = a.input_scale[token];
        const float gs = float(static_cast<const bf16*>(a.weights.s1)[index]);
        const float us = float(static_cast<const bf16*>(a.weights.s3)[index]);
        int g = 0, u = 0;
        // Issue five groups of independent loads before unpacking INT4.
#pragma unroll 1
        for (int base = lane; base < Hidden / 32; base += Lanes * Packs) {
            Words wg[Packs], wu[Packs];
            I8x16 lo[Packs], hi[Packs];
#pragma unroll
            for (int i = 0; i < Packs; ++i) {
                const int k = base + i * Lanes;
                lo[i] = input[2 * k];
                hi[i] = input[2 * k + 1];
                wg[i] = gate[k];
                wu[i] = up[k];
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < Packs; ++i) {
                g = dot16(wg[i].hi, hi[i], dot16(wg[i].lo, lo[i], g));
                u = dot16(wu[i].hi, hi[i], dot16(wu[i].lo, lo[i], u));
            }
        }
        g = sum_lanes<Lanes>(g);
        u = sum_lanes<Lanes>(u);
        if (lane == tile) {
            value = dense::swiglu(scaled(g, s, gs), scaled(u, s, us));
            dst = &a.activated[route][col];
        }
    }
    if (dst) *dst = value;
    __threadfence_system();
}

// Gather all eight shards once. The 2304-channel maximum and the
// ties-to-even rounding must match expert::activate on the EP8 path.
template <bool Shared = false, bool Prefill = false>
__device__ inline void quantize(const ep::Args& ex, int route, int8_t* output, float* scale) {
    constexpr int Width = 16, Packs = Shard / Width;
    static_assert(Shard % Width == 0 && ep::Ranks * Packs <= Threads);
    struct alignas(16) Pack { bf16 x[Width]; };
    using Bytes = int8_t __attribute__((ext_vector_type(Width)));
    const int tid = threadIdx.x;
    const int src = (ex.rank + 1 + tid / Packs) % ep::Ranks;
    const int part = tid % Packs;
    Pack values;
    float amax = 0.f;
    if (tid < ep::Ranks * Packs) {
        const auto* box = ep::peer(ex, src);
        const auto* row = Shared ? box->shared.activated + route * Shard :
                          Prefill ? box->prefill.activated[route] : box->tp.activated[route];
        values = reinterpret_cast<const Pack*>(row)[part];
#pragma unroll
        for (bf16 x : values.x) amax = fmaxf(amax, fabsf(float(x)));
    }
    amax = row_max(amax);
    if (tid == 0) scale[route] = amax / 127.f;
    if (tid < ep::Ranks * Packs) {
        const float inverse = 127.f / amax;
        Bytes result;
#pragma unroll
        for (int j = 0; j < Width; ++j)
            result[j] = quantized_byte(float(values.x[j]) * inverse, true);
        reinterpret_cast<Bytes*>(output + route * Inter)[src * Packs + part] = result;
    }
}

__device__ inline void down(const Args& a, int tokens, Tile& tile) {
    // One wave per route, eight lanes per column. Each lane handles
    // nine aligned 32-channel loads, covering the full row without padding.
    constexpr int Width = dense::WaveSize / Columns, Packs = Inter / (Width * 32);
    static_assert(Columns * Width == dense::WaveSize && Inter % (Width * 32) == 0);
    const int lane = threadIdx.x % Width;
    const int col = (threadIdx.x % dense::WaveSize) / Width;
    const int n = blockIdx.x * Columns + col;
    const int slot = threadIdx.x % dense::WaveSize;
    const float scale = a.expert >= 0 ? a.activated_scale[slot] : 0.f;
    for (int route = threadIdx.x / dense::WaveSize; route < tokens * TopK; route += Threads / dense::WaveSize) {
        const int expert = a.expert_for(route);
        if (expert < 0) continue;
        const int index = expert * LocalHidden + n;
        const auto* words = static_cast<const Words*>(a.weights.w2) + index * (Inter / 32);
        const auto* input = reinterpret_cast<const I8x16*>(a.activated_q + route * Inter);
        const float ws = float(static_cast<const bf16*>(a.weights.s2)[index]);
        const float xs = __shfl(scale, route);
        Words w[Packs];
        I8x16 lo[Packs], hi[Packs];
#pragma unroll
        for (int i = 0; i < Packs; ++i) {
            const int k = lane + i * Width;
            w[i] = words[k];
            lo[i] = input[2 * k];
            hi[i] = input[2 * k + 1];
        }
        __builtin_amdgcn_sched_barrier(0);
        int dot = 0;
#pragma unroll
        for (int i = 0; i < Packs; ++i) {
            dot = dot16(w[i].lo, lo[i], dot);
            dot = dot16(w[i].hi, hi[i], dot);
        }
        dot = sum_lanes<Width>(dot);
        if (lane == 0) tile.down[route][col] = scaled(dot, xs, ws);
    }
}

__device__ inline void reduce(const ep::Args& ex, int tokens, const Tile& tile, const bf16* shared,
                              tp_attention::PostShard* next) {
    constexpr int Pairs = Columns / 2;
    const int t = threadIdx.x / Pairs, col = 2 * (threadIdx.x % Pairs);
    if (t >= tokens) return;
    hc::Pair sum{};
#pragma unroll
    for (int k = 0; k < TopK; ++k) {
        const int route = t * TopK + k;
        if (ex.return_rows[route] >= 0)
            sum = hc::add_product(hc::pair(tile.down[route] + col), ex.route_weights[route], sum);
    }
    const int local = blockIdx.x * Columns + col;
    sum = ep::add_shared(ex, hc::pair(shared + t * LocalHidden + local), sum);
    const int n = ex.rank * LocalHidden + local;
    auto* dst = ep::peer(ex, ex.source)->tp.reduced[t] + n;
    using Pair = bf16 __attribute__((ext_vector_type(2)));
    const Pair value{bf16(sum[0]), bf16(sum[1])};
    *reinterpret_cast<Pair*>(dst) = value;
    if (next) *reinterpret_cast<Pair*>(next->input + t * LocalHidden + local) = value;
    __threadfence_system();
}

}  // namespace dsv41_gfx936::routed_tp8
