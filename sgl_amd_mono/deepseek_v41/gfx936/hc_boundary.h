// SPDX-License-Identifier: Apache-2.0
// The pending post and the following pre share one read of the four HC streams.
#pragma once

#include "device.h"

namespace dsv41_gfx936::hc {

constexpr int Hidden = 5120, Copies = 4, Mix = 24, Slice = 64, Slices = Hidden / Slice;
constexpr int Stats = Slices * (Mix + 1);
static_assert(Slices == Blocks);

struct Args {
    const bf16 *attn, *residual_in, *norm_weight;
    const float *pre_in, *post_in, *comb_in, *fn, *scale, *base;
    float *stats, *pre_out, *post_out, *comb_out;
    bf16 *residual, *layer_out, *mix_input, *ffn;
    float eps, hc_eps, norm_eps;
    int tokens, iters;
};

using Pair = float __attribute__((ext_vector_type(2)));
using Quad = float __attribute__((ext_vector_type(4)));

__device__ inline Pair add_product(Pair v, float c, Pair y) {
    const Pair w{c, c};
    Pair out;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(w), "v"(v), "v"(y));
    return out;
}

__device__ inline Pair pair(const bf16* x) {
    return {static_cast<float>(x[0]), static_cast<float>(x[1])};
}

template <typename Stream, typename Coefficient>
__device__ inline Pair inject(Pair x, float post, Stream stream, Coefficient comb) {
    // DTK rounds the first residual product before adding x * post.
    Pair value = add_product(x, post, stream(0) * comb(0));
#pragma unroll
    for (int k = 1; k < Copies; ++k) value = add_product(stream(k), comb(k), value);
    return value;
}

__device__ inline Pair inject(const bf16* residual, Pair x, const float* post, const float* comb, int c) {
    return inject(x, post[c], [&](int k) { return pair(residual + k * Hidden); },
                  [&](int k) { return comb[k * Copies + c]; });
}

enum class Partials { Fused, Materialize, Stats };

template <typename Read>
__device__ inline float squared_norm(int lane, bool pending, Read read) {
    float total = 0.f;
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // DTK walks pairs for a pending post and groups of eight otherwise.
            const int k = pending ? 16 * i + (lane % 8) * 2 : 2 * i + (lane % 8) * 8;
            const Pair v = read(c, k);
            sq += v[0] * v[0];
            sq += v[1] * v[1];
        }
        total += sum_lanes<8>(sq);
    }
    return total;
}

// Eight CTAs share a 64-column slice. Keep the same FP32 MMAC order for
// all four streams, even when the statistics are stored rank-locally.
template <int Columns>
struct Shard {
    static constexpr int Parts = Slice / Columns, Outputs = Mix / Parts;
    static_assert(Parts * Outputs == Mix && Outputs <= 4);
    Pair weights[Copies][Slice / 8];

    __device__ void prefetch(const float* fn, int part) {
        const int lane = threadIdx.x;
        if (lane >= 64) return;
        const int m = part * Outputs + min(lane % 16, Outputs - 1);
        const auto* w = fn + m * Copies * Hidden + 2 * (lane / 16);
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
#pragma unroll
            for (int i = 0; i < Slice; i += 8)
                weights[c][i / 8] = *reinterpret_cast<const Pair*>(w + c * Hidden + i);
        }
    }

    template <int Stride = Stats>
    __device__ void partials(const bf16* residual, float* stats, int part, int tokens, bool pending) const {
        const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
        if (wave == 0) {
            const int row = lane % 16, depth = lane / 16;
            const auto* x = residual + min(row, tokens - 1) * Copies * Hidden + 2 * depth;
            Quad sum{};
#pragma unroll
            for (int c = 0; c < Copies; ++c) {
#pragma unroll
                for (int i = 0; i < Slice; i += 8)
                    sum = __builtin_hcu_mmac_16x16x8_f32(pair(x + c * Hidden + i), weights[c][i / 8], sum);
            }
            if (row < tokens && depth < Outputs) stats[row * Stride + part * Outputs + depth] = sum[0];
        } else if (wave == 2 && part < tokens && lane < 8) {
            const float total = squared_norm(lane, pending, [&](int c, int k) {
                return pair(residual + (part * Copies + c) * Hidden + k);
            });
            if (lane == 0) stats[part * Stride + Mix] = total;
        }
    }
};

// One CTA per 64 hidden columns. The two FP32 MMAC waves reproduce DTK's
// 16x32 tile and visit the four stream slices in the same accumulator.
template <Partials Mode = Partials::Fused>
__device__ inline void partials(const Args& a, bf16* aux = nullptr, int aux_stride = 0) {
    if (!a.tokens) return;
    __shared__ bf16 tile[Copies][6][Slice];
    // In BS1 split mode CTA 0 normalizes QKV. The fourth waves in CTAs
    // 1..3 cover its two MMAC waves and norm reduction without a second pass.
    const int tid = threadIdx.x, block = blockIdx.x;
    const bool cover = Mode == Partials::Stats && block >= 1 && block <= 3;
    const bool spare = cover && tid / 64 == 3;
    const int slice = spare ? 0 : block, start = slice * Slice;
    const int t = tid / (Slice / 2), col = 2 * (tid % (Slice / 2));
    const int wave = spare ? block - 1 : tid / 64, lane = tid % 64;
    // Issue the two MMAC waves' weight reads before forming the residual tile.
    Pair weights[Copies][Slice / 8];
    if (Mode != Partials::Materialize && wave < 2) {
        const int m = min(wave * 16 + lane % 16, Mix - 1);
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            const float* src = a.fn + (m * Copies + c) * Hidden + start;
#pragma unroll
            for (int offset = 0; offset < Slice; offset += 8)
                weights[c][offset / 8] = *reinterpret_cast<const Pair*>(src + offset + 2 * (lane / 16));
        }
    }
    if (Mode == Partials::Stats) {
        if (t == 0 || (cover && t == 1)) {
#pragma unroll
            for (int c = 0; c < Copies; ++c) {
                const auto* src = a.residual + c * Hidden + (t == 0 ? start : 0) + col;
                tile[c][t][col] = src[0];
                tile[c][t][col + 1] = src[1];
            }
        }
    } else if (t < a.tokens) {
        const bf16* r = a.residual_in + t * Copies * Hidden + start + col;
        const Pair x = a.attn ? pair(a.attn + t * Hidden + start + col) : Pair{};
        Pair mixed{}, total{};
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
            const Pair v = a.attn ? inject(r, x, a.post_in + t * Copies, a.comb_in + t * Copies * Copies, c)
                                  : pair(r + c * Hidden);
            const bf16 v0 = static_cast<bf16>(v[0]), v1 = static_cast<bf16>(v[1]);
            if (Mode == Partials::Fused) {
                tile[c][t][col] = v0;
                tile[c][t][col + 1] = v1;
            }
            bf16* dst = a.residual + (t * Copies + c) * Hidden + start + col;
            dst[0] = v0;
            dst[1] = v1;
            const Pair rounded{static_cast<float>(v0), static_cast<float>(v1)};
            if (aux) total += rounded;
            if (a.pre_in) mixed = add_product(rounded, a.pre_in[t * Copies + c], mixed);
            else if (c == 0) mixed = rounded;
        }
        a.mix_input[t * Hidden + start + col] = static_cast<bf16>(mixed[0]);
        a.mix_input[t * Hidden + start + col + 1] = static_cast<bf16>(mixed[1]);
        if (aux) {
            aux[t * aux_stride + start + col] = bf16(total[0] * .25f);
            aux[t * aux_stride + start + col + 1] = bf16(total[1] * .25f);
        }
    }
    if (Mode == Partials::Materialize) return;
    __syncthreads();
    if (wave < 2) {
        const int row = lane % 16;
        Quad sum{};
#pragma unroll
        for (int c = 0; c < Copies; ++c) {
#pragma unroll
            for (int offset = 0; offset < Slice; offset += 8) {
                const int k = offset + 2 * (lane / 16);
                const Pair v = row < a.tokens ? pair(tile[c][row + spare] + k) : Pair{};
                sum = __builtin_hcu_mmac_16x16x8_f32(v, weights[c][offset / 8], sum);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mix = wave * 16 + lane / 16 + 4 * i;
            if (row < a.tokens && mix < Mix)
                a.stats[(row * Slices + slice) * (Mix + 1) + mix] = sum[i];
        }
    } else if (wave == 2 && lane / 8 < a.tokens) {
        const int row = lane / 8;
        const float total = squared_norm(lane, a.attn != nullptr,
                                         [&](int c, int k) { return pair(tile[c][row + spare] + k); });
        if (lane % 8 == 0) a.stats[(row * Slices + slice) * (Mix + 1) + Mix] = total;
    }
}

// A full-wave Triton sum reduces the four rows of 16 lanes separately.
__device__ inline float wave_sum(float x) {
    x = sum_lanes<16>(x);
    x += __shfl_xor(x, 16);
    return x + __shfl_xor(x, 32);
}

__device__ inline float reduce_slices(const float* v, int m, int lane) {
    const auto get = [&](int s) { return s < Slices ? v[s * (Mix + 1) + m] : 0.f; };
    if (m == Mix) return wave_sum(get(lane)) + wave_sum(get(64 + lane));
    const int width = m < 8 ? 32 : 16;
    float total[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        int i = w * width + lane % width;
        float x = get(i);
        if (width == 16) x += get(i + 64);
        total[w] = width == 32 ? sum_lanes<32>(x) : sum_lanes<16>(x);
    }
    return (total[0] + total[2]) + (total[1] + total[3]);
}

__device__ inline float triton_exp(float x) {
    return exp2f(x * 1.4426950408889634f);
}

__device__ inline float logits(const Args& a, int t) {
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const float* stats = a.stats + t * Stats;
    __shared__ float totals[Mix + 1];
    const int j = tid / 32, k = 8 + tid / 16;
    const float pre_post = reduce_slices(stats, j, lane);
    const float mix = reduce_slices(stats, k, lane);
    if (tid % 32 == 0) totals[j] = pre_post;
    if (tid % 16 == 0) totals[k] = mix;
    if (wave == 0) {
        const float sq = reduce_slices(stats, Mix, lane);
        if (lane == 0) totals[Mix] = sq;
    }
    __syncthreads();
    if (tid >= 16) return 0.f;
    const float inv = 1.f / __builtin_amdgcn_sqrtf(totals[Mix] * (1.f / (Copies * Hidden)) + a.eps);
    const auto logit = [&](int i, int k) { return fmaf(totals[i] * inv, a.scale[k], a.base[i]); };
    if (tid < Copies) {
        const float pre = logit(tid, 0), post = logit(Copies + tid, 1);
        a.pre_out[t * Copies + tid] = 1.f / (1.f + triton_exp(-pre)) + a.hc_eps;
        a.post_out[t * Copies + tid] = 2.f / (1.f + triton_exp(-post));
    }
    return logit(2 * Copies + tid, 2);
}

// gfx936 DPP swaps pairs inside each quad, or rotates a 16-lane row
// by whole quads. A four-lane rotation is used only after pairing halves.
template <int Gap, bool Dpp = true>
__device__ inline float permute16(float x) {
    static_assert(Gap == 1 || Gap == 2 || Gap == 4 || Gap == 8);
    if constexpr (!Dpp) return __shfl_xor(x, Gap);
    constexpr int Op = Gap == 1 ? 0xb1 : Gap == 2 ? 0x4e : 0x120 + Gap;
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), Op, 15, 15, false));
}

template <bool Draft = false, bool Dpp = false>
__device__ inline void sinkhorn(const Args& a, int t, float v) {
    const int tid = threadIdx.x;
    if (tid >= 16) return;
    auto row_sum = [](float x) {
        x += permute16<2, Dpp>(x);
        return x + permute16<1, Dpp>(x);
    };
    float top = fmaxf(v, permute16<2, Dpp>(v));
    top = fmaxf(top, permute16<1, Dpp>(top));
    v = Draft ? expf(v - top) : triton_exp(v - top);
    v = v / row_sum(v) + a.hc_eps;
    for (int step = 0; step < a.iters; ++step) {
        if (step) v /= row_sum(v) + a.hc_eps;
        const float half = v + permute16<8, Dpp>(v);
        v /= (half + permute16<4, Dpp>(half)) + a.hc_eps;
    }
    a.comb_out[t * Copies * Copies + tid] = v;
}

constexpr int NormWidth = 8;
struct alignas(8) NormPack { bf16 v[NormWidth]; };
using NormBytes = int8_t __attribute__((ext_vector_type(NormWidth)));

template <int Packs>
__device__ inline float norm_squares(const NormPack (&x)[Packs]) {
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < NormWidth; ++i) {
        float partial = 0.f;
#pragma unroll
        for (int j = 0; j < Packs; ++j) {
            const float value = static_cast<float>(x[j].v[i]);
            partial += value * value;
        }
        sq += partial;
    }
    // Match wave_sum's addition order. Pairing opposite halves first
    // makes the second DPP rotation equivalent to an XOR by four.
    sq += permute16<8>(sq);
    sq += permute16<4>(sq);
    sq += permute16<2>(sq);
    sq += permute16<1>(sq);
    return sq + __shfl_xor(sq, 16);
}

__device__ inline NormPack norm_scale(NormPack x, NormPack weight, float inv) {
    NormPack y;
#pragma unroll
    for (int i = 0; i < NormWidth; ++i)
        y.v[i] = static_cast<bf16>((static_cast<float>(x.v[i]) * inv) * static_cast<float>(weight.v[i]));
    return y;
}

__device__ inline NormBytes norm_quantize(NormPack x, float inverse) {
    NormBytes y;
#pragma unroll
    for (int i = 0; i < NormWidth; ++i) {
        const float scaled = float(x.v[i]) * inverse;
        // The row scale bounds the magnitude at 127. Truncating
        // twice the value preserves half ties away from zero.
        const int twice = static_cast<int>(scaled + scaled);
        y[i] = static_cast<int8_t>((twice + (twice >= 0)) >> 1);
    }
    return y;
}

__device__ inline void normalize(const Args& a, int8_t* q = nullptr, float* scale = nullptr,
                                 float* maxima = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= a.tokens) return;
    constexpr int Vec = NormWidth, Packs = (Hidden / Vec + Threads - 1) / Threads;
    const auto* in = reinterpret_cast<const NormPack*>(a.mix_input + t * Hidden);
    const auto* weight = reinterpret_cast<const NormPack*>(a.norm_weight);
    auto* out = reinterpret_cast<NormPack*>(a.ffn + t * Hidden);
    __shared__ float parts[Threads / 64];
    NormPack x[Packs], w[Packs];
#pragma unroll
    for (int j = 0; j < Packs; ++j) {
        const int idx = j * Threads + tid;
        x[j] = idx < Hidden / Vec ? in[idx] : NormPack{};
        w[j] = idx < Hidden / Vec ? weight[idx] : NormPack{};
    }
    float sq = norm_squares(x);
    sq += __shfl_xor(sq, 32);
    if (tid % 64 == 0) parts[tid / 64] = sq;
    __syncthreads();
    const float sum = (parts[0] + parts[2]) + (parts[1] + parts[3]);
    const float inv = 1.f / sqrtf(sum / Hidden + a.norm_eps);
    float maxima_by_lane[Vec]{};
#pragma unroll
    for (int j = 0; j < Packs; ++j) {
        const int idx = j * Threads + tid;
        if (idx >= Hidden / Vec) continue;
        const auto y = norm_scale(x[j], w[j], inv);
        out[idx] = y;
        if (q) {
            x[j] = y;
#pragma unroll
            for (int i = 0; i < Vec; ++i)
                maxima_by_lane[i] = fmaxf(maxima_by_lane[i], fabsf(float(y.v[i])));
        }
    }
    if (q) {
        float amax = 0.f;
#pragma unroll
        for (float peak : maxima_by_lane) amax = fmaxf(amax, peak);
        amax = fmaxf(amax, permute16<8>(amax));
        amax = fmaxf(amax, permute16<4>(amax));
        amax = fmaxf(amax, permute16<2>(amax));
        amax = fmaxf(amax, permute16<1>(amax));
        amax = fmaxf(amax, __shfl_xor(amax, 16));
        amax = fmaxf(amax, __shfl_xor(amax, 32));
        amax = reduce_wave_maxima(amax);
        if (tid == 0) {
            scale[t] = amax / 127.f;
            if (maxima) maxima[t] = amax;
        }
        const float inverse = 127.f / amax;
#pragma unroll
        for (int j = 0; j < Packs; ++j) {
            const int idx = j * Threads + tid;
            if (idx >= Hidden / Vec) continue;
            reinterpret_cast<NormBytes*>(q + t * Hidden)[idx] = norm_quantize(x[j], inverse);
        }
    }
}

__device__ inline void expert_post(const Args& a, int t, int col, Pair moe) {
    const bf16* in = a.residual + t * Copies * Hidden + col;
    bf16* out = a.layer_out + t * Copies * Hidden + col;
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
        const Pair v = inject(in, moe, a.post_out + t * Copies, a.comb_out + t * Copies * Copies, c);
        // DTK's standalone hc_post truncates at materialization. Its
        // deferred post/pre kernel rounds to nearest in partials() above.
        out[c * Hidden] = __builtin_bit_cast(bf16, uint16_t(__float_as_uint(v[0]) >> 16));
        out[c * Hidden + 1] = __builtin_bit_cast(bf16, uint16_t(__float_as_uint(v[1]) >> 16));
    }
}

}  // namespace dsv41_gfx936::hc
