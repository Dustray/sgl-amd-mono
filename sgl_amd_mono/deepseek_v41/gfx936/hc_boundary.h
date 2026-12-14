// SPDX-License-Identifier: Apache-2.0
// V4.1's attention post, FFN pre and FFN post around the K2 expert stages.
#pragma once

#include "device.h"

namespace dsv41_gfx936::hc {

constexpr int Hidden = 5120, Copies = 4, Mix = 24, Slice = 256, Slices = Hidden / Slice;

struct Args {
    const bf16 *attn, *residual_in, *norm_weight, *moe;
    const float *pre_in, *post_in, *comb_in, *fn, *scale, *base;
    float *stats, *pre_out, *post_out, *comb_out;
    bf16 *residual, *layer_out, *mix_input, *ffn;
    float eps, hc_eps, norm_eps;
    int tokens, iters;
};

__device__ inline bf16 inject(const bf16* residual, const bf16* x, const float* post,
                              const float* comb, int c, int column) {
    float value = static_cast<float>(x[column]) * post[c];
#pragma unroll
    for (int k = 0; k < Copies; ++k)
        value = fmaf(static_cast<float>(residual[k * Hidden + column]), comb[k * Copies + c], value);
    return static_cast<bf16>(value);
}

__device__ inline void attention_post(const Args& a) {
    const int tid = threadIdx.x;
    for (int task = blockIdx.x; task < a.tokens * Slices; task += Blocks) {
        const int token = task / Slices, column = task % Slices * Slice + tid;
        const bf16* in = a.residual_in + token * Copies * Hidden;
        bf16* residual = a.residual + token * Copies * Hidden;
        const float* pre = a.pre_in + token * Copies;
        const float* post = a.post_in + token * Copies;
        const float* comb = a.comb_in + token * Copies * Copies;
        const bf16* attn = a.attn + token * Hidden;
        float value = 0;
        for (int c = 0; c < Copies; ++c) {
            const bf16 v = inject(in, attn, post, comb, c, column);
            residual[c * Hidden + column] = v;
            value = fmaf(pre[c], static_cast<float>(v), value);
        }
        a.mix_input[token * Hidden + column] = static_cast<bf16>(value);
    }
}

__device__ inline void partials(const Args& a) {
    constexpr int Width = 32, Groups = Threads / Width;
    const int lane = threadIdx.x % Width, group = threadIdx.x / Width;
    constexpr int PerSlice = 512, Partitions = Copies * Hidden / PerSlice;
    for (int task = blockIdx.x; task < a.tokens * Partitions; task += Blocks) {
        const int t = task / Partitions, begin = task % Partitions * PerSlice;
        const bf16* in = a.residual + t * Copies * Hidden + begin;
        for (int mix = group; mix <= Mix; mix += Groups) {
            const float* weight = a.fn + min(mix, Mix - 1) * Copies * Hidden + begin;
            float value = 0.f;
            for (int i = lane; i < PerSlice; i += Width) {
                const float v = static_cast<float>(in[i]);
                value = fmaf(v, mix == Mix ? v : weight[i], value);
            }
            value = sum_lanes<Width>(value);
            if (lane == 0) a.stats[task * (Mix + 1) + mix] = value;
        }
    }
}

__device__ inline float four_sum(const float* v, int stride) {
    return (v[0] + v[stride]) + (v[2 * stride] + v[3 * stride]);
}

__device__ inline void coefficients(const Args& a) {
    constexpr int Width = 32, Groups = Threads / Width;
    constexpr int Partitions = Copies * Hidden / 512;
    const int t = blockIdx.x, lane = threadIdx.x % Width, group = threadIdx.x / Width;
    if (t >= a.tokens) return;
    __shared__ float totals[Mix + 1];
    for (int m = group; m <= Mix; m += Groups) {
        float v = 0.f;
        for (int p = lane; p < Partitions; p += Width)
            v += a.stats[(t * Partitions + p) * (Mix + 1) + m];
        v = sum_lanes<Width>(v);
        if (lane == 0) totals[m] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float inv = 1.f / sqrtf(totals[Mix] * (1.f / (Copies * Hidden)) + a.eps);
        for (int i = 0; i < Copies; ++i) {
            const float pre = fmaf(totals[i] * inv, a.scale[0], a.base[i]);
            const float post = fmaf(totals[Copies + i] * inv, a.scale[1], a.base[Copies + i]);
            a.pre_out[t * Copies + i] = 1.f / (1.f + expf(-pre)) + a.hc_eps;
            a.post_out[t * Copies + i] = 2.f / (1.f + expf(-post));
        }
        float mat[Copies * Copies];
        for (int i = 0; i < Copies * Copies; ++i) {
            const int j = 2 * Copies + i;
            mat[i] = fmaf(totals[j] * inv, a.scale[2], a.base[j]);
        }
        for (int i = 0; i < Copies; ++i) {
            float* row = mat + i * Copies;
            const float top = fmaxf(fmaxf(row[0], row[1]), fmaxf(row[2], row[3]));
            for (int j = 0; j < Copies; ++j) row[j] = expf(row[j] - top);
            const float denom = four_sum(row, 1);
            for (int j = 0; j < Copies; ++j) row[j] = row[j] / denom + a.hc_eps;
        }
        for (int step = 0; step < a.iters; ++step) {
            if (step != 0) {
                for (int i = 0; i < Copies; ++i) {
                    float* row = mat + i * Copies;
                    const float inv = 1.f / (four_sum(row, 1) + a.hc_eps);
                    for (int j = 0; j < Copies; ++j) row[j] *= inv;
                }
            }
            for (int j = 0; j < Copies; ++j) {
                const float inv = 1.f / (four_sum(mat + j, Copies) + a.hc_eps);
                for (int i = 0; i < Copies; ++i) mat[i * Copies + j] *= inv;
            }
        }
        for (int i = 0; i < Copies * Copies; ++i)
            a.comb_out[t * Copies * Copies + i] = mat[i];
    }
}

__device__ inline void normalize(const Args& a) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= a.tokens) return;
    const bf16* in = a.mix_input + t * Hidden;
    bf16* out = a.ffn + t * Hidden;
    __shared__ float parts[Threads / 64];
    float sq = 0.f;
    for (int col = tid; col < Hidden; col += Threads) {
        const float x = static_cast<float>(in[col]);
        sq = fmaf(x, x, sq);
    }
    sq = sum_lanes<64>(sq);
    if (tid % 64 == 0) parts[tid / 64] = sq;
    __syncthreads();
    const float inv = rsqrtf(four_sum(parts, 1) * (1.f / Hidden) + a.norm_eps);
    for (int col = tid; col < Hidden; col += Threads)
        out[col] = static_cast<bf16>((static_cast<float>(in[col]) * inv) * static_cast<float>(a.norm_weight[col]));
}

__device__ inline void expert_post(const Args& a) {
    const int tid = threadIdx.x;
    for (int task = blockIdx.x; task < a.tokens * Slices; task += Blocks) {
        const int t = task / Slices, col = task % Slices * Slice + tid;
        const bf16* in = a.residual + t * Copies * Hidden;
        bf16* out = a.layer_out + t * Copies * Hidden;
        for (int c = 0; c < Copies; ++c)
            out[c * Hidden + col] = inject(in, a.moe + t * Hidden, a.post_out + t * Copies,
                                          a.comb_out + t * Copies * Copies, c, col);
    }
}

}  // namespace dsv41_gfx936::hc
