// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>

#include "device.h"

namespace dsv41_gfx936::dense {

using Int4 = int __attribute__((ext_vector_type(4)));
constexpr int Hidden = 5120, Inter = 2304, MaxRows = 6;
constexpr int WaveSize = 64, Tile = 16, Waves = Blocks * (Threads / WaveSize);

__device__ inline int wave_index() { return (threadIdx.x / WaveSize) * Blocks + blockIdx.x; }

__device__ inline bf16 swiglu(bf16 gate, bf16 up) {
    constexpr float Limit = 10.f;
    const float g = fminf(static_cast<float>(gate), Limit);
    const float u = fminf(fmaxf(static_cast<float>(up), -Limit), Limit);
    const bf16 silu = static_cast<bf16>(g / (1.f + expf(-g)));
    return static_cast<bf16>(static_cast<float>(silu) * u);
}

// K2 uses two waves per 32 output columns. The second wave stores its
// INT32 partial in LDS, so the reduction adds no FP32 rounding.
using Partials = int[2][MaxRows][2 * Tile];

template <int K, int N, int Tiles, bool SwiGLU = false>
__device__ void int8_project(Projection p, const int8_t* x, const float* scale, bf16* out, int tokens,
                              Partials& partials) {
    static_assert(N % (Tile * Tiles) == 0);
    constexpr int Jobs = N / (Tile * Tiles);
    static_assert(K % 128 == 0 && Jobs % 2 == 0 && Jobs <= 2 * Blocks && Tiles == (SwiGLU ? 1 : 2));
    const int lane = threadIdx.x % WaveSize;
    const int column = lane % Tile, depth = lane / Tile;
    const int slot = threadIdx.x / (2 * WaveSize), half = (threadIdx.x / WaveSize) % 2;
    const auto* input = reinterpret_cast<const I8x16*>(x + (column < tokens ? column : 0) * K);
    const auto* ws = static_cast<const float*>(p.scale);
    const int tile = 2 * blockIdx.x + slot;
    if (tile >= Jobs) return;
    const int n0 = tile * Tile * Tiles + column;
    const auto* gate = reinterpret_cast<const I8x16*>(static_cast<const int8_t*>(p.weight) + n0 * K);
    const auto* up = SwiGLU ? gate + N * (K / 16) : nullptr;
    Int4 accum[Tiles]{}, other[Tiles]{};
#pragma unroll 4
    for (int i = 0; i < K / 128; ++i) {
        const int k = half * (K / 32) + depth + 4 * i;
        const auto a = input[k];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int index = t * Tile * (K / 16) + k;
            const auto w = gate[index];
            accum[t] = __builtin_hcu_mmac_i32_16x16x32_i8(w.lo, a.lo, accum[t]);
            accum[t] = __builtin_hcu_mmac_i32_16x16x32_i8(w.hi, a.hi, accum[t]);
            if constexpr (SwiGLU) {
                const auto u = up[index];
                other[t] = __builtin_hcu_mmac_i32_16x16x32_i8(u.lo, a.lo, other[t]);
                other[t] = __builtin_hcu_mmac_i32_16x16x32_i8(u.hi, a.hi, other[t]);
            }
        }
    }
    if (half) {
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = depth + 4 * i;
                if (row >= tokens) continue;
                auto* ptr = partials[slot][row];
                ptr[t * Tile + column] = accum[t][i];
                if constexpr (SwiGLU) ptr[Tile + column] = other[t][i];
            }
        }
    }
    __syncthreads();
    if (half) return;
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        const int n = n0 + t * Tile;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = depth + 4 * i;
            if (row < tokens) {
                const auto* ptr = partials[slot][row];
                accum[t][i] += ptr[t * Tile + column];
                if constexpr (SwiGLU) other[t][i] += ptr[Tile + column];
                // LightOp scales the accumulator first for 1–4 shared-expert rows.
                auto rescale = [&](int dot, int col) {
                    if constexpr (SwiGLU || K == Inter) {
                        if (tokens <= 4) return bf16((dot * scale[row]) * ws[col]);
                    }
                    return bf16(dot * (scale[row] * ws[col]));
                };
                bf16 value = rescale(accum[t][i], n);
                if constexpr (SwiGLU) {
                    const bf16 up_value = rescale(other[t][i], N + n);
                    value = swiglu(value, up_value);
                }
                out[row * N + n] = value;
            }
        }
    }
}

struct SharedArgs {
    const bf16* input;
    const int8_t* input_q;
    const float* input_scale;
    Projection gate_up, down;
    bf16 *activated, *output;
    int8_t* activated_q;
    float* activated_scale;
    int tokens;
};

__device__ inline void shared_activate(const SharedArgs& a) {
    const int token = blockIdx.x;
    if (token < a.tokens)
        quantize_row<Inter>(a.activated + token * Inter, a.activated_q + token * Inter,
                            a.activated_scale + token, true);
}

inline void check(const at::Tensor& x, const at::Tensor& v, at::ScalarType dtype, at::IntArrayRef shape,
                  bool contiguous = true) {
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == dtype && v.sizes() == shape
                && (!contiguous || v.is_contiguous()), "Invalid gfx936 dense operand, expected ", dtype, " ", shape);
}

}  // namespace dsv41_gfx936::dense
