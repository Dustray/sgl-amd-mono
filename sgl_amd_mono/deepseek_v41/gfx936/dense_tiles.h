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

// Keep the split-K reduction in INT32. The four-wave BS1 path reuses
// rows 0 through 2 of the first slot for its three partials.
using Partials = int[2][MaxRows][2 * Tile];

template <int K, int N, int Tiles, bool SwiGLU = false, int FirstBlock = 0, int Split = 2, bool Packed = false>
__device__ void int8_project(Projection p, const int8_t* x, const float* scale, bf16* out, int tokens,
                              Partials& partials) {
    static_assert(N % (Tile * Tiles) == 0);
    constexpr int Jobs = N / (Tile * Tiles);
    constexpr int Slots = Threads / (Split * WaveSize);
    static_assert(Split == 2 || Split == 4);
    static_assert(K % (64 * Split) == 0 && Jobs % Slots == 0 && Jobs <= Slots * (Blocks - FirstBlock));
    static_assert(Tiles == (SwiGLU ? 1 : 2) && Split <= MaxRows);
    const int lane = threadIdx.x % WaveSize;
    const int column = lane % Tile, depth = lane / Tile;
    const int slot = threadIdx.x / (Split * WaveSize), part = (threadIdx.x / WaveSize) % Split;
    const auto* input = reinterpret_cast<const I8x16*>(x + (column < tokens ? column : 0) * K);
    const auto* ws = static_cast<const float*>(p.scale);
    const int tile = Slots * (int(blockIdx.x) - FirstBlock) + slot;
    if (tile < 0 || tile >= Jobs) return;
    const int n0 = tile * Tile * Tiles + column;
    const int weight_offset = Packed ? (n0 - column) * (K / 16) + column * 4 + depth : n0 * (K / 16);
    const auto* gate = static_cast<const I8x16*>(p.weight) + weight_offset;
    const auto* up = SwiGLU ? gate + N * (K / 16) : nullptr;
    Int4 accum[Tiles]{}, other[Tiles]{};
#pragma unroll 4
    for (int i = 0; i < K / (64 * Split); ++i) {
        const int k = part * (K / (16 * Split)) + depth + 4 * i;
        const auto a = input[k];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int index = t * Tile * (K / 16) + (Packed ? (k - depth) * Tile : k);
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
    if (part) {
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = depth + 4 * i;
                if (row >= tokens) continue;
                auto* ptr = Split == 2 ? partials[slot][row] : partials[0][part - 1];
                ptr[t * Tile + column] = accum[t][i];
                if constexpr (SwiGLU) ptr[Tile + column] = other[t][i];
            }
        }
    }
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        const int n = n0 + t * Tile;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = depth + 4 * i;
            if (row < tokens) {
#pragma unroll
                for (int p = 1; p < Split; ++p) {
                    const auto* ptr = Split == 2 ? partials[slot][row] : partials[0][p - 1];
                    accum[t][i] += ptr[t * Tile + column];
                    if constexpr (SwiGLU) other[t][i] += ptr[Tile + column];
                }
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

__device__ inline void shared_activate(const SharedArgs& a, int token) {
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
