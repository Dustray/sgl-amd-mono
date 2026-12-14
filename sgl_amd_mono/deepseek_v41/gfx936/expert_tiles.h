// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dense_tiles.h"

namespace dsv41_gfx936::expert {

constexpr int Hidden = 5120, Inter = 2304, LocalExperts = 384 / 8;
constexpr float SwiGluLimit = 10.0f;


struct Args {
    const int8_t* input;
    const float* input_scale;
    const int* counts;
    Projection gate_up, down;
    int capacity;
    int *active_count, *tile_count, *active_rows, *tile_rows;
    bf16* activated;
    float* activated_scale;
    int8_t* activated_q;
    bf16* output;
    int64_t* timeline;
    dense::SharedArgs shared;
    const int* output_rows = nullptr;
};

__device__ inline int signed_bytes(uint32_t nibbles) {
    return static_cast<int>(nibbles | ((nibbles & 0x08080808u) * 30u));
}

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
constexpr int WaveSize = 64, MatrixRows = 16, MatrixCols = 16, MatrixDepth = 32;
constexpr int WaveCount = Blocks * Threads / WaveSize;

// HIPC stores each group of eight K values in one word. Decode its
// high and low nibbles into the two INT8 dwords of the MMAC fragment.
template <int N, int K>
__device__ Int2 hipc_fragment(const Projection& p, int expert, int n, int k) {
    const int local = n % 32;
    const int physical_n = ((local >> 1) & 3) * 8 + (local >> 3) * 2 + (local & 1);
    const auto* weights = static_cast<const uint8_t*>(p.weight) + expert * (N * (K / 2));
    const int offset = (((k / 8 * (N / 32) + n / 32) * 4 + (k % 8) / 2) * 32
                        + physical_n) * 8 + (k & 1) * 4;
    const uint32_t word = *reinterpret_cast<const uint32_t*>(weights + offset);
    return {signed_bytes((word >> 4) & 0x0f0f0f0fu), signed_bytes(word & 0x0f0f0f0fu)};
}

template <int N>
__device__ float channel_scale(const Projection& p, int expert, int channel) {
    return static_cast<const float*>(p.scale)[expert * N + channel] * 16.0f;
}

__device__ inline void make_work(const Args& a) {
    const int block = blockIdx.x;
    if (block == 0) {
        int rows = 0, tiles = 0;
        for (int expert = 0; expert < LocalExperts; ++expert) {
            const int m = min(max(a.counts[expert], 0), a.capacity);
            for (int i = threadIdx.x; i < m; i += Threads) {
                a.active_rows[rows + i] = expert * a.capacity + i;
                if (i % MatrixRows == 0)
                    a.tile_rows[tiles + i / MatrixRows] = expert * a.capacity + i;
            }
            rows += m;
            tiles += (m + MatrixRows - 1) / MatrixRows;
        }
        if (threadIdx.x == 0) {
            *a.active_count = rows;
            *a.tile_count = tiles;
        }
    }
}

__device__ inline void gate_up(const Args& a) {
    const int block = blockIdx.x;
    const int wave = block * (Threads / WaveSize) + threadIdx.x / WaveSize;
    const int column = threadIdx.x % MatrixCols;
    const int depth = (threadIdx.x % WaveSize) / MatrixCols;
    const int tiles = *a.tile_count;
    // Reuse one activation fragment across multiple output tiles in each wave.
    constexpr int UpTileGroup = 2, UpTiles = Inter / (UpTileGroup * MatrixCols);
    for (int task = wave; task < tiles * UpTiles; task += WaveCount) {
        const int base = a.tile_rows[task / UpTiles];
        const int expert = base / a.capacity;
        const int valid = min(MatrixRows, min(a.counts[expert], a.capacity) - base % a.capacity);
        const int n0 = (task % UpTiles) * UpTileGroup * MatrixCols + column;
        const int input_row = column < valid ? base + column : base;
        const auto* input = reinterpret_cast<const Int2*>(a.input + input_row * static_cast<int64_t>(Hidden));
        Int4 gate[UpTileGroup]{}, up[UpTileGroup]{};
        for (int k = depth; k < Hidden / 8; k += MatrixDepth / 8) {
            const Int2 x = column < valid ? input[k] : Int2{};
#pragma unroll
            for (int tile = 0; tile < UpTileGroup; ++tile) {
                const int n = n0 + tile * MatrixCols;
                const Int2 wg = hipc_fragment<2 * Inter, Hidden>(a.gate_up, expert, n, k);
                const Int2 wu = hipc_fragment<2 * Inter, Hidden>(a.gate_up, expert, Inter + n, k);
                gate[tile] = __builtin_hcu_mmac_i32_16x16x32_i8(wg, x, gate[tile]);
                up[tile] = __builtin_hcu_mmac_i32_16x16x32_i8(wu, x, up[tile]);
            }
        }
#pragma unroll
        for (int tile = 0; tile < UpTileGroup; ++tile) {
            const int n = n0 + tile * MatrixCols;
            const float gs = channel_scale<2 * Inter>(a.gate_up, expert, n);
            const float us = channel_scale<2 * Inter>(a.gate_up, expert, Inter + n);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = depth + 4 * i;
                if (token < valid) {
                    const float xs = a.input_scale[base + token];
                    const bf16 gate_value = static_cast<bf16>((gate[tile][i] * xs) * gs);
                    const bf16 up_value = static_cast<bf16>((up[tile][i] * xs) * us);
                    const float g = fminf(static_cast<float>(gate_value), SwiGluLimit);
                    const float u = fminf(fmaxf(static_cast<float>(up_value), -SwiGluLimit), SwiGluLimit);
                    const bf16 silu = static_cast<bf16>(g / (1.0f + expf(-g)));
                    a.activated[(base + token) * Inter + n] = static_cast<bf16>(static_cast<float>(silu) * u);
                }
            }
        }
    }
}

__device__ inline void activate(const Args& a) {
    const int block = blockIdx.x;
    const int active = *a.active_count;
    for (int i = block; i < active; i += Blocks) {
        const int row = a.active_rows[i];
        quantize(a.activated + row * Inter, a.activated_q + row * Inter,
                 Inter, a.activated_scale + row, true);
        __syncthreads();
    }
}

__device__ inline void down(const Args& a) {
    const int block = blockIdx.x;
    const int wave = block * (Threads / WaveSize) + threadIdx.x / WaveSize;
    const int column = threadIdx.x % MatrixCols;
    const int depth = (threadIdx.x % WaveSize) / MatrixCols;
    const int tiles = *a.tile_count;
    constexpr int DownTileGroup = 4, DownTiles = Hidden / (DownTileGroup * MatrixCols);
    for (int task = wave; task < tiles * DownTiles; task += WaveCount) {
        const int base = a.tile_rows[task / DownTiles];
        const int expert = base / a.capacity;
        const int valid = min(MatrixRows, min(a.counts[expert], a.capacity) - base % a.capacity);
        const int n0 = (task % DownTiles) * DownTileGroup * MatrixCols + column;
        const int input_row = column < valid ? base + column : base;
        const auto* input = reinterpret_cast<const Int2*>(a.activated_q + input_row * static_cast<int64_t>(Inter));
        Int4 dots[DownTileGroup]{};
        for (int k = depth; k < Inter / 8; k += MatrixDepth / 8) {
            const Int2 x = column < valid ? input[k] : Int2{};
#pragma unroll
            for (int tile = 0; tile < DownTileGroup; ++tile) {
                const int n = n0 + tile * MatrixCols;
                const Int2 w = hipc_fragment<Hidden, Inter>(a.down, expert, n, k);
                dots[tile] = __builtin_hcu_mmac_i32_16x16x32_i8(w, x, dots[tile]);
            }
        }
#pragma unroll
        for (int tile = 0; tile < DownTileGroup; ++tile) {
            const int n = n0 + tile * MatrixCols;
            const float ws = channel_scale<Hidden>(a.down, expert, n);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = depth + 4 * i;
                if (token < valid) {
                    const int row = base + token;
                    const float xs = a.activated_scale[row];
                    const int dest = a.output_rows ? a.output_rows[row] : row;
                    a.output[dest * Hidden + n] = static_cast<bf16>((dots[tile][i] * xs) * ws);
                }
            }
        }
    }
}

}  // namespace dsv41_gfx936::expert
