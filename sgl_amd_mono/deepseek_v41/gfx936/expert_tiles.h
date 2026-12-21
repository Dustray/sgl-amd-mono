// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dense_tiles.h"

namespace dsv41_gfx936::expert {

constexpr int Hidden = 5120, Inter = 2304, LocalExperts = 384 / 8;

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
    const int* output_rows;
};

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
constexpr int WaveSize = 64, MatrixRows = 16, MatrixCols = 16, MatrixDepth = 32;
constexpr int WaveCount = Blocks * Threads / WaveSize;

typedef uint32_t WeightPair __attribute__((ext_vector_type(2), aligned(4)));

// Each lane reads two adjacent HIPC words and their 16 input bytes.
// Regroup the same 64 K elements across two integer MMACs.
template <int N, int K>
__device__ inline const WeightPair* hipc_base(const Projection& p, int expert, int n, int depth) {
    const auto* weights = static_cast<const WeightPair*>(p.weight) + expert * (N * (K / 16));
    const int channel = (n & ~31) * 4 + (n & 6) * 4 + (n & 24) / 4 + (n & 1);
    return weights + channel + depth * 32;
}

__device__ inline Int2 hipc_fragment(uint32_t word) {
    // HIPC scales include 1/16. The signed high-nibble products fit in INT32.
    return {int(word & 0xf0f0f0f0u), int((word << 4) & 0xf0f0f0f0u)};
}

template <int N>
__device__ inline Int4 hipc_dot(const WeightPair* base, int tile, int step, I8x16 x, Int4 acc) {
    const WeightPair words = base[(tile / 2) * 128 + (tile % 2) * 4 + step * (N * 4)];
    acc = __builtin_hcu_mmac_i32_16x16x32_i8(hipc_fragment(words.x), x.lo, acc);
    return __builtin_hcu_mmac_i32_16x16x32_i8(hipc_fragment(words.y), x.hi, acc);
}

template <int N>
__device__ float channel_scale(const Projection& p, int expert, int channel) {
    return static_cast<const float*>(p.scale)[expert * N + channel];
}

__device__ inline void make_work(const Args& a) {
    static_assert(LocalExperts <= WaveSize);
    const int lane = threadIdx.x;
    if (blockIdx.x != 0 || lane >= WaveSize) return;
    const int count = lane < LocalExperts ? min(max(a.counts[lane], 0), a.capacity) : 0;
    const int chunks = (count + MatrixRows - 1) / MatrixRows;
    int rows = count, tiles = chunks;
#pragma unroll
    for (int d = 1; d < WaveSize; d *= 2) {
        const int r = __shfl_up(rows, d);
        const int t = __shfl_up(tiles, d);
        if (lane >= d) {
            rows += r;
            tiles += t;
        }
    }
    if (lane == LocalExperts - 1) {
        *a.active_count = rows;
        *a.tile_count = tiles;
    }
    for (int j = 0; j < count; ++j)
        a.active_rows[rows - count + j] = lane * a.capacity + j;
    for (int j = 0; j < chunks; ++j)
        a.tile_rows[tiles - chunks + j] = lane * a.capacity + j * MatrixRows;
}

constexpr int DownTiles = Hidden / (4 * MatrixCols);

// Full passes use four MMAC tiles per wave. Split a short last pass
// into one or two tiles per wave so more CUs can work on it.
__device__ inline int split_tail(int jobs) {
    const int tail = jobs % WaveCount;
    return tail <= WaveCount / 2 ? tail : 0;
}

template <int UpTileGroup, int Split = 1, int GridBlocks = Blocks>
__device__ inline void project_gate_up(const Args& a, int tiles,
                                       Int2 (*parts)[MatrixRows][2 * MatrixCols] = nullptr) {
    const int id = threadIdx.x / WaveSize;
    const int part = id % Split;
    constexpr int Steps = Hidden / (2 * MatrixDepth * Split);
    const int column = threadIdx.x % MatrixCols;
    const int depth = (threadIdx.x % WaveSize) / MatrixCols;
    constexpr int UpTiles = Inter / (UpTileGroup * MatrixCols);
    static_assert(Inter % (UpTileGroup * MatrixCols) == 0);
    static_assert(Hidden % (2 * MatrixDepth * Split) == 0);
    static_assert(Split == 1 || (UpTileGroup == 2 && UpTiles <= Blocks && (Split == 2 || Split == 4)));
    // All four waves of a participating CTA reach the LDS reduction exactly once.
    constexpr int GridWaves = GridBlocks * Threads / WaveSize;
    const int wave = Split == 1 ? id * GridBlocks + blockIdx.x : int(blockIdx.x) + (id / Split) * UpTiles;
    if constexpr (Split != 1) {
        if (blockIdx.x >= UpTiles) return;
    }
    for (int task = wave; task < tiles * UpTiles; task += GridWaves) {
        const int base = a.tile_rows[task / UpTiles];
        const int expert = base / a.capacity;
        const int valid = min(MatrixRows, min(a.counts[expert], a.capacity) - base % a.capacity);
        const int n0 = (task % UpTiles) * UpTileGroup * MatrixCols + column;
        const int input_row = column < valid ? base + column : base;
        const auto* input = reinterpret_cast<const I8x16*>(a.input + input_row * static_cast<int64_t>(Hidden));
        Int4 gate[UpTileGroup]{}, up[UpTileGroup]{};
        // A three-tile group can straddle two HIPC pairs starting on the
        // second tile of the first pair. Keep the base on the pair boundary.
        const int first_tile = UpTileGroup == 3 ? (n0 / MatrixCols % 2) : 0;
        const auto* w = hipc_base<2 * Inter, Hidden>(a.gate_up, expert, n0 - first_tile * MatrixCols, depth);
#pragma unroll (Split == 2 || UpTileGroup == 3 ? 1 : 2)
        for (int i = part * Steps; i < (part + 1) * Steps; ++i) {
            const I8x16 x = input[depth + 4 * i];
#pragma unroll
            for (int tile = 0; tile < UpTileGroup; ++tile) {
                gate[tile] = hipc_dot<2 * Inter>(w, tile + first_tile, i, x, gate[tile]);
                up[tile] = hipc_dot<2 * Inter>(w + Inter * 4, tile + first_tile, i, x, up[tile]);
            }
        }
        if constexpr (Split != 1) {
            if (part) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int token = depth + 4 * i;
                    if (token >= valid) continue;
#pragma unroll
                    for (int j = 0; j < UpTileGroup; ++j)
                        parts[id - 1][token][j * MatrixCols + column] = {gate[j][i], up[j][i]};
                }
            }
            __syncthreads();
            if (part) return;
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
                    if constexpr (Split != 1) {
#pragma unroll
                        for (int j = 1; j < Split; ++j) {
                            const Int2 r = parts[id + j - 1][token][tile * MatrixCols + column];
                            gate[tile][i] += r[0];
                            up[tile][i] += r[1];
                        }
                    }
                    const float xs = a.input_scale[base + token];
                    const bf16 gate_value = static_cast<bf16>((gate[tile][i] * xs) * gs);
                    const bf16 up_value = static_cast<bf16>((up[tile][i] * xs) * us);
                    a.activated[(base + token) * Inter + n] = dense::swiglu(gate_value, up_value);
                }
            }
        }
    }
}

template <int GridBlocks = Blocks>
__device__ inline void gate_up(const Args& a, int tiles) {
    // Use three tiles per wave when that saves a second pass over the grid.
    constexpr int Columns = Inter / MatrixCols;
    constexpr int GridWaves = GridBlocks * Threads / WaveSize;
    if (tiles * (Columns / 2) > GridWaves && tiles * (Columns / 3) <= GridWaves)
        project_gate_up<3, 1, GridBlocks>(a, tiles);
    else
        project_gate_up<2, 1, GridBlocks>(a, tiles);
}

__device__ inline void activate(const Args& a) {
    const int block = blockIdx.x;
    const int active = *a.active_count;
    for (int i = block; i < active; i += Blocks) {
        const int row = a.active_rows[i];
        quantize_row<Inter>(a.activated + row * Inter, a.activated_q + row * Inter,
                            a.activated_scale + row, true);
        __syncthreads();
    }
}

template <int DownTileGroup>
__device__ inline void project_down(const Args& a, int first, int end) {
    const int wave = dense::wave_index();
    const int column = threadIdx.x % MatrixCols;
    const int depth = (threadIdx.x % WaveSize) / MatrixCols;
    constexpr int Tiles = Hidden / (DownTileGroup * MatrixCols);
    static_assert(Hidden % (DownTileGroup * MatrixCols) == 0 && Inter % (2 * MatrixDepth) == 0);
    for (int task = first + wave; task < end; task += WaveCount) {
        const int base = a.tile_rows[task / Tiles];
        const int expert = base / a.capacity;
        const int valid = min(MatrixRows, min(a.counts[expert], a.capacity) - base % a.capacity);
        const int n0 = (task % Tiles) * DownTileGroup * MatrixCols + column;
        const int input_row = column < valid ? base + column : base;
        const auto* input = reinterpret_cast<const I8x16*>(a.activated_q + input_row * static_cast<int64_t>(Inter));
        Int4 dots[DownTileGroup]{};
        const auto* weights = hipc_base<Hidden, Inter>(a.down, expert, n0, depth);
#pragma unroll 8
        for (int i = 0; i < Inter / (2 * MatrixDepth); ++i) {
            const I8x16 x = input[depth + 4 * i];
#pragma unroll
            for (int tile = 0; tile < DownTileGroup; ++tile) {
                dots[tile] = hipc_dot<Hidden>(weights, tile, i, x, dots[tile]);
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
                    const int dest = a.output_rows[row];
                    a.output[dest * Hidden + n] = static_cast<bf16>((dots[tile][i] * xs) * ws);
                }
            }
        }
    }
}

__device__ inline void down(const Args& a) {
    const int jobs = *a.tile_count * DownTiles;
    const int end = jobs - split_tail(jobs);
    if (end) project_down<4>(a, 0, end);
    if (jobs == end) return;
    if (jobs - end <= WaveCount / 4) project_down<1>(a, end * 4, jobs * 4);
    else project_down<2>(a, end * 2, jobs * 2);
}

}  // namespace dsv41_gfx936::expert
