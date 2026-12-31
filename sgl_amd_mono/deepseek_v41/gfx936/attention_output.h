// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <type_traits>

#include "dense_tiles.h"

namespace dsv41_gfx936::dense {

typedef short Short8 __attribute__((ext_vector_type(8), aligned(8)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr int Groups = 8, GroupDim = 4096, Rank = 1024, Latent = Groups * Rank;
constexpr int HeadDim = 512, Rope = 64, Heads = Groups * GroupDim / HeadDim;

using Int2 = int __attribute__((ext_vector_type(2)));
union OutputPartials {
    Float4 groups[Threads / WaveSize][MaxRows * Groups / Tile][WaveSize];
    Float2 a[Threads / WaveSize][(Latent / Tile + Blocks - 1) / Blocks][WaveSize];
    struct {
        Int2 dot[Threads / WaveSize][WaveSize];
        bf16 post[MaxRows][Tile / 2];
    } b;
    // The first wave keeps its partial in registers. Repeated hash routes
    // can fill all 16 expert rows even with just six input tokens.
    Int2 gate[Threads / WaveSize - 1][Tile][2 * Tile];
};

// DTK's single-row WO_A walks K in order, staggering the starting point
// by 128 elements per 32 output channels. Preserve that FP32 accumulation.
template <int N = Latent>
__device__ inline void decode_wo_a(const bf16* x, const bf16* weight, bf16* out) {
    using Short4 = short __attribute__((ext_vector_type(4)));
    const int lane = threadIdx.x % WaveSize, depth = lane / Tile;
    constexpr int Words = GroupDim / 4;
    static_assert(N % Tile == 0);
    for (int job = wave_index(); job < N / Tile; job += Waves) {
        const int n = job * Tile + lane % Tile;
        const auto* a = reinterpret_cast<const Short4*>(x + (n / Rank) * GroupDim);
        const int start = (n % Rank / 32) * (128 / 4);
        Float4 sum{};
        if constexpr (N == Rank) {
            // Read both MMAC operands for a batch before consuming the first
            // weight. Keep the original stagger and FP32 accumulation order.
            struct alignas(16) Pair { Short4 low, high; };
            constexpr int Batch = 16, Stripes = Words / 8;
            static_assert(Stripes % Batch == 0);
            const auto* packed = reinterpret_cast<const Pair*>(weight) +
                                 job * Stripes * WaveSize + lane;
#pragma unroll 1
            for (int k = 0; k < Stripes; k += Batch) {
                Pair w[Batch];
                Short4 lo[Batch], hi[Batch];
#pragma unroll
                for (int j = 0; j < Batch; ++j) {
                    const int i = (start / 8 + k + j) % Stripes;
                    w[j] = packed[i * WaveSize];
                    lo[j] = a[i * 8 + depth];
                    hi[j] = a[i * 8 + depth + 4];
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < Batch; ++j) {
                    sum = __builtin_hcu_mmac_f32_16x16x16_bf16(w[j].low, lo[j], sum);
                    sum = __builtin_hcu_mmac_f32_16x16x16_bf16(w[j].high, hi[j], sum);
                }
            }
        } else {
            const auto* w = reinterpret_cast<const Short4*>(weight + n * GroupDim);
#pragma unroll 4
            for (int k = 0; k < Words; k += 8) {
                const int i = (start + k) % Words + depth;
                sum = __builtin_hcu_mmac_f32_16x16x16_bf16(w[i], a[i], sum);
                sum = __builtin_hcu_mmac_f32_16x16x16_bf16(w[i + 4], a[i + 4], sum);
            }
        }
        if (lane < Tile) out[n] = bf16(sum[0]);
    }
}

// Six-row verification uses four K stripes, with one group per rank
// for a single source and all eight groups locally for multiple sources.
template <bool Parallel>
__device__ void grouped_bf16(const bf16* x, const bf16* weight, bf16* out, int tokens,
                             OutputPartials& scratch, int rank = 0) {
    constexpr int PerGroup = Parallel ? Rank / Tile : Blocks / Groups, Splits = Threads / WaveSize;
    constexpr int Base = Rank / Tile / PerGroup, Extra = Rank / Tile % PerGroup;
    static_assert(Blocks % Groups == 0 && Splits == 4 && MaxRows <= 8);
    if (Parallel && blockIdx.x >= PerGroup) return;
    auto& partials = scratch.a;
    const int lane = threadIdx.x % WaveSize, split = threadIdx.x / WaveSize;
    const int column = lane % Tile, depth = lane / Tile;
    const int slot = Parallel ? blockIdx.x : blockIdx.x / Groups;
    const int group = Parallel ? rank : int(blockIdx.x % Groups);
    const int n0 = group * Rank + (Base * slot + min(Extra, slot)) * Tile + column;
    const auto* w = reinterpret_cast<const Short8*>(weight + n0 * GroupDim);
    const int row = column < tokens ? column : 0;
    const auto* a = reinterpret_cast<const Short8*>(x + (Parallel ? row : row * Groups + group) * GroupDim);

    auto project = [&](auto count) {
        constexpr int Tiles = decltype(count)::value;
        Float4 sums[Tiles]{};
#pragma unroll (Parallel ? 8 : 2)
        for (int offset = 0; offset < GroupDim / 8; offset += Splits * 4) {
            const int k = offset + split * 4 + depth;
            const auto xi = a[k];
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                const auto wi = w[i * Tile * (GroupDim / 8) + k];
                sums[i] = __builtin_hcu_mmac_f32_16x16x16_bf16(wi.lo, xi.lo, sums[i]);
                sums[i] = __builtin_hcu_mmac_f32_16x16x16_bf16(wi.hi, xi.hi, sums[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < Tiles; ++i) partials[split][i][lane] = sums[i].lo;
        __syncthreads();
        for (int i = split; i < Tiles; i += Splits) {
            const auto first = partials[0][i][lane] + partials[1][i][lane];
            const auto last = partials[2][i][lane] + partials[3][i][lane];
            const auto folded = first + last;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int token = depth + 4 * j;
                if (token < tokens) out[token * Latent + n0 + i * Tile] = bf16(folded[j]);
            }
        }
    };
    if (slot < Extra) project(std::integral_constant<int, Base + 1>{});
    else project(std::integral_constant<int, Base>{});
}

// Each rank owns 640 output columns. Pair the 80 CTAs across K so both
// halves stay in INT32 until the final channel and token scales are applied.
template <typename Barrier>
__device__ void parallel_wo_b(Projection p, const int8_t* input, const float* scale, bf16* out,
                              int rank, int rows, OutputPartials& scratch, int* partial, Barrier barrier) {
    constexpr int Width = Hidden / Groups, Jobs = Width / Tile, Words = Latent / sizeof(I8x16);
    static_assert(Blocks == 2 * Jobs && Threads == 4 * WaveSize && Words % 32 == 0);
    const int half = blockIdx.x / Jobs;
    const int lane = threadIdx.x % WaveSize, wave = threadIdx.x / WaveSize;
    const int col = lane % Tile, depth = lane / Tile;
    // The two CTAs reduce opposite halves of their 16 output columns.
    const bool send = half == (col < Tile / 2);
    const int local = (blockIdx.x % Jobs) * Tile + col;
    const int n = rank * Width + local;
    const auto* x = reinterpret_cast<const I8x16*>(input) + (col < rows ? col : 0) * Words;
    const auto* w = static_cast<const I8x16*>(p.weight) + n * Words;
    Int4 acc{};
#pragma unroll 8
    for (int offset = 0; offset < Words; offset += 32) {
        const int i = offset + half * 16 + wave * 4 + depth;
        acc = __builtin_hcu_mmac_i32_16x16x32_i8(w[i].lo, x[i].lo, acc);
        acc = __builtin_hcu_mmac_i32_16x16x32_i8(w[i].hi, x[i].hi, acc);
    }
    scratch.b.dot[wave][lane] = acc.lo;
    __syncthreads();
    Int2 total{};
    if (wave == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) total += scratch.b.dot[i][lane];
        if (send) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int t = i * 4 + depth;
                if (t < rows) partial[t * Width + local] = total[i];
            }
        }
    }
    if (!barrier() || wave || send) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = i * 4 + depth;
        if (t < rows) {
            const int dot = total[i] + partial[t * Width + local];
            const auto value = bf16(dot * (scale[t] * static_cast<const float*>(p.scale)[n]));
            if (out) out[t * Hidden + n] = value;
            else scratch.b.post[t][col % (Tile / 2)] = value;
        }
    }
}

struct OutputArgs {
    const bf16* weight_a;
    Projection weight_b;
    const void* positions;
    const float* frequencies;
    int tokens, frequency_rows;
    bool positions_i64;
    bf16 *rotated, *latent, *output;
    int8_t* quantized;
    float* scale;
};

template <typename Vector>
__device__ inline void inverse_rope(const OutputArgs& a, int head, int col, Vector values, bf16* dst) {
    constexpr int Nope = HeadDim - Rope, Width = sizeof(Vector) / sizeof(bf16);
    static_assert(Width == 2 || Width == 4);

    if (col >= Nope) {
        const int token = head / Heads;
        const int64_t pos = a.positions_i64 ? static_cast<const int64_t*>(a.positions)[token]
                                            : static_cast<const int32_t*>(a.positions)[token];
        if (pos >= 0 && pos < a.frequency_rows) {
            const float* freq = a.frequencies + pos * Rope + col - Nope;
#pragma unroll
            for (int j = 0; j < Width; j += 2) {
                const float x = float(values[j]), y = float(values[j + 1]);
                values[j] = bf16(fmaf(x, freq[j], __fmul_rn(y, freq[j + 1])));
                values[j + 1] = bf16(fmaf(y, freq[j], -__fmul_rn(x, freq[j + 1])));
            }
        }
    }
    *reinterpret_cast<Vector*>(dst) = values;
}

}  // namespace dsv41_gfx936::dense
