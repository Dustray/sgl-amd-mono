// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dense_tiles.h"

namespace dsv41_gfx936::dense {

using Short4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr int Groups = 8, GroupDim = 4096, Rank = 1024, Latent = Groups * Rank;
constexpr int HeadDim = 512, Rope = 64, Heads = Groups * GroupDim / HeadDim;

// Grouped WO_A follows the gfx950 BF16 back projection. Each wave owns one N16 tile.
__device__ void grouped_bf16(const bf16* x, const bf16* weight, bf16* out, int tokens) {
    constexpr int Tiles = 4;
    constexpr int Splits = Threads / WaveSize;
    constexpr int WordsPerSplit = 8;
    constexpr int KStep = Splits * WordsPerSplit;
    const int lane = threadIdx.x % WaveSize, split = threadIdx.x / WaveSize;
    const int column = lane % Tile, depth = lane / Tile;
    __shared__ Float4 partials[Splits][Tiles][WaveSize];
    // DTK assigns 32 K elements per wave in each 128-element step.
    // The two MMACs visit the low and high halves of each lane's 8 BF16 values.
    for (int tile = blockIdx.x; tile < Latent / (Tile * Tiles); tile += Blocks) {
        const int n0 = tile * Tile * Tiles + column;
        const int group = n0 / Rank;
        const auto* w = reinterpret_cast<const Short4*>(weight + n0 * GroupDim);
        const auto* a = reinterpret_cast<const Short4*>(
            x + ((column < tokens ? column : 0) * Groups + group) * GroupDim);
        Float4 sum[Tiles]{};
        for (int k = split * WordsPerSplit + 2 * depth; k < GroupDim / 4; k += KStep) {
            const Short4 lo = column < tokens ? a[k] : Short4{};
            const Short4 hi = column < tokens ? a[k + 1] : Short4{};
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                const int offset = i * Tile * GroupDim / 4 + k;
                sum[i] = __builtin_hcu_mmac_f32_16x16x16_bf16(w[offset], lo, sum[i]);
                sum[i] = __builtin_hcu_mmac_f32_16x16x16_bf16(w[offset + 1], hi, sum[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < Tiles; ++i)
            partials[split][i][lane] = sum[i];
        __syncthreads();
        // The native epilogue folds (wave 0 + wave 1) + (wave 2 + wave 3).
        const Float4 first = partials[0][split][lane] + partials[1][split][lane];
        const Float4 last = partials[2][split][lane] + partials[3][split][lane];
        const Float4 folded = first + last;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = depth + 4 * i;
            if (token < tokens) out[token * Latent + n0 + split * Tile] = static_cast<bf16>(folded[i]);
        }
        __syncthreads();
    }
}

struct OutputArgs {
    const bf16 *input, *weight_a;
    Projection weight_b;
    const void* positions;
    const float* frequencies;
    int tokens, frequency_rows;
    int64_t token_stride, group_stride;
    bool positions_i64;
    bf16 *rotated, *latent, *output;
    int8_t* quantized;
    float* scale;
    int64_t* timeline;
};

__device__ void inverse_rope(OutputArgs a) {
    constexpr int Nope = HeadDim - Rope;
    const int col = 2 * threadIdx.x;
    for (int task = blockIdx.x; task < a.tokens * Heads; task += Blocks) {
        const int token = task / Heads;
        const int64_t pos = a.positions_i64 ? static_cast<const int64_t*>(a.positions)[token]
                                            : static_cast<const int32_t*>(a.positions)[token];
        const bf16* src = a.input + task * HeadDim;
        bf16* dst = a.rotated + task * HeadDim;
        if (col >= Nope && pos >= 0 && pos < a.frequency_rows) {
            const float* freq = a.frequencies + pos * Rope + col - Nope;
            const float x = static_cast<float>(src[col]), y = static_cast<float>(src[col + 1]);
            dst[col] = static_cast<bf16>(fmaf(x, freq[0], __fmul_rn(y, freq[1])));
            dst[col + 1] = static_cast<bf16>(fmaf(y, freq[0], -__fmul_rn(x, freq[1])));
        } else {
            dst[col] = src[col];
            dst[col + 1] = src[col + 1];
        }
    }
}

}  // namespace dsv41_gfx936::dense
