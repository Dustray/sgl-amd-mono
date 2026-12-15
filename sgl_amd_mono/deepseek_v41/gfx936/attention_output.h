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

// Ten CTAs per group split 64 output tiles into four sets of seven and six
// sets of six. All four waves contribute to each tile in DTK's K order.
__device__ void grouped_bf16(const bf16* x, const bf16* weight, bf16* out, int tokens) {
    constexpr int PerGroup = Blocks / Groups, Splits = Threads / WaveSize;
    constexpr int Base = Rank / Tile / PerGroup, Extra = Rank / Tile % PerGroup;
    static_assert(Blocks % Groups == 0 && Splits == 4 && MaxRows <= 8);
    const int lane = threadIdx.x % WaveSize, split = threadIdx.x / WaveSize;
    const int column = lane % Tile, depth = lane / Tile;
    const int slot = blockIdx.x / Groups, group = blockIdx.x % Groups;
    const int n0 = group * Rank + (Base * slot + min(Extra, slot)) * Tile + column;
    const auto* w = reinterpret_cast<const Short8*>(weight + n0 * GroupDim);
    const auto* a = reinterpret_cast<const Short8*>(
        x + ((column < tokens ? column : 0) * Groups + group) * GroupDim);
    __shared__ Float2 partials[Splits][Base + 1][WaveSize];
    auto project = [&](auto count) {
        constexpr int Tiles = decltype(count)::value;
        Float4 sums[Tiles]{};
#pragma unroll 2
        for (int k = split * 4 + depth; k < GroupDim / 8; k += Splits * 4) {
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

__device__ inline void inverse_pair(const OutputArgs& a, int head, int col, bf16 u, bf16 v) {
    constexpr int Nope = HeadDim - Rope;
    bf16* dst = a.rotated + head * HeadDim + col;
    if (col >= Nope) {
        const int token = head / Heads;
        const int64_t pos = a.positions_i64 ? static_cast<const int64_t*>(a.positions)[token]
                                            : static_cast<const int32_t*>(a.positions)[token];
        if (pos >= 0 && pos < a.frequency_rows) {
            const float* freq = a.frequencies + pos * Rope + col - Nope;
            const float x = static_cast<float>(u), y = static_cast<float>(v);
            u = static_cast<bf16>(fmaf(x, freq[0], __fmul_rn(y, freq[1])));
            v = static_cast<bf16>(fmaf(y, freq[0], -__fmul_rn(x, freq[1])));
        }
    }
    dst[0] = u;
    dst[1] = v;
}

}  // namespace dsv41_gfx936::dense
