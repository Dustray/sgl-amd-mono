// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <climits>
#include <torch/library.h>
#include "device.h"

namespace {

using namespace dsv41_gfx936;
constexpr int Hidden = 5120, Wave = 64, Columns = 16;
constexpr int Waves = Threads / Wave;
using Short4 = short __attribute__((ext_vector_type(4)));

struct Best {
    float score;
    int id;
};

__device__ Best better(Best a, Best b) {
    if (a.score == b.score || (isnan(a.score) && isnan(b.score))) return a.id < b.id ? a : b;
    return a.score > b.score || isnan(a.score) ? a : b;
}

__device__ Best wave_best(Best value) {
#pragma unroll
    for (int i = Wave / 2; i; i /= 2)
        value = better(value, {__shfl_xor(value.score, i), __shfl_xor(value.id, i)});
    return value;
}

__device__ void block_best(Best value, Best* result) {
    __shared__ Best waves[Waves];
    const int lane = threadIdx.x % Wave, wave = threadIdx.x / Wave;
    value = wave_best(value);
    if (!lane) waves[wave] = value;
    __syncthreads();
    if (!wave) {
        value = wave_best(lane < Waves ? waves[lane] : Best{-INFINITY, INT_MAX});
        if (!lane) *result = value;
    }
}

template <bool Packed, int Rows>
__global__ __launch_bounds__(Threads) void head_tiles(
        const Short4* hidden, const Short4* weight, int vocab, int first_id, Best* partials) {
    constexpr int Words = Hidden / 4, Stagger = 128 / 4;
    const int lane = threadIdx.x % Wave, wave = threadIdx.x / Wave;
    const int column = lane % Columns, depth = lane / Columns;
    constexpr int PerLane = (Rows + 3) / 4;
    hidden += blockIdx.y * Rows * Words;
    partials += blockIdx.y * Rows * gridDim.x * (Rows == 1 ? 1 : Waves);
    Best best[PerLane];
    for (auto& b : best) b = {-INFINITY, INT_MAX};
    constexpr int Tiles = Rows == 48 ? VocabTiles : 1;
    const int tiles = (vocab - 1) / Columns + 1;
    for (int tile = (blockIdx.x * Waves + wave) * Tiles; tile < tiles; tile += gridDim.x * Waves * Tiles) {
        HeadDot sum[Tiles][(Rows + 15) / 16]{};
        if constexpr (Rows == 48) {
            packed_vocab<Rows, Hidden>(hidden, weight, tile, tiles, sum);
        } else {
            const auto* x = hidden + (column < Rows ? column : 0) * Words;
            const int row = min(tile * Columns + column, vocab - 1);
            const auto* w = weight + (Packed ? int64_t(tile) * Columns * Words + column * 4 : int64_t(row) * Words);
            // DTK's one-row BF16 GEMV staggers K by 128 elements per 32 outputs.
            int k = Rows == 1 ? ((tile * Columns + first_id) / 32 % (Words / Stagger)) * Stagger : 0;
#pragma unroll 4
            for (int i = 0; i < Words; i += 8) {
                const int j = k + depth;
                const int offset = Packed ? k * Columns + depth : j;
                auto& dot = sum[0][0];
                dot = __builtin_hcu_mmac_f32_16x16x16_bf16(w[offset], x[j], dot);
                dot = __builtin_hcu_mmac_f32_16x16x16_bf16(w[offset + (Packed ? 4 * Columns : 4)], x[j + 4], dot);
                k = k + 8 == Words ? 0 : k + 8;
            }
        }
        // Native logits are rounded to BF16 before SGLang compares them.
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int id = (tile + t) * Columns + column;
#pragma unroll
            for (int i = 0; i < PerLane; ++i) {
                if (depth + i * 4 >= Rows || id >= vocab) continue;
                const float score = float(bf16(sum[t][i / 4][i % 4]));
                // DSpark row_argmax skips NaNs. Ordinary decode uses torch.argmax.
                if (Rows == 1 || !isnan(score)) best[i] = better(best[i], {score, first_id + id});
            }
        }
    }
    if constexpr (Rows == 1) {
        block_best(best[0], partials + blockIdx.x);
    } else {
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            Best b = best[i];
#pragma unroll
            for (int s = Columns / 2; s; s /= 2)
                b = better(b, {__shfl_xor(b.score, s), __shfl_xor(b.id, s)});
            const int t = depth + i * 4;
            if (!column && t < Rows)
                partials[(t * gridDim.x + blockIdx.x) * Waves + wave] = b;
        }
    }
}

// A signed int64 MAX compares score first and favors the smallest ID on ties.
__device__ int64_t encode(Best value) {
    const auto bits = __float_as_uint(value.score == 0.f ? 0.f : value.score);
    const uint32_t order = isnan(value.score) ? UINT_MAX : bits ^ ((bits >> 31) ? UINT_MAX : 0x80000000u);
    return __builtin_bit_cast(int64_t, (uint64_t(order ^ 0x80000000u) << 32) | ~uint32_t(value.id));
}

template <bool Key>
__global__ __launch_bounds__(Threads) void head_top1(const Best* partials, int blocks, int64_t* output) {
    partials += blockIdx.x * blocks;
    Best best{-INFINITY, INT_MAX};
    for (int i = threadIdx.x; i < blocks; i += Threads) best = better(best, partials[i]);
    __shared__ Best winner;
    block_best(best, &winner);
    if (!threadIdx.x) {
        if (gridDim.x > 1 && winner.score == -INFINITY) winner.id = 0;
        output[blockIdx.x] = Key ? encode(winner) : winner.id;
    }
}

__global__ void decode_key(const int64_t* key, int64_t* token, float* score) {
    const uint64_t bits = static_cast<uint64_t>(key[threadIdx.x]);
    const uint32_t high = uint32_t(bits >> 32);
    token[threadIdx.x] = ~uint32_t(bits);
    score[threadIdx.x] = __uint_as_float(high ^ ((high >> 31) ? 0x7fffffff : 0u));
}

std::tuple<at::Tensor, at::Tensor> top1_from_key(const at::Tensor& key) {
    TORCH_CHECK(key.is_cuda() && key.scalar_type() == at::kLong && (key.numel() == 1 || key.numel() == 6) &&
                key.is_contiguous(),
                "greedy head requires one or six device-local int64 keys");
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(key.device());
    auto token = at::empty({key.numel()}, key.options());
    auto score = at::empty({key.numel(), 1}, key.options().dtype(at::kFloat));
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(key.get_device()).stream();
    decode_key<<<1, key.numel(), 0, stream>>>(key.data_ptr<int64_t>(), token.data_ptr<int64_t>(), score.data_ptr<float>());
    C10_HIP_CHECK(hipGetLastError());
    return {token, score};
}

template <bool Packed>
at::Tensor project(const at::Tensor& hidden, const at::Tensor& weight, int64_t first_id) {
    TORCH_CHECK(hidden.is_cuda() && hidden.scalar_type() == at::kBFloat16 &&
                hidden.is_contiguous() && hidden.dim() == 2 && hidden.size(1) == Hidden,
                "greedy head requires contiguous BF16 gfx936 hidden rows");
    const int rows = hidden.size(0);
    TORCH_CHECK(rows == 1 || rows == 6 || (Packed && (rows == 8 || rows == 48)),
                "greedy head requires one or six rows per DP rank");
    const bool layout = Packed ? weight.dim() == 3 && weight.size(1) == Hidden / 16 && weight.size(2) == Columns * 16
                               : weight.dim() == 2 && weight.size(1) == Hidden;
    TORCH_CHECK(weight.device() == hidden.device() && weight.scalar_type() == at::kBFloat16 &&
                weight.is_contiguous() && layout &&
                reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(hidden.data_ptr()) % alignof(Short4) == 0,
                "greedy head requires an aligned BF16 vocabulary projection on the hidden row's device");
    const int64_t vocab = weight.size(0) * (Packed ? Columns : 1);
    TORCH_CHECK(vocab > 0 && first_id >= 0 && first_id % Columns == 0 &&
                first_id <= INT_MAX - Columns && vocab <= INT_MAX - Columns - first_id,
                "greedy head vocabulary IDs are out of range");
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(hidden.device());
    const int width = Columns * Waves * (rows == 48 ? VocabTiles : 1);
    const int blocks = Packed ? std::min<int64_t>((vocab - 1) / width + 1, Threads) : 2 * Blocks;
    const int count = rows == 1 || rows == 8 ? blocks : blocks * Waves;
    auto output = at::empty({rows}, hidden.options().dtype(at::kLong));
    auto partials = at::empty({rows, count, 2}, hidden.options().dtype(at::kInt));
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(hidden.get_device()).stream();
    auto* best = reinterpret_cast<Best*>(partials.data_ptr<int>());
    auto* x = static_cast<const Short4*>(hidden.data_ptr());
    auto* w = static_cast<const Short4*>(weight.data_ptr());
    if (rows == 1 || rows == 8)
        head_tiles<Packed, 1><<<dim3(blocks, rows), Threads, 0, stream>>>(x, w, vocab, first_id, best);
    else if (Packed && rows == 48)
        head_tiles<Packed, 48><<<blocks, Threads, 0, stream>>>(x, w, vocab, first_id, best);
    else
        head_tiles<Packed, 6><<<blocks, Threads, 0, stream>>>(x, w, vocab, first_id, best);
    C10_HIP_CHECK(hipGetLastError());
    head_top1<Packed><<<rows, Threads, 0, stream>>>(best, count, output.data_ptr<int64_t>());
    C10_HIP_CHECK(hipGetLastError());
    return output;
}

at::Tensor project_top1(const at::Tensor& hidden, const at::Tensor& weight) {
    return project<false>(hidden, weight, 0);
}

at::Tensor project_top1_key(const at::Tensor& hidden, const at::Tensor& weight, int64_t first_id) {
    return project<true>(hidden, weight, first_id);
}

}  // namespace

#define REGISTER(NAME) TORCH_LIBRARY(NAME, m) { \
    m.def("project_top1(Tensor hidden, Tensor weight) -> Tensor", &project_top1); \
    m.def("project_top1_key(Tensor hidden, Tensor weight, int first_id) -> Tensor", &project_top1_key); \
    m.def("top1_from_key(Tensor key) -> (Tensor, Tensor)", &top1_from_key); \
}
REGISTER(TORCH_EXTENSION_NAME)
