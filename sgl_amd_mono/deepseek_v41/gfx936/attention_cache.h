// SPDX-License-Identifier: Apache-2.0
// V4 paged SWA epilogue from the gfx950 K1 schedule, using DTK's gfx936
// main_norm_rope and rope arithmetic for the cache and query respectively.
#pragma once

#include <hip/hip_fp8.h>

#include "device.h"

namespace dsv41_gfx936 {

constexpr int RopeDim = 64, NopeDim = 448, CacheDataBytes = NopeDim + 2 * RopeDim;
constexpr int CacheScaleBytes = 8;

struct SwaStore {
    const void* positions;
    const float* frequencies;
    const int32_t* slots;
    uint8_t* cache;
    int64_t page_stride;
    int pages, page_size, max_position;
    bool positions_i64;
};

__device__ inline int64_t rope_position(const SwaStore& cache, int token) {
    return cache.positions_i64 ? static_cast<const int64_t*>(cache.positions)[token]
                               : static_cast<const int32_t*>(cache.positions)[token];
}

__device__ inline bf16 rope_query(const SwaStore& cache, bf16 raw, int token, int column) {
    const int64_t pos = rope_position(cache, token);
    float value = static_cast<float>(raw);
    float other = __shfl_xor(value, 1, 16);
    if (pos < 0 || pos >= cache.max_position) return raw;
    const int pair_column = (column % RopeDim) & ~1;
    const float* pair = cache.frequencies + pos * RopeDim + pair_column;
    // Triton's flat RoPE computes the sine product before the shuffle.
    const float cross = __fmul_rn(other, pair[1]);
    return static_cast<bf16>(fmaf(value, pair[0], (column & 1) ? cross : -cross));
}

__device__ inline void write_swa(const SwaStore& store, int token, const bf16* raw, const bf16* weight) {
    const int slot = store.slots[token];
    const int64_t pos = rope_position(store, token);
    if (slot < 0 || slot / store.page_size >= store.pages || pos < 0 || pos >= store.max_position) return;

    constexpr int LanesPerScale = 32;
    __shared__ float norm_parts[Threads / LanesPerScale];
    const int lane = threadIdx.x % LanesPerScale;
    const int group = threadIdx.x / LanesPerScale;
    const int column = 2 * threadIdx.x;
    const float a = static_cast<float>(raw[column]);
    const float b = static_cast<float>(raw[column + 1]);
    const float ss = sum_lanes<LanesPerScale>(a * a + b * b);
    if (lane == 0) norm_parts[group] = ss;
    __syncthreads();
    const float total = sum_lanes<Threads / LanesPerScale>(norm_parts[lane % (Threads / LanesPerScale)]);
    const float inv = rsqrtf(total / (NopeDim + RopeDim) + 1e-20f);
    const float x = (a * inv) * static_cast<float>(weight[column]);
    const float y = (b * inv) * static_cast<float>(weight[column + 1]);

    uint8_t* page = store.cache + (slot / store.page_size) * store.page_stride;
    const int row = slot % store.page_size;
    uint8_t* data = page + row * CacheDataBytes;
    if (column >= NopeDim) {
        const float* pair = store.frequencies + pos * RopeDim + column - NopeDim;
        auto* rope = reinterpret_cast<bf16*>(data + NopeDim);
        // The native DTK writer contracts the real component with the packed
        // gfx936 FMA. Its cancellation rounding can differ from a scalar FMA.
        using Pair = float __attribute__((ext_vector_type(2)));
        const Pair values{x, y}, frequencies{pair[0], pair[1]};
        Pair products, real;
        asm("v_pk_mul_f32 %0, %1, %2" : "=v"(products) : "v"(frequencies), "v"(values));
        const Pair correction{-products[1], 0.0f};
        asm("v_pk_fma_f32 %0, %1, %2, %3"
            : "=v"(real) : "v"(frequencies), "v"(values), "v"(correction));
        rope[column - NopeDim] = static_cast<bf16>(real[0]);
        rope[column + 1 - NopeDim] = static_cast<bf16>(x * pair[1] + y * pair[0]);
        return;
    }
    float amax = fmaxf(fabsf(x), fabsf(y));
    for (int offset = LanesPerScale / 2; offset; offset /= 2)
        amax = fmaxf(amax, __shfl_xor(amax, offset, LanesPerScale));
    // DTK's gfx936 V4 SWA writer scales by 224 and stores E4M3 bytes.
    constexpr float Fp8Max = 224.0f;
    const uint32_t bits = __float_as_uint(fmaxf(1e-4f, amax) / Fp8Max);
    const int exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0);
    const float inv_scale = __uint_as_float((254 - exponent) << 23);
    const auto packed = __hip_fp8x2_e4m3(float2{
        fmaxf(-Fp8Max, fminf(Fp8Max, x * inv_scale)),
        fmaxf(-Fp8Max, fminf(Fp8Max, y * inv_scale)),
    });
    reinterpret_cast<uint16_t*>(data)[threadIdx.x] = packed.__x;
    if (lane == 0) page[store.page_size * CacheDataBytes + row * CacheScaleBytes + group] = exponent;
}

}  // namespace dsv41_gfx936
