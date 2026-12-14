// SPDX-License-Identifier: Apache-2.0
// Split-K sparse MLA over the V4 paged cache, using the K1 cache representation.
#pragma once

#include "attention_cache.h"

namespace dsv41_gfx936::sparse {

constexpr int Dim = 512, Heads = 64, Keys = 64, MaxSplits = 66;

struct Cache {
    const uint8_t* pages;
    const int *indices, *lengths;
    int64_t page_stride, index_stride;
    int page_size, page_count, width, bytes;
};

struct Args {
    const bf16* query;
    const float* sink;
    Cache swa, extra;
    float scale, *split_maxima, *split_sums, *split_values;
    bf16* output;
    int tokens, splits;
};

__device__ inline bf16 cache_value(const Cache& cache, int slot, int col) {
    const uint8_t* page = cache.pages + (slot / cache.page_size) * cache.page_stride;
    const int row = slot % cache.page_size;
    if (cache.bytes == 584) {
        const uint8_t* data = page + row * CacheDataBytes;
        if (col >= NopeDim) return reinterpret_cast<const bf16*>(data + NopeDim)[col - NopeDim];
        const int scale = page[cache.page_size * CacheDataBytes + row * CacheScaleBytes + col / 64];
        return static_cast<bf16>(
            ldexpf(__half2float(__half(__hip_cvt_fp8_to_halfraw(data[col], __HIP_E4M3))), scale - 127));
    }
    if (cache.bytes == 528) {
        const uint8_t* data = page + row * Dim;
        const int scale = page[cache.page_size * Dim + row * 16 + col / 32];
        return static_cast<bf16>(
            ldexpf(__half2float(__half(__hip_cvt_fp8_to_halfraw(data[col], __HIP_E4M3))), scale - 127));
    }
    const uint8_t* data = page + row * (Dim / 2);
    const int nibble = (data[col / 2] >> (4 * (col & 1))) & 15;
    constexpr float values[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const uint8_t scale = page[cache.page_size * (Dim / 2) + row * 32 + col / 16];
    return static_cast<bf16>((nibble & 8 ? -values[nibble & 7] : values[nibble & 7])
                            * __half2float(__half(__hip_cvt_fp8_to_halfraw(scale, __HIP_E4M3))));
}

// Four waves compute the scores for 16 heads and 64 keys. Stage half
// the head dimension at a time to fit the decoded KV in LDS.
__device__ inline bool split(const Args& a) {
    using Short4 = short __attribute__((ext_vector_type(4)));
    using Float4 = float __attribute__((ext_vector_type(4)));
    constexpr int Tile = 16, Wave = 64, HeadTiles = Heads / Tile;
    constexpr int Chunk = Dim / 2, WaveCount = Threads / Wave;
    __shared__ bf16 kv[Keys][Chunk] __attribute__((aligned(16)));
    __shared__ float logits[Tile][Keys];
    __shared__ bf16 prob[Tile][Keys] __attribute__((aligned(16)));
    __shared__ int slots[Keys];
    const int tid = threadIdx.x;
    const int lane = tid % Wave, wave = tid / Wave, column = lane % Tile, depth = lane / Tile;
    const int swa_splits = (a.swa.width + Keys - 1) / Keys;
    bool worked = false;
    for (int task = blockIdx.x; task < a.tokens * HeadTiles * a.splits; task += Blocks) {
        const int head = task / a.splits * Tile;
        const int t = head / Heads, part = task % a.splits;
        const Cache& cache = part < swa_splits ? a.swa : a.extra;
        const int start = (part < swa_splits ? part : part - swa_splits) * Keys;
        const int length = min(cache.width, cache.lengths[t]);
        if (start >= length) {
            if (tid < Tile) {
                a.split_maxima[(head + tid) * a.splits + part] = -INFINITY;
                a.split_sums[(head + tid) * a.splits + part] = 0.f;
            }
            continue;
        }
        worked = true;
        if (tid < Keys) {
            const int slot = start + tid < length ? cache.indices[t * cache.index_stride + start + tid] : -1;
            slots[tid] = (slot >= 0 && slot / cache.page_size < cache.page_count) ? slot : -1;
        }
        __syncthreads();
        const auto load_kv = [&](int chunk) {
            for (int i = tid; i < Keys * Chunk; i += Threads) {
                const int slot = slots[i / Chunk], col = i % Chunk;
                kv[i / Chunk][col] = slot >= 0 ? cache_value(cache, slot, chunk * Chunk + col) : bf16(0);
            }
            __syncthreads();
        };

        const int key = wave * Tile + column;
        const auto* q = reinterpret_cast<const Short4*>(a.query + (head + column) * Dim);
        const auto* k = reinterpret_cast<const Short4*>(kv[key]);
        Float4 qk{};
        for (int chunk = 0; chunk < 2; ++chunk) {
            load_kv(chunk);
            for (int i = depth; i < Chunk / 4; i += Wave / Tile)
                qk = __builtin_hcu_mmac_f32_16x16x16_bf16(k[i], q[chunk * Chunk / 4 + i], qk);
            __syncthreads();
        }
        for (int i = 0; i < 4; ++i)
            logits[depth + 4 * i][key] = slots[key] >= 0 ? qk[i] : -INFINITY;
        __syncthreads();

        for (int h = wave; h < Tile; h += Threads / Wave) {
            const float logit = logits[h][lane];
            float hi = logit;
            for (int off = Keys / 2; off; off /= 2) hi = fmaxf(hi, __shfl_xor(hi, off, Keys));
            constexpr float Log2E = 1.4426950408889634f;
            const float scale2 = a.scale * Log2E;
            const float w = isfinite(hi) ? exp2f(fmaf(logit, scale2, -hi * scale2)) : 0.f;
            const float total = sum_lanes<Keys>(w);
            // Match the native FlashMLA probability conversion at BF16 ties.
            const uint16_t packed = (__float_as_uint(w) + 0x8000u) >> 16;
            prob[h][lane] = __builtin_bit_cast(bf16, packed);
            if (lane == 0) {
                const int row = (head + h) * a.splits + part;
                a.split_maxima[row] = hi * a.scale;
                a.split_sums[row] = total;
            }
        }
        __syncthreads();

        const auto* p = reinterpret_cast<const Short4*>(prob[column]);
        // The last QK pass left the upper half of KV in LDS.
        for (int chunk = 1; chunk >= 0; --chunk) {
            if (chunk == 0) load_kv(chunk);
            for (int col = wave * Tile + column; col < Chunk; col += WaveCount * Tile) {
                Float4 pv{};
                for (int i = depth; i < Keys / 4; i += Wave / Tile) {
                    const auto* k0 = reinterpret_cast<const short*>(kv[4 * i]);
                    const auto* k1 = reinterpret_cast<const short*>(kv[4 * i + 1]);
                    const auto* k2 = reinterpret_cast<const short*>(kv[4 * i + 2]);
                    const auto* k3 = reinterpret_cast<const short*>(kv[4 * i + 3]);
                    pv = __builtin_hcu_mmac_f32_16x16x16_bf16(
                        Short4{k0[col], k1[col], k2[col], k3[col]}, p[i], pv);
                }
                for (int i = 0; i < 4; ++i) {
                    const int row = (head + depth + 4 * i) * a.splits + part;
                    a.split_values[row * Dim + chunk * Chunk + col] = pv[i];
                }
            }
            __syncthreads();
        }
    }
    return worked;
}

__device__ inline void combine(const Args& a) {
    __shared__ float factors[MaxSplits];
    __shared__ float inverse;
    const int tid = threadIdx.x;
    for (int head = blockIdx.x; head < a.tokens * Heads; head += Blocks) {
        const int first = head * a.splits;
        const float sink = a.sink[head % Heads];
        if (tid == 0) {
            float hi = sink;
            for (int s = 0; s < a.splits; ++s) hi = fmaxf(hi, a.split_maxima[first + s]);
            float total = expf(sink - hi);
            for (int s = 0; s < a.splits; ++s) {
                const float sum = a.split_sums[first + s];
                factors[s] = sum > 0.f ? expf(a.split_maxima[first + s] - hi) : 0.f;
                total = fmaf(factors[s], sum, total);
            }
            inverse = total > 0.f ? 1.f / total : 0.f;
        }
        __syncthreads();
        for (int col = tid; col < Dim; col += Threads) {
            float v = 0.f;
            for (int s = 0; s < a.splits; ++s)
                if (factors[s] > 0) v = fmaf(factors[s], a.split_values[(first + s) * Dim + col], v);
            a.output[head * Dim + col] = static_cast<bf16>(v * inverse);
        }
        __syncthreads();
    }
}

}  // namespace dsv41_gfx936::sparse
