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
    float scale, *split_lse, *split_values;
    bf16* output;
    int tokens, splits;
};

// Convert E4M3 directly to the BF16 exponent of its scale group. The
// DTK V4 decoder expands a zero mantissa at exponent zero to 2^-35,
// before applying the page scale. The sign is retained for both zeros.
constexpr int V4ZeroExponent = 127 - 35;

__device__ inline bool normal_scale(int exponent) {
    return exponent > -V4ZeroExponent && exponent <= 119;
}

template <bool V4, bool Normal = false>
__device__ inline uint16_t unpack_fp8(uint8_t code, int exponent) {
    const unsigned mag = code & 127;
    if (!Normal && (!normal_scale(exponent) || (!V4 && mag == 127))) {
        const float v = __half2float(__half(__hip_cvt_fp8_to_halfraw(code, __HIP_E4M3)));
        return __builtin_bit_cast(uint16_t, bf16(ldexpf(v, exponent)));
    }
    unsigned raw = (mag << 4) + (exponent + 120) * 128;
    if (mag < 8) {
        raw = mag ? (__float_as_uint(float(mag)) >> 16) + (exponent - 9) * 128
                  : (V4 ? (exponent + V4ZeroExponent) * 128 : 0);
    }
    return (unsigned(code & 128) << 8) | raw;
}

__device__ inline bf16 cache_value(const Cache& cache, int slot, int col) {
    const uint8_t* page = cache.pages + (slot / cache.page_size) * cache.page_stride;
    const int row = slot % cache.page_size;
    if (cache.bytes == 584) {
        const uint8_t* data = page + row * CacheDataBytes;
        if (col >= NopeDim) return reinterpret_cast<const bf16*>(data + NopeDim)[col - NopeDim];
        const int scale = page[cache.page_size * CacheDataBytes + row * CacheScaleBytes + col / 64];
        return __builtin_bit_cast(bf16, unpack_fp8<true>(data[col], scale - 127));
    }
    if (cache.bytes == 528) {
        const uint8_t* data = page + row * Dim;
        const int scale = page[cache.page_size * Dim + row * 16 + col / 32];
        return __builtin_bit_cast(bf16, unpack_fp8<false>(data[col], scale - 127));
    }
    const uint8_t* data = page + row * (Dim / 2);
    const int nibble = (data[col / 2] >> (4 * (col & 1))) & 15;
    constexpr float values[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const uint8_t scale = page[cache.page_size * (Dim / 2) + row * 32 + col / 16];
    return static_cast<bf16>((nibble & 8 ? -values[nibble & 7] : values[nibble & 7])
                            * __half2float(__half(__hip_cvt_fp8_to_halfraw(scale, __HIP_E4M3))));
}

using Half4 = uint16_t __attribute__((ext_vector_type(4)));

// Load four adjacent cache values together. Each word stays inside a
// single scale group, including the 16-value E2M1 groups.
template <int Bytes>
__device__ inline Half4 cache_word(const Cache& cache, int slot, int col) {
    const uint8_t* page = cache.pages + (slot / cache.page_size) * cache.page_stride;
    const int row = slot % cache.page_size;
    if constexpr (Bytes == 584) {
        if (col >= NopeDim) {
            const auto* data = reinterpret_cast<const Half4*>(page + row * CacheDataBytes + NopeDim);
            return data[(col - NopeDim) / 4];
        }
    }
    constexpr int DataBytes = Bytes == 584 ? CacheDataBytes : (Bytes == 528 ? Dim : Dim / 2);
    constexpr int ScaleBytes = Bytes == 584 ? CacheScaleBytes : (Bytes == 528 ? 16 : 32);
    const auto* data = page + row * DataBytes;
    const auto* scales = page + cache.page_size * DataBytes + row * ScaleBytes;
    Half4 result;
    if constexpr (Bytes == 288) {
        const auto packed = *reinterpret_cast<const uint16_t*>(data + col / 2);
        const float scale = __half2float(__half(__hip_cvt_fp8_to_halfraw(scales[col / 16], __HIP_E4M3)));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned n = (packed >> (4 * i)) & 15;
            const unsigned exp = (n & 6) >> 1, mantissa = n & 1;
            const unsigned bits = exp ? ((126u + exp) << 23) | (mantissa << 22) : mantissa * 0x3f000000u;
            const bf16 value = static_cast<bf16>(__uint_as_float(bits | ((n & 8) << 28)) * scale);
            result[i] = __builtin_bit_cast(uint16_t, value);
        }
    } else {
        const auto packed = *reinterpret_cast<const uint32_t*>(data + col);
        const int exp = scales[col / (Bytes == 584 ? 64 : 32)] - 127;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto code = static_cast<uint8_t>(packed >> (8 * i));
            result[i] = unpack_fp8<Bytes == 584>(code, exp);
        }
    }
    return result;
}

template <int Bytes, int Chunk>
__device__ inline void fill_chunk(const Cache& cache, const int* slots, bf16 (*kv)[Chunk], int chunk) {
    constexpr int Words = Chunk / 4;
    for (int i = threadIdx.x; i < Keys * Words; i += Threads) {
        const int key = i / Words, word = i % Words, slot = slots[key];
        const Half4 values = slot >= 0 ? cache_word<Bytes>(cache, slot, chunk * Chunk + word * 4) : Half4{};
        reinterpret_cast<Half4*>(kv[key])[word ^ (key & 15)] = values;
    }
}

constexpr float Log2E = 1.4426950408889634f;
constexpr float Ln2 = 0.6931471805599453f;

// FlashMLA rounds ties upward for both probabilities and the BF16 output.
__device__ inline bf16 rounded(float w) {
    return __builtin_bit_cast(bf16, static_cast<uint16_t>((__float_as_uint(w) + 0x8000u) >> 16));
}

// The final log-sum-exp rounds the logarithm before adding the maximum.
__device__ inline float log_approx(float v) {
    float r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(__builtin_amdgcn_logf(v)), "v"(Ln2));
    return r;
}

__device__ inline int tiles(const Cache& c, int t) {
    return c.width ? (max(0, min(c.width, c.lengths[t])) + Keys - 1) / Keys : 0;
}

// Match FlashMLA's split scheduler. Each row costs five extra tile
// units. Adjacent tiles of a split share an online softmax accumulator.
__device__ inline int partition(const Args& a, int* max_tiles = nullptr) {
    constexpr int RowCost = 5;
    static_assert(MaxSplits + RowCost <= Blocks && Blocks % 4 == 0);
    if (a.tokens * (a.splits + RowCost) <= Blocks) return 1;
    int total = RowCost * a.tokens;
    int largest = 0;
    for (int t = 0; t < a.tokens; ++t) {
        const int n = tiles(a.swa, t) + tiles(a.extra, t);
        total += n;
        if (max_tiles) largest = max(largest, n);
    }
    if (max_tiles) *max_tiles = largest;
    return (total + Blocks - 1) / Blocks;
}

// Accumulate four keys in MMAC lane order before combining splits.
__device__ inline float sum_four(float w) {
    const int lane = threadIdx.x % 64;
    float sum = __shfl(w, lane & ~12);
#pragma unroll
    for (int i = 4; i < 16; i += 4) sum += __shfl(w, (lane & ~12) + i);
    return sum;
}

__device__ inline float sum_tile(float sum) {
    sum = sum_lanes<4>(sum);
    sum += __shfl_xor(sum, 32);
    return sum + __shfl_xor(sum, 16);
}

// Both specializations use the same LDS allocation.
struct SplitStorage {
    static constexpr int Tile = 16, Chunk = Dim / 2;
    bf16 kv[Keys][Chunk] __attribute__((aligned(16)));
    float logits[Tile][Keys];
    bf16 prob[Tile][Keys] __attribute__((aligned(16)));
    int slots[Keys];
    float prior[Tile], norm[Tile];
    uint16_t e4m3[256];
};

// Keep the generic decoder out of the inlined V4 path. It is only
// needed for other formats, misaligned pages or exceptional scales.
__device__ __noinline__ void load_chunk(const Cache& cache, SplitStorage& sm, int chunk) {
    constexpr int Chunk = SplitStorage::Chunk;
    const auto& slots = sm.slots;
    auto& kv = sm.kv;
    if ((reinterpret_cast<uintptr_t>(cache.pages) | cache.page_stride) % alignof(Half4) == 0) {
        if (cache.bytes == 584) fill_chunk<584>(cache, slots, kv, chunk);
        else if (cache.bytes == 528) fill_chunk<528>(cache, slots, kv, chunk);
        else fill_chunk<288>(cache, slots, kv, chunk);
    } else {
        for (int i = threadIdx.x; i < Keys * Chunk; i += Threads) {
            const int k = i / Chunk, col = i % Chunk, slot = slots[k];
            kv[k][col ^ ((k & 15) * 4)] = slot >= 0 ? cache_value(cache, slot, chunk * Chunk + col) : bf16(0);
        }
    }
    __syncthreads();
}

// A single 64-key tile needs no online rescaling or accumulator carry.
template <bool SingleTile, int QueryHeads>
__device__ __forceinline__ bool split_impl(const Args& a, int group, int max_tiles, SplitStorage& sm) {
    using Short4 = short __attribute__((ext_vector_type(4)));
    using Short2 = short __attribute__((ext_vector_type(2)));
    using Float4 = float __attribute__((ext_vector_type(4)));
    constexpr int Tile = SplitStorage::Tile, Wave = 64;
    constexpr int HeadTile = QueryHeads < Tile ? QueryHeads : Tile, HeadTiles = QueryHeads / HeadTile;
    static_assert(QueryHeads == Heads || QueryHeads == 8);
    constexpr int Chunk = SplitStorage::Chunk, WaveCount = Threads / Wave;
    auto& kv = sm.kv;
    auto& logits = sm.logits;
    auto& prob = sm.prob;
    auto& slots = sm.slots;
    auto& prior = sm.prior;
    auto& norm = sm.norm;
    const int tid = threadIdx.x;
    const int lane = tid % Wave, wave = tid / Wave, column = lane % Tile, depth = lane / Tile;

    const int jobs = a.tokens * HeadTiles;
    // Bound the work by the longest live row. a.splits is still the
    // scratch stride, which can be sized for a much longer context.
    // A single row has one 64-key tile per split. When the grid has room,
    // use two or four CTAs per head tile. They repeat QK independently,
    // but own disjoint halves or quarters of PV and share one LSE writer.
    const int parts = a.tokens == 1 ? tiles(a.swa, 0) + tiles(a.extra, 0)
                                    : (max_tiles + group - 1) / group;
    const int row_shift = a.tokens != 1 && QueryHeads == Heads ? 0
        : jobs * parts <= Blocks / 4 ? 2 : jobs * parts <= Blocks / 2 ? 1 : 0;
    const float scale2 = a.scale * Log2E;
    // One table entry per thread. The slots barrier below also publishes the
    // table. Normal page scales only shift the BF16 exponent.
    static_assert(Threads == 256);
    auto& e4m3 = sm.e4m3;
    e4m3[tid] = unpack_fp8<true, true>(tid, 0);
    bool worked = false;
    // Map the token/head blocks first. Short sequences only occupy
    // the first few splits and would otherwise revisit the same CUs.
    // Reverse alternate strips so that two tail tiles can share a CU
    // while the neighboring CUs finish their full tiles.
    const int stride = Blocks >> row_shift;
    int index = int(blockIdx.x) >> row_shift;
    for (int base = 0; base < jobs * parts; base += stride) {
        // A half-full last strip can use two CTAs per job for PV.
        const int shift = SingleTile || QueryHeads < Heads ? row_shift : int(jobs * parts - base <= Blocks / 2);
        const int shard = int(blockIdx.x) & ((1 << shift) - 1);
        const int task = base + (SingleTile || QueryHeads < Heads ? index : index >> shift);
        if constexpr (SingleTile) index = stride - 1 - index;
        if (task >= jobs * parts) break;
        const int head = task % jobs * HeadTile, part = task / jobs, t = head / QueryHeads;
        const int swa_splits = tiles(a.swa, t), end = min((part + 1) * group, swa_splits + tiles(a.extra, t));
        Float4 acc_low[2][2]{}, acc_high[2][2]{};
        float maxima[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, sums[4]{};
        for (int tile = part * group; tile < end; ++tile) {
            const bool first = SingleTile || tile == part * group, last = SingleTile || tile + 1 == end;
            const Cache& cache = tile < swa_splits ? a.swa : a.extra;
            const int start = (tile < swa_splits ? tile : tile - swa_splits) * Keys;
            const int length = min(cache.width, cache.lengths[t]);
            worked = true;
            if (tid < Keys) {
                int slot = -1;
                if (start + tid < length) {
                    // Local SWA mirrors are rings, with one starting position per query.
                    if (QueryHeads < Heads && tile < swa_splits)
                        slot = (cache.indices[t] - start - tid) & (cache.page_count - 1);
                    else if (QueryHeads < Heads && !cache.indices) slot = start + tid;
                    else slot = cache.indices[t * cache.index_stride + start + tid];
                }
                const int64_t capacity = int64_t(cache.page_size) * cache.page_count;
                slots[tid] = (slot >= 0 && slot < capacity) ? slot : -1;
            }
            __syncthreads();
            const int key = wave * Tile + column;
            const int query = t * Heads + head % QueryHeads + column % HeadTile;
            const auto* q = reinterpret_cast<const Short4*>(a.query + query * Dim);
            auto* k = reinterpret_cast<Short4*>(kv[key]);
            Float4 qk{};
            // Each group of four lanes owns one V4 key. Read it once for
            // both QK and PV, keeping the upper half until PV needs it.
            const int slot = slots[key];
            struct alignas(16) Pack { uint32_t words[4]; };
            // Shift the lookup result for padded keys to exact BF16 zero.
            // Valid keys overwrite the packs and the scale bytes together.
            Pack packed[7]{};
            Short4 tail[4]{}, upper[16];
            uint64_t scales = (127 - V4ZeroExponent) * 0x0101010101010101ull;
            bool direct = cache.bytes == 584 &&
                          ((reinterpret_cast<uintptr_t>(cache.pages) | cache.page_stride) & 15) == 0;
            if (direct) {
                bool normal = true;
                if (slot >= 0) {
                    const unsigned size = cache.page_size;
                    const unsigned page_index = (size & (size - 1)) == 0
                        ? unsigned(slot) >> __builtin_ctz(size) : unsigned(slot) / size;
                    const auto* page = cache.pages + page_index * cache.page_stride;
                    const int row = slot - page_index * size;
                    const auto* data = page + row * CacheDataBytes;
                    const auto* scale = page + cache.page_size * CacheDataBytes + row * CacheScaleBytes;
                    scales = *reinterpret_cast<const uint64_t*>(scale);
#pragma unroll
                    for (int j = 0; j < 7; ++j) {
                        packed[j] = *reinterpret_cast<const Pack*>(data + j * 64 + depth * 16);
                        normal &= normal_scale(int((scales >> (8 * j)) & 255) - 127);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        tail[i] = reinterpret_cast<const Short4*>(data + NopeDim + depth * 32)[i];
                }
                // A whole CTA must take the same path through the LDS barriers.
                direct = !__syncthreads_or(!normal);
            }
            const auto offset = [&](int i) { return i / 4 * 16 + depth * 4 + i % 4; };
            // Native QK consumes the upper half first. Skip fully padded
            // 16-key groups in both QK and PV for a single-tile split.
            const bool active = !SingleTile || start + wave * Tile < length;
            if (direct && active) {
#pragma unroll
                for (int chunk = 1; chunk >= 0; --chunk) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int stripe = chunk * 4 + i / 4;
                        Short4 v;
                        if (stripe == 7) v = tail[i % 4];
                        else {
                            const uint32_t word = packed[stripe].words[i % 4];
                            const int e = int((scales >> (8 * stripe)) & 255) - 127;
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                v[j] = e4m3[uint8_t(word >> (8 * j))] + e * 128;
                        }
                        qk = __builtin_hcu_mmac_f32_16x16x16_bf16(v, q[chunk * Chunk / 4 + offset(i)], qk);
                        if (chunk) upper[i] = v;
                        else if (SingleTile || !(shard & 1)) k[offset(i) ^ column] = v;
                    }
                }
            } else if (!direct) {
                for (int chunk = 1; chunk >= 0; --chunk) {
                    load_chunk(cache, sm, chunk);
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        qk = __builtin_hcu_mmac_f32_16x16x16_bf16(
                            k[offset(i) ^ column], q[chunk * Chunk / 4 + offset(i)], qk);
                    __syncthreads();
                }
            }
            for (int i = 0; i < HeadTile / 4; ++i)
                logits[depth + 4 * i][key] = slots[key] >= 0 ? qk[i] : -INFINITY;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < HeadTile / 4; ++i) {
                const int h = 4 * i + wave;
                const float logit = logits[h][lane];
                float hi = fmaxf(maxima[i], logit);
                for (int off = Keys / 2; off; off /= 2) hi = fmaxf(hi, __shfl_xor(hi, off, Keys));
                const float w = isfinite(hi) ? __builtin_amdgcn_exp2f(fmaf(logit, scale2, -hi * scale2)) : 0.f;
                const float alpha = first || !isfinite(maxima[i])
                    ? 0.f : __builtin_amdgcn_exp2f((maxima[i] - hi) * scale2);
                sums[i] = fmaf(sums[i], alpha, sum_four(w));
                if (last) sums[i] = sum_tile(sums[i]);
                maxima[i] = hi;
                prob[h][lane ^ (h * 4)] = rounded(w);
                if (lane == 0) {
                    prior[h] = alpha;
                    if (last) {
                        const int row = (head + h) * a.splits + part;
                        norm[h] = sums[i] > 0.f ? __builtin_amdgcn_rcpf(sums[i]) : 0.f;
                        if (shard == 0) a.split_lse[row] = fmaf(hi, a.scale, __builtin_amdgcn_logf(sums[i]) * Ln2);
                    }
                }
            }
            __syncthreads();
            const auto* p = reinterpret_cast<const Short4*>(prob[column % HeadTile]);
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                if (shift && (shard & 1) != chunk) continue;
                if (chunk == 1) {
                    if (direct) {
                        if (active) {
#pragma unroll
                            for (int i = 0; i < 16; ++i) k[offset(i) ^ column] = upper[i];
                        }
                        __syncthreads();
                    } else load_chunk(cache, sm, chunk);
                }
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    if (shift == 2 && shard / 2 != pass) continue;
                    const int col = wave * Tile + column + pass * WaveCount * Tile;
                    Float4 low{}, high{};
                    const auto ptr = [&](int i) {
                        const int row = (head + depth + 4 * i) * a.splits + part;
                        return reinterpret_cast<float2*>(a.split_values + row * Dim + chunk * Chunk) + col;
                    };
                    if (!first) {
#pragma unroll
                        for (int i = 0; i < HeadTile / 4; ++i) {
                            low[i] = acc_low[chunk][pass][i] * prior[depth + 4 * i];
                            high[i] = acc_high[chunk][pass][i] * prior[depth + 4 * i];
                        }
                    }
#pragma unroll
                    for (int i = depth; i < Keys / 4; i += Wave / Tile) {
                        if (SingleTile && start + (i - depth) * 4 >= length) break;
                        const auto load = [&](int row) {
                            return reinterpret_cast<const Short2*>(kv[row])[col ^ ((row & 15) * 2)];
                        };
                        const auto k0 = load(4 * i), k1 = load(4 * i + 1);
                        const auto k2 = load(4 * i + 2), k3 = load(4 * i + 3);
                        low = __builtin_hcu_mmac_f32_16x16x16_bf16(
                            Short4{k0[0], k1[0], k2[0], k3[0]}, p[i ^ (column % HeadTile)], low);
                        high = __builtin_hcu_mmac_f32_16x16x16_bf16(
                            Short4{k0[1], k1[1], k2[1], k3[1]}, p[i ^ (column % HeadTile)], high);
                    }
                    acc_low[chunk][pass] = low;
                    acc_high[chunk][pass] = high;
                    if (last) {
#pragma unroll
                        for (int i = 0; i < HeadTile / 4; ++i) {
                            const float scale = norm[depth + 4 * i];
                            *ptr(i) = {low[i] * scale, high[i] * scale};
                        }
                    }
                }
                __syncthreads();
            }
            if constexpr (SingleTile) break;
        }
    }
    return worked;
}

// The DP and TP sparse paths are mutually exclusive in a K2 launch.
__device__ __forceinline__ SplitStorage& split_storage() {
    __shared__ SplitStorage sm;
    return sm;
}

template <int QueryHeads = Heads>
__device__ __forceinline__ bool split(const Args& a) {
    auto& sm = split_storage();
    int max_tiles = a.splits;
    const int group = partition(a, &max_tiles);
    return group == 1 ? split_impl<true, QueryHeads>(a, 1, max_tiles, sm)
                      : split_impl<false, QueryHeads>(a, group, max_tiles, sm);
}

// For one row, use all four waves per head. Keep the 32-lane reductions
// identical while distributing each head's 256 pairs over the CTA.
template <int Lanes, int LocalHeads = 0, typename Rotate>
__device__ inline void combine(const Args& a, Rotate rotate, int local_parts = 0) {
    // Keep the one-row CTA at two columns per lane. With fewer lanes,
    // combine four adjacent FP32 values and publish one packed BF16 vector.
    constexpr int Wave = 32, Width = Lanes == Threads ? 2 : 4;
    constexpr bool striped = LocalHeads && Lanes == Wave;
    constexpr int SlicesPerHead = striped ? Dim / (Width * Wave) : 1;
    constexpr int Vectors = Dim / (Width * Lanes * SlicesPerHead);
    using Values = float __attribute__((ext_vector_type(Width)));
    using Output = bf16 __attribute__((ext_vector_type(Width)));
    constexpr int Waves = Blocks * (Threads / Lanes);
    static_assert(Lanes == Wave || Lanes == Threads);
    static_assert(MaxSplits <= 3 * Wave);
    const int lane = threadIdx.x % Wave;
    int column = threadIdx.x % Lanes;
    int wave = Lanes == Threads ? int(blockIdx.x)
                                : 2 * (blockIdx.x + (threadIdx.x / 64) * Blocks) + threadIdx.x % 64 / Wave;
    bool store = true;
    constexpr int QueryHeads = LocalHeads ? LocalHeads : Heads;
    constexpr bool single = LocalHeads && Lanes == Threads;
    if constexpr (striped) {
        // Split each of the 48 verify heads into four 128-column strips.
        // Keep each LSE reduction in its original 32 lanes.
        const int strip = (threadIdx.x / Wave) * Blocks + blockIdx.x;
        column += (strip % SlicesPerHead) * Wave;
        wave = strip / SlicesPerHead;
    } else if constexpr (single) {
        // Ten CTAs per local head. All 32 lanes still participate in the
        // original LSE reduction even for a 25- or 26-pair output slice.
        constexpr int Slices = Blocks / LocalHeads;
        static_assert(Lanes == Threads && Blocks % LocalHeads == 0 && Slices * Wave >= Lanes);
        if (threadIdx.x >= Wave) return;
        wave = blockIdx.x % LocalHeads;
        const int slice = blockIdx.x / LocalHeads;
        column = slice * Lanes / Slices + lane;
        store = column < (slice + 1) * Lanes / Slices;
        if (!store) column = 0;
    }
    const int group = single ? 1 : partition(a);
    for (int head = wave; head < (single ? QueryHeads : a.tokens * QueryHeads); head += Waves) {
        const int t = head / QueryHeads;
        const int n = single ? local_parts : (tiles(a.swa, t) + tiles(a.extra, t) + group - 1) / group;
        const int first = head * a.splits;
        const float sink = a.sink[head % QueryHeads];
        const float x = lane < n ? a.split_lse[first + lane] : -INFINITY;
        const float y = lane + Wave < n ? a.split_lse[first + lane + Wave] : -INFINITY;
        const float z = lane + 2 * Wave < n ? a.split_lse[first + lane + 2 * Wave] : -INFINITY;
        float lse;
        if (n > 1) {
            float hi = fmaxf(fmaxf(x, z), y);
            for (int i = Wave / 2; i; i >>= 1) hi = fmaxf(hi, __shfl_xor(hi, i, Wave));
            // Fold columns 0+64 before 32, matching the original 64-lane reduction.
            const float total = sum_lanes<Wave>((__builtin_amdgcn_exp2f((x - hi) * Log2E) +
                                                 __builtin_amdgcn_exp2f((z - hi) * Log2E)) +
                                                __builtin_amdgcn_exp2f((y - hi) * Log2E));
            lse = hi + log_approx(total);
        } else {
            lse = __shfl(x, 0, Wave);
        }
        const float e = __builtin_amdgcn_exp2f(-fabsf(sink - lse) * Log2E);
        const float numerator = sink > lse ? e : 1.f;
        const float inverse = __builtin_amdgcn_rcpf(1.f + e);
        const float adj = numerator * inverse;
        const auto factor = [&](float z) {
            if (!isfinite(z)) return 0.f;
            return n == 1 ? numerator : __builtin_amdgcn_exp2f((z - lse) * Log2E) * adj;
        };
        const float p = factor(x), q = factor(y), r = factor(z);
        Values values[Vectors]{};
#pragma unroll 4
        for (int s = 0; s < n; ++s) {
            const float weight = __shfl(s < Wave ? p : s < 2 * Wave ? q : r, s % Wave, Wave);
            const auto* v = reinterpret_cast<const Values*>(a.split_values + (first + s) * Dim);
#pragma unroll
            for (int i = 0; i < Vectors; ++i) {
                const Values val = v[column + i * Lanes];
#pragma unroll
                for (int j = 0; j < Width; ++j)
                    values[i][j] = fmaf(weight, val[j], values[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < Vectors; ++i) {
            // FlashMLA's unsplit path multiplies by the reciprocal last.
            Values v = values[i];
            if (n == 1) v *= inverse;
            Output out;
#pragma unroll
            for (int j = 0; j < Width; ++j) out[j] = rounded(v[j]);
            const int col = (column + i * Lanes) * Width;
            if constexpr (!LocalHeads) *reinterpret_cast<Output*>(a.output + head * Dim + col) = out;
            if (store) rotate(head, col, out);
        }
    }
}

}  // namespace dsv41_gfx936::sparse
