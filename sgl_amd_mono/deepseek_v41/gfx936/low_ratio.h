// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 ratios 1 and 2 on DTK's V4 cache and 64-slot index pages.
#pragma once

#include "attention_cache.h"
#include "dense_tiles.h"

namespace dsv41_gfx936::low {

constexpr int Rows = dense::MaxRows, Hidden = dense::Hidden, Dim = 512, Heads = 32;
constexpr int IndexDim = 128, IndexPage = 64, PageBytes = IndexPage * 68;
constexpr int TopK = 512;
constexpr int BlockKeys = 8, CandidateBlocks = 2048, CandidateKeys = BlockKeys * CandidateBlocks;
using Short4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(2)));
using I32 = int __attribute__((ext_vector_type(4)));

union Scratch {
    struct {
        // Scoring still reads these fields while writing the second histogram plane.
        bf16 weights[Rows][Heads];
        int8_t q[Rows][Heads][IndexDim];
        uint8_t q_scale[Rows][Heads][4];
        bf16 raw[Rows][2 * Dim], latent[Rows][Dim], key[Rows][IndexDim];
        bf16 query[Rows][Heads][IndexDim];
    };
    // Reuse the projection scratch. Alternate planes so the next pass
    // can start while other CTAs are still reading this pass.
    int histogram[2][Blocks][Threads];
};
static_assert(offsetof(Scratch, raw) <= sizeof(Scratch::histogram[0]));

struct Args {
    int ratio, ring_size, page_size, page_stride, table_stride;
    bool raw_loc_i64;
    const bf16 *compress, *norm, *wk, *k_norm, *head_weights;
    Projection wq;
    const int64_t *request, *out_loc;
    const void* raw_loc;
    const int *table, *lengths;
    float* ring;
    uint8_t *cache, *index;
    int* selected;
    int* candidates;
    unsigned* keys;
    Scratch* s;
};

// DTK uses two different K orders for these BF16 projections. Keep
// the FP32 partials in that order until the final BF16 conversion.
template <int K, int Tokens, bool Gate = false>
__device__ inline void project(const bf16* x, const bf16* w, bf16* out, int stride, int tile) {
    constexpr int Parts = Gate ? 4 : (K == Dim ? 16 : 8);
    __shared__ float2 partials[Parts][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int c = lane % 16, depth = lane / 16;
    const auto* a = reinterpret_cast<const Short4*>(x + (c % Tokens) * K);
    const auto* b = reinterpret_cast<const Short4*>(w + (tile * 16 + c) * K);
    const auto pair = [&](int i, Float4 acc) {
        acc = __builtin_hcu_mmac_f32_16x16x16_bf16(b[i], a[i], acc);
        return __builtin_hcu_mmac_f32_16x16x16_bf16(b[i + 1], a[i + 1], acc);
    };
    for (int part = wave; part < Parts; part += 4) {
        Float4 sum{};
        if constexpr (Gate) {
            // C2 gate/KV and head weights use four K64 stripes per K256.
            for (int i = part * 16 + depth * 2; i < K / 4; i += 64)
                sum = pair(i + 8, pair(i, sum));
        } else {
            // C1 KV and WK fold sixteen K32 fragments per K512. The two
            // trailing K512 groups of C1 share the first two accumulators.
            const int start = K == Dim ? part : 0;
            const int base = K == Dim ? 0 : part * 128;
#pragma unroll
            for (int j = start; j < start + (K == Dim ? 1 : 16); ++j) {
                const int i = base + depth * 32 + (j / 8) * 4 + ((j / 2) % 4) * 8 + (j % 2) * 2;
                Float4 acc = pair(i, {});
                if constexpr (K == Hidden) {
                    if (part < 2) acc = pair(i + 1024, acc);
                }
                sum += acc;
            }
        }
        partials[part][lane] = {sum[0], sum[1]};
    }
    __syncthreads();
    const int row = depth + wave * 4;
    if (row < Tokens) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < Parts; ++i)
            v += wave == 0 ? partials[i][lane].x : partials[i][lane].y;
        out[row * stride + tile * 16 + c] = static_cast<bf16>(v);
    }
}

__device__ inline bool scoring(const Args& a, int t) {
    return a.lengths[t] > TopK;
}

template <int Tokens>
__device__ inline bool projections(const Args& a, const bf16* x) {
    // Reserve the same Q RMSNorm and SWA slots for decode and verify.
    const int tile = int(blockIdx.x) - 2 * Rows;
    if (tile < 0) return false;
    if (a.compress && tile < a.ratio * Dim / 16) {
        if (a.ratio == 2) project<Hidden, Tokens, true>(x, a.compress, a.s->raw[0], 2 * Dim, tile);
        else project<Hidden, Tokens>(x, a.compress, a.s->raw[0], 2 * Dim, tile);
        return true;
    }
    if (tile >= 64 && tile < 66 && scoring(a, Tokens - 1)) {
        project<Hidden, Tokens, true>(x, a.head_weights, a.s->weights[0], Heads, tile - 64);
        return true;
    }
    return false;
}

template <int Lanes>
__device__ inline float maximum(float v) {
#pragma unroll
    for (int off = Lanes / 2; off; off /= 2)
        v = fmaxf(v, __shfl_xor(v, off, Lanes));
    return v;
}

__device__ inline float round_fp4(float x) {
    const float mag = fabsf(x);
    const float step = mag < 2.f ? .5f : mag < 4.f ? 1.f : 2.f;
    return copysignf(fminf(6.f, nearbyintf(mag / step) * step), x);
}

__device__ inline float2 rotate(float x, float y, const float* cs) {
    return {float(bf16(x * cs[0] - y * cs[1])), float(bf16(x * cs[1] + y * cs[0]))};
}

__device__ inline int exponent(float x) {
    const unsigned bits = __float_as_uint(x);
    return int((bits >> 23) + ((bits & 0x7fffffu) != 0));
}

__device__ inline float pool_pair(float v0, float s0, float v1, float s1) {
    const float e = expf(-fabsf(s0 - s1));
    const float x = s0 < s1 ? e : 1.f, y = s0 < s1 ? 1.f : e;
    // DTK rounds the weighted sum before the division.
    return float(bf16(fmaf(v0, x, v1 * y) / (1.f + e)));
}

// A ratio-two group publishes the even row into the request's ring. Odd
// rows within the same verify step can read their partner directly from raw.
__device__ inline void store(const Args& a, const SwaStore& swa, int t) {
    const int tid = threadIdx.x, col = 2 * tid;
    const int64_t pos = rope_position(swa, t);
    const bf16* src = a.s->raw[t];
    const int64_t slot = a.out_loc[t];
    float x = float(src[col]), y = float(src[col + 1]);
    if (a.ratio == 2) {
        const int64_t raw_slot = a.raw_loc_i64 ? static_cast<const int64_t*>(a.raw_loc)[t]
                                               : static_cast<const int32_t*>(a.raw_loc)[t];
        if (pos < 0 || raw_slot <= 0) return;
        float* ring = a.ring + *a.request * a.ring_size * 2 * Dim;
        if (!(pos & 1)) {
            a.s->latent[t][col] = a.s->latent[t][col + 1] = bf16(0);
            float* dst = ring + (pos % a.ring_size) * 2 * Dim;
#pragma unroll
            for (int i = tid; i < 2 * Dim; i += Threads) dst[i] = float(src[i]);
            return;
        }
        const float* old = ring + ((pos - 1) % a.ring_size) * 2 * Dim;
        auto previous = [&](int k) { return t ? float(a.s->raw[t - 1][k]) : old[k]; };
        x = pool_pair(previous(col), previous(Dim + col), x, float(src[Dim + col]));
        y = pool_pair(previous(col + 1), previous(Dim + col + 1), y, float(src[Dim + col + 1]));
    }
    if (slot < 0 || pos < 0 || pos >= swa.max_position) return;
    __shared__ float parts[Threads / 32];
    const float sq = sum_lanes<32>(x * x + y * y);
    if (tid % 32 == 0) parts[tid / 32] = sq;
    __syncthreads();
    // Both C1 and C2 fold the eight warp partials in address order.
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < Threads / 32; ++i) total += parts[i];
    const float inv = rsqrtf(total / Dim + 1e-20f);
    const bf16 u = bf16((x * inv) * float(a.norm[col]));
    const bf16 v = bf16((y * inv) * float(a.norm[col + 1]));
    a.s->latent[t][col] = u;
    a.s->latent[t][col + 1] = v;
    float2 kv{float(u), float(v)};
    if (col >= NopeDim)
        kv = rotate(kv.x, kv.y, swa.frequencies + (pos - a.ratio + 1) * RopeDim + col - NopeDim);
    // The HCU compressor rounds its per-16 FP4 scale to three mantissa bits
    // before converting the reconstructed row to V4 paged KV.
    const float absmax = maximum<8>(fmaxf(fabsf(kv.x), fabsf(kv.y)));
    unsigned bits = __float_as_uint(fminf(448.f, fmaxf(0.001953125f, absmax * (1.f / 6.f))));
    bits += 0x7ffffu + ((bits >> 20) & 1);
    const float scale = __uint_as_float(bits & 0xfff00000u);
    x = round_fp4(kv.x / scale) * scale;
    y = round_fp4(kv.y / scale) * scale;
    auto* page = a.cache + (slot / a.page_size) * a.page_stride;
    const int row = slot % a.page_size;
    uint8_t* data = page + row * CacheDataBytes;
    if (col >= NopeDim) {
        auto* dst = reinterpret_cast<bf16*>(data + NopeDim);
        dst[col - NopeDim] = bf16(x);
        dst[col + 1 - NopeDim] = bf16(y);
    } else {
        const float amax = maximum<32>(fmaxf(fabsf(x), fabsf(y)));
        const int e = exponent(fmaxf(1e-4f, amax) / 224.f);
        const float inv_scale = __uint_as_float((254 - e) << 23);
        reinterpret_cast<uint16_t*>(data)[tid] = __hip_fp8x2_e4m3(float2{x * inv_scale, y * inv_scale}).__x;
        if (tid % 32 == 0) page[a.page_size * CacheDataBytes + row * CacheScaleBytes + col / 64] = e;
    }
}

__device__ inline int nibble(float v) {
    const float a = fabsf(v);
    const int code = a <= 2.f ? int(2.f * a) : a <= 4.f ? int(a) + 2 : 7;
    return (v < 0 ? 8 : 0) | code;
}

// One wave per index head. Keys retain the native packed layout, queries
// are consumed immediately as signed E2M1 values in half-unit increments.
template <bool Key>
__device__ inline void pack(const Args& a, const SwaStore& swa, int t, int h, const bf16* query = nullptr) {
    const int lane = threadIdx.x % 64, col = 2 * lane;
    const int64_t pos = rope_position(swa, t) - (Key ? a.ratio - 1 : 0);
    const bf16* src = Key ? a.s->key[t] : query ? query + (t * Heads + h) * IndexDim : a.s->query[t][h];
    float x = float(src[col]), y = float(src[col + 1]);
    if constexpr (Key) {
        if (a.out_loc[t] < 0) return;
        const float inv = rsqrtf(sum_lanes<64>(x * x + y * y) / IndexDim + 1e-20f);
        x = float(bf16((x * inv) * float(a.k_norm[col])));
        y = float(bf16((y * inv) * float(a.k_norm[col + 1])));
    }
    if (col >= IndexDim - RopeDim && pos >= 0 && pos < swa.max_position) {
        const float2 v = rotate(x, y, swa.frequencies + pos * RopeDim + col - (IndexDim - RopeDim));
        x = v.x;
        y = v.y;
    }
    const float amax = maximum<16>(fmaxf(fabsf(x), fabsf(y)));
    int e = exponent(fmaxf(0x1p-126f, amax / 6.f));
    const float inv = __uint_as_float((254 - e) << 23);
    x = round_fp4(x * inv);
    y = round_fp4(y * inv);
    if constexpr (Key) {
        // The native index cache requantizes from the rounded group maximum.
        const float peak = maximum<16>(fmaxf(fabsf(x), fabsf(y)));
        const int stored = exponent(fmaxf(1e-4f, (peak * __uint_as_float(e << 23)) / 6.f));
        const float adjust = __uint_as_float((127 + e - stored) << 23);
        x = round_fp4(x * adjust);
        y = round_fp4(y * adjust);
        e = stored;
        const int64_t slot = a.out_loc[t];
        uint8_t* page = a.index + (slot / IndexPage) * PageBytes;
        const int k = slot % IndexPage;
        page[k * 64 + lane] = nibble(x) | (nibble(y) << 4);
        if (lane % 16 == 0) page[IndexPage * 64 + k * 4 + lane / 16] = e;
    } else {
        int8_t* dst = a.s->q[t][h];
        dst[col] = int8_t(x * 2.f);
        dst[col + 1] = int8_t(y * 2.f);
        if (lane % 16 == 0) a.s->q_scale[t][h][lane / 16] = e;
    }
}

__device__ inline int unpack(uint16_t w) {
    // Expand the nibbles, look up both signs of E2M1 in half-units,
    // then use each sign bit to select its own output byte.
    const unsigned n = __builtin_amdgcn_perm(w >> 4, w, 0x05010400u);
    const unsigned code = n & 0x07070707u;
    const unsigned pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, code);
    const unsigned neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, code);
    return __builtin_amdgcn_perm(neg, pos, 0x03020100u | ((n & 0x08080808u) >> 1));
}

__device__ inline bool reindex(const Args& a, int t) {
    return a.candidates && !a.compress && a.lengths[t] > CandidateKeys;
}

__device__ inline int position(const Args& a, int t, int k) {
    if (!reindex(a, t)) return k;
    return a.candidates[t * CandidateBlocks + k / BlockKeys] * BlockKeys + k % BlockKeys;
}

__device__ inline int key_count(const Args& a, int t) {
    if (!reindex(a, t)) return a.lengths[t];
    // The kept blocks are in logical order. Only the newest can be partial.
    return CandidateKeys - max(0, position(a, t, CandidateKeys - 1) + 1 - a.lengths[t]);
}

__device__ inline unsigned* block_scores(const Args& a, int t) {
    const int capacity = a.table_stride * IndexPage;
    return a.keys + Rows * capacity + t * (capacity / BlockKeys);
}

struct Selection {
    int row, first, count;
    bool blocks, fused;

    __device__ int span(int size) const {
        // A fused CTA owns four whole 16-key scoring tiles per iteration.
        const int alignment = fused ? 16 * (Threads / 64) : 4;
        return count ? (size + alignment * count - 1) / (alignment * count) * alignment : size;
    }
};

// One wave scores 16 keys against all 32 heads. Scaling follows each
// MMAC, since every group of 32 coordinates has its own E8M0 scale.
template <int Tokens>
__device__ inline bool scores(const Args& a, const Selection& part) {
    const int lane = threadIdx.x % 64, c = lane % 16, d = lane / 16;
    // Keep each wave on one row to reuse its quantized query and scales.
    const int wave = dense::wave_index(), t = part.fused ? part.row : wave % Tokens;
    const int waves = part.fused ? Threads / 64 : (dense::Waves + Tokens - 1 - t) / Tokens;
    const int length = key_count(a, t);
    int start = wave / Tokens * 16, last = length;
    __shared__ int counts[Threads];
    if (part.fused) {
        const int span = part.span(length), base = (int(blockIdx.x) - part.first) * span;
        start = base + threadIdx.x / 64 * 16;
        last = min(length, base + span);
        counts[threadIdx.x] = 0;
        __syncthreads();
    } else if (length <= TopK || start >= length) return false;
    I8 q[2][4];
    unsigned qs[2][4];
    float w[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto* query = reinterpret_cast<const I8*>(a.s->q[t][h * 16 + c]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int head = h * 16 + d + 4 * i;
            q[h][i] = query[i * 4 + d];
            qs[h][i] = *reinterpret_cast<const unsigned*>(a.s->q_scale[t][head]);
            w[h][i] = float(a.s->weights[t][head]) * (1.f / 64.f);
        }
    }
    for (int tile = start; tile < last; tile += 16 * waves) {
        const int k = tile + c;
        const int pos = position(a, t, k);
        const int page = a.table[t * a.table_stride + pos / IndexPage];
        const uint8_t* base = a.index + page * PageBytes;
        const auto* key = reinterpret_cast<const uint32_t*>(base + (pos % IndexPage) * 64);
        const unsigned scales = reinterpret_cast<const unsigned*>(base + IndexPage * 64)[pos % IndexPage];
        Float4 sums[2]{};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t bits = key[g * 4 + d];
            const I8 kv{unpack(bits), unpack(bits >> 16)};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const I32 dot = __builtin_hcu_mmac_i32_16x16x32_i8(kv, q[h][g], I32{});
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = int((scales >> (8 * g)) & 255u) + int((qs[h][i] >> (8 * g)) & 255u) - 129;
                    sums[h][i] += float(dot[i]) * __uint_as_float(unsigned(e) << 23);
                }
            }
        }
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                total += fmaxf(0.f, sums[h][i]) * w[h][i];
            }
        }
        total += __shfl_xor(total, 32);
        total += __shfl_xor(total, 16);
        if (d == 0) {
            // Store the sortable FP32 bits once for all four radix passes.
            const unsigned v = __float_as_uint(total);
            unsigned score = k < length ? v ^ (v >> 31 ? ~0u : 0x80000000u) : 0;
            if (k < length) a.keys[t * a.table_stride * IndexPage + k] = score;
            if (part.fused && k < length) atomicAdd(counts + (score >> 24), 1);
            if (a.candidates && a.compress && length > CandidateKeys) {
#pragma unroll
                for (int delta = BlockKeys / 2; delta; delta /= 2)
                    score = max(score, __shfl_xor(score, delta));
                if (k % BlockKeys == 0 && k < length) block_scores(a, t)[k / BlockKeys] = score;
            }
        }
    }
    if (part.fused) {
        __syncthreads();
        a.s->histogram[1][blockIdx.x][threadIdx.x] = counts[255 - threadIdx.x];
    }
    return true;
}

__device__ inline int physical(const Args& a, int t, int i) {
    return a.table[t * a.table_stride + i / IndexPage] * IndexPage + i % IndexPage;
}

__device__ inline void identity(const Args& a, int t) {
    for (int i = threadIdx.x; i < TopK; i += Threads)
        a.selected[t * TopK + i] = i < a.lengths[t] ? physical(a, t, i) : -1;
}

__device__ inline int wave_prefix(int value) {
#pragma unroll
    for (int offset = 1; offset < 64; offset *= 2) {
        const int add = __shfl_up(value, offset);
        if (threadIdx.x % 64 >= offset) value += add;
    }
    return value;
}

// Find the kth score by descending radix, then compact in logical order.
// For long rows, [first, first + count) owns the row. A zero count means
// one CTA has the entire row and needs no cross-CTA reductions.
template <class Sync>
__device__ inline void select(const Args& a, const Selection& part, Sync sync) {
    static_assert(Threads == 256);
    const int t = part.row, begin = part.first, count = part.count;
    const bool blocks = part.blocks;
    const int tid = threadIdx.x, top = blocks ? CandidateBlocks : TopK;
    const int size = blocks ? (a.lengths[t] + BlockKeys - 1) / BlockKeys : key_count(a, t);
    const int b = blockIdx.x;
    const int span = part.span(size);
    const int start = count ? (b - begin) * span : 0;
    const int length = min(size, start + span);
    const unsigned* keys = blocks ? block_scores(a, t) : a.keys + t * a.table_stride * IndexPage;
    __shared__ int counts[Threads];
    __shared__ int bucket, remaining, preceding, higher;
    __shared__ bool exact;
    unsigned threshold = 0, mask = 0;
    using Keys = unsigned __attribute__((ext_vector_type(4)));
    const auto* packs = reinterpret_cast<const Keys*>(keys);
    int need = top, above = 0, ties = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const bool ready = part.fused && shift == 24;
        if (!ready) {
            counts[tid] = 0;
            __syncthreads();
            for (int i = start / 4 + tid; 4 * i < length; i += Threads) {
                const Keys pack = packs[i];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (4 * i + j < length && (pack[j] & mask) == threshold)
                        atomicAdd(counts + ((pack[j] >> shift) & 255u), 1);
            }
            __syncthreads();
        }
        int n = ready ? 0 : counts[255 - tid], earlier = 0;
        if (count) {
            // All CTAs of this row select the same bucket. Earlier CTAs
            // supply this segment's output offset for a stable compaction.
            const int pass = 3 - shift / 8;
            auto& hist = a.s->histogram[(pass + 1) & 1];
            if (!ready) {
                hist[b][tid] = n;
                if (!sync(pass)) return;
            }
            n = 0;
#pragma unroll 4
            for (int i = begin; i < begin + count; ++i) {
                const int x = hist[i][tid];
                n += x;
                if (i < b) earlier += x;
            }
        }
        int end = wave_prefix(n);
        __syncthreads();
        if (tid % 64 == 63) counts[tid / 64] = end;
        if (tid == 0) higher = 0;
        __syncthreads();
        for (int i = 0; i < tid / 64; ++i) end += counts[i];
        if (end >= need && end - n < need) {
            bucket = 255 - tid;
            remaining = need - (end - n);
            if (count) preceding = earlier;
            else exact = end == need;
        }
        __syncthreads();
        threshold |= unsigned(bucket) << shift;
        mask |= 255u << shift;
        need = remaining;
        if (count) {
            if (earlier && 255 - tid > bucket) atomicAdd(&higher, earlier);
            __syncthreads();
            above += higher;
            ties = preceding;
        }
        const bool done = !count && exact;
        __syncthreads();
        if (done) break;
    }
    // One packed scan gives the number of higher and tied keys before
    // each lane. These two counters never exceed 4 * Threads per chunk.
    const int lane = tid % 64, wave = tid / 64;
    for (int i = start; i < length && above + min(need, ties) < top; i += 4 * Threads) {
        const int k = i + 4 * tid;
        const Keys pack = k < length ? packs[k / 4] : Keys{};
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (k + j < length) n += pack[j] > threshold ? 65536 : int(pack[j] == threshold);
        const int end = wave_prefix(n);
        if (lane == 63) counts[wave] = end;
        __syncthreads();
        int prior = end - n;
        int total = 0;
#pragma unroll
        for (int i = 0; i < Threads / 64; ++i) {
            if (i < wave) prior += counts[i];
            total += counts[i];
        }
        __syncthreads();
        int tie = ties + (prior & 65535);
        int base = above + (prior >> 16) + min(need, tie);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool equal = pack[j] == threshold;
            if (k + j < length && (pack[j] > threshold || (equal && tie < need))) {
                if (blocks) a.candidates[t * top + base] = k + j;
                else a.selected[t * top + base] = physical(a, t, position(a, t, k + j));
                ++base;
            }
            tie += equal;
        }
        above += total >> 16;
        ties += total & 65535;
    }
}

}  // namespace dsv41_gfx936::low
