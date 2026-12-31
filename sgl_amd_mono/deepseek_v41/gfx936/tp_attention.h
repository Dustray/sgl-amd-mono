// SPDX-License-Identifier: Apache-2.0
// BS1 decode and verify attention. Each TP rank keeps eight heads from WQ_B through WO_A.
#pragma once

#include "tp_cache.h"
#include "sparse_attention.h"

namespace dsv41_gfx936::tp_attention {

constexpr int Heads = sparse::Heads / ep::Ranks, Dim = sparse::Dim, Keys = sparse::Keys;
constexpr int Parts = (Window + Selected) / Keys;
constexpr int WoTiles = dense::Rank / dense::Tile;
static_assert(Heads == 8 && Heads * Dim == dense::GroupDim && Parts * Heads == Blocks);

struct Scratch {
    float split_values[Tokens * Heads * Parts * Dim];
    alignas(16) short values[Tokens * Parts][Keys][Dim];
    float logits[Tokens * Parts][Heads][Keys];
    float wo_tile_peak[Tokens][WoTiles], wo_peak[Tokens];
    int tiles[Tokens], parts[Tokens];
    unsigned long long tags[Buckets];
};

struct Args {
    const int64_t* addresses;
    Scratch* scratch;
    int layer;
    bool refresh;
};

// A peer clears this bit after copying the updated row into its mirror.
constexpr int Updated = 1 << 30;
static_assert(Buckets + Tokens * Selected < Updated);

// All six queries can select the same physical row. Only the claiming wave
// compares the payload. A conflicting slot uses a private spill row.
__device__ inline void selected(const Args& a, const ep::Args& ex, const sparse::Cache& src, int tokens) {
    const int lane = threadIdx.x % 64;
    const unsigned epoch = ep::acquire(&ex.local->epoch) + 1;
    const int group = src.page_size == 256 ? 0 : a.layer;
    auto* own = cache(a.addresses, ex.rank);
    static_assert(Layers * Selected <= Buckets);
    // Until the top-k cutoff the last query contains every earlier prefix.
    // Keep the individual causal lengths but mirror this prefix just once.
    const bool prefix = src.lengths[tokens - 1] < Selected;
    const int count = prefix ? src.lengths[tokens - 1] : tokens * Selected;
    for (int j = dense::wave_index(); j < count; j += dense::Waves) {
        const int t = prefix ? tokens - 1 : j / Selected, i = j % Selected;
        const int length = max(0, min(src.width, src.lengths[t]));
        const int slot = i < length ? src.indices[t * src.index_stride + i] : -1;
        // A masked slot must not clear a valid mirror row on just the owner.
        if (i >= length || (!prefix && slot < 0)) {
            if (lane < ep::Ranks) cache(a.addresses, lane)->selected[j] = -1;
            continue;
        }
        int index = group * Selected + i;
        bool write = true;
        if (!prefix) {
            const int bucket = (unsigned(slot) + group * 1024) & (Buckets - 1);
            const auto key = (static_cast<unsigned long long>(epoch) << 32) | unsigned(slot);
            bool collision = false;
            if (lane == 0) {
                auto* tag = a.scratch->tags + bucket;
                auto old = atomicCAS(tag, 0ull, key);
                if (old && (old >> 32) != epoch) {
                    const auto observed = atomicCAS(tag, old, key);
                    old = observed == old ? 0 : observed;
                }
                collision = old && old != key;
                write = old != key;
            }
            index = __any(collision) ? Buckets + j : bucket;
            write = __all(write);
        }
        bool changed = false;
        if (write) {
            const Payload row(src.pages, slot, src.page_size, src.page_count, src.page_stride);
            changed = row.changed(own->extra[index]);
            if (changed) row.store(own->extra[index]);
        }
        if (lane < ep::Ranks) {
            cache(a.addresses, lane)->selected[j] = index | (changed && lane != ex.rank ? Updated : 0);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < ep::Ranks * tokens) {
        auto* dest = cache(a.addresses, threadIdx.x % ep::Ranks);
        const int t = threadIdx.x / ep::Ranks;
        const int length = max(0, min(src.width, src.lengths[t]));
        dest->extra_length[t] = prefix && length && src.indices[t * src.index_stride] < 0 ? 0 : length;
        if (!t) dest->extra_base = group * Selected;
    }
    // Each peer CTA consumes exactly the waves produced by this CTA.
    // This lets it start the pull before the last source CTA finishes.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < ep::Ranks && threadIdx.x != ex.rank) {
        auto& batch = cache(a.addresses, threadIdx.x)->selection[blockIdx.x];
        batch.count = count;
        ep::publish(&batch.ready, epoch);
    }
}

__device__ inline bool pull_selected(const Args& a, const ep::Args& ex) {
    auto* own = cache(a.addresses, ex.rank);
    const auto* src = cache(a.addresses, ex.source);
    const auto& batch = own->selection[blockIdx.x];
    if (threadIdx.x == 0)
        ep::wait(ex, &batch.ready, ep::acquire(&ex.local->epoch) + 1, ex.source, 0);
    __syncthreads();
    if (ep::acquire(&ex.local->stopped)) return false;
    const int lane = threadIdx.x % 64;
    const int count = batch.count;
    bool copied = false;
    for (int j = dense::wave_index(); j < count; j += dense::Waves) {
        const int entry = __shfl(lane == 0 ? own->selected[j] : -1, 0);
        if (entry < Updated) continue;
        const int index = entry - Updated;
        if (lane == 0) own->selected[j] = index;
        Payload(src->extra[index], lane).store(own->extra[index], lane);
        copied = true;
    }
    return copied;
}

using Short4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

// Keep the exceptional scale conversion outside the unrolled MMAC loop.
__device__ __noinline__ Short4 decode_slow(unsigned word, int exponent) {
    Short4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        v[j] = sparse::unpack_fp8<true>(uint8_t(word >> (8 * j)), exponent);
    return v;
}

// Each half wave expands one packed KV row. Use all four waves to
// coalesce the loads, then one MMAC wave covers eight local query heads.
__device__ inline bool query_key(const Args& a, const Cache& kv, int pos, const bf16* query, int parts) {
    constexpr int Rows = Parts * Keys / Blocks;
    static_assert(Rows == 8 && Threads == 32 * Rows);
    auto& sm = sparse::split_storage();
    auto* e4m3 = sm.e4m3;
    auto* valid = sm.slots;
    using Stripe = Short4[Dim / 4 + 4];
    static_assert(sizeof(Stripe) * (Rows + Heads) <= sizeof(sm.kv));
    auto* values = reinterpret_cast<Stripe*>(sm.kv);
    auto* queries = values + Rows;
    const int tid = threadIdx.x;
    // A single 64-key tile has fewer keys than CUs. Split the first
    // 16 keys by head, with one writer for each value and each logit.
    const bool single = parts == 1;
    const int begin = single ? blockIdx.x % Keys : blockIdx.x * parts * Keys / Blocks;
    const int end = single ? begin + 1 : (blockIdx.x + 1) * parts * Keys / Blocks;
    if (begin == end) return false;
    const int row = tid / 32, lane = tid % 32, key = begin + row;
    const auto* q = reinterpret_cast<const Short4*>(query + row * Dim);
#pragma unroll
    for (int i = 0; i < 4; ++i) queries[row][(lane * 4 + i) ^ row] = q[lane * 4 + i];
    const int window = kv.window_length[0], swa_keys = (window + Keys - 1) / Keys * Keys;
    const bool swa = key < swa_keys;
    const int offset = swa ? key : key - swa_keys;
    const Row* src = nullptr;
    if (key < end && offset < (swa ? window : kv.extra_length[0]))
        src = swa ? &kv.window[a.layer][(pos - offset) & (Ring - 1)]
                  : &kv.extra[kv.extra_length[0] < Selected ? kv.extra_base + offset : kv.selected[offset]];
    const uint64_t scales = src ? src->scales : 0;
    using Pack = unsigned __attribute__((ext_vector_type(4)));
    constexpr int Main = NopeDim / 16;
    const int first = lane < Main ? lane : Main + (lane - Main) * 2;
    const auto* words = src ? reinterpret_cast<const Pack*>(src->data) : nullptr;
    const Pack lo = words ? words[first] : Pack{};
    const Pack hi = words && lane >= Main ? words[first + 1] : Pack{};
    e4m3[tid] = sparse::unpack_fp8<true, true>(tid, 0);
    if (lane == 0) valid[row] = scales != 0;
    __syncthreads();
    if (key < end) {
        Short4 v[4]{};
        if (lane >= Main) {
            const auto first_half = __builtin_bit_cast(dense::Short8, lo);
            const auto last_half = __builtin_bit_cast(dense::Short8, hi);
            v[0] = first_half.lo;
            v[1] = first_half.hi;
            v[2] = last_half.lo;
            v[3] = last_half.hi;
        } else if (scales) {
            const int e = int(scales >> (8 * (lane / 4)) & 255) - 127;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (sparse::normal_scale(e)) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        v[i][j] = e4m3[uint8_t(lo[i] >> (8 * j))] + e * 128;
                } else v[i] = decode_slow(lo[i], e);
            }
        }
        auto* dst = reinterpret_cast<Short4*>(a.scratch->values[key / Keys][key % Keys]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int part = lane * 4 + i;
            values[row][part ^ row] = v[i];
            if (!single || blockIdx.x < Keys) dst[part] = v[i];
        }
    }
    __syncthreads();
    if (tid < 64) {
        const int col = tid % 16, depth = tid / 16;
        const int h = col % Heads, k = begin + h;
        Float4 dot{};
        // Native QK consumes the upper half first.
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int j = ((i / 4) ^ 4) * 16 + depth * 4 + i % 4;
            const Short4 v = k < end ? values[h][j ^ h] : Short4{};
            dot = __builtin_hcu_mmac_f32_16x16x16_bf16(v, queries[h][j ^ h], dot);
        }
        if (begin + col < end) {
#pragma unroll
            for (int j = 0; j < Heads / 4; ++j) {
                if (single && begin < Blocks - Keys && j != blockIdx.x / Keys) continue;
                a.scratch->logits[k / Keys][depth + 4 * j][k % Keys] = valid[h] ? dot[j] : -INFINITY;
            }
        }
    }
    return true;
}

// Partition output columns independently of the number of live key tiles.
// For short windows split the heads too, keeping at least 80 wave tiles.
__device__ inline void probability_value(const Args& a, const sparse::Args& read, int parts) {
    constexpr int Tile = 16, Wave = 64;
    const int tid = threadIdx.x, lane = tid % Wave, wave = tid / Wave;
    const int groups = parts == 1 ? 4 : parts == 2 ? 2 : 1;
    const int heads = Heads / groups, jobs = parts * groups;
    const int job = blockIdx.x * jobs / Blocks;
    const int first = (job * Blocks + jobs - 1) / jobs;
    const int count = ((job + 1) * Blocks + jobs - 1) / jobs - first;
    const int part = job / groups, head = job % groups * heads;
    __shared__ short prob[Heads][Keys] __attribute__((aligned(16)));
    __shared__ float norm[Heads];
    const float scale2 = read.scale * sparse::Log2E;
    for (int h = wave; h < heads; h += Threads / Wave) {
        const float logit = a.scratch->logits[part][head + h][lane];
        float hi = logit;
        for (int i = Wave / 2; i; i >>= 1) hi = fmaxf(hi, __shfl_xor(hi, i));
        const float w = isfinite(hi) ? __builtin_amdgcn_exp2f(fmaf(logit, scale2, -hi * scale2)) : 0.f;
        const float total = sparse::sum_tile(sparse::sum_four(w));
        prob[h][lane] = __builtin_bit_cast(short, sparse::rounded(w));
        if (lane == 0) {
            norm[h] = total > 0.f ? __builtin_amdgcn_rcpf(total) : 0.f;
            if (blockIdx.x == first)
                read.split_lse[(head + h) * Parts + part] =
                    fmaf(hi, read.scale, __builtin_amdgcn_logf(total) * sparse::Ln2);
        }
    }
    __syncthreads();
    const int tile = blockIdx.x - first + wave * count;
    if (tile >= Dim / Tile) return;
    const int column = lane % Tile, depth = lane / Tile;
    const int col = tile * Tile + column;
    const auto* p = reinterpret_cast<const Short4*>(prob[column % heads]);
    Float4 sum{};
#pragma unroll
    for (int i = depth; i < Keys / 4; i += 4) {
        const auto& v = a.scratch->values[part];
        const Short4 x{v[4 * i][col], v[4 * i + 1][col], v[4 * i + 2][col], v[4 * i + 3][col]};
        sum = __builtin_hcu_mmac_f32_16x16x16_bf16(x, p[i], sum);
    }
    for (int h = depth; h < heads; h += 4)
        read.split_values[((head + h) * Parts + part) * Dim + col] = sum[h / 4] * norm[h];
}

// A 16-lane MMAC row decodes Width keys. Adjacent groups expand
// different 64-column stripes of the same keys, then rotate the BF16
// operands within the row to keep the native upper-half-first QK order.
template <int Width>
__device__ __forceinline__ void stripe_qk(const sparse::Args& read, Scratch& s, int t, int window,
                                         int shard, int count, int last, sparse::SplitStorage& sm) {
    constexpr int Groups = 16 / Width, Packets = 8 / Groups;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int column = lane % 16, depth = lane / 16, group = column / Width;
    const int first = shard + wave * Width * count;
    const int key = first + column % Width * count;
    const bool swa = key < window * Keys;
    const int off = swa ? key : key - window * Keys;
    const Row* row = nullptr;
    if (key < last && off < (swa ? read.swa.lengths[t] : read.extra.lengths[t])) {
        if (swa) {
            const int slot = (read.swa.indices[t] - off) & (Ring - 1);
            row = reinterpret_cast<const Row*>(read.swa.pages) + slot;
        } else {
            const auto& extra = read.extra;
            const int slot = extra.indices ? extra.indices[t * Selected + off] : off;
            if (unsigned(slot) < unsigned(extra.page_count)) row = reinterpret_cast<const Row*>(extra.pages) + slot;
        }
    }
    const uint64_t scales = row ? row->scales : 0;
    uint4 data[Packets]{}, tail{};
    if (row) {
#pragma unroll
        for (int i = 0; i < Packets; ++i) {
            const int stripe = i * Groups + group;
            const int index = 4 * stripe + (stripe == 7 ? 2 * depth : depth);
            data[i] = row->data[index];
            if (stripe == 7) tail = row->data[index + 1];
        }
    }
    using Stripe = Short4[Dim / 4 + 4];
    static_assert(Heads * sizeof(Stripe) <= sizeof(sm.kv));
    auto* q = reinterpret_cast<Stripe*>(sm.kv);
    const int tid = threadIdx.x, head = tid / 32;
    const auto* from = reinterpret_cast<const Short4*>(read.query + (t * sparse::Heads + head) * Dim);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = tid % 32 * 4 + i;
        q[head][k ^ head] = from[k];
    }
    sm.e4m3[tid] = sparse::unpack_fp8<true, true>(tid, 0);
    __syncthreads();
    if (first >= last) return;
    const int h = column % Heads, part = t * Parts + min(key, last - 1) / Keys;
    auto* dst = reinterpret_cast<Short4*>(s.values[part][key % Keys]);
    Float4 dot{};
#pragma unroll
    for (int i = 0; i < Packets; ++i) {
        const int b = i ^ (Packets / 2);
        const int stripe = b * Groups + group;
        Short4 v[4]{};
        if (stripe == 7) {
            const auto a = __builtin_bit_cast(dense::Short8, data[b]);
            const auto z = __builtin_bit_cast(dense::Short8, tail);
            v[0] = a.lo; v[1] = a.hi; v[2] = z.lo; v[3] = z.hi;
        } else if (row) {
            const int e = int(scales >> (8 * stripe) & 255) - 127;
            const auto packed = __builtin_bit_cast(dense::Int4, data[b]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (sparse::normal_scale(e)) {
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        v[j][c] = sm.e4m3[uint8_t(packed[j] >> (8 * c))] + e * 128;
                } else v[j] = decode_slow(packed[j], e);
            }
        }
        if (key < last) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[stripe * 16 + depth * 4 + j] = v[j];
        }
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (g) {
                    auto x = __builtin_bit_cast(dense::Int2, v[j]);
#pragma unroll
                    for (int c = 0; c < 2; ++c)
                        x[c] = __builtin_amdgcn_mov_dpp(x[c], 0x130 - Width, 15, 15, false);
                    v[j] = __builtin_bit_cast(Short4, x);
                }
                const int k = (b * Groups + g) * 16 + depth * 4 + j;
                dot = __builtin_hcu_mmac_f32_16x16x16_bf16(v[j], q[h][k ^ h], dot);
            }
        }
    }
    if (key < last && !group) {
        s.logits[part][depth][key % Keys] = row ? dot[0] : -INFINITY;
        s.logits[part][depth + 4][key % Keys] = row ? dot[1] : -INFINITY;
    }
}

// Spread each verification row across 13 or 14 CUs. A wave owns at
// most 16 keys and expands each packed row once for both QK and PV.
__device__ inline bool verify_query_key(Scratch& s, const sparse::Args& read) {
    static_assert(Threads == 256 && Tokens == 6 && Parts * Keys <= (Blocks / Tokens) * 4 * 16);
    const int block = blockIdx.x, tid = threadIdx.x;
    const int t = block % Tokens, shard = block / Tokens, count = (Blocks + Tokens - 1 - t) / Tokens;
    const int window = sparse::tiles(read.swa, t), tiles = window + sparse::tiles(read.extra, t);
    if (!tid && block < Tokens) s.tiles[t] = tiles;
    if (!tiles) return false;
    const int last = tiles * Keys;
    auto& sm = sparse::split_storage();
    // Four waves per CTA. Use the narrowest MMAC row that covers
    // the keys even on rows with just 13 CTAs.
    if (tiles <= 3) stripe_qk<4>(read, s, t, window, shard, count, last, sm);
    else if (tiles <= 6) stripe_qk<8>(read, s, t, window, shard, count, last, sm);
    else stripe_qk<16>(read, s, t, window, shard, count, last, sm);
    return true;
}

// Reuse the FlashMLA tile grouping and accumulation order. Each CTA
// owns a disjoint range of output columns, with just one LSE writer.
__device__ inline bool verify_pv(Scratch& s, const sparse::Args& read) {
    const int block = blockIdx.x, tid = threadIdx.x;
    const int t = block % Tokens, shard = block / Tokens, count = (Blocks + Tokens - 1 - t) / Tokens;
    const int n = s.tiles[t];
    static_assert(Tokens * (Parts + sparse::RowCost) <= 2 * Blocks);
    int total = 0;
#pragma unroll
    for (int i = 0; i < Tokens; ++i) total += s.tiles[i];
    const int group = sparse::group_size(Tokens, total);
    const int parts = (n + group - 1) >> (group - 1);
    if (!tid && block < Tokens) s.parts[t] = parts;
    if (!parts) return false;
    const int part = shard % parts, index = shard / parts;
    const int size = (count + parts - 1 - part) / parts;
    const int lane = tid % 64, wave = tid / 64, column = lane % 16, depth = lane / 16;
    const int start = t * Parts + part * group, head = t * Heads, tiles = min(group, n - part * group);
    auto& sm = sparse::split_storage();
    const float scale2 = read.scale * sparse::Log2E;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = wave + 4 * i;
        float maximum = -INFINITY, sum = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j == 1 && tiles == 1) break;
            const float x = s.logits[start + j][h][lane];
            float hi = fmaxf(x, maximum);
            for (int k = 32; k; k /= 2) hi = fmaxf(hi, __shfl_xor(hi, k));
            const float w = isfinite(hi) ? __builtin_amdgcn_exp2f(fmaf(x, scale2, -hi * scale2)) : 0.f;
            const float a = j && isfinite(maximum) ? __builtin_amdgcn_exp2f((maximum - hi) * scale2) : 0.f;
            maximum = hi;
            sum = fmaf(sum, a, sparse::sum_four(w));
            sm.prob[j * Heads + h][lane ^ (h * 4)] = sparse::rounded(w);
            if (j && lane == 0) sm.prior[h] = a;
        }
        sum = sparse::sum_tile(sum);
        if (lane == 0) {
            sm.norm[h] = sum > 0.f ? __builtin_amdgcn_rcpf(sum) : 0.f;
            if (!index)
                read.split_lse[(head + h) * Parts + part] =
                    fmaf(maximum, read.scale, __builtin_amdgcn_logf(sum) * sparse::Ln2);
        }
    }
    __syncthreads();
    constexpr int Width = 4, Packs = Dim / Width;
    const int h = column % Heads;
    // Even a single tile can use all 13 or 14 CTAs in its row.
    const int first = index * Packs / size, last = (index + 1) * Packs / size;
    for (int tile = first + wave * 16; tile < last; tile += 64) {
        const int col = min(tile + column, Packs - 1) * Width;
        Float4 out[Width]{};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j == 1) {
                if (tiles == 1) break;
#pragma unroll
                for (int d = 0; d < Width; ++d) {
                    out[d][0] *= sm.prior[depth];
                    out[d][1] *= sm.prior[depth + 4];
                }
            }
            const auto* p = reinterpret_cast<const Short4*>(sm.prob[j * Heads + h]);
            const auto& v = s.values[start + j];
#pragma unroll
            for (int i = depth; i < Keys / 4; i += 4) {
                const auto get = [&](int x) { return *reinterpret_cast<const Short4*>(&v[4 * i + x][col]); };
                const Short4 x = get(0), y = get(1), z = get(2), w = get(3);
#pragma unroll
                for (int d = 0; d < Width; ++d) {
                    const Short4 a{x[d], y[d], z[d], w[d]};
                    out[d] = __builtin_hcu_mmac_f32_16x16x16_bf16(a, p[i ^ h], out[d]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (tile + column >= last) continue;
            Float4 v;
#pragma unroll
            for (int d = 0; d < Width; ++d) v[d] = out[d][i] * sm.norm[depth + i * 4];
            *reinterpret_cast<Float4*>(read.split_values + ((head + depth + i * 4) * Parts + part) * Dim + col) = v;
        }
    }
    return true;
}

struct VerifyWoAWeights {
    using Pack = short __attribute__((ext_vector_type(8)));
    static constexpr int Batch = 4, Splits = Threads / dense::WaveSize;
    static constexpr int Stripes = dense::GroupDim / (8 * dense::WaveSize / dense::Tile);
    static_assert(Splits == 4 && Stripes % (Batch * Splits) == 0);
    const Pack* weights;
    Pack first[Batch];

    __device__ void prefetch(const bf16* weight) {
        weights = reinterpret_cast<const Pack*>(weight) + blockIdx.x * Stripes * dense::WaveSize + threadIdx.x;
#pragma unroll
        for (int i = 0; i < Batch; ++i) first[i] = weights[i * Threads];
    }

    __device__ void project(const dense::OutputArgs& project, int tokens, int rank,
                            dense::OutputPartials& partials, Scratch& scratch,
                            Cache& own, unsigned epoch) const {
        const int lane = threadIdx.x % dense::WaveSize, split = threadIdx.x / dense::WaveSize;
        const int col = lane % dense::Tile, depth = lane / dense::Tile;
        const auto* x = reinterpret_cast<const Pack*>(project.rotated) +
                        (col < tokens ? col : 0) * dense::GroupDim / 8 + split * 4 + depth;
        constexpr int Batches = Stripes / (Batch * Splits), Step = Splits * 4;
        Pack current[Batch];
#pragma unroll
        for (int i = 0; i < Batch; ++i) current[i] = first[i];
        Float4 sums{};
#pragma unroll 1
        for (int batch = 0; batch < Batches; ++batch) {
            Pack next[Batch], input[Batch];
#pragma unroll
            for (int i = 0; i < Batch; ++i) input[i] = x[(batch * Batch + i) * Step];
            if (batch + 1 < Batches) {
#pragma unroll
                for (int i = 0; i < Batch; ++i) next[i] = weights[((batch + 1) * Batch + i) * Threads];
            }
#pragma unroll
            for (int i = 0; i < Batch; ++i) {
                sums = __builtin_hcu_mmac_f32_16x16x16_bf16(current[i].lo, input[i].lo, sums);
                sums = __builtin_hcu_mmac_f32_16x16x16_bf16(current[i].hi, input[i].hi, sums);
            }
            if (batch + 1 < Batches) {
#pragma unroll
                for (int i = 0; i < Batch; ++i) current[i] = next[i];
            }
        }
        partials.a[split][0][lane] = sums.lo;
        __syncthreads();
        if (split == 0) {
            const auto first = partials.a[0][0][lane] + partials.a[1][0][lane];
            const auto last = partials.a[2][0][lane] + partials.a[3][0][lane];
            const auto folded = first + last;
            const int n = rank * dense::Rank + blockIdx.x * dense::Tile + col;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int t = depth + 4 * i;
                if (t < tokens) {
                    const bf16 value(folded[i]);
                    project.latent[t * dense::Latent + n] = value;
                    float peak = fabsf(float(value));
#pragma unroll
                    for (int j = dense::Tile / 2; j; j >>= 1)
                        peak = fmaxf(peak, __shfl_xor(peak, j, dense::Tile));
                    if (col == 0) scratch.wo_tile_peak[t][blockIdx.x] = peak;
                }
            }
            __threadfence();
        }
        __syncthreads();
        if (threadIdx.x == 0) ep::publish(&own.wo_tile_ready[blockIdx.x], epoch);
    }
};

__device__ inline void verify_wo_scale(const Args& a, const ep::Args& ex, Cache& own, int row,
                                       unsigned epoch) {
    static_assert(WoTiles == dense::WaveSize);
    const int lane = threadIdx.x;
    if (lane >= WoTiles) return;
    ep::wait(ex, &own.wo_tile_ready[lane], epoch, ex.rank, 4);
    float peak = fmaxf(1e-10f, a.scratch->wo_tile_peak[row][lane]);
#pragma unroll
    for (int i = WoTiles / 2; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, WoTiles));
    if (lane < ep::Ranks) {
        auto* dest = cache(a.addresses, lane);
        dest->peaks[row][ex.rank] = peak;
        ep::publish(&dest->peak_ready[row][ex.rank], epoch);
        ep::wait(ex, &own.peak_ready[row][lane], epoch, lane, 4);
        peak = own.peaks[row][lane];
#pragma unroll
        for (int i = ep::Ranks / 2; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, ep::Ranks));
        if (lane == 0) {
            a.scratch->wo_peak[row] = peak;
            ex.local->wo.scale[row] = peak / 127.f;
        }
    }
}

template <typename Boundary, typename Skip>
__device__ inline bool run(const Args& a, const ep::Args& ex, sparse::Args read,
                           dense::OutputArgs project, int tokens, bool project_here,
                           dense::OutputPartials& partials, Boundary finish, Skip skip) {
    const bool source = ex.rank == ex.source;
    const bool signal = blockIdx.x == Blocks - 1;
    if (!source) {
        project.positions = ex.local->positions;
        project.positions_i64 = true;
    }
    const int pos = project.positions_i64 ? int(*static_cast<const int64_t*>(project.positions))
                                          : *static_cast<const int*>(project.positions);
    // K1 has already published the window. Only a new index selection
    // needs a rendezvous. WO_A reads and writes stay within the current
    // layer's buffers until the source has received every rank's result.
    // The tag table lives in cacheable scratch shared with the non-TP path.
    // Layer zero has no compressed pages. Reset claims before the first selection.
    if (source && !a.layer) {
        for (int i = blockIdx.x * Threads + threadIdx.x; i < Buckets; i += Blocks * Threads)
            a.scratch->tags[i] = 0;
    }
    bool copied = false;
    if (a.refresh) {
        if (source) selected(a, ex, read.extra, tokens);
        else copied = pull_selected(a, ex);
    }
    if (a.refresh || project_here) {
        const bool worked = source || project_here || __syncthreads_or(copied);
        if (!finish(0, worked) || ep::acquire(&ex.local->stopped)) return false;
    } else skip(0, 0);
    if (signal && threadIdx.x == 0) ep::publish(&ex.local->epoch, ep::acquire(&ex.local->epoch) + 1);
    auto& kv = *cache(a.addresses, ex.rank);
    const auto* q = ex.local->queries + ex.rank * dense::GroupDim;
    read.sink += ex.rank * Heads;
    read.splits = Parts;
    const int row = Blocks - 1 - blockIdx.x;
    const bool wo_tile = blockIdx.x < WoTiles;
    if (tokens == 1) {
        const int parts = (kv.window_length[0] + Keys - 1) / Keys + (kv.extra_length[0] + Keys - 1) / Keys;
        const bool worked = query_key(a, kv, pos, q, parts);
        if (!finish(1, worked)) return false;
        if (parts) probability_value(a, read, parts);
        if (!finish(2, parts > 0)) return false;
        sparse::combine<Threads, Heads>(read, [&](int head, int col, auto values) {
            dense::inverse_rope(project, head, col, values, project.rotated + head * Dim + col);
        }, &parts);
        if (!finish(3, true)) return false;
        if (wo_tile) {
            auto* x = &sparse::split_storage().kv[0][0];
            for (int i = threadIdx.x; i < dense::GroupDim / 8; i += Threads)
                reinterpret_cast<uint4*>(x)[i] = reinterpret_cast<const uint4*>(project.rotated)[i];
            __syncthreads();
            dense::decode_wo_a<dense::Rank>(x, project.weight_a, project.latent);
        }
        if (!finish(4, wo_tile)) return false;
    } else {
        // A mirror row is one V4 page, with alignment padding after the scales.
        static_assert(offsetof(Row, scales) == CacheDataBytes);
        read.tokens = tokens;
        read.query = q;
        read.swa = {reinterpret_cast<const uint8_t*>(kv.window[a.layer]), kv.window_start, kv.window_length,
                    sizeof(Row), 1, 1, Ring, Window, 584};
        const bool prefix = kv.extra_length[tokens - 1] < Selected;
        const Row* extra = kv.extra + (prefix ? kv.extra_base : 0);
        read.extra = {reinterpret_cast<const uint8_t*>(extra), prefix ? nullptr : kv.selected, kv.extra_length,
                      sizeof(Row), Selected, 1, prefix ? Selected : Buckets + Tokens * Selected, Selected, 584};
        if (!finish(1, verify_query_key(*a.scratch, read))) return false;
        if (!finish(2, verify_pv(*a.scratch, read))) return false;
        // Start the first WO_A weight loads while MLA is combining the PV splits.
        VerifyWoAWeights weights;
        if (wo_tile) weights.prefetch(project.weight_a);
        sparse::combine<32, Heads>(read, [&](int head, int col, auto values) {
            const int h = head / Heads * sparse::Heads + head % Heads;
            dense::inverse_rope(project, h, col, values, project.rotated + head * Dim + col);
        }, a.scratch->parts);
        if (!finish(3, true)) return false;
        const unsigned epoch = ep::acquire(&ex.local->epoch);
        if (wo_tile) weights.project(project, tokens, ex.rank, partials, *a.scratch, kv, epoch);
        if (!finish(4, wo_tile)) return false;
        if (row < tokens) verify_wo_scale(a, ex, kv, row, epoch);
    }

    // An INT8 row needs the maximum over all eight shards. Exchange
    // eight scalars instead of gathering the BF16 latent on the owner.
    using Values = bf16 __attribute__((ext_vector_type(4)));
    using Bytes = int8_t __attribute__((ext_vector_type(4)));
    const auto* latent = reinterpret_cast<const Values*>(project.latent + (tokens == 1 ? 0 : ex.rank * dense::Rank));
    constexpr int Stride = dense::Latent / 4;
    const int tid = threadIdx.x;
    static_assert(dense::Rank == Threads * 4 && ep::Ranks == 8);
    if (tokens == 1 && row == 0) {
        float peak = 0.f;
        const Values v = latent[row * Stride + tid];
#pragma unroll
        for (int j = 0; j < 4; ++j) peak = fmaxf(peak, fabsf(float(v[j])));
        peak = row_max(peak);
        if (tid < ep::Ranks) {
            auto* dest = cache(a.addresses, tid);
            const auto epoch = ep::acquire(&ex.local->epoch);
            dest->peaks[row][ex.rank] = peak;
            ep::publish(&dest->peak_ready[row][ex.rank], epoch);
            ep::wait(ex, &kv.peak_ready[row][tid], epoch, tid, 4);
        }
    }
    if (!finish(5, row < tokens) || ep::acquire(&ex.local->stopped)) return false;

    // Quantize each four-value pack once, then multicast it directly
    // into the eight WO_B operand buffers. Every CU owns 3 or 4 packs.
    if (tid < tokens * 32) {
        const int t = tid / 32, peer = tid % 32;
        float peak;
        if (tokens == 1) {
            peak = kv.peaks[t][peer % ep::Ranks];
#pragma unroll
            for (int i = ep::Ranks / 2; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, ep::Ranks));
            if (blockIdx.x == 0 && peer == 0) ex.local->wo.scale[t] = peak / 127.f;
        } else peak = a.scratch->wo_peak[t];
        constexpr int Packs = dense::Rank / 4;
        const int begin = blockIdx.x * Packs / Blocks;
        const int end = (blockIdx.x + 1) * Packs / Blocks;
        const int lane = tid % 4, index = begin + lane;
        Bytes q{};
        if (peer < 4 && index < end) {
            const auto v = latent[t * Stride + index];
            const float inverse = 127.f / peak;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = quantized_byte(float(v[j]) * inverse, true);
        }
        const int packed = __shfl(__builtin_bit_cast(int, q), lane, 32);
        if (index < end) {
            auto* out = ep::peer(ex, peer / 4)->wo.q + t * dense::Latent;
            reinterpret_cast<int*>(out)[ex.rank * Packs + index] = packed;
        }
        __threadfence_system();
    }
    if (!finish(6, true)) return false;
    ep::publish_and_wait(ex, &ep::Mailbox::wo_b_input, 6);
    return finish(7, signal) && !ep::acquire(&ex.local->stopped);
}

}  // namespace dsv41_gfx936::tp_attention
