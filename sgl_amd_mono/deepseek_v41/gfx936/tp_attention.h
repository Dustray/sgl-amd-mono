// SPDX-License-Identifier: Apache-2.0
// BS1 decode and verify attention. Each TP rank keeps eight heads from WQ_B through WO_A.
#pragma once

#include "tp_cache.h"
#include "sparse_attention.h"

namespace dsv41_gfx936::tp_attention {

constexpr int Heads = sparse::Heads / ep::Ranks, Dim = sparse::Dim, Keys = sparse::Keys;
constexpr int Parts = (Window + Selected) / Keys;
static_assert(Heads == 8 && Heads * Dim == dense::GroupDim && Parts * Heads == Blocks);

struct Scratch {
    float split_values[Tokens * Heads * Parts * Dim];
    alignas(16) short values[Parts][Keys][Dim];
    float logits[Parts][Heads][Keys];
    unsigned long long tags[Buckets];
};

struct Args {
    const int64_t* addresses;
    Scratch* scratch;
    int layer;
    bool refresh;
};

// All six queries can select the same physical row. One wave per slot
// publishes it to the mirrors. A conflicting slot uses a private spill row.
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
        if (i >= length) continue;
        const int slot = src.indices[t * src.index_stride + i];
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
            if (lane < ep::Ranks)
                cache(a.addresses, lane)->selected[j] = slot < 0 ? -1 : index;
        }
        if (!write) continue;
        const Payload row(src.pages, slot, src.page_size, src.page_count, src.page_stride);
        if (row.changed(own->extra[index])) {
#pragma unroll
            for (int r = 0; r < ep::Ranks; ++r) row.store(cache(a.addresses, r)->extra[index]);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < ep::Ranks * tokens) {
        auto* dest = cache(a.addresses, threadIdx.x % ep::Ranks);
        const int t = threadIdx.x / ep::Ranks;
        const int length = max(0, min(src.width, src.lengths[t]));
        dest->extra_length[t] = prefix && length && src.indices[t * src.index_stride] < 0 ? 0 : length;
        if (!t) dest->extra_base = group * Selected;
    }
    __threadfence_system();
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

template <typename Boundary, typename Skip>
__device__ inline bool run(const Args& a, const ep::Args& ex, sparse::Args read,
                           dense::OutputArgs project, int tokens, dense::OutputPartials& partials, Boundary finish, Skip skip) {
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
    if (a.refresh) {
        if (source) selected(a, ex, read.extra, tokens);
        else if (signal && threadIdx.x == 0)
            ep::wait(ex, &ex.local->wo_a_input, ep::acquire(&ex.local->epoch) + 1, ex.source, 0);
        if (!finish(0, source || signal) || ep::acquire(&ex.local->stopped)) return false;
    }
    if (signal) {
        if (threadIdx.x == 0) ep::publish(&ex.local->epoch, ep::acquire(&ex.local->epoch) + 1);
        if (source && a.refresh) {
            __syncthreads();
            ep::projection_input(ex, &ep::Mailbox::wo_a_input, 0);
        }
    }
    const auto& kv = *cache(a.addresses, ex.rank);
    const auto* q = ex.local->queries + ex.rank * dense::GroupDim;
    read.sink += ex.rank * Heads;
    read.splits = Parts;
    if (tokens == 1) {
        const int parts = (kv.window_length[0] + Keys - 1) / Keys + (kv.extra_length[0] + Keys - 1) / Keys;
        const bool worked = query_key(a, kv, pos, q, parts);
        if (!finish(1, worked)) return false;
        if (parts) probability_value(a, read, parts);
        if (!finish(2, parts > 0)) return false;
        sparse::combine<Threads, Heads>(read, [&](int head, int col, auto values) {
            dense::inverse_rope(project, head, col, values, project.rotated + head * Dim + col);
        }, parts);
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
        const bool worked = sparse::split<Heads>(read);
        if (!finish(1, worked)) return false;
        skip(2, 2);
        sparse::combine<32, Heads>(read, [&](int head, int col, auto values) {
            const int h = head / Heads * sparse::Heads + head % Heads;
            dense::inverse_rope(project, h, col, values, project.rotated + head * Dim + col);
        });
    }
    if (!finish(3, true)) return false;

    if (tokens == 1) {
        auto* x = &sparse::split_storage().kv[0][0];
        for (int i = threadIdx.x; i < dense::GroupDim / 8; i += Threads)
            reinterpret_cast<uint4*>(x)[i] = reinterpret_cast<const uint4*>(project.rotated)[i];
        __syncthreads();
        dense::decode_wo_a<dense::Rank, 4>(x, project.weight_a, project.latent);
    } else {
        dense::grouped_bf16<true>(project.rotated, project.weight_a, project.latent, tokens, partials, ex.rank);
    }
    if (!finish(4, blockIdx.x < dense::Rank / dense::Tile)) return false;

    // An INT8 row needs the maximum over all eight shards. Exchange
    // eight scalars instead of gathering the BF16 latent on the owner.
    using Values = bf16 __attribute__((ext_vector_type(4)));
    using Bytes = int8_t __attribute__((ext_vector_type(4)));
    const auto* latent = reinterpret_cast<const Values*>(project.latent + (tokens == 1 ? 0 : ex.rank * dense::Rank));
    constexpr int Stride = dense::Latent / 4;
    const int tid = threadIdx.x;
    static_assert(dense::Rank == Threads * 4 && ep::Ranks == 8);
    const int row = Blocks - 1 - blockIdx.x;
    if (row < tokens) {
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
        float peak = kv.peaks[t][peer % ep::Ranks];
#pragma unroll
        for (int i = ep::Ranks / 2; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, ep::Ranks));
        if (blockIdx.x == 0 && peer == 0) ex.local->wo.scale[t] = peak / 127.f;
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
