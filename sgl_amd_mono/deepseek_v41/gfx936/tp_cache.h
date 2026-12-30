// SPDX-License-Identifier: Apache-2.0
// The DP owner keeps the paged V4 cache. TP peers mirror only packed rows.
#pragma once

#include "ep_exchange.h"

namespace dsv41_gfx936::tp_attention {

constexpr int Layers = 40, Window = 128, Selected = 512, Buckets = 32768;
// A six-row verify needs five positions beyond the first full SWA window.
constexpr int Ring = Window * 2, Tokens = dense::MaxRows;
static_assert(Ring >= Window + Tokens - 1 && (Ring & (Ring - 1)) == 0);
constexpr int IndexWidth = 4096, IndexTiles = IndexWidth / ep::Ranks / front::MatrixColumns;
static_assert(IndexTiles == 32);
constexpr int Words = CacheDataBytes / sizeof(uint4);

struct alignas(16) Row {
    uint4 data[Words];
    uint64_t scales;
};

// K1 verification uses the peer mapping already owned by the SWA mirrors.
// Only one layer is live, from K2's deferred post to the next K1's RMSNorm.
struct PostShard {
    static constexpr int Width = hc::Hidden / ep::Ranks, Stats = hc::Stats / ep::Ranks;
    alignas(16) bf16 residual[Tokens * hc::Copies * Width], input[Tokens * Width], aux[Tokens * Width];
    float pre[Tokens * hc::Copies], post[Tokens * hc::Copies], comb[Tokens * hc::Copies * hc::Copies];
    float stats[Tokens * Stats];
    Row history[Window / ep::Ranks];
    int start, length;
    bool pending, mix, capture;
    const bf16* staged;
    unsigned staged_epoch, ready, mixed[ep::Ranks], done[ep::Ranks];
};

struct Cache {
    Row window[Layers][Ring], extra[Buckets + Tokens * Selected];
    int selected[Tokens * Selected], window_start[Tokens], window_length[Tokens], extra_length[Tokens], extra_base;
    struct {
        int count;
        unsigned ready;
    } selection[Blocks];
    unsigned qkv_ready[ep::Ranks], latent_ready[Tokens];
    int score;
    bf16 index_query[Tokens * IndexWidth];
    unsigned index_ready[ep::Ranks][IndexTiles];
    float peaks[Tokens][ep::Ranks];
    unsigned peak_ready[Tokens][ep::Ranks], wo_tile_ready[dense::Rank / dense::Tile];
    PostShard post;
};

struct WindowArgs {
    const int64_t* addresses;
    const int *slots, *length;
    int layer;
};

__device__ inline Cache* cache(const int64_t* addresses, int rank) {
    return reinterpret_cast<Cache*>(addresses[rank]);
}

// Use the 32 spare waves after the local WQ_B tiles for four index heads.
// Each peer writes one 16-column tile directly to the owner's pack input.
template <int M>
__device__ inline void index_tile(Cache* dst, int rank, int tile, Projection wq,
                                  const int8_t* latent, const float* scale) {
    const int c = (rank * IndexTiles + tile) * front::MatrixColumns;
    front::project_verify_tiles<front::QRank, 1, false, M>(
        wq, c, latent, scale, dst->index_query + c, IndexWidth, threadIdx.x % 64, M != 1, {});
}

// One wave handles a packed row. The last scale byte is padding. Mark
// valid rows there to distinguish masked slots from quantized zeros.
struct Payload {
    uint4 word{};
    uint64_t scales = 0;

    __device__ Payload(const uint8_t* pages, int slot, int size, int count, int64_t stride) {
        if (slot < 0 || slot >= int64_t(count) * size) return;
        const int lane = threadIdx.x % 64;
        const int page = slot / size, row = slot % size;
        const auto* base = pages + page * stride;
        if (lane < Words) word = reinterpret_cast<const uint4*>(base + row * CacheDataBytes)[lane];
        else if (lane == Words)
            scales = reinterpret_cast<const uint64_t*>(base + size * CacheDataBytes)[row] | (1ull << 63);
    }

    __device__ Payload(const Row& row, int lane) {
        if (lane < Words) word = row.data[lane];
        else if (lane == Words) scales = row.scales;
    }

    __device__ bool changed(const Row& old, int lane = threadIdx.x % 64) const {
        bool diff = false;
        if (lane < Words) {
            const auto v = old.data[lane];
            diff = ((word.x ^ v.x) | (word.y ^ v.y) | (word.z ^ v.z) | (word.w ^ v.w)) != 0;
        } else if (lane == Words) diff = scales != old.scales;
        return __any(diff);
    }

    __device__ void store(Row& out, int lane = threadIdx.x % 64) const {
        if (lane < Words) out.data[lane] = word;
        else if (lane == Words) out.scales = scales;
    }
};

// Compare the payload so a reused slot or a new DP source cannot match stale data.
__device__ inline void history(const WindowArgs& a, const SwaStore& src, int rank, int i) {
    if (i < 1 || i >= Window || i >= *a.length) return;
    const int index = (rope_position(src, 0) - i) & (Ring - 1);
    const Payload row(src.cache, a.slots[i], src.page_size, src.pages, src.page_stride);
    if (!row.changed(cache(a.addresses, rank)->window[a.layer][index])) return;
#pragma unroll
    for (int r = 0; r < ep::Ranks; ++r) row.store(cache(a.addresses, r)->window[a.layer][index]);
    __threadfence_system();
}

// Publish the new SWA row while the peers are projecting their queries.
template <int M, int Waves = 1>
__device__ inline void current(const WindowArgs& a, const SwaStore& src, int rank) {
    auto* dst = cache(a.addresses, rank);
    for (int t = threadIdx.x / 64 % Waves; t < M; t += Waves) {
        const int length = max(0, min(a.length[t], Window));
        if (length) {
            const Payload row(src.cache, a.slots[t * Window], src.page_size, src.pages, src.page_stride);
            row.store(dst->window[a.layer][rope_position(src, t) & (Ring - 1)]);
        }
        if (threadIdx.x % 64 == 0) {
            if constexpr (M > 1) dst->window_start[t] = rope_position(src, t);
            dst->window_length[t] = length;
            if (a.layer == 0) dst->extra_length[t] = 0;
        }
    }
}

}  // namespace dsv41_gfx936::tp_attention
