// SPDX-License-Identifier: Apache-2.0
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_cooperative_groups.h>
#include <torch/library.h>
#include <cerrno>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "attention_output.h"
#include "draft_sampling.h"
#include "ep_exchange.h"
#include "front_tiles.h"
#include "hc_boundary.h"
#include "sparse_attention.h"
#include "tp_attention.h"
#include "tp_post.h"
#include "routed_tp8.h"

namespace {

using namespace dsv41_gfx936;
constexpr int Rows = dense::MaxRows, Hidden = dense::Hidden;
constexpr int Slots = expert::LocalExperts * ep::Capacity;
constexpr int Inter = dense::Inter;
constexpr int TileSlots = expert::LocalExperts * (ep::Capacity / expert::MatrixRows);
constexpr int Stages = 23;
constexpr int PeerK1Stages = 6;
constexpr int GateBlocks = Inter / (2 * dense::Tile);
constexpr int SharedInter = Inter / ep::Ranks, SharedHidden = Hidden / ep::Ranks;
constexpr int SharedGateEnd = SharedInter / dense::Tile;
constexpr int SharedDownBlocks = SharedHidden / (2 * dense::Tile);
static_assert(SharedGateEnd < Blocks && Rows * ep::TopK + SharedDownBlocks < Blocks);
constexpr int DraftRows = 5, DraftLocal = 16, DraftTopK = 3, DraftExperts = ep::Ranks * DraftLocal;

struct alignas(256) Scratch {
    float mla_lse[Rows * sparse::Heads * sparse::MaxSplits];
    union {
        float mla_value[Rows * sparse::Heads * sparse::MaxSplits * sparse::Dim];
        tp_attention::Scratch tp;
    };
    bf16 mla[Rows * sparse::Heads * sparse::Dim];
    bf16 rotated[Rows * sparse::Heads * sparse::Dim];
    bf16 latent[Rows * dense::Latent];
    int8_t latent_q[Rows * dense::Latent];
    float latent_scale[Rows];
    bf16 attn[Rows * Hidden], mix[Rows * Hidden];
    // The same-input shadow passes this row buffer to DTK's fused gate.
    alignas(16) bf16 ffn[Rows * Hidden];
    bf16 shared[Rows * Hidden];
    float hc_stats[Rows * hc::Stats];
    unsigned ffn_gathered[Rows][ep::Ranks];
    routed_tp8::NormPart ffn_norm[Rows][ep::Ranks];
    float scores[Rows * ep::Experts], routes[Rows * ep::TopK];
    int counts[expert::LocalExperts], active_count, tile_count;
    int active_rows[Slots], tile_rows[TileSlots], return_rows[Slots];
    // The draft attention finishes before any expert input is dispatched.
    union alignas(16) {
        int8_t dispatched[Slots * Hidden];
        struct {
            bf16 q[DraftRows * sparse::Heads * sparse::Dim], qr[DraftRows * front::QRank];
            bf16 raw[DraftRows * front::Latent];
            int8_t input[DraftRows * Hidden], quant[DraftRows * front::QRank];
            float scale[DraftRows], qr_scale[DraftRows];
        } draft;
    };
    float dispatched_scale[Slots];
    alignas(16) bf16 activated[Slots * Inter];
    int8_t activated_q[Slots * Inter];
    float activated_scale[Slots];
    bf16 shared_activated[Rows * Inter];
    int8_t shared_activated_q[Rows * Inter];
    float shared_activated_scale[Rows];
};

struct Args {
    sparse::Args read;
    dense::OutputArgs project;
    hc::Args mhc;
    ep::Args exchange;
    expert::Args routed;
    dense::SharedArgs shared;
    int64_t* timeline;
    bool materialize_post;
    int source_rows;
    engram::Shard next;
    Projection wqb;
    Projection engram_wkv;
    Projection wqa, wkv, index_wq;
    const float* attn_fn;
    bool peer_k1;
    routed_tp8::Weights tp_experts;
    // Keep the two cache pointers in their own scalar load. Combining
    // them with the routed weights spills the full 16-word load on gfx936.
    alignas(16) tp_attention::Args tp;
    unsigned (*ffn_gathered)[ep::Ranks];
    routed_tp8::NormPart (*ffn_norm)[ep::Ranks];

    __device__ bool local_post() const { return source_rows == Rows && wqa.weight && tp.addresses; }

    __device__ const int64_t* next_post() const {
        return !materialize_post && local_post() ? tp.addresses : nullptr;
    }
};

template <bool Draft, bool SharedTp = false, typename Layer, typename Boundary>
__device__ __forceinline__ bool run_experts(Layer& a, dense::Partials& partials,
                                             dense::OutputPartials& wo_partials, Boundary boundary) {
    const auto& ex = a.exchange;
    const int block = blockIdx.x, tokens = ex.tokens;
    const bool parallel = ex.source >= 0;
    int shared_rows = 0;
    if constexpr (SharedTp) shared_rows = a.source_rows;
    const int shared_row = Blocks - 1 - block;
    const bool shared_signal = shared_row < shared_rows;
    const bool source = ex.rank == ex.source;
    auto* owner = SharedTp ? ep::peer(ex, ex.source) : nullptr;
    if constexpr (Draft) {
        ep::receive<DraftLocal>(ex);
        if (tokens) dense::shared_activate(a.shared, block);
        if (!boundary(16, true)) return false;
    } else {
        ep::receive(ex);
        const int t = block - expert::LocalExperts;
        const bool quantize = !SharedTp && parallel && t >= 0 && t < tokens;
        if (quantize) dense::shared_activate(a.shared, t);
        if (SharedTp && block == Blocks - 1 && threadIdx.x == 0)
            ep::publish(&ex.local->shared_ready, ep::acquire(&ex.local->epoch));
        if (a.next.weights) engram::gather<ep::Ranks, ep::Mailbox>(a.next, ex.peers);
        const int rank = t - Rows;
        const bool stage = source && a.next_post() && rank >= 0 && rank < ep::Ranks;
        if (stage) tp_post::stage_coefficients(ex, a.next_post(), a.mhc, rank);
        if (!boundary(16, block < expert::LocalExperts || quantize || a.next.weights || stage ||
                          (SharedTp && block == Blocks - 1))) return false;
    }
    expert::make_work(a.routed);
    const int first = shared_rows * ep::TopK;
    const bool shared_down = SharedTp && block >= first && block < first + SharedDownBlocks;
    if (!SharedTp && tokens > 0) {
        dense::int8_project<Inter, Hidden, 2>(
            a.shared.down, a.shared.activated_q, a.shared.activated_scale, a.shared.output, tokens, partials);
    }
    if (!boundary(17, block == 0 || (!SharedTp && tokens > 0))) return false;
    // Reuse WO_A's LDS for the INT32 K splits on lightly loaded EP ranks.
    const int tiles = *a.routed.tile_count;
    const bool split_gate = parallel && (tiles == 1 || tiles == 2);
    if (shared_signal) {
        const int tid = threadIdx.x;
        const unsigned epoch = ep::acquire(&ex.local->epoch);
        if (source) {
            if (tid < ep::Ranks && tid != ex.rank)
                ep::wait(ex, &ep::peer(ex, tid)->shared_ready, epoch, tid, ep::SharedActivationWait);
            __syncthreads();
            if (!ep::acquire(&ex.local->stopped)) {
                // Every gate/up shard has consumed the original input. Reuse its mailbox for down.
                quantize_row<Inter>(owner->shared.activated + shared_row * Inter,
                                    owner->shared.input + shared_row * Inter, owner->shared.scale + shared_row, true);
                __threadfence_system();
                __syncthreads();
                if (tid == 0) ep::publish(&ex.local->shared_quantized_ready[shared_row], epoch);
            }
        } else {
            if (tid == 0)
                ep::wait(ex, &owner->shared_quantized_ready[shared_row], epoch, ex.source, ep::SharedQuantizedWait);
            __syncthreads();
            if (!ep::acquire(&ex.local->stopped)) {
                const auto* from = reinterpret_cast<const uint4*>(owner->shared.input + shared_row * Inter);
                auto* to = reinterpret_cast<uint4*>(a.shared.activated_q + shared_row * Inter);
                static_assert(Inter % sizeof(uint4) == 0);
                if (tid < Inter / sizeof(uint4)) to[tid] = from[tid];
                if (tid == 0) a.shared.activated_scale[shared_row] = owner->shared.scale[shared_row];
            }
        }
    } else if (split_gate && tiles == 1)
        expert::project_gate_up<2, 4>(a.routed, tiles, wo_partials.gate);
    else if (split_gate)
        expert::project_gate_up<2, 2>(a.routed, tiles, wo_partials.gate);
    else if (shared_rows == Rows) expert::gate_up<Blocks - Rows>(a.routed, tiles);
    else expert::gate_up<Blocks - SharedTp>(a.routed, tiles);
    if (!boundary(18, shared_signal || (split_gate ? block < GateBlocks : tiles > 0))) return false;
    if (SharedTp && ep::acquire(&ex.local->stopped)) return false;
    expert::activate(a.routed);
    if constexpr (SharedTp) {
        // Use CTAs after the largest possible set of local routed activations.
        if (shared_down) {
            auto down = [&](auto start) {
                dense::int8_project<Inter, SharedHidden, 2, false, decltype(start)::value, 4, true, Hidden>(
                    a.shared.down, source ? owner->shared.input : a.shared.activated_q,
                    source ? owner->shared.scale : a.shared.activated_scale,
                    owner->shared.output + ex.rank * SharedHidden, shared_rows, partials);
            };
            if (shared_rows == 1) down(std::integral_constant<int, ep::TopK>{});
            else down(std::integral_constant<int, Rows * ep::TopK>{});
        }
    }
    if (!boundary(19, block < *a.routed.active_count || shared_down)) return false;
    // Each (source, token, top-k slot) has one writer. Push the results
    // during down and publish them through the existing combine barrier.
    if (parallel) a.routed.output = &ep::peer(ex, ex.source)->output[0][0];
    expert::down(a.routed);
    __threadfence_system();
    if (!boundary(20, *a.routed.tile_count > 0)) return false;
    ep::publish_and_wait(ex, &ep::Mailbox::combine, 21);
    if (!boundary(21, block == Blocks - 1)) return false;
    if (ep::acquire(&ex.local->stopped)) return false;
    if constexpr (Draft) ep::combine(ex, a.shared.output, hc::Args{}, false);
    else {
        auto* next = source && a.next_post()
            ? tp_attention::cache(a.next_post(), block / tp_post::Slices)->post.input : nullptr;
        ep::combine(ex, SharedTp ? owner->shared.output : a.shared.output, a.mhc, a.materialize_post, next);
    }
    return true;
}

template <typename Boundary, typename Skip>
__device__ __forceinline__ bool run_experts_tp8(Args& a, dense::Partials& partials,
                                                routed_tp8::Tile& tile, Boundary boundary, Skip skip) {
    const auto& ex = a.exchange;
    const int block = blockIdx.x, tokens = a.source_rows;
    const int routes = tokens * ep::TopK;
    const bool source = ex.rank == ex.source, signal = block == Blocks - 1;
    const int tid = threadIdx.x;
    const unsigned epoch = ep::acquire(&ex.local->epoch);
    auto mhc = a.mhc;
    mhc.tokens = tokens;
    auto* maxima = a.routed.activated_scale;
    bool norm = block < tokens;
    const bool striped_norm = tokens == Rows;
    if (striped_norm)
        norm = routed_tp8::normalize_verify(ex, mhc, a.project.quantized, a.project.scale, maxima,
                                           a.ffn_gathered, a.ffn_norm);
    else
        hc::normalize(mhc, a.project.quantized, a.project.scale, maxima);
    const int t = block - Rows;
    const bool sinkhorn = t >= 0 && t < ex.tokens;
    const float logit = sinkhorn && !striped_norm ? hc::logits(a.mhc, t) : 0.f;
    if (source && a.next.weights) engram::prepare(a.next, &ex.local->engram, tokens);
    // Idle ranks do not own the source's mask or hash-router token IDs.
    if (source && signal && tid < ep::Ranks * tokens) {
        auto& tp = ep::peer(ex, tid % ep::Ranks)->tp;
        const int row = tid / ep::Ranks;
        if (row == 0) tp.valid = ep::valid_rows(ex);
        if (ex.hash) tp.tokens[row] = ex.ids_i64 ? static_cast<const int64_t*>(ex.token_ids)[row]
                                                : static_cast<const int*>(ex.token_ids)[row];
        __threadfence_system();
    }
    if (!boundary(12, norm || (sinkhorn && !striped_norm) || (source && signal) ||
                      (a.next.weights && block * Threads < ex.tokens * engram::Input / 4)) ||
        ep::acquire(&ex.local->stopped)) return false;

    // EP8's activation buffer is unused by routed TP8, whose Gate/Up writes to the mailbox.
    static_assert(sizeof(Scratch::activated) >= sizeof(int2) * routed_tp8::SharedSplits * Rows * SharedInter);
    auto* sums = reinterpret_cast<int2*>(a.routed.activated);
    routed_tp8::project(ex, a.shared, tokens, partials, sums);
    if (!boundary(13, true)) return false;
    if (signal && tid < ep::Ranks && tid != ex.rank)
        ep::publish(&ep::peer(ex, tid)->tp_router[ex.rank], epoch);
    if (sinkhorn && !striped_norm) hc::sinkhorn<false, true>(a.mhc, t, logit);
    routed_tp8::prepare_inputs(ex, a.shared, tokens, sums, maxima);
    // The verify coefficients are consumed after residual collection.
    if (sinkhorn && striped_norm) hc::sinkhorn<false, true>(a.mhc, t, hc::logits(a.mhc, t));
    if (!boundary(14, true)) return false;
    const int row = block - routed_tp8::SharedBlocks;
    const bool route = row >= 0 && row < tokens;
    if (route && tid < ep::Ranks && tid != ex.rank)
        ep::wait(ex, &ex.local->tp_router[tid], epoch, tid, 13);
    if (!boundary(15, route)) return false;
    if (route) routed_tp8::select(ex, row);
    const bool collect = routed_tp8::collect_residual(ex, a.mhc, a.next_post());
    if (!boundary(16, route || collect) || ep::acquire(&ex.local->stopped)) return false;
    if (signal && tid == 0) ep::publish(&ex.local->shared_ready, epoch);
    if (a.next.weights) {
        engram::gather<1, ep::Mailbox>(a.next, ex.peers + ex.source);
        if (!boundary(17, true)) return false;
    } else skip(17, 17);

    routed_tp8::Args routed{a.tp_experts, ex.return_rows, ex.dispatched, ex.scales,
                            ex.local->tp.activated, a.routed.activated_q, a.routed.activated_scale};
    if (source && a.next_post() && block >= Blocks - ep::Ranks)
        tp_post::stage_coefficients(ex, a.next_post(), a.mhc, block - (Blocks - ep::Ranks));
    routed_tp8::gate_up(routed, tokens);
    // The last CTAs have one fewer Gate/Up tile. Gather and quantize the
    // shared row there, while the first CTAs finish the routed projection.
    const int shared_row = Blocks - 1 - block;
    if (shared_row < tokens) {
        if (tid < ep::Ranks && tid != ex.rank)
            ep::wait(ex, &ep::peer(ex, tid)->shared_ready, epoch, tid, ep::SharedActivationWait);
        __syncthreads();
        routed_tp8::quantize<true>(ex, shared_row, a.shared.activated_q, a.shared.activated_scale);
    }
    if (!boundary(18, block < routes * routed_tp8::TasksPerRoute, &ep::Mailbox::tp_gate)) return false;
    const bool active = block < routes && routed.ids[block] >= 0;
    if (active) routed_tp8::quantize(ex, block, routed.activated_q, routed.activated_scale);
    // Six MTP rows use 36 quantization CTAs. Another 40 CTAs each
    // handle 16 shared Down columns on the same rank as the routed Down.
    constexpr int First = Rows * ep::TopK;
    const bool shared_down = block >= First && block < First + SharedHidden / dense::Tile;
    if (shared_down) {
        dense::int8_project<Inter, SharedHidden, 1, false, First, 4, true>(
            a.shared.down, a.shared.activated_q, a.shared.activated_scale, a.shared.output, tokens, partials);
    }
    if (!boundary(19, active || shared_down)) return false;
    routed_tp8::down(routed, tokens, tile);
    if (!boundary(20, true)) return false;
    auto* next = a.next_post() ? &tp_attention::cache(a.next_post(), ex.rank)->post : nullptr;
    routed_tp8::reduce(ex, tokens, tile, a.shared.output, next);
    if (!boundary(21, true, &ep::Mailbox::combine)) return false;
    if (ex.tokens) ep::combine<true>(ex, &ex.local->tp.reduced[0][0], a.mhc, a.materialize_post);
    return true;
}

// Split the 16-column WQ_B tile across the two readiness gaps.
struct PeerQuery : front::QueryWeights<front::QRank / sizeof(I8x16) / front::MatrixGroups> {
    template <bool First>
    __device__ void prefetch(const Args& a) {
        const int tile = dense::wave_index();
        if (tile >= dense::GroupDim / dense::Tile) return;
        const int col = a.exchange.rank * dense::GroupDim + tile * front::MatrixColumns;
        constexpr int Half = Stripes / 2;
        front::QueryWeights<Stripes>::prefetch<First ? 0 : Half, First ? Half : Stripes>(a.wqb, col);
    }
};

template <bool Profile, int MarkStages, int Tokens, typename Boundary>
__device__ inline bool peer_project_a(Args& a, ep::Grid grid, Boundary finish, PeerQuery* query = nullptr) {
    const auto& ex = a.exchange;
    auto& local = *ex.local;
    auto* owner = ep::peer(ex, ex.source);
    auto& remote = owner->qkv;
    const unsigned epoch = ep::acquire(&local.epoch) + 1;
    const int block = blockIdx.x, tid = threadIdx.x;
    constexpr bool Separate = MarkStages == PeerK1Stages;
    const front::QkvShard<ep::Ranks, Tokens> shard(a.wqa, a.wkv, ex.rank);
    if constexpr (Separate) query->prefetch<true>(a);
    if constexpr (Profile && Separate) {
        __syncthreads();
        galaxyprof::mark_end<Profile, MarkStages>(a.timeline, 0);
    }
    const bool post_tp8 = Tokens == Rows && a.tp.addresses;
    if (post_tp8) {
        const auto& post = tp_attention::cache(a.tp.addresses, ex.rank)->post;
        if (tid == 0) ep::wait(ex, &post.ready, epoch, ex.source, tp_post::InputWait);
        __syncthreads();
        if constexpr (Separate) galaxyprof::mark_start<Profile, MarkStages>(a.timeline, 1);
        // Routed TP8 reuses these columns for attention post in K2.
        // EP8 can overwrite the scratch after the owner gathers them.
        static_assert(sizeof(Scratch::activated) >= Rows * hc::Copies * Hidden * sizeof(bf16));
        if (!tp_post::compute(ex, grid, a.tp.addresses, a.tp.layer, epoch, a.routed.activated, a.attn_fn)) return false;
        if constexpr (Profile && Separate) {
            __syncthreads();
            galaxyprof::mark_end<Profile, MarkStages>(a.timeline, 1);
        }
        __threadfence_system();
        if (!grid.sync(ex.peers, ex.rank, 30) || ep::acquire(&local.stopped)) return false;
        if (block == Blocks - 1 && tid == 0)
            ep::publish(&tp_attention::cache(a.tp.addresses, ex.source)->post.done[ex.rank], epoch);
    }
    if (tid < Tokens) ep::wait(ex, &local.qkv.input_ready[tid], epoch, ex.source, ep::QkvInputWait);
    __syncthreads();
    if constexpr (Separate) galaxyprof::mark_start<Profile, MarkStages>(a.timeline, post_tp8 ? 2 : 1);
    constexpr int PacksPerBlock = Tokens * Hidden / (Blocks * sizeof(uint4));
    static_assert(PacksPerBlock * Blocks * sizeof(uint4) == Tokens * Hidden && PacksPerBlock <= Threads);
    if (tid < PacksPerBlock && !ep::acquire(&local.stopped)) {
        const auto* from = reinterpret_cast<const uint4*>(remote.input);
        auto* to = reinterpret_cast<uint4*>(a.project.quantized);
        const int i = block * PacksPerBlock + tid;
        to[i] = from[i];
        if (block == 0 && tid < Tokens) a.project.scale[tid] = remote.scale[tid];
    }
    const bool ready = Separate && post_tp8 ? grid.sync(ex.peers, ex.rank, 31) : finish(Separate ? 1 : 0, true);
    if (!ready || ep::acquire(&local.stopped)) return false;
    shard.template project<true>(a.project.quantized, a.project.scale, remote.raw);
    if (!finish(Separate ? 2 : 1, true)) return false;
    if (block == Blocks - 1 && tid == 0) {
        // The owner can poll all seven completions locally after the final shard stores.
        auto* ready = a.tp.addresses ? &tp_attention::cache(a.tp.addresses, ex.source)->qkv_ready[ex.rank]
                                     : &local.qkv.output_ready;
        ep::publish(ready, epoch);
    }
    if constexpr (Separate) {
        query->prefetch<false>(a);
        if constexpr (Profile) {
            __syncthreads();
            galaxyprof::mark_end<Profile, MarkStages>(a.timeline, 3);
        }
    }
    if (a.tp.addresses) {
        static_assert(front::QRank == Blocks * sizeof(uint4));
        auto* kv = tp_attention::cache(a.tp.addresses, ex.rank);
        if (tid < Tokens) ep::wait(ex, &kv->latent_ready[tid], epoch, ex.source, 0);
        if constexpr (Profile && Separate && Tokens > 1) __syncthreads();
        if constexpr (Separate) galaxyprof::mark_start<Profile, MarkStages>(a.timeline, 4);
        if (tid < Tokens && !ep::acquire(&local.stopped)) {
            // All CTAs have finished using the WQ_A input scratch.
            const int i = tid * Blocks + block;
            reinterpret_cast<uint4*>(a.project.quantized)[i] = reinterpret_cast<const uint4*>(owner->latent_q)[i];
            if (block == 0) a.project.scale[tid] = owner->latent_scale[tid];
            if (block == 1) local.positions[tid] = owner->positions[tid];
        }
    } else if (block == Blocks - 1 && tid == 0) {
        ep::wait(ex, &local.query_ready, epoch, ex.source, 0);
    }
    if constexpr (Profile && Separate) {
        __syncthreads();
        if (!a.tp.addresses) galaxyprof::mark_start<Profile, MarkStages>(a.timeline, 4);
        galaxyprof::mark_end<Profile, MarkStages>(a.timeline, 4);
    }
    if (!grid.sync(ex.peers, ex.rank, 31)) return false;
    galaxyprof::mark_start<Profile, MarkStages>(a.timeline, Separate ? 5 : 2);
    return !ep::acquire(&local.stopped);
}

template <int Tokens>
__device__ inline void peer_project_b(const Args& a, const PeerQuery* prefetched = nullptr) {
    const int tile = dense::wave_index();
    if (tile >= dense::GroupDim / dense::Tile) return;
    const auto& ex = a.exchange;
    const auto& local = *ex.local;
    SwaStore swa{};
    swa.positions = local.positions;
    swa.positions_i64 = true;
    swa.frequencies = a.project.frequencies;
    swa.max_position = a.project.frequency_rows;
    auto* query = a.tp.addresses ? ex.local->queries : ep::peer(ex, ex.source)->queries;
    const bool staged = a.tp.addresses && a.wqa.weight;
    const auto* qr = staged ? a.project.quantized : local.latent_q;
    const auto* scale = staged ? a.project.scale : local.latent_scale;
    if (prefetched) {
        const int col = ex.rank * dense::GroupDim + tile * front::MatrixColumns;
        front::store_verify_tile<true, Tokens>(a.wqb, col, scale, query + col, front::MaxHeads * front::HeadDim,
                                          threadIdx.x % front::WaveSize,
                                          prefetched->project<Tokens>(a.wqb, col, qr), Tokens != 1, &swa);
    } else front::query_group<Tokens>(ex.rank, tile, a.wqb, qr, scale, query, swa);
    if (!a.tp.addresses) __threadfence_system();
}

// Peers may project their local heads in K1 or at the start of K2.
template <int Tokens>
__device__ inline bool peer_query(const Args& a, const PeerQuery* prefetched = nullptr) {
    const auto& ex = a.exchange;
    peer_project_b<Tokens>(a, prefetched);
    const bool score = a.index_wq.weight && tp_attention::cache(a.tp.addresses, ex.rank)->score;
    if (score && dense::wave_index() >= 288) {
        const int tile = dense::wave_index() - 288;
        auto* dst = tp_attention::cache(a.tp.addresses, ex.source);
        tp_attention::index_tile<Tokens>(dst, ex.rank, tile, a.index_wq, a.project.quantized, a.project.scale);
        __threadfence_system();
        if (threadIdx.x % 64 == 0)
            ep::publish(&dst->index_ready[ex.rank][tile], ep::acquire(&ex.local->epoch) + 1);
    }
    // With WQ_A sharded, the latent can arrive before the current SWA row.
    // Refresh layers already wait for selected rows after the SWA store.
    if (a.wqa.weight && a.tp.addresses && !a.tp.refresh && blockIdx.x == Blocks - 1 && threadIdx.x == 3 * front::WaveSize)
        ep::wait(ex, &ex.local->query_ready, ep::acquire(&ex.local->epoch) + 1, ex.source, 0);
    return score;
}

template <bool Profile, int Tokens>
__global__ __launch_bounds__(Threads) void dsv41_k1_peer_graph(Args a, ep::Grid grid) {
    const auto& ex = a.exchange;
    galaxyprof::begin<Profile, PeerK1Stages>(a.timeline);
    auto finish = [&](int stage, bool) {
        if constexpr (Profile) {
            __syncthreads();
            galaxyprof::mark_end<Profile, PeerK1Stages>(a.timeline, stage);
        }
        const bool ok = grid.sync(ex.peers, ex.rank, 31);
        galaxyprof::mark_start<Profile, PeerK1Stages>(a.timeline, stage + 1);
        return ok;
    };
    PeerQuery weights;
    if (!peer_project_a<Profile, PeerK1Stages, Tokens>(a, grid, finish, &weights)) {
        // The next graph node must not publish the epoch on a failed projection.
        if (blockIdx.x == 0 && threadIdx.x == 0) ep::publish(&ex.local->stopped, 1);
        return;
    }
    const bool score = peer_query<Tokens>(a, &weights);
    if constexpr (Profile) {
        const unsigned active = (1u << PeerK1Stages) - 1;
        const unsigned layout = (score ? 7u : 3u) | (Tokens == Rows ? 8u : 0u);
        const unsigned Mask = a.tp.addresses ? active | (layout << PeerK1Stages)
                                             : (active & ~(1u << 4)) | (1u << PeerK1Stages);
        galaxyprof::set_flags<Profile, PeerK1Stages>(a.timeline, Mask);
    }
    galaxyprof::end<Profile, PeerK1Stages>(a.timeline);
}

template <bool Profile, bool Graph, bool EngramWkv = false, bool SharedTp = false>
__device__ __forceinline__ void run_k2(Args& a, ep::Grid grid, bool routed_tp, bool local_heads) {
    __shared__ dense::Partials partials;
    __shared__ union {
        dense::OutputPartials wo;
        routed_tp8::Tile routed;
    } lds;
    auto& wo_partials = lds.wo;
    unsigned activity = 0;
    auto sync = [&]() {
        if constexpr (Graph) return grid.sync(a.exchange.peers, a.exchange.rank, 31);
        cooperative_groups::this_grid().sync();
        return true;
    };
    auto finish = [&](int stage, bool active, unsigned ep::Mailbox::*phase = nullptr) {
        if (routed_tp && stage == (a.wqb.weight ? 4 : 3) && !active)
            active = routed_tp8::scatter_residual(a.exchange, a.mhc, a.local_post());
        if constexpr (Profile) {
            activity |= static_cast<unsigned>(active) << stage;
            __syncthreads();
            galaxyprof::mark_end<Profile, Stages>(a.timeline, stage);
        }
        if (local_heads && a.source_rows == Rows && stage == 4) {
            // Scale reducers consume WO_A tiles as their flags arrive.
        } else if (routed_tp && stage == 11) {
            // The row flags already order the input and statistics copies.
        } else if (routed_tp && (stage == 14 || stage == 15 || stage == 20)) {
            // Local dispatch and score polling use independent waves.
            // Only the route CTAs need the flags before selecting experts.
            if (stage == 20 || (stage == 15 && active)) __syncthreads();
        } else if (!sync()) return false;
        if (phase) {
            // Separate the activation exchange and result handoff from compute.
            const auto& ex = a.exchange;
            ep::publish_and_wait(ex, phase, stage, phase == &ep::Mailbox::combine);
            if (!sync() || ep::acquire(&ex.local->stopped)) return false;
        }
        galaxyprof::mark_start<Profile, Stages>(a.timeline, stage + 1);
        return true;
    };
    // Reuse the eliminated WO_B transfer slot, keeping 23 timestamp pairs.
    const bool share = a.wqb.weight != nullptr;
    auto boundary = [&](int stage, bool active) {
        return finish(stage + (share && stage <= 6), active);
    };
    // Unused stages have zero duration and require no grid synchronization.
    auto skip = [&](int first, int last) {
        galaxyprof::skip_stages<Profile, Stages>(a.timeline, first, last);
    };
    const auto& ex = a.exchange;
    const bool parallel = ex.source >= 0, source = ex.rank == ex.source;
    const bool qkv_tp8 = Graph && a.wqa.weight;
    const bool peer_qkv = qkv_tp8 && !source;
    // Read the sticky local result only on ranks that just waited, after
    // the grid sync. Every such read precedes the next wait by a grid sync.
    auto stopped = [&] { return ep::acquire(&ex.local->stopped) != 0; };
    const int tokens = a.project.tokens, block = blockIdx.x;
    const bool head = (tokens == 1 ? block : 2 * block) < tokens * sparse::Heads;
    const bool row = block < tokens;
    galaxyprof::begin<Profile, Stages>(a.timeline);
    const bool signal = block == Blocks - 1;
    const bool project_here = share && !source && !a.peer_k1;
    if (project_here) {
        // Local-head attention has a single trace slot for query preparation.
        auto ready = [&](int stage, bool active) { return local_heads ? sync() : finish(stage, active); };
        if (peer_qkv) {
            if (a.source_rows == 1) {
                if (!peer_project_a<Profile, Stages, 1>(a, grid, ready)) return;
            } else if (!peer_project_a<Profile, Stages, Rows>(a, grid, ready)) return;
        } else {
            if (signal && threadIdx.x == 0)
                ep::wait(ex, &ex.local->query_ready, ep::acquire(&ex.local->epoch) + 1, ex.source, 0);
            if (!ready(0, signal) || stopped()) return;
        }
        if (a.source_rows == 1) peer_query<1>(a);
        else peer_query<Rows>(a);
        if (!local_heads && !finish(peer_qkv ? 2 : 1, true)) return;
    }
    if (local_heads) {
        if (!project_here && stopped()) return;
        if (!tp_attention::run(a.tp, ex, a.read, a.project, a.source_rows, project_here, wo_partials, finish, skip)) return;
    } else if (share && !source) {
        if (a.peer_k1) {
            if (stopped()) return;
            skip(0, 2);
        }
        // The existing epoch also publishes the completed query group.
        ep::start_epoch(ex);
    } else {
        ep::start_epoch(ex);
        if (share) {
            if (!finish(0, signal)) return;
            if (stopped()) return;
        }
        const bool split_work = sparse::split(a.read);
        if (!boundary(0, split_work || (!share && signal))) return;
        if (!share && source && stopped()) return;
    }
    // The DP source owns MLA and the KV pages. Scatter each group during
    // inverse RoPE so the other seven ranks can start WO_A immediately.
    auto rotate = [&](int h, int col, auto values) {
        constexpr int GroupHeads = dense::GroupDim / dense::HeadDim;
        bf16* dst = a.project.rotated + h * dense::HeadDim + col;
        if (parallel) {
            const int group = h % sparse::Heads / GroupHeads;
            const int local = h / sparse::Heads * GroupHeads + h % GroupHeads;
            dst = ep::peer(ex, group)->wo.rotated + local * dense::HeadDim + col;
        }
        dense::inverse_rope(a.project, h, col, values, dst);
    };
    if (!local_heads) {
        if (tokens == 1) sparse::combine<Threads>(a.read, rotate);
        else sparse::combine<32>(a.read, rotate);
        if (parallel && tokens) __threadfence_system();
        if (!parallel || tokens) {
            if (!boundary(1, head)) return;
        } else if (share) {
            if (!peer_qkv) skip(2, 2);
        } else skip(1, 1);
    }

    if (parallel) {
        auto& origin = ep::peer(ex, ex.source)->wo;
        auto& local = ex.local->wo;
        if (!local_heads) {
            ep::projection_input(ex, &ep::Mailbox::wo_a_input, 2);
            if (!boundary(2, signal)) return;
            if (!source && stopped()) return;
            if (a.source_rows == 1) {
                const int base = ex.rank * dense::Rank;
                dense::decode_wo_a<dense::Rank>(local.rotated, a.project.weight_a,
                                                origin.latent + base);
            } else {
                dense::grouped_bf16<true>(local.rotated, a.project.weight_a, origin.latent, Rows, wo_partials, ex.rank);
            }
            __threadfence_system();
            if (!boundary(3, block < dense::Rank / dense::Tile)) return;
            ep::publish_and_wait(ex, &ep::Mailbox::wo_a_done, 4, true);
            if (!boundary(4, signal)) return;
            if (source && stopped()) return;

            // One CTA per (row, destination) quantizes directly into the
            // consumer's mailbox before publishing the WO_B input.
            const bool send = block < tokens * ep::Ranks;
            if (send) {
                const int t = block / ep::Ranks;
                auto& dst = ep::peer(ex, block % ep::Ranks)->wo;
                quantize_row<dense::Latent>(origin.latent + t * dense::Latent, dst.q + t * dense::Latent,
                                            dst.scale + t, true);
                __threadfence_system();
            }
            if (tokens) {
                if (!boundary(5, send)) return;
            } else if (share) skip(6, 6);
            else skip(5, 5);
            ep::projection_input(ex, &ep::Mailbox::wo_b_input, 6);
            if (!boundary(6, signal)) return;
            if (!source && stopped()) return;
        }
        if (!share) skip(7, 7);
        dense::parallel_wo_b(a.project.weight_b, local.q, local.scale, routed_tp ? nullptr : origin.attn,
                             ex.rank, a.source_rows,
                             wo_partials, local.partial, [&] { return boundary(8, true); });
        if (routed_tp) {
            // The EP8 activation storage is free until the shared projection.
            static_assert(sizeof(Scratch::activated) >= Rows * hc::Copies * Hidden * sizeof(bf16));
            auto* residual = source ? a.mhc.residual : a.routed.activated;
            __syncthreads();
            routed_tp8::attention_post(ex, a.mhc, a.source_rows, wo_partials, residual, a.local_post());
            if (!boundary(9, true)) return;
            auto* next = a.next_post() ? &tp_attention::cache(a.next_post(), ex.rank)->post : nullptr;
            if (signal && threadIdx.x < a.source_rows * ep::Ranks) {
                const int row = threadIdx.x / ep::Ranks, rank = threadIdx.x % ep::Ranks;
                a.ffn_gathered[row][rank] = 0;
                if (a.source_rows == Rows) {
                    a.ffn_norm[row][rank].square_ready = 0;
                    a.ffn_norm[row][rank].peak_ready = 0;
                }
            }
            routed_tp8::ffn_partials(ex, a.mhc, a.source_rows, residual, next);
            if (!boundary(10, true)) return;
            const bool gather = routed_tp8::gather_partials(ex, a.mhc, a.source_rows, a.ffn_gathered);
            if (!boundary(11, gather)) return;
        } else {
            __threadfence_system();
            if (!boundary(9, true)) return;
            ep::publish_and_wait(ex, &ep::Mailbox::wo_b_done, 10, true);
            if (!boundary(10, signal)) return;
            if (source) {
                if (stopped()) return;
                // Restore the local shadow output before EP reuses the mailbox.
                const int col = block * hc::Slice + threadIdx.x % hc::Slice;
                for (int t = threadIdx.x / hc::Slice; t < tokens; t += Threads / hc::Slice)
                    a.project.output[t * Hidden + col] = origin.attn[t * Hidden + col];
                __syncthreads();
            }
        }
    } else {
        skip(2, 2);
        if (tokens == 1)
            dense::decode_wo_a(a.project.rotated, a.project.weight_a, a.project.latent);
        else if (tokens > 0)
            dense::grouped_bf16<false>(a.project.rotated, a.project.weight_a, a.project.latent, tokens, wo_partials);
        if (!boundary(3, tokens > 0)) return;
        skip(4, 4);
        if (row)
            quantize_row<dense::Latent>(a.project.latent + block * dense::Latent,
                                        a.project.quantized + block * dense::Latent, a.project.scale + block, true);
        if (!boundary(5, row)) return;
        skip(6, 7);
        if (tokens > 0)
            dense::int8_project<dense::Latent, Hidden, 2>(
                a.project.weight_b, a.project.quantized, a.project.scale, a.project.output, tokens, partials);
        // WO_B's two column tiles and the following mHC slice belong to the same CTA.
        static_assert(4 * dense::Tile == hc::Slice);
        if constexpr (Profile) activity |= static_cast<unsigned>(tokens > 0) << 8;
        stage_barrier<Profile, Stages>(a.timeline, 8, cooperative_groups::this_thread_block());
        skip(9, 10);
    }
    if (routed_tp) {
        if (!run_experts_tp8(a, partials, lds.routed, finish, skip)) return;
    } else {
        hc::partials(a.mhc);
        if (!boundary(11, tokens > 0)) return;
        hc::normalize(a.mhc);
        const bool stage = source && a.next_post() && block >= Rows && block < tp_post::GatherEnd;
        if (stage) tp_post::stage_residual(a.next_post(), a.mhc.residual);
        if (a.next.weights) engram::prepare(a.next, &ex.local->engram, tokens);
        if (!boundary(12, row || stage || (a.next.weights && (block * Threads < engram::Hashes * engram::MaxRows ||
                                                     block * Threads < tokens * engram::Input / 4)))) return;
        constexpr int CoeffBlock = ep::Experts / ep::RouterExpertsPerBlock;
        if (block >= CoeffBlock && block < CoeffBlock + tokens) {
            const int t = block - CoeffBlock;
            hc::sinkhorn(a.mhc, t, hc::logits(a.mhc, t));
        }
        const bool router_work = ep::router_scores(a.exchange);
        ep::dispatch_input(a.exchange, block - CoeffBlock - Rows);
        // The native FFN norm supplies the shared expert with ties-away INT8.
        // DeepEP uses ties-even. Reuse WO_B's dead activation buffer for the former.
        const int shared_row = block - CoeffBlock - 2 * Rows;
        if (shared_row >= 0 && shared_row < tokens) {
            if constexpr (SharedTp) {
                quantize_row<Hidden>(a.shared.input + shared_row * Hidden, ex.local->shared.input + shared_row * Hidden,
                                     ex.local->shared.scale + shared_row, false);
                __threadfence_system();
                __syncthreads();
                if (threadIdx.x == 0)
                    ep::publish(&ex.local->shared_input_ready[shared_row], ep::acquire(&ex.local->epoch));
            } else {
                quantize_row<Hidden>(a.shared.input + shared_row * Hidden, a.project.quantized + shared_row * Hidden,
                                     a.project.scale + shared_row, false);
            }
        }
        if (!boundary(13, router_work || (block >= CoeffBlock && block < CoeffBlock + tokens) ||
                          (block >= CoeffBlock + Rows && block < CoeffBlock + Rows + tokens) ||
                          (shared_row >= 0 && shared_row < tokens))) return;
        // EP8 uses CTA 79 for dispatch outside the 72 shared Gate/Up CTAs.
        static_assert(GateBlocks + ep::MaxRows < Blocks);
        ep::select(a.exchange, block - GateBlocks);
        const bool route = block >= GateBlocks && block < GateBlocks + ep::MaxRows;
        const bool gate = SharedTp ? block < SharedGateEnd : tokens > 0 && block < GateBlocks;
        const int copy_row = Blocks - 1 - block;
        if constexpr (SharedTp) {
            if (copy_row < a.source_rows) {
                const auto* owner = ep::peer(ex, ex.source);
                if (!source && threadIdx.x == 0)
                    ep::wait(ex, &owner->shared_input_ready[copy_row], ep::acquire(&ex.local->epoch), ex.source, ep::SharedInputWait);
                __syncthreads();
                if (!stopped()) {
                    const auto& shared = owner->shared;
                    const auto* from = reinterpret_cast<const uint4*>(shared.input + copy_row * Hidden);
                    auto* to = reinterpret_cast<uint4*>(a.project.quantized + copy_row * Hidden);
                    for (int i = threadIdx.x; i < Hidden / sizeof(uint4); i += Threads)
                        to[i] = from[i];
                    if (threadIdx.x == 0) a.project.scale[copy_row] = shared.scale[copy_row];
                }
            }
        }
        if (parallel) {
            if (!boundary(14, route || (SharedTp && copy_row < a.source_rows))) return;
            ep::publish_and_wait(ex, &ep::Mailbox::dispatch, 15);
        }
        if (gate) {
            if constexpr (SharedTp) {
                dense::int8_project<Hidden, SharedInter, 1, true, 0, 4, true, Inter>(
                    a.shared.gate_up, a.shared.input_q, a.shared.input_scale,
                    ep::peer(ex, ex.source)->shared.activated + ex.rank * SharedInter, a.source_rows, partials);
                __threadfence_system();
            } else {
                dense::int8_project<Hidden, Inter, 1, true>(
                    a.shared.gate_up, a.shared.input_q, a.shared.input_scale, a.shared.activated, tokens, partials);
            }
        }
        if (!parallel) {
            if (!boundary(14, route || gate)) return;
            ep::publish_and_wait(ex, &ep::Mailbox::dispatch, 15);
            if (tokens > 0) dense::shared_activate(a.shared, block);
        }
        if (!boundary(15, block == Blocks - 1 || (parallel ? gate : row)) || stopped()) return;
        if (!run_experts<false, SharedTp>(a, partials, wo_partials, boundary)) return;
    }
    bool engram_work = false;
    if constexpr (EngramWkv) {
        // The combine barrier orders all writes to the next layer's gathered rows.
        auto* owner = ep::peer(ex, ex.source);
        if (block < a.source_rows)
            quantize_row<engram::Input>(owner->engram.values + block * engram::Input,
                                        a.project.quantized + block * engram::Input, a.project.scale + block, false);
        if (!grid.sync(ex.peers, ex.rank, ep::EngramWkvGrid)) return;
        engram_work = a.source_rows == 1
            ? ep::project_engram_wkv<1>(a.engram_wkv, a.project.quantized, a.project.scale, owner->engram_kv, ex.rank)
            : ep::project_engram_wkv<Rows>(a.engram_wkv, a.project.quantized, a.project.scale, owner->engram_kv, ex.rank);
        if (engram_work) __threadfence_system();
        if (!grid.sync(ex.peers, ex.rank, ep::EngramWkvGrid)) return;
        if (signal && threadIdx.x == 0)
            ep::publish(&ex.local->engram_wkv_ready, ep::acquire(&ex.local->epoch));
    }
    if constexpr (Profile) {
        if (threadIdx.x == 0) {
            activity |= static_cast<unsigned>(tokens > 0 || engram_work) << (Stages - 1);
            // Keep the hardware ID in the low half. The high half identifies
            // the CTA's assigned stages, with a flag for the trace decoder.
            const unsigned layout = ((SharedTp ? 15u : routed_tp ? 5u : 1u) |
                                     (local_heads ? 32u : qkv_tp8 && !a.peer_k1 ? 16u : 0u) |
                                     (a.local_post() ? 64u : 0u) | (a.next_post() ? 128u : 0u) |
                                     (local_heads && a.tp.refresh && !source ? 256u : 0u)) << Stages;
            galaxyprof::set_flags<Profile, Stages>(a.timeline, activity | layout);
        }
    }
    galaxyprof::end<Profile, Stages>(a.timeline);
}

// Specialize cooperative launches so the 64-head paged decoder and the
// local-head mirror never share a register allocation.
template <bool Profile, bool RoutedTp = false, bool LocalHeads = false>
__global__ __launch_bounds__(Threads) void dsv41_k2(Args a) {
    run_k2<Profile, false>(a, {}, RoutedTp, LocalHeads);
}

// Keep EP8 and routed TP8 separate. Compiling both Gate/Up paths into
// the same grid serializes the EP8 weight loads on gfx936.
template <bool Profile, bool EngramWkv = false, bool SharedTp = false, bool RoutedTp = false, bool LocalHeads = false>
__global__ __launch_bounds__(Threads) void dsv41_k2_graph(Args a, ep::Grid grid) {
    run_k2<Profile, true, EngramWkv, SharedTp>(a, grid, RoutedTp, RoutedTp ? LocalHeads : a.tp.addresses != nullptr);
}

constexpr int MixWidth = hc::Copies * Hidden, MixSplits = 8, MixCols = 3;
constexpr int MixBlocks = MixSplits * hc::Mix / MixCols;

// Preserve the eight contiguous K intervals and final serial fold of
// DTK's FP32 GEMM. Each of 64 waves produces a 5 x 3 partial.
__device__ inline void draft_projection(const hc::Args& a, float* partials) {
    constexpr int K = MixWidth / MixSplits;
    const int split = blockIdx.x % MixSplits, col = blockIdx.x / MixSplits * MixCols;
    const int n = threadIdx.x % 16, d = threadIdx.x / 16;
    const int start = split * K + 2 * d;
    const auto* x = a.residual + min(n, DraftRows - 1) * MixWidth + start;
    const auto* w = a.fn + (col + min(n, MixCols - 1)) * MixWidth + start;
    hc::Quad sum{};
#pragma unroll 32
    for (int k = 0; k < K; k += 8) {
        const auto weight = *reinterpret_cast<const hc::Pair*>(w + k);
        sum = __builtin_hcu_mmac_16x16x8_f32(weight, hc::pair(x + k), sum);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = d + j * 4;
        if (n < MixCols && row < DraftRows)
            partials[(split * DraftRows + row) * hc::Mix + col + n] = sum[j];
    }
}

// Match torch.mean over 20,480 FP32 squares. The 512 vector lanes
// first fold in pairs of waves, then reduce adjacent lanes.
__device__ inline void draft_squares(const bf16* input, float* parts, int part) {
    using B4 = bf16 __attribute__((ext_vector_type(4)));
    const int lane = threadIdx.x % 64, row = part / 4;
    const auto* x = reinterpret_cast<const B4*>(input + row * MixWidth) + part % 4 * 128 + lane;
    float v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        hc::Quad q{};
#pragma unroll
        for (int i = 0; i < MixWidth / 4; i += 512) {
            const auto f = __builtin_convertvector(x[i + k * 64], hc::Quad);
            q += f * f;
        }
        v[k] = q[0] + q[1] + q[2] + q[3];
    }
    float total = v[0] + v[1];
#pragma unroll
    for (int i = 1; i < 64; i *= 2) total += __shfl_xor(total, i);
    if (!lane) parts[part] = total;
}

// Each row spans 16 CUs. Recompute its small set of HC coefficients in
// LDS so the residual and the next input can share one pass over 320 columns.
__global__ __launch_bounds__(Threads) void draft_boundary(hc::Args a) {
    constexpr int Groups = Blocks / DraftRows, Columns = Hidden / Groups, Vec = 8;
    static_assert(Groups * DraftRows == Blocks && Columns * Groups == Hidden && Columns / 2 <= Threads);
    static_assert(MixBlocks == 64 && (Blocks - MixBlocks) * (Threads / 64) >= DraftRows * 4);
    static_assert(DraftRows * (Hidden / Vec + MixSplits * hc::Mix + 4) <= Rows * hc::Stats);
    const int t = blockIdx.x / Groups, group = blockIdx.x % Groups, i = threadIdx.x;
    float* projection = a.stats + DraftRows * (Hidden / Vec);
    float* squares = projection + MixSplits * DraftRows * hc::Mix;
    if (blockIdx.x < MixBlocks) {
        if (i < 64) draft_projection(a, projection);
    } else {
        const int part = blockIdx.x - MixBlocks + (i / 64) * (Blocks - MixBlocks);
        if (part < DraftRows * 4) draft_squares(a.residual, squares, part);
    }
    cooperative_groups::this_grid().sync();

    __shared__ float pre[hc::Copies], post[hc::Copies], comb[hc::Copies * hc::Copies];
    __shared__ bf16 row[Columns];
    a.post_out = post;
    a.comb_out = comb;
    if (i < 16) {
        // Match torch.rsqrt's rounding before the FP32 projection scaling.
        const auto* u = squares + t * 4;
        const float mean = ((u[0] + u[2]) + (u[1] + u[3])) * (1.f / MixWidth);
        const float inv = 1.0 / sqrt(double(mean + a.eps));
        const auto logit = [&](int j, int s) {
            float dot = 0.f;
#pragma unroll
            for (int k = 0; k < MixSplits; ++k)
                dot += projection[(k * DraftRows + t) * hc::Mix + j];
            return fmaf(dot * inv, a.scale[s], a.base[j]);
        };
        if (i < hc::Copies) {
            pre[i] = 1.f / (1.f + expf(-logit(i, 0))) + a.hc_eps;
            post[i] = 2.f / (1.f + expf(-logit(i + hc::Copies, 1)));
        }
        hc::sinkhorn<true>(a, 0, logit(i + 2 * hc::Copies, 2));
    }
    __syncthreads();
    if (i < Columns / 2) {
        const int col = group * Columns + i * 2;
        a.residual += t * hc::Copies * Hidden;
        a.layer_out += t * hc::Copies * Hidden;
        hc::expert_post(a, 0, col, hc::pair(a.attn + t * Hidden + col));
        hc::Pair total{};
#pragma unroll
        for (int c = 0; c < hc::Copies; ++c)
            total = hc::add_product(hc::pair(a.layer_out + c * Hidden + col), pre[c], total);
        row[2 * i] = bf16(total[0]);
        row[2 * i + 1] = bf16(total[1]);
    }
    __syncthreads();
    float inv = 1.f;
    if (a.norm_weight) {
        // The native draft RMSNorm reduces 640 lanes of eight contiguous
        // values, then ten wave sums. Keep that order at the CU boundaries.
        float* sq = a.stats + t * (Hidden / Vec);
        if (i < Columns / Vec) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < Vec; ++j) {
                const float v = float(row[i * Vec + j]);
                sum += v * v;
            }
            sq[group * (Columns / Vec) + i] = sum;
        }
        cooperative_groups::this_grid().sync();
        constexpr int Waves = Hidden / (Vec * 64);
        __shared__ float parts[Waves];
        const int lane = i % 64;
        for (int k = i; k < Hidden / Vec; k += Threads) {
            const float partial = sum_lanes<64>(sq[k]);
            if (!lane) parts[k / 64] = partial;
        }
        __syncthreads();
        const float sum = sum_lanes<64>(lane < Waves ? parts[lane] : 0.f);
        inv = rsqrtf(sum / Hidden + a.norm_eps);
    }
    if (i < Columns / 2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = i * 2 + j, col = group * Columns + k;
            const bf16 v = a.norm_weight ? bf16((float(row[k]) * inv) * float(a.norm_weight[col])) : row[k];
            a.mix_input[t * Hidden + col] = v;
        }
    }
}

std::tuple<at::Tensor, at::Tensor> draft_mix(
        const at::Tensor& x, const at::Tensor& branch, const at::Tensor& fn,
        const at::Tensor& scale, const at::Tensor& base, double rms_eps, double hc_eps, int64_t iters,
        const at::Tensor& scratch, const std::optional<at::Tensor>& norm, double norm_eps) {
    dense::check(x, x, at::kBFloat16, {DraftRows, hc::Copies, Hidden});
    dense::check(x, branch, at::kBFloat16, {DraftRows, Hidden});
    dense::check(x, fn, at::kFloat, {hc::Mix, MixWidth});
    dense::check(x, scale, at::kFloat, {3});
    dense::check(x, base, at::kFloat, {hc::Mix});
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    if (norm) dense::check(x, *norm, at::kBFloat16, {Hidden});
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.get_device()).stream();
    auto residual = at::empty_like(x), mixed = at::empty_like(branch);
    hc::Args a{};
    a.attn = static_cast<const bf16*>(branch.data_ptr());
    a.residual = static_cast<bf16*>(x.data_ptr());
    a.layer_out = static_cast<bf16*>(residual.data_ptr());
    a.mix_input = static_cast<bf16*>(mixed.data_ptr());
    a.fn = fn.data_ptr<float>();
    a.stats = static_cast<Scratch*>(scratch.data_ptr())->hc_stats;
    a.norm_weight = norm ? static_cast<const bf16*>(norm->data_ptr()) : nullptr;
    a.norm_eps = norm_eps;
    a.eps = rms_eps;
    a.hc_eps = hc_eps;
    a.iters = iters;
    a.scale = scale.data_ptr<float>();
    a.base = base.data_ptr<float>();
    void* args[] = {&a};
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(draft_boundary), args, stream));
    return {residual, mixed};
}

struct DraftCommit {
    const bf16* x;
    Scratch* scratch;
    Projection kv[3];
    const bf16* norm[3];
    SwaStore store[3];
};

template <int Split>
__device__ void project_context(const DraftCommit& a, int tile) {
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int stage = tile / 32, channel = tile % 32 * 16;
    const auto& kv = a.kv[stage];
    auto* s = a.scratch;
    front::Int4 dot[1]{};
    front::verify_dots<Hidden, Split, Rows>(kv, channel, s->latent_q, lane, wave % Split, dot);
    __shared__ front::Int4 parts[Threads];
    parts[threadIdx.x] = dot[0];
    __syncthreads();
    if (wave % Split == 0) {
#pragma unroll
        for (int i = 1; i < Split; ++i) dot[0] += parts[threadIdx.x + 64 * i];
        front::store_verify_tile<false, Rows>(kv, channel, s->latent_scale,
            s->latent + stage * Rows * 512 + channel, 512, lane, dot[0], true);
    }
}

__global__ __launch_bounds__(Threads) void dsv41_dspark_commit(DraftCommit a) {
    const auto grid = cooperative_groups::this_grid();
    auto* s = a.scratch;
    const int b = blockIdx.x;
    if (b < Rows)
        quantize_row<Hidden>(a.x + b * Hidden, s->latent_q + b * Hidden, s->latent_scale + b, true);
    grid.sync();
    // Three KV projections share one quantized input. Of 96 output tiles,
    // 64 use four waves each and the last 32 share the remaining 16 CUs.
    static_assert(Blocks == 80 && Threads == 256 && dense::Latent >= Hidden && dense::Latent >= 3 * 512);
    if (b < 64) project_context<4>(a, b);
    else project_context<2>(a, b + (threadIdx.x / 128) * 16);
    grid.sync();
    if (b < 3 * Rows) write_swa(a.store[b / Rows], b % Rows, s->latent + b * 512, a.norm[b / Rows]);
}

struct DraftAttention {
    front::Args front;
    sparse::Args read;
    dense::OutputArgs project;
};

__global__ __launch_bounds__(Threads) void dsv41_dspark_attention(DraftAttention a) {
    const auto grid = cooperative_groups::this_grid();
    __shared__ dense::OutputPartials wo_partials;
    __shared__ dense::Partials partials;
    const auto& f = a.front;
    const auto& p = a.project;
    const int b = blockIdx.x;
    if (b < DraftRows)
        quantize_row<Hidden>(f.input + b * Hidden, f.input_scratch + b * Hidden, f.input_scale_scratch + b, true);
    grid.sync();
    front::project_a<Blocks, DraftRows>(f, true);
    grid.sync();
    front::latent<true>(f);
    grid.sync();
    front::query_tiles<DraftRows>(f, dense::wave_index(), false);
    grid.sync();
    sparse::split(a.read);
    grid.sync();
    sparse::combine<32>(a.read, [&](int h, int col, auto values) {
        dense::inverse_rope(p, h, col, values, p.rotated + h * sparse::Dim + col);
    });
    grid.sync();
    dense::grouped_bf16<false>(p.rotated, p.weight_a, p.latent, DraftRows, wo_partials);
    grid.sync();
    if (b < DraftRows)
        quantize_row<dense::Latent>(p.latent + b * dense::Latent, p.quantized + b * dense::Latent, p.scale + b, true);
    grid.sync();
    dense::int8_project<dense::Latent, Hidden, 2>(p.weight_b, p.quantized, p.scale, p.output, DraftRows, partials);
}

struct DraftFFN {
    ep::Args exchange;
    expert::Args routed;
    dense::SharedArgs shared;
    const float* activation;
    int8_t* input_q;
    float* input_scale;
};

__global__ __launch_bounds__(Threads) void dsv41_dspark_ffn(DraftFFN a) {
    const auto grid = cooperative_groups::this_grid();
    __shared__ dense::Partials partials;
    __shared__ dense::OutputPartials wo_partials;
    const auto& ex = a.exchange;
    const int block = blockIdx.x;
    ep::start_epoch(ex);
    grid.sync();
    if (ex.source == ex.rank && ep::acquire(&ex.local->stopped)) return;

    if (block < ex.tokens) {
        if (threadIdx.x < DraftExperts) {
            const int i = block * DraftExperts + threadIdx.x;
            const auto bits = static_cast<const uint16_t*>(ex.router)[i];
            ex.scores[i] = a.activation[bits];
        }
        __syncthreads();
    }
    ep::select<DraftExperts, DraftTopK>(ex, block);
    ep::dispatch_input(ex, block - Rows);
    const int t = block - Rows - DraftRows;
    if (t >= 0 && t < ex.tokens)
        quantize_row<Hidden>(ex.input + t * Hidden, a.input_q + t * Hidden, a.input_scale + t, true);
    grid.sync();
    // Publish the routes concurrently with the 72 shared gate CTAs.
    ep::publish_and_wait(ex, &ep::Mailbox::dispatch, 15);
    if (ex.tokens)
        dense::int8_project<Hidden, Inter, 1, true>(
            a.shared.gate_up, a.input_q, a.input_scale, a.shared.activated, ex.tokens, partials);
    grid.sync();
    if (ep::acquire(&ex.local->stopped)) return;
    run_experts<true>(a, partials, wo_partials, [&](int, bool) { grid.sync(); return true; });
}

const bf16* bf(const at::Tensor& t) { return static_cast<const bf16*>(t.data_ptr()); }
bf16* bf_out(const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); }

sparse::Cache prepare_cache(const at::Tensor& q, at::TensorList inputs, int page_size, int bytes) {
    if (inputs.empty()) return {};
    TORCH_CHECK(inputs.size() == 3 && (bytes == 584 || bytes == 528 || bytes == 288)
                && page_size > 0, "Invalid K2 sparse KV format");
    const auto &cache = inputs[0], &indices = inputs[1], &lengths = inputs[2];
    TORCH_CHECK(cache.dim() == 2 && indices.dim() == 2 && indices.stride(1) == 1
                && indices.size(0) >= q.size(0) && lengths.numel() >= q.size(0)
                && indices.device() == q.device() && indices.scalar_type() == at::kInt,
                "Invalid K2 sparse indices");
    TORCH_CHECK(cache.device() == q.device() && cache.element_size() == 1 && cache.is_contiguous(),
                "K2 sparse cache requires contiguous one-byte storage");
    dense::check(q, lengths, at::kInt, {lengths.numel()});
    TORCH_CHECK(cache.size(1) >= int64_t(page_size) * bytes, "K2 sparse cache page is too short");
    return {static_cast<const uint8_t*>(cache.data_ptr()), indices.data_ptr<int>(), lengths.data_ptr<int>(), cache.stride(0),
            indices.stride(0), page_size, int(cache.size(0)), int(indices.size(1)), bytes};
}

void check_experts(const at::Tensor& x, at::TensorList w, int local, bool shared_expert_tp8 = false,
                   bool routed_expert_tp8 = false) {
    TORCH_CHECK(w.size() == 8, "Expected routed and shared expert weights");
    if (!routed_expert_tp8) {
        dense::check(x, w[0], at::kChar, {local, 2 * Inter, Hidden / 2});
        dense::check(x, w[1], at::kFloat, {local, 2 * Inter, 1});
        dense::check(x, w[2], at::kChar, {local, Hidden, Inter / 2});
        dense::check(x, w[3], at::kFloat, {local, Hidden, 1});
    }
    if (shared_expert_tp8 || routed_expert_tp8) {
        dense::check(x, w[4], at::kChar, {2 * SharedInter / dense::Tile, Hidden / 64, dense::Tile * 64});
        dense::check(x, w[5], at::kFloat, {2 * SharedInter});
        dense::check(x, w[6], at::kChar, {SharedHidden / dense::Tile, Inter / 64, dense::Tile * 64});
        dense::check(x, w[7], at::kFloat, {SharedHidden});
    } else {
        dense::check(x, w[4], at::kChar, {2 * Inter, Hidden});
        dense::check(x, w[5], at::kFloat, {2 * Inter});
        dense::check(x, w[6], at::kChar, {Hidden, Inter});
        dense::check(x, w[7], at::kFloat, {Hidden});
    }
}

expert::Args routed_args(at::TensorList w, Scratch* s, ep::Mailbox* mailbox) {
    return {s->dispatched, s->dispatched_scale, s->counts,
            {w[0].data_ptr(), w[1].data_ptr()}, {w[2].data_ptr(), w[3].data_ptr()},
            ep::Capacity, &s->active_count, &s->tile_count, s->active_rows, s->tile_rows,
            s->activated, s->activated_scale, s->activated_q, &mailbox->output[0][0], s->return_rows};
}

dense::SharedArgs shared_args(at::TensorList w, Scratch* s, const bf16* input, int m) {
    return {input, s->latent_q, s->latent_scale,
            {w[4].data_ptr(), w[5].data_ptr()}, {w[6].data_ptr(), w[7].data_ptr()},
            s->shared_activated, s->shared, s->shared_activated_q, s->shared_activated_scale, m};
}

template <typename A>
void launch(const at::Tensor& input, void (*kernel)(A), A& args) {
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(input.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(input.get_device()).stream();
    void* params[] = {&args};
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), params, stream));
}

void launch_draft_commit(const at::Tensor& x, const at::Tensor& slots, const at::Tensor& positions,
                         at::TensorList w, at::TensorList caches, const at::Tensor& scratch) {
    dense::check(x, x, at::kBFloat16, {Rows, Hidden});
    dense::check(x, slots, at::kInt, {Rows});
    dense::check(x, positions, at::kLong, {Rows});
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    TORCH_CHECK(w.size() == 12 && caches.size() == 3, "Expected all three DSpark KV projections");
    DraftCommit a{bf(x), static_cast<Scratch*>(scratch.data_ptr())};
    for (int i = 0; i < 3; ++i) {
        const int j = i * 4;
        dense::check(x, w[j], at::kChar, {512, Hidden});
        dense::check(x, w[j + 1], at::kFloat, {512});
        dense::check(x, w[j + 2], at::kBFloat16, {512});
        dense::check(x, w[j + 3], at::kFloat, {w[j + 3].size(0), 64});
        const auto& c = caches[i];
        TORCH_CHECK(c.device() == x.device() && c.is_contiguous() && c.dim() == 2 &&
                    c.size(1) >= 584 * 256 && c.element_size() == 1, "Invalid DSpark SWA page");
        a.kv[i] = {w[j].data_ptr(), w[j + 1].data_ptr()};
        a.norm[i] = bf(w[j + 2]);
        a.store[i] = {positions.data_ptr(), w[j + 3].data_ptr<float>(), slots.data_ptr<int>(),
                      static_cast<uint8_t*>(c.data_ptr()), c.stride(0), int(c.size(0)), 256,
                      int(w[j + 3].size(0)), true};
    }
    launch(x, dsv41_dspark_commit, a);
}

void launch_draft_attention(const at::Tensor& x, const at::Tensor& positions, at::TensorList w,
                            const at::Tensor& slots, at::TensorList swa, int64_t page, double scale,
                            const at::Tensor& y, const at::Tensor& scratch) {
    constexpr auto B = at::kBFloat16, F = at::kFloat;
    constexpr int M = DraftRows, Q = front::QRank, D = sparse::Dim, N = sparse::Heads * D;
    TORCH_CHECK(x.is_cuda() && w.size() == 13 && swa.size() == 3 && page == 256 && w[8].dim() == 2,
                "Invalid gfx936 DSpark attention operands");
    auto check = [&](const at::Tensor& t, at::ScalarType dt, at::IntArrayRef shape) {
        dense::check(x, t, dt, shape);
    };
    check(x, B, {M, Hidden});
    check(y, B, {M, Hidden});
    check(positions, at::kLong, {M});
    check(slots, at::kInt, {M});
    check(w[0], at::kChar, {Q, Hidden});
    check(w[1], F, {Q});
    check(w[2], at::kChar, {D, Hidden});
    check(w[3], F, {D});
    check(w[4], at::kChar, {N, Q});
    check(w[5], F, {N});
    check(w[6], B, {Q});
    check(w[7], B, {D});
    check(w[8], F, {w[8].size(0), RopeDim});
    check(w[9], F, {sparse::Heads});
    check(w[10], B, {dense::Groups, dense::Rank, dense::GroupDim});
    check(w[11], at::kChar, {Hidden, dense::Latent});
    check(w[12], F, {Hidden});
    check(scratch, at::kByte, {sizeof(Scratch)});
    const auto cache = prepare_cache(x, swa, int(page), 584);
    const int splits = (cache.width + sparse::Keys - 1) / sparse::Keys;
    TORCH_CHECK(splits > 0 && splits <= sparse::MaxSplits, "Invalid DSpark SWA width");
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    auto& f = s->draft;
    const auto projection = [&](int i) { return Projection{w[i].data_ptr(), w[i + 1].data_ptr()}; };
    DraftAttention a{
        {bf(x), projection(0), projection(2), projection(4), bf(w[6]), bf(w[7]),
         f.q, nullptr, f.qr, f.raw, f.input, f.scale, f.input, f.quant, f.scale, f.qr_scale,
         M, N, true, true, true, nullptr,
         {positions.data_ptr(), w[8].data_ptr<float>(), slots.data_ptr<int>(), swa[0].data_ptr<uint8_t>(),
          cache.page_stride, cache.page_count, cache.page_size, int(w[8].size(0)), true}},
        {f.q, w[9].data_ptr<float>(), cache, {}, float(scale), s->mla_lse, s->mla_value, s->mla, M, splits},
        {bf(w[10]), projection(11), positions.data_ptr(), w[8].data_ptr<float>(), M, int(w[8].size(0)),
         true, s->rotated, s->latent, bf_out(y), s->latent_q, s->latent_scale},
    };
    launch(x, dsv41_dspark_attention, a);
}

void launch_draft_ffn(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& bias,
                      const at::Tensor& activation, at::TensorList w,
                      const at::Tensor& peers, const at::Tensor& local, const at::Tensor& scratch,
                      int64_t rank, int64_t source, int64_t timeout, double scale, const at::Tensor& y) {
    TORCH_CHECK(x.is_cuda() && rank >= 0 && rank < ep::Ranks && source >= 0 && source < ep::Ranks && timeout > 0,
                "Invalid gfx936 DSpark EP operands");
    const int m = rank == source ? DraftRows : 0;
    dense::check(x, x, at::kBFloat16, {m, Hidden});
    dense::check(x, y, at::kBFloat16, {m, Hidden});
    dense::check(x, gate, at::kBFloat16, {DraftExperts, Hidden});
    dense::check(x, bias, at::kFloat, {DraftExperts});
    dense::check(x, activation, at::kFloat, {65536});
    check_experts(x, w, DraftLocal);
    dense::check(x, peers, at::kLong, {ep::Ranks});
    dense::check(x, local, at::kByte, {sizeof(ep::Mailbox)});
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    auto* box = reinterpret_cast<ep::Mailbox*>(local.data_ptr());
    const auto scores = m ? at::mm(x, gate.t()) : at::Tensor();
    DraftFFN a{
        {peers.data_ptr<int64_t>(), box, m ? bf(scores) : nullptr, bias.data_ptr<float>(), nullptr, nullptr, nullptr,
         bf(x), bf_out(y), s->dispatched, s->dispatched_scale, s->scores, s->routes, s->counts,
         s->return_rows, int(rank), int(source), m, 0, false, false, false, false, false, float(scale), uint64_t(timeout)},
        routed_args(w, s, box), shared_args(w, s, bf(x), m),
        activation.data_ptr<float>(), s->latent_q, s->latent_scale,
    };
    launch(x, dsv41_dspark_ffn, a);
}

void launch_k2(
    const at::Tensor& q, const at::Tensor& positions, const at::Tensor& freqs, const at::Tensor& sink,
    at::TensorList swa, at::TensorList extra, int64_t swa_page, int64_t extra_page, int64_t extra_bytes,
    double softmax_scale, at::TensorList weights, at::TensorList hc_in, at::TensorList hc_out,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& hash,
    const at::Tensor& ids, const std::optional<at::Tensor>& valid_count, const at::Tensor& peer_addrs,
    const at::Tensor& local, const at::Tensor& scratch, int64_t rank, int64_t timeout,
    double routed_scale, bool scale_in_topk, double hc_eps, double mix_eps, double norm_eps,
    int64_t iters, bool materialize_post, const std::optional<at::Tensor>& timeline,
    const std::optional<at::Tensor>& hashes, at::IntArrayRef shard, int64_t source, int64_t source_rows,
    const std::optional<at::Tensor>& counter, bool shared_expert_tp8, bool qkv_tp8, bool peer_k1,
    const std::optional<at::Tensor>& peer_timeline, const std::optional<at::Tensor>& kv_peers,
    int64_t kv_layer, bool refresh_kv, bool routed_expert_tp8,
    const std::optional<at::Tensor>& tp_w1, const std::optional<at::Tensor>& tp_s1,
    const std::optional<at::Tensor>& tp_w3, const std::optional<at::Tensor>& tp_s3,
    const std::optional<at::Tensor>& tp_w2, const std::optional<at::Tensor>& tp_s2) {
    TORCH_CHECK(!peer_k1 || (qkv_tp8 && rank != source), "Peer K1 requires a peer in the wq_a/wkv TP8 grid");
    TORCH_CHECK(!peer_timeline || peer_k1, "Peer K1 timeline requires a peer K1 launch");
    const bool index_tp8 = qkv_tp8 && rank != source && kv_peers && refresh_kv;
    const bool post_tp8 = qkv_tp8 && rank != source && kv_peers && source_rows == Rows;
    at::TensorList qkv;
    if (qkv_tp8) {
        TORCH_CHECK(counter && source >= 0 && weights.size() >= 22,
                    "wq_a/wkv TP8 requires a single-source BS1 local grid");
        const size_t count = (index_tp8 ? 6 : 4) + post_tp8;
        qkv = weights.slice(weights.size() - count);
        weights = weights.slice(0, weights.size() - count);
    }
    const bool engram_wkv_tp8 = weights.size() == 20;
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(0) >= 0 && q.size(0) <= Rows &&
                (weights.size() == 16 || ((weights.size() == 18 || engram_wkv_tp8) && source >= 0)) &&
                hc_in.size() == 4 && hc_out.size() == 6 &&
                rank >= 0 && rank < ep::Ranks && iters > 0, "Invalid gfx936 K2 operands");
    const int m = q.size(0);
    TORCH_CHECK(source == -1 || (source >= 0 && source < ep::Ranks &&
                (source_rows == 1 || source_rows == Rows) && m == (rank == source ? source_rows : 0)),
                "Single-source K2 expects one or six rows on the source and zero on every peer");
    TORCH_CHECK(!engram_wkv_tp8 || (counter && source >= 0 && hashes),
                "Engram WKV TP8 requires a BS1 local grid with a next-layer Engram lookup");
    TORCH_CHECK(!shared_expert_tp8 || (counter && source >= 0 && weights.size() >= 18),
                "Shared expert TP8 requires a single-source BS1 local grid");
    TORCH_CHECK(!routed_expert_tp8 || (!shared_expert_tp8 && source >= 0 && tp_w1 && tp_s1 && tp_w3 && tp_s3 && tp_w2 && tp_s2),
                "Routed expert TP8 requires a single-source grid and six channelwise tensors");
    auto check = [&](const at::Tensor& t, at::ScalarType dt, at::IntArrayRef shape) {
        dense::check(q, t, dt, shape);
    };
    if (peer_timeline) check(*peer_timeline, at::kLong, {Blocks, 1 + 2 * PeerK1Stages});
    Projection wqa{}, wkv{}, index_wq{};
    if (post_tp8) check(qkv.back(), at::kFloat, {hc::Mix, hc::Copies * Hidden});
    if (index_tp8) {
        check(qkv[4], at::kChar, {tp_attention::IndexWidth, front::QRank});
        check(qkv[5], at::kFloat, {tp_attention::IndexWidth});
        index_wq = {qkv[4].data_ptr(), qkv[5].data_ptr()};
    }
    if (qkv_tp8) {
        check(qkv[0], at::kChar, {front::QRank, Hidden});
        check(qkv[1], at::kFloat, {front::QRank});
        check(qkv[2], at::kChar, {front::HeadDim, Hidden});
        check(qkv[3], at::kFloat, {front::HeadDim});
        wqa = {qkv[0].data_ptr(), qkv[1].data_ptr()};
        wkv = {qkv[2].data_ptr(), qkv[3].data_ptr()};
    }
    check(q, at::kBFloat16, {m, sparse::Heads, sparse::Dim});
    check(sink, at::kFloat, {sparse::Heads});
    TORCH_CHECK(positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong,
                "K2 positions must be integer");
    check(positions, positions.scalar_type(), {m});
    TORCH_CHECK(freqs.dim() == 2, "Invalid K2 RoPE table");
    check(freqs, at::kFloat, {freqs.size(0), dense::Rope});
    if (source >= 0 && source_rows == 1)
        check(weights[0], at::kBFloat16, {dense::Rank / dense::Tile, dense::GroupDim / 32, 4, dense::Tile, 2, 4});
    else if (routed_expert_tp8 && kv_peers)
        check(weights[0], at::kBFloat16, {dense::Rank / dense::Tile, dense::GroupDim / 32, 4, dense::Tile, 8});
    else check(weights[0], at::kBFloat16, {dense::Groups, dense::Rank, dense::GroupDim});
    check(weights[1], at::kChar, {Hidden, dense::Latent});
    check(weights[2], at::kFloat, {Hidden});
    check(weights[3], at::kFloat, {hc::Mix, hc::Copies * Hidden});
    check(weights[4], at::kFloat, {3});
    check(weights[5], at::kFloat, {hc::Mix});
    check(weights[6], at::kBFloat16, {Hidden});
    TORCH_CHECK(weights[7].scalar_type() == at::kBFloat16 || weights[7].scalar_type() == at::kFloat,
                "Invalid K2 router dtype");
    if (routed_expert_tp8 && weights[7].scalar_type() == at::kBFloat16)
        check(weights[7], at::kBFloat16, {routed_tp8::RouterBlocks, Hidden / 32, 4, routed_tp8::RouterColumns, 8});
    else check(weights[7], weights[7].scalar_type(), {routed_expert_tp8 ? expert::LocalExperts : ep::Experts, Hidden});
    Projection wqb{};
    if (weights.size() >= 18) {
        check(weights[16], at::kChar, {sparse::Heads * sparse::Dim, front::QRank});
        check(weights[17], at::kFloat, {sparse::Heads * sparse::Dim});
        wqb = {weights[16].data_ptr(), weights[17].data_ptr()};
    }
    Projection engram_wkv{};
    if (engram_wkv_tp8) {
        check(weights[18], at::kChar, {engram::Output, engram::Input});
        check(weights[19], at::kFloat, {engram::Output});
        engram_wkv = {weights[18].data_ptr(), weights[19].data_ptr()};
    }
    const auto experts = weights.slice(8, 8);
    check_experts(q, experts, expert::LocalExperts, shared_expert_tp8, routed_expert_tp8);
    check(hc_in[0], at::kBFloat16, {m, hc::Copies, Hidden});
    check(hc_in[1], at::kFloat, {m, hc::Copies});
    check(hc_in[2], at::kFloat, {m, hc::Copies});
    check(hc_in[3], at::kFloat, {m, hc::Copies, hc::Copies});
    check(hc_out[0], at::kBFloat16, {m, Hidden});
    check(hc_out[1], at::kBFloat16, {m, hc::Copies, Hidden});
    check(hc_out[2], at::kFloat, {m, hc::Copies});
    check(hc_out[3], at::kFloat, {m, hc::Copies});
    check(hc_out[4], at::kFloat, {m, hc::Copies, hc::Copies});
    check(hc_out[5], at::kBFloat16, {m, hc::Copies, Hidden});
    TORCH_CHECK(bool(bias) != bool(hash), "K2 requires a router bias or a token-to-expert lookup");
    if (bias) {
        TORCH_CHECK(bias->scalar_type() == at::kBFloat16 || bias->scalar_type() == at::kFloat,
                    "Invalid K2 router bias dtype");
        check(*bias, bias->scalar_type(), {ep::Experts});
    }
    if (hash) {
        TORCH_CHECK(hash->dim() == 2, "Invalid K2 token-to-expert lookup");
        check(*hash, at::kInt, {hash->size(0), ep::TopK});
    }
    TORCH_CHECK(ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong, "Invalid K2 token IDs");
    check(ids, ids.scalar_type(), {m});
    if (valid_count) {
        TORCH_CHECK(valid_count->numel() == 1 &&
                    (valid_count->scalar_type() == at::kInt || valid_count->scalar_type() == at::kLong),
                    "Invalid K2 valid row counter");
        check(*valid_count, valid_count->scalar_type(), valid_count->sizes());
    }
    check(peer_addrs, at::kLong, {ep::Ranks});
    check(local, at::kByte, {sizeof(ep::Mailbox)});
    check(scratch, at::kByte, {sizeof(Scratch)});
    if (timeline) check(*timeline, at::kLong, {Blocks, 1 + 2 * Stages});

    engram::Shard next{};
    if (hashes) {
        TORCH_CHECK(shard.size() == 4 && shard[0] && shard[1] && shard[2] >= 0 && shard[3] > 0 &&
                    shard[2] + shard[3] <= INT32_MAX && hashes->device() == q.device() &&
                    hashes->dim() == 2 && hashes->size(0) == m && hashes->size(1) == engram::Hashes &&
                    hashes->stride(1) == 1 && hashes->stride(0) <= INT32_MAX, "Invalid K2 Engram lookup");
        next = {hashes->data_ptr<int64_t>(), reinterpret_cast<const uint8_t*>(shard[0]),
                reinterpret_cast<const uint8_t*>(shard[1]), int(shard[2]), int(shard[3]), int(hashes->stride(0))};
    }
    auto sw = prepare_cache(q, swa, swa_page, 584);
    auto ex = prepare_cache(q, extra, extra_page, extra_bytes);
    if (kv_peers) {
        check(*kv_peers, at::kLong, {ep::Ranks});
        TORCH_CHECK(source >= 0 && wqb.weight && (routed_expert_tp8 || (qkv_tp8 && (rank == source || peer_k1))) &&
                    kv_layer >= 0 && kv_layer < tp_attention::Layers, "Invalid local MLA source or layer");
        TORCH_CHECK(!m || (sw.width == tp_attention::Window && sw.page_stride % 16 == 0 && (!refresh_kv || ex.width) &&
                    (!ex.width || (ex.width == tp_attention::Selected && ex.bytes == 584 && ex.page_stride % 16 == 0))),
                    "Local MLA requires V4 SWA and compressed KV pages");
    }
    int splits = (sw.width + sparse::Keys - 1) / sparse::Keys + (ex.width + sparse::Keys - 1) / sparse::Keys;
    TORCH_CHECK(splits <= sparse::MaxSplits && (!m || sw.width > 0), "Unsupported K2 sparse width");
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    auto* mailbox = reinterpret_cast<ep::Mailbox*>(local.data_ptr());
    routed_tp8::Weights tp_experts{};
    if (routed_expert_tp8) {
        check(*tp_w1, at::kInt, {routed_tp8::Experts, routed_tp8::Shard, Hidden / 8});
        check(*tp_s1, at::kBFloat16, {routed_tp8::Experts, routed_tp8::Shard});
        check(*tp_w3, at::kInt, {routed_tp8::Experts, routed_tp8::Shard, Hidden / 8});
        check(*tp_s3, at::kBFloat16, {routed_tp8::Experts, routed_tp8::Shard});
        check(*tp_w2, at::kInt, {routed_tp8::Experts, routed_tp8::LocalHidden, Inter / 8});
        check(*tp_s2, at::kBFloat16, {routed_tp8::Experts, routed_tp8::LocalHidden});
        tp_experts = {tp_w1->data_ptr(), tp_s1->data_ptr(), tp_w3->data_ptr(), tp_s3->data_ptr(),
                      tp_w2->data_ptr(), tp_s2->data_ptr()};
    }
    Args a{
        {bf(q), sink.data_ptr<float>(), sw, ex, float(softmax_scale), s->mla_lse,
         kv_peers ? s->tp.split_values : s->mla_value, s->mla, m, splits},
        {bf(weights[0]), {weights[1].data_ptr(), weights[2].data_ptr()},
         positions.data_ptr(), freqs.data_ptr<float>(), m, int(freqs.size(0)),
         positions.scalar_type() == at::kLong, s->rotated, s->latent, s->attn, s->latent_q, s->latent_scale},
        {s->attn, bf(hc_in[0]), bf(weights[6]), hc_in[1].data_ptr<float>(),
         hc_in[2].data_ptr<float>(), hc_in[3].data_ptr<float>(), weights[3].data_ptr<float>(),
         weights[4].data_ptr<float>(), weights[5].data_ptr<float>(), s->hc_stats, hc_out[2].data_ptr<float>(),
         hc_out[3].data_ptr<float>(), hc_out[4].data_ptr<float>(), bf_out(hc_out[1]), bf_out(hc_out[5]),
         s->mix, s->ffn, float(mix_eps), float(hc_eps), float(norm_eps), m, int(iters)},
        {peer_addrs.data_ptr<int64_t>(), mailbox, weights[7].data_ptr(), bias ? bias->data_ptr() : nullptr, ids.data_ptr(),
         valid_count ? valid_count->data_ptr() : nullptr, hash ? hash->data_ptr<int>() : nullptr,
         s->ffn, bf_out(hc_out[0]), s->dispatched, s->dispatched_scale,
         routed_expert_tp8 ? mailbox->tp.scores : s->scores, s->routes, s->counts,
         s->return_rows, int(rank), int(source), m, hash ? int(hash->size(0)) : 0, weights[7].scalar_type() == at::kFloat,
         bias && bias->scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
         valid_count && valid_count->scalar_type() == at::kLong, scale_in_topk, float(routed_scale), uint64_t(timeout)},
        routed_args(experts, s, mailbox), shared_args(experts, s, s->ffn, m),
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        materialize_post, int(source_rows), next, wqb, engram_wkv, wqa, wkv, index_wq,
        post_tp8 ? qkv.back().data_ptr<float>() : nullptr, peer_k1,
        tp_experts,
        {kv_peers ? kv_peers->data_ptr<int64_t>() : nullptr, &s->tp, int(kv_layer), refresh_kv},
        s->ffn_gathered,
        s->ffn_norm,
    };
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(q.get_device()).stream();
    auto graph = engram_wkv_tp8
        ? (timeline ? dsv41_k2_graph<true, true> : dsv41_k2_graph<false, true>)
        : (timeline ? dsv41_k2_graph<true> : dsv41_k2_graph<false>);
    if (shared_expert_tp8)
        graph = engram_wkv_tp8 ? (timeline ? dsv41_k2_graph<true, true, true> : dsv41_k2_graph<false, true, true>)
                              : (timeline ? dsv41_k2_graph<true, false, true> : dsv41_k2_graph<false, false, true>);
    if (peer_k1) {
        Args front = a;
        front.timeline = peer_timeline ? peer_timeline->data_ptr<int64_t>() : nullptr;
        auto peer = source_rows == 1
            ? (peer_timeline ? dsv41_k1_peer_graph<true, 1> : dsv41_k1_peer_graph<false, 1>)
            : (peer_timeline ? dsv41_k1_peer_graph<true, Rows> : dsv41_k1_peer_graph<false, Rows>);
        ep::launch_target<Args>(nullptr, peer, front, stream, counter);
    }
    auto eager = timeline ? dsv41_k2<true> : dsv41_k2<false>;
    if (routed_expert_tp8) {
        auto routed = [&](auto local_heads) {
            constexpr bool heads = decltype(local_heads)::value;
            eager = timeline ? dsv41_k2<true, true, heads> : dsv41_k2<false, true, heads>;
            graph = engram_wkv_tp8
                ? (timeline ? dsv41_k2_graph<true, true, false, true, heads>
                            : dsv41_k2_graph<false, true, false, true, heads>)
                : (timeline ? dsv41_k2_graph<true, false, false, true, heads>
                            : dsv41_k2_graph<false, false, false, true, heads>);
        };
        if (kv_peers) routed(std::true_type{});
        else routed(std::false_type{});
    }
    ep::launch_target(eager, source >= 0 ? graph : nullptr, a, stream, counter);
}

std::tuple<int64_t, int64_t, int64_t> sizes() {
    return {sizeof(ep::Mailbox), sizeof(Scratch), wall_clock_khz()};
}

int64_t tp_cache_bytes() { return sizeof(tp_attention::Cache); }

std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t> shadow_offsets() {
    return {offsetof(Scratch, mla), offsetof(Scratch, attn), offsetof(Scratch, ffn), offsetof(Scratch, shared),
            offsetof(Scratch, routes), offsetof(ep::Mailbox, ids)};
}

// All eight local schedulers publish their CPU records before entering.
// A rank cannot lap a slow reader because reuse requires another full round.
void schedule_barrier(const at::Tensor& arrivals, int64_t timeout_ms) {
    static_assert(ep::Ranks == 8);
    TORCH_CHECK(arrivals.device().is_cpu() && arrivals.numel() == 1 && timeout_ms > 0,
                "Invalid gfx936 CPU scheduling barrier");
    auto* word = reinterpret_cast<uint32_t*>(arrivals.data_ptr<int32_t>());
    const uint32_t turn = __atomic_fetch_add(word, 1u, __ATOMIC_ACQ_REL);
    if (turn % ep::Ranks == ep::Ranks - 1) {
        TORCH_CHECK(syscall(SYS_futex, word, FUTEX_WAKE, ep::Ranks - 1, nullptr, nullptr, 0) >= 0,
                    "Failed to wake gfx936 schedulers, errno ", errno);
        return;
    }
    timespec until;
    TORCH_CHECK(clock_gettime(CLOCK_MONOTONIC, &until) == 0, "Failed to read scheduling clock");
    until.tv_nsec += (timeout_ms % 1000) * 1000000;
    until.tv_sec += timeout_ms / 1000 + until.tv_nsec / 1000000000;
    until.tv_nsec %= 1000000000;
    // FUTEX_WAIT_BITSET uses an absolute deadline, including across signals.
    for (;;) {
        const uint32_t seen = __atomic_load_n(word, __ATOMIC_ACQUIRE);
        if (seen / ep::Ranks != turn / ep::Ranks) return;
        if (syscall(SYS_futex, word, FUTEX_WAIT_BITSET, seen, &until, nullptr, FUTEX_BITSET_MATCH_ANY) < 0) {
            const int error = errno;
            TORCH_CHECK(error != ETIMEDOUT, "gfx936 CPU scheduling barrier timed out");
            TORCH_CHECK(error == EINTR || error == EAGAIN, "gfx936 scheduling wait failed, errno ", error);
        }
    }
}

}  // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("schedule_barrier(Tensor(a!) arrivals, int timeout_ms) -> ()");
    m.impl("schedule_barrier", at::kCPU, &schedule_barrier);
    m.def("query_offset() -> int", []() -> int64_t { return offsetof(ep::Mailbox, queries); });
    m.def("raw_qkv_offset() -> int", []() -> int64_t { return offsetof(ep::Mailbox, qkv.raw); });
    m.def("fault_offset() -> int", []() -> int64_t { return offsetof(ep::Mailbox, fault); });
    m.def("engram_offset() -> int", []() -> int64_t {
        return offsetof(ep::Mailbox, engram) + offsetof(engram::Exchange, values);
    });
    m.def("sizes() -> (int, int, int)", &sizes);
    m.def("draft_sample(Tensor base, Tensor anchor, Tensor embedding, Tensor weight, Tensor top_k, "
          "Tensor temperature) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("draft_sample", at::kCUDA, &dsv41_gfx936::markov::sample);
    m.def("verify_greedy(Tensor scores, Tensor ids, Tensor draft, Tensor prefix, Tensor? simulated=None) -> "
          "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("verify_greedy", at::kCUDA, &dsv41_gfx936::markov::verify);
    m.def("draft_mix(Tensor x, Tensor branch, Tensor fn, Tensor scale, Tensor base, float rms_eps, float hc_eps, "
          "int iters, Tensor(a!) scratch, Tensor? norm, float norm_eps) -> (Tensor, Tensor)");
    m.impl("draft_mix", at::kCUDA, &draft_mix);
    m.def("draft_commit(Tensor x, Tensor slots, Tensor positions, Tensor[] weights, Tensor(a!)[] caches, "
          "Tensor(b!) scratch) -> ()");
    m.impl("draft_commit", at::kCUDA, &launch_draft_commit);
    m.def("shadow_offsets() -> (int, int, int, int, int, int)", &shadow_offsets);
    m.def("draft_attention(Tensor x, Tensor positions, Tensor[] weights, Tensor slots, Tensor(a!)[] swa, "
          "int page, float scale, Tensor(b!) y, Tensor(c!) scratch) -> ()");
    m.impl("draft_attention", at::kCUDA, &launch_draft_attention);
    m.def("draft_ffn(Tensor x, Tensor gate, Tensor bias, Tensor activation, Tensor[] experts, Tensor peers, "
          "Tensor(a!) local, Tensor(b!) scratch, int rank, int source, int timeout, float scale, "
          "Tensor(c!) y) -> ()");
    m.impl("draft_ffn", at::kCUDA, &launch_draft_ffn);
    m.def("tp_cache_bytes() -> int", &tp_cache_bytes);
    m.def("launch(Tensor q, Tensor positions, Tensor freqs, Tensor sink, Tensor[] swa, Tensor[] extra, "
          "int swa_page, int extra_page, int extra_bytes, float softmax_scale, Tensor[] weights, "
          "Tensor[] hc_in, Tensor(a!)[] hc_out, Tensor? bias, Tensor? hash, Tensor ids, "
          "Tensor? valid_count, Tensor peer_addrs, Tensor(b!) local, Tensor(c!) scratch, int rank, "
          "int timeout, float routed_scale, bool scale_in_topk, float hc_eps, float mix_eps, "
          "float norm_eps, int iters, bool materialize_post, Tensor(d!)? timeline, "
          "Tensor? hashes=None, int[] shard=[], int source=-1, int source_rows=6, Tensor(e!)? counter=None, "
          "bool shared_expert_tp8=False, bool qkv_tp8=False, bool peer_k1=False, "
          "Tensor(f!)? peer_timeline=None, Tensor? kv_peers=None, int kv_layer=-1, bool refresh_kv=False, "
          "bool routed_expert_tp8=False, Tensor? tp_w1=None, Tensor? tp_s1=None, "
          "Tensor? tp_w3=None, Tensor? tp_s3=None, Tensor? tp_w2=None, Tensor? tp_s2=None) -> ()");
    m.impl("launch", at::kCUDA, &launch_k2);
}
