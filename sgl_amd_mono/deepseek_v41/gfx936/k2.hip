// SPDX-License-Identifier: Apache-2.0
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_cooperative_groups.h>
#include <torch/library.h>
#include <algorithm>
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
#include "k3_profile.h"
#include "sparse_attention.h"
#include "tp_attention.h"
#include "tp_post.h"
#include "routed_tp8.h"
#include "prefill_tp8.h"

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
namespace kp = k3_profile;
constexpr int DraftRows = kp::Steps, DraftLocal = 16, DraftTopK = 3, DraftExperts = ep::Ranks * DraftLocal;
constexpr int DraftStages = kp::Layers, DraftRouterSplits = Blocks / (DraftExperts / dense::Tile);
constexpr int DraftWindow = 128, DraftPage = ep::DraftCache::Page;
static_assert(DraftWindow + DraftRows <= ep::DraftCache::Width && ep::DraftCache::Width <= DraftPage);
constexpr int DraftVocab = markov::Vocab / ep::Ranks;
static_assert(DraftRows == markov::Steps && DraftVocab * ep::Ranks == markov::Vocab);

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
    // K3 uses a private page for the speculative block. Only accepted
    // target rows may be written to scheduler-owned pages.
    struct {
        bf16 residual[2][DraftRows * hc::Copies * Hidden], input[2][DraftRows * Hidden];
        bf16 branch[DraftRows * Hidden];
        float router[DraftRouterSplits][DraftRows * DraftExperts];
        int slots[Rows], block[DraftRows], prefix[DraftWindow], lengths[DraftRows];
        int64_t positions[DraftRows];
        ep::DraftCache cache;
    } k3;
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
        if constexpr (SharedTp) {
            // Run the 18 shared gate CTAs alongside the 16 expert receivers.
            static_assert(expert::LocalExperts + SharedGateEnd <= Blocks);
            dense::int8_project<Hidden, SharedInter, 1, true, expert::LocalExperts, 4, true, Inter>(
                a.shared.gate_up, ex.local->shared.input, ex.local->shared.scale,
                owner->shared.activated + ex.rank * SharedInter, DraftRows, partials);
            __threadfence_system();
        } else if (tokens) dense::shared_activate(a.shared, block);
        if (!boundary(16, block < expert::LocalExperts + (SharedTp ? SharedGateEnd : 0))) return false;
        if constexpr (SharedTp) {
            if (block == Blocks - 1 && !threadIdx.x)
                ep::publish(&ex.local->shared_ready, ep::acquire(&ex.local->epoch));
        }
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
    if (!boundary(17, block == 0 || (!SharedTp && tokens > 0) ||
                      (Draft && SharedTp && block == Blocks - 1))) return false;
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
    else if constexpr (Draft && SharedTp) expert::gate_up<Blocks - DraftRows>(a.routed, tiles);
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
            if constexpr (Draft) down(std::integral_constant<int, DraftRows * ep::TopK>{});
            else if (shared_rows == 1) down(std::integral_constant<int, ep::TopK>{});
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
    auto* shared_output = SharedTp ? owner->shared.output : a.shared.output;
    if constexpr (Draft) ep::combine<false, false, DraftLocal>(ex, shared_output, hc::Args{}, false);
    else {
        auto* next = source && a.next_post()
            ? tp_attention::cache(a.next_post(), block / tp_post::Slices)->post.input : nullptr;
        ep::combine(ex, shared_output, a.mhc, a.materialize_post, next);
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

    // Keep the routing table in one register per lane through both projections.
    const int slot = tid % dense::WaveSize;
    const int expert = slot < routes ? ex.return_rows[slot] : -1;
    routed_tp8::Args routed{a.tp_experts, expert, ex.dispatched, ex.scales,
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
    const bool active = block < routes && routed.expert_for(block) >= 0;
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

// One WO_A group per GPU, with all DP rows sharing its packed weights.
// Match grouped_bf16's four K stripes and pairwise FP32 reduction.
__device__ inline void multi_wo_a(const Args& a, dense::OutputPartials& scratch) {
    using Pack = tp_attention::VerifyWoAWeights::Pack;
    constexpr int Tile = dense::Tile, Groups = Rows * ep::Ranks / Tile;
    constexpr int Words = dense::GroupDim / 8, Splits = Threads / dense::WaveSize;
    static_assert(Groups * Tile == Rows * ep::Ranks && Splits == 4 && Groups <= Splits);
    const auto& ex = a.exchange;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (b >= dense::Rank / Tile) return;
    const int lane = tid % dense::WaveSize, split = tid / dense::WaveSize;
    const int col = lane % Tile, depth = lane / Tile;
    const auto* weight = reinterpret_cast<const Pack*>(a.project.weight_a) + b * Tile * Words + tid;
    const auto* input = reinterpret_cast<const Pack*>(a.project.rotated) + tid;
    dense::Float4 sums[Groups]{};
#pragma unroll 4
    for (int i = 0; i < Words / (4 * Splits); ++i) {
        const auto w = weight[i * Threads];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const auto x = input[g * Tile * Words + i * Threads];
            sums[g] = __builtin_hcu_mmac_f32_16x16x16_bf16(w.lo, x.lo, sums[g]);
            sums[g] = __builtin_hcu_mmac_f32_16x16x16_bf16(w.hi, x.hi, sums[g]);
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) scratch.groups[split][g][lane] = sums[g];
    __syncthreads();
    if (split < Groups) {
        const auto first = scratch.groups[0][split][lane] + scratch.groups[1][split][lane];
        const auto last = scratch.groups[2][split][lane] + scratch.groups[3][split][lane];
        const auto result = first + last;
        // Return two 16-byte vectors per row, reusing the consumed split tile.
        auto* tile = reinterpret_cast<bf16*>(scratch.groups[0][split]);
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int i = 0; i < 4; ++i)
            tile[(depth + i * 4) * Tile + col] = bf16(result[i]);
        __builtin_amdgcn_wave_barrier();
        if (lane < Tile * 2) {
            const int row = split * Tile + lane / 2, n = ex.rank * dense::Rank + b * Tile;
            auto* dst = ep::peer(ex, row / Rows)->wo.latent + row % Rows * dense::Latent + n;
            reinterpret_cast<uint4*>(dst)[lane % 2] = reinterpret_cast<const uint4*>(tile)[lane];
            __threadfence_system();
        }
    }
}

// Use the eight CTAs outside shared Gate/Up for the DP exchange.
// Wave 0 publishes the local Top-k row and reads a rank's route list.
// The other waves can fetch its INT8 inputs as soon as Stage 13 completes.
__device__ inline void multi_dispatch(const Args& a) {
    static_assert(GateBlocks + ep::Ranks == Blocks);
    const auto& ex = a.exchange;
    const int tid = threadIdx.x, slot = blockIdx.x - GateBlocks;
    const int width = a.source_rows, rank = (slot + ex.rank) % ep::Ranks;
    const auto* src = ep::peer(ex, rank);
    const unsigned epoch = ep::acquire(&ex.local->epoch);
    auto* s = reinterpret_cast<prefill_tp8::Scratch*>(a.read.split_values);
    const int first = rank * width;
    if (tid < 64) {
        if (slot == ep::Ranks - 1 && !tid) ep::publish(&ex.local->dispatch, epoch);
        if (slot < width && !tid) ep::publish(ex.local->tp_router + slot, epoch);
        if (tid < width) ep::wait(ex, src->tp_router + tid, epoch, rank, 14);
        __builtin_amdgcn_wave_barrier();
        if (tid < width * ep::TopK) {
            const int route = first * ep::TopK + tid;
            s->ids[route] = src->ids[tid / ep::TopK][tid % ep::TopK];
            s->weights[route] = src->prefill.weights[tid / ep::TopK][tid % ep::TopK];
        }
        if (tid < width) s->scale[first + tid] = src->scale[tid];
        if (!slot && !tid) s->tile_count = 0;
    } else {
        if (!(tid % 64)) ep::wait(ex, &src->dispatch, epoch, rank, 14);
        __builtin_amdgcn_wave_barrier();
        for (int i = tid - 64; i < width * Hidden / 16; i += Threads - 64)
            reinterpret_cast<uint4*>(s->input[first])[i] = reinterpret_cast<const uint4*>(src->input)[i];
    }
}

// Each DP rank owns at most one local sequence. Rank-major slots stay fixed
// across changes of the active set, and idle peers contribute only -1 IDs.
template <typename Boundary>
__device__ inline bool multi_experts(Args& a, dense::Partials& partials, Boundary finish) {
    const auto& ex = a.exchange;
    const int b = blockIdx.x, tid = threadIdx.x, width = a.source_rows;
    const int rows = ep::Ranks * width, routes = rows * ep::TopK;
    // MLA has finished reading its split buffer. Reuse it for grouped W4A8.
    static_assert(sizeof(Scratch::mla_value) >= sizeof(prefill_tp8::Scratch));
    auto* s = reinterpret_cast<prefill_tp8::Scratch*>(a.read.split_values);
    for (int e = b; e < ep::Experts; e += Blocks) {
        prefill_tp8::group_tiles<ep::Routes>(s, routes, e);
        __syncthreads();
    }
    if (ex.tokens)
        dense::int8_project<Inter, Hidden, 2>(a.shared.down, a.shared.activated_q,
                                              a.shared.activated_scale, a.shared.output, ex.tokens, partials);
    if (!finish(17, true)) return false;
    const int wave = dense::wave_index();
    const int tiles = s->tile_count;
    for (int i = wave; i < prefill_tp8::project_waves<true, true>(tiles); i += dense::Waves)
        prefill_tp8::project_wave<true, true>(s, a.tp_experts, ex.local, i);
    __threadfence_system();
    if (!finish(18, true, &ep::Mailbox::tp_gate)) return false;
    for (int i = b; i < routes; i += Blocks) {
        if (unsigned(s->ids[i]) < ep::Experts) {
            routed_tp8::quantize<false, true>(ex, i, s->activation[0], s->activation_scale);
            // Finish reading all wave maxima before reusing LDS for the next route.
            __syncthreads();
        }
    }
    if (!finish(19, b < routes)) return false;
    for (int i = wave; i < prefill_tp8::project_waves<false, true>(tiles); i += dense::Waves)
        prefill_tp8::project_wave<false, true>(s, a.tp_experts, ex.local, i);
    if (!finish(20, true)) return false;
    // The first six output rows never overlap the remote activation shards.
    static_assert(Rows * Hidden * sizeof(bf16) <= offsetof(ep::PrefillData, activated));
    if (b < rows) {
        auto* dst = ep::peer(ex, b / width)->output[b % width] + ex.rank * SharedHidden;
        for (int col = tid * 2; col < SharedHidden; col += 2 * Threads) {
            hc::Pair sum{};
#pragma unroll
            for (int k = 0; k < ep::TopK; ++k) {
                const int i = b * ep::TopK + k;
                if (unsigned(s->ids[i]) < ep::Experts)
                    sum = hc::add_product(hc::pair(s->down[i] + col), s->weights[i], sum);
            }
            dst[col] = bf16(sum[0]);
            dst[col + 1] = bf16(sum[1]);
        }
        __threadfence_system();
    }
    if (!finish(21, b < rows, &ep::Mailbox::combine)) return false;
    ep::combine<false, true>(ex, a.shared.output, a.mhc, a.materialize_post);
    return true;
}

template <bool Profile, bool Graph, bool EngramWkv = false, bool SharedTp = false, bool MultiTp = false>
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
            ep::publish_and_wait(ex, phase, stage, !MultiTp && phase == &ep::Mailbox::combine);
            if (!sync() || ep::acquire(&ex.local->stopped)) return false;
        }
        galaxyprof::mark_start<Profile, Stages>(a.timeline, stage + 1);
        return true;
    };
    // Reuse the eliminated WO_B transfer slot, keeping 23 timestamp pairs.
    const bool share = !MultiTp && a.wqb.weight != nullptr;
    auto boundary = [&](int stage, bool active) {
        return finish(stage + (share && stage <= 6), active);
    };
    // Unused stages have zero duration and require no grid synchronization.
    auto skip = [&](int first, int last) {
        galaxyprof::skip_stages<Profile, Stages>(a.timeline, first, last);
    };
    const auto& ex = a.exchange;
    const bool parallel = !MultiTp && ex.source >= 0, source = !MultiTp && ex.rank == ex.source;
    const bool qkv_tp8 = Graph && !MultiTp && a.wqa.weight;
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
    const bool multi_verify = MultiTp && a.source_rows == Rows;
    auto rotate = [&](int h, int col, auto values) {
        constexpr int GroupHeads = dense::GroupDim / dense::HeadDim;
        bf16* dst = a.project.rotated + h * dense::HeadDim + col;
        if (parallel || multi_verify) {
            const int group = h % sparse::Heads / GroupHeads;
            const int local = h / sparse::Heads * GroupHeads + h % GroupHeads;
            auto* peer = ep::peer(ex, group);
            auto* rotated = multi_verify ? peer->prefill.rotated[ex.rank] : peer->wo.rotated;
            dst = rotated + local * dense::HeadDim + col;
        }
        dense::inverse_rope(a.project, h, col, values, dst);
    };
    if (!local_heads) {
        if (tokens == 1) sparse::combine<Threads>(a.read, rotate);
        else sparse::combine<32>(a.read, rotate);
        if ((parallel || multi_verify) && tokens) __threadfence_system();
        if (multi_verify) {
            if (!finish(1, head, &ep::Mailbox::wo_a_input)) return;
        } else if (!parallel || tokens) {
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
        if (multi_verify) {
            // Pack the incoming rows in the same wave order as the weights.
            constexpr int Words = dense::GroupDim / 8;
            for (int i = block * Threads + threadIdx.x; i < Rows * ep::Ranks * Words; i += Blocks * Threads) {
                const int r = i / Words, k = i % Words;
                const int dst = r / dense::Tile * dense::Tile * Words + k / 4 * dense::WaveSize +
                                k % 4 * dense::Tile + r % dense::Tile;
                reinterpret_cast<uint4*>(a.project.rotated)[dst] =
                    reinterpret_cast<const uint4*>(ex.local->prefill.rotated)[i];
            }
            if (!finish(2, true)) return;
            multi_wo_a(a, wo_partials);
            if (!finish(3, block < dense::Rank / dense::Tile, &ep::Mailbox::wo_a_done)) return;
        } else {
            skip(2, 2);
            if (tokens == 1)
                dense::decode_wo_a(a.project.rotated, a.project.weight_a, a.project.latent);
            else if (tokens > 0)
                dense::grouped_bf16<false>(a.project.rotated, a.project.weight_a, a.project.latent, tokens, wo_partials);
            if (!boundary(3, tokens > 0)) return;
        }
        skip(4, 4);
        const auto* latent = multi_verify ? ex.local->wo.latent : a.project.latent;
        if (row)
            quantize_row<dense::Latent>(latent + block * dense::Latent,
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
        if constexpr (MultiTp) {
            if (block >= GateBlocks) multi_dispatch(a);
            if (!boundary(14, gate || block >= GateBlocks) || stopped()) return;
            if (a.next.weights) engram::gather<ep::Ranks, ep::Mailbox>(a.next, ex.peers);
            if (tokens > 0) dense::shared_activate(a.shared, block);
            if (!boundary(15, row || a.next.weights)) return;
            skip(16, 16);
            if (!multi_experts(a, partials, finish)) return;
        } else {
            if (!parallel) {
                if (!boundary(14, route || gate)) return;
                ep::publish_and_wait(ex, &ep::Mailbox::dispatch, 15);
                if (tokens > 0) dense::shared_activate(a.shared, block);
            }
            if (!boundary(15, block == Blocks - 1 || (parallel ? gate : row)) || stopped()) return;
            if (!run_experts<false, SharedTp>(a, partials, wo_partials, boundary)) return;
        }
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
            const unsigned layout = ((MultiTp ? 2u : SharedTp ? 15u : routed_tp ? 5u : 1u) |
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
template <bool Profile, bool EngramWkv = false, bool SharedTp = false, bool RoutedTp = false, bool LocalHeads = false,
          bool MultiTp = false>
__global__ __launch_bounds__(Threads) void dsv41_k2_graph(Args a, ep::Grid grid) {
    run_k2<Profile, true, EngramWkv, SharedTp, MultiTp>(
        a, grid, RoutedTp, !MultiTp && (RoutedTp ? LocalHeads : a.tp.addresses != nullptr));
}

constexpr int MixWidth = hc::Copies * Hidden, MixSplits = 8, MixCols = 3;
constexpr int MixTiles = hc::Mix / MixCols, MixBlocks = MixSplits * MixTiles;
constexpr int MixNormSize = DraftRows * (Hidden / 8);
constexpr int MixSquareOffset = MixNormSize + MixSplits * DraftRows * hc::Mix;
static_assert(MixSquareOffset + DraftRows * 4 <= Rows * hc::Stats);
static_assert(sizeof(ep::Mailbox::draft_residual) <= sizeof(ep::Mailbox::queries) &&
              sizeof(ep::Mailbox::draft_projection) <= sizeof(ep::Mailbox::queries));

// Each phase releases the same LDS at the grid barrier. Pad the staged
// mHC rows so a wave can read its weights and residuals from distinct banks.
union DraftStorage {
    sparse::SplitStorage split;
    struct MixTile {
        static constexpr int Width = MixWidth / (MixSplits * 2);
        static_assert(Width % 8 == 0 && Width * 2 * MixSplits == MixWidth);
        alignas(16) float w[MixCols][Width + 8];
        alignas(16) bf16 x[DraftRows][Width + 16];
    } mix;
    dense::OutputPartials wo;
    dense::Partials partials;
};

// Preserve the eight contiguous K intervals and final serial fold of
// DTK's FP32 GEMM. Each of 64 waves produces a 5 x 3 partial.
__device__ __forceinline__ void draft_projection(const hc::Args& a, float* partials,
                                                  DraftStorage::MixTile& tile, int job) {
    constexpr int K = MixWidth / MixSplits, Width = DraftStorage::MixTile::Width;
    const int split = job % MixSplits, col = job / MixSplits * MixCols;
    const int tid = threadIdx.x, n = tid % 16, d = tid / 16;
    hc::Quad sum{};
    for (int base = 0; base < K; base += Width) {
        const int start = split * K + base;
        for (int j = tid; j < MixCols * Width / 4; j += Threads) {
            const int row = j / (Width / 4), offset = j % (Width / 4);
            const auto* w = a.fn + (col + row) * MixWidth + start;
            reinterpret_cast<float4*>(tile.w[row])[offset] = reinterpret_cast<const float4*>(w)[offset];
        }
        for (int j = tid; j < DraftRows * Width / 8; j += Threads) {
            const int row = j / (Width / 8), offset = j % (Width / 8);
            const auto* x = a.residual + row * MixWidth + start;
            reinterpret_cast<uint4*>(tile.x[row])[offset] = reinterpret_cast<const uint4*>(x)[offset];
        }
        __syncthreads();
        if (tid < 64) {
            const auto* w = tile.w[min(n, MixCols - 1)] + 2 * d;
            const auto* x = tile.x[min(n, DraftRows - 1)] + 2 * d;
#pragma unroll 16
            for (int k = 0; k < Width; k += 8) {
                const auto weight = *reinterpret_cast<const hc::Pair*>(w + k);
                sum = __builtin_hcu_mmac_16x16x8_f32(weight, hc::pair(x + k), sum);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = d + j * 4;
        if (tid < dense::WaveSize && n < MixCols && row < DraftRows)
            partials[(split * DraftRows + row) * hc::Mix + col + n] = sum[j];
    }
}

// Match torch.mean over 20,480 FP32 squares. The 512 vector lanes
// first fold in pairs of waves, then reduce adjacent lanes.
__device__ __forceinline__ void draft_squares(const bf16* input, float* parts, int part) {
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

// Record work before the existing grid barrier and release after it. A
// zero-length interval denotes an inactive CTA, including owner-only phases.
template <bool Profile>
struct DraftGrid {
    int64_t* timeline = nullptr;
    int base = 0;

    __device__ void skip(int first, int last) const {
        galaxyprof::skip_stages<Profile, kp::Count>(timeline, base + first, base + last);
    }

    __device__ void boundary(int stage, bool active = true) const {
        __syncthreads();
        if constexpr (Profile) {
            if (active) galaxyprof::mark_boundary<true, kp::Count>(timeline, base + stage);
            else skip(stage, stage);
        }
    }

    template <class Release = std::nullptr_t>
    __device__ void sync(int stage, bool active = true, Release release = nullptr) const {
        if constexpr (Profile) {
            __syncthreads();
            if (active) galaxyprof::mark_end<true, kp::Count>(timeline, base + stage);
            else skip(stage, stage);
        }
        cooperative_groups::this_grid().sync();
        if constexpr (!std::is_same_v<Release, std::nullptr_t>) {
            release();
            cooperative_groups::this_grid().sync();
        }
        galaxyprof::mark_start<Profile, kp::Count>(timeline, base + stage + 1);
    }
};

// Each row spans 16 CUs. Recompute its small set of HC coefficients in
// LDS so the residual and the next input can share one pass over 320 columns.
template <typename Grid>
__device__ __forceinline__ void draft_post(hc::Args a, Grid grid, int first, const float* projection) {
    constexpr int Groups = Blocks / DraftRows, Columns = Hidden / Groups, Vec = 8;
    static_assert(Groups * DraftRows == Blocks && Columns * Groups == Hidden && Columns / 2 <= Threads);
    const int t = blockIdx.x / Groups, group = blockIdx.x % Groups, i = threadIdx.x;
    const float* squares = a.stats + MixSquareOffset;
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
    grid.boundary(first);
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
        grid.sync(first + 1);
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

template <typename Grid>
__device__ inline void draft_boundary_local(hc::Args a, DraftStorage::MixTile& tile, Grid grid, int first) {
    static_assert((Blocks - MixBlocks) * (Threads / 64) >= DraftRows * 4);
    float* projection = a.stats + MixNormSize;
    if (blockIdx.x < MixBlocks) {
        draft_projection(a, projection, tile, blockIdx.x);
    } else {
        const int part = blockIdx.x - MixBlocks + (threadIdx.x / 64) * (Blocks - MixBlocks);
        if (part < DraftRows * 4) draft_squares(a.residual, a.stats + MixSquareOffset, part);
    }
    cooperative_groups::this_grid().sync();
    draft_post(a, grid, first, projection);
}

__global__ __launch_bounds__(Threads) void draft_boundary(hc::Args a) {
    __shared__ DraftStorage::MixTile tile;
    draft_boundary_local(a, tile, DraftGrid<false>{}, kp::AttnPartials);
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

template <typename Grid>
__device__ void run_draft_commit(const DraftCommit& a, Grid grid) {
    auto* s = a.scratch;
    const int b = blockIdx.x;
    if (b < Rows)
        quantize_row<Hidden>(a.x + b * Hidden, s->latent_q + b * Hidden, s->latent_scale + b, true);
    grid.sync(kp::CommitQuant, b < Rows);
    // Three KV projections share one quantized input. Of 96 output tiles,
    // 64 use four waves each and the last 32 share the remaining 16 CUs.
    static_assert(Blocks == 80 && Threads == 256 && dense::Latent >= Hidden && dense::Latent >= 3 * 512);
    if (b < 64) project_context<4>(a, b);
    else project_context<2>(a, b + (threadIdx.x / 128) * 16);
    grid.sync(kp::CommitProjection);
    if (b < 3 * Rows) write_swa(a.store[b / Rows], b % Rows, s->latent + b * 512, a.norm[b / Rows]);
}

__global__ __launch_bounds__(Threads) void dsv41_dspark_commit(DraftCommit a) {
    run_draft_commit(a, DraftGrid<false>{});
}

struct DraftAttention {
    front::Args front;
    sparse::Args read;
    dense::OutputArgs project;
};

struct DraftFFN {
    static constexpr int source_rows = DraftRows;
    ep::Args exchange;
    expert::Args routed;
    dense::SharedArgs shared;
    const float* activation;
    int8_t* input_q;
    float* input_scale;
};

struct DraftStage {
    DraftAttention attention;
    DraftFFN ffn;
    hc::Args attn_mix, ffn_mix;
    const bf16* gate;
};

// mHC needs only the incoming residual. Scatter its eight contiguous K
// intervals while the source quantizes the branch input. One peer takes
// two intervals and the other six take one each, independent of DP rank.
template <int First>
__device__ inline bool draft_stage_mix(const ep::Args& ex, const bf16* x) {
    constexpr int K = MixWidth / MixSplits / 8;
    constexpr int CTAs = std::min((DraftRows * K + Threads - 1) / Threads, (Blocks - First) / MixSplits);
    static_assert(CTAs > 0);
    const int b = int(blockIdx.x) - First;
    if (b < 0 || b >= CTAs * MixSplits) return false;
    const int split = b / CTAs, rank = (ex.source + 1 + split % (ep::Ranks - 1)) % ep::Ranks;
    auto* to = reinterpret_cast<uint4*>(ep::peer(ex, rank)->draft_residual);
    for (int i = b % CTAs * Threads + threadIdx.x; i < DraftRows * K; i += Threads * CTAs) {
        const int index = (i / K * MixSplits + split) * K + i % K;
        to[index] = reinterpret_cast<const uint4*>(x)[index];
    }
    __threadfence_system();
    return true;
}

// The existing WO and EP result barriers order the returned partials
// before the source consumes them. Keep the original serial fold in draft_post.
__device__ inline bool draft_mix_job(const ep::Args& ex, const hc::Args& mix, DraftStorage::MixTile& tile, int job) {
    if (job < 0) return false;
    if (ex.tokens) {
        if (job >= DraftRows * 4) return false;
        if (threadIdx.x < 64) draft_squares(mix.residual, mix.stats + MixSquareOffset, job);
    } else {
        const int worker = (ex.rank - ex.source + ep::Ranks - 1) % ep::Ranks;
        const int split = worker + job / MixTiles * (ep::Ranks - 1);
        if (split >= MixSplits) return false;
        draft_projection(mix, ep::peer(ex, ex.source)->draft_projection, tile, job % MixTiles * MixSplits + split);
        __threadfence_system();
    }
    return true;
}

template <typename Grid>
__device__ __forceinline__ void draft_front(const front::Args& f, Grid grid,
                                           const ep::Args* ex = nullptr, const hc::Args* mix = nullptr) {
    const int b = blockIdx.x;
    if (b < DraftRows)
        quantize_row<Hidden>(f.input + b * Hidden, f.input_scratch + b * Hidden, f.input_scale_scratch + b, true);
    const bool sent = ex && draft_stage_mix<DraftRows>(*ex, mix->residual);
    grid.sync(kp::InputQuant, b < DraftRows || sent);
    if (ex) ep::projection_input(*ex, &ep::Mailbox::wo_a_input, 2);
    front::project_a<Blocks, DraftRows>(f, true);
    grid.sync(kp::Qkv);
    front::latent<true>(f);
    const int part = b - 2 * DraftRows;
    const bool square = mix && part >= 0 && part < DraftRows * 4;
    if (square && threadIdx.x < 64)
        draft_squares(mix->residual, mix->stats + MixSquareOffset, part);
    grid.sync(kp::Latent, b < 2 * DraftRows || square);
}

template <typename Grid>
__device__ inline void draft_attention_local(const DraftAttention& a, DraftStorage& lds, Grid grid) {
    const auto& p = a.project;
    const int b = blockIdx.x;
    draft_front(a.front, grid);
    front::query_tiles<DraftRows>(a.front, dense::wave_index(), false);
    grid.sync(kp::Query);
    const bool worked = sparse::split(a.read, lds.split);
    grid.sync(kp::MlaSplit, worked);
    sparse::combine<32>(a.read, [&](int h, int col, auto values) {
        dense::inverse_rope(p, h, col, values, p.rotated + h * sparse::Dim + col);
    });
    grid.sync(kp::MlaCombine);
    dense::grouped_bf16<false>(p.rotated, p.weight_a, p.latent, DraftRows, lds.wo);
    grid.sync(kp::WoA);
    if (b < DraftRows)
        quantize_row<dense::Latent>(p.latent + b * dense::Latent, p.quantized + b * dense::Latent, p.scale + b, true);
    grid.sync(kp::WoQuant, b < DraftRows);
    dense::int8_project<dense::Latent, Hidden, 2>(p.weight_b, p.quantized, p.scale, p.output, DraftRows, lds.partials);
}

__global__ __launch_bounds__(Threads) void dsv41_dspark_attention(DraftAttention a) {
    __shared__ DraftStorage lds;
    draft_attention_local(a, lds, DraftGrid<false>{});
}

__device__ void draft_router(const bf16* input, const bf16* gate, float* out) {
    using Pack = short __attribute__((ext_vector_type(8)));
    constexpr int Tiles = DraftExperts / dense::Tile, Splits = Threads / dense::WaveSize;
    constexpr int Words = Hidden / 8, Stride = Words / (DraftRouterSplits * Splits);
    static_assert(Blocks == Tiles * DraftRouterSplits && Words == Stride * DraftRouterSplits * Splits);
    const int part = blockIdx.x / Tiles, wave = threadIdx.x / dense::WaveSize;
    const int lane = threadIdx.x % dense::WaveSize;
    const int col = lane % dense::Tile, depth = lane / dense::Tile;
    const int channel = blockIdx.x % Tiles * dense::Tile + col;
    const auto* x = reinterpret_cast<const Pack*>(input) + (col < DraftRows ? col : 0) * Words;
    const auto* w = reinterpret_cast<const Pack*>(gate) + channel * Words;
    const int begin = (part * Splits + wave) * Stride + depth;
    dense::Float4 sum{};
#pragma unroll
    for (int k = 0; k < Stride; k += 4) {
        const auto a = x[begin + k], b = w[begin + k];
        sum = __builtin_hcu_mmac_f32_16x16x16_bf16(b.lo, a.lo, sum);
        sum = __builtin_hcu_mmac_f32_16x16x16_bf16(b.hi, a.hi, sum);
    }
    __shared__ dense::Float2 accum[Splits][dense::WaveSize];
    accum[wave][lane] = sum.lo;
    __syncthreads();
    if (!wave) {
        const auto folded = (accum[0][lane] + accum[1][lane]) + (accum[2][lane] + accum[3][lane]);
        out[(part * DraftRows + depth) * DraftExperts + channel] = folded[0];
        if (depth + 4 < DraftRows)
            out[(part * DraftRows + depth + 4) * DraftExperts + channel] = folded[1];
    }
}

template <bool Parallel = false, typename Grid>
__device__ __forceinline__ bool run_draft_ffn(DraftFFN a, Grid grid, DraftStorage& lds,
                                              const bf16* gate = nullptr, float* dots = nullptr,
                                              const hc::Args* mix = nullptr) {
    const auto& ex = a.exchange;
    const int block = blockIdx.x;
    if constexpr (!Parallel) ep::start_epoch(ex);
    if (gate && ex.tokens) draft_router(ex.input, gate, dots);
    grid.sync(kp::Router, ex.tokens || (!Parallel && block == Blocks - 1));
    if (ex.source == ex.rank && ep::acquire(&ex.local->stopped)) return false;

    if (block < ex.tokens) {
        if (threadIdx.x < DraftExperts) {
            const int i = block * DraftExperts + threadIdx.x;
            uint16_t bits;
            if (gate) {
                float sum = dots[i];
                for (int part = 1; part < DraftRouterSplits; ++part)
                    sum += dots[part * DraftRows * DraftExperts + i];
                bits = __builtin_bit_cast(uint16_t, bf16(sum));
            } else bits = static_cast<const uint16_t*>(ex.router)[i];
            ex.scores[i] = a.activation[bits];
        }
        __syncthreads();
    }
    ep::select<DraftExperts, DraftTopK>(ex, block);
    ep::dispatch_input(ex, block - Rows);
    const int t = block - Rows - DraftRows;
    constexpr int Destinations = Parallel ? ep::Ranks : 1;
    constexpr int First = Rows + (1 + Destinations) * DraftRows;
    static_assert(First <= Blocks);
    if (t >= 0 && t < ex.tokens * Destinations) {
        if constexpr (Parallel) {
            const int row = t / Destinations;
            auto& to = ep::peer(ex, t % ep::Ranks)->shared;
            quantize_row<Hidden>(ex.input + row * Hidden, to.input + row * Hidden, to.scale + row, true);
            __threadfence_system();
        } else quantize_row<Hidden>(ex.input + t * Hidden, a.input_q + t * Hidden, a.input_scale + t, true);
    }
    const bool sent = Parallel && ex.tokens && draft_stage_mix<First>(ex, mix->residual);
    grid.sync(kp::TopK, sent || block < Rows + (1 + Destinations) * ex.tokens);
    ep::publish_and_wait(ex, &ep::Mailbox::dispatch, 15);
    if constexpr (!Parallel) {
        if (ex.tokens)
            dense::int8_project<Hidden, Inter, 1, true>(
                a.shared.gate_up, a.input_q, a.input_scale, a.shared.activated, ex.tokens, lds.partials);
    }
    grid.sync(kp::Dispatch, block == Blocks - 1 || (!Parallel && ex.tokens && block < GateBlocks));
    if (ep::acquire(&ex.local->stopped)) return false;
    // Expert slots 16..47 have no DSpark routes. Compute the mHC partials
    // on those CTAs before clearing their unused counters in receive().
    constexpr int MaxJobs = (MixSplits + ep::Ranks - 2) / (ep::Ranks - 1) * MixTiles;
    static_assert(DraftLocal + std::max(MaxJobs, 4 * DraftRows) <= expert::LocalExperts);
    if constexpr (Parallel) draft_mix_job(ex, *mix, lds.mix, block - DraftLocal);
    static_assert(kp::Receive == 16 && kp::Publish == 21);
    return run_experts<true, Parallel>(a, lds.partials, lds.wo, [&](int index, bool active) {
        grid.sync(index, active);
        return true;
    });
}

__global__ __launch_bounds__(Threads) void dsv41_dspark_ffn(DraftFFN a) {
    __shared__ DraftStorage lds;
    run_draft_ffn(a, DraftGrid<false>{}, lds);
}

struct DraftIndices {
    void* data;
    bool wide;

    __device__ int64_t operator[](int64_t i) const {
        return wide ? static_cast<const int64_t*>(data)[i] : static_cast<const int*>(data)[i];
    }
};

struct DraftStack {
    DraftStage stages[DraftStages];
    DraftCommit commit;
    Scratch* scratch;
    const bf16 *projected, *main_norm, *embedding, *input_norm, *head, *head_norm;
    const markov::Short4 *markov_embedding, *markov_weight;
    float main_eps, input_eps, head_eps;
    const int64_t *top, *ids, *positions, *locations;
    DraftIndices table, mapping, request, valid, history;
    int64_t stride, history_stride;
    int history_width, mask;
    const int *simulated, *top_k;
    const float* temperature;
    int *correct, *trim, *count;
    int64_t *bonus, *length, *output, *block, *tokens;
    bf16* draft_hidden;
    bool* greedy;
    float* clamped;
    int64_t* timeline;
};

template <int M>
__device__ void draft_linear(const bf16* x, const bf16* w, bf16* out) {
    constexpr int Tiles = M == DraftRows ? 1 : VocabTiles;
    constexpr int Count = DraftVocab / 16;
    static_assert(DraftVocab % (16 * Tiles) == 0);
    const int lane = threadIdx.x % 64, col = lane % 16, depth = lane / 16;
    for (int tile = dense::wave_index() * Tiles; tile < Count; tile += dense::Waves * Tiles) {
        HeadDot sum[Tiles][(M + 15) / 16]{};
        packed_vocab<M, Hidden>(reinterpret_cast<const HeadWord*>(x), reinterpret_cast<const HeadWord*>(w),
                                tile, Count, sum);
#pragma unroll
        for (int j = 0; j < Tiles; ++j) {
#pragma unroll
            for (int i = 0; i < (M + 3) / 4; ++i)
                if (depth + 4 * i < M)
                    out[(depth + 4 * i) * DraftVocab + (tile + j) * 16 + col] = bf16(sum[j][i / 4][i % 4]);
        }
    }
}

// Reproduce RMSNorm's ten 64-lane sums of contiguous eight-element groups.
__device__ void draft_norm(const bf16* x, const bf16* weight, float eps, bf16* out) {
    constexpr int Waves = Hidden / (8 * 64);
    __shared__ float partial[Waves];
    using Pack = bf16 __attribute__((ext_vector_type(8)));
    const int tid = threadIdx.x, lane = tid % 64;
    constexpr int Count = (Hidden / 8 + Threads - 1) / Threads;
    Pack values[Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const int j = tid + i * Threads;
        if (j < Hidden / 8) {
            values[i] = reinterpret_cast<const Pack*>(x)[j];
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = float(values[i][k]);
                sum += v * v;
            }
            sum = sum_lanes<64>(sum);
            if (!lane) partial[j / 64] = sum;
        }
    }
    __syncthreads();
    const float inv = rsqrtf(sum_lanes<64>(lane < Waves ? partial[lane] : 0.f) / Hidden + eps);
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const int j = tid + i * Threads;
        if (j < Hidden / 8) {
            const auto w = reinterpret_cast<const Pack*>(weight)[j];
            Pack result;
#pragma unroll
            for (int k = 0; k < 8; ++k) result[k] = bf16(float(values[i][k]) * inv * float(w[k]));
            reinterpret_cast<Pack*>(out)[j] = result;
        }
    }
}

__device__ void draft_window(ep::DraftCache& cache, int length) {
    const int tid = threadIdx.x;
    if (!tid) cache.length = length;
    if (tid < ep::DraftCache::Width) cache.indices[tid] = tid < length ? tid : -1;
}

template <typename Grid>
__device__ void draft_prepare(const DraftStack& a, Grid grid) {
    auto& data = a.scratch->k3;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (!b && !tid) {
        markov::finish_verify(a.top, a.ids, a.ids + 1, a.positions, a.simulated,
                              a.correct, a.bonus, a.trim, a.count, a.length, a.output);
        *a.greedy = *a.top_k <= 1;
        *a.clamped = fmaxf(*a.temperature, 1e-5f);
    }
    grid.sync(kp::Verify, b == 0);
    const int req = a.request[0], count = *a.count;
    const int64_t prefix = *a.length;
    const int available = a.valid.data ? max(int64_t(0), prefix - a.valid[req]) : prefix;
    const int window = min(DraftWindow, available);
    if (!b && !tid) {
        // Shift low-to-high so unread entries survive a short acceptance.
        const int64_t row = int64_t(req) * a.history_stride;
        for (int i = 0; i < a.history_width; ++i) {
            const int j = i + count;
            const int64_t v = j < a.history_width ? a.history[row + j] : a.ids[j - a.history_width];
            auto* history = a.history.data;
            if (a.history.wide) static_cast<int64_t*>(history)[row + i] = v;
            else static_cast<int*>(history)[row + i] = v;
        }
    }
    if (b == 1) {
        if (tid < Rows)
            data.slots[tid] = tid < count ? int(a.mapping[a.locations[tid]]) : -1;
        if (tid < DraftRows) {
            data.block[tid] = window + tid;
            data.lengths[tid] = window + DraftRows;
            data.positions[tid] = prefix + tid;
            a.block[tid] = tid ? a.mask : *a.bonus;
        }
        draft_window(data.cache, window + DraftRows);
        if (tid < window) {
            const auto loc = a.table[int64_t(req) * a.stride + prefix - window + tid];
            data.prefix[tid] = int(a.mapping[loc]);
        }
    }
    if (b < DraftRows) {
        const auto* x = a.embedding + (b ? int64_t(a.mask) : *a.bonus) * Hidden;
        for (int j = tid; j < Hidden / 8; j += Threads) {
            auto word = reinterpret_cast<const uint4*>(x)[j];
#pragma unroll
            for (int k = 0; k < hc::Copies; ++k)
                reinterpret_cast<uint4*>(data.residual[1])[(b * hc::Copies + k) * (Hidden / 8) + j] = word;
        }
        draft_norm(x, a.input_norm, a.input_eps, data.input[1] + b * Hidden);
    }
    const int row = b - DraftRows;
    if (row >= 0 && row < Rows)
        draft_norm(a.projected + row * Hidden, a.main_norm, a.main_eps, a.scratch->mix + row * Hidden);
    grid.sync(kp::History, b < DraftRows + Rows);
    run_draft_commit(a.commit, grid);
    grid.sync(kp::CommitStore, b < 3 * Rows);
}

__device__ void draft_gather(const DraftStack& a, int stage, const int* indices, int rows) {
    const auto& store = a.commit.store[stage];
    auto& data = a.scratch->k3;
    // One wave per history row, retaining the original FP8 bytes and scales.
    const int row = dense::wave_index(), lane = threadIdx.x % 64;
    if (row >= rows) return;
    const int slot = indices[row];
    if (slot < 0 || slot / DraftPage >= store.pages) {
        if (!lane) data.cache.indices[row] = -1;
        return;
    }
    const auto* page = store.cache + (slot / DraftPage) * store.page_stride;
    const int src = slot % DraftPage;
    constexpr int Words = CacheDataBytes / sizeof(uint4);
    if (lane < Words)
        reinterpret_cast<uint4*>(data.cache.page)[row * Words + lane] =
            reinterpret_cast<const uint4*>(page)[src * Words + lane];
    if (!lane)
        reinterpret_cast<uint64_t*>(data.cache.page + DraftPage * CacheDataBytes)[row] =
            reinterpret_cast<const uint64_t*>(page + DraftPage * CacheDataBytes)[src];
}

// Keep the draft logits on their vocabulary owner through all five Markov
// decisions. All DP slots use the same vocabulary and Markov weights.
template <typename Grid>
__device__ const bf16* draft_multi_logits(const DraftStack& a, Grid grid, int* anchors) {
    const auto& ex = a.stages[0].ffn.exchange;
    constexpr int Rows = ep::Ranks * DraftRows, Vec = sizeof(uint4) / sizeof(bf16);
    static_assert(sizeof(Scratch::mla_value) >= Rows * (Hidden + DraftVocab) * sizeof(bf16));
    if (!blockIdx.x && !threadIdx.x) ex.local->positions[0] = ex.tokens ? *a.bonus : 0;
    static_assert(Hidden % Vec == 0 && DraftVocab % Vec == 0 && Blocks % ep::Ranks == 0);
    const int b = blockIdx.x, tid = threadIdx.x;
    auto* local = ex.local->shared.output;
    if (b < DraftRows) {
        if (ex.tokens)
            draft_norm(a.draft_hidden + b * Hidden, a.head_norm, a.head_eps, local + b * Hidden);
        else
            for (int i = tid; i < Hidden / Vec; i += Threads)
                reinterpret_cast<uint4*>(local + b * Hidden)[i] = {};
        __threadfence_system();
    }
    grid.sync(kp::HeadNorm, b < DraftRows, [&] { ep::publish_and_wait(ex, &ep::Mailbox::draft_ready, 1); });
    if (ep::acquire(&ex.local->stopped)) return nullptr;
    const int rank = b % ep::Ranks, start = b / ep::Ranks * Threads + tid;
    constexpr int Stride = Blocks / ep::Ranks * Threads;
    auto* peer = ep::peer(ex, rank);
    auto* input = reinterpret_cast<bf16*>(a.scratch->mla_value);
    if (!start) anchors[rank] = int(peer->positions[0]);
    for (int i = start; i < DraftRows * Hidden / Vec; i += Stride)
        reinterpret_cast<uint4*>(input + rank * DraftRows * Hidden)[i] =
            reinterpret_cast<const uint4*>(peer->shared.output)[i];
    grid.sync(kp::Multicast);
    auto* partial = input + Rows * Hidden;
    grid.skip(kp::Ready, kp::Ready);
    draft_linear<Rows>(input, a.head, partial);
    grid.sync(kp::Vocab);
    return partial;
}

template <bool Multi = false, typename Grid>
__device__ void draft_head(const DraftStack& a, Grid grid) {
    const auto& ex = a.stages[0].ffn.exchange;
    constexpr int Vocab = DraftVocab;
    const int offset = ex.rank * DraftVocab;
    const int b = blockIdx.x, tid = threadIdx.x;
    const unsigned epoch = ep::acquire(&ex.local->epoch);
    constexpr int Sources = Multi ? ep::Ranks : 1, PerLane = (Sources + 3) / 4;
    static_assert(sizeof(Scratch::mla_lse) >= Sources * (Blocks * sizeof(markov::Best) + sizeof(int)));
    auto* partials = reinterpret_cast<markov::Best*>(a.scratch->mla_lse);
    auto* anchors = reinterpret_cast<int*>(partials + Sources * Blocks);
    const bf16* logits;
    if constexpr (Multi) {
        logits = draft_multi_logits(a, grid, anchors);
        if (!logits) return;
    } else {
        auto* input = ex.local->shared.output;
        if (ex.tokens) {
            if (b < DraftRows)
                draft_norm(a.draft_hidden + b * Hidden, a.head_norm, a.head_eps, input + b * Hidden);
            grid.sync(kp::HeadNorm, b < DraftRows);
            const int rank = b % ep::Ranks;
            auto* dest = ep::peer(ex, rank);
            if (rank != ex.rank) {
                for (int i = (b / ep::Ranks) * Threads + tid; i < DraftRows * Hidden / 8;
                     i += Blocks / ep::Ranks * Threads)
                    reinterpret_cast<uint4*>(dest->shared.output)[i] = reinterpret_cast<const uint4*>(input)[i];
            }
            if (b < ep::Ranks && !tid) dest->positions[0] = *a.bonus;
            __threadfence_system();
            grid.sync(kp::Multicast, rank != ex.rank || b < ep::Ranks);
            if (!b && tid < ep::Ranks) ep::publish(&ep::peer(ex, tid)->draft_ready, epoch);
        } else {
            grid.skip(kp::HeadNorm, kp::Multicast);
            if (!b && !tid) ep::wait(ex, &ex.local->draft_ready, epoch, ex.source, 1);
        }
        grid.sync(kp::Ready, b == 0);
        if (ep::acquire(&ex.local->stopped)) return;
        auto* partial = reinterpret_cast<bf16*>(a.scratch->mla_value);
        draft_linear<DraftRows>(input, a.head, partial);
        grid.sync(kp::Vocab);
        logits = partial;
    }

    constexpr int Words = markov::Dim / 4;
    const int lane = tid % 64, depth = lane / 16;
    const int first = offset + b * 16 + lane % 16;
    const int start = (first / 32 % 2) * 32;
    __shared__ markov::Best winners[Sources][64];
    int token = Multi ? anchors[lane % ep::Ranks] : int(ex.local->positions[0]);
#pragma unroll 1
    for (int step = 0; step < DraftRows; ++step) {
        const int sample = kp::Markov + step * kp::SampleCount;
        markov::Short4 x[Words / 4];
#pragma unroll
        for (int i = 0; i < Words; i += 4)
            x[i / 4] = a.markov_embedding[token * Words + (start + i + depth) % Words];
        markov::Best local[PerLane];
#pragma unroll
        for (int r = 0; r < PerLane; ++r) local[r] = {-INFINITY, markov::Vocab};
        for (int tile = b + tid / 64 * Blocks; tile < Vocab / 16; tile += dense::Waves) {
            const int col = tile * 16 + lane % 16;
            const int id = offset + col;
            const auto delta = markov::project_rows(a.markov_weight, x, id, lane, depth, start);
#pragma unroll
            for (int r = 0; r < PerLane; ++r) {
                const int row = depth + 4 * r;
                if (row < Sources) {
                    const float y = float(logits[(row * DraftRows + step) * Vocab + col]) + float(bf16(delta[r]));
                    local[r] = markov::better(local[r], {y, id});
                }
            }
        }
#pragma unroll
        for (int r = 0; r < PerLane; ++r)
            if (depth + 4 * r < Sources) winners[depth + 4 * r][tid / 64 * 16 + lane % 16] = local[r];
        __syncthreads();
        for (int r = tid / 64; r < Sources; r += Threads / 64) {
            const auto best = markov::wave_best(winners[r][lane]);
            if (!lane) partials[r * Blocks + b] = best;
        }
        grid.sync(sample + kp::LocalBest);
        if constexpr (Multi) {
            // The draft FFN has released the expert mailbox. Keep distinct
            // slots per step so a faster peer cannot replace an unread vote.
            constexpr int R = ep::Ranks;
            static_assert(sizeof(ep::Mailbox::output) >= DraftRows * R * R * sizeof(markov::Best));
            auto votes = [&](int dest) {
                return reinterpret_cast<markov::Best*>(ep::peer(ex, dest)->output) + step * R * R;
            };
            if (b < R) {
                for (int r = tid / 64; r < R; r += Threads / 64) {
                    const auto* row = partials + r * Blocks;
                    auto v = row[lane];
                    if (lane + 64 < Blocks) v = markov::better(v, row[lane + 64]);
                    v = markov::wave_best(v);
                    if (!lane) {
                        votes(b)[ex.rank * R + r] = v;
                        __threadfence_system();
                    }
                }
                __syncthreads();
                if (!tid) ep::publish(&ep::peer(ex, b)->draft_vote[step][ex.rank].ready, epoch);
            }
            if (b == R && tid < R)
                ep::wait(ex, &ex.local->draft_vote[step][tid].ready, epoch, tid, 2);
            grid.sync(sample + kp::Vote, b <= R);
            if (ep::acquire(&ex.local->stopped)) return;
            auto best = votes(ex.rank)[lane];
#pragma unroll
            for (int off = 32; off >= R; off /= 2)
                best = markov::better(best, {__shfl_xor(best.score, off), __shfl_xor(best.id, off)});
            token = best.id;
            if (ex.tokens && !b && tid == ex.rank) a.tokens[step] = token;
            if (step + 1 < DraftRows) grid.boundary(sample + kp::GlobalBest);
            continue;
        }
        // Every rank publishes its local winner to all peers. Use a separate
        // epoch flag per step so a fast peer cannot overwrite a pending vote.
        if (b < ep::Ranks && tid < 64) {
            auto best = partials[tid];
            if (tid + 64 < Blocks) best = markov::better(best, partials[tid + 64]);
            best = markov::wave_best(best);
            if (!tid) {
                auto& v = ep::peer(ex, b)->draft_vote[step][ex.rank];
                v.score = best.score;
                v.id = best.id;
                __threadfence_system();
                ep::publish(&v.ready, epoch);
            }
        }
        const auto* votes = ex.local->draft_vote[step];
        if (b == ep::Ranks && tid < ep::Ranks)
            ep::wait(ex, &votes[tid].ready, epoch, tid, 2);
        grid.sync(sample + kp::Vote, b <= ep::Ranks);
        if (ep::acquire(&ex.local->stopped)) return;
        markov::Best best{-INFINITY, markov::Vocab};
        if (lane < ep::Ranks) best = {votes[lane].score, votes[lane].id};
        token = markov::wave_best(best).id;
        if (ex.tokens && !b && !tid) a.tokens[step] = token;
        if (step + 1 < DraftRows) grid.boundary(sample + kp::GlobalBest);
    }
}

// Each peer receives only the visible SWA rows (including the five new
// rows), their original scales, and the quantized low-rank query.
__device__ void draft_multicast(const DraftStack& a, const DraftStage& stage) {
    const auto& ex = stage.ffn.exchange;
    const int dest = blockIdx.x % ep::Ranks;
    if (ex.rank == dest) return;
    auto* to = ep::peer(ex, dest);
    const auto& d = a.scratch->k3;
    const auto& f = stage.attention.front;
    const int length = d.cache.length;
    constexpr int Stride = Blocks / ep::Ranks * Threads;
    constexpr int Scales = DraftPage * CacheDataBytes, Words = CacheDataBytes / sizeof(uint4);
    static_assert(Blocks % ep::Ranks == 0 && Stride >= DraftRows * front::QRank / sizeof(uint4));
    static_assert(CacheDataBytes % sizeof(uint4) == 0 && CacheScaleBytes == sizeof(uint64_t));
    const int tid = blockIdx.x / ep::Ranks * Threads + threadIdx.x;
    for (int i = tid; i < length * Words; i += Stride)
        reinterpret_cast<uint4*>(to->draft.page)[i] = reinterpret_cast<const uint4*>(d.cache.page)[i];
    if (tid < length) {
        reinterpret_cast<uint64_t*>(to->draft.page + Scales)[tid] =
            reinterpret_cast<const uint64_t*>(d.cache.page + Scales)[tid];
        to->draft.indices[tid] = d.cache.indices[tid];
    }
    if (tid < DraftRows * front::QRank / sizeof(uint4))
        reinterpret_cast<uint4*>(to->latent_q)[tid] = reinterpret_cast<const uint4*>(f.qr_q)[tid];
    if (tid < DraftRows) {
        to->latent_scale[tid] = f.qr_scale[tid];
        to->positions[tid] = d.positions[tid];
    }
    if (!tid) to->draft.length = length;
    __threadfence_system();
}

template <typename Grid>
__device__ __forceinline__ void draft_local_heads(const DraftStage& stage, Grid grid, DraftStorage& lds) {
    constexpr int Heads = sparse::Heads / ep::Ranks;
    constexpr int Tiles = dense::GroupDim / front::MatrixColumns;
    constexpr int Used = DraftRows * dense::GroupDim;
    static_assert(Heads * sparse::Dim == dense::GroupDim && Heads * DraftRows <= sparse::Heads);
    static_assert(Tiles < dense::Waves);
    const int rank = stage.ffn.exchange.rank;
    const auto& f = stage.attention.front;
    const auto& proj = stage.attention.project;
    auto read = stage.attention.read;
    const int tile = dense::wave_index(), lane = threadIdx.x % front::WaveSize;
    // The five positions see the same SWA window. Pack 5 x 8 heads into
    // one 64-head split and zero the unused lanes with the remaining waves.
    if (tile < Tiles) {
        const int col = tile * front::MatrixColumns;
        front::project_verify_tiles<front::QRank, 1, true, DraftRows>(
            f.wqb, rank * dense::GroupDim + col, f.qr_q, f.qr_scale, f.q + col, dense::GroupDim, lane, true, f.swa);
    } else {
        for (int i = Used + (tile - Tiles) * front::WaveSize + lane; i < sparse::Heads * sparse::Dim;
             i += (dense::Waves - Tiles) * front::WaveSize)
            f.q[i] = bf16(0.f);
    }
    grid.sync(kp::Query);
    read.tokens = 1;
    const bool worked = sparse::split_impl<true>(read, 1, read.splits, lds.split);
    grid.sync(kp::MlaSplit, worked);
    int parts[DraftRows];
    const int count = sparse::tiles(read.swa, 0);
#pragma unroll
    for (int t = 0; t < DraftRows; ++t) parts[t] = count;
    read.tokens = DraftRows;
    read.sink += rank * Heads;
    sparse::combine<32, Heads>(read, [&](int h, int col, auto values) {
        // Restore the token index for inverse RoPE before the grouped projection.
        dense::inverse_rope(proj, h / Heads * sparse::Heads + h % Heads, col, values,
                            proj.rotated + h * dense::HeadDim + col);
    }, parts);
    grid.sync(kp::MlaCombine);
}

template <typename Grid>
__device__ __forceinline__ bool draft_output_tp(const DraftStage& stage, Grid grid, DraftStorage& lds) {
    const auto& ex = stage.ffn.exchange;
    const auto& p = stage.attention.project;
    // WO_A shards write disjoint columns to the source. Quantize the
    // complete latent there, then return the WO_B shards in the same mailbox.
    auto& owner = ep::peer(ex, ex.source)->wo;
    auto& local = ex.local->wo;
    const int b = blockIdx.x;
    dense::grouped_bf16<true>(p.rotated, p.weight_a, owner.latent, DraftRows, lds.wo, ex.rank);
    __threadfence_system();
    grid.sync(kp::WoA, b < dense::Rank / dense::Tile, [&] {
        ep::publish_and_wait(ex, &ep::Mailbox::wo_a_done, 4, true);
    });
    if (ep::acquire(&ex.local->stopped)) return false;
    const bool send = b < ex.tokens * ep::Ranks;
    if (send) {
        const int t = b / ep::Ranks;
        auto& dest = ep::peer(ex, b % ep::Ranks)->wo;
        quantize_row<dense::Latent>(owner.latent + t * dense::Latent, dest.q + t * dense::Latent, dest.scale + t, true);
        __threadfence_system();
    }
    if (ex.tokens) cooperative_groups::this_grid().sync();
    ep::projection_input(ex, &ep::Mailbox::wo_b_input, 6);
    grid.sync(kp::WoQuant, send || b == Blocks - 1);
    if (ep::acquire(&ex.local->stopped)) return false;
    dense::parallel_wo_b(p.weight_b, local.q, local.scale, owner.attn, ex.rank, DraftRows,
                         lds.wo, local.partial, [] { cooperative_groups::this_grid().sync(); return true; });
    __threadfence_system();
    grid.sync(kp::WoB, true, [&] { ep::publish_and_wait(ex, &ep::Mailbox::wo_b_done, 10, true); });
    return !ep::acquire(&ex.local->stopped);
}

// Instantiate each layer at a fixed offset. The gfx936 compiler otherwise
// spills vector registers in the fused attention and expert stages.
template <int Index, bool Profile>
__device__ __forceinline__ bool draft_layer(const DraftStack& a, bool source, DraftStorage& lds,
                                           const int* swa = nullptr) {
    const auto& stage = a.stages[Index];
    const DraftGrid<Profile> layer{a.timeline, kp::PrepareCount + Index * kp::LayerCount};
    // All ranks enter the layer before the source reuses their EP output buffers.
    const auto& ex = stage.ffn.exchange;
    ep::start_epoch(ex);
    if (source) {
        const auto& data = a.scratch->k3;
        if (!swa) draft_gather(a, Index, data.prefix, data.cache.length - DraftRows);
        if constexpr (Profile)
            layer.boundary(kp::Prefix, blockIdx.x == Blocks - 1 ||
                           int(blockIdx.x) < a.scratch->k3.cache.length - DraftRows);
        draft_front(stage.attention.front, layer, &ex, &stage.attn_mix);
        if (ep::acquire(&ex.local->stopped)) return false;
        if (swa) {
            // The standalone proposal writes the scheduler's five SWA slots.
            // Gather the entire window after the KV writes become visible.
            draft_gather(a, Index, swa, data.cache.length);
            cooperative_groups::this_grid().sync();
        }
        draft_multicast(a, stage);
        cooperative_groups::this_grid().sync();
    } else {
        layer.sync(kp::Prefix, blockIdx.x == Blocks - 1);
        ep::projection_input(ex, &ep::Mailbox::wo_a_input, 2);
        layer.sync(kp::InputQuant, blockIdx.x == Blocks - 1);
        if (ep::acquire(&ex.local->stopped)) return false;
        layer.sync(kp::Qkv, draft_mix_job(ex, stage.attn_mix, lds.mix, blockIdx.x));
    }
    ep::projection_input(ex, &ep::Mailbox::query_ready, ep::QkvInputWait);
    if (!source) {
        layer.sync(kp::Latent, blockIdx.x == Blocks - 1);
        if (ep::acquire(&ex.local->stopped)) return false;
    }
    draft_local_heads(stage, layer, lds);
    if (!draft_output_tp(stage, layer, lds)) return false;
    if (source) {
        draft_post(stage.attn_mix, layer, kp::AttnPartials, ex.local->draft_projection);
        layer.sync(kp::AttnNorm);
    } else layer.skip(kp::AttnPartials, kp::AttnNorm);
    if (!run_draft_ffn<true>(stage.ffn, layer, lds, stage.gate, &a.scratch->k3.router[0][0],
                              &stage.ffn_mix)) return false;
    if (source) {
        layer.sync(kp::Combine);
        draft_post(stage.ffn_mix, layer, kp::FfnPartials, ex.local->draft_projection);
        if (stage.ffn_mix.norm_weight) layer.sync(kp::FfnNorm);
        else {
            layer.sync(kp::FfnPost);
            layer.skip(kp::FfnNorm, kp::FfnNorm);
        }
    } else layer.skip(kp::Combine, kp::FfnNorm);
    return true;
}

// With multiple DP owners the three DSpark layers keep attention and mHC
// local. Idle ranks still serve their EP shards in every FFN exchange.
template <bool Profile>
__device__ void draft_multi(const DraftStack& a, bool source, DraftStorage& lds) {
    for (int i = 0; i < DraftStages; ++i) {
        const auto& stage = a.stages[i];
        const DraftGrid<Profile> layer{a.timeline, kp::PrepareCount + i * kp::LayerCount};
        if (source) {
            const auto& data = a.scratch->k3;
            draft_gather(a, i, data.prefix, data.cache.length - DraftRows);
            layer.sync(kp::Prefix, int(blockIdx.x) < data.cache.length - DraftRows);
            draft_attention_local(stage.attention, lds, layer);
            layer.sync(kp::WoB);
            draft_boundary_local(stage.attn_mix, lds.mix, layer, kp::AttnPartials);
            layer.sync(kp::AttnNorm);
        } else layer.skip(kp::Prefix, kp::AttnNorm);
        if (!run_draft_ffn(stage.ffn, layer, lds, stage.gate, &a.scratch->k3.router[0][0])) return;
        if (source) {
            layer.sync(kp::Combine);
            draft_boundary_local(stage.ffn_mix, lds.mix, layer, kp::FfnPartials);
            if (stage.ffn_mix.norm_weight) layer.sync(kp::FfnNorm);
            else {
                layer.sync(kp::FfnPost);
                layer.skip(kp::FfnNorm, kp::FfnNorm);
            }
        } else layer.skip(kp::Combine, kp::FfnNorm);
    }
    const DraftGrid<Profile> grid{a.timeline};
    draft_head<true>(a, grid);
}

template <bool Profile, bool Multi = false>
__global__ __launch_bounds__(Threads) void dsv41_k3(DraftStack a) {
    __shared__ DraftStorage lds;
    galaxyprof::begin<Profile, kp::Count>(a.timeline);
    const DraftGrid<Profile> grid{a.timeline};
    const bool source = a.stages[0].ffn.exchange.tokens != 0;
    if (source) draft_prepare(a, grid);
    else grid.skip(kp::Verify, kp::CommitStore);
    if constexpr (Multi) {
        draft_multi<Profile>(a, source, lds);
        galaxyprof::set_flags<Profile, kp::Count>(a.timeline, kp::Multi);
    } else {
        static_assert(DraftStages == 3);
        if (!draft_layer<0, Profile>(a, source, lds) || !draft_layer<1, Profile>(a, source, lds) ||
            !draft_layer<2, Profile>(a, source, lds)) return;
        draft_head(a, grid);
        galaxyprof::set_flags<Profile, kp::Count>(a.timeline, kp::Sharded);
    }
    galaxyprof::end<Profile, kp::Count>(a.timeline);
}

struct DraftBlock {
    DraftStack stack;
    const int *indices, *length;
};

__global__ __launch_bounds__(Threads) void dsv41_dspark_draft_tp8(DraftBlock block) {
    __shared__ DraftStorage lds;
    const auto& a = block.stack;
    const bool source = a.stages[0].ffn.exchange.tokens != 0;
    if (source) {
        auto& data = a.scratch->k3;
        if (!blockIdx.x) {
            draft_window(data.cache, min(ep::DraftCache::Width, max(0, *block.length)));
            if (threadIdx.x < DraftRows) data.positions[threadIdx.x] = a.positions[threadIdx.x];
        }
        cooperative_groups::this_grid().sync();
    }
    if (!draft_layer<0, false>(a, source, lds, block.indices) ||
        !draft_layer<1, false>(a, source, lds, block.indices)) return;
    draft_layer<2, false>(a, source, lds, block.indices);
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
    if (shared_expert_tp8) {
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

DraftAttention draft_attention_args(const at::Tensor& x, const int64_t* positions, at::TensorList w,
                                    const int* slots, const sparse::Cache& cache, double scale,
                                    bf16* output, Scratch* s) {
    constexpr auto B = at::kBFloat16, F = at::kFloat;
    constexpr int M = DraftRows, Q = front::QRank, D = sparse::Dim, N = sparse::Heads * D;
    TORCH_CHECK(x.is_cuda() && w.size() == 13 && cache.page_size == DraftPage && w[8].dim() == 2,
                "Invalid gfx936 DSpark attention operands");
    auto check = [&](const at::Tensor& t, at::ScalarType dt, at::IntArrayRef shape) {
        dense::check(x, t, dt, shape);
    };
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
    const int splits = (cache.width + sparse::Keys - 1) / sparse::Keys;
    TORCH_CHECK(splits > 0 && splits <= sparse::MaxSplits, "Invalid DSpark SWA width");
    auto& f = s->draft;
    const auto projection = [&](int i) { return Projection{w[i].data_ptr(), w[i + 1].data_ptr()}; };
    return {
        {bf(x), projection(0), projection(2), projection(4), bf(w[6]), bf(w[7]),
         f.q, nullptr, f.qr, f.raw, f.input, f.scale, f.input, f.quant, f.scale, f.qr_scale,
         M, N, true, true, true, nullptr,
         {positions, w[8].data_ptr<float>(), slots, const_cast<uint8_t*>(cache.pages),
          cache.page_stride, cache.page_count, cache.page_size, int(w[8].size(0)), true}},
        {f.q, w[9].data_ptr<float>(), cache, {}, float(scale), s->mla_lse, s->mla_value, s->mla, M, splits},
        {bf(w[10]), projection(11), positions, w[8].data_ptr<float>(), M, int(w[8].size(0)),
         true, s->rotated, s->latent, output, s->latent_q, s->latent_scale},
    };
}

void launch_draft_attention(const at::Tensor& x, const at::Tensor& positions, at::TensorList w,
                            const at::Tensor& slots, at::TensorList swa, int64_t page, double scale,
                            const at::Tensor& y, const at::Tensor& scratch) {
    dense::check(x, x, at::kBFloat16, {DraftRows, Hidden});
    dense::check(x, y, at::kBFloat16, {DraftRows, Hidden});
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    dense::check(x, positions, at::kLong, {DraftRows});
    dense::check(x, slots, at::kInt, {DraftRows});
    const auto cache = prepare_cache(x, swa, int(page), 584);
    auto a = draft_attention_args(x, positions.data_ptr<int64_t>(), w, slots.data_ptr<int>(), cache, scale, bf_out(y),
                                  static_cast<Scratch*>(scratch.data_ptr()));
    launch(x, dsv41_dspark_attention, a);
}

DraftFFN draft_ffn_args(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& bias,
                        const at::Tensor& activation, at::TensorList w, const at::Tensor& peers,
                        const at::Tensor& local, Scratch* s, int64_t rank, int64_t source, int64_t timeout,
                        double scale, const bf16* input, bf16* output, bool shared_tp = false) {
    TORCH_CHECK(x.is_cuda() && rank >= 0 && rank < ep::Ranks && source >= -1 && source < ep::Ranks && timeout > 0,
                "Invalid gfx936 DSpark EP operands");
    const int m = (rank == source || (source == -1 && x.numel())) ? DraftRows : 0;
    dense::check(x, x, at::kBFloat16, {m, Hidden});
    dense::check(x, gate, at::kBFloat16, {DraftExperts, Hidden});
    dense::check(x, bias, at::kFloat, {DraftExperts});
    dense::check(x, activation, at::kFloat, {65536});
    check_experts(x, w, DraftLocal, shared_tp);
    dense::check(x, peers, at::kLong, {ep::Ranks});
    dense::check(x, local, at::kByte, {sizeof(ep::Mailbox)});
    auto* box = reinterpret_cast<ep::Mailbox*>(local.data_ptr());
    return {
        {peers.data_ptr<int64_t>(), box, nullptr, bias.data_ptr<float>(), nullptr, nullptr, nullptr,
         input, output, s->dispatched, s->dispatched_scale, s->scores, s->routes, s->counts,
         s->return_rows, int(rank), int(source), m, 0, false, false, false, false, false, float(scale), uint64_t(timeout)},
        routed_args(w, s, box), shared_args(w, s, input, m),
        activation.data_ptr<float>(), s->latent_q, s->latent_scale,
    };
}

void launch_draft_ffn(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& bias,
                      const at::Tensor& activation, at::TensorList w,
                      const at::Tensor& peers, const at::Tensor& local, const at::Tensor& scratch,
                      int64_t rank, int64_t source, int64_t timeout, double scale, const at::Tensor& y) {
    dense::check(x, y, at::kBFloat16, x.sizes());
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    auto a = draft_ffn_args(x, gate, bias, activation, w, peers, local, static_cast<Scratch*>(scratch.data_ptr()),
                            rank, source, timeout, scale, bf(x), bf_out(y));
    const auto scores = x.numel() ? at::mm(x, gate.t()) : at::Tensor();
    if (scores.defined()) a.exchange.router = bf(scores);
    launch(x, dsv41_dspark_ffn, a);
}

hc::Args draft_mix_args(const at::Tensor& x, at::TensorList weights, const at::Tensor* norm,
                        double eps, double hc_eps, int64_t iters, double norm_eps,
                        Scratch* s, bf16* residual, bf16* layer_out, bf16* mixed) {
    dense::check(x, weights[0], at::kFloat, {hc::Mix, MixWidth});
    dense::check(x, weights[1], at::kFloat, {3});
    dense::check(x, weights[2], at::kFloat, {hc::Mix});
    if (norm) dense::check(x, *norm, at::kBFloat16, {Hidden});
    hc::Args a{};
    a.attn = s->k3.branch;
    a.residual = residual;
    a.layer_out = layer_out;
    a.mix_input = mixed;
    a.fn = weights[0].data_ptr<float>();
    a.scale = weights[1].data_ptr<float>();
    a.base = weights[2].data_ptr<float>();
    a.stats = s->hc_stats;
    a.norm_weight = norm ? bf(*norm) : nullptr;
    a.norm_eps = norm_eps;
    a.eps = eps;
    a.hc_eps = hc_eps;
    a.iters = iters;
    return a;
}

void prepare_draft_layers(DraftStack& a, const at::Tensor& x, at::TensorList caches, at::TensorList attention,
                          at::TensorList experts, at::TensorList mixes, at::ArrayRef<double> params,
                          at::IntArrayRef iters, const at::Tensor& activation, const at::Tensor& peers,
                          const at::Tensor& local, int64_t rank, int64_t source, int64_t timeout,
                          const int* slots = nullptr) {
    constexpr int AttnWeights = 13, ExpertWeights = 10, MixWeights = 8, Params = 8;
    const bool owner = rank == source || (source == -1 && x.numel());
    TORCH_CHECK(experts.size() == DraftStages * ExpertWeights && params.size() == DraftStages * Params + 2 &&
                attention.size() == DraftStages * AttnWeights && mixes.size() == DraftStages * MixWeights &&
                (!owner || (caches.size() == DraftStages && iters.size() == DraftStages * 2)),
                "Invalid gfx936 draft stack weights or metadata");
    auto* s = a.scratch;
    auto& data = s->k3;
    for (int i = 0; i < DraftStages; ++i) {
        auto& stage = a.stages[i];
        const auto ffn = experts.slice(i * ExpertWeights, ExpertWeights);
        const auto p = params.slice(i * Params, Params);
        stage.ffn = draft_ffn_args(x, ffn[0], ffn[1], activation, ffn.slice(2), peers, local, s,
                                    rank, source, timeout, p[1], data.input[0], data.branch, source >= 0);
        stage.gate = bf(ffn[0]);
        auto* box = stage.ffn.exchange.local;
        const auto& cache = owner ? data.cache : box->draft;
        // The single-source grid flattens all five queries into one head
        // group. Local attention uses five rows sharing the same index list.
        const int* lengths = source < 0 ? data.lengths : &cache.length;
        const sparse::Cache page{cache.page, cache.indices, lengths, sizeof(cache.page), 0,
                                 DraftPage, 1, ep::DraftCache::Width, CacheDataBytes + CacheScaleBytes};
        stage.attention = draft_attention_args(x, owner ? data.positions : box->positions,
                                               attention.slice(i * AttnWeights, AttnWeights),
                                               data.block, page, p[0], data.branch, s);
        if (!owner) {
            auto projection = [&](hc::Args& mix, const at::Tensor& fn) {
                dense::check(x, fn, at::kFloat, {hc::Mix, MixWidth});
                mix.fn = fn.data_ptr<float>();
                mix.residual = box->draft_residual;
            };
            projection(stage.attn_mix, mixes[i * MixWeights]);
            projection(stage.ffn_mix, mixes[i * MixWeights + 4]);
            stage.attention.front.qr_q = box->latent_q;
            stage.attention.front.qr_scale = box->latent_scale;
            continue;
        }
        const auto& c = caches[i];
        TORCH_CHECK(c.device() == x.device() && c.is_contiguous() && c.dim() == 2 &&
                    c.size(1) >= 584 * DraftPage && c.element_size() == 1, "Invalid DSpark SWA page");
        auto& front = stage.attention.front;
        front.input = data.input[1];
        a.commit.kv[i] = front.wkv;
        a.commit.norm[i] = front.kv_norm;
        a.commit.store[i] = {a.positions, front.swa.frequencies, slots ? slots : data.slots,
                             static_cast<uint8_t*>(c.data_ptr()), c.stride(0), int(c.size(0)),
                             DraftPage, front.swa.max_position, true};
        if (slots) front.swa = a.commit.store[i];
        const auto weights = mixes.slice(i * MixWeights, MixWeights);
        const bool last = i == DraftStages - 1;
        stage.attn_mix = draft_mix_args(x, weights, &weights[3], p[2], p[3], iters[i * 2], p[4], s,
                                        data.residual[1], data.residual[0], data.input[0]);
        if (source >= 0) stage.attn_mix.attn = box->wo.attn;
        const auto* next_norm = last ? nullptr : &mixes[(i + 1) * MixWeights + 7];
        stage.ffn_mix = draft_mix_args(x, weights.slice(4), next_norm, p[5], p[6], iters[i * 2 + 1],
                                       last ? 0. : params[(i + 1) * Params + 7], s, data.residual[0],
                                       data.residual[1], last ? bf_out(x) : data.input[1]);
    }
}

void launch_draft_tp8(const at::Tensor& x, at::TensorList state, at::TensorList caches,
                      at::TensorList attention, at::TensorList experts, at::TensorList mixes,
                      at::ArrayRef<double> params, at::IntArrayRef iters, const at::Tensor& activation,
                      const at::Tensor& peers, const at::Tensor& local, const at::Tensor& scratch,
                      int64_t rank, int64_t source, int64_t timeout) {
    TORCH_CHECK(source >= 0 && source < ep::Ranks, "Invalid single-source draft rank");
    dense::check(x, x, at::kBFloat16, {rank == source ? DraftRows : 0, Hidden});
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    DraftBlock block{};
    auto& a = block.stack;
    a.scratch = static_cast<Scratch*>(scratch.data_ptr());
    if (rank == source) {
        TORCH_CHECK(state.size() == 6, "Expected draft residual, input, positions and SWA metadata");
        dense::check(x, state[0], at::kBFloat16, {DraftRows, hc::Copies, Hidden});
        dense::check(x, state[1], at::kBFloat16, {DraftRows, Hidden});
        dense::check(x, state[2], at::kLong, {DraftRows});
        dense::check(x, state[3], at::kInt, {DraftRows});
        dense::check(x, state[4], at::kInt, {ep::DraftCache::Width});
        dense::check(x, state[5], at::kInt, {1});
        a.positions = state[2].data_ptr<int64_t>();
        block.indices = state[4].data_ptr<int>();
        block.length = state[5].data_ptr<int>();
    }
    prepare_draft_layers(a, x, caches, attention, experts, mixes, params, iters, activation,
                         peers, local, rank, source, timeout, rank == source ? state[3].data_ptr<int>() : nullptr);
    if (rank == source) {
        a.stages[0].attn_mix.residual = bf_out(state[0]);
        a.stages[0].attention.front.input = bf(state[1]);
    }
    launch(x, dsv41_dspark_draft_tp8, block);
}

void launch_k3(const at::Tensor& x, at::TensorList state, at::TensorList outputs,
               at::TensorList caches, at::TensorList attention, at::TensorList experts, at::TensorList mixes,
               at::ArrayRef<double> params, at::IntArrayRef iters, const at::Tensor& activation,
               const at::Tensor& head, const at::Tensor& embedding, const at::Tensor& weight,
               const at::Tensor& peers, const at::Tensor& local, const at::Tensor& scratch,
               int64_t rank, int64_t source, int64_t timeout, int64_t mask,
               const std::optional<at::Tensor>& timeline) {
    const bool multi = source == -1;
    const bool owner = rank == source || (multi && x.numel());
    dense::check(x, x, at::kBFloat16, {owner ? DraftRows : 0, Hidden});
    dense::check(x, scratch, at::kByte, {sizeof(Scratch)});
    dense::check(x, head, at::kBFloat16, {DraftVocab / 16, Hidden / 16, 256});
    dense::check(x, embedding, at::kBFloat16, {markov::Vocab, markov::Dim});
    dense::check(x, weight, at::kBFloat16, {markov::Vocab, markov::Dim});
    TORCH_CHECK(!owner || ((state.size() == 15 || state.size() == 16) && outputs.size() == 10),
                "Invalid gfx936 K3 weights or metadata");
    auto* s = static_cast<Scratch*>(scratch.data_ptr());
    DraftStack a{};
    a.scratch = s;
    a.head = bf(head);
    a.markov_embedding = static_cast<const markov::Short4*>(embedding.data_ptr());
    a.markov_weight = static_cast<const markov::Short4*>(weight.data_ptr());
    if (owner) {
        auto index = [&](const at::Tensor& v) {
            TORCH_CHECK(v.device() == x.device() && v.is_contiguous() &&
                        (v.scalar_type() == at::kInt || v.scalar_type() == at::kLong), "Invalid K3 index");
            return DraftIndices{v.data_ptr(), v.scalar_type() == at::kLong};
        };
        dense::check(x, state[0], at::kLong, {Rows, 1});
        dense::check(x, state[1], at::kLong, {Rows});
        dense::check(x, state[2], at::kLong, {Rows});
        dense::check(x, state[3], at::kLong, {Rows});
        dense::check(x, state[4], at::kBFloat16, {Rows, Hidden});
        dense::check(x, state[5], at::kBFloat16, {Hidden});
        dense::check(x, state[6], at::kBFloat16, {markov::Vocab, Hidden});
        dense::check(x, state[7], at::kBFloat16, {Hidden});
        dense::check(x, state[13], at::kInt, {1});
        dense::check(x, state[14], at::kFloat, {1, 1});
        TORCH_CHECK(state[8].dim() == 2 && state[9].dim() == 1 && state[10].numel() == 1 &&
                    state[12].dim() == 2 && mask >= 0 && mask < markov::Vocab, "Invalid K3 decode metadata");
        a.top = state[0].data_ptr<int64_t>();
        a.ids = state[1].data_ptr<int64_t>();
        a.positions = state[2].data_ptr<int64_t>();
        a.locations = state[3].data_ptr<int64_t>();
        a.projected = bf(state[4]);
        a.main_norm = bf(state[5]);
        a.embedding = bf(state[6]);
        a.head_norm = bf(state[7]);
        a.table = index(state[8]);
        a.stride = state[8].stride(0);
        a.mapping = index(state[9]);
        a.request = index(state[10]);
        if (state[11].numel()) a.valid = index(state[11]);
        a.history = index(state[12]);
        a.history_width = state[12].size(1);
        a.history_stride = state[12].stride(0);
        a.top_k = state[13].data_ptr<int>();
        a.temperature = state[14].data_ptr<float>();
        if (state.size() == 16) {
            dense::check(x, state[15], at::kInt, {1});
            a.simulated = state[15].data_ptr<int>();
        }
        a.mask = int(mask);
        a.draft_hidden = bf_out(x);
        a.commit.x = s->mix;
        a.commit.scratch = s;
        for (int i = 0; i < 10; ++i) {
            const int n = i == 5 ? Rows : (i == 6 || i == 7 ? DraftRows : 1);
            TORCH_CHECK(outputs[i].numel() == n && outputs[i].is_contiguous() && outputs[i].device() == x.device(),
                        "Invalid K3 output ", i);
        }
        a.correct = outputs[0].data_ptr<int>();
        a.bonus = outputs[1].data_ptr<int64_t>();
        a.trim = outputs[2].data_ptr<int>();
        a.count = outputs[3].data_ptr<int>();
        a.length = outputs[4].data_ptr<int64_t>();
        a.output = outputs[5].data_ptr<int64_t>();
        a.block = outputs[6].data_ptr<int64_t>();
        a.tokens = outputs[7].data_ptr<int64_t>();
        a.greedy = outputs[8].data_ptr<bool>();
        a.clamped = outputs[9].data_ptr<float>();
    }
    prepare_draft_layers(a, x, caches, attention, experts, mixes, params, iters, activation,
                         peers, local, rank, source, timeout);
    if (owner) {
        a.main_eps = params[params.size() - 2];
        a.head_eps = params.back();
        dense::check(x, mixes[7], at::kBFloat16, {Hidden});
        a.input_norm = bf(mixes[7]);
        a.input_eps = params[7];
    }
    if (timeline) {
        dense::check(x, *timeline, at::kLong, {Blocks, 1 + 2 * kp::Count});
        a.timeline = timeline->data_ptr<int64_t>();
    }
    if (multi) launch(x, timeline ? dsv41_k3<true, true> : dsv41_k3<false, true>, a);
    else launch(x, timeline ? dsv41_k3<true> : dsv41_k3<false>, a);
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
    const bool multi_tp = routed_expert_tp8 && source == -1;
    const bool single_tp = routed_expert_tp8 && !multi_tp;
    TORCH_CHECK(!routed_expert_tp8 || (!shared_expert_tp8 && tp_w1 && tp_s1 && tp_w3 && tp_s3 && tp_w2 && tp_s2),
                "Routed expert TP8 requires six channelwise tensors");
    TORCH_CHECK(!multi_tp || (counter && !kv_peers && !peer_k1 && (source_rows == 1 || source_rows == Rows)
                              && (m == 0 || m == source_rows)), "Invalid multi-source TP8 grid");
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
    else if ((routed_expert_tp8 && kv_peers) || (multi_tp && source_rows == Rows))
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
    if (single_tp && weights[7].scalar_type() == at::kBFloat16)
        check(weights[7], at::kBFloat16, {routed_tp8::RouterBlocks, Hidden / 32, 4, routed_tp8::RouterColumns, 8});
    else check(weights[7], weights[7].scalar_type(), {single_tp ? expert::LocalExperts : ep::Experts, Hidden});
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
    check_experts(q, experts, expert::LocalExperts, shared_expert_tp8 || single_tp, routed_expert_tp8);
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
        tp_experts = routed_tp8::checked_weights(q, *tp_w1, *tp_s1, *tp_w3, *tp_s3, *tp_w2, *tp_s2);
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
         single_tp ? mailbox->tp.scores : s->scores, multi_tp ? mailbox->prefill.weights[0] : s->routes, s->counts,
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
    if (multi_tp) {
        graph = timeline ? dsv41_k2_graph<true, false, false, false, false, true>
                         : dsv41_k2_graph<false, false, false, false, false, true>;
    } else if (routed_expert_tp8) {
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
    ep::launch_target(eager, source >= 0 || multi_tp ? graph : nullptr, a, stream, counter);
}

std::tuple<int64_t, int64_t, int64_t> sizes() {
    static_assert(sizeof(prefill_tp8::Scratch) <= sizeof(Scratch));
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
    m.def("routed_prefill(Tensor x, Tensor ids, Tensor probabilities, Tensor[] weights, int[] counts, bool prefill, "
          "Tensor peers, Tensor(a!) local, Tensor(b!) scratch, int rank, int timeout) -> Tensor");
    m.impl("routed_prefill", at::kCUDA, &prefill_tp8::launch);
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
    m.def("draft_tp8(Tensor(a!) hidden, Tensor[] state, Tensor(b!)[] caches, Tensor[] attention, "
          "Tensor[] experts, Tensor[] mixes, float[] params, int[] iters, Tensor activation, Tensor peers, "
          "Tensor(c!) local, Tensor(d!) scratch, int rank, int source, int timeout) -> ()");
    m.impl("draft_tp8", at::kCUDA, &launch_draft_tp8);
    m.def("k3(Tensor(a!) hidden, Tensor(b!)[] state, Tensor(c!)[] outputs, Tensor(d!)[] caches, "
          "Tensor[] attention, Tensor[] experts, Tensor[] mixes, float[] params, int[] iters, "
          "Tensor activation, Tensor head, Tensor embedding, Tensor weight, Tensor peers, "
          "Tensor(e!) local, Tensor(f!) scratch, int rank, int source, int timeout, int mask, "
          "Tensor(g!)? timeline=None) -> ()");
    m.impl("k3", at::kCUDA, &launch_k3);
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
