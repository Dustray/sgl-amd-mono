// SPDX-License-Identifier: Apache-2.0
// The full target front on gfx936. One resident CTA per CU, six DSpark rows.
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_cooperative_groups.h>
#include <torch/library.h>

#include "engram.h"
#include "front_tiles.h"
#include "low_ratio.h"
#include "ep_exchange.h"
#include "tp_post.h"

namespace {

using namespace dsv41_gfx936;
constexpr int MaxTokens = front::DSparkRows, H = front::Hidden, Q = front::QRank;
constexpr int RadixStart = 11, Stages = RadixStart + 4 + 1;

// A full DP batch supplies 48 rows. Reuse the mHC scratch after normalization.
struct QueryBatch {
    int8_t x[ep::Capacity][Q];
    float scale[ep::Capacity];
    int64_t positions[ep::Capacity];
};
static_assert(sizeof(QueryBatch) <= MaxTokens * (hc::Stats * sizeof(float) + H * sizeof(bf16)));

struct alignas(256) Scratch {
    union {
        struct {
            float stats[MaxTokens * hc::Stats];
            bf16 mix[MaxTokens * H];
        };
        QueryBatch batch;
    };
    int8_t xq[MaxTokens * engram::Input], qr_q[MaxTokens * Q];
    float x_scale[MaxTokens], qr_scale[MaxTokens];
    union {
        bf16 kv[MaxTokens * engram::Output];
        low::Scratch indexer;
    };
};

struct Args {
    front::Args front;
    hc::Args hc;
    low::Args low;
    const bf16* embeddings;
    Projection wkv;
    engram::Gate gate;
    bf16* aux;
    int aux_stride;
    const int64_t* peers;
    int rank;
    QueryBatch* batch;
    bool qkv_tp8, local_query;
    tp_attention::WindowArgs window;
};

__device__ inline void gather_queries(const ep::Args& ex, unsigned epoch, QueryBatch& batch, int row) {
    const int rank = row / MaxTokens, t = row % MaxTokens;
    const auto* src = ep::peer(ex, rank);
    if (!threadIdx.x) ep::wait(ex, src->qkv.input_ready + t, epoch, rank, ep::QkvInputWait);
    __syncthreads();
    if (threadIdx.x < Q / 16)
        reinterpret_cast<uint4*>(batch.x[row])[threadIdx.x] =
            reinterpret_cast<const uint4*>(src->latent_q + t * Q)[threadIdx.x];
    if (!threadIdx.x) {
        batch.scale[row] = src->latent_scale[t];
        batch.positions[row] = src->positions[t];
    }
}

// Each wave streams one 16-column weight tile once for all eight requests.
__device__ inline void project_queries(const ep::Args& ex, const front::Args& f, const QueryBatch& batch) {
    constexpr int Rows = ep::Capacity / 16, Words = Q / 16;
    const int col = threadIdx.x % 16, depth = threadIdx.x % 64 / 16;
    __shared__ bf16 fragment[ep::Capacity][64];
    const int local = threadIdx.x / 64 * 16 + col;
    const int first = ex.rank * dense::GroupDim + int(blockIdx.x) * 64;
    const int n = first + local;
    const auto* weights = static_cast<const I8x16*>(f.wqb.weight) + n * Words;
    const auto* x = reinterpret_cast<const I8x16*>(batch.x);
    front::Int4 sums[Rows]{};
#pragma unroll 4
    for (int k = 0; k < Words; k += 4) {
        const auto w = weights[k + depth];
#pragma unroll
        for (int g = 0; g < Rows; ++g) {
            const auto input = x[(g * 16 + col) * Words + k + depth];
            sums[g] = __builtin_hcu_mmac_i32_16x16x32_i8(w.lo, input.lo, sums[g]);
            sums[g] = __builtin_hcu_mmac_i32_16x16x32_i8(w.hi, input.hi, sums[g]);
        }
    }
    SwaStore swa = f.swa;
    swa.positions = batch.positions;
    const float scale = static_cast<const float*>(f.wqb.scale)[n];
#pragma unroll
    for (int i = 0; i < Rows * 4; ++i) {
        const int row = depth + 4 * i;
        const float value = float(sums[i / 4][i % 4]) * (batch.scale[row] * scale);
        bf16 result = static_cast<bf16>(value);
        if (n % front::HeadDim >= NopeDim) result = rope_query(swa, result, row, n);
        fragment[row][local] = result;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < ep::Capacity * 8; i += Threads) {
        const int r = i / 8;
        auto* dest = ep::peer(ex, r / MaxTokens)->queries + r % MaxTokens * f.query_rows + first;
        reinterpret_cast<uint4*>(dest)[i % 8] = reinterpret_cast<const uint4*>(fragment)[i];
    }
    __threadfence_system();
}

template <bool Profile, int M, bool Graph, bool EngramWkv = false, bool BatchQuery = false>
__device__ __forceinline__ void run_k1(Args& a, ep::Grid grid) {
    const int b = blockIdx.x;
    auto f = a.front;
    const auto& l = a.low;
    auto gate = a.gate;
    ep::Mailbox* mailbox = nullptr;
    const bool qkv_tp8 = Graph && !BatchQuery && a.qkv_tp8;
    constexpr bool batch_query = BatchQuery;
    if (EngramWkv || qkv_tp8 || batch_query)
        mailbox = reinterpret_cast<ep::Mailbox*>(a.peers[a.rank]);
    if constexpr (EngramWkv)
        gate.kv = mailbox->engram_kv;
    const bool signal = b == Blocks - 1;
    unsigned active = 0;
    auto finish = [&](int stage, bool worked, bool synchronize = true) {
        if constexpr (Profile) active |= unsigned(worked) << stage;
        if constexpr (Graph) {
            if constexpr (Profile) {
                if (synchronize || worked) __syncthreads();
                galaxyprof::mark_end<Profile, Stages>(f.timeline, stage);
            }
            if (signal && threadIdx.x < ep::Ranks && threadIdx.x != a.rank &&
                ((EngramWkv && stage == 1) || (qkv_tp8 && stage == 5))) {
                ep::Args exchange{};
                exchange.local = mailbox;
                exchange.peers = a.peers;
                exchange.rank = a.rank;
                exchange.timeout = grid.timeout;
                const int peer = threadIdx.x;
                const auto* remote = ep::peer(exchange, peer);
                const unsigned epoch = ep::acquire(&mailbox->epoch);
                if (stage == 1)
                    ep::wait(exchange, &remote->engram_wkv_ready, epoch, peer, ep::EngramWkvWait);
                else {
                    const auto* ready = a.window.addresses
                        ? &tp_attention::cache(a.window.addresses, a.rank)->qkv_ready[peer]
                        : &remote->qkv.output_ready;
                    ep::wait(exchange, ready, epoch + 1, peer, ep::QkvOutputWait);
                }
            }
            const bool ok = !synchronize || grid.sync(a.peers, a.rank, 30);
            galaxyprof::mark_release<Profile, Stages>(f.timeline, stage, synchronize);
            return ok;
        }
        if (synchronize) stage_barrier<Profile, Stages>(f.timeline, stage, cooperative_groups::this_grid());
        else if constexpr (Profile) {
            if (worked) __syncthreads();
            galaxyprof::mark_boundary<Profile, Stages>(f.timeline, stage);
        }
        return true;
    };

    galaxyprof::begin<Profile, Stages>(f.timeline);
    const bool local_projection = a.embeddings && !EngramWkv;
    if (local_projection && b < M)
        quantize_row<engram::Input>(a.embeddings + b * engram::Input, f.input_scratch + b * engram::Input,
                                    f.input_scale_scratch + b, false);
    if (!finish(0, local_projection && b < M, local_projection)) return;
    if (local_projection) {
        constexpr int Tiles = engram::Output / (dense::Waves * front::MatrixColumns);
        static_assert(Tiles * dense::Waves * front::MatrixColumns == engram::Output);
        const int c = (b * Threads + threadIdx.x) / front::WaveSize * Tiles * front::MatrixColumns;
        front::project_verify_tiles<engram::Input, Tiles, false, M>(
            a.wkv, c, f.input_q, f.input_scale, gate.kv + c, engram::Output,
            threadIdx.x % front::WaveSize, f.scale_product_first, f.swa);
    }
    if (!finish(1, local_projection, a.embeddings)) return;
    if (EngramWkv && ep::acquire(&mailbox->stopped)) return;
    if (a.embeddings) engram::gate(gate, M);
    if (!finish(2, a.embeddings && b < M * hc::Copies, a.embeddings)) return;

    const bool post_tp8 = M == MaxTokens && qkv_tp8 && a.window.addresses;
    ep::Args ex{};
    unsigned epoch = 0;
    if (post_tp8 || batch_query) {
        ex.local = mailbox;
        ex.peers = a.peers;
        ex.rank = ex.source = a.rank;
        ex.timeout = grid.timeout;
        epoch = ep::acquire(&mailbox->epoch) + 1;
    }
    if (post_tp8) {
        // Shared Down consumes this mailbox only in K2. K1's eight
        // producers can write disjoint columns directly into the norm input.
        a.hc.mix_input = mailbox->shared.output;
        const auto& post = tp_attention::cache(a.window.addresses, a.rank)->post;
        if (!a.hc.attn || a.aux || post.staged_epoch != epoch - 1 || post.staged != a.hc.attn) {
            tp_post::scatter(a.window.addresses, a.hc, a.aux != nullptr);
            if (!grid.sync(a.peers, a.rank, 30)) return;
        }
        const int peer = threadIdx.x;
        if (signal && peer < ep::Ranks && peer != a.rank)
            ep::publish(&tp_attention::cache(a.window.addresses, peer)->post.ready, epoch);
        if (!tp_post::compute(ex, grid, a.window.addresses, a.window.layer, epoch,
                              a.hc.residual, a.hc.fn, &a.window, &f.swa, a.hc.stats)) return;
    } else if (qkv_tp8 && M == 1) {
        if (!a.window.addresses || threadIdx.x < 64)
            hc::partials<hc::Partials::Materialize>(a.hc, a.aux, a.aux_stride);
    } else hc::partials(a.hc, a.aux, a.aux_stride);
    if (M == 1 && qkv_tp8 && a.window.addresses && threadIdx.x >= 64) {
        const int i = 1 + b + (int(threadIdx.x / 64) - 1) * Blocks;
        tp_attention::history(a.window, f.swa, a.rank, i);
    }
    // For a sharded post each consumer waits for its own inputs. The
    // next grid barrier joins all statistics before the mHC reduction.
    if (!finish(3, true, !post_tp8)) return;
    auto* raw_out = f.qkv_raw;
    if (qkv_tp8) {
        f.input_q = f.input_scratch = mailbox->qkv.input;
        f.input_scale = f.input_scale_scratch = mailbox->qkv.scale;
        f.qkv_raw = mailbox->qkv.raw;
    }
    hc::normalize(a.hc, f.input_scratch, f.input_scale_scratch);
    const bool gather = post_tp8 && b >= M;
    if (gather) tp_post::gather(ex, a.window.addresses, epoch, a.hc, a.aux, a.aux_stride);
    if (qkv_tp8 && b < M) {
        __threadfence_system();
        __syncthreads();
        const int peer = threadIdx.x;
        if (peer < ep::Ranks && peer != a.rank) {
            auto* remote = reinterpret_cast<ep::Mailbox*>(a.peers[peer]);
            ep::publish(&remote->qkv.input_ready[b], ep::acquire(&mailbox->epoch) + 1);
        }
    } else if (qkv_tp8 && M == 1) {
        hc::partials<hc::Partials::Stats>(a.hc);
    }
    // The sharded path reduces mHC logits alongside QKV, then runs
    // Sinkhorn while the other CTAs prepare the query latent.
    constexpr int ProjectionBlocks = Blocks - MaxTokens;
    constexpr int MixBlock = M == 1 ? 3 : 2 * M;
    // Without QKV sharding the middle CTAs are free during normalization.
    // Match two history keys per CTA while the last CTAs reduce mHC logits.
    constexpr int HistoryBlocks = tp_attention::Window / 2;
    static_assert(M + HistoryBlocks <= ProjectionBlocks);
    const bool history = !qkv_tp8 && a.window.addresses && b >= M && b < M + HistoryBlocks;
    if (history && threadIdx.x < 128)
        tp_attention::history(a.window, f.swa, a.rank, 1 + 2 * (b - M) + threadIdx.x / 64);
    const int t = b - (qkv_tp8 ? MixBlock : ProjectionBlocks);
    const bool mix = t >= 0 && t < M;
    float v = mix && !qkv_tp8 ? hc::logits(a.hc, t) : 0.f;
    if (!finish(4, b < M || history || gather || (qkv_tp8 ? M == 1 : mix))) return;
    if (post_tp8 && ep::acquire(&mailbox->stopped)) return;
    if (qkv_tp8) {
        const front::QkvShard<ep::Ranks, M> shard(f.wqa, f.wkv, a.rank, mix);
        if (mix) v = hc::logits(a.hc, t);
        shard.project(f.input_q, f.input_scale, f.qkv_raw);
    } else if (b < ProjectionBlocks) front::project_a<ProjectionBlocks, M>(f, true);
    else if (mix) hc::sinkhorn(a.hc, t, v);
    if (!finish(5, qkv_tp8 || mix || b < ProjectionBlocks)) return;
    if (qkv_tp8 && ep::acquire(&mailbox->stopped)) return;
    const bool score = l.ratio && low::scoring(l, M - 1);
    if ((qkv_tp8 && a.window.addresses) || batch_query) {
        f.qr_q = mailbox->latent_q;
        f.qr_scale = mailbox->latent_scale;
    }
    // Reserve the first eight CTAs for the eight SWA destinations. For
    // indexed layers the last eight CTAs cover the 32 index tiles.
    constexpr int Waves = Threads / front::WaveSize, QueryBlocks = Blocks - ep::Ranks;
    constexpr int QueryTiles = dense::GroupDim / front::MatrixColumns;
    static_assert(QueryBlocks * Waves == QueryTiles + tp_attention::IndexTiles);
    const int group = b - ep::Ranks, wave_id = threadIdx.x / front::WaveSize;
    const int tile = !post_tp8 ? dense::wave_index() :
                     score ? group * Waves + wave_id : group + wave_id * QueryBlocks;
    const bool index_tile = post_tp8 && score && tile >= QueryTiles;
    const bool prefetch = post_tp8 && group >= 0 && (tile < QueryTiles || index_tile);
    const int col = a.rank * dense::GroupDim + tile * front::MatrixColumns;
    const int index_col = (a.rank * tp_attention::IndexTiles + tile - QueryTiles) * front::MatrixColumns;
    front::QueryWeights<8> query_weights;
    if (prefetch) query_weights.prefetch(index_tile ? l.wq : f.wqb, index_tile ? index_col : col);
    if (qkv_tp8 && b < 2 * M && b % 2 == 0) {
        const int row = b / 2;
        if (a.window.addresses && threadIdx.x == 0) mailbox->positions[row] = rope_position(f.swa, row);
        front::decode_latent(f, row);
        if (a.window.addresses) {
            // Peers can start WQ_B while this rank finishes the SWA row
            // and Sinkhorn. Use their existing pre-WQ_B grid barrier.
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x < ep::Ranks && threadIdx.x != a.rank) {
                auto* dst = tp_attention::cache(a.window.addresses, threadIdx.x);
                if (row == 0) dst->score = score;
                ep::publish(&dst->latent_ready[row], ep::acquire(&mailbox->epoch) + 1);
            }
        }
    } else front::latent<true>(f);
    const bool receive = batch_query && b >= 2 * M && b < 2 * M + ep::Capacity;
    if (batch_query && b < 2 * M && b % 2 == 0) {
        if (!threadIdx.x) mailbox->positions[b / 2] = rope_position(f.swa, b / 2);
        __threadfence_system();
        __syncthreads();
        if (!threadIdx.x) ep::publish(mailbox->qkv.input_ready + b / 2, epoch);
    }
    if (receive) gather_queries(ex, epoch, *a.batch, b - 2 * M);
    if (qkv_tp8 && mix) hc::sinkhorn(a.hc, t, v);
    const bool copy_raw = qkv_tp8 && b >= 2 * M && b < 3 * M && raw_out != f.qkv_raw;
    if (copy_raw) {
        static_assert(front::Latent * sizeof(bf16) / sizeof(uint4) <= Threads);
        const int offset = (b - 2 * M) * front::Latent;
        if (threadIdx.x < front::Latent * sizeof(bf16) / sizeof(uint4))
            reinterpret_cast<uint4*>(raw_out + offset)[threadIdx.x] =
                reinterpret_cast<const uint4*>(f.qkv_raw + offset)[threadIdx.x];
    }
    const bool projected = l.ratio && low::projections<M>(l, a.hc.ffn);
    if (!finish(6, b < M * 2 || copy_raw || (qkv_tp8 && mix) || projected || post_tp8 || receive)) return;

    // 2048 WQ_B tiles take 6 or 7 per wave. With 256 extra index tiles,
    // give each wave 7 or 8 and reserve the final 32 waves for the index.
    static_assert(dense::Waves == 320 && front::MatrixColumns == 16);
    const bool share = a.peers && !a.local_query && !batch_query;
    const int wave = (share || batch_query) ? int(b * Threads + threadIdx.x) / 64 : dense::wave_index();
    if (l.compress && b < M) low::store(l, f.swa, b);
    if (qkv_tp8) {
        // A single CTA publishes each destination after its four waves
        // have copied the six rows. The other CTAs project query tiles.
        if (post_tp8 && b < ep::Ranks) {
            tp_attention::current<M, Threads / 64>(a.window, f.swa, b);
            if (b != a.rank) {
                __threadfence_system();
                __syncthreads();
                if (threadIdx.x == 0)
                    ep::publish(&reinterpret_cast<ep::Mailbox*>(a.peers[b])->query_ready, epoch);
            }
        } else if (prefetch && !index_tile) {
            const auto dot = query_weights.template project<M>(f.wqb, col, f.qr_q);
            front::store_verify_tile<true, M>(f.wqb, col, f.qr_scale, f.q + col, f.query_rows,
                                              threadIdx.x % 64, dot, M != 1, &f.swa);
        } else if (tile < QueryTiles) {
            front::query_group<M>(a.rank, tile, f.wqb, f.qr_q, f.qr_scale, f.q, f.swa);
        } else if (!post_tp8 && tile < 264) {
            const int rank = tile - 256, lane = threadIdx.x % 64;
            if (a.window.addresses) tp_attention::current<M>(a.window, f.swa, rank);
            if (rank != a.rank) {
                auto* dst = reinterpret_cast<ep::Mailbox*>(a.peers[rank]);
                if (!a.window.addresses) {
                    for (int i = lane; i < M * Q / 16; i += 64)
                        reinterpret_cast<uint4*>(dst->latent_q)[i] = reinterpret_cast<const uint4*>(f.qr_q)[i];
                    if (lane < M) {
                        dst->latent_scale[lane] = f.qr_scale[lane];
                        dst->positions[lane] = rope_position(f.swa, lane);
                    }
                }
                __threadfence_system();
                if (lane == 0) ep::publish(&dst->query_ready, ep::acquire(&mailbox->epoch) + 1);
            }
        } else if (a.window.addresses && score && tile >= (post_tp8 ? QueryTiles : 288)) {
            const int index_tile_id = tile - (post_tp8 ? QueryTiles : 288);
            static_assert(low::Heads * low::IndexDim == tp_attention::IndexWidth);
            auto* dst = tp_attention::cache(a.window.addresses, a.rank);
            if (index_tile) {
                const auto dot = query_weights.template project<M>(l.wq, index_col, f.qr_q);
                front::store_verify_tile<false, M>(l.wq, index_col, f.qr_scale, dst->index_query + index_col,
                                                   tp_attention::IndexWidth, threadIdx.x % 64, dot, M != 1);
            } else tp_attention::index_tile<M>(dst, a.rank, index_tile_id, l.wq, f.qr_q, f.qr_scale);
            const int r = threadIdx.x % 64;
            if (r < ep::Ranks && r != a.rank) {
                ep::Args ex{};
                ex.local = mailbox;
                ex.peers = a.peers;
                ex.rank = a.rank;
                ex.timeout = grid.timeout;
                ep::wait(ex, &dst->index_ready[r][index_tile_id], ep::acquire(&mailbox->epoch) + 1, r, 22);
            }
        } else if (score && tile >= 288) {
            const int c = (tile - 288) * 8 * front::MatrixColumns;
            front::project_verify_tiles<Q, 8, false, M>(
                l.wq, c, f.qr_q, f.qr_scale, l.s->query[0][0] + c,
                low::Heads * low::IndexDim, threadIdx.x % 64, M != 1, f.swa);
        }
    } else if (batch_query && wave < QueryTiles) {
        project_queries(ex, f, *a.batch);
    } else if (share && b < 64) {
        front::query_group<M>(a.rank, wave, f.wqb, f.qr_q, f.qr_scale, f.q, f.swa);
    } else if (share && b < 72) {
        const int rank = b - 64;
        if (a.window.addresses) tp_attention::current<M, Threads / 64>(a.window, f.swa, rank);
        if (rank != a.rank) {
            auto* dst = reinterpret_cast<ep::Mailbox*>(a.peers[rank]);
            auto* own = reinterpret_cast<ep::Mailbox*>(a.peers[a.rank]);
            for (int i = threadIdx.x; i < M * Q / 16; i += Threads)
                reinterpret_cast<uint4*>(dst->latent_q)[i] = reinterpret_cast<const uint4*>(f.qr_q)[i];
            if (threadIdx.x < M) {
                dst->latent_scale[threadIdx.x] = f.qr_scale[threadIdx.x];
                dst->positions[threadIdx.x] = rope_position(f.swa, threadIdx.x);
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) ep::publish(&dst->query_ready, ep::acquire(&own->epoch) + 1);
        }
    } else if (score && wave >= 288) {
        const int c = (wave - 288) * 8 * front::MatrixColumns;
        front::project_verify_tiles<Q, 8, false, M>(
            l.wq, c, f.qr_q, f.qr_scale, l.s->query[0][0] + c,
            low::Heads * low::IndexDim, threadIdx.x % 64, f.scale_product_first, f.swa);
    } else if (!share && !batch_query && score && wave >= 256) {
        const int c = (256 * 7 + (wave - 256) * 8) * front::MatrixColumns;
        front::project_verify_tiles<Q, 8, true, M>(
            f.wqb, c, f.qr_q, f.qr_scale, f.q + c, f.query_rows, threadIdx.x % 64, f.scale_product_first, f.swa);
    } else if (!share && !batch_query) {
        front::query_tiles<M>(f, wave, score);
    }
    const bool projected_query = batch_query ? (b < 64 || (score && b >= 72)) :
        qkv_tp8 || !share || b < 64 || (b < 72 ? a.window.addresses || b - 64 != a.rank : score);
    if (!finish(7, projected_query, l.ratio || batch_query)) return;
    // Join the eight writers alongside the independent index work. K2
    // consumes the assembled mailbox only after this grid has retired.
    if (batch_query && signal) {
        if (!threadIdx.x) ep::publish(&mailbox->qkv.output_ready, epoch);
        const int r = threadIdx.x;
        if (r < ep::Ranks && r != a.rank)
            ep::wait(ex, &ep::peer(ex, r)->qkv.output_ready, epoch, r, ep::QkvOutputWait);
    }

    if (qkv_tp8 && a.window.addresses && score && ep::acquire(&mailbox->stopped)) return;
    const bool key = l.wk && b < 8;
    const bool query = score && b >= 8 && b < 8 + 8 * M;
    if (key) low::project<low::Dim, M>(l.s->latent[0], l.wk, l.s->key[0], low::IndexDim, b);
    if (query) {
        const auto* index = qkv_tp8 && a.window.addresses
            ? tp_attention::cache(a.window.addresses, a.rank)->index_query : nullptr;
        low::pack<false>(l, f.swa, (b - 8) / 8, (b % 8) * 4 + threadIdx.x / 64, index);
    }
    if (!finish(8, key || query || (batch_query && signal), l.wk)) return;
    if (l.ratio && b < M) {
        if (l.wk && threadIdx.x < 64) low::pack<true>(l, f.swa, b, 0);
        if (!low::scoring(l, b)) low::identity(l, b);
    }
    if (!finish(9, l.ratio && b < M && (l.wk || !low::scoring(l, b)), score)) return;
    // Split the rows before scoring so the score CTAs can also build the
    // first radix histogram. Candidate publication needs two different
    // partitions and keeps the separate histogram passes.
    constexpr int ParallelKeys = M == MaxTokens ? 3 * 1024 : 10 * 1024;
    const bool publish = score && l.candidates && l.compress && l.lengths[M - 1] > low::CandidateKeys;
    const bool wide = score && l.lengths[0] >= (publish ? low::CandidateKeys + 1 : ParallelKeys);
    low::Selection part{};
    if (wide) {
        // Block maxima have one eighth as many keys as the original row.
        constexpr int BlockCTAs = Blocks / (low::BlockKeys + 1);
        static_assert(BlockCTAs >= M);
        const int main = publish ? Blocks - BlockCTAs : Blocks;
        const bool blocks = b >= main;
        const int off = blocks ? main : 0, n = blocks ? Blocks - main : main;
        const int t = (b - off) * M / n;
        const int first = (t * n + M - 1) / M, last = ((t + 1) * n + M - 1) / M;
        part = {t, first + off, last - first, blocks, M == MaxTokens && !publish};
    }
    bool scored = score && low::scores<M>(l, part);
    if constexpr (Profile) {
        // A later wave can score keys even when wave zero is below top-512.
        if (score) scored = __syncthreads_or(scored);
    }
    if (!finish(10, scored, score)) return;
    bool select = wide;
    if (wide) {
        if (part.fused) galaxyprof::skip_stages<Profile, Stages>(f.timeline, RadixStart, RadixStart);
        low::select(l, part, [&](int pass) { return finish(RadixStart + pass, true); });
    } else {
        galaxyprof::skip_stages<Profile, Stages>(f.timeline, RadixStart, Stages - 2);
        const bool blocks = publish && b >= M && b < 2 * M && l.lengths[b - M] > low::CandidateKeys;
        select = blocks || (score && b < M && low::scoring(l, b));
        if (select) low::select(l, {b % M, 0, 0, blocks, false}, [](int) { return true; });
    }
    if constexpr (Profile) {
        active |= unsigned(select) << (Stages - 1);
        const unsigned ratio = l.compress ? unsigned(l.ratio) << 7 : 0u;
        const unsigned layout = batch_query ? (2u | ratio) : post_tp8 ? (127u | ratio) :
                                qkv_tp8 ? (a.window.addresses ? 31u : 15u) :
                                (a.window.addresses ? 5u : 1u);
        galaxyprof::set_flags<Profile, Stages>(f.timeline, active | (layout << Stages));
    }
    galaxyprof::end<Profile, Stages>(f.timeline);
}

template <bool Profile, int M>
__global__ __launch_bounds__(Threads) void dsv41_k1(Args a) {
    run_k1<Profile, M, false>(a, {});
}

template <bool Profile, int M, bool EngramWkv = false, bool BatchQuery = false>
__global__ __launch_bounds__(Threads) void dsv41_k1_graph(Args a, ep::Grid grid) {
    run_k1<Profile, M, true, EngramWkv, BatchQuery>(a, grid);
}

bf16* bf(const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); }

int64_t scratch_bytes(int64_t capacity) {
    TORCH_CHECK(capacity >= 0 && capacity <= INT_MAX / (MaxTokens * 2), "Invalid gfx936 K1 index capacity");
    return sizeof(Scratch) + MaxTokens * (capacity + capacity / low::BlockKeys) * sizeof(unsigned);
}

low::Args prepare_index(const at::Tensor& x, at::TensorList t, int ratio, int ring_size,
                        Scratch* s, int64_t bytes) {
    if (ratio == 0 && t.empty()) return {};
    low::Args a{};
    if (ratio == 1 && (t.size() == 8 || t.size() == 14)) {
        dense::check(x, t.back(), at::kInt, {MaxTokens, low::CandidateBlocks});
        a.candidates = t.back().data_ptr<int>();
        t = t.slice(0, t.size() - 1);
    }
    TORCH_CHECK((ratio == 1 && (t.size() == 7 || t.size() == 13)) || (ratio == 2 && t.size() == 16),
                "Invalid gfx936 low-ratio operands");
    const int M = x.size(0);
    a.s = &s->indexer;
    a.ratio = ratio;
    dense::check(x, t[0], at::kChar, {low::Heads * low::IndexDim, Q});
    dense::check(x, t[1], at::kFloat, {low::Heads * low::IndexDim});
    dense::check(x, t[2], at::kBFloat16, {low::Heads, H});
    TORCH_CHECK(t[3].dim() == 2 && t[4].dim() == 2 && t[4].size(1) > 0,
                "Unsupported gfx936 index page geometry");
    const auto required = scratch_bytes(t[4].size(1) * low::IndexPage);
    TORCH_CHECK(bytes >= required, "gfx936 K1 index needs ", required, " scratch bytes, got ", bytes);
    a.keys = reinterpret_cast<unsigned*>(s + 1);
    dense::check(x, t[3], at::kByte, {t[3].size(0), low::PageBytes});
    dense::check(x, t[4], at::kInt, {M, t[4].size(1)});
    dense::check(x, t[5], at::kInt, {M});
    dense::check(x, t[6], at::kInt, {M, low::TopK});
    a.wq = {t[0].data_ptr(), t[1].data_ptr()};
    a.head_weights = bf(t[2]);
    a.index = t[3].data_ptr<uint8_t>();
    a.table = t[4].data_ptr<int>();
    a.table_stride = t[4].size(1);
    a.lengths = t[5].data_ptr<int>();
    a.selected = t[6].data_ptr<int>();
    if (t.size() == 7) return a;

    dense::check(x, t[7], at::kBFloat16, {ratio * low::Dim, H});
    dense::check(x, t[8], at::kBFloat16, {low::Dim});
    dense::check(x, t[9], at::kBFloat16, {low::IndexDim, low::Dim});
    dense::check(x, t[10], at::kBFloat16, {low::IndexDim});
    dense::check(x, t[11], at::kLong, {M});
    a.compress = bf(t[7]);
    a.norm = bf(t[8]);
    a.wk = bf(t[9]);
    a.k_norm = bf(t[10]);
    a.out_loc = t[11].data_ptr<int64_t>();
    a.page_size = 256 / ratio;
    TORCH_CHECK(t[12].device() == x.device() && t[12].dim() == 2 && t[12].is_contiguous() &&
                t[12].element_size() == 1 && t[12].size(1) >= a.page_size * 584,
                "Expected V4 compressed cache pages");
    a.page_stride = t[12].size(1);
    a.cache = static_cast<uint8_t*>(t[12].data_ptr());
    if (ratio == 2) {
        TORCH_CHECK(ring_size > M && t[13].numel() > 0 && t[15].dim() == 2, "Invalid ratio-two ring");
        dense::check(x, t[13], at::kLong, {t[13].numel()});
        TORCH_CHECK(t[14].scalar_type() == at::kInt || t[14].scalar_type() == at::kLong,
                    "Invalid K1 raw cache slot dtype");
        dense::check(x, t[14], t[14].scalar_type(), {M});
        dense::check(x, t[15], at::kFloat, {t[15].size(0), 2 * low::Dim});
        a.ring_size = ring_size;
        a.request = t[13].data_ptr<int64_t>();
        a.raw_loc = t[14].data_ptr();
        a.raw_loc_i64 = t[14].scalar_type() == at::kLong;
        a.ring = t[15].data_ptr<float>();
    }
    return a;
}

void launch_k1(at::TensorList weights, const at::Tensor& residual, const std::optional<at::Tensor>& pre,
               at::TensorList pending, const at::Tensor& positions, const at::Tensor& freqs,
               const at::Tensor& slots, const at::Tensor& cache, int64_t page_size,
               at::TensorList embed, at::TensorList index, int64_t ratio, int64_t ring_size,
               at::TensorList out, const at::Tensor& scratch, const std::optional<at::Tensor>& aux,
               const std::optional<at::Tensor>& timeline,
               const std::optional<at::Tensor>& peers, int64_t rank,
               const std::optional<at::Tensor>& counter, bool engram_wkv_tp8, bool qkv_tp8,
               const std::optional<at::Tensor>& kv_peers, const std::optional<at::Tensor>& swa_slots,
               const std::optional<at::Tensor>& swa_length, int64_t layer, bool local_query, bool batch_query) {
    TORCH_CHECK(residual.is_cuda() && weights.size() == 12 && out.size() == 8 &&
                (pending.empty() || (pending.size() == 3 && pre && embed.empty())) &&
                (embed.empty() || embed.size() == 5), "Invalid gfx936 target K1 operands");
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        dense::check(residual, t, dtype, shape);
    };
    constexpr auto B = at::kBFloat16, F = at::kFloat;
    TORCH_CHECK(positions.dim() == 1 && (positions.size(0) == 1 || positions.size(0) == MaxTokens),
                "gfx936 K1 expects a single decode row or a full DSpark block");
    const int M = positions.size(0);
    TORCH_CHECK(!engram_wkv_tp8 || (peers && counter && !embed.empty()),
                "Engram WKV TP8 requires a BS1 local grid with Engram weights");
    TORCH_CHECK(!qkv_tp8 || (peers && counter), "wq_a/wkv TP8 requires a BS1 local grid");
    check(residual, B, {M, 4, H});
    if (pre) check(*pre, F, {M, 4});
    if (!pending.empty()) {
        check(pending[0], B, {M, H});
        check(pending[1], F, {M, 4});
        check(pending[2], F, {M, 4, 4});
    }
    check(weights[0], B, {H});
    check(weights[1], F, {hc::Mix, hc::Copies * H});
    check(weights[2], F, {3});
    check(weights[3], F, {hc::Mix});
    check(weights[4], at::kChar, {Q, H});
    check(weights[5], F, {Q});
    check(weights[6], at::kChar, {front::HeadDim, H});
    check(weights[7], F, {front::HeadDim});
    check(weights[8], at::kChar, {front::MaxHeads * front::HeadDim, Q});
    check(weights[9], F, {front::MaxHeads * front::HeadDim});
    check(weights[10], B, {Q});
    check(weights[11], B, {front::HeadDim});
    check(out[0], B, {M, front::MaxHeads, front::HeadDim});
    check(out[1], B, {M, 4, H});
    check(out[2], F, {M, 4});
    check(out[3], F, {M, 4});
    check(out[4], F, {M, 4, 4});
    check(out[5], B, {M, H});
    check(out[6], B, {M, front::Latent});
    check(out[7], B, {M, Q});
    check(scratch, at::kByte, {scratch.numel()});
    TORCH_CHECK(scratch.numel() >= sizeof(Scratch), "Insufficient gfx936 K1 scratch storage");
    if (timeline) check(*timeline, at::kLong, {Blocks, 1 + 2 * Stages});
    if (aux) {
        dense::check(residual, *aux, B, {M, H}, false);
        TORCH_CHECK(aux->stride(1) == 1 && aux->stride(0) >= H, "Invalid DSpark output stride");
    }
    check(positions, at::kLong, {M});
    check(slots, at::kInt, {M});
    TORCH_CHECK(freqs.dim() == 2 && cache.dim() == 2 && page_size > 0 && page_size <= 256 &&
                cache.size(1) >= page_size * 584, "Invalid gfx936 K1 cache geometry");
    check(freqs, F, {freqs.size(0), RopeDim});
    check(cache, at::kByte, {cache.size(0), cache.size(1)});
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(residual.device());
    auto* s = reinterpret_cast<Scratch*>(scratch.data_ptr());
    const auto projection = [&](int i) { return Projection{weights[i].data_ptr(), weights[i + 1].data_ptr()}; };
    Args a{};
    // DTK's single-row INT8 projections scale the dot by the input first.
    a.front = {
        bf(out[5]), projection(4), projection(6), projection(8), bf(weights[10]), bf(weights[11]),
        bf(out[0]), nullptr, bf(out[7]), bf(out[6]), s->xq, s->x_scale, s->xq, s->qr_q,
        s->x_scale, s->qr_scale, M, front::MaxHeads * front::HeadDim, true, M != 1, true,
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        {positions.data_ptr(), freqs.data_ptr<float>(), slots.data_ptr<int>(), cache.data_ptr<uint8_t>(),
         cache.stride(0), int(cache.size(0)), int(page_size), int(freqs.size(0)), true},
    };
    a.hc = {
        pending.empty() ? nullptr : bf(pending[0]), embed.empty() ? bf(residual) : bf(out[1]), bf(weights[0]),
        pre ? pre->data_ptr<float>() : nullptr, pending.empty() ? nullptr : pending[1].data_ptr<float>(),
        pending.empty() ? nullptr : pending[2].data_ptr<float>(), weights[1].data_ptr<float>(),
        weights[2].data_ptr<float>(), weights[3].data_ptr<float>(), s->stats, out[2].data_ptr<float>(),
        out[3].data_ptr<float>(), out[4].data_ptr<float>(), bf(out[1]), nullptr, s->mix, bf(out[5]),
        1e-20f, 1e-6f, 1e-20f, M, 20,
    };
    if (!embed.empty()) {
        check(embed[0], B, {M, engram::Input});
        check(embed[1], at::kChar, {engram::Output, engram::Input});
        check(embed[2], F, {engram::Output});
        check(embed[3], B, {4, H});
        check(embed[4], B, {4, H});
        a.embeddings = bf(embed[0]);
        a.wkv = {embed[1].data_ptr(), embed[2].data_ptr()};
        a.gate = {bf(residual), s->kv, bf(embed[3]), bf(embed[4]), bf(out[1]), 1e-20f, 1e-6f};
    }
    a.low = prepare_index(residual, index, ratio, ring_size, s, scratch.numel());
    a.aux = aux ? bf(*aux) : nullptr;
    a.aux_stride = aux ? aux->stride(0) : 0;
    a.qkv_tp8 = qkv_tp8;
    TORCH_CHECK(!(local_query || batch_query) || (peers && counter && !qkv_tp8 && !engram_wkv_tp8 && !kv_peers),
                "Local K1 requires a local grid without peer projections");
    TORCH_CHECK(!batch_query || (!local_query && M == MaxTokens), "Full DP projections require six local rows");
    a.batch = batch_query ? &s->batch : nullptr;
    a.local_query = local_query;
    if (kv_peers || swa_slots || swa_length) {
        TORCH_CHECK(peers && kv_peers && swa_slots && swa_length && layer >= 0 && layer < tp_attention::Layers &&
                    cache.stride(0) % 16 == 0, "Invalid K1 TP8 SWA window");
        check(*kv_peers, at::kLong, {ep::Ranks});
        check(*swa_slots, at::kInt, {M, tp_attention::Window});
        check(*swa_length, at::kInt, {M});
        a.window = {kv_peers->data_ptr<int64_t>(), swa_slots->data_ptr<int>(),
                    swa_length->data_ptr<int>(), int(layer)};
    }
    if (peers) {
        check(*peers, at::kLong, {ep::Ranks});
        TORCH_CHECK(rank >= 0 && rank < ep::Ranks, "Invalid query source");
        a.peers = peers->data_ptr<int64_t>();
        a.rank = rank;
    }
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(residual.get_device()).stream();
    void* params[] = {&a};
    auto kernel = M == 1 ? (timeline ? dsv41_k1<true, 1> : dsv41_k1<false, 1>)
                         : (timeline ? dsv41_k1<true, MaxTokens> : dsv41_k1<false, MaxTokens>);
    if (peers) {
        auto graph = M == 1 ? (timeline ? dsv41_k1_graph<true, 1> : dsv41_k1_graph<false, 1>)
                            : (timeline ? dsv41_k1_graph<true, MaxTokens> : dsv41_k1_graph<false, MaxTokens>);
        if (engram_wkv_tp8)
            graph = M == 1 ? (timeline ? dsv41_k1_graph<true, 1, true> : dsv41_k1_graph<false, 1, true>)
                           : (timeline ? dsv41_k1_graph<true, MaxTokens, true> : dsv41_k1_graph<false, MaxTokens, true>);
        else if (batch_query)
            graph = timeline ? dsv41_k1_graph<true, MaxTokens, false, true>
                             : dsv41_k1_graph<false, MaxTokens, false, true>;
        ep::launch_target(kernel, graph, a, stream, counter);
    } else {
        C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), params, stream));
    }
}

#define TORCH_LIBRARY_EXPAND(NAME, m) TORCH_LIBRARY(NAME, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("scratch_bytes(int capacity=2048) -> int", &scratch_bytes);
    m.def("launch(Tensor[] weights, Tensor residual, Tensor? pre, Tensor[] pending, Tensor positions, "
          "Tensor freqs, Tensor slots, Tensor(a!) cache, int page_size, Tensor[] embed, Tensor(b!)[] index, "
          "int ratio, int ring_size, Tensor(c!)[] out, Tensor(d!) scratch, Tensor(e!)? aux, Tensor(f!)? timeline, "
          "Tensor? peers=None, int rank=-1, Tensor(g!)? counter=None, bool engram_wkv_tp8=False, "
          "bool qkv_tp8=False, Tensor? kv_peers=None, Tensor? swa_slots=None, Tensor? swa_length=None, "
          "int layer=-1, bool local_query=False, bool batch_query=False) -> ()");
    m.impl("launch", at::kCUDA, &launch_k1);
}

}  // namespace
