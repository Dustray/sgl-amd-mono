// SPDX-License-Identifier: Apache-2.0
// Same-node EP8 dispatch and combine for K2. Each Engram row is written by its shard owner.
#pragma once

#include "attention_output.h"
#include "engram.h"
#include "expert_tiles.h"
#include "front_tiles.h"

namespace dsv41_gfx936::ep {

constexpr int Ranks = 8, TopK = 6, MaxRows = dense::MaxRows;
constexpr int Hidden = dense::Hidden, Experts = Ranks * expert::LocalExperts;
constexpr int Capacity = Ranks * MaxRows, Routes = Capacity * TopK;
constexpr int EngramChannels = engram::Output / Ranks;
constexpr int QkvInputWait = 23, QkvOutputWait = 24;
constexpr int SharedQuantizedWait = 25, SharedActivationWait = 26, SharedInputWait = 27;
constexpr int EngramWkvGrid = 28;
constexpr int EngramWkvWait = 29;
static_assert(Ranks == dense::Groups);
static_assert(EngramChannels * Ranks == engram::Output && EngramChannels % front::MatrixColumns == 0);

struct DraftCache {
    static constexpr int Page = 256, Width = 192;
    alignas(16) uint8_t page[Page * (CacheDataBytes + CacheScaleBytes)];
    int indices[Width], length;
};

// Prefill and K2 never use the expert mailbox at the same time.
constexpr int PrefillRows = 256;
struct PrefillData {
    alignas(16) int8_t input[PrefillRows][Hidden];
    float scale[PrefillRows];
    int ids[PrefillRows][TopK];
    float weights[PrefillRows][TopK];
    alignas(16) bf16 activated[PrefillRows * TopK][dense::Inter / Ranks];
    // Disjoint from the preceding layer's weighted output while ranks are
    // still consuming it. Fits in the existing expert output allocation.
    bf16 rotated[Ranks][MaxRows * dense::GroupDim];
};
static_assert(PrefillRows <= Routes && sizeof(PrefillData) <= Routes * Hidden * sizeof(bf16));

struct alignas(256) Mailbox {
    unsigned epoch, dispatch, combine, fault;
    int ids[MaxRows][TopK];
    float scale[MaxRows];
    unsigned wo_a_input, wo_a_done, wo_b_input, wo_b_done;
    unsigned stopped, tp_gate, tp_router[Ranks];
    alignas(256) int8_t input[MaxRows][Hidden];
    // Projection precedes dispatch. Expert results can reuse these bytes
    // once the source joins the dispatch barrier.
    union alignas(256) {
        bf16 output[Routes][Hidden];
        DraftCache draft;
        PrefillData prefill;
        // The full-width Down needs one activation shard from each rank.
        struct {
            bf16 activated[MaxRows * TopK][dense::Inter / Ranks];
            bf16 reduced[MaxRows][Hidden];
            int valid;
            int64_t tokens[MaxRows];
            float scores[MaxRows * Experts];
        } tp;
        struct {
            bf16 rotated[MaxRows * dense::GroupDim];
            bf16 latent[MaxRows * dense::Latent];
            bf16 attn[MaxRows * Hidden];
            int8_t q[MaxRows * dense::Latent];
            float scale[MaxRows];
            int partial[MaxRows * Hidden / Ranks];
            // The input columns can be reused for the BF16 result after mHC post.
            alignas(16) bf16 residual[MaxRows * hc::Copies * Hidden];
            float pre[MaxRows * hc::Copies], post[MaxRows * hc::Copies], comb[MaxRows * hc::Copies * hc::Copies];
            float stats[MaxRows * hc::Stats];
        } wo;
    };
    engram::Exchange engram;
    // This lifetime overlaps the preceding WO / EP mailbox on a change of owner.
    alignas(256) int8_t latent_q[MaxRows * front::QRank];
    float latent_scale[MaxRows];
    int64_t positions[MaxRows];
    unsigned query_ready;
    // K3 uses local heads. Reuse the query exchange for mHC residuals on
    // peers and the returned FP32 projection on the source.
    union alignas(256) {
        bf16 queries[MaxRows * front::MaxHeads * front::HeadDim];
        bf16 draft_residual[MaxRows * hc::Copies * Hidden];
        float draft_projection[MaxRows * hc::Stats];
    };
    unsigned engram_wkv_ready;
    alignas(256) bf16 engram_kv[MaxRows * engram::Output];
    unsigned shared_input_ready[MaxRows], shared_ready, shared_quantized_ready[MaxRows];
    unsigned draft_ready;
    struct {
        float score;
        int id;
        unsigned ready;
    } draft_vote[MaxRows - 1][Ranks];
    struct {
        alignas(256) int8_t input[MaxRows * Hidden];
        float scale[MaxRows];
        alignas(256) bf16 activated[MaxRows * dense::Inter], output[MaxRows * Hidden];
    } shared;
    struct {
        unsigned input_ready[MaxRows], output_ready;
        alignas(256) int8_t input[MaxRows * front::Hidden];
        float scale[MaxRows];
        alignas(256) bf16 raw[MaxRows * front::Latent];
    } qkv;
};

template <int Tokens>
__device__ inline bool project_engram_wkv(Projection wkv, const int8_t* input, const float* scale,
                                           bf16* output, int rank) {
    const int tile = threadIdx.x / front::WaveSize * Blocks + blockIdx.x;
    if (tile >= EngramChannels / front::MatrixColumns) return false;
    const int channel = rank * EngramChannels + tile * front::MatrixColumns;
    front::project_verify_tiles<engram::Input, 1, false, Tokens>(
        wkv, channel, input, scale, output + channel, engram::Output, threadIdx.x % front::WaveSize, Tokens != 1, {});
    return true;
}

struct Args {
    const int64_t* peers;
    Mailbox* local;
    const void *router, *bias, *token_ids, *valid_count;
    const int* hash;
    const bf16* input;
    bf16* output;
    int8_t* dispatched;
    float *scales, *scores, *route_weights;
    int *counts, *return_rows;
    int rank, source, tokens, vocab_size;
    bool router_f32, bias_bf16, ids_i64, count_i64, scale_in_topk;
    float route_scale;
    uint64_t timeout;
};

__device__ inline Mailbox* peer(const Args& a, int rank) {
    return reinterpret_cast<Mailbox*>(a.peers[rank]);
}

__device__ inline unsigned acquire(const unsigned* ptr) {
    return __scoped_atomic_load_n(ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

__device__ inline void publish(unsigned* ptr, unsigned value) {
    __scoped_atomic_store_n(ptr, value, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

// Ordinary HIP graph queues cannot rely on cooperative grid barriers.
// Keep this counter in local cacheable memory, separate from the IPC mailbox.
struct Grid {
    unsigned* counter;
    uint64_t timeout;

    __device__ __forceinline__ bool sync(const int64_t* peers, int rank, int stage) const {
        __threadfence();
        __syncthreads();
        __shared__ unsigned stopped;
        if (threadIdx.x == 0) {
            bool failed = false;
            // One arrival per CTA. Only the complete set flips the high bit,
            // regardless of order. Bit 0 is a sticky failure across replays.
            constexpr unsigned Phase = 1u << 31;
            unsigned delta = blockIdx.x == 0 ? Phase - 2 * (Blocks - 1) : 2;
            unsigned prior = atomicAdd(counter, delta);
            const uint64_t start = wall_clock64();
            for (;;) {
                unsigned now = __scoped_atomic_load_n(counter, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                failed = now & 1;
                if (failed || ((now ^ prior) & Phase)) break;
                if (wall_clock64() - start >= timeout) {
                    failed = true;
                    if (!(atomicOr(counter, 1u) & 1)) {
                        const unsigned code = ((rank + 1) << 8) | (rank << 5) | stage;
                        for (int r = 0; r < Ranks; ++r)
                            publish(&reinterpret_cast<Mailbox*>(peers[r])->fault, code);
                    }
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            stopped = failed;
        }
        __syncthreads();
        __threadfence();
        return !stopped;
    }
};

template <typename A>
inline void launch_target(void (*eager)(A), void (*graph)(A, Grid), A& args, hipStream_t stream,
                          const std::optional<at::Tensor>& counter) {
    hipStreamCaptureStatus status;
    C10_HIP_CHECK(hipStreamIsCapturing(stream, &status));
    if (status == hipStreamCaptureStatusNone && (!graph || !counter)) {
        void* params[] = {&args};
        C10_HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(eager), Blocks, Threads,
                                                 params, 0, stream));
        return;
    }
    TORCH_CHECK(status != hipStreamCaptureStatusInvalidated && graph && counter, "Unsupported gfx936 target grid");
    int device, cus, resident;
    C10_HIP_CHECK(hipGetDevice(&device));
    C10_HIP_CHECK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device));
    C10_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&resident, graph, Threads, 0));
    TORCH_CHECK(cus >= Blocks && resident >= 1, "Insufficient residency for gfx936 layer graph");
    TORCH_CHECK(counter->is_cuda() && counter->get_device() == device && counter->numel() == 1,
                "Expected a device-local gfx936 graph counter");
    Grid grid{reinterpret_cast<unsigned*>(counter->data_ptr<int>()), uint64_t(10000 * wall_clock_khz())};
    void* params[] = {&args, &grid};
    C10_HIP_CHECK(hipLaunchKernel(reinterpret_cast<const void*>(graph), Blocks, Threads, params, 0, stream));
}

__device__ inline void wait(const Args& a, const unsigned* flag, unsigned value, int other, int stage) {
    const uint64_t start = wall_clock64();
    while (acquire(flag) != value) {
        const unsigned fault = acquire(&a.local->fault);
        if (fault || wall_clock64() - start >= a.timeout) {
            if (!fault) {
                const unsigned code = ((a.rank + 1) << 8) | (other << 5) | stage;
                for (int r = 0; r < Ranks; ++r) publish(&peer(a, r)->fault, code);
            }
            // Only local waiters set stopped. A remote fault can arrive
            // mid-barrier and must never make CTAs take different exits.
            publish(&a.local->stopped, 1);
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

template <int GridBlocks = Blocks>
__device__ inline void start_epoch(const Args& a) {
    // Before scattering WO_A inputs, wait for every rank to finish reading
    // the previous expert results. This also covers a change of DP source.
    if (blockIdx.x != GridBlocks - 1) return;
    auto* epoch = &a.local->epoch;
    if (threadIdx.x == 0) publish(epoch, acquire(epoch) + 1);
    if (a.rank == a.source) {
        __syncthreads();
        if (threadIdx.x < Ranks)
            wait(a, &peer(a, threadIdx.x)->epoch, acquire(epoch), threadIdx.x, 0);
    }
}

__device__ inline int valid_rows(const Args& a) {
    if (!a.valid_count) return a.tokens;
    const int64_t n = a.count_i64 ? *static_cast<const int64_t*>(a.valid_count)
                                  : *static_cast<const int*>(a.valid_count);
    return min(a.tokens, static_cast<int>(max(int64_t(0), n)));
}

constexpr int RouterWidth = 32, RouterExpertsPerBlock = Threads / RouterWidth;

template <int RowCount, int Channels = RouterExpertsPerBlock, bool LocalTile = false>
__device__ void router_rows(const Args& a, int valid, int tile) {
    constexpr int Width = RouterWidth;
    const int lane = threadIdx.x % Width;
    if (threadIdx.x >= Channels * Width) return;
    const int e = tile * Channels + threadIdx.x / Width;
    const auto* weights = static_cast<const float*>(a.router) + e * Hidden;
    const bf16* rows[RowCount];
    float scores[RowCount]{};
#pragma unroll
    for (int t = 0; t < RowCount; ++t)
        rows[t] = a.input + min(t, valid - 1) * Hidden;

    // Share each weight load across the rows. Each dot keeps the original
    // per-lane FMA order and the same 32-lane FP32 sum.
#pragma unroll 4
    for (int k = lane; k < Hidden; k += Width) {
        const float weight = static_cast<float>(weights[k]);
#pragma unroll
        for (int t = 0; t < RowCount; ++t)
            scores[t] = fmaf(static_cast<float>(rows[t][k]), weight, scores[t]);
    }
#pragma unroll
    for (int t = 0; t < RowCount; ++t) {
        const float score = sum_lanes<Width>(scores[t]);
        if (lane == 0 && t < valid) {
            const int index = LocalTile ? t * Channels + threadIdx.x / Width : t * Experts + e;
            a.scores[index] = sqrtf(score > 20.f ? score : log1pf(expf(score)));
        }
    }
}

// DTK accumulates four 32-column K stripes per 128 and folds the even and odd waves separately.
template <int Channels = dense::Tile, bool LocalTile = false>
__device__ inline void router_mmac(const Args& a, int valid, int tile) {
    constexpr int Tile = dense::Tile, Split = Threads / 64;
    const int lane = threadIdx.x % 64, split = threadIdx.x / 64;
    const int column = lane % Tile, depth = lane / Tile;
    const int e = tile * Channels + column;
    static_assert(MaxRows <= 8);
    __shared__ dense::Float2 partials[Split][64];
    const auto* w = static_cast<const bf16*>(a.router);
    dense::Float4 dot{};
    // A TP8 tile needs only six columns and six rows. Load both operands
    // in a single vector read and rotate the upper half-row into place.
    constexpr bool Pack = Channels != Tile;
    constexpr int Batch = Pack ? 10 : 2;
    static_assert(Hidden % (128 * Batch) == 0 && (!Pack || Channels <= 8));
    const auto* wi = reinterpret_cast<const dense::Short8*>(w) + (Pack
        ? tile * (Hidden / 8) * Channels + min(column, Channels - 1) : e * Hidden / 8);
    const auto* xi = reinterpret_cast<const dense::Short8*>(a.input)
                   + min(Pack ? column % 8 : column, valid - 1) * (Hidden / 8);
    const bool row = Pack && column >= 8;
    const auto* src = row ? xi : wi;
    const int stride = row || !Pack ? 1 : Channels;
#pragma unroll 1
    for (int i = 0; i < Hidden / 8; i += Batch * 16) {
        dense::Short8 weights[Batch], inputs[Batch];
#pragma unroll
        for (int j = 0; j < Batch; ++j) {
            const int k = i + j * 16 + split * 4 + depth;
            weights[j] = src[k * stride];
            if constexpr (Pack) {
                auto v = __builtin_bit_cast(dense::Int4, weights[j]);
#pragma unroll
                for (int c = 0; c < 4; ++c) v[c] = __builtin_amdgcn_mov_dpp(v[c], 0x128, 15, 15, false);
                inputs[j] = __builtin_bit_cast(dense::Short8, v);
            } else inputs[j] = xi[k];
        }
#pragma unroll
        for (int j = 0; j < Batch; ++j) {
            dot = __builtin_hcu_mmac_f32_16x16x16_bf16(weights[j].lo, inputs[j].lo, dot);
            dot = __builtin_hcu_mmac_f32_16x16x16_bf16(weights[j].hi, inputs[j].hi, dot);
        }
    }
    partials[split][lane] = dot.lo;
    __syncthreads();
    const int t = depth + 4 * split;
    if (t < valid && column < Channels) {
        const float score = (partials[0][lane][split] + partials[2][lane][split])
                          + (partials[1][lane][split] + partials[3][lane][split]);
        const int index = LocalTile ? t * Channels + column : t * Experts + e;
        a.scores[index] = sqrtf(score > 20.f ? score : log1pf(__expf(score)));
    }
}

__device__ inline bool router_scores(const Args& a) {
    const int valid = valid_rows(a);
    if (blockIdx.x >= Experts / RouterExpertsPerBlock || valid == 0) return false;
    if (a.router_f32) {
        if (valid == 1) router_rows<1>(a, valid, blockIdx.x);
        else router_rows<MaxRows>(a, valid, blockIdx.x);
    } else {
        if (blockIdx.x >= Experts / dense::Tile) return false;
        router_mmac(a, valid, blockIdx.x);
    }
    return true;
}

__device__ inline void dispatch_input(const Args& a, int t) {
    if (t < 0 || t >= a.tokens) return;
    Mailbox* own = a.local;
    // DeepEP multiplies by the rounded reciprocal, unlike LightOp's
    // division in both of the SwiGLU output quantizers.
    quantize_row<Hidden, false>(a.input + t * Hidden, own->input[t], own->scale + t, true);
    if (t < valid_rows(a)) __threadfence_system();
}

template <int Count = Experts, int K = TopK>
__device__ inline void select(const Args& a, int t) {
    constexpr int Wave = 64;
    static_assert(Count % Wave == 0 && K <= TopK);
    const int lane = threadIdx.x;
    if (t < 0 || t >= MaxRows || lane >= Wave) return;
    Mailbox* own = a.local;
    const int valid = valid_rows(a);
    if (t >= valid) {
        if (lane == 0) {
            for (int k = 0; k < TopK; ++k) own->ids[t][k] = -1;
            __threadfence_system();
        }
        return;
    }
    const float* scores = a.scores + t * Count;
    int ids[K];
    if (a.hash) {
        if (lane != 0) return;
        const int64_t token = a.ids_i64 ? static_cast<const int64_t*>(a.token_ids)[t]
                                        : static_cast<const int*>(a.token_ids)[t];
        for (int k = 0; k < K; ++k)
            ids[k] = token >= 0 && token < a.vocab_size ? a.hash[token * TopK + k] : -1;
    } else {
        constexpr int PerLane = Count / Wave;
        float biased[PerLane];
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            const int e = i * Wave + lane;
            const float bias = a.bias_bf16 ? static_cast<float>(static_cast<const bf16*>(a.bias)[e])
                                           : static_cast<const float*>(a.bias)[e];
            biased[i] = scores[e] + bias;
        }
        unsigned picked = 0;
        for (int k = 0; k < K; ++k) {
            float best = -INFINITY;
#pragma unroll
            for (int i = 0; i < PerLane; ++i)
                if (!(picked & (1u << i))) best = fmaxf(best, biased[i]);
#pragma unroll
            for (int gap = Wave / 2; gap > 0; gap /= 2)
                best = fmaxf(best, __shfl_xor(best, gap));
            // A ballot gives the first tied lane in each group of 64.
            // Visit the lowest expert IDs last so they win across groups.
            int pick = Count;
#pragma unroll
            for (int i = PerLane - 1; i >= 0; --i) {
                const auto hits = __ballot(!(picked & (1u << i)) && biased[i] == best);
                if (hits) pick = i * Wave + __ffsll(hits) - 1;
            }
            ids[k] = pick;
            if (pick % Wave == lane) picked |= 1u << (pick / Wave);
        }
        if (lane != 0) return;
    }
    float weights[K], sum = 0.f;
    for (int k = 0; k < K; ++k) {
        const int pick = ids[k] >= 0 && ids[k] < Count ? ids[k] : -1;
        own->ids[t][k] = pick;
        weights[k] = pick >= 0 ? scores[pick] : 0.f;
        sum += weights[k];
    }
    if constexpr (K == TopK) sum = fmaxf(sum, 1e-20f);
    else if (!(sum > 0.f)) sum = 1.f;
    for (int k = 0; k < K; ++k) {
        const float weight = (weights[k] / sum) * (a.scale_in_topk ? a.route_scale : 1.f);
        a.route_weights[t * TopK + k] = weight;
    }
    // The three-choice DSpark router shares the six-slot target mailbox.
    for (int k = K; k < TopK; ++k) own->ids[t][k] = -1;
    // Only lane zero publishes IDs. The next grid barrier orders the weights.
    __threadfence_system();
}

template <int GridBlocks = Blocks>
__device__ inline void publish_and_wait(const Args& a, unsigned Mailbox::*phase, int stage, bool source_only = false) {
    if (blockIdx.x != GridBlocks - 1) return;
    const int tid = threadIdx.x;
    Mailbox* own = a.local;
    const unsigned epoch = acquire(&own->epoch);
    if (tid == 0) publish(&(own->*phase), epoch);
    if (tid < Ranks && (!source_only || a.rank == a.source))
        wait(a, &(peer(a, tid)->*phase), epoch, tid, stage);
}

__device__ inline void projection_input(const Args& a, unsigned Mailbox::*phase, int stage) {
    if (blockIdx.x != Blocks - 1) return;
    const int tid = threadIdx.x;
    Mailbox* own = a.local;
    const unsigned epoch = acquire(&own->epoch);
    if (a.rank == a.source) {
        if (tid < Ranks && tid != a.rank) publish(&(peer(a, tid)->*phase), epoch);
    } else if (tid == 0) {
        wait(a, &(own->*phase), epoch, a.source, stage);
    }
}

template <int Local = expert::LocalExperts>
__device__ inline void receive(const Args& a) {
    const int e = blockIdx.x, tid = threadIdx.x;
    if (e >= expert::LocalExperts) return;
    constexpr int Wave = 64, Waves = Threads / Wave, Choices = MaxRows * TopK;
    static_assert(Ranks % Waves == 0 && Choices <= Wave);
    const int lane = tid % Wave, wave = tid / Wave;
    if (e >= Local) {
        if (tid == 0) a.counts[e] = 0;
        return;
    }
    const int expert_id = a.rank * Local + e;
    __shared__ int routes[Capacity], counts[Ranks];
    const auto lower = (1ull << lane) - 1;
    int count = 0;
    if (a.source >= 0) {
        // All 36 choices fit in one wave. The other waves help copy rows.
        static_assert(Choices <= Capacity);
        if (wave == 0) {
            const Mailbox* src = peer(a, a.source);
            const auto matches = __ballot(lane < Choices && src->ids[lane / TopK][lane % TopK] == expert_id);
            if (lane == 0) counts[0] = __popcll(matches);
            if ((matches >> lane) & 1) routes[__popcll(matches & lower)] = a.source * Choices + lane;
        }
        __syncthreads();
        count = counts[0];
    } else {
        unsigned long long matches[Ranks / Waves];
#pragma unroll
        for (int i = 0; i < Ranks / Waves; ++i) {
            const int r = wave + i * Waves;
            const Mailbox* src = peer(a, r);
            matches[i] = __ballot(lane < Choices && src->ids[lane / TopK][lane % TopK] == expert_id);
            if (lane == 0) counts[r] = __popcll(matches[i]);
        }
        __syncthreads();
        // Compact in source rank, token, and top-k order before copying the rows.
#pragma unroll
        for (int i = 0; i < Ranks / Waves; ++i) {
            const int r = wave + i * Waves;
            int j = __popcll(matches[i] & lower);
            for (int prev = 0; prev < r; ++prev) j += counts[prev];
            if (((matches[i] >> lane) & 1) && j < Capacity)
                routes[j] = r * Choices + lane;
        }
        for (int value : counts) count += value;
        count = min(count, Capacity);
        __syncthreads();
    }
    if (tid == 0) a.counts[e] = count;
    // Let all four waves copy even a single routed row.
    constexpr int Packs = Hidden / sizeof(uint4);
    for (int pos = tid; pos < count * Packs; pos += Threads) {
        const int j = pos / Packs;
        const int route = routes[j], peer_token = route / TopK;
        const Mailbox* src = peer(a, peer_token / MaxRows);
        const int t = peer_token % MaxRows, row = e * Capacity + j;
        const auto* from = reinterpret_cast<const uint4*>(src->input[t]);
        auto* to = reinterpret_cast<uint4*>(a.dispatched + row * Hidden);
        to[pos % Packs] = from[pos % Packs];
        if (pos % Packs == 0) {
            a.scales[row] = src->scale[t];
            a.return_rows[row] = route;
        }
    }
}

__device__ inline hc::Pair add_shared(const Args& a, hc::Pair base, hc::Pair sum) {
    const hc::Pair routed{float(bf16(sum[0])), float(bf16(sum[1]))};
    return a.scale_in_topk ? base + routed : hc::add_product(routed, a.route_scale, base);
}

template <bool RoutedTp = false, bool MultiTp = false, int Local = expert::LocalExperts>
__device__ inline void combine(const Args& a, const bf16* ffn, const hc::Args& mhc, bool materialize,
                               bf16* next = nullptr) {
    const int valid = valid_rows(a);
    const Mailbox* own = a.local;
    // One half-wave per row. Each CU owns 64 adjacent columns at every width.
    constexpr int Pairs = Hidden / (2 * Blocks);
    static_assert(Hidden == 2 * Pairs * Blocks && MaxRows * Pairs <= Threads);
    const int i = (threadIdx.x / Pairs) * (Hidden / 2) + blockIdx.x * Pairs + threadIdx.x % Pairs;
    if (i < a.tokens * Hidden / 2) {
        const int t = i / (Hidden / 2), col = 2 * i % Hidden;
        hc::Pair sum{};
        if constexpr (MultiTp) {
            if (t < valid) sum = hc::pair(own->output[t] + col);
        } else if (!RoutedTp && t < valid) {
#pragma unroll
            for (int k = 0; k < TopK; ++k) {
                const int e = own->ids[t][k];
                if (e < 0) continue;
                const int index = (a.rank * MaxRows + t) * TopK + k;
                const auto* src = (a.source >= 0 ? own : peer(a, e / Local))->output[index];
                sum = hc::add_product(hc::pair(src + col), a.route_weights[t * TopK + k], sum);
            }
        }
        const hc::Pair base = hc::pair(ffn + 2 * i);
        const hc::Pair result = RoutedTp ? base : add_shared(a, base, sum);
        const bf16 x = bf16(result[0]), y = bf16(result[1]);
        a.output[2 * i] = x;
        a.output[2 * i + 1] = y;
        if (next) {
            constexpr int Width = Hidden / Ranks;
            next[t * Width + col % Width] = x;
            next[t * Width + col % Width + 1] = y;
            __threadfence_system();
        }
        if (materialize) hc::expert_post(mhc, t, col, {float(x), float(y)});
    }
}

}  // namespace dsv41_gfx936::ep
