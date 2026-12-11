#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cmath>
#include <cstring>

using BFloat16 = hip_bfloat16;
using Short4 = short __attribute__((ext_vector_type(4)));
using Short8 = short __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
#ifdef FLASH_QWEN4_HC
constexpr int Hidden = 2048;
constexpr int Lowrank = 256;
constexpr int Ranks = 4;
constexpr int Experts = 256;
constexpr int Topk = 8;
constexpr int Intermediate = 128;
#else
constexpr int Hidden = 2560;
constexpr int Lowrank = 320;
constexpr int Ranks = 8;
constexpr int Experts = 512;
constexpr int Topk = 10;
constexpr int Intermediate = 80;
#endif
constexpr int Branches = 4;
constexpr int Hyper = Hidden * Branches;
// Keep the host argument layout and the IPC header offsets shared across variants.
constexpr int PeerSlots = 8;
constexpr int Blocks = 80;
constexpr int Threads = 256;
constexpr int Vocab = 248320;
// Decode uses one row per request; a TARGET_VERIFY pass uses DraftTokens rows per
// request (see geometry.py), so this is Requests * DraftTokens.
constexpr int MaxRows = 8;

struct PeerMemory {
    unsigned int published[PeerSlots];
    unsigned int consumed[PeerSlots];
    unsigned int failure;
    unsigned int reserved;
    unsigned int values[MaxRows * Hyper * 2];
#ifdef FLASH_QWEN4_HC
    // Batch-1 logit gather publishes one ready epoch per CU. Keep its
    // untagged payload separate from all byte-tagged collectives.
    unsigned int tail_logits[Vocab / Ranks / 2];
    unsigned int tail_ready[Blocks];
    // Batch-1 embedding data and readiness are separate from the tagged mailbox.
    unsigned int entry_values[Hidden / 2];
    unsigned int entry_ready[Ranks];
    unsigned int entry_sources;
#endif
};

struct SyncArguments {
    PeerMemory* peers[PeerSlots];
    unsigned int* state;
    int64_t rank;
    int64_t timeout_ticks;
};

struct MixArguments {
    const BFloat16* input;
    const BFloat16* norm_weight;
    const BFloat16* down_weight;
    const BFloat16* up_weight;
    BFloat16* normalized;
    BFloat16* lowrank;
    float* gates;
    float* partials;
    BFloat16* output;
    unsigned int* synchronization;
    int* executions;
    int64_t rows;
    int64_t timeout_ticks;
};

struct PostArguments {
    const BFloat16* attention;
    const BFloat16* residual;
    const BFloat16* normalized_residual;
    const BFloat16* attention_inject;
    const BFloat16* norm_weight;
    const BFloat16* mix_down;
    const BFloat16* mix_up;
    const BFloat16* mlp_inject;
    const BFloat16* router_weight;
    const BFloat16* shared_gate_weight;
    const BFloat16* expert_gate_up;
    const BFloat16* expert_down;
    const BFloat16* shared_gate_up;
    const BFloat16* shared_down;
    BFloat16* reduced_attention;
    BFloat16* post_attention;
    BFloat16* normalized;
    BFloat16* lowrank;
    float* gates;
    float* partials;
    BFloat16* mixed;
    BFloat16* router_logits;
    int* top_ids;
    float* top_weights;
    float* inject_gates;
    BFloat16* projected;
    BFloat16* activated;
    BFloat16* expert_output;
    BFloat16* local_moe;
    BFloat16* reduced_moe;
    BFloat16* output;
    int* executions;
    SyncArguments sync;
    int64_t rows;
};

__device__ __forceinline__ float sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float wave_sum(float value) {
    for (int offset = 32; offset > 0; offset /= 2) value += __shfl_down(value, offset, 64);
    return __shfl(value, 0, 64);
}

// The inputs are BF16 logits expanded to FP32. Pack the ordered BF16 bits
// and reversed expert ID so each selection round needs one wave max.
// Canonicalize zeros for comparison and retain their original sign bit.
constexpr int RouterPerLane = Experts / 64;

__device__ __forceinline__ unsigned int router_key(float value, int expert) {
    static_assert(Experts <= 512 && (Experts & (Experts - 1)) == 0, "router key reserves nine bits for the expert ID");
    unsigned int bits = __float_as_uint(value) >> 16;
    unsigned int sign = bits >> 15;
    unsigned int ordered = (bits & 0x7fffu) == 0 ? 0x8000u : (sign ? bits ^ 0xffffu : bits ^ 0x8000u);
    return value > -INFINITY ? (ordered << 10) | ((Experts - 1 - expert) << 1) | sign : 0u;
}

__device__ __forceinline__ float router_key_value(unsigned int key) {
    unsigned int ordered = key >> 10;
    unsigned int bits = ordered & 0x8000u ? ordered ^ 0x8000u : ordered ^ 0xffffu;
    if (ordered == 0x8000u) bits = (key & 1u) << 15;
    return key ? __uint_as_float(bits << 16) : -INFINITY;
}

constexpr int RouterCandidates = 16;
constexpr int RouterCandidateCount = RouterPerLane * RouterCandidates;
static_assert(RouterCandidateCount <= 128 && Topk <= RouterCandidates);

// Sort one 64-expert group in descending key order. Sixteen entries per
// group place the eight lists in two full wave loads for ranking.
template <bool Decode = false>
__device__ __forceinline__ unsigned int router_sort_group(unsigned int key, int lane) {
#pragma unroll
    for (int size = 2; size <= 64; size *= 2) {
#pragma unroll
        for (int distance = size / 2; distance > 0; distance /= 2) {
            unsigned int other;
            if constexpr (Decode) {
                if (distance == 1) other = __builtin_amdgcn_mov_dpp(key, 177, 15, 15, true);
                else if (distance == 2) other = __builtin_amdgcn_mov_dpp(key, 78, 15, 15, true);
                else if (distance == 4) other = __builtin_amdgcn_ds_swizzle(key, 0x101f);
                else if (distance == 8) other = __builtin_amdgcn_ds_swizzle(key, 0x201f);
                else if (distance == 16) other = __builtin_amdgcn_ds_swizzle(key, 0x401f);
                else other = __shfl_xor(key, distance, 64);
            } else {
                other = __shfl_xor(key, distance, 64);
            }
            bool take_larger = (lane & size) == 0 ? (lane & distance) == 0 : (lane & distance) != 0;
            key = take_larger ? max(key, other) : min(key, other);
        }
    }
    return key;
}

// A candidate's rank among all local lists is exact whenever it is below
// Topk: no expert omitted by a local list can reach the global top ten.
template <bool FreshLists = false, bool PublishRank = false>
__device__ __forceinline__ void router_rank_candidate(const unsigned int* candidates, unsigned int* ranked, int task, int lane,
                                                      unsigned int* rank_ready = nullptr) {
    const unsigned int* slot = candidates + task / Topk * RouterCandidates + task % Topk;
    unsigned int key = FreshLists ? __builtin_nontemporal_load(slot) : *slot;
    if (key == 0) return;
    unsigned int first = FreshLists ? __builtin_nontemporal_load(candidates + lane) : candidates[lane];
    unsigned int second = FreshLists ? __builtin_nontemporal_load(candidates + lane + 64) : candidates[lane + 64];
    int rank = __popcll(__ballot(first > key)) + __popcll(__ballot(second > key));
    if (lane == 0 && rank < Topk) {
        ranked[rank] = key;
        if constexpr (PublishRank) {
            __scoped_atomic_fetch_or(rank_ready, 1u << rank, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        }
    }
}

template <bool WriteIds = true>
__device__ __forceinline__ float router_select(const float (&values)[RouterPerLane], int* top_ids, float* top_weights, int row) {
    int lane = threadIdx.x & 63;
    float maximum = -INFINITY;
#pragma unroll
    for (int j = 0; j < RouterPerLane; ++j) maximum = fmaxf(maximum, values[j]);
    for (int offset = 32; offset > 0; offset /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    unsigned int keys[RouterPerLane];
#pragma unroll
    for (int j = 0; j < RouterPerLane; ++j) {
        keys[j] = router_key(values[j], lane + 64 * j);
    }
    unsigned int used = 0u;
    float probabilities[Topk];
    float total = 0.0f;
    float last = -INFINITY;
#pragma unroll
    for (int selected = 0; selected < Topk; ++selected) {
        unsigned int winner = 0;
#pragma unroll
        for (int j = 0; j < RouterPerLane; ++j) {
            unsigned int key = !(used & (1u << j)) ? keys[j] : 0u;
            winner = winner < key ? key : winner;
        }
#pragma unroll
        for (int offset = 32; offset > 0; offset /= 2) {
            unsigned int other = __shfl_xor(winner, offset, 64);
            winner = winner < other ? other : winner;
        }
        int best = winner ? Experts - 1 - ((winner >> 1) & (Experts - 1)) : -1;
        float value = router_key_value(winner);
        if (best >= 0 && (best & 63) == lane) used |= 1u << (best >> 6);
        probabilities[selected] = expf(value - maximum);
        total += probabilities[selected];
        if constexpr (WriteIds) {
            if (lane == 0) top_ids[row * Topk + selected] = best;
        }
        last = value;
    }
    if (lane == 0) {
#pragma unroll
        for (int selected = 0; selected < Topk; ++selected) top_weights[row * Topk + selected] = probabilities[selected] / total;
    }
    return last;
}

// Compute one exponential per selected lane, then sum in rank order.
template <bool WriteIds = true>
__device__ __forceinline__ float router_write_ranked(unsigned int winner, float value, float maximum, int* ids, float* weights, int row) {
    int lane = threadIdx.x & 63;
    float probability = expf(value - maximum);
    float total = 0.0f;
#pragma unroll
    for (int slot = 0; slot < Topk; ++slot) total += __shfl(probability, slot, 64);
    if (lane < Topk) {
        if constexpr (WriteIds) ids[row * Topk + lane] = winner ? Experts - 1 - ((winner >> 1) & (Experts - 1)) : -1;
        weights[row * Topk + lane] = probability / total;
    }
    return __shfl(value, Topk - 1, 64);
}

__device__ __forceinline__ float router_select_ranked(const float (&values)[RouterPerLane], const unsigned int* ranked, int* ids, float* weights, int row) {
    int lane = threadIdx.x & 63;
    unsigned int winner = ranked != nullptr && lane < Topk ? ranked[lane] : 0u;
    float value = router_key_value(winner);
    float maximum = __shfl(value, 0, 64);
    // Preserve the existing device expf path for extreme and nonfinite scores.
    if (!(fabsf(maximum) <= 64.0f)) return router_select(values, ids, weights, row);
    return router_write_ranked(winner, value, maximum, ids, weights, row);
}

template <bool WriteIds = true>
__device__ __forceinline__ float router_topk(const BFloat16* logits, int* top_ids, float* top_weights, int row) {
    int lane = threadIdx.x & 63;
    float values[RouterPerLane];
#pragma unroll
    for (int j = 0; j < RouterPerLane; ++j) values[j] = float(logits[row * Experts + lane + 64 * j]);
    return router_select<WriteIds>(values, top_ids, top_weights, row);
}

#ifdef FLASH_QWEN4_HC
// The packed key includes the expert ID, so valid experts have distinct
// keys. Each wave counts the keys that outrank its own expert.
__device__ __forceinline__ void router_rank_qwen4(const unsigned int* keys, unsigned int* ranked, int* ids, int expert) {
    unsigned int key = keys[expert];
    if (!key) return;
    int lane = threadIdx.x & 63;
    int rank = 0;
#pragma unroll
    for (int group = 0; group < RouterPerLane; ++group) {
        rank += __popcll(__ballot(keys[group * 64 + lane] > key));
    }
    if (lane == 0 && rank < Topk) {
        ranked[rank] = key;
        ids[rank] = expert;
    }
}

__device__ __forceinline__ void router_weights_qwen4(const BFloat16* logits, const unsigned int* ranked, float* weights) {
    int lane = threadIdx.x & 63;
    unsigned int winner = lane < Topk ? ranked[lane] : 0u;
    float value = router_key_value(winner);
    float maximum = __shfl(value, 0, 64);
    if (fabsf(maximum) <= 64.0f) router_write_ranked<false>(winner, value, maximum, nullptr, weights, 0);
    else router_topk<false>(logits, nullptr, weights, 0);
}
#endif

// Device-side stage timing. The host attaches one int64 buffer per rank; grid_sync records
// the block-0 arrival and release timestamps for each barrier.
// Layout: [0] cursor, [1] dropped flag, [2 + 2n] = stage, [3 + 2n] = ticks.
__device__ int64_t* stage_buffer = nullptr;
__device__ int64_t stage_capacity = 0;

// Per-CU timing. Same stage numbers, but *every* block records, so a trace can show what each
// compute unit was doing at any instant. Each block owns a region (no atomics, one writer):
// header [0] records-per-block, [1] dropped flag, then per block [cursor, (stage, ticks, hw_id)...].
// hw_id is SE/SH/CU of the wave that wrote the record, read from the HW_ID hardware register.
__device__ int64_t* cu_buffer = nullptr;
__device__ int64_t cu_records = 0;

// hwreg(HW_REG_HW_ID, offset 0, size 32): id | (offset << 6) | ((size - 1) << 11).
#define FLASH_HW_ID_REG 63492

__device__ __forceinline__ unsigned int hardware_id() {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_s_getreg(FLASH_HW_ID_REG);
#else
    return 0u;
#endif
}

// `ticks` is read once by stage_mark and shared with the block-0 stage record, so both streams
// carry the identical timestamp for the same mark (a second wall_clock64() after the stage
// buffer's global atomicAdd ran 1-2 us late, 2026-11-15).
__device__ __forceinline__ void cu_mark(unsigned int stage, int64_t ticks) {
    int64_t records = cu_records;
    if (cu_buffer == nullptr || records < 1 || threadIdx.x != 0) return;
    int64_t* region = cu_buffer + 2 + static_cast<int64_t>(blockIdx.x) * (1 + 3 * records);
    int64_t cursor = region[0];
    if (cursor >= records) {
        cu_buffer[1] = 1;
        return;
    }
    volatile int64_t* record = region + 1 + cursor * 3;
    record[0] = static_cast<int64_t>(stage);
    record[2] = static_cast<int64_t>(hardware_id());
    record[1] = ticks;
    region[0] = cursor + 1;
}

__device__ __forceinline__ void stage_mark(unsigned int stage) {
    if (threadIdx.x != 0 || (cu_buffer == nullptr && stage_buffer == nullptr)) return;  // timing off: no clock read
    const int64_t ticks = static_cast<int64_t>(wall_clock64());
    cu_mark(stage, ticks);
    int64_t capacity = stage_capacity;
    if (stage_buffer == nullptr || capacity < 4 || blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned long long index = atomicAdd(reinterpret_cast<unsigned long long*>(stage_buffer), 1ull);
    if (index >= static_cast<unsigned long long>(capacity / 2 - 1)) {
        stage_buffer[1] = 1;
        return;
    }
    volatile int64_t* record = stage_buffer + 2 + index * 2;
    record[0] = static_cast<int64_t>(stage);
    record[1] = ticks;
}

__device__ __forceinline__ bool grid_sync(unsigned int* state, int64_t timeout, unsigned int stage, bool mark_block_arrival = false) {
    __shared__ int success;
    if (!mark_block_arrival) stage_mark(stage + 1000);
    __threadfence();
    __syncthreads();
    if (mark_block_arrival) stage_mark(stage + 1000);
    if (threadIdx.x == 0) {
        success = 1;
        unsigned int epoch = atomicAdd(state + 1, 0u);
        unsigned int arrived = atomicAdd(state, 1u);
        if (arrived == Blocks - 1) {
            atomicExch(state, 0u);
            atomicExch(state + 1, epoch + 1);
        } else {
            int64_t begin = wall_clock64();
            while (atomicAdd(state + 1, 0u) == epoch) {
                if (atomicAdd(state + 2, 0u) || wall_clock64() - begin > timeout) {
                    atomicCAS(state + 2, 0u, stage);
                    success = 0;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (atomicAdd(state + 2, 0u)) success = 0;
    }
    __syncthreads();
    __threadfence();
    if (success) stage_mark(stage);
    return success;
}

__device__ __forceinline__ float matvec16(const BFloat16* input, const BFloat16* weight, int width, int valid_outputs = 16, int split_k = 0) {
    int lane = threadIdx.x & 63;
    Float4 accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
    float partial_sum = 0.0f;
    for (int start = 0; start < width; start += 16) {
        int column = start + (lane / 16) * 4;
        Short4 left = {0, 0, 0, 0};
        Short4 right = {0, 0, 0, 0};
        if (lane % 16 < valid_outputs) left = *reinterpret_cast<const Short4*>(weight + int64_t(lane % 16) * width + column);
        if (lane % 16 == 0) right = *reinterpret_cast<const Short4*>(input + column);
        accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left, right, accumulator);
        if (split_k && ((start + 16) % split_k == 0 || start + 16 == width)) {
            partial_sum += accumulator[0];
            accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    return split_k ? partial_sum : accumulator[0];
}

__device__ __forceinline__ void gemv(const BFloat16* input, const BFloat16* weight, BFloat16* output, float* raw, int rows, int width, int outputs, int activation) {
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    int tiles = (outputs + 15) / 16;
    for (int task = wave; task < rows * tiles; task += Blocks * 4) {
        int row = task / tiles;
        int base = task % tiles * 16;
        int valid = outputs - base < 16 ? outputs - base : 16;
        float value = matvec16(input + row * width, weight + int64_t(base) * width, width, valid, activation == 1 ? 256 : 0);
        if (lane < valid) {
            if (activation == 1) value = value * 0.25f * sigmoid(value * 0.25f);
            if (raw != nullptr) raw[row * outputs + base + lane] = value;
            if (output != nullptr) output[row * outputs + base + lane] = BFloat16(value);
        }
    }
}

template <bool InverseOnly = false>
__device__ __forceinline__ void normalize(const BFloat16* input, const BFloat16* weight, BFloat16* output,
                                          int rows, int block_offset = 0, float* inverses = nullptr) {
#ifdef FLASH_NORMALIZE_FOLDED
    // The 2026-11-26 form, kept only so a serving run can A/B the rounding without editing source
    // (SGLANG_AMD_FLASH_HIPCC_FLAGS=-DFLASH_NORMALIZE_FOLDED). Each wave sums its own quarter of the
    // columns and the four per-wave sums are folded in LDS, which gives the 2560-term square sum a
    // different tree than the one-wave form and so re-rounds every normalized tensor in the model.
    static_assert(Hidden % Threads == 0, "normalize splits Hidden evenly over the block");
    static_assert(2 * MaxRows * Branches <= Blocks, "two concurrent normalize calls must fit the grid");
    {
        int task = (int)blockIdx.x - block_offset;
        if (task < 0 || task >= rows * Branches) return;
        __shared__ float wave_sums[4];
        __shared__ float wave_inverse;
        constexpr int FoldedSteps = Hidden / Threads;
        int offset = task * Hidden;
        const BFloat16* scale = weight + (task % Branches) * Hidden;
        float values[FoldedSteps];
#pragma unroll
        for (int step = 0; step < FoldedSteps; ++step) values[step] = float(input[offset + threadIdx.x + step * Threads]);
        float sum = 0.0f;
#pragma unroll
        for (int step = 0; step < FoldedSteps; ++step) sum += values[step] * values[step];
        sum = wave_sum(sum);
        if ((threadIdx.x & 63) == 0) wave_sums[threadIdx.x / 64] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.0f;
#pragma unroll
            for (int part = 0; part < 4; ++part) total += wave_sums[part];
            wave_inverse = rsqrtf(total / Hidden + 1.0e-6f);
            if constexpr (InverseOnly) inverses[task] = wave_inverse;
        }
        if constexpr (InverseOnly) return;
        __syncthreads();
        float inverse = wave_inverse;
#pragma unroll
        for (int step = 0; step < FoldedSteps; ++step) {
            int column = threadIdx.x + step * Threads;
            output[offset + column] = BFloat16(values[step] * inverse * (1.0f + float(scale[column])));
        }
        return;
    }
#else
    // One (row, branch) task per block — rows * Branches <= MaxRows * Branches = 32 < Blocks — with
    // the four waves sharing the loads, and bit-identical to the one-wave form of 1404ec7 (2026-11-29;
    // the 11-26 4-wave rewrite folded four per-wave sums and so re-rounded every normalized tensor,
    // which costs MTP accept rate). The one-wave form had lane l own columns l + 64 * step, step
    // 0..39, square-sum ascending in step, then wave_sum. Here wave w loads steps [10w, 10w + 10) of
    // every lane, stages pairs of FP32 squares in LDS, and loads its weights before the barrier.
    // Every wave then replays the exact 40-step addition chain and the same
    // wave_sum, so all four waves hold the one-wave inverse bit for bit, and each wave writes its own
    // 10 steps with the unchanged output expression. Built with -ffp-contract=off, so the chain
    // cannot be fused differently. All threads of an active block reach the __syncthreads; inactive
    // blocks return as a unit (blockIdx guard). block_offset moves the task range to blocks
    // [block_offset, block_offset + rows * Branches) so two normalize calls in one barrier window
    // (ple 520-521) run on disjoint blocks; which block runs a task does not change its bits.
    constexpr int NormSteps = Hidden / 64;
    constexpr int WaveSteps = NormSteps / 4;
    static_assert(NormSteps % 8 == 0, "normalize stages pairs of steps across four waves");
    static_assert(2 * MaxRows * Branches <= Blocks, "two concurrent normalize calls must fit the grid");
    int task = (int)blockIdx.x - block_offset;
    if (task < 0 || task >= rows * Branches) return;
    using Float2 = float __attribute__((ext_vector_type(2)));
    __shared__ Float2 squares[NormSteps / 2][64];
    int lane = threadIdx.x & 63;
    int first = (threadIdx.x / 64) * WaveSteps;
    int offset = task * Hidden;
    const BFloat16* scale = weight + (task % Branches) * Hidden;
    float values[WaveSteps], scales[WaveSteps];
#pragma unroll
    for (int step = 0; step < WaveSteps; ++step)
        values[step] = float(input[offset + lane + (first + step) * 64]);
#pragma unroll
    for (int step = 0; step < WaveSteps; step += 2) {
        float x = values[step], y = values[step + 1];
        squares[(first + step) / 2][lane] = Float2{x * x, y * y};
    }
    if constexpr (!InverseOnly) {
#pragma unroll
        for (int step = 0; step < WaveSteps; ++step)
            scales[step] = float(scale[lane + (first + step) * 64]);
    }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int pair = 0; pair < NormSteps / 2; ++pair) {
        Float2 pair_squares = squares[pair][lane];
        sum += pair_squares[0];
        sum += pair_squares[1];
    }
    float inverse = rsqrtf(wave_sum(sum) / Hidden + 1.0e-6f);
    if constexpr (InverseOnly) {
        if (threadIdx.x == 0) inverses[task] = inverse;
        return;
    }
#pragma unroll
    for (int step = 0; step < WaveSteps; ++step) {
        int column = lane + (first + step) * 64;
        output[offset + column] = BFloat16(values[step] * inverse * (1.0f + scales[step]));
    }
    // Two normalize calls can run back to back on the same block (ple 520-521 with different
    // offsets, or a caller loop): keep the next call's LDS stores behind this call's reads.
    __syncthreads();
#endif
}

// One 16-output tile of a K = Hidden gemv, computed by one wave with loads issued ahead of the MMACs.
// matvec16 issues one load per 16 columns and then waits for it, i.e. 160 dependent memory round
// trips per tile. Here the wave keeps PipeDepth chunks of the tile in flight (chunk+PipeDepth-1 is
// prefetched while chunk is multiplied): the chained MMAC group of a chunk (~8 dependent MMACs) is
// far shorter than a cold HBM round trip, so the queue, not the FLOPs, sets the tile time. One
// accumulator is still chained over all of K in the same step order and with the same operands as
// matvec16(split_k=0), so the result is bit-identical for any depth. Lanes < 16 return the tile's
// outputs; rows >= valid read as zero weights, as in matvec16.
// Width is the K of this call (a multiple of PipeChunk: Hidden = 2560, the 768-wide attention core,
// or Hidden/2 for the K-split gate+up). Stride is the weight row stride: it equals Width everywhere
// except the K-split gate+up gemv, where each call reduces a Hidden/2 column half of a weight matrix
// stored with the full Hidden stride. With Stride defaulting to Width every existing caller and its
// bit pattern is unchanged.
constexpr int PipeChunk = 128;
constexpr int PipeSteps = PipeChunk / 16;
// Depth 3 was measured on device (2026-11-24, b1 512->64 graph): every gemv stage within 0.1 us of
// depth 2 and TPOT 25.59 vs 25.57 ms, while post/qsa/ple/tail grew 37-55 VGPRs. Keep 2.
constexpr int PipeDepth = 2;

// Override lookahead only for the router window's single-output shared gate.
// Every specialization keeps the same ascending MMAC accumulator chain.
template <int Width = Hidden, int Stride = Width, int Depth = PipeDepth, int InputRows = 1>
__device__ __forceinline__ float matvec16_pipelined(const BFloat16* input, const BFloat16* weight, int valid = 16) {
    static_assert(Width % PipeChunk == 0, "pipelined gemv width must be a multiple of PipeChunk");
    static_assert(InputRows == 1 || InputRows == 2);
    constexpr int PipeChunks = Width / PipeChunk;
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
    bool has_row = lane % 16 < valid;
    bool has_input = lane % 16 < InputRows;
    const BFloat16* source = input + (lane % InputRows) * Stride + column;
    const BFloat16* rows_weight = weight + int64_t(lane % 16) * Stride + column;
    Short4 left[Depth][PipeSteps];
    Short4 right[Depth][PipeSteps];
#pragma unroll
    for (int depth = 0; depth + 1 < Depth; ++depth) {
        if (depth >= PipeChunks) break;
#pragma unroll
        for (int step = 0; step < PipeSteps; ++step) {
            left[depth][step] = has_row ? *reinterpret_cast<const Short4*>(rows_weight + depth * PipeChunk + step * 16) : Short4{0, 0, 0, 0};
            right[depth][step] = has_input ? *reinterpret_cast<const Short4*>(source + depth * PipeChunk + step * 16) : Short4{0, 0, 0, 0};
        }
    }
    Float4 accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int chunk = 0; chunk < PipeChunks; ++chunk) {
        int current = chunk % Depth;
        if (chunk + Depth - 1 < PipeChunks) {
            int into = (chunk + Depth - 1) % Depth;
            int offset = (chunk + Depth - 1) * PipeChunk;
#pragma unroll
            for (int step = 0; step < PipeSteps; ++step) {
                left[into][step] = has_row ? *reinterpret_cast<const Short4*>(rows_weight + offset + step * 16) : Short4{0, 0, 0, 0};
                right[into][step] = has_input ? *reinterpret_cast<const Short4*>(source + offset + step * 16) : Short4{0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int step = 0; step < PipeSteps; ++step) accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left[current][step], right[current][step], accumulator);
    }
    return accumulator[0];
}

// Packed LDS holds four weights followed by their four input values. One
// 128-bit read supplies both MMAC operands. Replicating the unused tile rows
// and columns avoids lane shuffles; the consumed scalar keeps its original
// full-K accumulator chain and operand order.
template <int Width, int VectorStride = 1>
__device__ __forceinline__ Float4 packed_dot(const Short8* data, Float4 accumulator) {
    static_assert(Width % PipeChunk == 0);
    int group = (threadIdx.x & 63) / 16;
    Short8 pending[2][PipeSteps];
#pragma unroll
    for (int step = 0; step < PipeSteps; ++step) pending[0][step] = data[(step * 4 + group) * VectorStride];
#pragma unroll
    for (int chunk = 0; chunk < Width / PipeChunk; ++chunk) {
        int current = chunk % 2;
        if (chunk + 1 < Width / PipeChunk) {
#pragma unroll
            for (int step = 0; step < PipeSteps; ++step) pending[(chunk + 1) % 2][step] = data[((chunk + 1) * 32 + step * 4 + group) * VectorStride];
        }
#pragma unroll
        for (int step = 0; step < PipeSteps; ++step) {
            Short8 value = pending[current][step];
            Short4 left = __builtin_shufflevector(value, value, 0, 1, 2, 3);
            Short4 right = __builtin_shufflevector(value, value, 4, 5, 6, 7);
            accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left, right, accumulator);
        }
    }
    return accumulator;
}

__device__ __forceinline__ float shared_gate_packed(const Short8* data) {
    return packed_dot<Hidden>(data, Float4{0.0f, 0.0f, 0.0f, 0.0f})[0];
}

// Router gemv (2560 -> 512 BF16 logits). 512 / 16 = 32 tiles, so only 32 waves (blocks 0-7) work
// (~64 us per layer with matvec16, 2026-11-16). Split-K across waves would spread the work over
// more CUs but changes the rounding of the router logits. post_attention runs these tiles inline
// (shared with the shared-expert gate dot in one task space) with the same wave -> tile mapping.
constexpr int RouterTiles = Experts / 16;

// Drop-in for gemv(input, weight, output, nullptr, rows, Width, outputs, 0) with pipelined loads;
// keeps each wave's accumulation and BF16 rounding when spreading tiles across blocks.
template <int Width, bool SpreadWaves = false>
__device__ __forceinline__ void pipelined_gemv(const BFloat16* input, const BFloat16* weight, BFloat16* output, int rows, int outputs) {
    int wave_in_block = threadIdx.x / 64;
    int wave = SpreadWaves ? wave_in_block * Blocks + blockIdx.x : blockIdx.x * 4 + wave_in_block;
    int lane = threadIdx.x & 63;
    int tiles = (outputs + 15) / 16;
    for (int task = wave; task < rows * tiles; task += Blocks * 4) {
        int row = task / tiles;
        int base = task % tiles * 16;
        int valid = outputs - base < 16 ? outputs - base : 16;
        float value = matvec16_pipelined<Width>(input + row * Width, weight + int64_t(base) * Width, valid);
        if (lane < valid) output[row * outputs + base + lane] = BFloat16(value);
    }
}

// HC down projection (10240 -> 320) as split-K tasks. A plain gemv gives only rows * 20 tiles, i.e.
// 20 of 320 waves (blocks 0-4) each walking all 640 K steps while 75 blocks wait in the barrier
// (layer 8 gdn mix.down ~276 us, 2026-11-16). Each task here is one 16-output tile x one 256-column
// chunk (the same chunks matvec16 split_k=256 sums), so 800 tasks at b1 cover every wave.
constexpr int DownChunk = 256;
constexpr int DownChunks = Hyper / DownChunk;
constexpr int DownTiles = Lowrank / 16;
constexpr int NormEpochOffset = 8;
// The host allocates partials as (MaxRows, DownChunks, Lowrank) floats for this split-K, and the
// K-split gemvs (post router / gate+up, gdn qkvz / output, qsa qkv+index) reuse it as scratch
// while the mix-down values are dead. Each of them static_asserts its peak against this.
constexpr int PartialFloats = MaxRows * DownChunks * Lowrank;

template <bool BranchPipelined = false>
__device__ __forceinline__ void mix_down_partials(const MixArguments& args, unsigned int epoch = 0, unsigned int stage = 0) {
    static_assert(Hidden % DownChunk == 0 && Threads / 64 == Branches);
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
#ifdef FLASH_QWEN4_HC
    // Give each CU six or seven consecutive tiles. The partition aligns
    // with branch boundaries so each wave waits for only its own branch.
    constexpr int Tasks = DownChunks * DownTiles;
    static_assert(Blocks % Branches == 0);
    int branch = BranchPipelined ? blockIdx.x / (Blocks / Branches) : threadIdx.x / 64;
    int begin = BranchPipelined ? blockIdx.x * Tasks / Blocks + threadIdx.x / 64 : wave;
    int end = BranchPipelined ? (blockIdx.x + 1) * Tasks / Blocks : args.rows * Tasks;
    constexpr int stride = BranchPipelined ? Threads / 64 : Blocks * 4;
#else
    constexpr int TasksPerBranch = Hidden / DownChunk * DownTiles;
    int branch = threadIdx.x / 64;
    int begin = BranchPipelined ? branch * TasksPerBranch + blockIdx.x : wave;
    int end = BranchPipelined ? (branch + 1) * TasksPerBranch : args.rows * DownChunks * DownTiles;
    constexpr int stride = BranchPipelined ? Blocks : Blocks * 4;
#endif
    for (int task = begin; task < end; task += stride) {
        int row = task / (DownChunks * DownTiles);
        int chunk = task / DownTiles % DownChunks;
        int tile = task % DownTiles;
        const BFloat16* source = args.normalized + row * Hyper + chunk * DownChunk + column;
        const BFloat16* rows_weight = args.down_weight + int64_t(tile * 16 + lane % 16) * Hyper + chunk * DownChunk + column;
        Short4 left[DownChunk / 16];
        Short4 right[DownChunk / 16];
#pragma unroll
        for (int step = 0; step < DownChunk / 16; ++step) {
            left[step] = *reinterpret_cast<const Short4*>(rows_weight + step * 16);
            if constexpr (!BranchPipelined) {
                right[step] = lane % 16 == 0 ? *reinterpret_cast<const Short4*>(source + step * 16) : Short4{0, 0, 0, 0};
            }
        }
        if constexpr (BranchPipelined) {
            // Each wave stays on its branch. The four lanes that load its
            // input acquire the ready epoch after issuing the weight loads.
            if (task == begin && lane % 16 == 0) {
                const unsigned int* ready = args.synchronization + NormEpochOffset + branch;
                int64_t start = wall_clock64();
                while (__scoped_atomic_load_n(ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != epoch) {
                    if (wall_clock64() - start > args.timeout_ticks) {
                        atomicCAS(args.synchronization + 2, 0u, stage);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
#pragma unroll
            for (int step = 0; step < DownChunk / 16; ++step) {
                right[step] = lane % 16 == 0 ? *reinterpret_cast<const Short4*>(source + step * 16) : Short4{0, 0, 0, 0};
            }
        }
        Float4 accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int step = 0; step < DownChunk / 16; ++step) accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left[step], right[step], accumulator);
        if (lane < 16) args.partials[(row * DownChunks + chunk) * Lowrank + tile * 16 + lane] = accumulator[0];
    }
}

// Every block sums the chunk partials in chunk order (bit-identical to matvec16 split_k=256),
// applies the activation and keeps the BF16 low-rank row in LDS for mix.up. Block 0 also writes
// args.lowrank for diagnostics.
__device__ __forceinline__ void mix_down_reduce(const float* partials, BFloat16* shared, BFloat16* lowrank, int rows) {
    for (int index = threadIdx.x; index < rows * Lowrank; index += Threads) {
        int row = index / Lowrank;
        const float* source = partials + row * DownChunks * Lowrank + index % Lowrank;
        float value = 0.0f;
#pragma unroll
        for (int chunk = 0; chunk < DownChunks; ++chunk) value += source[chunk * Lowrank];
        value = value * 0.25f * sigmoid(value * 0.25f);
        shared[index] = BFloat16(value);
        if (blockIdx.x == 0) lowrank[index] = shared[index];
    }
    __syncthreads();
}

// The first four columns of the MMAC tile carry four verify rows.
// Its single lhs load (the weights) supplies all four columns.
// Each group of 16 lanes returns one column in accumulator[0].
constexpr int MixRowsPerTile = 4;

__device__ __forceinline__ void mix_down_verify(const BFloat16* input, const BFloat16* weight, float* partials, int rows) {
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
    int input_row = lane % 16;
    for (int task = wave; task < (rows / MixRowsPerTile) * DownChunks * DownTiles; task += Blocks * 4) {
        int first_row = task / (DownChunks * DownTiles) * MixRowsPerTile;
        int chunk = task / DownTiles % DownChunks;
        int tile = task % DownTiles;
        const BFloat16* source = input + (first_row + input_row % MixRowsPerTile) * Hyper + chunk * DownChunk + column;
        const BFloat16* rows_weight = weight + int64_t(tile * 16 + lane % 16) * Hyper + chunk * DownChunk + column;
        Short4 left[DownChunk / 16];
        Short4 right[DownChunk / 16];
#pragma unroll
        for (int step = 0; step < DownChunk / 16; ++step) {
            left[step] = *reinterpret_cast<const Short4*>(rows_weight + step * 16);
            right[step] = input_row < MixRowsPerTile ? *reinterpret_cast<const Short4*>(source + step * 16) : Short4{0, 0, 0, 0};
        }
        Float4 accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int step = 0; step < DownChunk / 16; ++step) accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left[step], right[step], accumulator);
        int row = first_row + lane / 16;
        partials[(row * DownChunks + chunk) * Lowrank + tile * 16 + lane % 16] = accumulator[0];
    }
}

__device__ __forceinline__ void mix_up_verify(const BFloat16* input, const BFloat16* weight, float* gates, int rows) {
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
    int input_row = lane % 16;
    constexpr int Tiles = Hyper / 16;
    for (int task = wave; task < (rows / MixRowsPerTile) * Tiles; task += Blocks * 4) {
        int first_row = task / Tiles * MixRowsPerTile;
        int base = task % Tiles * 16;
        const BFloat16* source = input + (first_row + input_row % MixRowsPerTile) * Lowrank + column;
        const BFloat16* rows_weight = weight + int64_t(base + lane % 16) * Lowrank + column;
        Float4 accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int start = 0; start < Lowrank; start += 16) {
            Short4 left = *reinterpret_cast<const Short4*>(rows_weight + start);
            Short4 right = input_row < MixRowsPerTile ? *reinterpret_cast<const Short4*>(source + start) : Short4{0, 0, 0, 0};
            accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left, right, accumulator);
        }
        int row = first_row + lane / 16;
        gates[row * Hyper + base + lane % 16] = accumulator[0];
    }
}

#ifdef FLASH_QWEN4_HC
__device__ __forceinline__ void mix_up_branch_decode(const MixArguments& args, const BFloat16* lowrank, unsigned int stage) {
    constexpr int TileColumns = 16;
    constexpr int TilesPerBlock = (Hidden + Blocks * TileColumns - 1) / (Blocks * TileColumns);
    constexpr int ColumnsPerBlock = TilesPerBlock * TileColumns;
    static_assert(Threads / 64 == Branches && Hidden / Blocks > (TilesPerBlock - 1) * TileColumns);
    __shared__ float terms[Branches][ColumnsPerBlock];
    int branch = threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    // Give every CU 25 or 26 columns. Its four waves can still fold all
    // residual branches in LDS after the full tile and the partial tile.
    int begin = blockIdx.x * Hidden / Blocks;
    int columns = (blockIdx.x + 1) * Hidden / Blocks - begin;
    for (int tile = 0; tile < TilesPerBlock; ++tile) {
        int local_column = tile * TileColumns;
        int valid = tile == TilesPerBlock - 1 ? columns - local_column : TileColumns;
        int offset = branch * Hidden + begin + local_column;
        float gate = matvec16_pipelined<Lowrank>(lowrank, args.up_weight + int64_t(offset) * Lowrank, valid);
        if (lane < valid) {
            args.gates[offset + lane] = gate;
            terms[branch][local_column + lane] = sigmoid(gate) * float(args.normalized[offset + lane]);
        }
    }
    __syncthreads();
    stage_mark(stage);
    if (threadIdx.x < columns) {
        float value = 0.0f;
        for (int branch = 0; branch < Branches; ++branch) value += terms[branch][threadIdx.x];
        args.output[begin + threadIdx.x] = BFloat16(value * 0.25f);
    }
}
#else
__device__ __forceinline__ void mix_up_branch_decode(const MixArguments& args, const BFloat16* lowrank, unsigned int stage) {
    constexpr int TileColumns = 16;
    constexpr int Tiles = Hidden / TileColumns;
    constexpr bool EvenTiles = Tiles % Blocks == 0;
    constexpr int TilesPerBlock = (Tiles + Blocks - 1) / Blocks;
    constexpr int ColumnsPerBlock = TilesPerBlock * TileColumns;
    constexpr int TileStride = EvenTiles ? 1 : Blocks;
    static_assert(Hidden % TileColumns == 0 && Threads / 64 == Branches);
    __shared__ float terms[Branches][ColumnsPerBlock];
    int branch = threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    int first_tile = blockIdx.x * (EvenTiles ? TilesPerBlock : 1);
    for (int tile = 0; tile < TilesPerBlock; ++tile) {
        int tile_index = first_tile + tile * TileStride;
        if constexpr (!EvenTiles) {
            if (tile_index >= Tiles) break;
        }
        int offset = branch * Hidden + tile_index * TileColumns;
        float gate = matvec16(lowrank, args.up_weight + int64_t(offset) * Lowrank, Lowrank);
        if (lane < TileColumns) {
            args.gates[offset + lane] = gate;
            terms[branch][tile * TileColumns + lane] = sigmoid(gate) * float(args.normalized[offset + lane]);
        }
    }
    stage_mark(stage);
    __syncthreads();
    if (threadIdx.x < ColumnsPerBlock) {
        int tile_index = first_tile + threadIdx.x / TileColumns * TileStride;
        if constexpr (!EvenTiles) {
            if (tile_index >= Tiles) return;
        }
        float value = 0.0f;
        for (int branch = 0; branch < Branches; ++branch) value += terms[branch][threadIdx.x];
        args.output[tile_index * TileColumns + threadIdx.x % TileColumns] = BFloat16(value * 0.25f);
    }
}
#endif

#ifndef FLASH_QWEN4_HC
constexpr int DecodeMixInverseOffset = DownChunks * Lowrank;

__device__ __forceinline__ bool run_mix_decode_tiled(MixArguments args, unsigned int stage) {
    constexpr int ChunksPerBranch = Hidden / DownChunk;
    constexpr int BlocksPerChunk = Blocks / DownChunks;
    constexpr int TilesPerBlock = DownTiles / BlocksPerChunk;
    constexpr int Steps = DownChunk / 16;
    static_assert(Blocks % DownChunks == 0 && DownTiles % BlocksPerChunk == 0);
    static_assert(DownChunk == Threads && DecodeMixInverseOffset + Branches <= PartialFloats);

    unsigned int epoch = __scoped_atomic_load_n(args.synchronization + 1,
                                               __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1;
    // Two blocks share a down chunk. Each scales its own LDS copy
    // and computes a disjoint band of output tiles.
    int chunk = blockIdx.x % DownChunks;
    int branch = chunk / ChunksPerBranch;
    int tile_begin = blockIdx.x / DownChunks * TilesPerBlock;
    int offset = chunk * DownChunk + threadIdx.x;
    int lane = threadIdx.x & 63;
    int column = lane / 16 * 4;
    int wave = threadIdx.x / 64;

    float x = float(args.input[offset]);
    float scale = float(args.norm_weight[offset]);

    // The first four blocks publish the original ordered RMS inverses.
    normalize<true>(args.input, args.norm_weight, args.normalized, 1, 0, args.partials + DecodeMixInverseOffset);
    if (blockIdx.x < Branches && threadIdx.x == 0) {
        __scoped_atomic_store_n(args.synchronization + NormEpochOffset + blockIdx.x,
                                epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }

    __shared__ float inverse;
    __shared__ bool ready;
    if (threadIdx.x == 0) {
        int64_t begin = wall_clock64();
        ready = true;
        const unsigned int* flag = args.synchronization + NormEpochOffset + branch;
        while (__scoped_atomic_load_n(flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != epoch) {
            if (wall_clock64() - begin > args.timeout_ticks) {
                atomicCAS(args.synchronization + 2, 0u, stage);
                ready = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (ready) inverse = args.partials[DecodeMixInverseOffset + branch];
    }
    __syncthreads();

    __shared__ __align__(16) uint16_t normalized[DownChunk];
    if (ready) {
        BFloat16 value(x * inverse * (1.0f + scale));
        normalized[threadIdx.x] = value.data;
        // Publish one copy for the later mix-up and attention gates.
        if (blockIdx.x < DownChunks) args.normalized[offset] = value;
    }
    __syncthreads();
    stage_mark(stage);

    if (ready) {
        Short4 input[Steps];
#pragma unroll
        for (int step = 0; step < Steps; ++step) {
            input[step] = lane % 16 == 0
                ? *reinterpret_cast<const Short4*>(normalized + column + step * 16) : Short4{};
        }
        for (int tile = tile_begin + wave; tile < tile_begin + TilesPerBlock; tile += Threads / 64) {
            const BFloat16* weight = args.down_weight
                + int64_t(tile * 16 + lane % 16) * Hyper + chunk * DownChunk + column;
            Short4 left[Steps];
#pragma unroll
            for (int step = 0; step < Steps; ++step) {
                left[step] = *reinterpret_cast<const Short4*>(weight + step * 16);
            }
            Float4 accumulator{};
#pragma unroll
            for (int step = 0; step < Steps; ++step) {
                accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left[step], input[step], accumulator);
            }
            if (lane < 16) args.partials[chunk * Lowrank + tile * 16 + lane] = accumulator[0];
        }
    }
    if (!grid_sync(args.synchronization, args.timeout_ticks, stage + 1)) return false;

    __shared__ __align__(16) uint16_t lowrank_bits[Lowrank];
    auto* lowrank = reinterpret_cast<BFloat16*>(lowrank_bits);
    mix_down_reduce(args.partials, lowrank, args.lowrank, 1);
    mix_up_branch_decode(args, lowrank, stage + 2);
    return grid_sync(args.synchronization, args.timeout_ticks, stage + 3);
}
#endif

template <bool MultiRow = false, bool PreparedNorm = false>
__device__ __forceinline__ bool run_mix(MixArguments args, unsigned int stage) {
    __shared__ __align__(16) unsigned short lowrank_bits[MaxRows * Lowrank];
    BFloat16* lowrank_shared = reinterpret_cast<BFloat16*>(lowrank_bits);
    bool pipeline = !MultiRow && !PreparedNorm && args.rows == 1;
    unsigned int epoch = pipeline ? __scoped_atomic_load_n(args.synchronization + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1 : 0;
    if constexpr (PreparedNorm) {
        for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Hyper; index += Blocks * Threads) {
            float inverse = args.partials[index / Hidden];
            args.normalized[index] = BFloat16(float(args.input[index]) * inverse * (1.0f + float(args.norm_weight[index % Hyper])));
        }
    } else {
        normalize(args.input, args.norm_weight, args.normalized, args.rows);
    }
    if (pipeline) {
        if (blockIdx.x < Branches) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                __scoped_atomic_store_n(args.synchronization + NormEpochOffset + blockIdx.x,
                                        epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        stage_mark(stage);
        mix_down_partials<true>(args, epoch, stage);
    } else {
        if (!grid_sync(args.synchronization, args.timeout_ticks, stage)) return false;
        if constexpr (MultiRow) mix_down_verify(args.normalized, args.down_weight, args.partials, args.rows);
        else mix_down_partials(args);
    }
#ifdef FLASH_QWEN4_HC
    if (!grid_sync(args.synchronization, args.timeout_ticks, stage + 1, pipeline)) return false;
#else
    if (!grid_sync(args.synchronization, args.timeout_ticks, stage + 1)) return false;
#endif
    mix_down_reduce(args.partials, lowrank_shared, args.lowrank, args.rows);
    if (!MultiRow && args.rows == 1) {
        mix_up_branch_decode(args, lowrank_shared, stage + 2);
        return grid_sync(args.synchronization, args.timeout_ticks, stage + 3);
    }
    if constexpr (MultiRow) mix_up_verify(lowrank_shared, args.up_weight, args.gates, args.rows);
    else gemv(lowrank_shared, args.up_weight, nullptr, args.gates, args.rows, Lowrank, Hyper, 0);
    if (!grid_sync(args.synchronization, args.timeout_ticks, stage + 2)) return false;
    for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Hidden; index += Blocks * Threads) {
        int row = index / Hidden;
        int column = index % Hidden;
        float value = 0.0f;
        for (int branch = 0; branch < Branches; ++branch) {
            int offset = row * Hyper + branch * Hidden + column;
            value += sigmoid(args.gates[offset]) * float(args.normalized[offset]);
        }
        args.output[index] = BFloat16(value * 0.25f);
    }
    return grid_sync(args.synchronization, args.timeout_ticks, stage + 3);
}

// Block 0 only: spin until every peer has raised its flag for `epoch` (consumed = our reads
// were logged on the peers, published = their values arrived). No grid barrier; callers add
// their own. peer_wait keeps its failure code in state[2]/peers->failure like the grid waits.
__device__ __forceinline__ void flag_wait(SyncArguments sync, bool consumed, unsigned int epoch, unsigned int stage) {
    if (blockIdx.x == 0 && threadIdx.x < Ranks) {
        int64_t begin = wall_clock64();
        int peer = threadIdx.x;
        {
            unsigned int* flag = consumed ? &sync.peers[sync.rank]->consumed[peer] : &sync.peers[sync.rank]->published[peer];
            while (__scoped_atomic_load_n(flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < epoch) {
                if (wall_clock64() - begin > sync.timeout_ticks) {
                    sync.state[4] = epoch;
                    sync.state[5] = peer;
                    sync.state[6] = __scoped_atomic_load_n(flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                    sync.state[7] = sync.rank;
                    atomicCAS(sync.state + 2, 0u, stage);
                    __scoped_atomic_store_n(&sync.peers[sync.rank]->failure, stage, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
}

__device__ __forceinline__ bool peer_wait(SyncArguments sync, bool consumed, unsigned int epoch, unsigned int stage) {
    flag_wait(sync, consumed, epoch, stage);
    return grid_sync(sync.state, sync.timeout_ticks, stage);
}

__device__ __forceinline__ float read_peer_epoch(SyncArguments sync, int peer, int index, unsigned int epoch, unsigned int failure_stage) {
    int64_t begin = wall_clock64();
    unsigned int low = __scoped_atomic_load_n(&sync.peers[peer]->values[index * 2], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    unsigned int high = __scoped_atomic_load_n(&sync.peers[peer]->values[index * 2 + 1], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    while ((low >> 8) != epoch || (high >> 8) != epoch) {
        if ((low >> 8) > epoch || (high >> 8) > epoch || wall_clock64() - begin > sync.timeout_ticks) {
            atomicCAS(sync.state + 2, 0u, failure_stage);
            break;
        }
        __builtin_amdgcn_s_sleep(1);
        __builtin_amdgcn_buffer_wbinvl1_vol();
        __builtin_amdgcn_s_dcache_inv_vol();
        low = __scoped_atomic_load_n(&sync.peers[peer]->values[index * 2], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        high = __scoped_atomic_load_n(&sync.peers[peer]->values[index * 2 + 1], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
    return __uint_as_float(((low & 255u) | ((high & 255u) << 8)) << 16);
}

__device__ __forceinline__ BFloat16 inject_value(float value, float residual, float gate) {
    float scale = 2.0f * sigmoid(gate * 0.25f);
    return BFloat16(fmaf(scale, value, residual));
}

#ifndef FLASH_QWEN4_HC
// At batch 1, all four waves on each block load eight peers for 32
// output elements. Lanes read independently, then shuffle the values
// into the original FP32 rank-addition order.
template <bool InjectAttention = false>
__device__ __forceinline__ void reduce_decode_peers(BFloat16* output, SyncArguments sync, unsigned int epoch,
                                                    unsigned int failure_stage, const PostArguments* post = nullptr) {
    constexpr int WaveSize = 64;
    constexpr int ValuesPerBlock = Threads / Ranks;
    constexpr int ValuesPerWave = WaveSize / Ranks;
    static_assert(WaveSize % Ranks == 0 && Blocks * ValuesPerBlock == Hidden);
    int wave = threadIdx.x / WaveSize;
    int lane = threadIdx.x % WaveSize;
    int element = lane % ValuesPerWave;
    int index = blockIdx.x * ValuesPerBlock + wave * ValuesPerWave + element;
    float peer_value = read_peer_epoch(sync, lane / ValuesPerWave, index, epoch, failure_stage);
    float value = 0.0f;
#pragma unroll
    for (int peer = 0; peer < Ranks; ++peer) {
        value += __shfl(peer_value, peer * ValuesPerWave + element, WaveSize);
    }
    unsigned int bits = __float_as_uint(value) >> 16;
    if (lane < ValuesPerWave) reinterpret_cast<unsigned short*>(output)[index] = bits;
    if constexpr (InjectAttention) {
        static_assert(Branches <= Ranks);
        // Each group of eight lanes has the same sums. Give four groups
        // one residual branch each, with the original BF16 truncation.
        int branch = lane / ValuesPerWave;
        if (branch < Branches) {
            int offset = branch * Hidden + index;
            post->post_attention[offset] = inject_value(__uint_as_float(bits << 16),
                                                        float(post->residual[offset]), post->inject_gates[branch]);
        }
    }
}

// Spread the four-row reduction over the entire grid. Keep contiguous
// peer reads, and use the local value that was published at this epoch.
__device__ __forceinline__ void reduce_four_row_peers(const BFloat16* local, BFloat16* output, SyncArguments sync, unsigned int epoch, unsigned int failure_stage) {
    constexpr int ValuesPerBlock = Threads / 2;
    static_assert(Blocks * ValuesPerBlock == 4 * Hidden);
    if (threadIdx.x >= ValuesPerBlock) return;
    int index = blockIdx.x * ValuesPerBlock + threadIdx.x;
    float value = 0.0f;
#pragma unroll
    for (int peer = 0; peer < Ranks; ++peer) {
        value += peer == sync.rank ? float(local[index]) : read_peer_epoch(sync, peer, index, epoch, failure_stage);
    }
    reinterpret_cast<unsigned short*>(output)[index] = __float_as_uint(value) >> 16;
}
#else
// Each wave loads 16 consecutive columns from four peers in parallel.
// Assign waves across CUs first and keep the original FP32 rank order.
template <bool InjectAttention, bool InjectMoe>
__device__ __forceinline__ void reduce_qwen4_peers(BFloat16* output, SyncArguments sync, unsigned int epoch,
                                                 unsigned int failure_stage, const PostArguments* post) {
    constexpr int WaveSize = 64;
    constexpr int ColumnsPerWave = WaveSize / Ranks;
    constexpr int Tasks = Hidden / ColumnsPerWave;
    static_assert(WaveSize % Ranks == 0 && Hidden % ColumnsPerWave == 0);
    static_assert(Tasks <= Blocks * (Threads / WaveSize));
    int task = (threadIdx.x / WaveSize) * Blocks + blockIdx.x;
    if (task >= Tasks) return;
    int lane = threadIdx.x % WaveSize;
    int column = lane % ColumnsPerWave;
    int index = task * ColumnsPerWave + column;
    float peer_value = read_peer_epoch(sync, lane / ColumnsPerWave, index, epoch, failure_stage);
    float sum = 0.0f;
#pragma unroll
    for (int peer = 0; peer < Ranks; ++peer) {
        sum += __shfl(peer_value, peer * ColumnsPerWave + column, WaveSize);
    }
    BFloat16 reduced(sum);
    if (lane < ColumnsPerWave) output[index] = reduced;
    if constexpr (InjectAttention || InjectMoe) {
        static_assert(Ranks == Branches);
        int branch = lane / ColumnsPerWave;
        int offset = branch * Hidden + index;
        const BFloat16* residual = InjectMoe ? post->post_attention : post->residual;
        BFloat16* output = InjectMoe ? post->output : post->post_attention;
        output[offset] = inject_value(float(reduced), float(residual[offset]), post->inject_gates[branch]);
    }
}
#endif

// Every producer reuses the same peer mailbox. Guard the previous epoch
// before bumping it, so a preceding consumer can finish without holding
// up intervening kernels that only use rank-local data. All guard lanes
// are in wave 0, which also contains the lane that increments the epoch.
__device__ __forceinline__ void advance_peer_epoch(SyncArguments sync, unsigned int wait_stage) {
    if (blockIdx.x != 0) return;
    unsigned int previous_epoch = threadIdx.x < Ranks ? atomicAdd(sync.state + 3, 0u) : 0u;
    flag_wait(sync, true, previous_epoch, wait_stage);
    if (threadIdx.x == 0) {
        unsigned int previous = atomicAdd(sync.state + 3, 1u);
        if (previous >= 0xffffffu) atomicCAS(sync.state + 2, 0u, 900u);
    }
}

#ifdef FLASH_QWEN4_HC
__device__ __forceinline__ void publish_qwen4_moe(const PostArguments& args, SyncArguments sync, unsigned int epoch) {
    int column = blockIdx.x * Hidden / Blocks + threadIdx.x;
    if (column < (blockIdx.x + 1) * Hidden / Blocks) {
        float routed = 0.0f;
        for (int i = 0; i < Topk; ++i) routed += float(args.expert_output[i * Hidden + column]);
        float shared = float(args.expert_output[Topk * Hidden + column]);
        BFloat16 local(fmaf(shared, sigmoid(args.inject_gates[Branches]), float(BFloat16(routed))));
        args.local_moe[column] = local;
        unsigned int bits = local.data;
        unsigned int low = (epoch << 8) | (bits & 255u);
        unsigned int high = (epoch << 8) | (bits >> 8);
        __scoped_atomic_store_n(&sync.peers[sync.rank]->values[column * 2], low, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&sync.peers[sync.rank]->values[column * 2 + 1], high, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}
#endif

// Post attention defers its consumed wait to the MoE publish. Batch-1
// decode and verify defer the MoE wait to the next mailbox producer.
template <bool InjectAttention = false, bool ParallelPeerReads = false, bool CombineMoe = false>
__device__ __forceinline__ bool all_reduce(const BFloat16* input, BFloat16* output, int count, SyncArguments sync,
                                           unsigned int stage, bool wait_consumed = true, const PostArguments* post = nullptr) {
    if constexpr (!CombineMoe) {
        advance_peer_epoch(sync, 48);
        if (!grid_sync(sync.state, sync.timeout_ticks, stage)) return false;
    }
    unsigned int epoch = CombineMoe ? __scoped_atomic_load_n(sync.state + 3, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
                                    : atomicAdd(sync.state + 3, 0u);
#ifdef FLASH_QWEN4_HC
    if constexpr (CombineMoe) {
        publish_qwen4_moe(*post, sync, epoch);
    } else
#endif
    for (int index = blockIdx.x * Threads + threadIdx.x; index < count; index += Blocks * Threads) {
        unsigned int bits = reinterpret_cast<const unsigned short*>(input)[index];
        unsigned int low = (epoch << 8) | (bits & 255u);
        unsigned int high = (epoch << 8) | (bits >> 8);
        __scoped_atomic_store_n(&sync.peers[sync.rank]->values[index * 2], low, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&sync.peers[sync.rank]->values[index * 2 + 1], high, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    __threadfence_system();
    if (!grid_sync(sync.state, sync.timeout_ticks, stage + 1, CombineMoe)) return false;
    if (blockIdx.x == 0 && threadIdx.x < Ranks) __scoped_atomic_store_n(&sync.peers[threadIdx.x]->published[sync.rank], epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#ifdef FLASH_QWEN4_HC
    if constexpr (ParallelPeerReads) {
        reduce_qwen4_peers<InjectAttention, CombineMoe>(output, sync, epoch, stage + 2, post);
    } else
#else
    if constexpr (InjectAttention) {
        reduce_decode_peers<true>(output, sync, epoch, stage + 2, post);
    } else if (!wait_consumed && count == Hidden) {
        reduce_decode_peers(output, sync, epoch, stage + 2);
    } else if (!wait_consumed && count == 4 * Hidden) {
        reduce_four_row_peers(input, output, sync, epoch, stage + 2);
    } else
#endif
    {
        for (int index = blockIdx.x * Threads + threadIdx.x; index < count; index += Blocks * Threads) {
            float value = 0.0f;
            for (int peer = 0; peer < Ranks; ++peer) {
                value += read_peer_epoch(sync, peer, index, epoch, stage + 2);
            }
#ifdef FLASH_QWEN4_HC
            output[index] = BFloat16(value);
#else
            reinterpret_cast<unsigned short*>(output)[index] = __float_as_uint(value) >> 16;
#endif
        }
    }
    __threadfence_system();
    // Acknowledge this epoch after all peer reads, using the same barrier
    // to make the injected residual visible to the next mix.
    unsigned int reduction_stage = stage + 3;
#ifdef FLASH_QWEN4_HC
    if constexpr (CombineMoe) reduction_stage = 55;
#else
    if constexpr (InjectAttention) reduction_stage = 19;
#endif
    if (!grid_sync(sync.state, sync.timeout_ticks, reduction_stage, ParallelPeerReads)) return false;
    if (blockIdx.x == 0 && threadIdx.x < Ranks) __scoped_atomic_store_n(&sync.peers[threadIdx.x]->consumed[sync.rank], epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    if (!wait_consumed) return true;
    return peer_wait(sync, true, epoch, stage + 4);
}

// The inject gate dots without their barrier. post_attention calls this without an immediately
// following barrier so the dots overlap neighbouring work: round 1 with the attention all-reduce's
// peer wait, round 2 with the router phase, where the blocks that do no router tile would
// otherwise park. One (row, branch) dot per block instead of one row per block with the four
// branches in sequence: at b1 that is four blocks in parallel doing full-width dots instead of
// one block chained through four (the dot is latency-bound on its 160 scalar loads per thread,
// so the window scales with blocks, not FLOPs). block_offset shifts which blocks take the tasks:
// round 2 passes Blocks - rows * Branches so the dots sit on the top blocks. Decode reserves
// those blocks for inject, with the shared-gate blocks immediately below them. Verify keeps
// the contiguous router mapping, where a block may run a router tile before its inject dot.
// Each task keeps the
// fused form's loop nest, thread mapping and shuffle order, and the 8 partials are summed in the
// same ascending order (old thread `branch`, now thread 0 — identical addition chain), so the
// gate values are bit-identical. rows * Branches <= 32 < Blocks, so a block takes at most one task.
__device__ __forceinline__ void inject_gate_dots(const BFloat16* normalized, const BFloat16* weight, float* gates, int rows, int block_offset = 0) {
    int task = (int)blockIdx.x - block_offset;
    if (task < 0 || task >= rows * Branches) return;
    int row = task / Branches;
    int branch = task % Branches;
    __shared__ float partials[8];
    float sum = 0.0f;
    static_assert(Hyper % (Threads * 8) == 0);
    for (int vector = 0; vector < Hyper / (Threads * 8); ++vector) {
        int offset = (threadIdx.x + vector * Threads) * 8;
        for (int pair = 0; pair < 4; ++pair) {
            int column = offset + pair * 2;
            float first = float(normalized[row * Hyper + column]) * float(weight[branch * Hyper + column]);
            float second = float(normalized[row * Hyper + column + 1]) * float(weight[branch * Hyper + column + 1]);
            sum += first + second;
        }
    }
    for (int distance = 16; distance > 0; distance /= 2) sum += __shfl_xor(sum, distance, 32);
    if (threadIdx.x % 32 == 0) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int split = 0; split < 8; ++split) total += partials[split];
        gates[row * Branches + branch] = total;
    }
}

// The scale-and-add half of inject(). Gates for rows in [0, rows) live at [0, rows * Branches);
// the shared-expert MoE gate post_attention keeps at [rows * Branches, rows * (Branches + 1)).
template <int FirstBlock = 0>
__device__ __forceinline__ void inject_add(const BFloat16* block, const BFloat16* residual, const float* gates, BFloat16* output, int rows) {
    int block_index = int(blockIdx.x) - FirstBlock;
    if (block_index < 0) return;
    for (int index = block_index * Threads + threadIdx.x; index < rows * Hyper; index += (Blocks - FirstBlock) * Threads) {
        int row = index / Hyper;
        int branch = index % Hyper / Hidden;
        int column = index % Hidden;
        output[index] = inject_value(float(block[row * Hidden + column]), float(residual[index]), gates[row * Branches + branch]);
    }
}

__device__ __forceinline__ bool inject(const BFloat16* block, const BFloat16* residual, const BFloat16* normalized, const BFloat16* weight, float* gates, BFloat16* output, int rows, SyncArguments sync, unsigned int stage) {
    inject_gate_dots(normalized, weight, gates, rows);
    if (!grid_sync(sync.state, sync.timeout_ticks, stage)) return false;
    inject_add(block, residual, gates, output, rows);
    return grid_sync(sync.state, sync.timeout_ticks, stage + 1);
}

__global__ __launch_bounds__(Threads, 1) void hc_mix(MixArguments args) {
    stage_mark(700);
    bool complete = run_mix(args, 1);
#ifdef FLASH_QWEN4_HC
    if (!complete) __builtin_trap();
#endif
    if (complete && blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(args.executions, 1);
}

#ifndef FLASH_QWEN4_HC
__device__ __forceinline__ void publish_moe_value(const PostArguments& args, unsigned int epoch, int index, BFloat16 value) {
    args.local_moe[index] = value;
    unsigned int bits = value.data;
    auto* words = args.sync.peers[args.sync.rank]->values + index * 2;
    __scoped_atomic_store_n(words, (epoch << 8) | (bits & 255u), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(words + 1, (epoch << 8) | (bits >> 8), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

// Batch 1 assigns 32 columns to every CU. Each wave loads eight columns
// from eight experts in parallel, then loads the remaining three slots.
__device__ __forceinline__ void combine_decode_moe(const PostArguments& args, unsigned int epoch) {
    constexpr int WaveSize = 64;
    constexpr int ValuesPerBlock = Hidden / Blocks;
    constexpr int ValuesPerWave = ValuesPerBlock / (Threads / WaveSize);
    constexpr int FirstSlots = WaveSize / ValuesPerWave;
    static_assert(Blocks * ValuesPerBlock == Hidden && ValuesPerWave == 8);
    static_assert(FirstSlots < Topk && Topk + 1 <= 2 * FirstSlots);
    int lane = threadIdx.x % WaveSize;
    int slot = lane / ValuesPerWave;
    int column = lane % ValuesPerWave;
    int index = blockIdx.x * ValuesPerBlock + threadIdx.x / WaveSize * ValuesPerWave + column;
    float first = float(args.expert_output[slot * Hidden + index]);
    float last = slot + FirstSlots <= Topk ? float(args.expert_output[(slot + FirstSlots) * Hidden + index]) : 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int expert = 0; expert < FirstSlots; ++expert) {
        sum += __shfl(first, expert * ValuesPerWave + column, WaveSize);
    }
#pragma unroll
    for (int expert = FirstSlots; expert < Topk; ++expert) {
        sum += __shfl(last, (expert - FirstSlots) * ValuesPerWave + column, WaveSize);
    }
    float shared = __shfl(last, (Topk - FirstSlots) * ValuesPerWave + column, WaveSize);
    if (lane < ValuesPerWave) {
        float routed = float(BFloat16(sum));
        BFloat16 value(fmaf(shared, sigmoid(args.inject_gates[Branches]), routed));
        publish_moe_value(args, epoch, index, value);
    }
}

// MoE half of all_reduce with the routed/shared-expert combine folded into the publish loop and
// the epoch bump folded into the down-gemv barrier, so post_attention ends at five all-reduce
// barriers instead of seven. The caller has just finished the down gemv; the values, the
// epoch-tagged stores, and the reduce/spin/consumed tail are all_reduce's verbatim, with its
// stage numbers shifted from 50..54 to 44..48, so the result is bit-identical to the old
// combine loop followed by all_reduce(local_moe, reduced_moe, ..., 50).
__device__ __forceinline__ bool moe_combine_all_reduce(const PostArguments& args, unsigned int stage, bool defer_consumed) {
    constexpr int Slots = Topk + 1;
    SyncArguments sync = args.sync;
    int count = args.rows * Hidden;
    // Report a stale previous attention epoch at its usual failure stage.
    advance_peer_epoch(sync, 14);
    if (!grid_sync(sync.state, sync.timeout_ticks, stage)) return false;
    unsigned int epoch = atomicAdd(sync.state + 3, 0u);
    if (args.rows == 1) {
        combine_decode_moe(args, epoch);
    } else {
        for (int index = blockIdx.x * Threads + threadIdx.x; index < count; index += Blocks * Threads) {
            int row = index / Hidden;
            int column = index % Hidden;
            float value = 0.0f;
            for (int slot = 0; slot < Topk; ++slot) value += float(args.expert_output[(row * Slots + slot) * Hidden + column]);
            float routed = float(BFloat16(value));
            float shared = float(args.expert_output[(row * Slots + Topk) * Hidden + column]);
            float gate = args.inject_gates[args.rows * Branches + row];
            publish_moe_value(args, epoch, index, BFloat16(fmaf(shared, sigmoid(gate), routed)));
        }
    }
    __threadfence_system();
    if (!grid_sync(sync.state, sync.timeout_ticks, stage + 1)) return false;
    if (blockIdx.x == 0 && threadIdx.x < Ranks) __scoped_atomic_store_n(&sync.peers[threadIdx.x]->published[sync.rank], epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    if (args.rows == 1) {
        reduce_decode_peers(args.reduced_moe, sync, epoch, stage + 2);
    } else if (args.rows == 4) {
        reduce_four_row_peers(args.local_moe, args.reduced_moe, sync, epoch, stage + 2);
    } else {
        for (int index = blockIdx.x * Threads + threadIdx.x; index < count; index += Blocks * Threads) {
            float value = 0.0f;
            for (int peer = 0; peer < Ranks; ++peer) {
                value += read_peer_epoch(sync, peer, index, epoch, stage + 2);
            }
            reinterpret_cast<unsigned short*>(args.reduced_moe)[index] = __float_as_uint(value) >> 16;
        }
    }
    __threadfence_system();
    if (!grid_sync(sync.state, sync.timeout_ticks, stage + 3)) return false;
    if (blockIdx.x == 0 && threadIdx.x < Ranks) __scoped_atomic_store_n(&sync.peers[threadIdx.x]->consumed[sync.rank], epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    // The stage-47 barrier completed all peer reads. Inject locally
    // while peers acknowledge their reads of our published values.
    inject_add<1>(args.reduced_moe, args.post_attention, args.inject_gates, args.output, args.rows);
    if (!defer_consumed) flag_wait(sync, true, epoch, stage + 4);
    __syncthreads();
    // A local inject completes independently on each rank. Keep it
    // separate from the peer wait used for trace clock alignment.
    unsigned int finish_stage = defer_consumed ? 65 : stage + 4;
    stage_mark(finish_stage + 1000);
    bool success = blockIdx.x != 0 || threadIdx.x != 0 || atomicAdd(sync.state + 2, 0u) == 0;
    if (success) stage_mark(finish_stage);
    return success;
}

// Router tie guard (2026-11-29). The router gemv is K-split 2 (barrier 39): logit = bf16(h0 + h1),
// where h0/h1 are fp32 half-K chains, while the former one-pass form chained one accumulator over all
// of K. Both are within a few fp32 ulps of each other, and bf16 rounding (RNE) is monotone, so the two
// bf16 logits can only differ when h0 + h1 lies within that fp32 error of a bf16 rounding midpoint.
// router_select's ids and weights depend only on the 10 selected values (the max is the top-1), so
// restoring the one-pass bits for every expert that is both (a) near a midpoint and (b) within
// RouterGuardMargin bf16 ulps of the 10th value makes the top-10 ids, order and weights identical to
// the one-pass router. Argument for (b): a corrected logit moves by at most one bf16 ulp, so the
// 10th value moves by at most one ulp; an unchecked expert sits > 4 ulps below it and stays out.
//   The halves are still in partials throughout routing. The recompute is the exact former call, the whole 16-row tile with
// matvec16_pipelined<Hidden>, read at lane e % 16, so it reproduces the one-pass bits by construction.
// Expected cost: a flag needs |h0 + h1 - midpoint| <= tau, i.e. a window of 2 * tau out of one bf16 ulp
// (2^-7 |x|), about 2^-8 * M/|x| per checked expert with M = max(|h0|, |h1|, |x|): a few % of rows at ~11
// checked experts per row, each flag adding one full-K tile chain to the serial top-10 window.
//   tau = RouterGuardTolerance * max(|h0|, |h1|, |h0 + h1|) is an empirical bound (2^-16 relative, about
// 128-256 fp32 ulps), not a proof. Build with -DFLASH_ROUTER_GUARD_VALIDATE to recompute every checked
// expert and count in router_guard_counters[3] the logits that changed without being flagged; that count
// must stay 0 on real traffic before tau can be trusted. Build with -DFLASH_ROUTER_GUARD_DISABLE to get the
// plain split router back (A/B for accept-rate and TPOT).
// Counters (per .so, read with flash_router_guard_counters): [0] rows checked, [1] experts recomputed,
// [2] recomputes that changed the bf16 logit, [3] unflagged changes (validate builds only).
constexpr int RouterSplitK = 2;
constexpr float RouterGuardTolerance = 1.0f / 65536.0f;
constexpr float RouterGuardMargin = 4.0f;
#if defined(FLASH_ROUTER_GUARD_VALIDATE) || defined(FLASH_ROUTER_GUARD_DISABLE)
constexpr bool ParallelRouterGuard = false;
#else
constexpr bool ParallelRouterGuard = true;
#endif
__device__ unsigned long long router_guard_counters[4] = {0ull, 0ull, 0ull, 0ull};

__device__ __forceinline__ float router_guard_boundary(float tenth) {
    // Floor the BF16 ulp to keep a margin around zero and denormals.
    float ulp = __uint_as_float(__float_as_uint(fabsf(tenth)) & 0x7F800000u) * (1.0f / 128.0f);
    return tenth - RouterGuardMargin * fmaxf(ulp, 1.0e-30f);
}

// |sum - midpoint| is exact (same binade, Sterbenz), so the test itself adds no rounding.
__device__ __forceinline__ bool router_near_midpoint(float h0, float h1, float sum) {
    if (!isfinite(sum)) return false;
    float midpoint = __uint_as_float((__float_as_uint(sum) & 0xFFFF0000u) | 0x8000u);
    float scale = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fabsf(sum));
    return fabsf(sum - midpoint) <= scale * RouterGuardTolerance;
}

// One full wave per row (wave 0 of block 1 + row, as router_topk). Must be called by all 64 lanes.
__device__ __forceinline__ void router_topk_guarded(const PostArguments& args, int row, const unsigned int* ranked = nullptr) {
    int lane = threadIdx.x & 63;
    float values[RouterPerLane];
#pragma unroll
    for (int j = 0; j < RouterPerLane; ++j) values[j] = float(args.router_logits[row * Experts + lane + 64 * j]);
    float tenth = router_select_ranked(values, ranked, args.top_ids, args.top_weights, row);
#ifndef FLASH_ROUTER_GUARD_DISABLE
    if (!isfinite(tenth)) return;  // wave-uniform: fewer than 10 finite logits, nothing to protect
    float boundary = router_guard_boundary(tenth);
    const float* halves = args.partials + row * RouterTiles * RouterSplitK * 16;
    unsigned long long recomputed = 0ull, changed = 0ull, missed = 0ull;
    bool any_change = false;
#pragma unroll
    for (int j = 0; j < RouterPerLane; ++j) {
        int expert = lane + 64 * j;
        bool checked = values[j] >= boundary;
        bool flag = false;
        bool near = false;
        if (checked) {
            const float* slot = halves + (expert / 16) * RouterSplitK * 16 + expert % 16;
            float h0 = slot[0];
            float h1 = slot[16];
            near = router_near_midpoint(h0, h1, h0 + h1);
#ifdef FLASH_ROUTER_GUARD_VALIDATE
            flag = true;
#else
            flag = near;
#endif
        }
        unsigned long long mask = __ballot(flag);
        unsigned long long near_mask = __ballot(near);
        while (mask) {  // wave-uniform loop; usually zero trips
            int owner = __ffsll(static_cast<long long>(mask)) - 1;
            mask &= mask - 1ull;
            int target = owner + 64 * j;
            float tile_value = matvec16_pipelined(args.mixed + row * Hidden, args.router_weight + int64_t(target / 16 * 16) * Hidden);
            float exact = float(BFloat16(__shfl(tile_value, target % 16, 64)));
            float current = __shfl(values[j], owner, 64);
            ++recomputed;
            if (exact != current) {
                ++changed;
                any_change = true;
                if (!((near_mask >> owner) & 1ull)) ++missed;
                if (lane == owner) values[j] = exact;
                if (lane == 0) args.router_logits[row * Experts + target] = BFloat16(exact);
            }
        }
    }
    if (any_change) router_select(values, args.top_ids, args.top_weights, row);
    if (lane == 0) {
        atomicAdd(&router_guard_counters[0], 1ull);
        if (recomputed) atomicAdd(&router_guard_counters[1], recomputed);
        if (changed) atomicAdd(&router_guard_counters[2], changed);
        if (missed) atomicAdd(&router_guard_counters[3], missed);
    }
#endif
}

// The router's first half starts from zero in the original K order.
// Resume that exact accumulator with two packed panels of the second half.
__device__ __forceinline__ float router_guard_single_dot(const BFloat16* input, const BFloat16* weight,
                                                         float first_half, Short8* scratch) {
    constexpr int Half = Hidden / RouterSplitK;
    constexpr int Panel = Half / 2;
    static_assert(RouterSplitK == 2 && Half % (2 * PipeChunk) == 0);
    static_assert((Threads / 64) * (Panel / 4) * sizeof(Short8) <= 2 * Hidden * sizeof(BFloat16));
    Short8* packed = scratch + (threadIdx.x / 64) * (Panel / 4);
    int lane = threadIdx.x & 63;
    const Short4* input_parts = reinterpret_cast<const Short4*>(input + Half);
    const Short4* weight_parts = reinterpret_cast<const Short4*>(weight + Half);
    Float4 accumulator = {first_half, first_half, first_half, first_half};
    for (int panel = 0; panel < Half / Panel; ++panel) {
        for (int item = lane; item < Panel / 4; item += 64) {
            int index = panel * (Panel / 4) + item;
            Short4 x = input_parts[index];
            Short4 w = weight_parts[index];
            packed[item] = __builtin_shufflevector(w, x, 0, 1, 2, 3, 4, 5, 6, 7);
        }
        __builtin_amdgcn_wave_barrier();
        accumulator = packed_dot<Panel>(packed, accumulator);
        __builtin_amdgcn_wave_barrier();
    }
    return __shfl(accumulator[0], 0, 64);
}

// Assign a wave to each 16-expert tile so all flagged experts in a tile
// share one full-K dot. Different tiles write disjoint logits.
template <bool FreshRanks = false>
__device__ __forceinline__ void router_guard_tile(const PostArguments& args, int row, int tile,
                                                 const unsigned int* ranked, const unsigned long long* near_masks,
                                                 unsigned int* corrected_rows, Short8* scratch) {
    int lane = threadIdx.x & 63;
    unsigned long long group = near_masks[(row * RouterTiles + tile) / 4];
    unsigned int near = (group >> (tile % 4 * 16)) & 0xffffu;
    if (!near) return;
    float maximum = router_key_value(FreshRanks ? __builtin_nontemporal_load(ranked) : ranked[0]);
    float tenth = router_key_value(FreshRanks ? __builtin_nontemporal_load(ranked + Topk - 1) : ranked[Topk - 1]);
    if (!(fabsf(maximum) <= 64.0f) || !isfinite(tenth)) return;
    int index = row * Experts + tile * 16 + lane;
    bool candidate = lane < 16 && (near & (1u << (lane & 15)));
    float current = candidate ? float(args.router_logits[index]) : -INFINITY;
    bool eligible = candidate && current >= router_guard_boundary(tenth);
    unsigned long long recomputed = __ballot(eligible);
    if (!recomputed) return;

    const BFloat16* input = args.mixed + row * Hidden;
    const BFloat16* weight = args.router_weight + int64_t(tile * 16) * Hidden;
    float value;
    if ((recomputed & (recomputed - 1)) == 0) {
        int expert = __ffsll(static_cast<long long>(recomputed)) - 1;
        float first_half = args.partials[((row * RouterTiles + tile) * RouterSplitK) * 16 + expert];
        value = router_guard_single_dot(input, weight + expert * Hidden, first_half, scratch);
    } else {
        value = matvec16_pipelined(input, weight);
    }
    BFloat16 exact(value);
    bool changed = eligible && float(exact) != current;
    unsigned long long changed_mask = __ballot(changed);
    if (changed) args.router_logits[index] = exact;
    if (lane == 0) {
        atomicAdd(&router_guard_counters[1], static_cast<unsigned long long>(__popcll(recomputed)));
        if (changed_mask) {
            atomicAdd(&router_guard_counters[2], static_cast<unsigned long long>(__popcll(changed_mask)));
            atomicOr(corrected_rows, 1u << row);
        }
    }
}

template <bool FreshRanks = false>
__device__ __forceinline__ void router_guard_weights(const PostArguments& args, int row, const unsigned int* ranked) {
    int lane = threadIdx.x & 63;
    unsigned int winner = lane < Topk ? (FreshRanks ? __builtin_nontemporal_load(ranked + lane) : ranked[lane]) : 0u;
    float value = router_key_value(winner);
    float maximum = __shfl(value, 0, 64);
    if (!(fabsf(maximum) <= 64.0f)) {
        router_topk_guarded(args, row, FreshRanks ? nullptr : ranked);
        return;
    }
    float tenth = router_write_ranked(winner, value, maximum, args.top_ids, args.top_weights, row);
    if (lane == 0 && isfinite(tenth)) atomicAdd(&router_guard_counters[0], 1ull);
}

// A whole consumer wave acquires the published scratch before reading it.
__device__ __forceinline__ bool router_wait_ready(const PostArguments& args, const unsigned int* flag,
                                                  unsigned int mask, unsigned int expected, unsigned int stage,
                                                  unsigned int& status) {
    int64_t begin = wall_clock64();
    while (true) {
        status = __scoped_atomic_load_n(flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        if (__all((status & mask) == expected)) return true;
        unsigned int failed = 0;
        if (threadIdx.x == 0) {
            failed = atomicAdd(args.sync.state + 2, 0u) || wall_clock64() - begin > args.sync.timeout_ticks;
            if (failed) atomicCAS(args.sync.state + 2, 0u, stage);
        }
        if (__shfl(failed, 0, 64)) return false;
        __builtin_amdgcn_s_sleep(1);
    }
}

// The verify down projection has a fixed 80-column K dimension.
// Load the five MMAC steps together, keeping their accumulation order.
__device__ __forceinline__ float verify_expert_down(const BFloat16* input, const BFloat16* weight) {
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
    Short4 left[Intermediate / 16];
    Short4 right[Intermediate / 16];
#pragma unroll
    for (int step = 0; step < Intermediate / 16; ++step) {
        int k = column + step * 16;
        left[step] = *reinterpret_cast<const Short4*>(weight + (lane % 16) * Intermediate + k);
        right[step] = lane % 16 == 0 ? *reinterpret_cast<const Short4*>(input + k) : Short4{0, 0, 0, 0};
    }
    Float4 accumulator = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int step = 0; step < Intermediate / 16; ++step) {
        accumulator = __builtin_hcu_mmac_f32_16x16x16_bf16(left[step], right[step], accumulator);
    }
    return accumulator[0];
}

#endif

constexpr int UpTiles = Intermediate * 2 / 16;
constexpr int GateSplitK = 4;
constexpr int GateUpParts = UpTiles * GateSplitK;

// Each task writes the quarter-K partials for one 16-output tile.
template <int InputRows = 1>
__device__ __forceinline__ void post_gate_up_partial(const PostArguments& args, int row, int slot, int part) {
    constexpr int KPart = Hidden / GateSplitK;
    static_assert(KPart % PipeChunk == 0);
    int tile = part / GateSplitK;
    int kpart = part % GateSplitK;
    const BFloat16* weight = slot == Topk ? args.shared_gate_up
        : args.expert_gate_up + int64_t(args.top_ids[row * Topk + slot]) * (2 * Intermediate) * Hidden;
    float value = matvec16_pipelined<KPart, Hidden, PipeDepth, InputRows>(
        args.mixed + row * Hidden + kpart * KPart, weight + int64_t(tile * 16) * Hidden + kpart * KPart);
    int lane = threadIdx.x & 63;
    if (lane < InputRows * 16) {
        int expert_row = (row + lane / 16) * (Topk + 1) + slot;
        args.partials[(expert_row * GateUpParts + part) * 16 + lane % 16] = value;
    }
}

template <int SlotsToProject>
__device__ __forceinline__ void post_gate_up_dots(const PostArguments& args, int wave) {
    for (int task = wave; task < args.rows * SlotsToProject * GateUpParts; task += Blocks * 4) {
        int expert_row = task / GateUpParts;
        post_gate_up_partial(args, expert_row / SlotsToProject, expert_row % SlotsToProject, task % GateUpParts);
    }
}

__device__ __forceinline__ BFloat16 post_fold_expert_activation(const PostArguments& args, int expert_row, int column, bool save_projection) {
    const float* gate_part = args.partials + (expert_row * UpTiles + column / 16) * GateSplitK * 16 + column % 16;
    const float* up_part = gate_part + (UpTiles / 2) * GateSplitK * 16;
    float gate = 0.0f, up = 0.0f;
#pragma unroll
    for (int kpart = 0; kpart < GateSplitK; ++kpart) {
        gate += gate_part[kpart * 16];
        up += up_part[kpart * 16];
    }
    BFloat16 gate_bf16(gate), up_bf16(up);
    if (save_projection) {
        args.projected[expert_row * 2 * Intermediate + column] = gate_bf16;
        args.projected[expert_row * 2 * Intermediate + Intermediate + column] = up_bf16;
    }
    float gate_value = float(gate_bf16);
    float act = float(BFloat16(gate_value * sigmoid(gate_value)));
    return BFloat16(act * float(up_bf16));
}

__device__ __forceinline__ void post_decode_expert_down(const PostArguments& args, int slot,
                                                      int first_block, int end_block) {
    constexpr int Waves = Threads / 64;
    static_assert(Threads >= Intermediate);
    int block = blockIdx.x;
    int wave = threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    // Each CU works on a single slot and reuses one LDS activation for
    // all its output tiles. Only the first CU writes the diagnostic buffers.
    __shared__ __align__(16) BFloat16 activated[Intermediate];
    int column = threadIdx.x;
    if (column < Intermediate) {
        bool save_projection = block == first_block;
        BFloat16 value = post_fold_expert_activation(args, slot, column, save_projection);
        activated[column] = value;
        if (save_projection) args.activated[slot * Intermediate + column] = value;
    }
    __syncthreads();
    const BFloat16* weight = slot == Topk ? args.shared_down
        : args.expert_down + int64_t(args.top_ids[slot]) * Hidden * Intermediate;
    int tile_stride = (end_block - first_block) * Waves;
    for (int tile = (block - first_block) * Waves + wave; tile < Hidden / 16; tile += tile_stride) {
        int base = tile * 16;
        float value = matvec16(activated, weight + int64_t(base) * Intermediate, Intermediate);
        if (slot != Topk) value *= args.top_weights[slot];
        if (lane < 16) args.expert_output[slot * Hidden + base + lane] = BFloat16(value);
    }
}

#ifndef FLASH_QWEN4_HC
template <bool MultiRow>
__device__ __forceinline__ bool post_fold_and_down(const PostArguments& args, int wave, int lane) {
    constexpr int Slots = Topk + 1;
    if constexpr (MultiRow) {
        // Fold both halves of the projection and materialize each activation once.
        int activation_wave = (threadIdx.x / 64) * Blocks + blockIdx.x;
        for (int index = activation_wave * 64 + lane; index < args.rows * Slots * Intermediate; index += Blocks * Threads) {
            args.activated[index] = post_fold_expert_activation(args, index / Intermediate, index % Intermediate, true);
        }
    } else {
        for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Slots * UpTiles * 16; index += Blocks * Threads) {
            int column = index % 16;
            int tile = index / 16 % UpTiles;
            int slot = index / (16 * UpTiles) % Slots;
            int row = index / (16 * UpTiles * Slots);
            float value = 0.0f;
#pragma unroll
            for (int kpart = 0; kpart < GateSplitK; ++kpart) value += args.partials[(((row * Slots + slot) * UpTiles + tile) * GateSplitK + kpart) * 16 + column];
            args.projected[(row * Slots + slot) * Intermediate * 2 + tile * 16 + column] = BFloat16(value);
        }
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 43)) return false;
    for (int task = wave; task < args.rows * Slots * (Hidden / 16); task += Blocks * 4) {
        int row = task / (Slots * (Hidden / 16));
        int slot = task / (Hidden / 16) % Slots;
        int base = task % (Hidden / 16) * 16;
        const BFloat16* weight = slot == Topk ? args.shared_down : args.expert_down + int64_t(args.top_ids[row * Topk + slot]) * Hidden * Intermediate;
        float value;
        if constexpr (MultiRow) {
            const BFloat16* activated = args.activated + (row * Slots + slot) * Intermediate;
            value = verify_expert_down(activated, weight + int64_t(base) * Intermediate);
        } else {
            __shared__ __align__(16) BFloat16 activated_rows[4][Intermediate];
            const BFloat16* pair = args.projected + (row * Slots + slot) * Intermediate * 2;
            BFloat16* activated = activated_rows[threadIdx.x / 64];
            for (int column = lane; column < Intermediate; column += 64) {
                float gate = float(pair[column]);
                float up = float(pair[Intermediate + column]);
                float act = float(BFloat16(gate * sigmoid(gate)));
                activated[column] = BFloat16(act * up);
                // Keep the diagnostic buffer current from the first tile of each (row, slot).
                if (base == 0) args.activated[(row * Slots + slot) * Intermediate + column] = activated[column];
            }
            __builtin_amdgcn_wave_barrier();
            value = matvec16(activated, weight + int64_t(base) * Intermediate, Intermediate);
        }
        if (slot != Topk) value *= args.top_weights[row * Topk + slot];
        if (lane < 16) args.expert_output[(row * Slots + slot) * Hidden + base + lane] = BFloat16(value);
        if constexpr (!MultiRow) {
            // The next task reuses this wave's activation slice.
            __builtin_amdgcn_wave_barrier();
        }
    }
    return true;
}

constexpr int MoeVerifyRows = 4;
constexpr int MoeVerifyBlocksPerRow = Blocks / MoeVerifyRows;
static_assert(Blocks % MoeVerifyRows == 0);

__device__ __forceinline__ bool post_wait_group(const PostArguments& args, unsigned int* counter,
                                                    unsigned int arrivals, unsigned int stage) {
    __shared__ bool success;
    stage_mark(stage + 1000);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __scoped_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        int64_t begin = wall_clock64();
        success = true;
        while (__scoped_atomic_load_n(counter, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < arrivals) {
            if (atomicAdd(args.sync.state + 2, 0u) || wall_clock64() - begin > args.sync.timeout_ticks) {
                atomicCAS(args.sync.state + 2, 0u, stage);
                success = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    if (success) stage_mark(stage);
    return success;
}

constexpr int DecodeSharedEarlyParts = 12;

template <bool SharedEarly>
__device__ __forceinline__ bool post_decode_slot_moe(const PostArguments& args, unsigned int* counters) {
    constexpr int Slots = Topk + 1;
    constexpr int Waves = Threads / 64;
    static_assert(Blocks >= Slots);
    int block = blockIdx.x;
    int slot = block * Slots / Blocks;
    int first_block = (slot * Blocks + Slots - 1) / Slots;
    int end_block = ((slot + 1) * Blocks + Slots - 1) / Slots;
    int blocks = end_block - first_block;
    int wave = (threadIdx.x / 64) * blocks + block - first_block;
    int first_part = SharedEarly && slot == Topk ? DecodeSharedEarlyParts : 0;
    for (int part = first_part + wave; part < GateUpParts; part += blocks * Waves) {
        post_gate_up_partial(args, 0, slot, part);
    }
    if (!post_wait_group(args, counters + slot, blocks, 69)) return false;
    post_decode_expert_down(args, slot, first_block, end_block);
    return true;
}

__device__ __forceinline__ bool post_verify_row_moe(const PostArguments& args, unsigned int* row_counters) {
    constexpr int Slots = Topk + 1;
    constexpr int WavesPerRow = MoeVerifyBlocksPerRow * (Threads / 64);
    constexpr int DownTiles = Hidden / 16;
    int row = blockIdx.x / MoeVerifyBlocksPerRow;
    int block = blockIdx.x % MoeVerifyBlocksPerRow;
    int lane = threadIdx.x & 63;
    int wave = block * (Threads / 64) + threadIdx.x / 64;
    int activation_wave = (threadIdx.x / 64) * MoeVerifyBlocksPerRow + block;
    unsigned int* counter = row_counters + row;
    for (int task = wave; task < Topk * GateUpParts; task += WavesPerRow) {
        post_gate_up_partial(args, row, task / GateUpParts, task % GateUpParts);
    }
    if (!post_wait_group(args, counter, MoeVerifyBlocksPerRow, 67)) return false;
    for (int index = activation_wave * 64 + lane; index < Slots * Intermediate; index += WavesPerRow * 64) {
        int slot = row * Slots + index / Intermediate;
        args.activated[row * Slots * Intermediate + index] = post_fold_expert_activation(args, slot, index % Intermediate, true);
    }
    if (!post_wait_group(args, counter, 2 * MoeVerifyBlocksPerRow, 68)) return false;
    for (int task = wave; task < Slots * DownTiles; task += WavesPerRow) {
        int slot = task / DownTiles;
        int base = task % DownTiles * 16;
        const BFloat16* weight = slot == Topk ? args.shared_down :
            args.expert_down + int64_t(args.top_ids[row * Topk + slot]) * Hidden * Intermediate;
        int expert_row = row * Slots + slot;
        float value = verify_expert_down(args.activated + expert_row * Intermediate, weight + int64_t(base) * Intermediate);
        if (slot != Topk) value *= args.top_weights[row * Topk + slot];
        if (lane < 16) args.expert_output[expert_row * Hidden + base + lane] = BFloat16(value);
    }
    return true;
}

template <bool MultiRow, bool TiledMix = false>
__device__ __forceinline__ void post_attention_body(PostArguments args) {
    stage_mark(701);
    // Attention may have already produced the round-1 gates in decode.
    // Otherwise these dots run before the attention all-reduce, overlapping its peer wait.
    // round-2 dots are hoisted into the router window (barrier 40), where the blocks without a
    // router tile are idle, and stay valid because round-1's add finished at barrier 30, before
    // the dots overwrite the same slots.
    if (args.attention_inject != nullptr) {
        inject_gate_dots(args.normalized_residual, args.attention_inject, args.inject_gates, args.rows);
    }
    if (!MultiRow && args.rows == 1) {
        if (!all_reduce<true>(args.attention, args.reduced_attention, Hidden, args.sync, 10, false, &args)) return;
    } else {
        if (!all_reduce(args.attention, args.reduced_attention, args.rows * Hidden, args.sync, 10, false)) return;
        inject_add(args.reduced_attention, args.residual, args.inject_gates, args.post_attention, args.rows);
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 20)) return;
    }
    constexpr int RouterProducers = RouterTiles * RouterSplitK;
    constexpr int RouterGroupProducers = RouterProducers / RouterPerLane;
    constexpr int RouterReadyOffset = DecodeMixInverseOffset + (TiledMix ? Branches : 0);
    constexpr int RouterChangesOffset = PartialFloats - 1;
    constexpr int FoldCountBits = 8;
    constexpr unsigned int FoldCountMask = (1u << FoldCountBits) - 1;
    static_assert(RouterPerLane <= FoldCountMask);
    static_assert(RouterProducers % RouterPerLane == 0);
    static_assert(RouterProducers + RouterPerLane <= Blocks - Branches - 1);
    static_assert(RouterReadyOffset + RouterPerLane + 2 <= RouterChangesOffset);
    bool decode_slots = !MultiRow && args.rows == 1;
    auto* router_ready = reinterpret_cast<unsigned int*>(args.partials + RouterReadyOffset);
    auto* fold_ready = router_ready + RouterPerLane;
    auto* rank_ready = fold_ready + 1;
    auto* corrected_rows = reinterpret_cast<unsigned int*>(args.partials + RouterChangesOffset);
    // Mix uses the first row of split-K scratch. Its final barrier
    // publishes the disjoint readiness words for this decode launch.
    constexpr int ReadyWords = TiledMix ? RouterPerLane + 1 + int(ParallelRouterGuard) : RouterPerLane;
    if (decode_slots && blockIdx.x == 0) {
        if (threadIdx.x < ReadyWords) router_ready[threadIdx.x] = 0u;
        if constexpr (TiledMix && ParallelRouterGuard) {
            if (threadIdx.x == 0) *corrected_rows = 0u;
        }
    }
    MixArguments mix{args.post_attention, args.norm_weight, args.mix_down, args.mix_up, args.normalized, args.lowrank, args.gates, args.partials, args.mixed, args.sync.state, args.executions, args.rows, args.sync.timeout_ticks};
    if constexpr (TiledMix) {
        if (!run_mix_decode_tiled(mix, 30)) return;
    } else if (!run_mix<MultiRow>(mix, 30)) {
        return;
    }
    // Decode and four-row verify reserve separate shared-gate blocks.
    // Each stages paired BF16 operands in LDS for the original full-K dot.
    // Four-row verify spreads the half-K tiles over the other 76 blocks.
    // The inject dots run on idle blocks during the router combine.
    // Rank lists and midpoint masks follow the half-K scratch.
    constexpr int RouterCandidateOffset = MaxRows * Experts * RouterSplitK;
    constexpr int RouterMaskOffset = RouterCandidateOffset + MaxRows * (RouterCandidateCount + Topk);
    // Verify rows and ordinary decode slots use separate counter ranges.
    constexpr int VerifyRowCounterOffset = RouterChangesOffset - MoeVerifyRows;
    constexpr int DecodeSlotCounterOffset = VerifyRowCounterOffset - Topk - 1;
    static_assert(RouterMaskOffset % 2 == 0 && RouterMaskOffset + 2 * MaxRows * RouterPerLane <= VerifyRowCounterOffset);
    static_assert(Blocks == RouterPerLane * Topk);
    static_assert(MaxRows * RouterPerLane <= Blocks);
    constexpr int VerifyRows = MoeVerifyRows;
    constexpr int GateUpSlotFloats = GateUpParts * 16;
    // The first shared slot lies between the live four-row router
    // partials and the candidate lists. Later shared slots are above
    // the masks. All slots remain below the corrected-row word.
    static_assert(VerifyRows * Experts * RouterSplitK <= Topk * GateUpSlotFloats);
    static_assert((Topk + 1) * GateUpSlotFloats <= RouterCandidateOffset);
    static_assert((2 * Topk + 1) * GateUpSlotFloats >= RouterMaskOffset + 2 * MaxRows * RouterPerLane);
    static_assert(MaxRows * (Topk + 1) * GateUpSlotFloats <= DecodeSlotCounterOffset);
    bool overlap_shared_gate_up = MultiRow && ParallelRouterGuard && args.rows == VerifyRows;
    static_assert(RouterMaskOffset + 2 * MaxRows * RouterPerLane <= RouterReadyOffset);
    bool parallel_topk = MultiRow || args.rows == 1;
    bool parallel_guard = ParallelRouterGuard && parallel_topk;
    auto* candidates = reinterpret_cast<unsigned int*>(args.partials + RouterCandidateOffset);
    auto* ranked = candidates + MaxRows * RouterCandidateCount;
    auto* near_masks = reinterpret_cast<unsigned long long*>(args.partials + RouterMaskOffset);
    auto* row_counters = reinterpret_cast<unsigned int*>(args.partials + VerifyRowCounterOffset);
    auto* slot_counters = reinterpret_cast<unsigned int*>(args.partials + DecodeSlotCounterOffset);
    Short8* router_lds;
    {
        bool verify_four = MultiRow && args.rows == 4;
        bool spread_router = args.rows <= 2 || verify_four;
        int inject_first = Blocks - args.rows * Branches;
        int router_blocks = verify_four ? Blocks - args.rows : (spread_router ? inject_first - args.rows : Blocks);
        int wave_in_block = threadIdx.x / 64;
        int wave = spread_router ? wave_in_block * router_blocks + blockIdx.x : blockIdx.x * 4 + wave_in_block;
        int lane = threadIdx.x & 63;
        constexpr int RouterSplit = RouterSplitK;  // router_topk_guarded reads these halves by the same layout
        constexpr int RouterKHalf = Hidden / RouterSplit;
        static_assert(RouterKHalf % PipeChunk == 0, "router K half must be a multiple of PipeChunk");
        static_assert(MaxRows * RouterTiles * RouterSplit * 16 <= PartialFloats, "router split-K partials overflow the scratch");
        int tasks = args.rows * (RouterTiles * RouterSplit + (spread_router ? 0 : 1));
        if constexpr (TiledMix) {
            if (blockIdx.x < RouterProducers && wave_in_block == 0) {
                int task = blockIdx.x;
                int tile = task / RouterSplit;
                int kpart = task % RouterSplit;
                float value = matvec16_pipelined<RouterKHalf, Hidden>(
                    args.mixed + kpart * RouterKHalf,
                    args.router_weight + int64_t(tile * 16) * Hidden + kpart * RouterKHalf);
                if (lane < 16) args.partials[task * 16 + lane] = value;
                __threadfence();
                __builtin_amdgcn_wave_barrier();
                if (lane == 0) {
                    __scoped_atomic_fetch_add(router_ready + task / RouterGroupProducers, 1u,
                                              __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                }
            }
        } else if (blockIdx.x < router_blocks) {
            for (int task = wave; task < tasks; task += router_blocks * 4) {
                if (task < args.rows * RouterTiles * RouterSplit) {
                    int row = task / (RouterTiles * RouterSplit);
                    int tile = task / RouterSplit % RouterTiles;
                    int kpart = task % RouterSplit;
                    float value = matvec16_pipelined<RouterKHalf, Hidden>(args.mixed + row * Hidden + kpart * RouterKHalf, args.router_weight + int64_t(tile * 16) * Hidden + kpart * RouterKHalf);
                    if (lane < 16) args.partials[((row * RouterTiles + tile) * RouterSplit + kpart) * 16 + lane] = value;
                    if (decode_slots) {
                        __threadfence();
                        __builtin_amdgcn_wave_barrier();
                        if (lane == 0) {
                            __scoped_atomic_fetch_add(router_ready + task / RouterGroupProducers, 1u,
                                                      __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                        }
                    }
                } else {
                    int row = task - args.rows * RouterTiles * RouterSplit;
                    float value = matvec16_pipelined<Hidden, Hidden, 4>(args.mixed + row * Hidden, args.shared_gate_weight, 1);
                    if (lane == 0) args.inject_gates[args.rows * Branches + row] = value;
                }
            }
        }
        int gate_row = blockIdx.x - router_blocks;
        __shared__ __align__(16) unsigned short gate_bits[2 * Hidden];
        router_lds = reinterpret_cast<Short8*>(gate_bits);
        if (spread_router && gate_row >= 0 && gate_row < args.rows) {
            for (int vector = threadIdx.x; vector < Hidden / 4; vector += Threads) {
                Short4 x = reinterpret_cast<const Short4*>(args.mixed + gate_row * Hidden)[vector];
                Short4 w = reinterpret_cast<const Short4*>(args.shared_gate_weight)[vector];
                router_lds[vector] = __builtin_shufflevector(w, x, 0, 1, 2, 3, 4, 5, 6, 7);
            }
            __syncthreads();
            if (threadIdx.x < 64) {
                float value = shared_gate_packed(router_lds);
                if (lane == 0) args.inject_gates[args.rows * Branches + gate_row] = value;
            }
        }
        if (!verify_four) inject_gate_dots(args.normalized, args.mlp_inject, args.inject_gates, args.rows, inject_first);
        if constexpr (TiledMix) {
            // Use the idle router blocks for one pass of the shared
            // expert. These partials are published by stage 40.
            constexpr int IdleBlocks = Blocks - Branches - 1 - RouterProducers;
            static_assert(DecodeSharedEarlyParts <= IdleBlocks * (Threads / 64));
            static_assert(DecodeSharedEarlyParts < GateUpParts);
            static_assert(RouterProducers * 16 <= Topk * GateUpSlotFloats);
            int idle = static_cast<int>(blockIdx.x) - RouterProducers;
            int part = wave_in_block * IdleBlocks + idle;
            if (idle >= 0 && idle < IdleBlocks && part < DecodeSharedEarlyParts) {
                post_gate_up_partial(args, 0, Topk, part);
            }
        }
        if (decode_slots && blockIdx.x == 0 && threadIdx.x < Topk + 1) slot_counters[threadIdx.x] = 0u;
        int fold = static_cast<int>(blockIdx.x);
        if (decode_slots) {
            // Each fold block waits for the eight halves that supply its 64 experts.
            fold -= RouterProducers;
            stage_mark(1039);
            if (fold >= 0 && fold < RouterPerLane) {
                __shared__ bool ready;
                if (threadIdx.x == 0) {
                    ready = true;
                    int64_t begin = wall_clock64();
                    while (__scoped_atomic_load_n(router_ready + fold, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) <
                           RouterGroupProducers) {
                        if (atomicAdd(args.sync.state + 2, 0u) || wall_clock64() - begin > args.sync.timeout_ticks) {
                            atomicCAS(args.sync.state + 2, 0u, 39u);
                            ready = false;
                            break;
                        }
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                __syncthreads();
                if (!ready) fold = -1;
            }
            stage_mark(39);
        } else if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 39)) {
            return;
        }
        if (parallel_guard) {
            if constexpr (!TiledMix) {
                if (blockIdx.x == 0 && threadIdx.x == 0) *corrected_rows = 0u;
            }
            if (overlap_shared_gate_up && blockIdx.x == 0 && threadIdx.x < MoeVerifyRows) row_counters[threadIdx.x] = 0u;
        }
        if (parallel_topk) {
            if (fold >= 0 && fold < args.rows * RouterPerLane && threadIdx.x < 64) {
                int row = fold / RouterPerLane;
                int group = fold % RouterPerLane;
                int expert = group * 64 + lane;
                const float* slot = args.partials + ((row * RouterTiles + expert / 16) * RouterSplit) * 16 + expert % 16;
                float h0 = decode_slots ? __builtin_nontemporal_load(slot) : slot[0];
                float h1 = decode_slots ? __builtin_nontemporal_load(slot + 16) : slot[16];
                BFloat16 logit((0.0f + h0) + h1);
                args.router_logits[row * Experts + expert] = logit;
                if (parallel_guard) {
                    unsigned long long near = __ballot(router_near_midpoint(h0, h1, h0 + h1));
                    if (lane == 0) near_masks[fold] = near;
                }
                unsigned int key = router_sort_group<TiledMix>(router_key(float(logit), expert), lane);
                if (lane < RouterCandidates) candidates[fold * RouterCandidates + lane] = key;
                if (group == 0 && lane < Topk) ranked[row * Topk + lane] = 0u;
                if constexpr (TiledMix) {
                    // Counting up to ten valid entries per group suffices
                    // to determine how many ranks can actually publish.
                    unsigned int count = ParallelRouterGuard ? __popcll(__ballot(lane < Topk && key != 0)) : 0u;
                    __threadfence();
                    __builtin_amdgcn_wave_barrier();
                    if (lane == 0) {
                        __scoped_atomic_fetch_add(fold_ready, 1u + (count << FoldCountBits),
                                                  __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                    }
                }
            }
        } else {
            for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Experts; index += Blocks * Threads) {
                int row = index / Experts;
                int column = index % Experts;
                const float* slot = args.partials + ((row * RouterTiles + column / 16) * RouterSplit) * 16 + column % 16;
                float value = 0.0f;
#pragma unroll
                for (int kpart = 0; kpart < RouterSplit; ++kpart) value += slot[kpart * 16];
                args.router_logits[index] = BFloat16(value);
            }
        }
        if (verify_four) inject_gate_dots(args.normalized, args.mlp_inject, args.inject_gates, args.rows, inject_first);
    }
    if constexpr (TiledMix) {
        // Ranking only needs the eight lists. In the parallel guard path
        // stage 49 orders all writes before the MoE can reuse scratch.
        stage_mark(1040);
        if (threadIdx.x < 64) {
            unsigned int fold_status;
            if (router_wait_ready(args, fold_ready, FoldCountMask, RouterPerLane, 40, fold_status)) {
                stage_mark(40);
                router_rank_candidate<true, ParallelRouterGuard>(candidates, ranked, blockIdx.x, threadIdx.x, rank_ready);
                if constexpr (ParallelRouterGuard) {
                    stage_mark(1041);
                    bool weights = blockIdx.x == Blocks - 1;
                    bool guard = blockIdx.x < RouterTiles;
                    unsigned int valid = min(unsigned(Topk), fold_status >> FoldCountBits);
                    unsigned int available = (1u << valid) - 1u;
                    unsigned int required = weights ? available : (guard ? available & (1u | (1u << (Topk - 1))) : 0u);
                    unsigned int status;
                    if (required == 0 || router_wait_ready(args, rank_ready, required, required, 41, status)) {
                        stage_mark(41);
                        if (weights) router_guard_weights<true>(args, 0, ranked);
                        if (guard) router_guard_tile<true>(args, 0, blockIdx.x, ranked, near_masks, corrected_rows, router_lds);
                    }
                }
            }
        }
        if constexpr (!ParallelRouterGuard) {
            if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 41)) return;
        }
    } else {
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 40)) return;
        if (parallel_topk) {
            if constexpr (MultiRow) {
                int wave = blockIdx.x * 4 + threadIdx.x / 64;
                int lane = threadIdx.x & 63;
                for (int work = wave; work < args.rows * Blocks; work += Blocks * 4) {
                    int row = work / Blocks;
                    router_rank_candidate(candidates + row * RouterCandidateCount, ranked + row * Topk,
                                          work % Blocks, lane);
                }
            } else if (threadIdx.x < 64) {
                router_rank_candidate(candidates, ranked, blockIdx.x, threadIdx.x);
            }
            if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 41)) return;
        }
    }
    if (parallel_guard) {
        static_assert(MaxRows * RouterTiles <= Blocks * 3 + Blocks - MaxRows);
        // One-row decode gives each guard tile a separate block. The
        // ranked weights can be computed before the logit corrections.
        int work = (threadIdx.x / 64) * Blocks + blockIdx.x;
        int row = static_cast<int>(blockIdx.x) - (Blocks - args.rows);
        bool weight_wave = row >= 0 && threadIdx.x >= Threads - 64;
        if constexpr (!TiledMix) {
            if (work < args.rows * RouterTiles) {
                int row = work / RouterTiles;
                router_guard_tile(args, row, work % RouterTiles, ranked + row * Topk, near_masks, corrected_rows, router_lds);
            }
            if (weight_wave) router_guard_weights(args, row, ranked + row * Topk);
        }
        // The shared expert does not depend on the ranked or corrected IDs.
        // One wave on each CU uses one weight tile for two verify rows.
        constexpr int SharedRowsPerWave = 2;
        static_assert(VerifyRows * GateUpParts == Blocks * SharedRowsPerWave);
        if (overlap_shared_gate_up && threadIdx.x / 64 == 2) {
            int row = blockIdx.x / GateUpParts * SharedRowsPerWave;
            post_gate_up_partial<SharedRowsPerWave>(args, row, Topk, blockIdx.x % GateUpParts);
        }
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, overlap_shared_gate_up ? 66 : 49)) return;
        unsigned int changes = *corrected_rows;
        if (changes != 0) {
            if (weight_wave && (changes & (1u << row))) {
                router_topk(args.router_logits, args.top_ids, args.top_weights, row);
            }
            if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 62)) return;
        }
    } else {
        if (blockIdx.x >= 1 && blockIdx.x <= args.rows && threadIdx.x < 64) {
            int row = blockIdx.x - 1;
            router_topk_guarded(args, row, parallel_topk ? ranked + row * Topk : nullptr);
        }
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, parallel_topk ? 49 : 41)) return;
    }
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    constexpr int Slots = Topk + 1;
    // Fold the same four K quarters after all projected slots are ready.
    if (overlap_shared_gate_up) {
        if (!post_verify_row_moe(args, row_counters)) return;
    } else if (decode_slots) {
        if (!post_decode_slot_moe<TiledMix>(args, slot_counters)) return;
    } else {
        post_gate_up_dots<Slots>(args, wave);
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 42)) return;
        if (!post_fold_and_down<MultiRow>(args, wave, lane)) return;
    }
    // Local work can continue while peers finish reading this epoch.
    // The next publisher checks the acknowledgements before reusing it.
    if (!moe_combine_all_reduce(args, 44, MultiRow || args.rows == 1)) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(args.executions, 1);
}

__global__ __launch_bounds__(Threads, 1) void post_attention(PostArguments args) {
    post_attention_body<false, true>(args);
}

__global__ __launch_bounds__(Threads, 1) void post_attention_decode_multi(PostArguments args) {
    post_attention_body<false>(args);
}

__global__ __launch_bounds__(Threads, 1) void post_attention_verify(PostArguments args) {
    post_attention_body<true>(args);
}
#else
__device__ __forceinline__ bool post_qwen4(PostArguments args) {
    constexpr int Slots = Topk + 1;
    constexpr int RouterKeyOffset = PartialFloats - Experts - Topk;
    static_assert(Slots * GateUpParts * 16 <= RouterKeyOffset);
    SyncArguments sync = args.sync;
    inject_gate_dots(args.normalized_residual, args.attention_inject, args.inject_gates, 1);
    // The MoE publish checks the attention epoch's remote acknowledgements
    // before reusing the peer buffer. The local mix can proceed after stage 13.
    if (!all_reduce<true, true>(args.attention, args.reduced_attention, Hidden, sync, 10, false, &args)) return false;
    MixArguments mix{args.post_attention, args.norm_weight, args.mix_down, args.mix_up, args.normalized,
                     args.lowrank, args.gates, args.partials, args.mixed, sync.state, args.executions,
                     1, sync.timeout_ticks};
    if (!run_mix(mix, 30)) return false;
    constexpr int RouterRows = 4;
    constexpr int RouterBlocks = Experts / RouterRows;
    constexpr int ResidualFirstBlock = Blocks - Branches;
    constexpr int SharedGateBlock = ResidualFirstBlock - 1;
    constexpr int SharedBlocks = SharedGateBlock - RouterBlocks;
    constexpr int SharedPartsOnRouter = GateUpParts - 2 * SharedBlocks - Branches;
    constexpr int Vectors = Hidden / 4;
    static_assert(Experts % RouterRows == 0 && SharedBlocks > 0);
    static_assert(SharedPartsOnRouter >= 0 && SharedPartsOnRouter <= RouterBlocks);
    __shared__ __align__(16) Short8 packed_operands[Vectors * RouterRows];
    int block = blockIdx.x;
    int local_wave = threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    auto* keys = reinterpret_cast<unsigned int*>(args.partials + RouterKeyOffset);
    auto* ranked = keys + Experts;
    if (block == 0 && threadIdx.x < Topk) {
        ranked[lane] = 0u;
        args.top_ids[lane] = -1;
    }
    const auto* input = reinterpret_cast<const Short4*>(args.mixed);
    if (block < RouterBlocks) {
        // Four logits per CU. All waves stage their operands, and wave 0
        // keeps the full-K MMAC chain for each logit in its original order.
        int expert = block * RouterRows;
        const auto* weights = reinterpret_cast<const Short4*>(args.router_weight + int64_t(expert) * Hidden);
        for (int item = threadIdx.x; item < Vectors * RouterRows; item += Threads) {
            int vector = item / RouterRows;
            int row = item % RouterRows;
            Short4 x = input[vector];
            Short4 w = weights[row * Vectors + vector];
            packed_operands[item] = __builtin_shufflevector(w, x, 0, 1, 2, 3, 4, 5, 6, 7);
        }
        __syncthreads();
        if (local_wave == 0) {
            float value = packed_dot<Hidden, RouterRows>(packed_operands + lane % RouterRows,
                Float4{0.0f, 0.0f, 0.0f, 0.0f})[0];
            if (lane < RouterRows) {
                BFloat16 logit(value);
                args.router_logits[expert + lane] = logit;
                keys[expert + lane] = router_key(float(logit), expert + lane);
            }
        }
    } else if (block == SharedGateBlock) {
        const auto* weights = reinterpret_cast<const Short4*>(args.shared_gate_weight);
        for (int vector = threadIdx.x; vector < Vectors; vector += Threads) {
            Short4 x = input[vector];
            Short4 w = weights[vector];
            packed_operands[vector] = __builtin_shufflevector(w, x, 0, 1, 2, 3, 4, 5, 6, 7);
        }
        __syncthreads();
        if (local_wave == 0) {
            float gate = shared_gate_packed(packed_operands);
            if (lane == 0) args.inject_gates[Branches] = gate;
        }
    }
    inject_gate_dots(args.normalized, args.mlp_inject, args.inject_gates, 1, ResidualFirstBlock);
    // Give the shared-only blocks two quarter-K parts each, then use
    // spare router waves and one wave on each residual-gate block.
    int shared_part = -1;
    if (block >= RouterBlocks && block < SharedGateBlock && local_wave < 2) {
        shared_part = local_wave * SharedBlocks + block - RouterBlocks;
    } else if (block < SharedPartsOnRouter && local_wave == 1) {
        shared_part = 2 * SharedBlocks + block;
    } else if (block >= ResidualFirstBlock && local_wave == 0) {
        shared_part = GateUpParts - Branches + block - ResidualFirstBlock;
    }
    if (shared_part >= 0) {
        post_gate_up_partial(args, 0, Topk, shared_part);
    }
    if (!grid_sync(sync.state, sync.timeout_ticks, 40, true)) return false;
    int expert = local_wave * Blocks + block;
    if (expert < Experts) router_rank_qwen4(keys, ranked, args.top_ids, expert);
    if (!grid_sync(sync.state, sync.timeout_ticks, 41, true)) return false;
    // Gate/up needs only the IDs. Compute the weights on a wave that has
    // one projection tile, and publish both at the next grid barrier.
    if (block == Blocks - 1 && local_wave == Threads / 64 - 1) {
        router_weights_qwen4(args.router_logits, ranked, args.top_weights);
    }
    // Assign six or seven consecutive quarter-K tiles to each CU. Adjacent
    // waves read different K quarters while keeping weight tiles together.
    constexpr int Tasks = Topk * GateUpParts;
    int begin = block * Tasks / Blocks;
    int end = (block + 1) * Tasks / Blocks;
    for (int task = begin + local_wave; task < end; task += Threads / 64) {
        post_gate_up_partial(args, 0, task / GateUpParts, task % GateUpParts);
    }
    if (!grid_sync(sync.state, sync.timeout_ticks, 42, true)) return false;
    int slot = blockIdx.x * Slots / Blocks;
    int first_block = (slot * Blocks + Slots - 1) / Slots;
    int end_block = ((slot + 1) * Blocks + Slots - 1) / Slots;
    post_decode_expert_down(args, slot, first_block, end_block);
    // Finish the attention mailbox reuse guard before the expert-down barrier.
    // Each CU can then combine its columns and publish their values directly.
    advance_peer_epoch(sync, 48);
    if (!grid_sync(sync.state, sync.timeout_ticks, 44)) return false;
    // Publish the read acknowledgement after fused reduction and injection.
    // The next mailbox producer waits for remote readers before overwriting.
    return all_reduce<false, true, true>(args.local_moe, args.reduced_moe, Hidden, sync, 46, false, &args);
}

__global__ __launch_bounds__(Threads, 1) void post_attention(PostArguments args) {
    stage_mark(701);
    if (!post_qwen4(args)) __builtin_trap();
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(args.executions, 1);
}
#endif

__global__ __launch_bounds__(Threads, 1) void reduce_probe(const BFloat16* input, BFloat16* output, int count, SyncArguments sync) {
    bool complete = all_reduce(input, output, count, sync, 100);
#ifdef FLASH_QWEN4_HC
    if (!complete) __builtin_trap();
#endif
}

__global__ __launch_bounds__(Threads, 1) void reduce_pair_probe(const BFloat16* first, const BFloat16* second, BFloat16* first_output, BFloat16* second_output, int count, SyncArguments sync) {
    if (!all_reduce(first, first_output, count, sync, 100)) return;
    all_reduce(second, second_output, count, sync, 200);
}

hipError_t launch_cooperative(const void* kernel, void** arguments, void* stream) {
    hipStream_t launch_stream = reinterpret_cast<hipStream_t>(stream);
    hipStreamCaptureStatus capture_status;
    hipGraph_t graph;
    const hipGraphNode_t* dependencies;
    size_t dependency_count;
    hipError_t status = hipStreamGetCaptureInfo_v2(launch_stream, &capture_status, nullptr, &graph, &dependencies, &dependency_count);
    if (status != hipSuccess) return status;
    if (capture_status != hipStreamCaptureStatusNone) {
        if (capture_status != hipStreamCaptureStatusActive) return hipErrorStreamCaptureUnsupported;
        hipKernelNodeParams parameters{};
        parameters.func = const_cast<void*>(kernel);
        parameters.gridDim = dim3(Blocks);
        parameters.blockDim = dim3(Threads);
        parameters.kernelParams = arguments;
        hipGraphNode_t node;
        status = hipGraphAddKernelNode(&node, graph, dependencies, dependency_count, &parameters);
        if (status != hipSuccess) return status;
        hipKernelNodeAttrValue attribute{};
        attribute.cooperative = 1;
        status = hipGraphKernelNodeSetAttribute(node, hipKernelNodeAttributeCooperative, &attribute);
        if (status != hipSuccess) return status;
        attribute.cooperative = 0;
        status = hipGraphKernelNodeGetAttribute(node, hipKernelNodeAttributeCooperative, &attribute);
        if (status != hipSuccess || !attribute.cooperative) return hipErrorStreamCaptureUnsupported;
        return hipStreamUpdateCaptureDependencies(launch_stream, &node, 1, hipStreamSetCaptureDependencies);
    }
    hipLaunchAttribute attribute{};
    attribute.id = hipLaunchAttributeCooperative;
    attribute.val.cooperative = 1;
    hipLaunchConfig_t config{};
    config.gridDim = dim3(Blocks);
    config.blockDim = dim3(Threads);
    config.stream = launch_stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return hipLaunchKernelExC(&config, kernel, arguments);
}

extern "C" int flash_info(int64_t* result) {
    int device, cooperative, multiprocessors, mix_occupancy, post_occupancy, clock;
    hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess) return status;
    status = hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, device);
    if (status != hipSuccess) return status;
    status = hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device);
    if (status != hipSuccess) return status;
    status = hipDeviceGetAttribute(&clock, hipDeviceAttributeWallClockRate, device);
    if (status != hipSuccess) return status;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&mix_occupancy, hc_mix, Threads, 0);
    if (status != hipSuccess) return status;
#ifdef FLASH_QWEN4_HC
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&post_occupancy, post_attention, Threads, 0);
    if (status != hipSuccess) return status;
#else
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&post_occupancy, post_attention, Threads, 0);
    if (status != hipSuccess) return status;
    int multi_decode_occupancy;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&multi_decode_occupancy, post_attention_decode_multi, Threads, 0);
    if (status != hipSuccess) return status;
    post_occupancy = min(post_occupancy, multi_decode_occupancy);
    int verify_occupancy;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&verify_occupancy, post_attention_verify, Threads, 0);
    if (status != hipSuccess) return status;
    if (verify_occupancy < post_occupancy) post_occupancy = verify_occupancy;
#endif
    int64_t values[] = {sizeof(MixArguments), sizeof(PostArguments), sizeof(SyncArguments), sizeof(PeerMemory), cooperative, multiprocessors, mix_occupancy, post_occupancy, clock};
    std::memcpy(result, values, sizeof(values));
    return hipSuccess;
}

extern "C" int flash_stage_attach(void* buffer, int64_t capacity) {
    int64_t ticks = capacity;
    hipError_t status = hipMemcpyToSymbol(HIP_SYMBOL(stage_buffer), &buffer, sizeof(void*));
    if (status != hipSuccess) return status;
    return hipMemcpyToSymbol(HIP_SYMBOL(stage_capacity), &ticks, sizeof(ticks));
}

// records is the per-block record capacity; the host buffer must hold 2 + Blocks * (1 + 3 * records) int64.
extern "C" int flash_cu_attach(void* buffer, int64_t records) {
    int64_t value = records;
    hipError_t status = hipMemcpyToSymbol(HIP_SYMBOL(cu_buffer), &buffer, sizeof(void*));
    if (status != hipSuccess) return status;
    return hipMemcpyToSymbol(HIP_SYMBOL(cu_records), &value, sizeof(value));
}

// Router tie guard counters (see router_topk_guarded): output gets 4 uint64; reset != 0 zeroes them after reading.
// Synchronous copy: call between steps, never inside a graph capture.
#ifndef FLASH_QWEN4_HC
extern "C" int flash_router_guard_counters(unsigned long long* output, int reset) {
    hipError_t status = hipMemcpyFromSymbol(output, HIP_SYMBOL(router_guard_counters), sizeof(unsigned long long) * 4);
    if (status != hipSuccess || !reset) return status;
    unsigned long long zeros[4] = {0ull, 0ull, 0ull, 0ull};
    return hipMemcpyToSymbol(HIP_SYMBOL(router_guard_counters), zeros, sizeof(zeros));
}
#endif

extern "C" int flash_allocate(void** pointer, void* handle) {
    constexpr size_t granule = 2 << 20;
    constexpr size_t allocation = (sizeof(PeerMemory) + granule - 1) / granule * granule;
    hipError_t status = hipExtMallocWithFlags(pointer, allocation, hipDeviceMallocUncached);
    if (status != hipSuccess) return status;
    status = hipMemset(*pointer, 0, allocation);
    if (status != hipSuccess) return status;
    return hipIpcGetMemHandle(reinterpret_cast<hipIpcMemHandle_t*>(handle), *pointer);
}

extern "C" int flash_open(void** pointer, const void* handle) {
    hipIpcMemHandle_t value;
    std::memcpy(&value, handle, sizeof(value));
    return hipIpcOpenMemHandle(pointer, value, hipIpcMemLazyEnablePeerAccess);
}

extern "C" int flash_close(void* pointer, int owner) {
    return owner ? hipFree(pointer) : hipIpcCloseMemHandle(pointer);
}

extern "C" int flash_snapshot(void* pointer, unsigned int* output) {
    return hipMemcpy(output, pointer, sizeof(unsigned int) * 18, hipMemcpyDeviceToHost);
}

extern "C" int flash_mix(MixArguments* args, void* stream) {
    if (args->rows < 1 || args->rows > MaxRows || args->timeout_ticks < 1) return hipErrorInvalidValue;
    void* arguments[] = {args};
    return launch_cooperative(reinterpret_cast<const void*>(hc_mix), arguments, stream);
}

extern "C" int flash_post(PostArguments* args, void* stream) {
    if (args->rows < 1 || args->rows > MaxRows || args->sync.rank < 0 || args->sync.rank >= Ranks) return hipErrorInvalidValue;
    void* arguments[] = {args};
#ifdef FLASH_QWEN4_HC
    if (args->rows != 1 || args->attention_inject == nullptr) return hipErrorInvalidValue;
    return launch_cooperative(reinterpret_cast<const void*>(post_attention), arguments, stream);
#else
    const void* kernel = reinterpret_cast<const void*>(post_attention_decode_multi);
    if (args->rows == 1) kernel = reinterpret_cast<const void*>(post_attention);
    else if (args->rows == 4 || args->rows == 8) kernel = reinterpret_cast<const void*>(post_attention_verify);
    return launch_cooperative(kernel, arguments, stream);
#endif
}

extern "C" int flash_reduce(const BFloat16* input, BFloat16* output, int count, SyncArguments* sync, void* stream) {
    if (count < 1 || count > MaxRows * Hyper || sync->rank < 0 || sync->rank >= Ranks) return hipErrorInvalidValue;
    void* arguments[] = {&input, &output, &count, sync};
    return launch_cooperative(reinterpret_cast<const void*>(reduce_probe), arguments, stream);
}

#ifndef FLASH_QWEN4_HC
extern "C" int flash_reduce_pair(const BFloat16* first, const BFloat16* second, BFloat16* first_output, BFloat16* second_output, int count, SyncArguments* sync, void* stream) {
    if (count < 1 || count > MaxRows * Hyper) return hipErrorInvalidValue;
    void* arguments[] = {&first, &second, &first_output, &second_output, &count, sync};
    return launch_cooperative(reinterpret_cast<const void*>(reduce_pair_probe), arguments, stream);
}
#endif
