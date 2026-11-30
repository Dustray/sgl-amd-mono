#include "kernel.cpp"

constexpr int LocalKey = 256;
constexpr int LocalCore = 768;
constexpr int LocalConv = 1280;
constexpr int LocalProjection = 2048;
constexpr int LocalHeads = 6;
constexpr int Head = 128;

struct GDNArguments {
    MixArguments mix;
    const BFloat16* qkvz_weight;
    const BFloat16* ba_weight;
    const BFloat16* conv_weight;
    const BFloat16* gated_weight;
    const float* a_log;
    const BFloat16* dt_bias;
    const BFloat16* output_weight;
    BFloat16* conv_state;
    float* ssm_state;
    const void* indices;
    BFloat16* projected;
    BFloat16* projected_ba;
    BFloat16* convolved;
    BFloat16* recurrent;
    BFloat16* core;
    BFloat16* output;
    int* executions;
    // Fused MTP verify (requests > 0): per-step conv-window and ssm snapshots in the
    // speculative scratch, indexed by scratch_rows[request]. Rows are front-packed
    // request * steps + step, matching the native EAGLE verify layout.
    BFloat16* conv_window;
    float* intermediate_ssm;
    const void* scratch_rows;
    int64_t conv_slot_stride;
    int64_t conv_channel_stride;
    int64_t conv_history_stride;
    int64_t ssm_slot_stride;
    int64_t index_bytes;
    int64_t slot_count;
    int64_t window_slot_stride;
    int64_t window_step_stride;
    int64_t window_dim_stride;
    int64_t window_win_stride;
    int64_t intermediate_slot_stride;
    int64_t intermediate_step_stride;
    int64_t steps;
    int64_t requests;
    int64_t scratch_slots;  // rows in conv_window / intermediate_ssm; scratch_rows is int32
};

__device__ __forceinline__ int64_t gdn_read_index(const void* table, int64_t index, int64_t bytes) {
    return bytes == 8 ? static_cast<const int64_t*>(table)[index] : static_cast<const int32_t*>(table)[index];
}

__device__ __forceinline__ float gdn_prefix_sum(float value) {
    value += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(value), 280, 15, 15, true));
    value += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(value), 276, 15, 15, true));
    value += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(value), 274, 15, 15, true));
    value += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(value), 273, 15, 15, true));
    value += __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(value), __float_as_uint(value), 322, 10, 15, true));
    value += __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(value), 323, 15, 15, true));
    return __shfl(value, 63, 64);
}

__device__ __forceinline__ float gdn_half_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) value += __shfl_xor(value, offset, 32);
    return value;
}

__device__ __forceinline__ float gdn_exp(float value) {
    return __builtin_amdgcn_exp2f(value * 1.4426950408889634f);
}

__device__ __forceinline__ float gdn_softplus(float value) {
    if (value > 20.0f) return value;
    float logarithm = __builtin_amdgcn_logf(1.0f + gdn_exp(value));
    float high = __uint_as_float(0x3f317217);
    float low = __uint_as_float(0x3377d1cf);
    float product = logarithm * high;
    float correction = fmaf(logarithm, high, -product);
    correction = fmaf(logarithm, low, correction);
    return fmaf(logarithm, high, correction);
}

__global__ __launch_bounds__(Threads, 1) void gdn_attention(GDNArguments args) {
    stage_mark(702);
    __shared__ float query[Head];
    __shared__ float key[Head];
    __shared__ float head_output[Head];
    if (!run_mix(args.mix, 300)) return;
    int rows = args.mix.rows;
    int requests = (int)args.requests;
    // qkvz (2560 -> 2048, 128 tiles per row, K split in ProjectionSplit = 4) and ba (2560 -> 12, 1 tile per row,
    // full K) share one task space: the ba tile of row r is the task after the last qkvz part, so
    // it gets its own wave. 128 tiles at b1 fill only 2 of ~3 waves per block and the stage is a
    // K-long load tail (38.6% util, 2026-11-26); the fp32 partial sums land in the HC-down partials
    // scratch (dead since barrier 302's down reduce, and nothing else touches it before 313), the
    // new barrier 316 releases them, and the next window adds the parts ascending before the same
    // one bf16 rounding of the full-K chain — the same rounding-class change as post's gate+up
    // split. projected feeds the conv/recurrence and the output gemv only (no router here).
    constexpr int ProjectionTiles = LocalProjection / 16;
    constexpr int ProjectionSplit = 4;
    {
        constexpr int ProjectionKHalf = Hidden / ProjectionSplit;
        static_assert(ProjectionKHalf % PipeChunk == 0, "qkvz K half must be a multiple of PipeChunk");
        static_assert(MaxRows * ProjectionTiles * ProjectionSplit * 16 <= PartialFloats, "qkvz split-K partials overflow the scratch");
        int wave = blockIdx.x * 4 + threadIdx.x / 64;
        int lane = threadIdx.x & 63;
        for (int task = wave; task < rows * (ProjectionTiles * ProjectionSplit + 1); task += Blocks * 4) {
            if (task < rows * ProjectionTiles * ProjectionSplit) {
                int row = task / (ProjectionTiles * ProjectionSplit);
                int tile = task / ProjectionSplit % ProjectionTiles;
                int kpart = task % ProjectionSplit;
                float value = matvec16_pipelined<ProjectionKHalf, Hidden>(args.mix.output + row * Hidden + kpart * ProjectionKHalf, args.qkvz_weight + int64_t(tile * 16) * Hidden + kpart * ProjectionKHalf);
                if (lane < 16) args.mix.partials[((row * ProjectionTiles + tile) * ProjectionSplit + kpart) * 16 + lane] = value;
            } else {
                int row = task - rows * ProjectionTiles * ProjectionSplit;
                float value = matvec16_pipelined(args.mix.output + row * Hidden, args.ba_weight, LocalHeads * 2);
                if (lane < LocalHeads * 2) args.projected_ba[row * LocalHeads * 2 + lane] = BFloat16(value);
            }
        }
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 316)) return;
    for (int index = blockIdx.x * Threads + threadIdx.x; index < rows * LocalProjection; index += Blocks * Threads) {
        int row = index / LocalProjection;
        int column = index % LocalProjection;
        const float* slot = args.mix.partials + (row * ProjectionTiles + column / 16) * (ProjectionSplit * 16) + column % 16;
        float value = 0.0f;
#pragma unroll
        for (int kpart = 0; kpart < ProjectionSplit; ++kpart) value += slot[kpart * 16];
        args.projected[index] = BFloat16(value);
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 310)) return;
    if (requests > 0) {
        // Verify: one task per (request, channel) replays the whole chain serially so the
        // rolling window follows the draft order and every step is snapshotted into the
        // scratch, like native causal_conv1d verify (window slots hold [t-2, t-1, t]).
        for (int work = blockIdx.x * Threads + threadIdx.x; work < requests * LocalConv; work += Blocks * Threads) {
            int request = work / LocalConv;
            int channel = work % LocalConv;
            int64_t slot = gdn_read_index(args.indices, request, args.index_bytes);
            int64_t scratch_row = gdn_read_index(args.scratch_rows, request, 4);
            if (slot < 0 || slot >= args.slot_count || scratch_row < 0 || scratch_row >= args.scratch_slots) {
                for (int step = 0; step < (int)args.steps; ++step) args.convolved[(request * (int)args.steps + step) * LocalConv + channel] = BFloat16(0.0f);
                continue;
            }
            BFloat16* history = args.conv_state + slot * args.conv_slot_stride + channel * args.conv_channel_stride;
            BFloat16 window[3] = {history[0], history[args.conv_history_stride], history[2 * args.conv_history_stride]};
            for (int step = 0; step < (int)args.steps; ++step) {
                int row = request * (int)args.steps + step;
                float current = float(args.projected[row * LocalProjection + channel]);
                float value = float(window[0]) * float(args.conv_weight[channel * 4]);
                value = fmaf(float(window[1]), float(args.conv_weight[channel * 4 + 1]), value);
                value = fmaf(float(window[2]), float(args.conv_weight[channel * 4 + 2]), value);
                value = fmaf(current, float(args.conv_weight[channel * 4 + 3]), value);
                args.convolved[row * LocalConv + channel] = BFloat16(value * __builtin_amdgcn_rcpf(1.0f + gdn_exp(-value)));
                BFloat16* snapshot = args.conv_window + scratch_row * args.window_slot_stride + step * args.window_step_stride + channel * args.window_dim_stride;
                snapshot[0] = window[1];
                snapshot[args.window_win_stride] = window[2];
                snapshot[2 * args.window_win_stride] = BFloat16(current);
                window[0] = window[1];
                window[1] = window[2];
                window[2] = BFloat16(current);
            }
            history[0] = window[0];
            history[args.conv_history_stride] = window[1];
            history[2 * args.conv_history_stride] = window[2];
        }
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 314)) return;
    }
    for (int work = blockIdx.x * Threads + threadIdx.x; work < (requests > 0 ? 0 : rows * LocalConv); work += Blocks * Threads) {
        int row = work / LocalConv;
        int channel = work % LocalConv;
        int64_t slot = args.index_bytes == 8 ? static_cast<const int64_t*>(args.indices)[row] : static_cast<const int32_t*>(args.indices)[row];
        if (slot < 0 || slot >= args.slot_count) {
            args.convolved[work] = BFloat16(0.0f);
            continue;
        }
        BFloat16* history = args.conv_state + slot * args.conv_slot_stride + channel * args.conv_channel_stride;
        float current = float(args.projected[row * LocalProjection + channel]);
        float oldest = float(history[0]);
        float middle = float(history[args.conv_history_stride]);
        float newest = float(history[2 * args.conv_history_stride]);
        float value = oldest * float(args.conv_weight[channel * 4]);
        value = fmaf(middle, float(args.conv_weight[channel * 4 + 1]), value);
        value = fmaf(newest, float(args.conv_weight[channel * 4 + 2]), value);
        value = fmaf(current, float(args.conv_weight[channel * 4 + 3]), value);
        history[0] = BFloat16(middle);
        history[args.conv_history_stride] = BFloat16(newest);
        history[2 * args.conv_history_stride] = BFloat16(current);
        args.convolved[work] = BFloat16(value * __builtin_amdgcn_rcpf(1.0f + gdn_exp(-value)));
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 311)) return;
    if (requests > 0) {
        // Verify: one (request, head) task replays the four draft steps serially. Each
        // step reads the previous snapshot (working ssm for step 0), updates it, stores
        // the snapshot, and emits that row's gated output. The working ssm is never
        // written: native verify passes disable_state_update too, and the worker's own
        // commit scatters the accepted-prefix snapshots back.
        for (int work = blockIdx.x; work < requests * LocalHeads; work += Blocks) {
            int request = work / LocalHeads;
            int value_head = work % LocalHeads;
            int key_head = value_head / 3;
            int lane = threadIdx.x & 63;
            int64_t slot = gdn_read_index(args.indices, request, args.index_bytes);
            int64_t scratch_row = gdn_read_index(args.scratch_rows, request, 4);
            if (slot < 0 || slot >= args.slot_count || scratch_row < 0 || scratch_row >= args.scratch_slots) {
                for (int step = 0; step < (int)args.steps; ++step) {
                    if (threadIdx.x < Head) {
                        args.recurrent[(request * (int)args.steps + step) * LocalCore + value_head * Head + threadIdx.x] = BFloat16(0.0f);
                        args.core[(request * (int)args.steps + step) * LocalCore + value_head * Head + threadIdx.x] = BFloat16(0.0f);
                    }
                }
                __syncthreads();
                continue;
            }
            int64_t working_base = slot * args.ssm_slot_stride + value_head * Head * Head;
            int64_t scratch_base = scratch_row * args.intermediate_slot_stride + value_head * Head * Head;
            for (int step = 0; step < (int)args.steps; ++step) {
                int row = request * (int)args.steps + step;
                const float* state_in = step == 0 ? args.ssm_state + working_base : args.intermediate_ssm + scratch_base + (step - 1) * args.intermediate_step_stride;
                float* state_out = args.intermediate_ssm + scratch_base + step * args.intermediate_step_stride;
                if (threadIdx.x < 64) {
                    int channel = lane * 2;
                    float query_first = float(args.convolved[row * LocalConv + key_head * Head + channel]);
                    float query_second = float(args.convolved[row * LocalConv + key_head * Head + channel + 1]);
                    float key_first = float(args.convolved[row * LocalConv + LocalKey + key_head * Head + channel]);
                    float key_second = float(args.convolved[row * LocalConv + LocalKey + key_head * Head + channel + 1]);
                    float query_inverse = __builtin_amdgcn_rsqf(gdn_prefix_sum(query_first * query_first + query_second * query_second) + 1.0e-6f);
                    float key_inverse = __builtin_amdgcn_rsqf(gdn_prefix_sum(key_first * key_first + key_second * key_second) + 1.0e-6f);
                    query[channel] = query_first * query_inverse;
                    query[channel + 1] = query_second * query_inverse;
                    key[channel] = key_first * key_inverse;
                    key[channel + 1] = key_second * key_inverse;
                }
                __syncthreads();
                float gate_input = float(args.projected_ba[row * 12 + LocalHeads + value_head]) + float(args.dt_bias[value_head]);
                float decay = gdn_exp(-gdn_exp(args.a_log[value_head]) * gdn_softplus(gate_input));
                float beta = 1.0f / (1.0f + gdn_exp(-float(args.projected_ba[row * 12 + value_head])));
                int key_start = (threadIdx.x & 31) * 4;
                for (int value_index = threadIdx.x / 32; value_index < Head; value_index += Threads / 32) {
                    int64_t offset = value_index * Head + key_start;
                    float state[4], products[4];
                    for (int element = 0; element < 4; ++element) {
                        state[element] = state_in[offset + element] * decay;
                        products[element] = state[element] * key[key_start + element];
                    }
                    float prediction = gdn_half_sum(((products[0] + products[1]) + products[2]) + products[3]);
                    float value = float(args.convolved[row * LocalConv + 2 * LocalKey + value_head * Head + value_index]);
                    float delta = (value - prediction) * beta;
                    for (int element = 0; element < 4; ++element) {
                        state[element] = fmaf(delta, key[key_start + element], state[element]);
                        state_out[offset + element] = state[element];
                        products[element] = state[element] * query[key_start + element];
                    }
                    float result = gdn_half_sum(((products[0] + products[1]) + products[2]) + products[3]) * 0.08838834764831845f;
                    if ((threadIdx.x & 31) == 0) {
                        BFloat16 recurrent = BFloat16(result);
                        args.recurrent[row * LocalCore + value_head * Head + value_index] = recurrent;
                        head_output[value_index] = float(recurrent);
                    }
                }
                __syncthreads();
                if (threadIdx.x < 64) {
                    int start = threadIdx.x * 2;
                    float variance = gdn_prefix_sum(head_output[start] * head_output[start] + head_output[start + 1] * head_output[start + 1]);
                    float inverse = __builtin_amdgcn_rsqf(variance / Head + 1.0e-6f);
                    for (int element = 0; element < 2; ++element) {
                        int channel = start + element;
                        float z = float(args.projected[row * LocalProjection + LocalConv + value_head * Head + channel]);
                        float gate = 1.0f / (1.0f + gdn_exp(-z));
                        args.core[row * LocalCore + value_head * Head + channel] = BFloat16(head_output[channel] * inverse * float(args.gated_weight[channel]) * gate);
                    }
                }
                __syncthreads();
            }
        }
    }
    // Decode: one row per request, state updated in place (skipped by verify above). Each value
    // row of the recurrence is independent of the others, so the 128-row loop splits into four
    // 32-row quarters on separate blocks (bit-identical per row); the head RMS norm then runs
    // per (row, head) afterwards off the published BF16 `recurrent`, whose values equal the
    // former in-register head_output exactly. At batch 1 this spreads 24 blocks over the grid
    // instead of the 6 that one task per head allowed.
    if (requests == 0) {
        for (int work = blockIdx.x; work < rows * LocalHeads * 4; work += Blocks) {
            int row = work / (LocalHeads * 4);
            int value_head = work / 4 % LocalHeads;
            int quarter = work % 4;
            int key_head = value_head / 3;
            int lane = threadIdx.x & 63;
            int64_t slot = args.index_bytes == 8 ? static_cast<const int64_t*>(args.indices)[row] : static_cast<const int32_t*>(args.indices)[row];
            if (slot < 0 || slot >= args.slot_count) {
                if (threadIdx.x < Head) args.recurrent[row * LocalCore + value_head * Head + threadIdx.x] = BFloat16(0.0f);
                __syncthreads();
                continue;
            }
            if (threadIdx.x < 64) {
                int channel = lane * 2;
                float query_first = float(args.convolved[row * LocalConv + key_head * Head + channel]);
                float query_second = float(args.convolved[row * LocalConv + key_head * Head + channel + 1]);
                float key_first = float(args.convolved[row * LocalConv + LocalKey + key_head * Head + channel]);
                float key_second = float(args.convolved[row * LocalConv + LocalKey + key_head * Head + channel + 1]);
                float query_inverse = __builtin_amdgcn_rsqf(gdn_prefix_sum(query_first * query_first + query_second * query_second) + 1.0e-6f);
                float key_inverse = __builtin_amdgcn_rsqf(gdn_prefix_sum(key_first * key_first + key_second * key_second) + 1.0e-6f);
                query[channel] = query_first * query_inverse;
                query[channel + 1] = query_second * query_inverse;
                key[channel] = key_first * key_inverse;
                key[channel + 1] = key_second * key_inverse;
            }
            __syncthreads();
            float gate_input = float(args.projected_ba[row * 12 + LocalHeads + value_head]) + float(args.dt_bias[value_head]);
            float decay = gdn_exp(-gdn_exp(args.a_log[value_head]) * gdn_softplus(gate_input));
            float beta = 1.0f / (1.0f + gdn_exp(-float(args.projected_ba[row * 12 + value_head])));
            int key_start = (threadIdx.x & 31) * 4;
            for (int value_index = quarter * (Head / 4) + threadIdx.x / 32; value_index < (quarter + 1) * (Head / 4); value_index += Threads / 32) {
                int64_t offset = slot * args.ssm_slot_stride + value_head * Head * Head + value_index * Head + key_start;
                float state[4], products[4];
                for (int element = 0; element < 4; ++element) {
                    state[element] = args.ssm_state[offset + element] * decay;
                    products[element] = state[element] * key[key_start + element];
                }
                float prediction = gdn_half_sum(((products[0] + products[1]) + products[2]) + products[3]);
                float value = float(args.convolved[row * LocalConv + 2 * LocalKey + value_head * Head + value_index]);
                float delta = (value - prediction) * beta;
                for (int element = 0; element < 4; ++element) {
                    state[element] = fmaf(delta, key[key_start + element], state[element]);
                    args.ssm_state[offset + element] = state[element];
                    products[element] = state[element] * query[key_start + element];
                }
                float result = gdn_half_sum(((products[0] + products[1]) + products[2]) + products[3]) * 0.08838834764831845f;
                if ((threadIdx.x & 31) == 0) args.recurrent[row * LocalCore + value_head * Head + value_index] = BFloat16(result);
            }
            __syncthreads();
        }
    }
    // Only decode needs the barrier between the recurrent quarters and the head norm; verify
    // already finished both per (request, head) above. `requests` is a launch argument, so every
    // block takes the same branch and the grid barrier count stays uniform.
    if (requests == 0) {
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 315)) return;
        for (int work = blockIdx.x; work < rows * LocalHeads; work += Blocks) {
            int row = work / LocalHeads;
            int value_head = work % LocalHeads;
            int64_t slot = args.index_bytes == 8 ? static_cast<const int64_t*>(args.indices)[row] : static_cast<const int32_t*>(args.indices)[row];
            if (threadIdx.x < 64) {
                int start = threadIdx.x * 2;
                int64_t base = row * LocalCore + value_head * Head;
                if (slot < 0 || slot >= args.slot_count) {
                    args.core[base + start] = BFloat16(0.0f);
                    args.core[base + start + 1] = BFloat16(0.0f);
                    continue;
                }
                float first = float(args.recurrent[base + start]);
                float second = float(args.recurrent[base + start + 1]);
                float variance = gdn_prefix_sum(first * first + second * second);
                float inverse = __builtin_amdgcn_rsqf(variance / Head + 1.0e-6f);
                for (int element = 0; element < 2; ++element) {
                    int channel = start + element;
                    float value = channel == start ? first : second;
                    float z = float(args.projected[row * LocalProjection + LocalConv + value_head * Head + channel]);
                    float gate = 1.0f / (1.0f + gdn_exp(-z));
                    args.core[base + channel] = BFloat16(value * inverse * float(args.gated_weight[channel]) * gate);
                }
            }
        }
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 312)) return;
    // core (LocalCore=768) -> output (Hidden=2560): 160 tiles per row, so at b1 the plain gemv runs
    // 160 of the 320 waves (blocks 40-79 wait in the barrier, 41.1% util, 2026-11-27). Split-K by 2
    // fills every wave; the two half-K (384) fp32 sums land in the HC-down partials scratch (dead
    // since qkvz's combine at 310, and nothing but this gemv touches it between 312 and 313), the
    // new barrier 317 releases them, and the next window adds the halves ascending before the same
    // one bf16 round. Rounding-class: the output feeds attention/inject only (no router). Runs for
    // decode and verify alike, so the barrier count stays uniform.
    {
        constexpr int OutputTiles = Hidden / 16;
        constexpr int OutputSplit = 2;
        constexpr int OutputKHalf = LocalCore / OutputSplit;
        static_assert(OutputKHalf % PipeChunk == 0, "output K half must be a multiple of PipeChunk");
        static_assert(MaxRows * OutputTiles * OutputSplit * 16 <= PartialFloats, "output split-K partials overflow the scratch");
        int wave = blockIdx.x * 4 + threadIdx.x / 64;
        int lane = threadIdx.x & 63;
        for (int task = wave; task < rows * OutputTiles * OutputSplit; task += Blocks * 4) {
            int row = task / (OutputTiles * OutputSplit);
            int tile = task / OutputSplit % OutputTiles;
            int kpart = task % OutputSplit;
            float value = matvec16_pipelined<OutputKHalf, LocalCore>(args.core + row * LocalCore + kpart * OutputKHalf, args.output_weight + int64_t(tile * 16) * LocalCore + kpart * OutputKHalf);
            if (lane < 16) args.mix.partials[((row * OutputTiles + tile) * OutputSplit + kpart) * 16 + lane] = value;
        }
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 317)) return;
    for (int index = blockIdx.x * Threads + threadIdx.x; index < rows * Hidden; index += Blocks * Threads) {
        int row = index / Hidden;
        int column = index % Hidden;
        const float* slot = args.mix.partials + (row * (Hidden / 16) + column / 16) * 32 + column % 16;
        args.output[index] = BFloat16(slot[0] + slot[16]);
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 313)) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(args.executions, 1);
        atomicAdd(args.mix.executions, 1);
    }
    return;
}

extern "C" int flash_gdn_info(int64_t* result) {
    int occupancy;
    hipError_t status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, gdn_attention, Threads, 0);
    if (status != hipSuccess) return status;
    result[0] = sizeof(GDNArguments);
    result[1] = occupancy;
    return hipSuccess;
}

extern "C" int flash_gdn(GDNArguments* args, void* stream) {
    if (args->mix.rows < 1 || args->mix.rows > MaxRows || args->slot_count < 1 || (args->index_bytes != 4 && args->index_bytes != 8)) return hipErrorInvalidValue;
    if (args->requests > 0 && (args->steps < 1 || args->requests * args->steps != args->mix.rows || args->scratch_slots < 1)) return hipErrorInvalidValue;
    void* arguments[] = {args};
    return launch_cooperative(reinterpret_cast<const void*>(gdn_attention), arguments, stream);
}
