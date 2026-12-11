#include "kernel.cpp"

constexpr int Head = 128;
#ifdef FLASH_QWEN4_HC
constexpr int LocalKey = 4 * Head;
constexpr int LocalHeads = 8;
#else
constexpr int LocalKey = 2 * Head;
constexpr int LocalHeads = 6;
#endif
constexpr int LocalCore = LocalHeads * Head;
constexpr int LocalConv = 2 * LocalKey + LocalCore;
constexpr int LocalProjection = LocalConv + LocalCore;
constexpr int ValueHeadsPerKey = LocalHeads / (LocalKey / Head);
constexpr int LocalBA = 2 * LocalHeads;
constexpr int RecurrentQuarters = 4;
constexpr int DecodeRecurrentSlices = 12;
constexpr int ProjectionSplit = 4;
constexpr int DecodeHeadArrivals = LocalProjection * ProjectionSplit;
constexpr int DecodeOutputArrivals = DecodeHeadArrivals + LocalHeads;
constexpr int DecodeProjectionGroups = LocalKey / Head;
constexpr int DecodeProjectionReady = DownChunks * Lowrank + Branches;
#ifndef FLASH_QWEN4_HC
static_assert(DecodeOutputArrivals + 1 <= DecodeProjectionReady);
static_assert(DecodeProjectionReady + DecodeProjectionGroups <= PartialFloats);
#endif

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
    const BFloat16* attention_inject;
    float* inject_gates;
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

__device__ __forceinline__ void gdn_normalize_qk(const GDNArguments& args, int row, int head, float* query, float* key) {
    int channel = (threadIdx.x & 63) * 2;
    const BFloat16* base = args.convolved + row * LocalConv + head * Head + channel;
    float query_first = float(base[0]);
    float query_second = float(base[1]);
    float key_first = float(base[LocalKey]);
    float key_second = float(base[LocalKey + 1]);
    float query_inverse = __builtin_amdgcn_rsqf(gdn_prefix_sum(query_first * query_first + query_second * query_second) + 1.0e-6f);
    float key_inverse = __builtin_amdgcn_rsqf(gdn_prefix_sum(key_first * key_first + key_second * key_second) + 1.0e-6f);
    query[channel] = query_first * query_inverse;
    query[channel + 1] = query_second * query_inverse;
    key[channel] = key_first * key_inverse;
    key[channel + 1] = key_second * key_inverse;
}

__device__ __forceinline__ float gdn_recurrent_step(float (&state)[4], const float* query, const float* key,
                                                    float decay, float beta, float value) {
    float products[4];
    for (int element = 0; element < 4; ++element) {
        state[element] *= decay;
        products[element] = state[element] * key[element];
    }
    float prediction = gdn_half_sum(((products[0] + products[1]) + products[2]) + products[3]);
    float delta = (value - prediction) * beta;
    for (int element = 0; element < 4; ++element) {
        state[element] = fmaf(delta, key[element], state[element]);
        products[element] = state[element] * query[element];
    }
    return gdn_half_sum(((products[0] + products[1]) + products[2]) + products[3]) * 0.08838834764831845f;
}

__device__ __forceinline__ void gdn_recurrent_single_request(const GDNArguments& args) {
    constexpr int ValuesPerBlock = Threads / 32;
    static_assert((Head + Blocks / LocalHeads - 1) / (Blocks / LocalHeads) <= 2 * ValuesPerBlock);
    int block = blockIdx.x;
    int head = block * LocalHeads / Blocks;
    int head_begin = (head * Blocks + LocalHeads - 1) / LocalHeads;
    int head_end = ((head + 1) * Blocks + LocalHeads - 1) / LocalHeads;
    int first = (block - head_begin) * Head / (head_end - head_begin);
    int end = (block - head_begin + 1) * Head / (head_end - head_begin);
    int lane = threadIdx.x & 31;
    int value = first + threadIdx.x / 32;
    int steps = static_cast<int>(args.steps);
    int64_t slot = gdn_read_index(args.indices, 0, args.index_bytes);
    int64_t scratch = gdn_read_index(args.scratch_rows, 0, 4);
    if (slot < 0 || slot >= args.slot_count || scratch < 0 || scratch >= args.scratch_slots) {
        if (threadIdx.x < end - first) {
            for (int step = 0; step < steps; ++step) {
                args.recurrent[step * LocalCore + head * Head + first + threadIdx.x] = BFloat16(0.0f);
            }
        }
        return;
    }

    // Each wave prepares one draft step's Q/K. Half waves then own state
    // rows across the entire chain, publishing every FP32 snapshot for commit.
    __shared__ float queries[MaxRows][Head];
    __shared__ float keys[MaxRows][Head];
    for (int step = threadIdx.x / 64; step < steps; step += Threads / 64) {
        gdn_normalize_qk(args, step, head / ValueHeadsPerKey, queries[step], keys[step]);
    }
    __syncthreads();

    int64_t head_offset = head * Head * Head;
    const float* state_in = args.ssm_state + slot * args.ssm_slot_stride + head_offset;
    float* snapshots = args.intermediate_ssm + scratch * args.intermediate_slot_stride + head_offset;
    float state[2][4];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        int index = value + part * ValuesPerBlock;
        if (index < end) {
            for (int element = 0; element < 4; ++element) state[part][element] = state_in[index * Head + lane * 4 + element];
        }
    }
    for (int step = 0; step < steps; ++step) {
        float gate = float(args.projected_ba[step * LocalBA + LocalHeads + head]) + float(args.dt_bias[head]);
        float decay = gdn_exp(-gdn_exp(args.a_log[head]) * gdn_softplus(gate));
        float beta = 1.0f / (1.0f + gdn_exp(-float(args.projected_ba[step * LocalBA + head])));
        float* state_out = snapshots + step * args.intermediate_step_stride;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            int index = value + part * ValuesPerBlock;
            if (index < end) {
                float input = float(args.convolved[step * LocalConv + 2 * LocalKey + head * Head + index]);
                float result = gdn_recurrent_step(state[part], queries[step] + lane * 4, keys[step] + lane * 4, decay, beta, input);
                for (int element = 0; element < 4; ++element) state_out[index * Head + lane * 4 + element] = state[part][element];
                if (lane == 0) args.recurrent[step * LocalCore + head * Head + index] = BFloat16(result);
            }
        }
    }
}

// Single-request verify splits a head's output pairs between two CUs.
// Both waves execute the original 64-lane RMS reduction.
__device__ __forceinline__ void gdn_gate_core_verify_four(const GDNArguments& args) {
    constexpr int HeadTasks = 4 * LocalHeads;
    constexpr int Pairs = Head / 2;
    static_assert(2 * HeadTasks <= Blocks && Pairs == 64);
    int block = blockIdx.x;
    int lane = threadIdx.x;
    if (block >= 2 * HeadTasks || lane >= Pairs) return;
    int head_task = block % HeadTasks;
    int value_head = head_task % LocalHeads;
    int row = head_task / LocalHeads;
    int start = 2 * lane;
    int base = head_task * Head;
    bool write_pair = lane / 32 == block / HeadTasks;
    int64_t slot = gdn_read_index(args.indices, 0, args.index_bytes);
    int64_t scratch_row = gdn_read_index(args.scratch_rows, 0, 4);
    auto* output = reinterpret_cast<unsigned int*>(args.core + base);
    if (slot < 0 || slot >= args.slot_count || scratch_row < 0 || scratch_row >= args.scratch_slots) {
        if (write_pair) output[lane] = 0u;
        return;
    }
    unsigned int recurrent = reinterpret_cast<const unsigned int*>(args.recurrent + base)[lane];
    float first = __uint_as_float(recurrent << 16);
    float second = __uint_as_float(recurrent & 0xffff0000u);
    float variance = gdn_prefix_sum(first * first + second * second);
    float inverse = __builtin_amdgcn_rsqf(variance / Head + 1.0e-6f);
    if (!write_pair) return;
    const BFloat16* projection = args.projected + row * LocalProjection + LocalConv + value_head * Head;
    unsigned int z = reinterpret_cast<const unsigned int*>(projection)[lane];
    unsigned int w = reinterpret_cast<const unsigned int*>(args.gated_weight)[lane];
    float gate0 = 1.0f / (1.0f + gdn_exp(-__uint_as_float(z << 16)));
    float gate1 = 1.0f / (1.0f + gdn_exp(-__uint_as_float(z & 0xffff0000u)));
    args.core[base + start] = BFloat16(first * inverse * __uint_as_float(w << 16) * gate0);
    args.core[base + start + 1] = BFloat16(second * inverse * __uint_as_float(w & 0xffff0000u) * gate1);
}

template <bool Published = false>
__device__ __forceinline__ void gdn_gate_head(const GDNArguments& args, int row, int value_head, bool valid) {
    int start = threadIdx.x * 2;
    int64_t base = row * LocalCore + value_head * Head;
    if (!valid) {
        args.core[base + start] = BFloat16(0.0f);
        args.core[base + start + 1] = BFloat16(0.0f);
        return;
    }
    float first, second;
    if constexpr (Published) {
        // Other CUs wrote the completed head. Bypass any older L1 copy.
        unsigned int pair = __builtin_nontemporal_load(reinterpret_cast<const unsigned int*>(args.recurrent + base + start));
        first = __uint_as_float(pair << 16);
        second = __uint_as_float(pair & 0xffff0000u);
    } else {
        first = float(args.recurrent[base + start]);
        second = float(args.recurrent[base + start + 1]);
    }
    float variance = gdn_prefix_sum(first * first + second * second);
    float inverse = __builtin_amdgcn_rsqf(variance / Head + 1.0e-6f);
    for (int element = 0; element < 2; ++element) {
        int channel = start + element;
        float value = element == 0 ? first : second;
        float z = float(args.projected[row * LocalProjection + LocalConv + value_head * Head + channel]);
        float gate = 1.0f / (1.0f + gdn_exp(-z));
        args.core[base + channel] = BFloat16(value * inverse * float(args.gated_weight[channel]) * gate);
    }
}

template <bool Verify>
__device__ __forceinline__ void gdn_gate_core(const GDNArguments& args) {
    for (int work = blockIdx.x; work < args.mix.rows * LocalHeads; work += Blocks) {
        int row = work / LocalHeads;
        int value_head = work % LocalHeads;
        if (threadIdx.x >= 64) continue;
        int request = row;
        bool valid_scratch = true;
        if constexpr (Verify) {
            request /= static_cast<int>(args.steps);
            int64_t scratch_row = gdn_read_index(args.scratch_rows, request, 4);
            valid_scratch = scratch_row >= 0 && scratch_row < args.scratch_slots;
        }
        int64_t slot = gdn_read_index(args.indices, request, args.index_bytes);
        gdn_gate_head(args, row, value_head, slot >= 0 && slot < args.slot_count && valid_scratch);
    }
}

#ifdef FLASH_QWEN4_HC
__device__ __forceinline__ void gdn_gate_qwen4(const GDNArguments& args) {
    constexpr int Pairs = Head / 2;
    constexpr int ShardsPerHead = Blocks / LocalHeads;
    static_assert(Pairs == 64 && Blocks % LocalHeads == 0);
    int lane = threadIdx.x;
    if (lane >= Pairs) return;
    int head = blockIdx.x / ShardsPerHead;
    int shard = blockIdx.x % ShardsPerHead;
    int base = head * Head;
    int64_t slot = gdn_read_index(args.indices, 0, args.index_bytes);
    int channel = shard * Head / ShardsPerHead + lane;
    bool owns = channel < (shard + 1) * Head / ShardsPerHead;
    if (slot < 0 || slot >= args.slot_count) {
        if (owns) args.core[base + channel] = BFloat16(0.0f);
        return;
    }
    // Blocks read the same head in the original RMS reduction order
    // and write disjoint channels.
    unsigned int packed = reinterpret_cast<const unsigned int*>(args.recurrent + base)[lane];
    float first = __uint_as_float(packed << 16);
    float second = __uint_as_float(packed & 0xffff0000u);
    float variance = gdn_prefix_sum(first * first + second * second);
    float inverse = __builtin_amdgcn_rsqf(variance / Head + 1.0e-6f);
    const BFloat16* projection = args.projected + LocalConv + base;
    if (owns) {
        float value = float(args.recurrent[base + channel]);
        float gate = 1.0f / (1.0f + gdn_exp(-float(projection[channel])));
        args.core[base + channel] = BFloat16(value * inverse * float(args.gated_weight[channel]) * gate);
    }
}
#endif

__device__ __forceinline__ BFloat16 gdn_fold_projection(const float* partials, int index) {
    const float* slot = partials + (index / 16) * (ProjectionSplit * 16) + index % 16;
    float value = 0.0f;
#pragma unroll
    for (int kpart = 0; kpart < ProjectionSplit; ++kpart) value += slot[kpart * 16];
    return BFloat16(value);
}

__device__ __forceinline__ void gdn_conv_decode_channel(const GDNArguments& args, int row, int channel, BFloat16 projected) {
    int index = row * LocalConv + channel;
    int64_t slot = gdn_read_index(args.indices, row, args.index_bytes);
    if (slot < 0 || slot >= args.slot_count) {
        args.convolved[index] = BFloat16(0.0f);
        return;
    }
    BFloat16* history = args.conv_state + slot * args.conv_slot_stride + channel * args.conv_channel_stride;
    float current = float(projected);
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
    args.convolved[index] = BFloat16(value * __builtin_amdgcn_rcpf(1.0f + gdn_exp(-value)));
}

__device__ __forceinline__ void gdn_conv_verify_channel(const GDNArguments& args, int request, int channel) {
    int64_t slot = gdn_read_index(args.indices, request, args.index_bytes);
    int64_t scratch_row = gdn_read_index(args.scratch_rows, request, 4);
    if (slot < 0 || slot >= args.slot_count || scratch_row < 0 || scratch_row >= args.scratch_slots) {
        for (int step = 0; step < (int)args.steps; ++step) args.convolved[(request * (int)args.steps + step) * LocalConv + channel] = BFloat16(0.0f);
        return;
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

template <int Width>
__device__ __forceinline__ float2 gdn_project_tile_pair(const BFloat16* input,
                                                         const BFloat16* first, const BFloat16* second) {
    static_assert(Width % PipeChunk == 0 && PipeDepth == 2);
    constexpr int Chunks = Width / PipeChunk;
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
    const BFloat16* row_first = first + (lane % 16) * Hidden + column;
    const BFloat16* row_second = second + (lane % 16) * Hidden + column;
    Short4 weights_first[2][PipeSteps], weights_second[2][PipeSteps], inputs[2][PipeSteps];
#pragma unroll
    for (int step = 0; step < PipeSteps; ++step) {
        weights_first[0][step] = *reinterpret_cast<const Short4*>(row_first + step * 16);
        weights_second[0][step] = *reinterpret_cast<const Short4*>(row_second + step * 16);
        inputs[0][step] = lane % 16 == 0 ? *reinterpret_cast<const Short4*>(input + column + step * 16) : Short4{};
    }
    Float4 a{}, b{};
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk) {
        int current = chunk % 2;
        if (chunk + 1 < Chunks) {
            int into = (chunk + 1) % 2;
            int offset = (chunk + 1) * PipeChunk;
#pragma unroll
            for (int step = 0; step < PipeSteps; ++step) {
                weights_first[into][step] = *reinterpret_cast<const Short4*>(row_first + offset + step * 16);
                weights_second[into][step] = *reinterpret_cast<const Short4*>(row_second + offset + step * 16);
                inputs[into][step] = lane % 16 == 0 ? *reinterpret_cast<const Short4*>(input + column + offset + step * 16) : Short4{};
            }
        }
#pragma unroll
        for (int step = 0; step < PipeSteps; ++step) {
            a = __builtin_hcu_mmac_f32_16x16x16_bf16(weights_first[current][step], inputs[current][step], a);
            b = __builtin_hcu_mmac_f32_16x16x16_bf16(weights_second[current][step], inputs[current][step], b);
        }
    }
    return make_float2(a[0], b[0]);
}

__device__ __forceinline__ int gdn_projection_conv_tile(int group, int index) {
    constexpr int TilesPerHead = Head / 16;
    constexpr int TilesPerKey = LocalKey / 16;
    constexpr int ValueTilesPerGroup = LocalCore / 16 / DecodeProjectionGroups;
    if (index < 2 * TilesPerHead) {
        int projection = index / TilesPerHead;
        return projection * TilesPerKey + group * TilesPerHead + index % TilesPerHead;
    }
    return 2 * TilesPerKey + group * ValueTilesPerGroup + index - 2 * TilesPerHead;
}

#ifndef FLASH_QWEN4_HC
__device__ __forceinline__ void gdn_project_decode(const GDNArguments& args) {
    constexpr int Columns = 16;
    constexpr int KPart = Hidden / ProjectionSplit;
    constexpr int QKVTiles = LocalConv / Columns;
    constexpr int ZTiles = (LocalProjection - LocalConv) / Columns;
    static_assert(QKVTiles == Blocks && ProjectionSplit == Threads / 64);
    constexpr int BABlocks = 4;
    constexpr int ProjectionBlocks = Blocks - BABlocks;
    static_assert(ZTiles + BABlocks <= ProjectionBlocks);
    static_assert(LocalHeads * 2 % BABlocks == 0);
    int block = blockIdx.x;
    int kpart = threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    if (block >= ProjectionBlocks) {
        constexpr int BAOutputs = LocalHeads * 2 / BABlocks;
        if (kpart < BAOutputs) {
            int output = (block - ProjectionBlocks) * BAOutputs + kpart;
            float value = matvec16_pipelined<Hidden, Hidden, 3>(
                args.mix.output, args.ba_weight + int64_t(output) * Hidden, 1);
            if (lane == 0) args.projected_ba[output] = BFloat16(value);
        }
        if (block == ProjectionBlocks && threadIdx.x < LocalHeads + 1) {
            auto* arrivals = reinterpret_cast<unsigned int*>(args.mix.partials + DecodeHeadArrivals);
            arrivals[threadIdx.x] = 0;
        }
        return;
    }
    // A key head and its three value heads share the same projection
    // group. Each BA tile supplies either B or A to one of the groups.
    static_assert(DecodeProjectionGroups == 2 && Blocks % DecodeProjectionGroups == 0);
    constexpr int BlocksPerGroup = ProjectionBlocks / DecodeProjectionGroups;
    constexpr int ZTilesPerGroup = ZTiles / DecodeProjectionGroups;
    constexpr int ConvTilesPerGroup = QKVTiles / DecodeProjectionGroups;
    int group = block % DecodeProjectionGroups;
    int owner = block / DecodeProjectionGroups;
    int first = gdn_projection_conv_tile(group, owner);
    int second = -1;
    if (owner < ZTilesPerGroup) second = QKVTiles + group * ZTilesPerGroup + owner;
    else if (owner < ZTilesPerGroup + ConvTilesPerGroup - BlocksPerGroup) {
        second = gdn_projection_conv_tile(group, BlocksPerGroup + owner - ZTilesPerGroup);
    }
    const BFloat16* input = args.mix.output + kpart * KPart;
    // Store both sets of four quarters before one block-local fold.
    __shared__ float partials[2][ProjectionSplit * Columns];
    const BFloat16* first_weight = args.qkvz_weight + int64_t(first * Columns) * Hidden + kpart * KPart;
    if (second >= 0) {
        const BFloat16* second_weight = args.qkvz_weight + int64_t(second * Columns) * Hidden + kpart * KPart;
        float2 value = gdn_project_tile_pair<KPart>(input, first_weight, second_weight);
        if (lane < Columns) {
            partials[0][kpart * Columns + lane] = value.x;
            partials[1][kpart * Columns + lane] = value.y;
        }
    } else {
        float value = matvec16_pipelined<KPart, Hidden>(input, first_weight);
        if (lane < Columns) partials[0][kpart * Columns + lane] = value;
    }
    __syncthreads();
    if (kpart < 2 && lane < Columns) {
        int tile = kpart == 0 ? first : second;
        if (tile >= 0) {
            int channel = tile * Columns + lane;
            BFloat16 value = gdn_fold_projection(partials[kpart], lane);
            args.projected[channel] = value;
            if (tile < QKVTiles) gdn_conv_decode_channel(args, 0, channel, value);
        }
    }
}

__device__ __forceinline__ bool gdn_wait_projection(const GDNArguments& args) {
    constexpr int Arrivals = Blocks / DecodeProjectionGroups;
    auto* ready = reinterpret_cast<unsigned int*>(args.mix.partials + DecodeProjectionReady);
    auto* counter = ready + blockIdx.x % DecodeProjectionGroups;
    __shared__ bool success;
    stage_mark(1322);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __scoped_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        int64_t begin = wall_clock64();
        success = true;
        while (__scoped_atomic_load_n(counter, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < Arrivals) {
            if (atomicAdd(args.mix.synchronization + 2, 0u) ||
                wall_clock64() - begin > args.mix.timeout_ticks) {
                atomicCAS(args.mix.synchronization + 2, 0u, 322u);
                success = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    if (success) stage_mark(322);
    return success;
}

#endif

__device__ __forceinline__ void gdn_publish_core(const GDNArguments& args) {
    // Every lane writes two core values before the wave leader reports the head.
    __threadfence();
    __builtin_amdgcn_wave_barrier();
    if (threadIdx.x == 0) {
        auto* arrivals = reinterpret_cast<unsigned int*>(args.mix.partials + DecodeOutputArrivals);
        __scoped_atomic_fetch_add(arrivals, 1u,
                                  __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    }
}

__device__ __forceinline__ bool gdn_wait_core(const GDNArguments& args) {
    __shared__ bool ready;
    if (threadIdx.x == 0) {
        auto* arrivals = reinterpret_cast<const unsigned int*>(args.mix.partials + DecodeOutputArrivals);
        int64_t start = wall_clock64();
        ready = true;
        while (__scoped_atomic_load_n(arrivals, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < LocalHeads) {
            if (wall_clock64() - start > args.mix.timeout_ticks) {
                atomicCAS(args.mix.synchronization + 2, 0u, 320u);
                ready = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    return ready;
}

__device__ __forceinline__ bool gdn_sync(MixArguments mix, unsigned int stage) {
    bool ready = grid_sync(mix.synchronization, mix.timeout_ticks, stage);
#ifdef FLASH_QWEN4_HC
    if (!ready) __builtin_trap();
#endif
    return ready;
}

template <bool VerifyFour, bool DecodeOne = false>
__global__ __launch_bounds__(Threads, 1) void gdn_attention(GDNArguments args) {
    stage_mark(702);
    if constexpr (VerifyFour) {
        args.mix.rows = 4;
        args.requests = 1;
        args.steps = 4;
    }
    __shared__ float query[Head];
    __shared__ float key[Head];
#ifndef FLASH_QWEN4_HC
    if constexpr (DecodeOne) {
        if (blockIdx.x == 0 && threadIdx.x < DecodeProjectionGroups) {
            auto* ready = reinterpret_cast<unsigned int*>(args.mix.partials + DecodeProjectionReady);
            ready[threadIdx.x] = 0;
        }
        if (!run_mix_decode_tiled(args.mix, 300)) return;
    } else
#endif
    {
        if (!run_mix(args.mix, 300)) {
#ifdef FLASH_QWEN4_HC
            __builtin_trap();
#endif
            return;
        }
    }
    int rows = args.mix.rows;
    int requests = (int)args.requests;
    constexpr int ProjectionTiles = LocalProjection / 16;
    constexpr int ProjectionKPart = Hidden / ProjectionSplit;
    static_assert(ProjectionKPart % PipeChunk == 0);
#ifdef FLASH_QWEN4_HC
    static_assert(!VerifyFour && !DecodeOne);
    static_assert(ProjectionTiles * ProjectionSplit * 16 <= PartialFloats);
#else
    static_assert(MaxRows * ProjectionTiles * ProjectionSplit * 16 <= PartialFloats);
#endif
    static_assert(MaxRows <= Blocks);
#ifndef FLASH_QWEN4_HC
    if constexpr (VerifyFour) {
        // All four projection quarters of a tile share a block. Its
        // convolution can start as soon as those quarters finish.
        static_assert(LocalConv == Blocks * 16 && ProjectionSplit == Threads / 64);
        __shared__ float partials[4 * ProjectionSplit * 16];
        int kpart = threadIdx.x / 64;
        int lane = threadIdx.x & 63;
        for (int tile = blockIdx.x; tile < ProjectionTiles; tile += Blocks) {
            const BFloat16* weight = args.qkvz_weight + int64_t(tile * 16) * Hidden + kpart * ProjectionKPart;
#pragma unroll
            for (int row = 0; row < 4; row += 2) {
                float value = matvec16_pipelined<ProjectionKPart, Hidden, PipeDepth, 2>(
                    args.mix.output + row * Hidden + kpart * ProjectionKPart, weight);
                if (lane < 32) {
                    partials[((row + lane / 16) * ProjectionSplit + kpart) * 16 + lane % 16] = value;
                }
            }
            __syncthreads();
            if (kpart == 0 && lane < 16) {
                int channel = tile * 16 + lane;
#pragma unroll
                for (int row = 0; row < 4; ++row) {
                    args.projected[row * LocalProjection + channel] =
                        gdn_fold_projection(partials + row * ProjectionSplit * 16, lane);
                }
                if (tile < Blocks) gdn_conv_verify_channel(args, 0, channel);
            }
            __syncthreads();
        }
        int ba_row = static_cast<int>(blockIdx.x) - (Blocks - 4);
        if (ba_row >= 0 && kpart == 0) {
            float value = matvec16_pipelined(args.mix.output + ba_row * Hidden, args.ba_weight, LocalHeads * 2);
            if (lane < LocalHeads * 2) args.projected_ba[ba_row * LocalHeads * 2 + lane] = BFloat16(value);
        }
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 321)) return;
    } else if constexpr (DecodeOne) {
        gdn_project_decode(args);
        if (!gdn_wait_projection(args)) return;
    } else
#endif
    {
        {
            int wave = (threadIdx.x / 64) * Blocks + blockIdx.x;
            int qkvz_waves = Blocks * (Threads / 64) - rows;
            int lane = threadIdx.x & 63;
            if (wave >= qkvz_waves) {
                int row = wave - qkvz_waves;
                float value = matvec16_pipelined(args.mix.output + row * Hidden, args.ba_weight, LocalHeads * 2);
                if (lane < LocalHeads * 2) args.projected_ba[row * LocalHeads * 2 + lane] = BFloat16(value);
            } else {
                for (int task = wave; task < rows * ProjectionTiles * ProjectionSplit; task += qkvz_waves) {
                    int row = task / (ProjectionTiles * ProjectionSplit);
                    int tile = task / ProjectionSplit % ProjectionTiles;
                    int kpart = task % ProjectionSplit;
                    float value = matvec16_pipelined<ProjectionKPart, Hidden>(args.mix.output + row * Hidden + kpart * ProjectionKPart, args.qkvz_weight + int64_t(tile * 16) * Hidden + kpart * ProjectionKPart);
                    if (lane < 16) args.mix.partials[((row * ProjectionTiles + tile) * ProjectionSplit + kpart) * 16 + lane] = value;
                }
            }
        }
        if (!gdn_sync(args.mix, 316)) return;
        for (int index = blockIdx.x * Threads + threadIdx.x; index < rows * LocalProjection; index += Blocks * Threads) {
            args.projected[index] = gdn_fold_projection(args.mix.partials, index);
        }
        if (!gdn_sync(args.mix, 310)) return;
#ifndef FLASH_QWEN4_HC
        if (requests > 0) {
            // Verify: one task per (request, channel) replays the whole chain serially so the
            // rolling window follows the draft order and every step is snapshotted into the
            // scratch, like native causal_conv1d verify (window slots hold [t-2, t-1, t]).
            constexpr int ChannelsPerBlock = LocalConv / Blocks;
            static_assert(LocalConv % Blocks == 0 && Threads % ChannelsPerBlock == 0);
            int channel = blockIdx.x * ChannelsPerBlock + threadIdx.x % ChannelsPerBlock;
            for (int request = threadIdx.x / ChannelsPerBlock; request < requests; request += Threads / ChannelsPerBlock) {
                gdn_conv_verify_channel(args, request, channel);
            }
            if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 314)) return;
        } else
#endif
        {
            for (int work = blockIdx.x * Threads + threadIdx.x; work < rows * LocalConv; work += Blocks * Threads) {
                int row = work / LocalConv;
                int channel = work % LocalConv;
                gdn_conv_decode_channel(args, row, channel, args.projected[row * LocalProjection + channel]);
            }
            if (!gdn_sync(args.mix, 311)) return;
        }
    }
    if (requests == 1) {
        gdn_recurrent_single_request(args);
    } else if (requests > 0) {
        constexpr int slices = RecurrentQuarters;
        constexpr int values_per_slice = Head / slices;
        for (int work = blockIdx.x; work < requests * LocalHeads * slices; work += Blocks) {
            int head_task = work / slices;
            int request = head_task / LocalHeads;
            int value_head = head_task % LocalHeads;
            int first_value = (work % slices) * values_per_slice;
            int key_head = value_head / ValueHeadsPerKey;
            int64_t slot = gdn_read_index(args.indices, request, args.index_bytes);
            int64_t scratch_row = gdn_read_index(args.scratch_rows, request, 4);
            if (slot < 0 || slot >= args.slot_count || scratch_row < 0 || scratch_row >= args.scratch_slots) {
                for (int step = 0; step < (int)args.steps; ++step) {
                    if (threadIdx.x < values_per_slice) {
                        int row = request * static_cast<int>(args.steps) + step;
                        args.recurrent[row * LocalCore + value_head * Head + first_value + threadIdx.x] = BFloat16(0.0f);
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
                if (threadIdx.x < 64) gdn_normalize_qk(args, row, key_head, query, key);
                __syncthreads();
                float gate_input = float(args.projected_ba[row * LocalBA + LocalHeads + value_head]) + float(args.dt_bias[value_head]);
                float decay = gdn_exp(-gdn_exp(args.a_log[value_head]) * gdn_softplus(gate_input));
                float beta = 1.0f / (1.0f + gdn_exp(-float(args.projected_ba[row * LocalBA + value_head])));
                int key_start = (threadIdx.x & 31) * 4;
                for (int value_index = first_value + threadIdx.x / 32;
                     value_index < first_value + values_per_slice; value_index += Threads / 32) {
                    int64_t offset = value_index * Head + key_start;
                    float state[4];
                    for (int element = 0; element < 4; ++element) state[element] = state_in[offset + element];
                    float value = float(args.convolved[row * LocalConv + 2 * LocalKey + value_head * Head + value_index]);
                    float result = gdn_recurrent_step(state, query + key_start, key + key_start, decay, beta, value);
                    for (int element = 0; element < 4; ++element) state_out[offset + element] = state[element];
                    if ((threadIdx.x & 31) == 0) args.recurrent[row * LocalCore + value_head * Head + value_index] = BFloat16(result);
                }
                __syncthreads();
            }
        }
    }
    // Decode updates each value row in place. Its accumulation is local
    // to a half-wave. The last tile of each batch-1 head runs norm and gate.
    if (requests == 0) {
#ifdef FLASH_QWEN4_HC
        // TP4 batch-1 decode gives each CU 12 or 13 independent state rows.
        static_assert(Blocks % LocalHeads == 0);
        constexpr int Slices = Blocks / LocalHeads;
#else
        constexpr int Slices = DecodeOne ? DecodeRecurrentSlices : RecurrentQuarters;
#endif
        constexpr int SlicesPerGroup = LocalHeads / DecodeProjectionGroups * Slices;
        int first_work = blockIdx.x;
        if constexpr (DecodeOne) {
            int local = blockIdx.x / DecodeProjectionGroups;
            int group = blockIdx.x % DecodeProjectionGroups;
            first_work = local < SlicesPerGroup ? group * SlicesPerGroup + local : Blocks;
        }
        for (int work = first_work; work < rows * LocalHeads * Slices; work += Blocks) {
            int row = work / (LocalHeads * Slices);
            int value_head = work / Slices % LocalHeads;
            int slice = work % Slices;
            int first;
            int end;
            if constexpr (Head % Slices == 0) {
                constexpr int RowsPerSlice = Head / Slices;
                first = slice * RowsPerSlice;
                end = (slice + 1) * RowsPerSlice;
            } else {
                first = slice * Head / Slices;
                end = (slice + 1) * Head / Slices;
            }
            int key_head = value_head / ValueHeadsPerKey;
            int64_t slot = args.index_bytes == 8 ? static_cast<const int64_t*>(args.indices)[row] : static_cast<const int32_t*>(args.indices)[row];
            if (slot < 0 || slot >= args.slot_count) {
#ifdef FLASH_QWEN4_HC
                if (threadIdx.x < end - first) {
                    args.recurrent[row * LocalCore + value_head * Head + first + threadIdx.x] = BFloat16(0.0f);
                }
#else
                if constexpr (DecodeOne) {
                    if (threadIdx.x < end - first) {
                        args.recurrent[value_head * Head + first + threadIdx.x] = BFloat16(0.0f);
                    }
                    if (slice == 0 && threadIdx.x < 64) {
                        gdn_gate_head(args, row, value_head, false);
                        gdn_publish_core(args);
                    }
                } else if (threadIdx.x < Head) {
                    args.recurrent[row * LocalCore + value_head * Head + threadIdx.x] = BFloat16(0.0f);
                }
#endif
                __syncthreads();
                continue;
            }
            if (threadIdx.x < 64) gdn_normalize_qk(args, row, key_head, query, key);
            __syncthreads();
            float gate_input = float(args.projected_ba[row * LocalBA + LocalHeads + value_head]) + float(args.dt_bias[value_head]);
            float decay = gdn_exp(-gdn_exp(args.a_log[value_head]) * gdn_softplus(gate_input));
            float beta = 1.0f / (1.0f + gdn_exp(-float(args.projected_ba[row * LocalBA + value_head])));
            int key_start = (threadIdx.x & 31) * 4;
            for (int value_index = first + threadIdx.x / 32; value_index < end; value_index += Threads / 32) {
                int64_t offset = slot * args.ssm_slot_stride + value_head * Head * Head + value_index * Head + key_start;
                float state[4];
                for (int element = 0; element < 4; ++element) state[element] = args.ssm_state[offset + element];
                float value = float(args.convolved[row * LocalConv + 2 * LocalKey + value_head * Head + value_index]);
                float result = gdn_recurrent_step(state, query + key_start, key + key_start, decay, beta, value);
                for (int element = 0; element < 4; ++element) args.ssm_state[offset + element] = state[element];
                if ((threadIdx.x & 31) == 0) args.recurrent[row * LocalCore + value_head * Head + value_index] = BFloat16(result);
            }
            if constexpr (DecodeOne) {
                if ((threadIdx.x & 31) == 0) __threadfence();
            }
            __syncthreads();
            if constexpr (DecodeOne) {
                // Wave 0 on the last slice can normalize this head
                // while other heads are still updating their states.
                if (threadIdx.x < 64) {
                    unsigned int arrived = 0;
                    if (threadIdx.x == 0) {
                        auto* arrivals = reinterpret_cast<unsigned int*>(args.mix.partials + DecodeHeadArrivals);
                        arrived = __scoped_atomic_fetch_add(arrivals + value_head, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                    }
                    if (__shfl(arrived, 0, 64) == Slices - 1) {
                        gdn_gate_head<true>(args, row, value_head, true);
                        gdn_publish_core(args);
                    }
                }
            }
        }
    }
#ifndef FLASH_QWEN4_HC
    if constexpr (DecodeOne) {
        // The last four blocks are available during recurrence and can
        // compute Post's gates from the pre-attention normalized residual.
        static_assert(LocalHeads * DecodeRecurrentSlices <= Blocks - Branches);
        if (args.attention_inject != nullptr) {
            inject_gate_dots(args.mix.normalized, args.attention_inject, args.inject_gates, 1, Blocks - Branches);
        }
        // Only the core producers gate the output projection. Other blocks
        // complete their own Post gate dots before leaving this kernel.
        stage_mark(1320);
        if (!gdn_wait_core(args)) return;
        stage_mark(320);
    } else
#endif
    {
        if (!gdn_sync(args.mix, 315)) return;
#ifdef FLASH_QWEN4_HC
        gdn_gate_qwen4(args);
#else
        if constexpr (VerifyFour) gdn_gate_core_verify_four(args);
        else if (requests > 0) gdn_gate_core<true>(args);
        else gdn_gate_core<false>(args);
#endif
        if (!gdn_sync(args.mix, 312)) return;
    }
#ifndef FLASH_QWEN4_HC
    constexpr int OutputTiles = Hidden / 16;
#endif
    constexpr int OutputSplit = 2;
    constexpr int OutputKHalf = LocalCore / OutputSplit;
    static_assert(OutputKHalf % PipeChunk == 0, "output K half must be a multiple of PipeChunk");
#ifdef FLASH_QWEN4_HC
    // All 80 CUs own 25 or 26 consecutive output columns. Each wave
    // pair computes the two K halves for its 16-column or partial tile.
    static_assert(Hidden / Blocks > 16 && (Hidden + Blocks - 1) / Blocks <= 32);
    __shared__ float second_half[Threads / 64 / OutputSplit][16];
    int local_wave = threadIdx.x / 64;
    int pair = local_wave / OutputSplit;
    int kpart = local_wave % OutputSplit;
    int lane = threadIdx.x & 63;
    int block = blockIdx.x;
    int first = block * Hidden / Blocks + pair * 16;
    int valid = min(16, (block + 1) * Hidden / Blocks - first);
    float value = matvec16_pipelined<OutputKHalf, LocalCore>(
        args.core + kpart * OutputKHalf,
        args.output_weight + int64_t(first) * LocalCore + kpart * OutputKHalf, valid);
    if (lane < valid && kpart == 1) second_half[pair][lane] = value;
    __syncthreads();
    if (lane < valid && kpart == 0) {
        args.output[first + lane] = BFloat16(value + second_half[pair][lane]);
    }
    // Kernel completion orders the output stores before the next launch.
    stage_mark(1318);
    stage_mark(318);
#else
    int local_wave = threadIdx.x / 64;
    int wave = blockIdx.x * 4 + local_wave;
    int lane = threadIdx.x & 63;
    if constexpr (DecodeOne) {
        // Two adjacent waves own the two FP32 halves of a tile. Keep the
        // first half in registers and pass the second through block LDS.
        static_assert(!DecodeOne || OutputTiles * OutputSplit == Blocks * (Threads / 64));
        __shared__ float second_half[Threads / 64 / OutputSplit][16];
        int tile = wave / OutputSplit;
        int kpart = wave % OutputSplit;
        float value = matvec16_pipelined<OutputKHalf, LocalCore>(args.core + kpart * OutputKHalf, args.output_weight + int64_t(tile * 16) * LocalCore + kpart * OutputKHalf);
        if (lane < 16 && kpart == 1) second_half[local_wave / OutputSplit][lane] = value;
        __syncthreads();
        if (lane < 16 && kpart == 0) {
            args.output[tile * 16 + lane] = BFloat16(value + second_half[local_wave / OutputSplit][lane]);
        }
    } else {
        // Multi-row launches publish both halves in HC-down scratch.
        static_assert(MaxRows * OutputTiles * OutputSplit * 16 <= PartialFloats, "output split-K partials overflow the scratch");
        for (int task = wave; task < rows * OutputTiles * OutputSplit; task += Blocks * 4) {
            int row = task / (OutputTiles * OutputSplit);
            int tile = task / OutputSplit % OutputTiles;
            int kpart = task % OutputSplit;
            float value = matvec16_pipelined<OutputKHalf, LocalCore>(args.core + row * LocalCore + kpart * OutputKHalf, args.output_weight + int64_t(tile * 16) * LocalCore + kpart * OutputKHalf);
            if (lane < 16) args.mix.partials[((row * OutputTiles + tile) * OutputSplit + kpart) * 16 + lane] = value;
        }
        if (!gdn_sync(args.mix, 317)) return;
        for (int index = blockIdx.x * Threads + threadIdx.x; index < rows * Hidden; index += Blocks * Threads) {
            int row = index / Hidden;
            int column = index % Hidden;
            const float* slot = args.mix.partials + (row * OutputTiles + column / 16) * 32 + column % 16;
            args.output[index] = BFloat16(slot[0] + slot[16]);
        }
    }
    if constexpr (DecodeOne) {
        // Kernel completion makes these stores visible to the next launch.
        stage_mark(1318);
        stage_mark(318);
    } else {
        if (!gdn_sync(args.mix, 313)) return;
    }
#endif
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(args.executions, 1);
        atomicAdd(args.mix.executions, 1);
    }
    return;
}

extern "C" int flash_gdn_info(int64_t* result) {
    int occupancy;
    hipError_t status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, gdn_attention<false>, Threads, 0);
    if (status != hipSuccess) return status;
#ifdef FLASH_QWEN4_HC
    result[1] = occupancy;
#else
    int verify_occupancy, decode_one_occupancy;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&verify_occupancy, gdn_attention<true>, Threads, 0);
    if (status != hipSuccess) return status;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&decode_one_occupancy, gdn_attention<false, true>, Threads, 0);
    if (status != hipSuccess) return status;
    result[1] = min(decode_one_occupancy, min(occupancy, verify_occupancy));
#endif
    result[0] = sizeof(GDNArguments);
    return hipSuccess;
}

extern "C" int flash_gdn(GDNArguments* args, void* stream) {
    if (args->mix.rows < 1 || args->mix.rows > MaxRows || args->slot_count < 1 || (args->index_bytes != 4 && args->index_bytes != 8)) return hipErrorInvalidValue;
    if (args->requests > 0 && (args->steps < 1 || args->requests * args->steps != args->mix.rows || args->scratch_slots < 1)) return hipErrorInvalidValue;
    void* arguments[] = {args};
#ifdef FLASH_QWEN4_HC
    if (args->requests != 0 || args->mix.rows != 1 || args->attention_inject != nullptr) return hipErrorInvalidValue;
    return launch_cooperative(reinterpret_cast<const void*>(gdn_attention<false>), arguments, stream);
#else
    if (args->requests == 0 && args->mix.rows == 1) {
        return launch_cooperative(reinterpret_cast<const void*>(gdn_attention<false, true>), arguments, stream);
    }
    bool verify_four = args->requests == 1 && args->steps == 4;
    const void* kernel = verify_four ? reinterpret_cast<const void*>(gdn_attention<true>)
                                     : reinterpret_cast<const void*>(gdn_attention<false>);
    return launch_cooperative(kernel, arguments, stream);
#endif
}
