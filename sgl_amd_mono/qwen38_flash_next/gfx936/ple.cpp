#include "kernel.cpp"

constexpr int NgramHeads = 16;
constexpr int NgramHeadWidth = Hidden / NgramHeads;

struct PLEArguments {
    const BFloat16* input;
    const int64_t* contexts;
    const int64_t* multipliers;
    const int64_t* vocab_sizes;
    const int64_t* offsets;
    const BFloat16* embedding_weight;
    const BFloat16* key_weight;
    const BFloat16* value_weight;
    const BFloat16* key_norm_weight;
    const BFloat16* query_norm_weight;
    const BFloat16* conv_norm_weight;
    const BFloat16* conv_weight;
    const int64_t* state_indices;
    BFloat16* conv_state;
    BFloat16* local_embedding;
    BFloat16* embedding;
    BFloat16* key;
    BFloat16* value;
    BFloat16* normalized_key;
    BFloat16* normalized_query;
    BFloat16* gated;
    BFloat16* normalized_gated;
    BFloat16* output;
    int* executions;
    SyncArguments sync;
    int64_t rows;
    int64_t vocab_start;
    int64_t vocab_end;
    int64_t eos_token;
    int64_t state_slots;
};

__device__ __forceinline__ float ple_gate(PLEArguments args, int work) {
    int lane = threadIdx.x & 63;
    float partial = 0.0f;
    for (int column = lane; column < Hidden; column += 64) {
        int offset = work * Hidden + column;
        partial += float(BFloat16(float(args.normalized_key[offset]) * float(args.normalized_query[offset])));
    }
    float gate = float(BFloat16(float(BFloat16(wave_sum(partial))) / sqrtf(float(Hidden))));
    float root = float(BFloat16(sqrtf(fmaxf(fabsf(gate), 1.0e-6f))));
    float transformed = float(BFloat16(gate > 0.0f ? root : (gate < 0.0f ? -root : 0.0f)));
    return float(BFloat16(sigmoid(transformed)));
}

__device__ __forceinline__ float conv_history(const BFloat16* history, const BFloat16* weight) {
    float convolved = float(history[0]) * float(weight[0]);
    convolved = fmaf(float(history[3]), float(weight[1]), convolved);
    return fmaf(float(history[6]), float(weight[2]), convolved);
}

__device__ __forceinline__ void finish_conv(PLEArguments args, int index, int channel,
                                            BFloat16* history, float convolved) {
    float current = float(args.normalized_gated[index]);
    convolved = fmaf(current, float(args.conv_weight[channel * 4 + 3]), convolved);
    for (int column = 0; column < 8; ++column) history[column] = history[column + 1];
    history[8] = BFloat16(current);
    float rounded = float(BFloat16(convolved));
    float activated = float(BFloat16(rounded * sigmoid(rounded)));
    float ple = float(BFloat16(float(args.gated[index]) + activated));
    args.output[index] = BFloat16(float(args.input[index]) + ple);
}

__device__ __forceinline__ bool ple_conv_single(PLEArguments args) {
    // A block owns the key normalization, gate and convolution norm
    // for one branch. Other blocks can
    // accumulate the three history taps before the current tap is ready.
    if (blockIdx.x < Branches) {
        __shared__ float activated;
        normalize(args.key, args.key_norm_weight, args.normalized_key, 1);
        __syncthreads();
        if (threadIdx.x < 64) {
            float gate = ple_gate(args, blockIdx.x);
            if (threadIdx.x == 0) activated = gate;
        }
        __syncthreads();
        for (int column = threadIdx.x; column < Hidden; column += Threads) {
            args.gated[blockIdx.x * Hidden + column] = BFloat16(activated * float(args.value[column]));
        }
        __syncthreads();
        normalize(args.gated, args.conv_norm_weight, args.normalized_gated, 1);
    }
    int channel = (int(blockIdx.x) - Branches) * Threads + threadIdx.x;
    int64_t slot = args.state_indices[0];
    BFloat16* history = nullptr;
    float convolved = 0.0f;
    if (channel >= 0 && channel < Hyper && slot != 0) {
        history = args.conv_state + (slot * Hyper + channel) * 9;
        convolved = conv_history(history, args.conv_weight + channel * 4);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 525)) return false;
    if (channel >= 0 && channel < Hyper) {
        if (slot == 0) args.output[channel] = args.input[channel];
        else finish_conv(args, channel, channel, history, convolved);
    }
    return true;
}

__device__ __forceinline__ bool ple_run(PLEArguments args) {
    stage_mark(704);
    if (args.sync.state[2]) return false;
    if (blockIdx.x == 0 && threadIdx.x < args.rows) {
        int row = threadIdx.x;
        int64_t slot = args.state_indices[row];
        if (slot < 0 || slot >= args.state_slots || (slot != 0 && row == 0 && args.rows == 2 && slot == args.state_indices[1])) atomicCAS(args.sync.state + 2, 0u, 500u);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 500)) return false;
    for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Hidden; index += Blocks * Threads) {
        int row = index / Hidden;
        int head = index % Hidden / NgramHeadWidth;
        int column = index % NgramHeadWidth;
        int64_t token0 = args.contexts[row * 3];
        int64_t token1 = args.contexts[row * 3 + 1];
        int64_t token2 = args.contexts[row * 3 + 2];
        int64_t previous2 = token0 == args.eos_token || token1 == args.eos_token ? args.eos_token : token0;
        uint64_t mixed = uint64_t(token2) * uint64_t(args.multipliers[0]) ^ uint64_t(token1) * uint64_t(args.multipliers[1]);
        if (head >= 8) mixed ^= uint64_t(previous2) * uint64_t(args.multipliers[2]);
        int64_t vocabulary = args.vocab_sizes[head];
        int64_t hashed = int64_t(mixed) % vocabulary;
        if (hashed < 0) hashed += vocabulary;
        int64_t lookup = hashed + args.offsets[head];
        args.local_embedding[index] = lookup >= args.vocab_start && lookup < args.vocab_end ? args.embedding_weight[(lookup - args.vocab_start) * NgramHeadWidth + column] : BFloat16(0.0f);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 501)) return false;
    if (!all_reduce(args.local_embedding, args.embedding, args.rows * Hidden, args.sync, 510)) return false;
    // Pipeline the weight loads while preserving the FP32 chain of each tile.
#ifdef FLASH_QWEN4_HC
    if (args.rows == 1) {
        constexpr int Waves = Threads / 64;
        constexpr int Tile = 16;
        constexpr int KeyTiles = Hyper / Tile;
        static_assert((Hyper + Hidden) == 2 * Blocks * Waves * Tile && Hyper % Tile == 0);
        int wave = threadIdx.x / 64;
        int lane = threadIdx.x & 63;
        // Each wave projects two tiles. Issue adjacent key tiles first,
        // then spread the remaining key and value tiles across the grid.
        for (int pass = 0; pass < 2; ++pass) {
            int block = blockIdx.x;
            int task = pass == 0 ? block * Waves + wave : (Waves + wave) * Blocks + block;
            bool key = task < KeyTiles;
            int column = (key ? task : task - KeyTiles) * Tile;
            const BFloat16* weight = key ? args.key_weight : args.value_weight;
            BFloat16* output = key ? args.key : args.value;
            float value = matvec16_pipelined<Hidden>(args.embedding, weight + int64_t(column) * Hidden);
            if (lane < Tile) output[column + lane] = BFloat16(value);
        }
    } else
#endif
    {
        pipelined_gemv<Hidden>(args.embedding, args.key_weight, args.key, args.rows, Hyper);
        pipelined_gemv<Hidden>(args.embedding, args.value_weight, args.value, args.rows, Hidden);
    }
    // The last four blocks normalize the independent query.
    if (args.rows == 1) {
        normalize(args.input, args.query_norm_weight, args.normalized_query, 1, Blocks - Branches);
    }
#ifdef FLASH_QWEN4_HC
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 520, args.rows == 1)) return false;
#else
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 520)) return false;
#endif
    if (args.rows == 1) {
        if (!ple_conv_single(args)) return false;
    } else {
        normalize(args.key, args.key_norm_weight, args.normalized_key, args.rows);
        normalize(args.input, args.query_norm_weight, args.normalized_query, args.rows, args.rows * Branches);
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 521)) return false;
        int wave = blockIdx.x * 4 + threadIdx.x / 64;
        int lane = threadIdx.x & 63;
        for (int work = wave; work < args.rows * Branches; work += Blocks * 4) {
            int row = work / Branches;
            float activated = ple_gate(args, work);
            for (int column = lane; column < Hidden; column += 64) args.gated[work * Hidden + column] = BFloat16(activated * float(args.value[row * Hidden + column]));
        }
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 522)) return false;
        normalize(args.gated, args.conv_norm_weight, args.normalized_gated, args.rows);
        if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 523)) return false;
        for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Hyper; index += Blocks * Threads) {
            int row = index / Hyper;
            int channel = index % Hyper;
            int64_t slot = args.state_indices[row];
            if (slot == 0) {
                args.output[index] = args.input[index];
                continue;
            }
            BFloat16* history = args.conv_state + (slot * Hyper + channel) * 9;
            finish_conv(args, index, channel, history, conv_history(history, args.conv_weight + channel * 4));
        }
    }
    return grid_sync(args.sync.state, args.sync.timeout_ticks, 524);
}

__global__ __launch_bounds__(Threads, 1) void ple_decode(PLEArguments args) {
    bool complete = ple_run(args);
#ifdef FLASH_QWEN4_HC
    if (!complete) __builtin_trap();
#endif
    if (complete && blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(args.executions, 1);
}

extern "C" int flash_ple_info(int64_t* result) {
    int occupancy;
    hipError_t status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, ple_decode, Threads, 0);
    if (status != hipSuccess) return status;
    result[0] = sizeof(PLEArguments);
    result[1] = occupancy;
    return hipSuccess;
}

extern "C" int flash_ple(PLEArguments* args, void* stream) {
    if (args->rows < 1 || args->rows > MaxRows || args->vocab_end <= args->vocab_start || args->state_slots <= 1 || args->sync.rank < 0 || args->sync.rank >= Ranks) return hipErrorInvalidValue;
    void* arguments[] = {args};
    return launch_cooperative(reinterpret_cast<const void*>(ple_decode), arguments, stream);
}
