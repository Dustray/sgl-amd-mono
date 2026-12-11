#include "kernel.cpp"

constexpr int LocalVocab = Vocab / Ranks;

struct EntryArguments {
    const void* input_ids;
    const BFloat16* weight;
    BFloat16* local;
    BFloat16* reduced;
    BFloat16* output;
    int* executions;
    SyncArguments sync;
    int64_t rows;
    int64_t index_bytes;
    int64_t vocab_start;
};

struct TailArguments {
    MixArguments mix;
    const BFloat16* weight;
    BFloat16* local;
    BFloat16* logits;
    int* executions;
    SyncArguments sync;
};

#ifdef FLASH_QWEN4_HC
__device__ __forceinline__ bool decode_entry_single(EntryArguments args) {
    constexpr int Pairs = Hidden / 2;
    int block = blockIdx.x;
    int pair = block * Pairs / Blocks + threadIdx.x;
    bool has_pair = pair < (block + 1) * Pairs / Blocks;
    int64_t token = args.index_bytes == 8 ? *static_cast<const int64_t*>(args.input_ids)
                                         : *static_cast<const int32_t*>(args.input_ids);
    if (block == 0 && threadIdx.x == 0 && (token < 0 || token >= Vocab)) {
        atomicCAS(args.sync.state + 2, 0u, 600u);
    }
    bool contributes = token >= args.vocab_start && token < args.vocab_start + LocalVocab;
    unsigned int packed = 0;
    if (has_pair) {
        if (contributes) {
            const auto* weight = reinterpret_cast<const unsigned int*>(args.weight);
            packed = weight[(token - args.vocab_start) * Pairs + pair];
        }
        reinterpret_cast<unsigned int*>(args.local)[pair] = packed;
    }
    stage_mark(600);
    advance_peer_epoch(args.sync, 48);
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 610)) return false;

    unsigned int epoch = atomicAdd(args.sync.state + 3, 0u);
    auto* local_peer = args.sync.peers[args.sync.rank];
    if (has_pair && contributes) {
        __scoped_atomic_store_n(local_peer->entry_values + pair, packed,
                                __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    __threadfence_system();
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 611, true)) return false;
    // Four lanes publish and collect the ready flags. Their low bits identify
    // the ranks with an embedding contribution for this epoch.
    if (block == 0 && threadIdx.x < Ranks) {
        int rank = threadIdx.x;
        unsigned int ready = (epoch << 1) | unsigned(contributes);
        __scoped_atomic_store_n(args.sync.peers[rank]->entry_ready + args.sync.rank, ready,
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        auto* remote_ready = local_peer->entry_ready + rank;
        int64_t begin = wall_clock64();
        unsigned int seen;
        while (((seen = __scoped_atomic_load_n(remote_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM)) >> 1) != epoch) {
            if ((seen >> 1) > epoch || wall_clock64() - begin > args.sync.timeout_ticks) {
                atomicCAS(args.sync.state + 2, 0u, 612u);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        unsigned int sources = __ballot(seen & 1u);
        if (rank == 0) __scoped_atomic_store_n(&local_peer->entry_sources, sources, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 612, true)) return false;

    // Read each pair once and expand it to all residual branches. Add peers
    // in the same FP32 order as the generic reduction, including zero shards.
    if (has_pair) {
        unsigned int sources = __scoped_atomic_load_n(&local_peer->entry_sources, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        float low = 0.0f, high = 0.0f;
#pragma unroll
        for (int peer = 0; peer < Ranks; ++peer) {
            unsigned int values = 0u;
            if (sources & (1u << peer)) {
                values = peer == args.sync.rank ? packed :
                    __scoped_atomic_load_n(args.sync.peers[peer]->entry_values + pair,
                                           __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            }
            low += __uint_as_float(values << 16);
            high += __uint_as_float(values & 0xffff0000u);
        }
        unsigned int values = BFloat16(low).data | (unsigned(BFloat16(high).data) << 16);
        reinterpret_cast<unsigned int*>(args.reduced)[pair] = values;
        for (int branch = 0; branch < Branches; ++branch) {
            reinterpret_cast<unsigned int*>(args.output)[branch * Pairs + pair] = values;
        }
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 613, true)) return false;
    if (block == 0 && threadIdx.x < Ranks) {
        __scoped_atomic_store_n(&args.sync.peers[threadIdx.x]->consumed[args.sync.rank], epoch,
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    if (!peer_wait(args.sync, true, epoch, 614)) return false;
    stage_mark(620);
    return true;
}
#endif

__device__ __forceinline__ bool decode_entry_body(EntryArguments args) {
    stage_mark(705);
    if (args.sync.state[2]) return false;
#ifdef FLASH_QWEN4_HC
    if (args.rows == 1) return decode_entry_single(args);
#endif
    for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Hidden; index += Blocks * Threads) {
        int row = index / Hidden;
        int column = index % Hidden;
        int64_t token = args.index_bytes == 8 ? static_cast<const int64_t*>(args.input_ids)[row] : static_cast<const int32_t*>(args.input_ids)[row];
        if (token < 0 || token >= Vocab) atomicCAS(args.sync.state + 2, 0u, 600u);
        args.local[index] = token >= args.vocab_start && token < args.vocab_start + LocalVocab ? args.weight[(token - args.vocab_start) * Hidden + column] : BFloat16(0.0f);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 600)) return false;
    if (!all_reduce(args.local, args.reduced, args.rows * Hidden, args.sync, 610)) return false;
    for (int index = blockIdx.x * Threads + threadIdx.x; index < args.rows * Hyper; index += Blocks * Threads) args.output[index] = args.reduced[index / Hyper * Hidden + index % Hidden];
    return grid_sync(args.sync.state, args.sync.timeout_ticks, 620);
}

__global__ __launch_bounds__(Threads, 1) void decode_entry(EntryArguments args) {
    bool complete = decode_entry_body(args);
#ifdef FLASH_QWEN4_HC
    if (!complete) __builtin_trap();
#endif
    if (complete && blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(args.executions, 1);
}

__device__ __forceinline__ bool gather_logits(TailArguments args, int offset, int width) {
    advance_peer_epoch(args.sync, 48);
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 630)) return false;
    unsigned int epoch = atomicAdd(args.sync.state + 3, 0u);
    for (int index = blockIdx.x * Threads + threadIdx.x; index < args.mix.rows * width; index += Blocks * Threads) {
        unsigned int bits = reinterpret_cast<const unsigned short*>(args.local)[index / width * LocalVocab + offset + index % width];
        __scoped_atomic_store_n(&args.sync.peers[args.sync.rank]->values[index * 2], (epoch << 8) | (bits & 255u), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&args.sync.peers[args.sync.rank]->values[index * 2 + 1], (epoch << 8) | (bits >> 8), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    __threadfence_system();
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 631)) return false;
    for (int index = blockIdx.x * Threads + threadIdx.x; index < args.mix.rows * Ranks * width; index += Blocks * Threads) {
        int row = index / (Ranks * width);
        int peer = index / width % Ranks;
        int column = index % width;
        int mailbox = (row * width + column) * 2;
        int64_t begin = wall_clock64();
        unsigned int low = __scoped_atomic_load_n(&args.sync.peers[peer]->values[mailbox], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        unsigned int high = __scoped_atomic_load_n(&args.sync.peers[peer]->values[mailbox + 1], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while ((low >> 8) != epoch || (high >> 8) != epoch) {
            if ((low >> 8) > epoch || (high >> 8) > epoch || wall_clock64() - begin > args.sync.timeout_ticks) {
                atomicCAS(args.sync.state + 2, 0u, 632u);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
            __builtin_amdgcn_buffer_wbinvl1_vol();
            __builtin_amdgcn_s_dcache_inv_vol();
            low = __scoped_atomic_load_n(&args.sync.peers[peer]->values[mailbox], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            high = __scoped_atomic_load_n(&args.sync.peers[peer]->values[mailbox + 1], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        reinterpret_cast<unsigned short*>(args.logits)[row * Vocab + peer * LocalVocab + offset + column] = (low & 255u) | ((high & 255u) << 8);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 633)) return false;
    if (blockIdx.x == 0 && threadIdx.x < Ranks) __scoped_atomic_store_n(&args.sync.peers[threadIdx.x]->consumed[args.sync.rank], epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    return peer_wait(args.sync, true, epoch, 634);
}

__device__ __forceinline__ bool decode_tail_single_body(TailArguments args) {
#ifdef FLASH_QWEN4_HC
    constexpr int Columns = LocalVocab / Blocks;
    constexpr int Waves = Threads / 64;
    constexpr int WaveColumns = Columns / Waves;
    constexpr int PairsPerPeer = Threads / Ranks;
    static_assert(Blocks * Columns == LocalVocab && Waves * WaveColumns == Columns);
    static_assert(WaveColumns % 2 == 0 && PairsPerPeer * Ranks == Threads);
    constexpr int GatherThreads = Ranks * PairsPerPeer;
#else
    constexpr int ColumnsPerBlock = 4 * 16;
    constexpr int PackedStride = Blocks * ColumnsPerBlock / 2;
    constexpr int ReadyOffset = MaxRows * Hyper * 2 - Blocks;
    static_assert(LocalVocab % 16 == 0 && LocalVocab * 2 <= ReadyOffset);
    constexpr int GatherThreads = Ranks * ColumnsPerBlock / 2;
#endif
    static_assert(Threads >= GatherThreads);

    stage_mark(706);
    // The mix uses rank-local data and its grid barrier also orders the
    // collective epoch before any block publishes logits.
    advance_peer_epoch(args.sync, 48);
    args.mix.rows = 1;
    if (!run_mix(args.mix, 640)) return false;
    unsigned int epoch = atomicAdd(args.sync.state + 3, 0u);
#ifdef FLASH_QWEN4_HC
    unsigned int tag = epoch << 8;
    auto* local_peer = args.sync.peers[args.sync.rank];
    int lane = threadIdx.x & 63;
    // Every wave projects 194 columns, including its final two-column tile.
    int first = blockIdx.x * Columns;
    int wave_first = first + threadIdx.x / 64 * WaveColumns;
    int wave_end = wave_first + WaveColumns;
    auto* ready = local_peer->tail_ready;
    for (int column = wave_first; column < wave_end; column += 16) {
        int valid = min(wave_end - column, 16);
        float value = matvec16_pipelined<Hidden>(args.mix.output,
                                                 args.weight + int64_t(column) * Hidden, valid);
        if (lane < valid) {
#else
    // The legacy path can write these slots. A tag retains its 24-bit
    // epoch in the same position as the legacy mailbox words.
    unsigned int tag = epoch << 8;
    auto* mailbox = args.sync.peers[args.sync.rank]->values;
    int lane = threadIdx.x & 63;
    int first = blockIdx.x * ColumnsPerBlock;
    for (int column = first + (threadIdx.x / 64) * 16;
         column < LocalVocab; column += Blocks * ColumnsPerBlock) {
        float value = matvec16_pipelined<Hidden>(args.mix.output,
                                                 args.weight + int64_t(column) * Hidden, 16);
        if (lane < 16) {
#endif
            int index = column + lane;
            BFloat16 logit(value);
            args.local[index] = logit;
#ifdef FLASH_QWEN4_HC
            unsigned int adjacent = __shfl_xor(static_cast<unsigned int>(logit.data), 1);
            if ((lane & 1) == 0) {
                unsigned int pair = logit.data | (adjacent << 16);
                __scoped_atomic_store_n(&local_peer->tail_logits[index / 2], pair,
                                        __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            }
#else
            // The following collective can poll before this rank has
            // published its next epoch. Leave valid old tags to poll.
            __scoped_atomic_store_n(&mailbox[index * 2], tag | (logit.data & 255u),
                                    __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(&mailbox[index * 2 + 1], tag | (logit.data >> 8),
                                    __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
#endif
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
#ifdef FLASH_QWEN4_HC
        __scoped_atomic_store_n(&ready[blockIdx.x], tag,
#else
        __scoped_atomic_store_n(&mailbox[ReadyOffset + blockIdx.x], tag,
#endif
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    stage_mark(645);

    // A block waits only for its own columns on each peer, after
    // publishing those columns locally. Other blocks can keep projecting.
    if (threadIdx.x < Ranks) {
#ifdef FLASH_QWEN4_HC
        auto* remote_ready = &args.sync.peers[threadIdx.x]->tail_ready[blockIdx.x];
#else
        auto* ready = &args.sync.peers[threadIdx.x]->values[ReadyOffset + blockIdx.x];
#endif
        int64_t begin = wall_clock64();
        unsigned int seen;
#ifdef FLASH_QWEN4_HC
        while ((seen = __scoped_atomic_load_n(remote_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM)) != tag) {
#else
        while ((seen = __scoped_atomic_load_n(ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM)) != tag) {
#endif
            if ((seen >> 8) > epoch || wall_clock64() - begin > args.sync.timeout_ticks) {
                atomicCAS(args.sync.state + 2, 0u, 632u);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    stage_mark(647);
    if (threadIdx.x < GatherThreads) {
#ifdef FLASH_QWEN4_HC
        int peer = threadIdx.x / PairsPerPeer;
        int pair = first / 2 + threadIdx.x % PairsPerPeer;
        auto* logits = reinterpret_cast<unsigned int*>(args.logits) + peer * (LocalVocab / 2);
        auto* remote = args.sync.peers[peer]->tail_logits;
        for (; pair < (first + Columns) / 2; pair += PairsPerPeer) {
            logits[pair] = __scoped_atomic_load_n(&remote[pair], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        }
#else
        int peer = threadIdx.x / (ColumnsPerBlock / 2);
        int pair = first / 2 + threadIdx.x % (ColumnsPerBlock / 2);
        auto* logits = reinterpret_cast<unsigned int*>(args.logits) + peer * (LocalVocab / 2);
        auto* remote = args.sync.peers[peer]->values;
        for (; pair < LocalVocab / 2; pair += PackedStride) {
            unsigned int packed = 0;
#pragma unroll
            for (int byte = 0; byte < 4; ++byte) {
                unsigned int word = __scoped_atomic_load_n(&remote[pair * 4 + byte],
                                                          __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                packed |= (word & 255u) << (byte * 8);
            }
            logits[pair] = packed;
        }
#endif
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 646)) return false;
    if (blockIdx.x == 0 && threadIdx.x < Ranks) {
        __scoped_atomic_store_n(&args.sync.peers[threadIdx.x]->consumed[args.sync.rank], epoch,
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    return peer_wait(args.sync, true, epoch, 634);
}

__global__ __launch_bounds__(Threads, 1) void decode_tail_single(TailArguments args) {
    bool complete = decode_tail_single_body(args);
#ifdef FLASH_QWEN4_HC
    if (!complete) __builtin_trap();
#endif
    if (complete && blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(args.executions, 1);
        atomicAdd(args.mix.executions, 1);
    }
}

template <bool PairedRows = false>
__device__ __forceinline__ void decode_tail_body(TailArguments args) {
    stage_mark(706);
    if (!run_mix(args.mix, 640)) return;
    // Pipelined drop-in (same tile -> wave mapping, bit-identical): the lm head walks K = 2560 as
    // 160 dependent Short4 loads per tile with matvec16, and even at 70% CU utilization that is
    // latency, not bandwidth (1940 tiles at b1).
    if constexpr (PairedRows) {
        constexpr int Tiles = LocalVocab / 16;
        static_assert(LocalVocab % 16 == 0);
        int wave = blockIdx.x * 4 + threadIdx.x / 64;
        int lane = threadIdx.x & 63;
        for (int task = wave; task < args.mix.rows / 2 * Tiles; task += Blocks * 4) {
            int row = 2 * (task / Tiles);
            int column = task % Tiles * 16;
            // Both rows consume the same weight tile. Each keeps its
            // own accumulator and original BF16 rounding.
            float value = matvec16_pipelined<Hidden, Hidden, PipeDepth, 2>(
                args.mix.output + row * Hidden, args.weight + int64_t(column) * Hidden);
            if (lane < 32) args.local[(row + lane / 16) * LocalVocab + column + lane % 16] = BFloat16(value);
        }
    } else {
        pipelined_gemv<Hidden>(args.mix.output, args.weight, args.local, args.mix.rows, LocalVocab);
    }
    if (!grid_sync(args.sync.state, args.sync.timeout_ticks, 644)) return;
    // The mailbox holds MaxRows * Hyper tagged BF16 values in one epoch.
    int band = PairedRows ? MaxRows * Hyper / args.mix.rows : Hyper;
    for (int offset = 0; offset < LocalVocab; offset += band) {
        if (!gather_logits(args, offset, min(band, LocalVocab - offset))) return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(args.executions, 1);
        atomicAdd(args.mix.executions, 1);
    }
    return;
}

__global__ __launch_bounds__(Threads, 1) void decode_tail(TailArguments args) {
    decode_tail_body(args);
    return;
}

__global__ __launch_bounds__(Threads, 1) void decode_tail_verify(TailArguments args) {
    decode_tail_body<true>(args);
    return;
}

extern "C" int flash_io_info(int64_t* result) {
    int entry_occupancy, tail_occupancy, single_occupancy, verify_occupancy;
    hipError_t status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&entry_occupancy, decode_entry, Threads, 0);
    if (status != hipSuccess) return status;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&tail_occupancy, decode_tail, Threads, 0);
    if (status != hipSuccess) return status;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&single_occupancy, decode_tail_single, Threads, 0);
    if (status != hipSuccess) return status;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&verify_occupancy, decode_tail_verify, Threads, 0);
    if (status != hipSuccess) return status;
    result[0] = sizeof(EntryArguments);
    result[1] = sizeof(TailArguments);
    result[2] = entry_occupancy;
    result[3] = min(min(tail_occupancy, single_occupancy), verify_occupancy);
    return hipSuccess;
}

extern "C" int flash_entry(EntryArguments* args, void* stream) {
    if (args->rows < 1 || args->rows > MaxRows || (args->index_bytes != 4 && args->index_bytes != 8) || args->sync.rank < 0 || args->sync.rank >= Ranks || args->vocab_start != args->sync.rank * LocalVocab) return hipErrorInvalidValue;
    void* arguments[] = {args};
    return launch_cooperative(reinterpret_cast<const void*>(decode_entry), arguments, stream);
}

extern "C" int flash_tail(TailArguments* args, void* stream) {
    if (args->mix.rows < 1 || args->mix.rows > MaxRows || args->sync.rank < 0 || args->sync.rank >= Ranks) return hipErrorInvalidValue;
    void* arguments[] = {args};
    const void* kernel = reinterpret_cast<const void*>(decode_tail);
    if (args->mix.rows == 1) kernel = reinterpret_cast<const void*>(decode_tail_single);
    if (args->mix.rows == 4 || args->mix.rows == 8) kernel = reinterpret_cast<const void*>(decode_tail_verify);
    return launch_cooperative(kernel, arguments, stream);
}
