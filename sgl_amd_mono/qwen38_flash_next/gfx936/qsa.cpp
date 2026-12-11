#include "kernel.cpp"

constexpr int QSADim = 256;
#ifdef FLASH_QWEN4_HC
constexpr int QSAHeads = 4;
#else
constexpr int QSAHeads = 3;
#endif
constexpr int QGWidth = 2 * QSAHeads * QSADim;
constexpr int QKVWidth = QGWidth + 2 * QSADim;
constexpr int QKHeads = QSAHeads + 1;
constexpr int IndexDim = 128;
constexpr int IndexHeads = 4;
// The index top-k ran as one 1024-wide bitonic sort, which pinned the kernel to 4096 context.
// Long contexts sort chunks of QSABlocks groups in one block each and merge the per-chunk
// best-of-QSATopK lists pairwise (see qsa_attention).
constexpr int QSABlocks = 1024;       // 4-token groups per chunk (context covered per sort block)
constexpr int QSAChunkLists = 64;     // max chunks per row (power of two) -> context cap 262144
constexpr int QSATopK = 512;          // blocks kept by the index top-k
constexpr int QSABudget = 2051;       // QSATopK * 4 + 3 partial tokens
static_assert(QSABlocks == 2 * QSATopK, "pairwise merge packs two top-k lists into one sort block");

struct QSAArguments {
    MixArguments mix;
    const BFloat16* qkv_weight;
    const BFloat16* q_norm;
    const BFloat16* k_norm;
    const BFloat16* output_weight;
    const BFloat16* index_weight;
    const BFloat16* index_q_norm;
    const BFloat16* index_k_norm;
    const float* rotary_cache;
    const int64_t* positions;
    const int32_t* sequence_lengths;
    const int64_t* requests;
    const int64_t* locations;
    const int32_t* request_tokens;
    BFloat16* key_cache;
    BFloat16* value_cache;
    BFloat16* index_ring;
    int64_t* ring_positions;
    BFloat16* compressed_keys;
    BFloat16* projected;
    BFloat16* index_projected;
    BFloat16* queries;
    BFloat16* index_queries;
    float* index_scores;
    int32_t* selected;
    float* chunk_scores;
    int32_t* chunk_indices;
    float* merge_scores;
    int32_t* merge_indices;
    float* attention_scores;
    BFloat16* core;
    BFloat16* output;
    int32_t* executions;
    int64_t request_stride;
    int64_t request_count;
    int64_t cache_slots;
    int64_t ring_slots;
    int64_t rotary_rows;
    int64_t position_axes;
    int64_t position_axis_stride;
    int64_t key_page_stride;
    int64_t key_token_stride;
    int64_t key_dim_stride;
    int64_t value_page_stride;
    int64_t value_token_stride;
    int64_t value_dim_stride;
    int64_t qsa_lists;
    int64_t context_limit;
    // Fused MTP verify: request rows repeat (DRAFT_TOKENS rows per request), so the
    // decode-side "no duplicate request rows" check must not fire; locations still must
    // be unique.
    int64_t verify_requests;
    // softmax+attn split-K scratch (appended so the earlier layout is a prefix): per
    // (row, head, split) fp32 partial accumulators / normalizers / block maxima, and one arrival
    // counter per (row, head). Single-row column tiling reuses the unused
    // rows of the scalar scratch and counters for separate column tiles.
    float* partial_values;
    float* partial_normalizers;
    float* partial_maxima;
    uint32_t* split_counters;
    const BFloat16* attention_inject;
    float* inject_gates;
};

// softmax+attn split: tokens per wave task. Keep this at native's Triton BLOCK_N (64 for decode on
// gfx936, see _get_best_config / _launch_sparse_gqa_chunk_prefill) so the combine replays native's
// block chain; 2051 tokens -> 33 splits per (row, head).
constexpr int QSASplit = 64;
constexpr int QSAStage = 8;     // value loads in flight per lane (register pressure, see qsa_attention)
constexpr int QSASplits = (QSABudget + QSASplit - 1) / QSASplit;
constexpr int QSAMaxFourTileSplits = 16;
static_assert(QSAHeads * 4 * QSAMaxFourTileSplits <= Blocks * 4);
constexpr int HeadScoreRows = 4;
constexpr int HeadScoreGroups = HeadScoreRows * QSAHeads;
constexpr int DecodeCoreReady = HeadScoreGroups + 4 + IndexHeads;
static_assert(2 * HeadScoreGroups <= MaxRows * QSAHeads);
static_assert(QSAHeads * 4 <= HeadScoreGroups && DecodeCoreReady < MaxRows * QSAHeads - 1);

__device__ __forceinline__ float qsa_round(float value) { return float(BFloat16(value)); }

__device__ __forceinline__ float qsa_sum(float value, float* shared) {
    value = wave_sum(value);
    if ((threadIdx.x & 63) == 0) shared[threadIdx.x / 64] = value;
    __syncthreads();
    float total = shared[0] + shared[1] + shared[2] + shared[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ int64_t qsa_position(QSAArguments args, int row, int pair) {
    int axis = 0;
    if (args.position_axes == 3) {
        if (pair % 3 == 1 && pair < 33) axis = 1;
        if (pair % 3 == 2 && pair < 30) axis = 2;
    }
    return args.positions[axis * args.position_axis_stride + row];
}

__device__ __forceinline__ float qsa_rotary(QSAArguments args, float* normalized, int column, int64_t position) {
    if (column >= 64) return normalized[column];
    int pair = column % 32;
    float cosine = qsa_round(args.rotary_cache[position * 64 + pair]);
    float sine = qsa_round(args.rotary_cache[position * 64 + 32 + pair]);
    float first = qsa_round(normalized[column] * cosine);
    float second = qsa_round(normalized[column < 32 ? column + 32 : column - 32] * sine);
    return qsa_round(column < 32 ? first - second : first + second);
}

__device__ __forceinline__ int64_t qsa_cache_offset(int64_t slot, int column, int64_t page_stride, int64_t token_stride, int64_t dim_stride) {
    return slot / 64 * page_stride + slot % 64 * token_stride + column * dim_stride;
}

__device__ __forceinline__ void qsa_head_scores(const QSAArguments& args, int row_head,
                                                int wave, int waves, int lane, int count = QSABudget) {
    int row = row_head / QSAHeads;
    const BFloat16* query = args.queries + row_head * QSADim;
    const int32_t* tokens = args.request_tokens + args.requests[row] * args.request_stride;
    float scaled[QSADim / 64];
#pragma unroll
    for (int i = 0; i < QSADim / 64; ++i) {
        scaled[i] = qsa_round(float(query[lane + i * 64]) * 0.0625f * 1.4426950408f);
    }
    for (int token = wave; token < count; token += waves) {
        int selected = args.selected[row * QSABudget + token];
        float score = -INFINITY;
        if (selected >= 0) {
            int slot = tokens[selected];
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < QSADim / 64; ++i) {
                int column = lane + i * 64;
                partial += scaled[i] * float(args.key_cache[qsa_cache_offset(
                    slot, column, args.key_page_stride, args.key_token_stride, args.key_dim_stride)]);
            }
            score = wave_sum(partial);
        }
        if (lane == 0) args.attention_scores[row_head * QSABudget + token] = score;
    }
}

__device__ __forceinline__ bool qsa_head_scores_ready(const QSAArguments& args, int row_head,
                                                      unsigned int blocks) {
    // The latter half of the reset counters is idle for four verify rows.
    uint32_t* ready = args.split_counters + HeadScoreGroups + row_head;
    __shared__ bool success;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __scoped_atomic_fetch_add(ready, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        int64_t begin = wall_clock64();
        success = true;
        while (__scoped_atomic_load_n(ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < blocks) {
            if (wall_clock64() - begin > args.mix.timeout_ticks) {
                atomicCAS(args.mix.synchronization + 2, 0u, 415u);
                success = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    return success;
}

// Preserve native's 64-token split and its prefix maxima, BF16 probabilities
// and ordered FP32 accumulation. Column tiles repeat the scalar softmax
// work and own disjoint value columns and arrival counters.
template <int ColumnTiles, bool SignalCoreReady = true>
__device__ __forceinline__ void qsa_tiled_softmax(const QSAArguments& args, int lane, int count) {
    constexpr int ColumnsPerTile = QSADim / ColumnTiles;
    constexpr int ValuesPerLane = ColumnsPerTile / 64;
    using PartialValues = float __attribute__((ext_vector_type(ValuesPerLane)));
    static_assert(ColumnTiles == 2 || ColumnTiles == 4);
    static_assert(ColumnTiles <= MaxRows, "batch-1 column tiles use the other rows' scalar scratch");
    constexpr int TasksPerSplit = QSAHeads * ColumnTiles;
    int splits = (count + QSASplit - 1) / QSASplit;
    int task = (threadIdx.x / 64) * Blocks + blockIdx.x;
    if (task >= splits * TasksPerSplit) return;
    int head = task / ColumnTiles % QSAHeads;
    int split = task / TasksPerSplit;
    int tile = task % ColumnTiles;
    int column = tile * ColumnsPerTile + lane * ValuesPerLane;
    int start = split * QSASplit;
    int valid = min(QSASplit, count - start);
    const float* scores = args.attention_scores + head * QSABudget;
    const int32_t* tokens = args.request_tokens + args.requests[0] * args.request_stride;
    int slot = lane < valid ? tokens[args.selected[start + lane]] : 0;
    float maximum = -INFINITY;
    for (int index = lane; index < start + valid; index += 64) maximum = fmaxf(maximum, scores[index]);
    for (int offset = 32; offset > 0; offset /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    float probability = lane < valid ? exp2f(scores[start + lane] - maximum) : 0.0f;
    const float rounded_probability = qsa_round(probability);
    PartialValues accumulator{};
    // Stage eight value loads at a time. Keep the outer loop rolled to avoid
    // register spills after hoisting probability rounding. FMA order is unchanged.
#pragma clang loop unroll(disable)
    for (int base = 0; base < QSASplit; base += QSAStage) {
        uint32_t raw[QSAStage];
#pragma unroll
        for (int token = 0; token < QSAStage; ++token) {
            int token_slot = __shfl(slot, base + token, 64);
            uint32_t bits = 0;
            if (base + token < valid) {
                const BFloat16* first = args.value_cache + qsa_cache_offset(token_slot, column, args.value_page_stride, args.value_token_stride, args.value_dim_stride);
                bits = first[0].data;
                if constexpr (ValuesPerLane == 2) bits |= uint32_t(first[args.value_dim_stride].data) << 16;
            }
            raw[token] = bits;
        }
#pragma unroll
        for (int token = 0; token < QSAStage; ++token) {
            float values[2] = {__uint_as_float(raw[token] << 16), __uint_as_float(raw[token] & 0xffff0000u)};
            float token_probability = __shfl(rounded_probability, base + token, 64);
#pragma unroll
            for (int part = 0; part < ValuesPerLane; ++part) accumulator[part] = fmaf(token_probability, values[part], accumulator[part]);
        }
    }
    int64_t lists = head;
    int64_t partial = lists * QSASplits + split;
    int64_t scratch_list = lists * ColumnTiles + tile;
    int64_t scalar_partial = scratch_list * QSASplits + split;
    float total = wave_sum(probability);
    *reinterpret_cast<PartialValues*>(args.partial_values + partial * QSADim + column) = accumulator;
    if (lane == 0) {
        args.partial_normalizers[scalar_partial] = total;
        args.partial_maxima[scalar_partial] = maximum;
    }
    __threadfence();
    unsigned int arrived = 0;
    if (lane == 0) arrived = atomicAdd(args.split_counters + scratch_list, 1u);
    arrived = __shfl(arrived, 0, 64);
    if (arrived != unsigned(splits - 1)) return;
    __threadfence();
    // Last arrival: replay native's rescaling chain over the splits in order. Non-temporal
    // loads bypass this CU's L1, which may hold nothing of these lines but must not serve a
    // stale one. The first alpha is exp2(-inf - maximum) = 0, as in native's prologue.
    PartialValues sum{};
    float normalizer = 0.0f;
    float previous = -INFINITY;
    for (int index = 0; index < splits; ++index) {
        int64_t offset = lists * QSASplits + index;
        int64_t scalar_offset = scratch_list * QSASplits + index;
        float next = __builtin_nontemporal_load(args.partial_maxima + scalar_offset);
        float alpha = exp2f(previous - next);
        sum = sum * alpha + __builtin_nontemporal_load(reinterpret_cast<const PartialValues*>(args.partial_values + offset * QSADim + column));
        normalizer = normalizer * alpha + __builtin_nontemporal_load(args.partial_normalizers + scalar_offset);
        previous = next;
    }
#pragma unroll
    for (int part = 0; part < ValuesPerLane; ++part) {
        float attention = qsa_round(sum[part] / normalizer);
        float gate = float(args.projected[head * 512 + QSADim + column + part]);
        args.core[lists * QSADim + column + part] = BFloat16(attention * sigmoid(gate));
    }
    if constexpr (SignalCoreReady) {
        __threadfence();
        __builtin_amdgcn_wave_barrier();
        if (lane == 0) {
            __scoped_atomic_fetch_add(args.split_counters + DecodeCoreReady, 1u,
                                      __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        }
    }
}

__device__ __forceinline__ bool qsa_wait_decode_core(const QSAArguments& args, unsigned int tiles) {
    __shared__ bool ready;
    stage_mark(1412);
    if (threadIdx.x == 0) {
        const uint32_t* count = args.split_counters + DecodeCoreReady;
        int64_t start = wall_clock64();
        ready = true;
        while (__scoped_atomic_load_n(count, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < tiles) {
            if (atomicAdd(args.mix.synchronization + 2, 0u) || wall_clock64() - start > args.mix.timeout_ticks) {
                atomicCAS(args.mix.synchronization + 2, 0u, 412u);
                ready = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    if (ready) stage_mark(412);
    return ready;
}

// Two independent 32-lane groups in each wave each score one compressed key
// against four draft rows. Keep those rows' queries in registers across keys.
__device__ __forceinline__ Float4 qsa_load_index_key(const QSAArguments& args, const int32_t* request,
                                                     int group, int lane) {
    const BFloat16* key = args.compressed_keys + int64_t(request[group * 4] / 4) * IndexDim;
    return Float4{float(key[lane]), float(key[lane + 32]), float(key[lane + 64]), float(key[lane + 96])};
}

template <bool Prefetch = false>
__device__ __forceinline__ void qsa_verify_index_scores(
    const QSAArguments& args, int wave, int lane, int requests, int score_width, int64_t score_stride) {
    constexpr int DraftRows = 4;
    constexpr int GroupLanes = 32;
    const int waves_per_request = Blocks * 4 / requests;
    const int base = wave / waves_per_request * DraftRows;
    const int group_lane = lane % GroupLanes;
    const int first_group = (wave % waves_per_request) * 2 + lane / GroupLanes;
    int groups[DraftRows];
    float query[DraftRows][IndexHeads][4];
#pragma unroll
    for (int row = 0; row < DraftRows; ++row) {
        groups[row] = args.sequence_lengths[base + row] / 4;
#pragma unroll
        for (int head = 0; head < IndexHeads; ++head) {
            const BFloat16* data = args.index_queries + ((base + row) * IndexHeads + head) * IndexDim;
#pragma unroll
            for (int col = 0; col < 4; ++col) query[row][head][col] = float(data[group_lane + col * GroupLanes]);
        }
    }
    const int max_groups = max(max(groups[0], groups[1]), max(groups[2], groups[3]));
    const int32_t* request = args.request_tokens + args.requests[base] * args.request_stride;
    const int group_step = waves_per_request * 2;
    Float4 current{};
    if constexpr (Prefetch) {
        if (first_group < max_groups) current = qsa_load_index_key(args, request, first_group, group_lane);
    }
#pragma clang loop unroll(disable)
    for (int group = first_group; group < (Prefetch ? max_groups : score_width); group += group_step) {
        if (group >= max_groups) {
            if (group_lane == 0) {
#pragma unroll
                for (int row = 0; row < DraftRows; ++row)
                    args.index_scores[(base + row) * score_stride + group] = -INFINITY;
            }
            continue;
        }
        Float4 ck;
        if constexpr (Prefetch) {
            ck = current;
            if (group + group_step < max_groups) {
                current = qsa_load_index_key(args, request, group + group_step, group_lane);
            }
        } else {
            ck = qsa_load_index_key(args, request, group, group_lane);
        }
#pragma unroll
        for (int row = 0; row < DraftRows; ++row) {
            float score = -INFINITY;
            if (group < groups[row]) {
                score = 0.0f;
#pragma unroll
                for (int head = 0; head < IndexHeads; ++head) {
                    // Form the original lane's two products before pairing it
                    // with lane+32, the first step of the 64-lane reduction.
                    float partial = 0.0f;
                    partial += query[row][head][0] * ck[0];
                    partial += query[row][head][2] * ck[2];
                    float upper = 0.0f;
                    upper += query[row][head][1] * ck[1];
                    upper += query[row][head][3] * ck[3];
                    partial += upper;
#pragma unroll
                    for (int offset = GroupLanes / 2; offset > 0; offset /= 2)
                        partial += __shfl_down(partial, offset, GroupLanes);
                    score += fmaxf(partial, 0.0f);
                }
            }
            if (group_lane == 0) args.index_scores[(base + row) * score_stride + group] = score;
        }
    }
    if constexpr (Prefetch) {
        // Fill the unused tail with contiguous stores after the key loop.
        int padding = score_width - max_groups;
        for (int index = blockIdx.x * Threads + threadIdx.x; index < DraftRows * padding;
             index += Blocks * Threads) {
            int row = index / padding;
            int group = max_groups + index % padding;
            args.index_scores[row * score_stride + group] = -INFINITY;
        }
    }
}

// Bitonic exchanges within a 64-entry group fit in one wave. Each lane
// makes the same upper-versus-lower comparison as the LDS exchange.
template <bool InitialSort, int Entries = QSABlocks>
__device__ __forceinline__ void qsa_sort_wave_groups(float* scores, int* indices, int merge_width) {
    constexpr int WaveEntries = 64;
    static_assert(Threads % WaveEntries == 0 && Entries % Threads == 0);
    int widths_begin = InitialSort ? 2 : merge_width;
    int widths_end = InitialSort ? WaveEntries : merge_width;
    for (int column = threadIdx.x; column < Entries; column += Threads) {
        float score = scores[column];
        int index = indices[column];
        for (int width = widths_begin; width <= widths_end; width *= 2) {
            bool descending = (column & width) == 0;
            for (int distance = InitialSort ? width / 2 : WaveEntries / 2; distance > 0; distance /= 2) {
                float peer_score = __shfl_xor(score, distance, WaveEntries);
                int peer_index = __shfl_xor(index, distance, WaveEntries);
                bool upper = (column & distance) != 0;
                float upper_score = upper ? score : peer_score;
                float lower_score = upper ? peer_score : score;
                int upper_index = upper ? index : peer_index;
                int lower_index = upper ? peer_index : index;
                bool greater = upper_score > lower_score || (upper_score == lower_score && upper_index < lower_index);
                if (greater == descending) {
                    score = peer_score;
                    index = peer_index;
                }
            }
        }
        scores[column] = score;
        indices[column] = index;
    }
    __syncthreads();
}

template <int Entries>
__device__ __forceinline__ void qsa_sort_chunk(float* sort_scores, int* sort_indices, bool packed_sorts) {
    if (packed_sorts) qsa_sort_wave_groups<true, Entries>(sort_scores, sort_indices, 0);
    int first_width = packed_sorts ? 128 : 2;
    int first_wave_distance = packed_sorts ? 64 : 1;
    for (int width = first_width; width <= Entries; width *= 2) {
        for (int distance = width / 2; distance >= first_wave_distance; distance /= 2) {
            for (int column = threadIdx.x; column < Entries; column += Threads) {
                int partner = column ^ distance;
                if (partner > column) {
                    bool descending = (column & width) == 0;
                    bool greater = sort_scores[partner] > sort_scores[column] || (sort_scores[partner] == sort_scores[column] && sort_indices[partner] < sort_indices[column]);
                    if (greater == descending) {
                        float score = sort_scores[column]; sort_scores[column] = sort_scores[partner]; sort_scores[partner] = score;
                        int index = sort_indices[column]; sort_indices[column] = sort_indices[partner]; sort_indices[partner] = index;
                    }
                }
            }
            __syncthreads();
        }
        if (packed_sorts) qsa_sort_wave_groups<false, Entries>(sort_scores, sort_indices, width);
    }
}

__device__ __forceinline__ void qsa_merge_topk(
    float* sort_scores, int* sort_indices,
    const float* left_scores, const int32_t* left_indices,
    const float* right_scores, const int32_t* right_indices) {
    // The first bitonic exchange puts all top-k candidates in the first half.
    // Later exchanges stay within each half, so only merge the retained half.
    for (int column = threadIdx.x; column < QSATopK; column += Threads) {
        int reverse = QSATopK - 1 - column;
        float left_score = left_scores[column];
        float right_score = right_scores[reverse];
        int left_index = left_indices[column];
        int right_index = right_indices[reverse];
        bool right_first = right_score > left_score || (right_score == left_score && right_index < left_index);
        sort_scores[column] = right_first ? right_score : left_score;
        sort_indices[column] = right_first ? right_index : left_index;
    }
    __syncthreads();
    for (int distance = QSATopK / 2; distance >= 64; distance /= 2) {
        for (int column = threadIdx.x; column < QSATopK; column += Threads) {
            int partner = column ^ distance;
            if (partner > column) {
                bool greater = sort_scores[partner] > sort_scores[column] || (sort_scores[partner] == sort_scores[column] && sort_indices[partner] < sort_indices[column]);
                if (greater) {
                    float score = sort_scores[column]; sort_scores[column] = sort_scores[partner]; sort_scores[partner] = score;
                    int index = sort_indices[column]; sort_indices[column] = sort_indices[partner]; sort_indices[partner] = index;
                }
            }
        }
        __syncthreads();
    }
    qsa_sort_wave_groups<false, QSATopK>(sort_scores, sort_indices, QSATopK);
}

__device__ __forceinline__ void qsa_expand_topk(int32_t* selected, const int32_t* indices, int length) {
    int groups = length / 4;
    int kept = min(groups, QSATopK);
    for (int column = threadIdx.x; column < QSABudget; column += Threads) {
        int token = -1;
        if (column < kept * 4) token = indices ? indices[column / 4] * 4 + column % 4 : column;
        else if (column < kept * 4 + length % 4) token = groups * 4 + column - kept * 4;
        selected[column] = token;
    }
}

template <bool ProjectedLast = false>
__device__ __forceinline__ void qsa_compress_index(const QSAArguments& args, int row, float* reduction, float* normalized) {
    if (args.sequence_lengths[row] % 4 != 0) return;
    int column = threadIdx.x;
    int64_t ring_start = args.requests[row] * 4;
    float value = 0.0f;
    if (column < IndexDim) {
        for (int token = 0; token < (ProjectedLast ? 3 : 4); ++token) {
            value += float(args.index_ring[(ring_start + token) * IndexDim + column]);
        }
        if constexpr (ProjectedLast) {
            int newest = (row * (IndexHeads + 1) + IndexHeads) * IndexDim + column;
            value += float(args.index_projected[newest]);
        }
        value = qsa_round(value * 0.25f);
    }
    float inverse = rsqrtf(qsa_sum(value * value, reduction) / IndexDim + 1.0e-6f);
    if (column < IndexDim) normalized[column] = qsa_round(value * inverse * (1.0f + float(args.index_k_norm[column])));
    __syncthreads();
    if (column < IndexDim) {
        int pair = column % 32;
        int axis = args.position_axes == 1 ? 0 : (pair % 3 == 1 && pair < 33 ? 1 : (pair % 3 == 2 && pair < 30 ? 2 : 0));
        int64_t position = args.ring_positions[ring_start * 3 + axis];
        if (position < 0 || position >= args.rotary_rows) atomicCAS(args.mix.synchronization + 2, 0u, 407u);
        else args.compressed_keys[args.locations[row] / 4 * IndexDim + column] = BFloat16(qsa_rotary(args, normalized, column, position));
    }
    __syncthreads();
}

__device__ __forceinline__ float qsa_index_dot(const QSAArguments& args, int row, int slot, int lane) {
    float score = 0.0f;
    for (int head = 0; head < IndexHeads; ++head) {
        float partial = 0.0f;
        for (int column = lane; column < IndexDim; column += 64) partial += float(args.index_queries[(row * IndexHeads + head) * IndexDim + column]) * float(args.compressed_keys[int64_t(slot) * IndexDim + column]);
        score += fmaxf(wave_sum(partial), 0.0f);
    }
    return score;
}

__device__ __forceinline__ float qsa_attention_dot(const QSAArguments& args, int row_head, int slot, int lane) {
    float partial = 0.0f;
    for (int column = lane; column < QSADim; column += 64) {
        float query = qsa_round(float(args.queries[row_head * QSADim + column]) * 0.0625f * 1.4426950408f);
        partial += query * float(args.key_cache[qsa_cache_offset(slot, column, args.key_page_stride, args.key_token_stride, args.key_dim_stride)]);
    }
    return wave_sum(partial);
}

__device__ __forceinline__ void qsa_short_scores(const QSAArguments& args, int lane) {
    int length = args.sequence_lengths[0];
    int groups = length / 4;
    const int32_t* tokens = args.request_tokens + args.requests[0] * args.request_stride;
    // All complete groups fit. Attention can use token order while the
    // index scores are computed independently for diagnostics.
    constexpr int IndexBlocks = 8;
    static_assert((Blocks - IndexBlocks) % QSAHeads == 0);
    constexpr int HeadBlocks = (Blocks - IndexBlocks) / QSAHeads;
    constexpr int Waves = Threads / 64;
    int block = blockIdx.x;
    int wave = threadIdx.x / 64;
    if (block < IndexBlocks) {
        for (int group = wave * IndexBlocks + block; group < groups; group += Waves * IndexBlocks) {
            float score = qsa_index_dot(args, 0, tokens[group * 4] / 4, lane);
            if (lane == 0) args.index_scores[group] = score;
        }
    } else {
        int head = (block - IndexBlocks) / HeadBlocks;
        int local_block = (block - IndexBlocks) % HeadBlocks;
        float query[QSADim / 64];
#pragma unroll
        for (int i = 0; i < QSADim / 64; ++i) {
            query[i] = qsa_round(float(args.queries[head * QSADim + lane + i * 64]) * 0.0625f * 1.4426950408f);
        }
        for (int token = wave * HeadBlocks + local_block; token < length; token += Waves * HeadBlocks) {
            int slot = tokens[token];
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < QSADim / 64; ++i) {
                int column = lane + i * 64;
                partial += query[i] * float(args.key_cache[qsa_cache_offset(
                    slot, column, args.key_page_stride, args.key_token_stride, args.key_dim_stride)]);
            }
            float score = wave_sum(partial);
            if (lane == 0) args.attention_scores[head * QSABudget + token] = score;
        }
    }
    // Preserve the scratch contents exposed by component and shadow checks.
    int index = blockIdx.x * Threads + threadIdx.x;
    if (index < QSABudget) {
        args.selected[index] = index < length ? index : -1;
        if (index >= length) {
#pragma unroll
            for (int head = 0; head < QSAHeads; ++head) args.attention_scores[head * QSABudget + index] = -INFINITY;
        }
    }
    if (index < QSABlocks - groups) args.index_scores[groups + index] = -INFINITY;
}

template <bool VerifyHeadScores>
__device__ __forceinline__ bool qsa_index_select(const QSAArguments& args, float* sort_scores,
                                                 int* sort_indices, int wave, int lane) {
    // Chunks of QSABlocks groups this launch actually needs: the longest row's groups, rounded up to
    // a power of two. The buffers are sized for qsa_lists (the server context), but a short request
    // on a long-context server must not pay for the sorts and merge barriers of empty chunks, and
    // with one chunk the path below is the former single 1024-wide sort, bit for bit.
    int lists = 1;
    {
        int longest = 0;
        for (int row = 0; row < args.mix.rows; ++row) longest = max(longest, args.sequence_lengths[row] / 4);
        while (lists < args.qsa_lists && lists * QSABlocks < longest) lists *= 2;
    }
    int rounds = 0;
    while ((1 << rounds) < lists) ++rounds;
    // Index scores: one wave per 4-token group, -INF past the row's length up to lists * QSABlocks
    // (entries beyond that are left stale; captures and checks only read the row's groups).
    int64_t score_stride = args.qsa_lists * QSABlocks;
    int64_t score_width = int64_t(lists) * QSABlocks;
#ifdef FLASH_QWEN4_HC
    int length = args.sequence_lengths[0];
    bool ordered = length <= QSABudget;
    if (ordered) wave = (threadIdx.x / 64) * Blocks + blockIdx.x;
#endif
    if (args.verify_requests > 0) {
        // A TARGET_VERIFY batch is DRAFT_TOKENS consecutive rows per request (the runner builds it
        // with repeat_interleave), so for a given group every row of a request resolves the SAME slot
        // -- the same compressed-key row -- and only index_queries[row] differs. The (row, group) form
        // below reloads that compressed key once per draft step, streaming the whole table to DRAM
        // DRAFT_TOKENS times at a time when the row count is already 4-8; here the rows share one
        // wave and the key is read once. IndexDim (128) is exactly two 64-lane strides, so the key is
        // held as ck0/ck1 and the per-head dot keeps the identical operand order and reduction -- every
        // score is bit-for-bit unchanged, only the compressed-key traffic drops to 1/DRAFT_TOKENS.
        // The run length of identical requests at row 0 is DRAFT_TOKENS without hard-coding it:
        // distinct requests have distinct req_pool_indices, so the leading run is exactly one request.
        int draft = 1;
        while (draft < args.mix.rows && args.requests[draft] == args.requests[0]) ++draft;
        // Guard the layout assumption instead of trusting it: every draft-sized group must be one
        // request and the groups must tile the rows exactly. Otherwise fall back to one row per
        // group, which is the original per-row form (still correct, just without the key reuse),
        // so a layout we did not anticipate can never leave a row's scores unwritten or stale.
        bool uniform = args.mix.rows % draft == 0;
        for (int r = draft; uniform && r < args.mix.rows; ++r) uniform = args.requests[r] == args.requests[r - r % draft];
        if (!uniform) draft = 1;
        int vrequests = args.mix.rows / draft;
        if (VerifyHeadScores && draft == 4 && vrequests == 1 && score_width >= 16 * QSABlocks) {
            qsa_verify_index_scores<true>(args, wave, lane, 1, int(score_width), score_stride);
        } else if (draft == 4 && score_width >= 4 * QSABlocks) {
            qsa_verify_index_scores(args, wave, lane, vrequests, int(score_width), score_stride);
        } else {
            for (int64_t work = wave; work < vrequests * score_width; work += Blocks * 4) {
                int vr = int(work / score_width);
                int64_t group = work % score_width;
                int base = vr * draft;
                int groups = 0;
                for (int r = 0; r < draft; ++r) groups = max(groups, args.sequence_lengths[base + r] / 4);
                // Whole verify group past every row's length: filler for all rows, matching the -INF tail
                // the per-row form writes past each row's length up to score_width.
                if (group >= groups) {
                    if (lane == 0) for (int r = 0; r < draft; ++r) args.index_scores[(base + r) * score_stride + group] = -INFINITY;
                    continue;
                }
                int slot = args.request_tokens[args.requests[base] * args.request_stride + group * 4] / 4;
                const BFloat16* key = args.compressed_keys + int64_t(slot) * IndexDim;
                float ck0 = float(key[lane]);
                float ck1 = float(key[lane + 64]);
                for (int r = 0; r < draft; ++r) {
                    int row = base + r;
                    // A row whose own step length has not reached this group yet still scores -INF; rows
                    // that do contribute reuse ck0/ck1 with the original operand order. The slot read above
                    // is valid because group < groups (the longest row's group count), so group*4 sits
                    // inside that request's token table.
                    float score = -INFINITY;
                    if (group < args.sequence_lengths[row] / 4) {
                        score = 0.0f;
                        for (int head = 0; head < IndexHeads; ++head) {
                            const BFloat16* iq = args.index_queries + int64_t(row * IndexHeads + head) * IndexDim;
                            float partial = 0.0f;
                            partial += float(iq[lane]) * ck0;
                            partial += float(iq[lane + 64]) * ck1;
                            score += fmaxf(wave_sum(partial), 0.0f);
                        }
                    }
                    if (lane == 0) args.index_scores[row * score_stride + group] = score;
                }
            }
        }
    } else {
        for (int64_t work = wave; work < args.mix.rows * score_width; work += Blocks * 4) {
            int row = work / score_width;
            int64_t group = work % score_width;
            float score = -INFINITY;
            if (group < args.sequence_lengths[row] / 4) {
                int slot = args.request_tokens[args.requests[row] * args.request_stride + group * 4] / 4;
                score = qsa_index_dot(args, row, slot, lane);
            }
            if (lane == 0) args.index_scores[row * score_stride + group] = score;
        }
    }
#ifdef FLASH_QWEN4_HC
    if (ordered) {
        // Every group survives. Distribute the ordered expansion alongside
        // the scores so the two outputs are published by one grid barrier.
        int block = blockIdx.x;
        int token = block * QSABudget / Blocks + threadIdx.x;
        if (token < (block + 1) * QSABudget / Blocks) args.selected[token] = token < length ? token : -1;
        return grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 421, true);
    }
#endif
    bool packed_sorts = args.verify_requests > 0 && lists > 1;
    int chunk_width = packed_sorts ? QSATopK : QSABlocks;
    int sort_count = args.mix.rows * lists;
    if (packed_sorts) {
        sort_count = 0;
        for (int row = 0; row < args.mix.rows; ++row) {
            int groups = args.sequence_lengths[row] / 4;
            if (groups > QSATopK) sort_count += (groups + QSATopK - 1) / QSATopK;
        }
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 409)) return false;
    // Index top-k. Long verify rows sort half chunks to spread the work. Other rows
    // sort full chunks of QSABlocks groups (score descending, index
    // ascending: a total order). With one chunk (every row <= 4096 tokens) the sorting block writes
    // `selected` itself, exactly as the former single 1024-wide sort, so short rows keep their
    // barriers and results bit for bit. With more chunks each chunk's best QSATopK go to
    // chunk_* and log2(lists) pairwise bitonic merges reduce them to one list; because the
    // order is total, the merged top QSATopK equal one full sort of every group.
    for (int work = blockIdx.x; work < sort_count; work += Blocks) {
        int row = work / lists;
        int chunk = work % lists;
        if (packed_sorts) {
            // Pack only real chunks. An empty subtree is skipped in the merge.
            chunk = work;
            for (row = 0; row < args.mix.rows; ++row) {
                int groups = args.sequence_lengths[row] / 4;
                int half_chunks = groups > QSATopK ? (groups + QSATopK - 1) / QSATopK : 0;
                if (chunk < half_chunks) break;
                chunk -= half_chunks;
            }
            if (row == args.mix.rows) continue;
        }
        int length = args.sequence_lengths[row];
        int groups = length / 4;
        // <= QSATopK groups are selected in order without sorting.
        if (groups <= QSATopK) {
            if (lists == 1) {
                qsa_expand_topk(args.selected + row * QSABudget, nullptr, length);
            }
            continue;
        }
        bool second_half = packed_sorts && (chunk & 1);
        int list_index = packed_sorts ? chunk / 2 : chunk;
        int64_t list = (int64_t(row) * args.qsa_lists + list_index) * QSATopK;
        float* output_scores = second_half ? args.merge_scores : args.chunk_scores;
        int32_t* output_indices = second_half ? args.merge_indices : args.chunk_indices;
        int remaining = groups - chunk * chunk_width;
        if (remaining <= 0) {
            // Chunk entirely past the length: filler list, ranks below every real group.
            for (int column = threadIdx.x; column < QSATopK; column += Threads) {
                output_scores[list + column] = -INFINITY;
                output_indices[list + column] = 0x7fffffff;
            }
            continue;
        }
        for (int column = threadIdx.x; column < chunk_width; column += Threads) {
            sort_scores[column] = column < remaining ? args.index_scores[row * score_stride + int64_t(chunk) * chunk_width + column] : -INFINITY;
            sort_indices[column] = column < remaining ? chunk * chunk_width + column : 0x7fffffff;
        }
        __syncthreads();
        if (packed_sorts) qsa_sort_chunk<QSATopK>(sort_scores, sort_indices, true);
        else qsa_sort_chunk<QSABlocks>(sort_scores, sort_indices, false);
        if (lists == 1) {
            qsa_expand_topk(args.selected + row * QSABudget, sort_indices, length);
        } else {
            for (int column = threadIdx.x; column < QSATopK; column += Threads) {
                output_scores[list + column] = sort_scores[column];
                output_indices[list + column] = sort_indices[column];
            }
        }
        __syncthreads();
    }
    if (lists > 1) {
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 416)) return false;
        if (packed_sorts) {
            // Each pair of half chunks used the two ping-pong buffers.
            // Restore one full chunk's top-k before reusing the second buffer.
            for (int item = blockIdx.x; item < args.mix.rows * lists; item += Blocks) {
                int row = item / lists;
                int chunk = item % lists;
                int groups = args.sequence_lengths[row] / 4;
                if (chunk * QSABlocks + QSATopK >= groups) continue;
                int64_t list = (int64_t(row) * args.qsa_lists + chunk) * QSATopK;
                qsa_merge_topk(sort_scores, sort_indices, args.chunk_scores + list, args.chunk_indices + list,
                               args.merge_scores + list, args.merge_indices + list);
                for (int column = threadIdx.x; column < QSATopK; column += Threads) {
                    args.chunk_scores[list + column] = sort_scores[column];
                    args.chunk_indices[list + column] = sort_indices[column];
                }
                __syncthreads();
            }
            if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 418)) return false;
        }
        for (int round = 0; round < rounds; ++round) {
            const float* src_scores = round % 2 ? args.merge_scores : args.chunk_scores;
            const int32_t* src_indices = round % 2 ? args.merge_indices : args.chunk_indices;
            float* dst_scores = round % 2 ? args.chunk_scores : args.merge_scores;
            int32_t* dst_indices = round % 2 ? args.chunk_indices : args.merge_indices;
            int outputs = lists >> (round + 1);   // lists per row after this round
            bool final_round = outputs == 1;
            for (int64_t item = blockIdx.x; item < args.mix.rows * outputs; item += Blocks) {
                int row = item / outputs;
                int pair = item % outputs;
                int length = args.sequence_lengths[row];
                int groups = length / 4;
                int32_t* selected = args.selected + row * QSABudget;
                if (groups <= QSATopK) {
                    if (final_round) qsa_expand_topk(selected, nullptr, length);
                    continue;
                }
                // List p of round r holds chunks [p * 2^r, (p + 1) * 2^r); in round r the source
                // lists sit at stride lists >> r per row, compacted to the front.
                int64_t row_base = int64_t(row) * args.qsa_lists * QSATopK;
                int64_t left = row_base + int64_t(pair * 2) * QSATopK;
                int64_t right = left + QSATopK;
                int64_t target = row_base + int64_t(pair) * QSATopK;
                int64_t groups_per_list = (1 << round) * QSABlocks;
                if (packed_sorts && (pair * 2) * groups_per_list >= groups) continue;
                bool right_empty = (pair * 2 + 1) * groups_per_list >= groups;
                if (right_empty) {
                    // Right half is all fillers, which rank below every entry on the left.
                    if (final_round) {
                        qsa_expand_topk(selected, src_indices + left, length);
                    } else {
                        for (int column = threadIdx.x; column < QSATopK; column += Threads) {
                            dst_scores[target + column] = src_scores[left + column];
                            dst_indices[target + column] = src_indices[left + column];
                        }
                    }
                    __syncthreads();
                    continue;
                }
                qsa_merge_topk(sort_scores, sort_indices, src_scores + left, src_indices + left,
                               src_scores + right, src_indices + right);
                if (final_round) {
                    qsa_expand_topk(selected, sort_indices, length);
                } else {
                    for (int column = threadIdx.x; column < QSATopK; column += Threads) {
                        dst_scores[target + column] = sort_scores[column];
                        dst_indices[target + column] = sort_indices[column];
                    }
                }
                __syncthreads();
            }
            // The final block for each row writes selected before releasing the attention readers.
            if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, final_round ? 410 : 417)) return false;
        }
    } else if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 410)) {
        return false;
    }
    return true;
}

template <int Width, int FirstRows = 16, int SecondRows = 16>
__device__ __forceinline__ float2 qsa_project_tile_pair(const BFloat16* input,
                                                         const BFloat16* first, const BFloat16* second) {
    static_assert(Width % PipeChunk == 0 && PipeDepth == 2);
    static_assert(0 < FirstRows && FirstRows <= 16 && 0 < SecondRows && SecondRows <= 16);
    constexpr int Chunks = Width / PipeChunk;
    int lane = threadIdx.x & 63;
    int column = (lane / 16) * 4;
    int row = lane % 16;
    bool has_first = row < FirstRows;
    bool has_second = row < SecondRows;
    const BFloat16* row_first = first + (has_first ? row : 0) * Hidden + column;
    const BFloat16* row_second = second + (has_second ? row : 0) * Hidden + column;
    Short4 weights_first[2][PipeSteps], weights_second[2][PipeSteps], inputs[2][PipeSteps];
#pragma unroll
    for (int step = 0; step < PipeSteps; ++step) {
        weights_first[0][step] = has_first ? *reinterpret_cast<const Short4*>(row_first + step * 16) : Short4{};
        weights_second[0][step] = has_second ? *reinterpret_cast<const Short4*>(row_second + step * 16) : Short4{};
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
                weights_first[into][step] = has_first ? *reinterpret_cast<const Short4*>(row_first + offset + step * 16) : Short4{};
                weights_second[into][step] = has_second ? *reinterpret_cast<const Short4*>(row_second + offset + step * 16) : Short4{};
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

constexpr int IndexKeyFirstBlock = 8;
constexpr int IndexKeyBlocks = IndexDim / 16;
static_assert(HeadScoreGroups + 4 + IndexHeads < MaxRows * QSAHeads);
static_assert(IndexKeyFirstBlock == 8 && IndexKeyBlocks == 8);
static_assert(Blocks == 80 && Threads == 256 && IndexHeads == 4);

__device__ __forceinline__ int qsa_projection_norm_group(int block) {
    // The Q tiles occupy the first half of each 16-block band.
    // Gating tiles are consumed by attention after the next grid join.
    if (block < 48) return block % 16 < 8 ? block / 16 : -1;
    // K and V occupy the next sixteen blocks, then each index query
    // owns four blocks.
    if (block < 64) return 3;
    return 4 + (block - 64) / 4;
}

__device__ __forceinline__ bool qsa_wait_projection_group(const QSAArguments& args, int group) {
    int producers = group < 3 ? 8 : group == 3 ? 16 : 4;
    __shared__ bool ready;
    if (threadIdx.x == 0) {
        const uint32_t* arrived = args.split_counters + HeadScoreGroups + group;
        int64_t start = wall_clock64();
        ready = true;
        while (__scoped_atomic_load_n(arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < producers) {
            if (wall_clock64() - start > args.mix.timeout_ticks) {
                atomicCAS(args.mix.synchronization + 2, 0u, 419u);
                ready = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    return ready;
}

#ifdef FLASH_QWEN4_HC
// Qwen4 stores an E2M1 round-trip in BF16 K/V pages. The 16 adjacent lanes
// share the E4M3FN scale. Its normal and subnormal quanta are powers of two.
__device__ __forceinline__ BFloat16 qsa_fp4_roundtrip(BFloat16 input) {
    float value = float(input);
    float maximum = fabsf(value);
#pragma unroll
    for (int distance = 8; distance > 0; distance /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, distance, 16));
    }
    float scale = fminf(fmaxf(maximum * (1.0f / 6.0f), 0x1p-9f), 448.0f);
    int exponent;
    frexpf(scale, &exponent);
    float quantum = ldexpf(1.0f, max(exponent - 4, -9));
    scale = nearbyintf(scale / quantum) * quantum;
    float magnitude = fminf(fabsf(value / scale), 6.0f);
    float step = magnitude < 2.0f ? 0.5f : magnitude < 4.0f ? 1.0f : 2.0f;
    return BFloat16(copysignf(nearbyintf(magnitude / step) * step * scale, value));
}
#endif

template <bool ColumnTiled, bool VerifyHeadScores = false>
__device__ __forceinline__ bool qsa_attention_body(QSAArguments args) {
#ifdef FLASH_QWEN4_HC
    static_assert(!ColumnTiled && !VerifyHeadScores);
#endif
    stage_mark(703);
    __shared__ float reduction[4];
    __shared__ float normalized[QSADim];
    __shared__ float sort_scores[QSABlocks];
    __shared__ int sort_indices[QSABlocks];
    // Split counters are consumed after barrier 411; zeroing them before barrier 400 orders the
    // reset against every use in this launch (graph replay included) without relying on the
    // previous launch to have left them clean.
    if (blockIdx.x == 0 && threadIdx.x < MaxRows * QSAHeads) args.split_counters[threadIdx.x] = 0u;
    // Validation and the per-branch RMS reduction use disjoint blocks.
    // Verify rows of one request share the same slot-table prefix.
    int norm_blocks = args.mix.rows * Branches;
    int scan_block = static_cast<int>(blockIdx.x) - norm_blocks;
    for (int row = 0; row < args.mix.rows; ++row) {
        int length = args.sequence_lengths[row];
        int64_t request = args.requests[row];
        int64_t location = args.locations[row];
        bool valid = length > 0 && length <= args.context_limit && request >= 0 && request < args.request_count;
        valid = valid && location >= 0 && location < args.cache_slots && request * 4 + 3 < args.ring_slots;
        if (blockIdx.x == row) {
            bool owned = valid;
            for (int axis = 0; axis < args.position_axes; ++axis) {
                int64_t position = args.positions[axis * args.position_axis_stride + row];
                owned = owned && position >= 0 && position < args.rotary_rows;
            }
            owned = owned && args.request_tokens[request * args.request_stride + length - 1] == location;
            bool reserved = request == 0 && location == 0;
            if (!reserved && args.verify_requests == 0 && args.mix.rows == 2 && row == 0 && (args.requests[0] == args.requests[1] || args.locations[0] == args.locations[1])) owned = false;
            if (!reserved && args.verify_requests > 0) {
                for (int other = 0; other < row; ++other) owned = owned && args.locations[row] != args.locations[other];
            }
            if (!owned) atomicCAS(args.mix.synchronization + 2, 0u, 400u);
        }
        if (valid && scan_block >= 0) {
            int prefix = 0;
            for (int previous = 0; previous < row; ++previous) {
                int earlier = args.sequence_lengths[previous];
                if (args.requests[previous] == request && earlier <= args.context_limit) prefix = max(prefix, earlier);
            }
            for (int token = prefix + scan_block * Threads + threadIdx.x; token < length; token += (Blocks - norm_blocks) * Threads) {
                int slot = args.request_tokens[request * args.request_stride + token];
                if (slot < 0 || slot >= args.cache_slots) atomicCAS(args.mix.synchronization + 2, 0u, 400u);
            }
        }
    }
    normalize<true>(args.mix.input, args.mix.norm_weight, args.mix.normalized, args.mix.rows, 0, args.mix.partials);
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 400)) return false;
    if (!run_mix<false, true>(args.mix, 401)) return false;
    // qkv (2560 -> 2048, 128 tiles per row) and index (2560 -> 640, 40 tiles per row) share one task
    // space with pipelined loads; two plain gemv calls both started at wave 0, so waves 0-39 ran
    // two tiles back to back (~148 us, 2026-11-16). The merged space is still only 168 tiles/row
    // (< 320 waves, half the blocks parked, 48.7% util, 2026-11-27), so it is now K-split by 2 (336
    // tasks fill every wave); the fp32 half-sums go to the HC-down partials scratch (dead since
    // run_mix(401)'s down reduce, unused again until qsa's end), barrier 407 releases them, and a
    // final window sums each half before the BF16 store on multi-row launches.
    // Batch 1 folds the same halves within the block that produces them.
    {
#ifdef FLASH_QWEN4_HC
        constexpr int IndexWidth = (IndexHeads + 1) * IndexDim;
        constexpr int ColumnsPerBlock = (QKVWidth + IndexWidth) / Blocks;
        constexpr int WavePairs = Threads / 128;
        constexpr int ColumnsPerPair = ColumnsPerBlock / WavePairs;
        constexpr int FirstRows = 16;
        constexpr int SecondRows = ColumnsPerPair - FirstRows;
        static_assert(Blocks * ColumnsPerBlock == QKVWidth + IndexWidth && QKVWidth % ColumnsPerBlock == 0);
        static_assert(WavePairs * ColumnsPerPair == ColumnsPerBlock);
        __shared__ float upper[WavePairs][ColumnsPerPair];
        // Each block projects forty rows. Each wave reuses its input half
        // for two output tiles, preserving both dot chains and the BF16 fold.
        int wave = threadIdx.x / 64;
        int pair = wave / 2;
        int kpart = wave % 2;
        int lane = threadIdx.x & 63;
        int column = blockIdx.x * ColumnsPerBlock + pair * ColumnsPerPair;
        bool main = column < QKVWidth;
        if (!main) column -= QKVWidth;
        int koffset = kpart * (Hidden / 2);
        const BFloat16* weight = (main ? args.qkv_weight : args.index_weight) + int64_t(column) * Hidden + koffset;
        float2 dots = qsa_project_tile_pair<Hidden / 2, FirstRows, SecondRows>(
            args.mix.output + koffset, weight, weight + FirstRows * Hidden);
        if (kpart == 1) {
            if (lane < FirstRows) upper[pair][lane] = dots.x;
            if (lane < SecondRows) upper[pair][FirstRows + lane] = dots.y;
        }
        __syncthreads();
        if (kpart == 0) {
            BFloat16* output = (main ? args.projected : args.index_projected) + column;
            if (lane < FirstRows) output[lane] = BFloat16(dots.x + upper[pair][lane]);
            if (lane < SecondRows) output[FirstRows + lane] = BFloat16(dots.y + upper[pair][FirstRows + lane]);
        }
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 419, true)) return false;
#else
        constexpr int QKVTiles = QKVWidth / 16;
        constexpr int IndexTiles = 640 / 16;
        constexpr int QSAAllTiles = QKVTiles + IndexTiles;
        constexpr int QSASplit = 2;
        constexpr int QSAKHalf = Hidden / QSASplit;
        static_assert(QSAKHalf % PipeChunk == 0, "qsa qkv K half must be a multiple of PipeChunk");
        static_assert(MaxRows * QSAAllTiles * QSASplit * 16 <= PartialFloats, "qsa split-K partials overflow the scratch");
        int rows = args.mix.rows;
        int local_wave = threadIdx.x / 64;
        int wave = blockIdx.x * 4 + local_wave;
        int lane = threadIdx.x & 63;
        if constexpr (ColumnTiled) {
            constexpr int TilesPerBlock = 4 / QSASplit;
            constexpr int GridTiles = Blocks * TilesPerBlock;
            constexpr int Passes = (QSAAllTiles + GridTiles - 1) / GridTiles;
            __shared__ float second_half[Passes][TilesPerBlock][16];
            int kpart = local_wave % QSASplit;
            int local_tile = local_wave / QSASplit;
            int tile = wave / QSASplit;
            int koffset = kpart * QSAKHalf;
            const BFloat16* input = args.mix.output + koffset;
            bool main = tile < QKVTiles;
            int column = (main ? tile : tile - QKVTiles) * 16;
            const BFloat16* weight = (main ? args.qkv_weight : args.index_weight) + int64_t(column) * Hidden + koffset;
            int tail_block = static_cast<int>(blockIdx.x) - IndexKeyFirstBlock;
            bool tail = tail_block >= 0 && tail_block < IndexKeyBlocks;
            bool extra = tail && local_tile == 0;
            float first;
            float second = 0.0f;
            if (extra) {
                const BFloat16* tail_weight = args.index_weight
                    + int64_t((GridTiles - QKVTiles + tail_block) * 16) * Hidden + koffset;
                float2 value = qsa_project_tile_pair<QSAKHalf>(input, weight, tail_weight);
                first = value.x;
                second = value.y;
            } else {
                first = matvec16_pipelined<QSAKHalf, Hidden>(input, weight);
            }
            if (kpart == 1 && lane < 16) {
                second_half[0][local_tile][lane] = first;
                if (extra) second_half[1][0][lane] = second;
            }
            __syncthreads();
            int length = args.sequence_lengths[0];
            int64_t ring = args.requests[0] * 4 + (length - 1) % 4;
            if (kpart == 0 && lane < 16) {
                BFloat16 value(first + second_half[0][local_tile][lane]);
                BFloat16* out = main ? args.projected : args.index_projected;
                out[column + lane] = value;
                if (extra) {
                    BFloat16 key(second + second_half[1][0][lane]);
                    args.index_projected[IndexHeads * IndexDim + tail_block * 16 + lane] = key;
                    args.index_ring[ring * IndexDim + tail_block * 16 + lane] = key;
                }
            }
            if (tail_block == 0 && threadIdx.x < 3) {
                int axis = args.position_axes == 1 ? 0 : threadIdx.x;
                args.ring_positions[ring * 3 + threadIdx.x] = args.positions[axis * args.position_axis_stride];
            }
            stage_mark(1419);
            int producer = qsa_projection_norm_group(blockIdx.x);
            if (producer >= 0) {
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    __scoped_atomic_fetch_add(args.split_counters + HeadScoreGroups + producer, 1u,
                                              __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                }
            }
            if (tail && length % 4 == 0) {
                __shared__ bool last;
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    uint32_t* ready = args.split_counters + MaxRows * QSAHeads - 1;
                    last = __scoped_atomic_fetch_add(ready, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
                        == IndexKeyBlocks - 1;
                }
                __syncthreads();
                if (last) {
                    __threadfence();
                    qsa_compress_index(args, 0, reduction, normalized);
                }
            }
        } else if (rows == 1) {
            constexpr int TilesPerBlock = 4 / QSASplit;
            constexpr int GridTiles = Blocks * TilesPerBlock;
            constexpr int Passes = (QSAAllTiles + GridTiles - 1) / GridTiles;
            __shared__ float second_half[Passes][TilesPerBlock][16];
            int kpart = local_wave % QSASplit;
            int local_tile = local_wave / QSASplit;
            float first_half[Passes];
            // The final eight tiles use the same wave pairs on the first four blocks.
#pragma unroll
            for (int pass = 0; pass < Passes; ++pass) {
                int tile = wave / QSASplit + pass * GridTiles;
                if (tile >= QSAAllTiles) continue;
                const BFloat16* weight = tile < QKVTiles
                    ? args.qkv_weight + int64_t(tile * 16) * Hidden
                    : args.index_weight + int64_t((tile - QKVTiles) * 16) * Hidden;
                float value = matvec16_pipelined<QSAKHalf, Hidden>(
                    args.mix.output + kpart * QSAKHalf, weight + kpart * QSAKHalf);
                if (kpart == 0) first_half[pass] = value;
                else if (lane < 16) second_half[pass][local_tile][lane] = value;
            }
            __syncthreads();
            if (kpart == 0 && lane < 16) {
#pragma unroll
                for (int pass = 0; pass < Passes; ++pass) {
                    int tile = wave / QSASplit + pass * GridTiles;
                    if (tile >= QSAAllTiles) continue;
                    BFloat16 value(first_half[pass] + second_half[pass][local_tile][lane]);
                    if (tile < QKVTiles) args.projected[tile * 16 + lane] = value;
                    else args.index_projected[(tile - QKVTiles) * 16 + lane] = value;
                }
            }
            if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 419)) return false;
        } else {
            for (int task = wave; task < rows * QSAAllTiles * QSASplit; task += Blocks * 4) {
                int t = task / QSASplit;
                int kpart = task % QSASplit;
                int row = t / QSAAllTiles;
                int tile = t % QSAAllTiles;
                const BFloat16* weight = tile < QKVTiles ? args.qkv_weight + int64_t(tile * 16) * Hidden + kpart * QSAKHalf
                                                          : args.index_weight + int64_t((tile - QKVTiles) * 16) * Hidden + kpart * QSAKHalf;
                float value = matvec16_pipelined<QSAKHalf, Hidden>(args.mix.output + row * Hidden + kpart * QSAKHalf, weight);
                if (lane < 16) args.mix.partials[((row * QSAAllTiles + tile) * QSASplit + kpart) * 16 + lane] = value;
            }
            if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 407)) return false;
            for (int column = blockIdx.x * Threads + threadIdx.x; column < rows * QKVWidth; column += Blocks * Threads) {
                int row = column / QKVWidth, c = column % QKVWidth;
                const float* slot = args.mix.partials + (row * QSAAllTiles + c / 16) * (QSASplit * 16) + c % 16;
                args.projected[column] = BFloat16(slot[0] + slot[16]);
            }
            for (int column = blockIdx.x * Threads + threadIdx.x; column < rows * 640; column += Blocks * Threads) {
                int row = column / 640, c = column % 640;
                const float* slot = args.mix.partials + (row * QSAAllTiles + QKVTiles + c / 16) * (QSASplit * 16) + c % 16;
                args.index_projected[column] = BFloat16(slot[0] + slot[16]);
            }
            if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 405)) return false;
        }
#endif
    }
    // q/k norm+rope (4 heads per row) and index-q norm+rope + ring write (IndexHeads per row) are
    // independent, so they share one task space: at b1 one pass with 8 live blocks instead of two
    // sequential passes with 4 (both bodies use the same smem with their own __syncthreads, and at
    // most one task lands on a block, so nothing interleaves). Task bodies are unchanged.
    bool compress_in_writer = ColumnTiled || args.mix.rows == 1;
    for (int work = blockIdx.x; work < args.mix.rows * (QKHeads + IndexHeads); work += Blocks) {
        int row = work / (QKHeads + IndexHeads);
        int head = work % (QKHeads + IndexHeads);
        int column = threadIdx.x;
        if constexpr (ColumnTiled) {
            if (!qsa_wait_projection_group(args, head)) break;
            stage_mark(419);
        }
        if (head < QKHeads) {
            bool is_query = head < QSAHeads;
            int offset = row * QKVWidth + (is_query ? head * 2 * QSADim : QGWidth);
            float value = float(args.projected[offset + column]);
            float variance = qsa_sum(value * value, reduction) / QSADim;
            const BFloat16* weight = is_query ? args.q_norm : args.k_norm;
            normalized[column] = qsa_round(value * rsqrtf(variance + 1.0e-6f) * (1.0f + float(weight[column])));
            __syncthreads();
            BFloat16 rotated(qsa_rotary(args, normalized, column, qsa_position(args, row, column % 32)));
            if (is_query) args.queries[(row * QSAHeads + head) * QSADim + column] = rotated;
            else {
                int64_t slot = args.locations[row];
#ifdef FLASH_QWEN4_HC
                rotated = qsa_fp4_roundtrip(rotated);
#else
                BFloat16 value = args.projected[row * QKVWidth + QGWidth + QSADim + column];
#endif
                args.key_cache[qsa_cache_offset(slot, column, args.key_page_stride, args.key_token_stride, args.key_dim_stride)] = rotated;
#ifndef FLASH_QWEN4_HC
                args.value_cache[qsa_cache_offset(slot, column, args.value_page_stride, args.value_token_stride, args.value_dim_stride)] = value;
#endif
            }
            __syncthreads();
            continue;
        }
        head -= QKHeads;
        float value = column < IndexDim ? float(args.index_projected[row * 640 + head * IndexDim + column]) : 0.0f;
        float inverse = rsqrtf(qsa_sum(value * value, reduction) / IndexDim + 1.0e-6f);
        if (column < IndexDim) normalized[column] = qsa_round(value * inverse * (1.0f + float(args.index_q_norm[column])));
        __syncthreads();
        if (column < IndexDim) args.index_queries[(row * IndexHeads + head) * IndexDim + column] = BFloat16(qsa_rotary(args, normalized, column, qsa_position(args, row, column % 32)));
#ifndef FLASH_QWEN4_HC
        if constexpr (!ColumnTiled) {
            if (head == 0) {
                int64_t ring = args.requests[row] * 4 + (args.sequence_lengths[row] - 1) % 4;
                if (column < IndexDim) args.index_ring[ring * IndexDim + column] = args.index_projected[row * 640 + 512 + column];
                if (column < 3) args.ring_positions[ring * 3 + column] = args.positions[(args.position_axes == 1 ? 0 : column) * args.position_axis_stride + row];
            }
            __syncthreads();
            // Batch 1 has a single ring writer, which can compress its own
            // group after the block barrier while the other heads rotate.
            if (compress_in_writer && head == 0) qsa_compress_index(args, row, reduction, normalized);
        }
#endif
    }
#ifdef FLASH_QWEN4_HC
    // The index ring and the value cache are independent of the head norms.
    // Their writers run on separate CUs and publish at the same grid barrier.
    if (blockIdx.x == QKHeads + IndexHeads) {
        int column = threadIdx.x;
        int length = args.sequence_lengths[0];
        int64_t ring = args.requests[0] * 4 + (length - 1) % 4;
        if (column < IndexDim) args.index_ring[ring * IndexDim + column] = args.index_projected[IndexHeads * IndexDim + column];
        if (column < 3) args.ring_positions[ring * 3 + column] = args.positions[(args.position_axes == 1 ? 0 : column) * args.position_axis_stride];
        // A complete group uses the latest BF16 projection as its fourth key.
        qsa_compress_index<true>(args, 0, reduction, normalized);
        __syncthreads();
    } else if (blockIdx.x == QKHeads + IndexHeads + 1) {
        int column = threadIdx.x;
        int64_t slot = args.locations[0];
        BFloat16 value = qsa_fp4_roundtrip(args.projected[QGWidth + QSADim + column]);
        args.value_cache[qsa_cache_offset(slot, column, args.value_page_stride, args.value_token_stride, args.value_dim_stride)] = value;
        __syncthreads();
    }
#endif
    if (!compress_in_writer) {
        // Verify rows may contribute several slots to the same ring.
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 406)) return false;
        for (int row = blockIdx.x; row < args.mix.rows; row += Blocks) {
            qsa_compress_index(args, row, reduction, normalized);
        }
    }
    if constexpr (ColumnTiled) {
        if (blockIdx.x >= QKHeads + IndexHeads) stage_mark(419);
    }
    // In one-row decode the rotary and cache writers occupy the first
    // eight blocks. Use the last four for the independent Post gates.
#ifndef FLASH_QWEN4_HC
    static_assert(QKHeads + IndexHeads <= Blocks - Branches);
    if (args.mix.rows == 1 && args.attention_inject != nullptr) {
        inject_gate_dots(args.mix.normalized, args.attention_inject, args.inject_gates, 1, Blocks - Branches);
    }
#endif
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, compress_in_writer ? 414 : 408)) return false;
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    bool direct_scores = ColumnTiled && args.sequence_lengths[0] <= QSABudget;
    if (!direct_scores && !qsa_index_select<VerifyHeadScores>(args, sort_scores, sort_indices, wave, lane)) return false;
    bool head_scores = VerifyHeadScores && args.sequence_lengths[0] >= QSABlocks * 4;
    int head_group = blockIdx.x * HeadScoreGroups / Blocks;
    int group_first = (head_group * Blocks + HeadScoreGroups - 1) / HeadScoreGroups;
    int group_end = ((head_group + 1) * Blocks + HeadScoreGroups - 1) / HeadScoreGroups;
    int group_blocks = group_end - group_first;
    int group_wave = (threadIdx.x / 64) * group_blocks + blockIdx.x - group_first;
    bool scores_ready = true;
    if (direct_scores) {
        qsa_short_scores(args, lane);
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 420)) return false;
    } else if (head_scores) {
        qsa_head_scores(args, head_group, group_wave, group_blocks * 4, lane);
        scores_ready = qsa_head_scores_ready(args, head_group, group_blocks);
        stage_mark(415);
    } else {
#ifdef FLASH_QWEN4_HC
        // One wave per head in each block reuses the same key across all
        // four waves. Only the selected prefix needs dot products.
        static_assert(QSAHeads == Threads / 64);
        int length = args.sequence_lengths[0];
        int count = min(length / 4, QSATopK) * 4 + length % 4;
        int head = threadIdx.x / 64;
        qsa_head_scores(args, head, blockIdx.x, Blocks, lane, count);
        int padding = count + blockIdx.x * 64 + lane;
        if (padding < QSABudget) args.attention_scores[head * QSABudget + padding] = -INFINITY;
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 411, true)) return false;
#else
        for (int work = wave; work < args.mix.rows * QSAHeads * QSABudget; work += Blocks * 4) {
            int row_head = work / QSABudget;
            int row = row_head / QSAHeads;
            int selected = args.selected[row * QSABudget + work % QSABudget];
            float score = -INFINITY;
            if (selected >= 0) {
                int slot = args.request_tokens[args.requests[row] * args.request_stride + selected];
                score = qsa_attention_dot(args, row_head, slot, lane);
            }
            if (lane == 0) args.attention_scores[work] = score;
        }
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 411)) return false;
#endif
    }
    // Both paths keep native's 64-token split and use the same ordered
    // rescaling of per-split sums. The tiled entry is only used for batch 1.
    if constexpr (ColumnTiled) {
        // Four tiles fill idle CUs at short lengths. At longer lengths,
        // two tiles keep the total below one task per wave in the grid.
        static_assert(QSAHeads * 2 * QSASplits <= Blocks * 4);
        int length = args.sequence_lengths[0];
        int count = min(length / 4, QSATopK) * 4 + length % 4;
        bool four_tiles = count <= QSAMaxFourTileSplits * QSASplit;
        if (four_tiles) qsa_tiled_softmax<4>(args, lane, count);
        else qsa_tiled_softmax<2>(args, lane, count);
        if (!qsa_wait_decode_core(args, QSAHeads * (four_tiles ? 4 : 2))) return false;
#ifdef FLASH_QWEN4_HC
    } else if (args.sequence_lengths[0] <= QSAMaxFourTileSplits * QSASplit) {
        // Short one-row decode has fewer token splits than CUs. Spread the
        // value columns across additional waves and publish at the grid barrier.
        qsa_tiled_softmax<4, false>(args, lane, args.sequence_lengths[0]);
#endif
    } else {
    // Split-K over the selected tokens: one wave per (row, head, QSASplit-token split), spread one
    // task per CU first (b1: 24 waves at 512 tokens, 99 at the 2051-token budget). A lane owns four
    // of the 256 columns, so one 8-byte load covers a token; the former one-wave-per-(row, head, 64
    // columns) loop ran 12 waves that each walked every token with a 2-byte load (254.6 us/layer at
    // b1 512, 2026-11-24).
    //
    // The split is native's Triton BLOCK_N and each wave takes the max over the *prefix* of scores
    // through its own split, which is exactly native's running `max_value` after that block. So the
    // in-order combine below, rescaling by alpha = exp2(previous max - this max), replays native's
    // flash-attention chain block for block instead of inventing a new summation order: taking one
    // global max and adding the partials flat compiled and passed too, but tripled the error against
    // native (core nrmse 5.7e-4 -> 1.6e-3 at length 2048). The prefix max also halves the score reads.
    // Each lane rounds its probability to BF16 before broadcasting it for the multiply.
    // Probabilities are summed unrounded into the
    // normalizer, as native does. The last wave of a (row, head) (atomic counter) runs the combine,
    // so the order is fixed and no extra grid barrier is needed.
        const bool vector_values = args.value_dim_stride == 1 && args.value_token_stride % 4 == 0 && args.value_page_stride % 4 == 0 && (reinterpret_cast<uintptr_t>(args.value_cache) & 7) == 0;
        const int column = lane * 4;
        int first = head_scores ? head_group * QSASplits + group_wave : (threadIdx.x / 64) * Blocks + blockIdx.x;
        int last = head_scores ? (head_group + 1) * QSASplits : args.mix.rows * QSAHeads * QSASplits;
        int stride = head_scores ? group_blocks * 4 : Blocks * 4;
        for (int task = first; scores_ready && task < last; task += stride) {
            int row = task / (QSAHeads * QSASplits);
            int head = task / QSASplits % QSAHeads;
            int split = task % QSASplits;
            int length = args.sequence_lengths[row];
            int count = min(length / 4, QSATopK) * 4 + length % 4;
            int splits = (count + QSASplit - 1) / QSASplit;
            if (split >= splits) continue;
            int start = split * QSASplit;
            int valid = min(QSASplit, count - start);
            const float* scores = args.attention_scores + (int64_t(row) * QSAHeads + head) * QSABudget;
            const int32_t* tokens = args.request_tokens + args.requests[row] * args.request_stride;
            int slot = lane < valid ? tokens[args.selected[row * QSABudget + start + lane]] : 0;
            float maximum = -INFINITY;
            for (int index = lane; index < start + valid; index += 64) {
                float score = head_scores ? __builtin_nontemporal_load(scores + index) : scores[index];
                maximum = fmaxf(maximum, score);
            }
            for (int offset = 32; offset > 0; offset /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
            float probability = 0.0f;
            if (lane < valid) {
                float score = head_scores ? __builtin_nontemporal_load(scores + start + lane) : scores[start + lane];
                probability = exp2f(score - maximum);
            }
            const float rounded_probability = qsa_round(probability);
            float accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            // Stage eight value loads at a time. Keep the outer loop rolled to avoid
            // register spills after hoisting probability rounding. FMA order is unchanged.
#pragma clang loop unroll(disable)
            for (int base = 0; base < QSASplit; base += QSAStage) {
                uint2 raw[QSAStage];
                if (vector_values) {
#pragma unroll
                    for (int token = 0; token < QSAStage; ++token) {
                        int token_slot = __shfl(slot, base + token, 64);
                        raw[token] = base + token < valid ? *reinterpret_cast<const uint2*>(args.value_cache + qsa_cache_offset(token_slot, column, args.value_page_stride, args.value_token_stride, 1)) : make_uint2(0u, 0u);
                    }
                } else {
#pragma unroll
                    for (int token = 0; token < QSAStage; ++token) {
                        int token_slot = __shfl(slot, base + token, 64);
                        uint32_t bits[4] = {0u, 0u, 0u, 0u};
                        if (base + token < valid) {
#pragma unroll
                            for (int part = 0; part < 4; ++part) bits[part] = args.value_cache[qsa_cache_offset(token_slot, column + part, args.value_page_stride, args.value_token_stride, args.value_dim_stride)].data;
                        }
                        raw[token] = make_uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));
                    }
                }
#pragma unroll
                for (int token = 0; token < QSAStage; ++token) {
                    float values[4] = {__uint_as_float(raw[token].x << 16), __uint_as_float(raw[token].x & 0xffff0000u), __uint_as_float(raw[token].y << 16), __uint_as_float(raw[token].y & 0xffff0000u)};
                    float token_probability = __shfl(rounded_probability, base + token, 64);
#pragma unroll
                    for (int part = 0; part < 4; ++part) accumulator[part] = fmaf(token_probability, values[part], accumulator[part]);
                }
            }
            int64_t lists = int64_t(row) * QSAHeads + head;
            int64_t partial = lists * QSASplits + split;
            Float4 values = {accumulator[0], accumulator[1], accumulator[2], accumulator[3]};
            float total = wave_sum(probability);
            *reinterpret_cast<Float4*>(args.partial_values + partial * QSADim + column) = values;
            if (lane == 0) {
                args.partial_normalizers[partial] = total;
                args.partial_maxima[partial] = maximum;
            }
            __threadfence();
            unsigned int arrived = 0;
            if (lane == 0) arrived = atomicAdd(args.split_counters + lists, 1u);
            arrived = __shfl(arrived, 0, 64);
            if (arrived != unsigned(splits - 1)) continue;
            __threadfence();
            // Last arrival: replay native's rescaling chain over the splits in order. Non-temporal
            // loads bypass this CU's L1, which may hold nothing of these lines but must not serve a
            // stale one. The first alpha is exp2(-inf - maximum) = 0, as in native's prologue.
            Float4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
            float normalizer = 0.0f;
            float previous = -INFINITY;
            for (int index = 0; index < splits; ++index) {
                int64_t offset = lists * QSASplits + index;
                float next = __builtin_nontemporal_load(args.partial_maxima + offset);
                float alpha = exp2f(previous - next);
                sum = sum * alpha + __builtin_nontemporal_load(reinterpret_cast<const Float4*>(args.partial_values + offset * QSADim + column));
                normalizer = normalizer * alpha + __builtin_nontemporal_load(args.partial_normalizers + offset);
                previous = next;
            }
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                float attention = qsa_round(sum[part] / normalizer);
                float gate = float(args.projected[row * QKVWidth + head * 2 * QSADim + QSADim + column + part]);
                args.core[lists * QSADim + column + part] = BFloat16(attention * sigmoid(gate));
            }
        }
    }
    if constexpr (!ColumnTiled) {
#ifdef FLASH_QWEN4_HC
        // A block may be computing on multiple waves. Stamp its arrival
        // after the block barrier to keep that work in the compute span.
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 412, true)) return false;
#else
        if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 412)) return false;
#endif
    }
    // Wave-major mapping uses all 80 CUs at batch 1. At batch 2, waves
    // on each CU reuse the same output-weight tiles for both rows.
    constexpr int Core = QSAHeads * QSADim;
    constexpr int Tiles = Hidden / 16;
    for (int task = (threadIdx.x / 64) * Blocks + blockIdx.x; task < args.mix.rows * Tiles; task += Blocks * 4) {
        int row = task / Tiles;
        int tile = task % Tiles;
        int base = tile * 16;
        float value = matvec16_pipelined<Core, Core, 3>(args.core + row * Core, args.output_weight + int64_t(base) * Core);
        if (lane < 16) args.output[row * Hidden + base + lane] = BFloat16(value);
    }
    if (!grid_sync(args.mix.synchronization, args.mix.timeout_ticks, 413)) return false;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(args.executions, 1);
        atomicAdd(args.mix.executions, 1);
    }
    return true;
}

template <bool ColumnTiled>
__global__ __launch_bounds__(Threads, 1) void qsa_attention(QSAArguments args) {
    bool complete = qsa_attention_body<ColumnTiled>(args);
#ifdef FLASH_QWEN4_HC
    if (!complete) __builtin_trap();
#endif
    return;
}

#ifndef FLASH_QWEN4_HC
__global__ __launch_bounds__(Threads, 1) void qsa_verify_head_attention(QSAArguments args) {
    qsa_attention_body<false, true>(args);
    return;
}
#endif

extern "C" int flash_qsa_info(int64_t* result) {
    int occupancy;
    hipError_t status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, qsa_attention<false>, Threads, 0);
    if (status != hipSuccess) return status;
#ifdef FLASH_QWEN4_HC
    result[1] = occupancy;
#else
    int tiled_occupancy;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&tiled_occupancy, qsa_attention<true>, Threads, 0);
    if (status != hipSuccess) return status;
    int head_occupancy;
    status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&head_occupancy, qsa_verify_head_attention, Threads, 0);
    if (status != hipSuccess) return status;
    result[1] = min(min(occupancy, tiled_occupancy), head_occupancy);
#endif
    result[0] = sizeof(QSAArguments);
    return hipSuccess;
}

extern "C" int flash_qsa(QSAArguments* args, void* stream) {
    if (args->mix.rows < 1 || args->mix.rows > MaxRows || (args->position_axes != 1 && args->position_axes != 3)) return hipErrorInvalidValue;
    int64_t lists = args->qsa_lists;
    if (lists < 1 || lists > QSAChunkLists || (lists & (lists - 1)) != 0) return hipErrorInvalidValue;
    if (args->context_limit < 1 || args->context_limit > lists * QSABlocks * 4 || args->request_stride < args->context_limit) return hipErrorInvalidValue;
    void* arguments[] = {args};
#ifdef FLASH_QWEN4_HC
    if (args->mix.rows != 1 || args->verify_requests != 0 || args->attention_inject != nullptr) return hipErrorInvalidValue;
#else
    if (args->mix.rows == 1 && args->value_dim_stride != 1) {
        return launch_cooperative(reinterpret_cast<const void*>(qsa_attention<true>), arguments, stream);
    }
    if (args->verify_requests == 1 && args->mix.rows == HeadScoreRows && args->context_limit >= QSABlocks * 4) {
        return launch_cooperative(reinterpret_cast<const void*>(qsa_verify_head_attention), arguments, stream);
    }
#endif
    return launch_cooperative(reinterpret_cast<const void*>(qsa_attention<false>), arguments, stream);
}
