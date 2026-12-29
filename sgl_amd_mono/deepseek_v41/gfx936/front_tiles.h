// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "attention_cache.h"

namespace dsv41_gfx936::front {

constexpr int Hidden = 5120, QRank = 1280, HeadDim = 512, Latent = QRank + HeadDim;
constexpr int MaxHeads = 64;
constexpr float NormEps = 1e-20f;
constexpr int DSparkRows = 6;

struct Args {
    const bf16* input;
    Projection wqa, wkv, wqb;
    const bf16 *q_norm, *kv_norm;
    bf16 *q, *kv, *qr, *qkv_raw;
    const int8_t* input_q;
    const float* input_scale;
    int8_t *input_scratch, *qr_q;
    float *input_scale_scratch, *qr_scale;
    int tokens, query_rows;
    bool ties_to_even;
    bool scale_product_first;
    bool lightop_rms_quant;
    int64_t* timeline;
    SwaStore swa;
};

template <int N, bool LightOp = false>
__device__ void rms_norm(const bf16* x, const bf16* weights, bf16* out) {
    __shared__ float wave_sums[Threads / 64];
    int tid = threadIdx.x;
    float sum = 0.0f;
    if constexpr (LightOp) {
        // LightOp's 256-thread kernel assigns one contiguous eight-element vector to each lane.
        static_assert(N % 8 == 0 && N / 8 <= Threads);
        if (tid < N / 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float value = static_cast<float>(x[tid * 8 + i]);
                sum = __fadd_rn(sum, __fmul_rn(value, value));
            }
        }
    } else {
        for (int i = tid; i < N; i += Threads) {
            const float value = static_cast<float>(x[i]);
            sum = fmaf(value, value, sum);
        }
    }
    sum = sum_lanes<64>(sum);
    if (tid % 64 == 0) wave_sums[tid / 64] = sum;
    __syncthreads();
    float inv;
    if constexpr (LightOp) {
        sum = (wave_sums[0] + wave_sums[2]) + (wave_sums[1] + wave_sums[3]);
        inv = rsqrtf(sum / static_cast<float>(N) + NormEps);
    } else {
        sum = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
        inv = rsqrtf(sum * (1.0f / N) + NormEps);
    }
    for (int i = tid; i < N; i += Threads)
        out[i] = static_cast<bf16>((static_cast<float>(x[i]) * inv) * static_cast<float>(weights[i]));
    return;
}

using Int4 = int __attribute__((ext_vector_type(4)));
constexpr int WaveSize = 64;
constexpr int MatrixColumns = 16;
constexpr int MatrixGroups = WaveSize / MatrixColumns;

template <int K, int SplitK, int Tokens, int Tiles>
__device__ void verify_dots(const Projection& projection, int tile_channel, const int8_t* input,
                            int wave_lane, int slice, Int4 (&sums)[Tiles]) {
    constexpr int Words = K / sizeof(I8x16);
    static_assert(K % (SplitK * MatrixGroups * sizeof(I8x16)) == 0);
    const int column = wave_lane % MatrixColumns;
    const int group = wave_lane / MatrixColumns;
    const auto* weights = static_cast<const I8x16*>(projection.weight) + (tile_channel + column) * Words;
    const auto* inputs = reinterpret_cast<const I8x16*>(input) + (column < Tokens ? column : 0) * Words;
    // Keep the next K stripe in flight while this wave consumes the current one.
    struct Stripe { I8x16 x, w[Tiles]; };
    const auto load = [&](int word) {
        Stripe s;
        s.x = inputs[word];
#pragma unroll
        for (int i = 0; i < Tiles; ++i) s.w[i] = weights[i * MatrixColumns * Words + word];
        return s;
    };
    const int first = slice * (Words / SplitK) + group;
    Stripe next = load(first);
#pragma unroll (Tiles == 1 ? 8 : 4)
    for (int k = 0; k < Words / SplitK; k += MatrixGroups) {
        const Stripe s = next;
        if (k + MatrixGroups < Words / SplitK) next = load(first + k + MatrixGroups);
#pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            sums[i] = __builtin_hcu_mmac_i32_16x16x32_i8(s.w[i].lo, s.x.lo, sums[i]);
            sums[i] = __builtin_hcu_mmac_i32_16x16x32_i8(s.w[i].hi, s.x.hi, sums[i]);
        }
    }
}

template <bool Rope, int Tokens>
__device__ void store_verify_tile(const Projection& projection, int tile_channel,
                                  const float* input_scales, bf16* output, int output_stride,
                                  int wave_lane, Int4 accumulators, bool scale_product_first,
                                  const SwaStore* swa = nullptr) {
    const int column = wave_lane % MatrixColumns;
    const int group = wave_lane / MatrixColumns;
    const float weight_scale = static_cast<const float*>(projection.scale)[tile_channel + column];
    // Each lane owns one output channel and four rows spaced four apart.
#pragma unroll
    for (int i = 0; i < MatrixGroups; ++i) {
        const int token = group + i * MatrixGroups;
        if (token < Tokens) {
            const float dot = accumulators[i];
            const float input_scale = input_scales[token];
            const float value = scale_product_first ? dot * (input_scale * weight_scale)
                                                    : (dot * input_scale) * weight_scale;
            bf16 result = static_cast<bf16>(value);
            if constexpr (Rope) {
                const int query_column = tile_channel + column;
                if (query_column % HeadDim >= NopeDim)
                    result = rope_query(*swa, result, token, query_column);
            }
            output[token * output_stride + column] = result;
        }
    }
}

template <int K, int Tiles, bool Rope, int Tokens = DSparkRows>
__device__ void project_verify_tiles(const Projection& projection, int tile_channel,
                                     const int8_t* input, const float* input_scales, bf16* output,
                                     int output_stride, int wave_lane, bool scale_product_first,
                                     const SwaStore& swa) {
    Int4 sums[Tiles]{};
    verify_dots<K, 1, Tokens>(projection, tile_channel, input, wave_lane, 0, sums);
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        const int offset = i * MatrixColumns;
        store_verify_tile<Rope, Tokens>(projection, tile_channel + offset, input_scales, output + offset,
                                output_stride, wave_lane, sums[i], scale_product_first, &swa);
    }
}

// A WQ_B wave can keep its leading K stripes in registers while the Q
// latent is being produced. Peers preload both halves in separate gaps.
template <int Cached>
struct QueryWeights {
    static constexpr int Words = QRank / sizeof(I8x16);
    static constexpr int Stripes = Words / MatrixGroups;
    static_assert(Cached <= Stripes);
    I8x16 packs[Cached];

    template <int Begin = 0, int End = Cached>
    __device__ void prefetch(Projection w, int col) {
        static_assert(0 <= Begin && Begin < End && End <= Cached);
        const int lane = threadIdx.x % WaveSize;
        const auto* weights = static_cast<const I8x16*>(w.weight) + (col + lane % MatrixColumns) * Words;
#pragma unroll
        for (int i = Begin; i < End; ++i)
            packs[i] = weights[i * MatrixGroups + lane / MatrixColumns];
    }

    template <int Tokens>
    __device__ Int4 project(Projection w, int col, const int8_t* input) const {
        const int lane = threadIdx.x % WaveSize, group = lane / MatrixColumns, row = lane % MatrixColumns;
        const auto* in = reinterpret_cast<const I8x16*>(input) + (row < Tokens ? row : 0) * Words;
        const auto* weights = static_cast<const I8x16*>(w.weight) + (col + row) * Words;
        Int4 sum{};
#pragma unroll
        for (int i = 0; i < Stripes; ++i) {
            const auto x = in[i * MatrixGroups + group];
            const auto a = i < Cached ? packs[i] : weights[i * MatrixGroups + group];
            sum = __builtin_hcu_mmac_i32_16x16x32_i8(a.lo, x.lo, sum);
            sum = __builtin_hcu_mmac_i32_16x16x32_i8(a.hi, x.hi, sum);
        }
        return sum;
    }
};

template <int M>
__device__ inline void query_group(int rank, int tile, Projection w, const int8_t* qr, const float* scale,
                                   bf16* output, const SwaStore& swa) {
    constexpr int Columns = MaxHeads * HeadDim;
    const int col = rank * (Columns / 8) + tile * MatrixColumns;
    project_verify_tiles<QRank, 1, true, M>(
        w, col, qr, scale, output + col, Columns, threadIdx.x % WaveSize, M != 1, swa);
}

template <int M>
__device__ inline void query_tiles(const Args& f, int wave, bool score) {
    if (score || wave < 128) {
        const int c = wave * 7 * MatrixColumns;
        project_verify_tiles<QRank, 7, true, M>(
            f.wqb, c, f.qr_q, f.qr_scale, f.q + c, f.query_rows, threadIdx.x % 64, f.scale_product_first, f.swa);
    } else {
        const int c = (128 + wave * 6) * MatrixColumns;
        project_verify_tiles<QRank, 6, true, M>(
            f.wqb, c, f.qr_q, f.qr_scale, f.q + c, f.query_rows, threadIdx.x % 64, f.scale_product_first, f.swa);
    }
}

template <int CTAs, int Tokens>
__device__ inline void project_a_tiles(Projection wqa, Projection wkv, const int8_t* input,
                                       const float* scale, bf16* output, bool scale_product_first) {
    // Pair two waves per output tile and fold their INT32 sums in LDS.
    constexpr int WavesPerTile = 2;
    static_assert(CTAs * (Threads / WaveSize / WavesPerTile) * MatrixColumns >= Latent);
    const int local_wave = threadIdx.x / WaveSize, lane = threadIdx.x % WaveSize;
    const int tile_slot = local_wave / WavesPerTile, slice = local_wave % WavesPerTile;
    const int output_channel = (blockIdx.x + tile_slot * CTAs) * MatrixColumns;
    const bool kv = output_channel >= QRank;
    const Projection projection = kv ? wkv : wqa;
    const int channel = kv ? output_channel - QRank : output_channel;
    __shared__ Int4 partial[Threads / WavesPerTile];
    const int i = tile_slot * WaveSize + lane;
    Int4 dot[1]{};
    if (output_channel < Latent) {
        verify_dots<Hidden, WavesPerTile, Tokens>(projection, channel, input, lane, slice, dot);
        if (slice == 0) partial[i] = dot[0];
    }
    __syncthreads();
    if (slice == 1 && output_channel < Latent) {
        store_verify_tile<false, Tokens>(projection, channel, scale, output + output_channel,
                                         Latent, lane, partial[i] + dot[0], scale_product_first);
    }
}

// Peers issue the weight reads before the owner's normalized input arrives.
template <int Shards, int Tokens>
struct QkvShard {
    static constexpr int Query = QRank / Shards, KeyValue = HeadDim / Shards;
    static constexpr int Packs = Hidden / sizeof(I8x16), Waves = Threads / WaveSize;
    static constexpr int Step = Tokens == 1 ? WaveSize : MatrixGroups;
    static constexpr int Stripes = Tokens == 1 ? Packs / WaveSize : Packs / (2 * Waves * Step);
    static_assert(Tokens == 1 || (Tokens == 6 && Packs % (2 * Waves * Step) == 0));
    static_assert(QRank % Shards == 0 && HeadDim % Shards == 0 && Packs % WaveSize == 0);
    static_assert(2 * Blocks <= Query + KeyValue && Query + KeyValue <= 3 * Blocks);

    int index = -1;
    float weight_scale;
    I8x16 packs[Stripes]{};

    __device__ QkvShard(Projection wqa, Projection wkv, int rank, bool reserve_first_wave = false) {
        const int lane = threadIdx.x % WaveSize, wave = threadIdx.x / WaveSize;
        const int stripe = Tokens == 1 ? wave - int(reserve_first_wave) : lane % MatrixColumns / 2;
        const int local = int(blockIdx.x) + stripe * Blocks;
        if (stripe < 0 || local >= Query + KeyValue) return;
        const bool kv = local >= Query;
        const auto projection = kv ? wkv : wqa;
        const int channel = kv ? rank * KeyValue + local - Query : rank * Query + local;
        const auto* weights = static_cast<const I8x16*>(projection.weight) + channel * Packs;
        index = (kv ? QRank : 0) + channel;
        weight_scale = static_cast<const float*>(projection.scale)[channel];
        const int start = Tokens == 1 ? lane : (wave * 2 + lane % 2) * Stripes * Step + lane / MatrixColumns;
#pragma unroll
        for (int i = 0; i < Stripes; ++i) packs[i] = weights[i * Step + start];
    }

    template <bool Peer = false>
    __device__ void project(const int8_t* input, const float* scale, bf16* output) const {
        const auto* xq = reinterpret_cast<const I8x16*>(input);
        const int lane = threadIdx.x % WaveSize;
        if constexpr (Tokens == 1) {
            if (index < 0) return;
            int acc = 0;
#pragma unroll
            for (int i = 0; i < Stripes; ++i) {
                const auto w = packs[i], x = xq[i * WaveSize + lane];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc = __builtin_amdgcn_sdot4(w[j], x[j], acc, false);
            }
            const float dot = sum_lanes<WaveSize>(acc);
            if (lane == 0) {
                output[index] = bf16((dot * scale[0]) * weight_scale);
                if constexpr (Peer) __threadfence_system();
            }
        } else {
            // A CTA owns two or three channels. Pair adjacent MMAC columns
            // and rows for two K stripes and sum the two diagonal results.
            const int col = lane % MatrixColumns, depth = lane / MatrixColumns;
            const int wave = threadIdx.x / WaveSize;
            const int start = (wave * 2 + lane % 2) * Stripes * Step + depth;
            const int token = col / 2;
            Int4 acc{};
#pragma unroll
            for (int i = 0; i < Stripes; ++i) {
                const auto x = token < Tokens ? xq[token * Packs + start + i * Step] : I8x16{};
                acc = __builtin_hcu_mmac_i32_16x16x32_i8(packs[i].lo, x.lo, acc);
                acc = __builtin_hcu_mmac_i32_16x16x32_i8(packs[i].hi, x.hi, acc);
            }
            __shared__ int partial[Waves - 1][3][Tokens];
            const bool writer = index >= 0 && !(col & 1) && !(depth & 1);
#pragma unroll
            for (int i = 0; i < Tokens / 2; ++i) {
                acc[i] += __shfl_xor(acc[i], MatrixColumns + 1);
                if (writer && wave) partial[wave - 1][col / 2][2 * i + depth / 2] = acc[i];
            }
            __syncthreads();
            if (!writer || wave) return;
#pragma unroll
            for (int i = 0; i < Tokens / 2; ++i) {
                const int t = 2 * i + depth / 2;
                int dot = acc[i];
#pragma unroll
                for (int w = 0; w < Waves - 1; ++w) dot += partial[w][col / 2][t];
                output[t * Latent + index] = bf16(dot * (scale[t] * weight_scale));
            }
            if constexpr (Peer) __threadfence_system();
        }
    }
};

// A decode row fits in 160 packs. Keep the rounded BF16 values in registers
// across the INT8 reduction, preserving LightOp's RMS and scale order.
__device__ inline void decode_latent(const Args& f, int token) {
    constexpr int Width = 8, Packs = QRank / Width;
    static_assert(QRank % Width == 0 && Packs <= Threads);
    using Values = bf16 __attribute__((ext_vector_type(Width)));
    using Bytes = int8_t __attribute__((ext_vector_type(Width)));
    const int tid = threadIdx.x;
    const auto x = tid < Packs ? reinterpret_cast<const Values*>(f.qkv_raw + token * Latent)[tid] : Values{};
    const auto w = tid < Packs ? reinterpret_cast<const Values*>(f.q_norm)[tid] : Values{};
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Width; ++i)
        sum = __fadd_rn(sum, __fmul_rn(float(x[i]), float(x[i])));
    sum = sum_lanes<WaveSize>(sum);
    __shared__ float parts[Threads / WaveSize];
    if (tid % WaveSize == 0) parts[tid / WaveSize] = sum;
    __syncthreads();
    const float norm = (parts[0] + parts[2]) + (parts[1] + parts[3]);
    const float inv = rsqrtf(norm / float(QRank) + NormEps);
    Values y;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < Width; ++i) {
        y[i] = bf16((float(x[i]) * inv) * float(w[i]));
        amax = fmaxf(amax, fabsf(float(y[i])));
    }
    if (tid < Packs) reinterpret_cast<Values*>(f.qr + token * QRank)[tid] = y;
    amax = row_max(amax);
    if (tid == 0) f.qr_scale[token] = amax / 127.f;
    if (tid < Packs) {
        Bytes q;
#pragma unroll
        for (int i = 0; i < Width; ++i)
            q[i] = quantized_byte(float(y[i]) * (127.f / amax), true);
        reinterpret_cast<Bytes*>(f.qr_q + token * QRank)[tid] = q;
    }
}

template <int CTAs = Blocks, int Tokens = DSparkRows>
__device__ inline void project_a(const Args& a, bool matrix_verify) {
    if (matrix_verify) {
        project_a_tiles<CTAs, Tokens>(a.wqa, a.wkv, a.input_q, a.input_scale, a.qkv_raw, a.scale_product_first);
    } else {
        const int lane = threadIdx.x % Lanes, row = blockIdx.x * Rows + threadIdx.x / Lanes;
        for (int i = row; i < a.tokens * Latent; i += CTAs * Rows) {
            const int token = i / Latent, channel = i % Latent;
            const bool kv = channel >= QRank;
            float value = project<false, Hidden>(kv ? a.wkv : a.wqa, kv ? channel - QRank : channel,
                                                 a.input_q + token * Hidden, a.input_scale[token],
                                                 lane, a.scale_product_first);
            if (lane == 0) a.qkv_raw[i] = static_cast<bf16>(value);
        }
    }
}

template <bool FusedSwa>
__device__ inline void latent(const Args& a) {
    const int block = blockIdx.x;
    for (int task = block; task < 2 * a.tokens; task += Blocks) {
        const int token = task / 2;
        const bf16* raw = a.qkv_raw + token * Latent;
        if (task % 2 == 0) {
            bf16* qr = a.qr + token * QRank;
            if (a.lightop_rms_quant)
                rms_norm<QRank, true>(raw, a.q_norm, qr);
            else
                rms_norm<QRank>(raw, a.q_norm, qr);
            __syncthreads();
            if (a.lightop_rms_quant)
                quantize_row<QRank>(qr, a.qr_q + token * QRank, a.qr_scale + token, a.ties_to_even);
            else
                quantize(qr, a.qr_q + token * QRank, QRank, a.qr_scale + token, a.ties_to_even);
        } else {
            if constexpr (FusedSwa)
                write_swa(a.swa, token, raw + QRank, a.kv_norm);
            else if (a.kv)
                rms_norm<HeadDim>(raw + QRank, a.kv_norm, a.kv + token * HeadDim);
        }
        __syncthreads();
    }
}

template <bool FusedSwa>
__device__ inline void project_b(const Args& a, bool matrix_verify) {
    const int block = blockIdx.x, lane = threadIdx.x % Lanes;
    const int row = block * Rows + threadIdx.x / Lanes;
    // Distribute the final group of wq_b tiles across CUs.
    const int wave = (threadIdx.x / WaveSize) * Blocks + block;
    const int wave_lane = threadIdx.x % WaveSize;
    constexpr int WaveCount = Blocks * (Threads / WaveSize);
    if (matrix_verify) {
        constexpr int TilesPerWave = 4;
        constexpr int ChannelsPerWave = TilesPerWave * MatrixColumns;
        static_assert(HeadDim % ChannelsPerWave == 0);
        for (int channel = wave * ChannelsPerWave; channel < a.query_rows;
             channel += WaveCount * ChannelsPerWave) {
            project_verify_tiles<QRank, TilesPerWave, FusedSwa>(
                a.wqb, channel, a.qr_q, a.qr_scale, a.q + channel, a.query_rows, wave_lane,
                a.scale_product_first, a.swa);
        }
    } else {
        for (int i = row; i < a.tokens * a.query_rows; i += Blocks * Rows) {
            const int token = i / a.query_rows;
            float value = project<false, QRank>(a.wqb, i % a.query_rows,
                                                a.qr_q + token * QRank, a.qr_scale[token],
                                                lane, a.scale_product_first);
            if (lane == 0) a.q[i] = static_cast<bf16>(value);
        }
    }
}

}  // namespace dsv41_gfx936::front
