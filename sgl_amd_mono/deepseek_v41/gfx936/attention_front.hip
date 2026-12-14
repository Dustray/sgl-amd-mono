// SPDX-License-Identifier: Apache-2.0
// K1 projections for the channel-INT8 checkpoint.
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <array>
#include <chrono>
#include <hip/hip_cooperative_groups.h>
#include <optional>
#include <string_view>
#include <torch/library.h>

#include "attention_cache.h"
#include "device.h"

namespace {

using namespace dsv41_gfx936;
constexpr int Hidden = 5120, QRank = 1280, HeadDim = 512, Latent = QRank + HeadDim;
constexpr int MaxHeads = 64;
constexpr float NormEps = 1e-20f;
constexpr int Stages = 4;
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

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
constexpr int WaveSize = 64;
constexpr int MatrixColumns = 16, MatrixDepth = 32;
constexpr int MatrixGroups = WaveSize / MatrixColumns;

template <int K, int SplitK>
__device__ Int4 verify_tile_dot(const Projection& projection, int tile_channel,
                               const int8_t* input, int wave_lane, int slice) {
    static_assert(K % (SplitK * MatrixDepth) == 0);
    constexpr int SliceWords = K / (8 * SplitK);
    const int column = wave_lane % MatrixColumns;
    const int group = wave_lane / MatrixColumns;
    const auto* weights = reinterpret_cast<const Int2*>(
        static_cast<const int8_t*>(projection.weight) + (tile_channel + column) * K);
    const auto* inputs = reinterpret_cast<const Int2*>(
        input + (column < DSparkRows ? column : 0) * K);
    Int4 accumulators{};
    for (int k = group; k < SliceWords; k += MatrixDepth / 8) {
        const int word = slice * SliceWords + k;
        const Int2 w = weights[word];
        const Int2 x = column < DSparkRows ? inputs[word] : Int2{};
        accumulators = __builtin_hcu_mmac_i32_16x16x32_i8(w, x, accumulators);
    }
    return accumulators;
}

template <bool Rope = false>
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
        if (token < DSparkRows) {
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

template <int K, int Tiles, bool Rope>
__device__ void project_verify_tiles(const Projection& projection, int tile_channel,
                                     const int8_t* input, const float* input_scales, bf16* output,
                                     int output_stride, int wave_lane, bool scale_product_first,
                                     const SwaStore& swa) {
    const int column = wave_lane % MatrixColumns;
    const int group = wave_lane / MatrixColumns;
    const auto* weights = reinterpret_cast<const Int2*>(
        static_cast<const int8_t*>(projection.weight) + (tile_channel + column) * K);
    const auto* inputs = reinterpret_cast<const Int2*>(
        input + (column < DSparkRows ? column : 0) * K);
    // Reuse the activation fragment across several output tiles before advancing K.
    Int4 sums[Tiles]{};
    for (int k = group; k < K / 8; k += MatrixDepth / 8) {
        const Int2 x = column < DSparkRows ? inputs[k] : Int2{};
#pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            const Int2 w = weights[i * MatrixColumns * K / 8 + k];
            sums[i] = __builtin_hcu_mmac_i32_16x16x32_i8(w, x, sums[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        const int offset = i * MatrixColumns;
        store_verify_tile<Rope>(projection, tile_channel + offset, input_scales, output + offset,
                                output_stride, wave_lane, sums[i], scale_product_first, &swa);
    }
}

template <bool Profile, bool FusedSwa = false>
__global__ __launch_bounds__(Threads) void attention_front_kernel(Args a) {
    const auto grid = cooperative_groups::this_grid();
    const int block = blockIdx.x, lane = threadIdx.x % Lanes;
    const int row = block * Rows + threadIdx.x / Lanes;
    // Distribute the final group of wq_b tiles across CUs.
    const int wave = (threadIdx.x / WaveSize) * Blocks + block;
    const int wave_lane = threadIdx.x % WaveSize;
    constexpr int WaveCount = Blocks * (Threads / WaveSize);
    const uintptr_t projection_addresses = reinterpret_cast<uintptr_t>(a.input_q) |
        reinterpret_cast<uintptr_t>(a.wqa.weight) | reinterpret_cast<uintptr_t>(a.wkv.weight) |
        reinterpret_cast<uintptr_t>(a.wqb.weight);
    const bool matrix_verify = FusedSwa || (a.tokens == DSparkRows && projection_addresses % alignof(Int2) == 0);
    begin_timeline<Profile, Stages>(a.timeline);
    if (a.input_scratch) {
        for (int token = block; token < a.tokens; token += Blocks) {
            quantize(a.input + token * Hidden, a.input_scratch + token * Hidden,
                     Hidden, a.input_scale_scratch + token, a.ties_to_even, a.lightop_rms_quant);
            __syncthreads();
        }
    }
    if (Profile || a.input_scratch)
        stage_barrier<Profile, Stages>(a.timeline, 0, grid);

    if (matrix_verify) {
        // Pair two waves per output tile and fold their INT32 sums in LDS.
        constexpr int WavesPerTile = 2;
        const int local_wave = threadIdx.x / WaveSize;
        const int tile_slot = local_wave / WavesPerTile;
        const int slice = local_wave % WavesPerTile;
        const int channel = (block + tile_slot * Blocks) * MatrixColumns;
        const bool kv = channel >= QRank;
        const auto& projection = kv ? a.wkv : a.wqa;
        const int weight_channel = kv ? channel - QRank : channel;
        __shared__ Int4 partial[Threads / WavesPerTile];
        const int i = tile_slot * WaveSize + wave_lane;
        Int4 dot{};
        if (channel < Latent) {
            dot = verify_tile_dot<Hidden, WavesPerTile>(projection, weight_channel, a.input_q,
                                                       wave_lane, slice);
            if (slice == 0) partial[i] = dot;
        }
        __syncthreads();
        if (slice == 1 && channel < Latent) {
            store_verify_tile(projection, weight_channel, a.input_scale, a.qkv_raw + channel,
                              Latent, wave_lane, partial[i] + dot, a.scale_product_first);
        }
    } else {
        for (int i = row; i < a.tokens * Latent; i += Blocks * Rows) {
            const int token = i / Latent, channel = i % Latent;
            const bool kv = channel >= QRank;
            float value = project<false, Hidden>(kv ? a.wkv : a.wqa, kv ? channel - QRank : channel,
                                                 a.input_q + token * Hidden, a.input_scale[token],
                                                 lane, a.scale_product_first);
            if (lane == 0) a.qkv_raw[i] = static_cast<bf16>(value);
        }
    }
    stage_barrier<Profile, Stages>(a.timeline, 1, grid);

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
            quantize(qr, a.qr_q + token * QRank, QRank, a.qr_scale + token,
                     a.ties_to_even, a.lightop_rms_quant);
        } else {
            if constexpr (FusedSwa)
                write_swa(a.swa, token, raw + QRank, a.kv_norm);
            else if (a.kv)
                rms_norm<HeadDim>(raw + QRank, a.kv_norm, a.kv + token * HeadDim);
        }
        __syncthreads();
    }
    stage_barrier<Profile, Stages>(a.timeline, 2, grid);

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
    end_timeline<Profile, Stages>(a.timeline);
    return;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> attention_front(
    const at::Tensor& x, at::TensorList weights, at::TensorList scales,
    const at::Tensor& q_norm, const at::Tensor& kv_norm,
    const std::optional<at::Tensor>& timeline, bool raw_qkv,
    const std::optional<at::Tensor>& xq, const std::optional<at::Tensor>& xscale,
    bool ties_to_even, bool scale_product_first, bool lightop_rms_quant,
    const std::optional<at::Tensor>& positions, const std::optional<at::Tensor>& frequencies,
    const std::optional<at::Tensor>& swa_cache, const std::optional<at::Tensor>& swa_slots,
    int64_t page_size, const std::optional<at::Tensor>& q_output) {
    TORCH_CHECK(x.is_cuda(), "DeepSeek V4.1 gfx936 K1 requires HIP tensors");
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.sizes() == shape &&
                    t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0,
                    "DeepSeek V4.1 gfx936 K1 expected contiguous ", dtype, " ", shape,
                    " on ", x.device(), ", got ", t.scalar_type(), " ", t.sizes(), " on ", t.device());
    };
    TORCH_CHECK(weights.size() == 3 && scales.size() == 3, "Expected wq_a, wkv, wq_b");
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(0) <= INT32_MAX / (MaxHeads * HeadDim),
                "Invalid DeepSeek V4.1 gfx936 K1 input row count");
    const int tokens = x.size(0);
    check(x, at::kBFloat16, {tokens, Hidden});
    TORCH_CHECK(xq.has_value() == xscale.has_value(), "Expected activation INT8 and scale together");
    if (xq) {
        check(*xq, at::kChar, {tokens, Hidden});
        check(*xscale, at::kFloat, {tokens, 1});
    }
    check(q_norm, at::kBFloat16, {QRank});
    check(kv_norm, at::kBFloat16, {HeadDim});
    if (timeline) check(*timeline, at::kLong, {Blocks, 1 + 2 * Stages});
    TORCH_CHECK(weights[2].dim() == 2 && weights[2].size(0) % HeadDim == 0 &&
                weights[2].size(0) >= HeadDim && weights[2].size(0) <= MaxHeads * HeadDim,
                "Invalid DeepSeek V4.1 gfx936 K1 local query head count");
    const int query_rows = weights[2].size(0);
    const int ns[] = {QRank, HeadDim, query_rows};
    constexpr int ks[] = {Hidden, Hidden, QRank};
    Projection p[3];
    for (int i = 0; i < 3; ++i) {
        check(weights[i], at::kChar, {ns[i], ks[i]});
        check(scales[i], at::kFloat, {ns[i]});
        p[i] = {weights[i].data_ptr(), scales[i].data_ptr()};
    }

    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, x.get_device()));
    TORCH_CHECK(std::string_view(properties.gcnArchName).substr(0, 6) == "gfx936" &&
                properties.multiProcessorCount == Blocks && properties.cooperativeLaunch,
                "DeepSeek V4.1 K1 requires gfx936 with 80 CUs and cooperative launch");
    const std::array<int64_t, 3> q_shape{tokens, query_rows / HeadDim, HeadDim};
    if (q_output) check(*q_output, at::kBFloat16, q_shape);
    auto q = q_output ? *q_output : at::empty(q_shape, x.options());
    SwaStore swa{};
    if (swa_cache) {
        TORCH_CHECK(raw_qkv && tokens == DSparkRows && positions && frequencies && swa_slots,
                    "Fused SWA requires six verify rows and positions, frequencies and slots");
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(p[0].weight) |
            reinterpret_cast<uintptr_t>(p[1].weight) | reinterpret_cast<uintptr_t>(p[2].weight) |
            (xq ? reinterpret_cast<uintptr_t>(xq->data_ptr()) : 0);
        TORCH_CHECK(addresses % alignof(Int2) == 0, "Fused SWA requires aligned MMAC operands");
        TORCH_CHECK(positions->scalar_type() == at::kLong || positions->scalar_type() == at::kInt,
                    "Fused SWA requires int32 or int64 positions");
        check(*positions, positions->scalar_type(), {tokens});
        check(*swa_slots, at::kInt, {tokens});
        TORCH_CHECK(frequencies->dim() == 2 && frequencies->size(0) <= INT32_MAX,
                    "Invalid fused SWA frequencies");
        check(*frequencies, at::kFloat, {frequencies->size(0), RopeDim});
        TORCH_CHECK(page_size > 0 && page_size <= 256 && swa_cache->dim() == 2 &&
                    swa_cache->size(0) <= INT32_MAX, "Invalid fused SWA cache geometry");
        const auto page_bytes = (page_size * (CacheDataBytes + CacheScaleBytes) + CacheDataBytes - 1)
                                / CacheDataBytes * CacheDataBytes;
        check(*swa_cache, at::kByte, {swa_cache->size(0), page_bytes});
        swa = {positions->data_ptr(), frequencies->data_ptr<float>(), swa_slots->data_ptr<int32_t>(),
               swa_cache->data_ptr<uint8_t>(), swa_cache->stride(0),
               static_cast<int>(swa_cache->size(0)), static_cast<int>(page_size),
               static_cast<int>(frequencies->size(0)), positions->scalar_type() == at::kLong};
    }
    auto raw = at::empty({tokens, Latent}, x.options());
    auto kv = raw_qkv ? raw : at::empty({tokens, HeadDim}, x.options());
    auto qr = at::empty({tokens, QRank}, x.options());
    const int input_cols = xq ? 0 : Hidden;
    auto quantized = at::empty({tokens, input_cols + QRank}, x.options().dtype(at::kChar));
    auto scale = at::empty({tokens, xscale ? 1 : 2}, x.options().dtype(at::kFloat));
    auto* q_scratch = quantized.data_ptr<int8_t>();
    auto* s_scratch = scale.data_ptr<float>();
    Args args{
        static_cast<const bf16*>(x.data_ptr()), p[0], p[1], p[2],
        static_cast<const bf16*>(q_norm.data_ptr()), static_cast<const bf16*>(kv_norm.data_ptr()),
        static_cast<bf16*>(q.data_ptr()), raw_qkv ? nullptr : static_cast<bf16*>(kv.data_ptr()),
        static_cast<bf16*>(qr.data_ptr()), static_cast<bf16*>(raw.data_ptr()),
        xq ? xq->data_ptr<int8_t>() : q_scratch, xscale ? xscale->data_ptr<float>() : s_scratch,
        xq ? nullptr : q_scratch, q_scratch + tokens * input_cols,
        xscale ? nullptr : s_scratch, s_scratch + (xscale ? 0 : tokens), tokens, query_rows,
        ties_to_even, scale_product_first, lightop_rms_quant,
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        swa,
    };
    void* parameters[] = {&args};
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.get_device()).stream();
    auto kernel = swa_cache ? (timeline ? attention_front_kernel<true, true> : attention_front_kernel<false, true>)
                            : (timeline ? attention_front_kernel<true> : attention_front_kernel<false>);
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), parameters, stream));
    return {q, kv, qr};
}

__global__ void sample_wall_clock_kernel(int64_t* sample) {
    *sample = wall_clock64();
}

std::tuple<int64_t, int64_t, int64_t> sample_wall_clock(const at::Tensor& sample, const at::Tensor& host) {
    TORCH_CHECK(sample.is_cuda() && sample.scalar_type() == at::kLong && sample.numel() == 1,
                "K1 clock sampling requires one HIP int64 element");
    TORCH_CHECK(host.device().is_cpu() && host.is_pinned() && host.scalar_type() == at::kLong &&
                host.numel() == 1, "K1 clock sampling requires one pinned host int64 element");
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(sample.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(sample.get_device()).stream();
    auto* device_tick = sample.data_ptr<int64_t>();
    auto* host_tick = host.data_ptr<int64_t>();
    auto now = [] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const auto start = now();
    hipLaunchKernelGGL(sample_wall_clock_kernel, dim3(1), dim3(1), 0, stream, device_tick);
    C10_HIP_CHECK(hipGetLastError());
    C10_HIP_CHECK(hipMemcpyAsync(host_tick, device_tick, sizeof(int64_t), hipMemcpyDeviceToHost, stream));
    C10_HIP_CHECK(hipStreamSynchronize(stream));
    return {start, now(), *host_tick};
}

}  // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("attention_front(Tensor x, Tensor[] weights, Tensor[] scales, Tensor q_norm, Tensor kv_norm, "
          "Tensor(a!)? timeline=None, bool raw_qkv=False, Tensor? xq=None, Tensor? xscale=None, "
          "bool ties_to_even=False, bool scale_product_first=False, bool lightop_rms_quant=False, "
          "Tensor? positions=None, Tensor? frequencies=None, Tensor(b!)? swa_cache=None, "
          "Tensor? swa_slots=None, int page_size=0, Tensor(c!)? q_output=None) "
          "-> (Tensor(c!), Tensor, Tensor)");
    m.impl("attention_front", at::kCUDA, &attention_front);
    m.def("sample_wall_clock(Tensor(a!) sample, Tensor(b!) host) -> (int, int, int)");
    m.impl("sample_wall_clock", at::kCUDA, &sample_wall_clock);
    m.def("wall_clock_khz() -> int", &wall_clock_khz);
}
