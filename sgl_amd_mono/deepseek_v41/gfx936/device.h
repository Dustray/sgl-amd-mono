// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>

namespace dsv41_gfx936 {

using bf16 = __bf16;
// Two INT8 MMAC operands per load, preserving the existing eight-byte alignment.
typedef int I8x16 __attribute__((ext_vector_type(4), aligned(8)));
constexpr int Blocks = 80, Threads = 256, Lanes = 16, Rows = Threads / Lanes;

struct Projection {
    const void* weight;
    const void* scale;
};

// A row per CTA: HW_ID followed by a (start, end) clock pair per stage.
template <bool Profile, int Stages>
__device__ inline void begin_timeline(int64_t* timeline) {
    if constexpr (Profile) {
        if (threadIdx.x == 0) {
            auto* row = timeline + blockIdx.x * (1 + 2 * Stages);
            row[0] = __builtin_amdgcn_s_getreg(63492);  // HW_REG_HW_ID, all 32 bits
            row[1] = wall_clock64();
        }
    }
}

template <bool Profile, int Stages, typename Grid>
__device__ inline void stage_barrier(int64_t* timeline, int stage, const Grid& grid) {
    if constexpr (Profile) {
        // Close the span after every wave has completed this CTA's work.
        __syncthreads();
        if (threadIdx.x == 0)
            timeline[blockIdx.x * (1 + 2 * Stages) + 2 + 2 * stage] = wall_clock64();
    }
    grid.sync();
    if constexpr (Profile) {
        if (threadIdx.x == 0)
            timeline[blockIdx.x * (1 + 2 * Stages) + 3 + 2 * stage] = wall_clock64();
    }
}

template <bool Profile, int Stages>
__device__ inline void end_timeline(int64_t* timeline) {
    if constexpr (Profile) {
        __syncthreads();
        if (threadIdx.x == 0)
            timeline[blockIdx.x * (1 + 2 * Stages) + 2 * Stages] = wall_clock64();
    }
}

inline int64_t wall_clock_khz() {
    int device, rate;
    C10_HIP_CHECK(hipGetDevice(&device));
    C10_HIP_CHECK(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, device));
    return rate;
}

template <int Width, typename T>
__device__ inline T sum_lanes(T value) {
    for (int offset = Width / 2; offset > 0; offset /= 2)
        value += __shfl_xor(value, offset, Width);
    return value;
}

__device__ inline float row_max(float amax) {
    __shared__ float maxima[Threads / 64];
    for (int offset = 32; offset > 0; offset /= 2)
        amax = fmaxf(amax, __shfl_xor(amax, offset));
    if (threadIdx.x % 64 == 0) maxima[threadIdx.x / 64] = amax;
    __syncthreads();
    amax = 1e-10f;
    for (float wave_max : maxima) amax = fmaxf(amax, wave_max);
    return amax;
}

__device__ inline int8_t quantized_byte(float scaled, bool ties_to_even) {
    // LightOp's channel-INT8 path uses nearest-even. The standalone SGLang
    // reference quantizer rounds half ties away from zero.
    const int value = static_cast<int>(ties_to_even ? nearbyintf(scaled) : roundf(scaled));
    return static_cast<int8_t>(max(-127, min(127, value)));
}

__device__ inline void quantize(const bf16* input, int8_t* output, int size, float* scale_out,
                                bool ties_to_even = false, bool divide_scale = false) {
    float amax = 0.0f;
    for (int i = threadIdx.x; i < size; i += Threads)
        amax = fmaxf(amax, fabsf(static_cast<float>(input[i])));
    amax = row_max(amax);
    if (threadIdx.x == 0) *scale_out = divide_scale ? amax / 127.0f : amax * (1.0f / 127.0f);
    const float inverse = 127.0f / amax;
    for (int i = threadIdx.x; i < size; i += Threads)
        output[i] = quantized_byte(static_cast<float>(input[i]) * inverse, ties_to_even);
}

// Fixed-width scratch rows are aligned and fit in registers across the reduction.
template <int Size, bool Divide = true>
__device__ inline void quantize_row(const bf16* input, int8_t* output, float* scale_out,
                                    bool ties_to_even) {
    static_assert(Size % 4 == 0);
    struct alignas(8) Pack { bf16 x[4]; };
    using Bytes = int8_t __attribute__((ext_vector_type(4)));
    constexpr int Packs = (Size / 4 + Threads - 1) / Threads;
    Pack values[Packs];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int index = i * Threads + threadIdx.x;
        if (index < Size / 4) {
            values[i] = reinterpret_cast<const Pack*>(input)[index];
#pragma unroll
            for (bf16 x : values[i].x) amax = fmaxf(amax, fabsf(static_cast<float>(x)));
        }
    }
    amax = row_max(amax);
    if (threadIdx.x == 0) *scale_out = Divide ? amax / 127.f : amax * (1.f / 127.f);
    const float inverse = 127.f / amax;
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int index = i * Threads + threadIdx.x;
        if (index < Size / 4) {
            Bytes bytes;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                bytes[j] = quantized_byte(static_cast<float>(values[i].x[j]) * inverse, ties_to_even);
            reinterpret_cast<Bytes*>(output)[index] = bytes;
        }
    }
}

// Compressed-tensors stores offset-8 nibbles, least significant first.
__device__ inline int unpack4(uint32_t packed) {
    uint32_t bytes = (packed & 0xf) | ((packed & 0xf0) << 4) |
                     ((packed & 0xf00) << 8) | ((packed & 0xf000) << 12);
    return static_cast<int>((bytes ^ 0x08080808u) | ((~bytes & 0x08080808u) * 30u));
}

template <bool Packed, int K>
__device__ inline float project(const Projection& p, int row, const int8_t* input,
                                float input_scale, int lane, bool scale_product_first = false) {
    const auto* x = reinterpret_cast<const int*>(input);
    int accum = 0;
    if constexpr (Packed) {
        const auto* w = static_cast<const uint32_t*>(p.weight) + row * (K / 8);
        for (int k = lane; k < K / 8; k += Lanes) {
            uint32_t word = w[k];
            accum = __builtin_amdgcn_sdot4(unpack4(word), x[2 * k], accum, false);
            accum = __builtin_amdgcn_sdot4(unpack4(word >> 16), x[2 * k + 1], accum, false);
        }
    } else {
        const auto* w = static_cast<const int*>(p.weight) + row * (K / 4);
        for (int k = lane; k < K / 4; k += Lanes)
            accum = __builtin_amdgcn_sdot4(w[k], x[k], accum, false);
    }
    const float weight_scale = Packed ? static_cast<float>(static_cast<const bf16*>(p.scale)[row])
                                      : static_cast<const float*>(p.scale)[row];
    const float dot = sum_lanes<Lanes>(accum);
    return scale_product_first ? dot * (input_scale * weight_scale)
                               : (dot * input_scale) * weight_scale;
}

inline hipError_t launch_cooperative(const void* kernel, void** parameters, hipStream_t stream,
                                     int threads = Threads) {
    hipStreamCaptureStatus capture;
    hipGraph_t graph;
    const hipGraphNode_t* dependencies;
    size_t dependency_count;
    auto status = hipStreamGetCaptureInfo_v2(stream, &capture, nullptr, &graph, &dependencies,
                                             &dependency_count);
    if (status != hipSuccess) return status;
    if (capture == hipStreamCaptureStatusNone)
        return hipLaunchCooperativeKernel(kernel, Blocks, threads, parameters, 0, stream);
    if (capture != hipStreamCaptureStatusActive) return hipErrorStreamCaptureUnsupported;

    // DTK's hipLaunchCooperativeKernel does not add a node to an active capture.
    hipKernelNodeParams node_params{};
    node_params.func = const_cast<void*>(kernel);
    node_params.gridDim = dim3(Blocks);
    node_params.blockDim = dim3(threads);
    node_params.kernelParams = parameters;
    hipGraphNode_t node;
    status = hipGraphAddKernelNode(&node, graph, dependencies, dependency_count, &node_params);
    if (status != hipSuccess) return status;
    hipKernelNodeAttrValue attr{};
    attr.cooperative = 1;
    status = hipGraphKernelNodeSetAttribute(node, hipKernelNodeAttributeCooperative, &attr);
    if (status != hipSuccess) return status;
    return hipStreamUpdateCaptureDependencies(stream, &node, 1, hipStreamSetCaptureDependencies);
}

}  // namespace dsv41_gfx936
