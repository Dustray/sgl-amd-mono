// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash component bring-up on gfx936, original FP8 checkpoint.
// mHC equations: SGLang e4da960392ebec03a3e2201a77346b7feccaf0d1,
// python/sglang/kernels/ops/layernorm/mhc.py (Apache-2.0).
// KDA safe-gate/delta equations: SGLang's FLA recurrent implementation,
// Copyright (c) 2023-2025 Songlin Yang, Yu Zhang (Apache-2.0).
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdint>
#include <cassert>

using BF16 = hip_bfloat16;
constexpr int Hidden = 4096;
constexpr int Hyper = 4 * Hidden;
constexpr int Dim = 128;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float wave_sum(float x) {
    for (int d = 32; d; d /= 2) x += __shfl_down(x, d, 64);
    return __shfl(x, 0, 64);
}

// Decode E4M3FN explicitly: gfx936 need not offer gfx950's FP8/MXFP4 MFMA.
// exp=15, frac<7 is finite; 0x7f and 0xff are NaN. Preserve subnormals and -0.
__host__ __device__ __forceinline__ float e4m3(uint8_t x) {
    // FN normal values map exactly onto the upper float32 exponent/mantissa
    // bits. Avoid ldexpf in every weight/activation decode in the GEMVs.
    const uint32_t magnitude = x & 127;
    union { uint32_t u; float f; } bits;
    bits.u = (magnitude << 20) + (120u << 23);
    float normal = bits.f;
    bits.f = magnitude < 8 ? float(magnitude) * 0x1p-9f : normal;
    bits.u |= uint32_t(x & 128) << 24;
    if (magnitude == 127) bits.u = (uint32_t(x & 128) << 24) | 0x7fc00000u;
    return bits.f;
}

__host__ __device__ __forceinline__ uint8_t pack_e4m3(float value) {
    union { float f; uint32_t u; } bits;
    bits.f = value;
    uint8_t sign = (bits.u >> 24) & 128;
    float magnitude = fabsf(value);
    if ((bits.u & 0x7fffffff) > 0x7f800000) return sign | 127;
    magnitude = fminf(magnitude, 448.0f);
    if (magnitude < 0.015625f) return sign | uint8_t(nearbyintf(magnitude * 512.0f));
    bits.f = magnitude;
    // Float32 -> three mantissa bits, ties to even, including exponent carry.
    bits.u += (1u << 19) - 1 + ((bits.u >> 20) & 1);
    int exponent = int((bits.u >> 23) & 255) - 127 + 7;
    int result = exponent * 8 + int((bits.u >> 20) & 7);
    return sign | uint8_t(result < 126 ? result : 126);
}

template<bool FP8>
__global__ void linear_kernel(const BF16* x, const void* weights, const float* scales,
                              BF16* y, int rows, int n, int k) {
    int lane = threadIdx.x & 63;
    int task = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
    for (; task < rows * n; task += gridDim.x * 4) {
        int row = task / n, output = task % n;
        float value = 0.0f;
        for (int col = lane; col < k; col += 64) {
            float w;
            if constexpr (FP8) {
                w = e4m3(static_cast<const uint8_t*>(weights)[int64_t(output) * k + col]);
                w *= scales[int64_t(output / 128) * ((k + 127) / 128) + col / 128];
            } else w = float(static_cast<const BF16*>(weights)[int64_t(output) * k + col]);
            value += float(x[int64_t(row) * k + col]) * w;
        }
        value = wave_sum(value);
        if (!lane) y[int64_t(row) * n + output] = BF16(value);
    }
    return;
}

__global__ void linear_bf16_tiled_kernel(const BF16* x, const BF16* weights, BF16* y,
                                          int rows, int n, int k) {
    int lane = threadIdx.x & 63, columns = n / 4;
    for (int task = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); task < rows * columns; task += gridDim.x * 4) {
        int row = rows == 1 ? 0 : task / columns;
        int output = (task - row * columns) * 4;
        float value[4] = {};
        #pragma unroll 4
        for (int col = lane; col < k; col += 64) {
            float input = float(x[int64_t(row) * k + col]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                value[j] += input * float(weights[int64_t(output + j) * k + col]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) y[int64_t(row) * n + output + j] = BF16(sum);
        }
    }
}

// Dynamic per-token, per-128-channel E4M3FN activation quantization. gfx936's
// SGLang path uses FN (448), not gfx94's FNUZ range or UE8M0 scales.
__global__ void activation_quant_kernel(const BF16* x, uint8_t* output, float* scales) {
    int lane = threadIdx.x, group = blockIdx.x;
    int64_t offset = int64_t(group) * 128;
    float a = float(x[offset + lane]), b = float(x[offset + lane + 64]);
    float maximum = fmaxf(fabsf(a), fabsf(b));
    for (int d = 32; d; d /= 2) maximum = fmaxf(maximum, __shfl_down(maximum, d, 64));
    maximum = __shfl(maximum, 0, 64);
    float scale = fmaxf(maximum, 1e-10f) / 448.0f;
    float inverse = 1.0f / scale;
    output[offset + lane] = pack_e4m3(a * inverse);
    output[offset + lane + 64] = pack_e4m3(b * inverse);
    if (!lane) scales[group] = scale;
    return;
}

__global__ void linear_fp8_input_kernel(const uint8_t* x, const float* x_scales,
                                       const uint8_t* weights, const float* scales,
                                       BF16* y, int rows, int n, int k) {
    __shared__ float lookup[256];
    lookup[threadIdx.x] = e4m3(uint8_t(threadIdx.x));
    __syncthreads();
    int lane = threadIdx.x & 63;
    int task = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
    for (; task < rows * n; task += gridDim.x * 4) {
        int row = task / n, output = task % n;
        float value = 0.0f;
        for (int step = 0; step < k / 64; ++step) {
            int col = lane + step * 64;
            float activation = lookup[x[int64_t(row) * k + col]] * x_scales[row * (k / 128) + step / 2];
            float w = lookup[weights[int64_t(output) * k + col]] * scales[int64_t(output / 128) * (k / 128) + step / 2];
            value += activation * w;
        }
        value = wave_sum(value);
        if (!lane) y[int64_t(row) * n + output] = BF16(value);
    }
    return;
}

// Four outputs share the activation decode and both per-128 scale loads. Each
// output keeps the scalar kernel's lane accumulation and wave reduction order.
__global__ void linear_fp8_input_tiled_kernel(const uint8_t* x, const float* x_scales,
                                              const uint8_t* weights, const float* scales,
                                              BF16* y, int rows, int n, int k) {
    __shared__ float lookup[256];
    lookup[threadIdx.x] = e4m3(uint8_t(threadIdx.x));
    __syncthreads();
    int lane = threadIdx.x & 63, columns = n / 4;
    for (int task = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
         task < rows * columns; task += gridDim.x * 4) {
        int row = rows == 1 ? 0 : task / columns;
        int output = (task - row * columns) * 4;
        float value[4] = {};
        for (int step = 0; step < k / 64; ++step) {
            int col = lane + step * 64;
            float activation = lookup[x[int64_t(row) * k + col]] * x_scales[row * (k / 128) + step / 2];
            float scale = scales[int64_t(output / 128) * (k / 128) + step / 2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float w = lookup[weights[int64_t(output + j) * k + col]] * scale;
                value[j] += activation * w;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) y[int64_t(row) * n + output + j] = BF16(sum);
        }
    }
}

// One block per request; no cross-block barrier or cooperative residency assumption.
__global__ void hc_pre_kernel(const BF16* x, const BF16* fn, const float* scale,
                              const float* base, BF16* output, float* post, float* comb) {
    __shared__ float reductions[4], mixes[24], pre[4], inverse;
    int row = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid / 64;
    const BF16* input = x + int64_t(row) * Hyper;
    float squares = 0.0f;
    for (int col = tid; col < Hyper; col += 256) {
        float v = float(input[col]);
        squares += v * v;
    }
    squares = wave_sum(squares);
    if (!lane) reductions[wave] = squares;
    __syncthreads();
    if (!tid) inverse = rsqrtf((reductions[0] + reductions[1] + reductions[2] + reductions[3]) / Hyper + 1e-5f);
    __syncthreads();
    for (int m = wave; m < 24; m += 4) {
        float value = 0.0f;
        for (int col = lane; col < Hyper; col += 64)
            value += float(input[col]) * float(fn[int64_t(m) * Hyper + col]);
        value = wave_sum(value);
        if (!lane) mixes[m] = value * inverse;
    }
    __syncthreads();
    if (!tid) {
        float c[16];
        for (int b = 0; b < 4; ++b) {
            pre[b] = sigmoid(mixes[b] * scale[0] + base[b]) + 1e-6f;
            post[row * 4 + b] = 2.0f * sigmoid(mixes[4 + b] * scale[1] + base[4 + b]);
            float maximum = -INFINITY, sum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                int i = 4 * b + j;
                c[i] = mixes[8 + i] * scale[2] + base[8 + i];
                maximum = fmaxf(maximum, c[i]);
            }
            for (int j = 0; j < 4; ++j) sum += (c[4 * b + j] = expf(c[4 * b + j] - maximum));
            for (int j = 0; j < 4; ++j) c[4 * b + j] = c[4 * b + j] / sum + 1e-6f;
        }
        for (int round = 0; round < 20; ++round) {
            if (round) for (int b = 0; b < 4; ++b) {
                float sum = 1e-6f;
                for (int j = 0; j < 4; ++j) sum += c[4 * b + j];
                for (int j = 0; j < 4; ++j) c[4 * b + j] /= sum;
            }
            for (int j = 0; j < 4; ++j) {
                float sum = 1e-6f;
                for (int b = 0; b < 4; ++b) sum += c[4 * b + j];
                for (int b = 0; b < 4; ++b) c[4 * b + j] /= sum;
            }
        }
        for (int i = 0; i < 16; ++i) comb[row * 16 + i] = c[i];
    }
    __syncthreads();
    for (int col = tid; col < Hidden; col += 256) {
        float value = 0.0f;
        for (int b = 0; b < 4; ++b) value += float(input[b * Hidden + col]) * pre[b];
        output[int64_t(row) * Hidden + col] = BF16(value);
    }
    return;
}

// 24 projection dots x four K partitions plus the original four norm waves.
// There are 100 useful blocks per row rather than one block for the entire mHC.
__global__ void hc_partial_kernel(const BF16* x, const BF16* fn, float* partial) {
    int row = blockIdx.x / 100, task = blockIdx.x % 100, lane = threadIdx.x;
    const BF16* input = x + int64_t(row) * Hyper;
    float sum = 0.0f;
    if (task < 96) {
        int m = task / 4, split = task % 4;
        for (int col = split * (Hyper / 4) + lane; col < (split + 1) * (Hyper / 4); col += 64)
            sum += float(input[col]) * float(fn[int64_t(m) * Hyper + col]);
    } else {
        for (int col = (task - 96) * 64 + lane; col < Hyper; col += 256) {
            float value = float(input[col]);
            sum += value * value;
        }
    }
    sum = wave_sum(sum);
    if (!lane) partial[row * 104 + task] = sum;
}

// Bit-exact alternative: distribute the 24 original wave dots and four norm
// waves across blocks, preserving every lane's accumulation and wave reduction.
template<int Prefetch>
__global__ void hc_partial_exact_kernel(const BF16* x, const BF16* fn, float* partial) {
    int row = blockIdx.x / 28, task = blockIdx.x % 28, lane = threadIdx.x;
    const BF16* input = x + int64_t(row) * Hyper;
    float sum = 0.0f;
    if (task < 24) {
        #pragma unroll Prefetch
        for (int col = lane; col < Hyper; col += 64)
            sum += float(input[col]) * float(fn[int64_t(task) * Hyper + col]);
    } else {
        #pragma unroll Prefetch
        for (int col = (task - 24) * 64 + lane; col < Hyper; col += 256) {
            float value = float(input[col]);
            sum += value * value;
        }
    }
    sum = wave_sum(sum);
    if (!lane) partial[row * 104 + (task < 24 ? task * 4 : 96 + task - 24)] = sum;
}

template<bool Exact>
__global__ void hc_finish_kernel(float* partial, const float* scale, const float* base,
                                  float* post, float* comb) {
    __shared__ float mixes[24];
    int row = blockIdx.x, tid = threadIdx.x;
    float* p = partial + row * 104;
    float inverse = rsqrtf((p[96] + p[97] + p[98] + p[99]) / Hyper + 1e-5f);
    if (tid < 24) {
        float value;
        if constexpr (Exact) value = p[tid * 4];
        else value = p[tid * 4] + p[tid * 4 + 1] + p[tid * 4 + 2] + p[tid * 4 + 3];
        mixes[tid] = value * inverse;
    }
    __syncthreads();
    if (tid < 4) {
        p[100 + tid] = sigmoid(mixes[tid] * scale[0] + base[tid]) + 1e-6f;
        post[row * 4 + tid] = 2.0f * sigmoid(mixes[4 + tid] * scale[1] + base[4 + tid]);
    }
    if (tid < 16) {
        int b = tid / 4, j = tid % 4;
        float c = mixes[8 + tid] * scale[2] + base[8 + tid];
        float maximum = -INFINITY;
        for (int column = 0; column < 4; ++column)
            maximum = fmaxf(maximum, __shfl(c, b * 4 + column, 64));
        c = expf(c - maximum);
        float sum = 0.0f;
        for (int column = 0; column < 4; ++column) sum += __shfl(c, b * 4 + column, 64);
        c = c / sum + 1e-6f;
        for (int round = 0; round < 20; ++round) {
            if (round) {
                sum = 1e-6f;
                for (int column = 0; column < 4; ++column) sum += __shfl(c, b * 4 + column, 64);
                c /= sum;
            }
            sum = 1e-6f;
            for (int source = 0; source < 4; ++source) sum += __shfl(c, source * 4 + j, 64);
            c /= sum;
        }
        comb[row * 16 + tid] = c;
    }
}

__global__ void hc_mix_parallel_kernel(const BF16* x, const float* partial, BF16* output) {
    int task = blockIdx.x * blockDim.x + threadIdx.x;
    int row = task / Hidden, col = task % Hidden;
    float value = 0.0f;
    for (int b = 0; b < 4; ++b)
        value += float(x[int64_t(row) * Hyper + b * Hidden + col]) * partial[row * 104 + 100 + b];
    output[task] = BF16(value);
}

__global__ void hc_post_parallel_kernel(const BF16* y, const BF16* residual, const float* post,
                                        const float* comb, BF16* output) {
    int task = blockIdx.x * blockDim.x + threadIdx.x;
    int row = task / Hyper, out = (task % Hyper) / Hidden, col = task % Hidden;
    float value = 0.0f;
    for (int in = 0; in < 4; ++in)
        value += float(residual[int64_t(row) * Hyper + in * Hidden + col]) * comb[row * 16 + in * 4 + out];
    value += float(y[int64_t(row) * Hidden + col]) * post[row * 4 + out];
    output[task] = BF16(value);
}

__global__ void hc_post_kernel(const BF16* y, const BF16* residual, const float* post,
                               const float* comb, BF16* output) {
    int row = blockIdx.x;
    for (int col = threadIdx.x; col < Hidden; col += blockDim.x) {
        for (int out = 0; out < 4; ++out) {
            float value = 0.0f;
            for (int in = 0; in < 4; ++in)
                value += float(residual[int64_t(row) * Hyper + in * Hidden + col]) * comb[row * 16 + in * 4 + out];
            value += float(y[int64_t(row) * Hidden + col]) * post[row * 4 + out];
            output[int64_t(row) * Hyper + out * Hidden + col] = BF16(value);
        }
    }
    return;
}

struct KDAArguments {
    const BF16 *qkv, *beta, *forget, *gate, *conv_weight;
    const float *a_log, *dt_bias;
    const BF16* norm_weight;
    BF16* conv;
    float* state;
    BF16* output;
    int heads;
};

__global__ void kda_kernel(KDAArguments a) {
    __shared__ float q[Dim], k[Dim], v[Dim], decay[Dim], core[Dim], partial[2], inv;
    int row = blockIdx.x / a.heads, head = blockIdx.x % a.heads, d = threadIdx.x;
    int64_t index = (int64_t(row) * a.heads + head) * Dim + d;
    float filtered[3];
    for (int part = 0; part < 3; ++part) {
        int64_t channel = ((int64_t(row) * 3 + part) * a.heads + head) * Dim + d;
        int64_t windex = (int64_t(part) * a.heads + head) * Dim + d;
        float sum = 0.0f;
        for (int t = 0; t < 3; ++t) sum += float(a.conv[channel * 3 + t]) * float(a.conv_weight[windex * 4 + t]);
        BF16 current = a.qkv[channel];
        sum += float(current) * float(a.conv_weight[windex * 4 + 3]);
        a.conv[channel * 3] = a.conv[channel * 3 + 1];
        a.conv[channel * 3 + 1] = a.conv[channel * 3 + 2];
        a.conv[channel * 3 + 2] = current;
        filtered[part] = float(BF16(sum * sigmoid(sum)));
    }
    q[d] = filtered[0]; k[d] = filtered[1]; v[d] = filtered[2];
    __syncthreads();
    float qsum = wave_sum(q[d] * q[d]);
    if (!(d & 63)) partial[d / 64] = qsum;
    __syncthreads();
    if (!d) inv = rsqrtf(partial[0] + partial[1] + 1e-6f) * rsqrtf(float(Dim));
    __syncthreads();
    q[d] *= inv;
    float ksum = wave_sum(k[d] * k[d]);
    if (!(d & 63)) partial[d / 64] = ksum;
    __syncthreads();
    if (!d) inv = rsqrtf(partial[0] + partial[1] + 1e-6f);
    __syncthreads();
    k[d] *= inv;
    decay[d] = expf(-5.0f * sigmoid(expf(a.a_log[head]) * (float(a.forget[index]) + a.dt_bias[head * Dim + d])));
    __syncthreads();
    // Each thread owns a value row; the recurrent matrix is [value,key].
    // This initial implementation prioritizes a checked state update over CU fill.
    float h[Dim], predicted = 0.0f;
    int64_t state_base = ((int64_t(row) * a.heads + head) * Dim + d) * Dim;
    for (int col = 0; col < Dim; ++col) {
        h[col] = a.state[state_base + col] * decay[col];
        predicted += h[col] * k[col];
    }
    float delta = (v[d] - predicted) * sigmoid(float(a.beta[row * a.heads + head]));
    float result = 0.0f;
    for (int col = 0; col < Dim; ++col) {
        h[col] += delta * k[col];
        a.state[state_base + col] = h[col];
        result += h[col] * q[col];
    }
    core[d] = float(BF16(result));
    float squares = wave_sum(core[d] * core[d]);
    if (!(d & 63)) partial[d / 64] = squares;
    __syncthreads();
    if (!d) inv = rsqrtf((partial[0] + partial[1]) / Dim + 1e-5f);
    __syncthreads();
    a.output[index] = BF16(core[d] * inv * float(a.norm_weight[d]) * sigmoid(float(a.gate[index])));
    return;
}

constexpr int KDAPrepared = 4 * Dim + 1;
__global__ __launch_bounds__(128) void kda_prepare_kernel(KDAArguments a, float* prepared) {
    __shared__ float q[Dim], k[Dim], v[Dim], partial[2], inverse;
    int row = blockIdx.x / a.heads, head = blockIdx.x % a.heads, d = threadIdx.x;
    int64_t index = (int64_t(row) * a.heads + head) * Dim + d;
    float filtered[3];
    for (int part = 0; part < 3; ++part) {
        int64_t channel = ((int64_t(row) * 3 + part) * a.heads + head) * Dim + d;
        int64_t windex = (int64_t(part) * a.heads + head) * Dim + d;
        float sum = 0.0f;
        for (int t = 0; t < 3; ++t) sum += float(a.conv[channel * 3 + t]) * float(a.conv_weight[windex * 4 + t]);
        BF16 current = a.qkv[channel];
        sum += float(current) * float(a.conv_weight[windex * 4 + 3]);
        a.conv[channel * 3] = a.conv[channel * 3 + 1];
        a.conv[channel * 3 + 1] = a.conv[channel * 3 + 2];
        a.conv[channel * 3 + 2] = current;
        filtered[part] = float(BF16(sum * sigmoid(sum)));
    }
    q[d] = filtered[0]; k[d] = filtered[1]; v[d] = filtered[2];
    __syncthreads();
    float qsum = wave_sum(q[d] * q[d]);
    if (!(d & 63)) partial[d / 64] = qsum;
    __syncthreads();
    if (!d) inverse = rsqrtf(partial[0] + partial[1] + 1e-6f) * rsqrtf(float(Dim));
    __syncthreads();
    q[d] *= inverse;
    float ksum = wave_sum(k[d] * k[d]);
    if (!(d & 63)) partial[d / 64] = ksum;
    __syncthreads();
    if (!d) inverse = rsqrtf(partial[0] + partial[1] + 1e-6f);
    __syncthreads();
    float* target = prepared + (row * a.heads + head) * KDAPrepared;
    target[d] = q[d];
    target[Dim + d] = k[d] * inverse;
    target[2 * Dim + d] = v[d];
    target[3 * Dim + d] = expf(-5.0f * sigmoid(expf(a.a_log[head]) * (float(a.forget[index]) + a.dt_bias[head * Dim + d])));
    if (!d) target[4 * Dim] = sigmoid(float(a.beta[row * a.heads + head]));
    return;
}

template<int ValueRows>
__global__ __launch_bounds__(128) void kda_recurrent_tiled_kernel(KDAArguments a,
    const float* prepared, float* core) {
    // Coalesced global state loads/stores, with one padding column to avoid
    // shared-memory bank conflicts between the independent value-row sums.
    __shared__ float tile[ValueRows][Dim + 1], q[Dim], k[Dim];
    int part = blockIdx.x % (Dim / ValueRows), task = blockIdx.x / (Dim / ValueRows);
    int d = threadIdx.x, first_value = part * ValueRows;
    const float* p = prepared + task * KDAPrepared;
    q[d] = p[d]; k[d] = p[Dim + d];
    int64_t state_base = int64_t(task) * Dim * Dim;
    for (int i = d; i < ValueRows * Dim; i += 128) {
        int value = i / Dim, key = i % Dim;
        tile[value][key] = a.state[state_base + (first_value + value) * Dim + key] * p[3 * Dim + key];
    }
    __syncthreads();
    if (d < ValueRows) {
        float predicted = 0.0f;
        for (int key = 0; key < Dim; ++key) predicted += tile[d][key] * k[key];
        float delta = (p[2 * Dim + first_value + d] - predicted) * p[4 * Dim];
        float result = 0.0f;
        for (int key = 0; key < Dim; ++key) {
            tile[d][key] += delta * k[key];
            result += tile[d][key] * q[key];
        }
        core[task * Dim + first_value + d] = float(BF16(result));
    }
    __syncthreads();
    for (int i = d; i < ValueRows * Dim; i += 128)
        a.state[state_base + (first_value + i / Dim) * Dim + i % Dim] = tile[i / Dim][i % Dim];
    return;
}

__global__ __launch_bounds__(128) void kda_finish_kernel(KDAArguments a, const float* core) {
    __shared__ float partial[2], inverse;
    int d = threadIdx.x, head = blockIdx.x % a.heads, index = blockIdx.x * Dim + d;
    float value = core[index];
    float sum = wave_sum(value * value);
    if (!(d & 63)) partial[d / 64] = sum;
    __syncthreads();
    if (!d) inverse = rsqrtf((partial[0] + partial[1]) / Dim + 1e-5f);
    __syncthreads();
    a.output[index] = BF16(value * inverse * float(a.norm_weight[d]) * sigmoid(float(a.gate[index])));
    return;
}

extern "C" int glm_kda_split(KDAArguments* args, float* prepared, float* core,
                               int rows, int value_rows, void* stream) {
    if (rows < 1 || rows > 8 || (value_rows != 4 && value_rows != 8 && value_rows != 16)) return int(hipErrorInvalidValue);
    auto st = static_cast<hipStream_t>(stream);
    int heads = args->heads;
    hipLaunchKernelGGL(kda_prepare_kernel, rows * heads, 128, 0, st, *args, prepared);
    if (value_rows == 4) hipLaunchKernelGGL(kda_recurrent_tiled_kernel<4>, rows * heads * (Dim / 4), 128, 0, st, *args, prepared, core);
    else if (value_rows == 8) hipLaunchKernelGGL(kda_recurrent_tiled_kernel<8>, rows * heads * (Dim / 8), 128, 0, st, *args, prepared, core);
    else hipLaunchKernelGGL(kda_recurrent_tiled_kernel<16>, rows * heads * (Dim / 16), 128, 0, st, *args, prepared, core);
    hipLaunchKernelGGL(kda_finish_kernel, rows * heads, 128, 0, st, *args, core);
    return int(hipGetLastError());
}

extern "C" int glm_linear(const void* x, const void* w, const float* scales, void* out,
                           int rows, int n, int k, void* stream) {
    if (rows < 1 || rows > 8 || n < 1 || k < 1) return int(hipErrorInvalidValue);
    int blocks = min(320, (rows * n + 3) / 4);
    if (scales) hipLaunchKernelGGL(linear_kernel<true>, blocks, 256, 0, static_cast<hipStream_t>(stream),
                                static_cast<const BF16*>(x), w, scales, static_cast<BF16*>(out), rows, n, k);
    else if (n >= 1024 && n % 4 == 0 && k >= 256)
        hipLaunchKernelGGL(linear_bf16_tiled_kernel, min(320, (rows * (n / 4) + 3) / 4), 256, 0,
                          static_cast<hipStream_t>(stream), static_cast<const BF16*>(x),
                          static_cast<const BF16*>(w), static_cast<BF16*>(out), rows, n, k);
    else hipLaunchKernelGGL(linear_kernel<false>, blocks, 256, 0, static_cast<hipStream_t>(stream),
                           static_cast<const BF16*>(x), w, scales, static_cast<BF16*>(out), rows, n, k);
    return int(hipGetLastError());
}

extern "C" int glm_quantize_activation(const void* x, uint8_t* output, float* scales,
                                       int rows, int k, void* stream) {
    if (rows < 1 || rows > 8 || k < 128 || k % 128) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(activation_quant_kernel, rows * (k / 128), 64, 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(x), output, scales);
    return int(hipGetLastError());
}

extern "C" int glm_linear_fp8_input(const uint8_t* x, const float* x_scales, const uint8_t* weights,
                                     const float* scales, void* out, int rows, int n, int k, void* stream) {
    if (rows < 1 || rows > 8 || n < 1 || k < 128 || k % 128) return int(hipErrorInvalidValue);
    int blocks = min(320, (rows * n + 3) / 4);
    hipLaunchKernelGGL(linear_fp8_input_kernel, blocks, 256, 0, static_cast<hipStream_t>(stream),
                      x, x_scales, weights, scales, static_cast<BF16*>(out), rows, n, k);
    return int(hipGetLastError());
}

extern "C" int glm_linear_fp8_input_tiled(const uint8_t* x, const float* x_scales,
                                           const uint8_t* weights, const float* scales,
                                           void* out, int rows, int n, int k, void* stream) {
    if (rows < 1 || rows > 8 || n < 4 || n % 4 || k < 128 || k % 128) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(linear_fp8_input_tiled_kernel, min(320, (rows * (n / 4) + 3) / 4),
                      256, 0, static_cast<hipStream_t>(stream), x, x_scales, weights, scales,
                      static_cast<BF16*>(out), rows, n, k);
    return int(hipGetLastError());
}

// Match ATen Reduce.cuh's contiguous, vectorized float32 mean for one row:
// four accumulators, the block's descending shared-memory tree, then ROCm's
// ascending wave shuffle tree. BF16 square/product boundaries remain exact.
__global__ __launch_bounds__(512) void rms_norm_exact_kernel(const BF16* x, const BF16* weight, BF16* output, int width, float* statistics = nullptr) {
    __shared__ float reduction[512], inverse;
    int tid = threadIdx.x;
    float sums[4] = {};
    for (int index = tid * 4; index < width; index += blockDim.x * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float value = float(x[index + j]);
            sums[j] += value * value;
        }
    }
    float sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    reduction[tid] = sum;
    for (int offset = blockDim.x / 2; offset >= 64; offset >>= 1) {
        __syncthreads();
        if (tid < offset) {
            sum += reduction[tid + offset];
            reduction[tid] = sum;
        }
    }
    __syncthreads();
    if (tid < 64) {
        for (int offset = 1; offset < min(int(blockDim.x), 64); offset <<= 1)
            sum += __shfl_down(sum, offset, 64);
        if (!tid) {
            float factor = width == 1536 ? 0x1.555556p-11f : 1.0f / width;
            // One scalar per row: use FP64 to round the reciprocal square
            // root once, avoiding the raw gfx936 instruction's 1-ULP error.
            inverse = float(1.0 / sqrt(double(sum * factor + 1e-5f)));
            if (statistics) { statistics[0] = sum; statistics[1] = sum * factor + 1e-5f; statistics[2] = inverse; }
        }
    }
    __syncthreads();
    for (int index = tid; index < width; index += blockDim.x)
        output[index] = BF16((float(x[index]) * inverse) * float(weight[index]));
}

__global__ void swiglu_exact_kernel(const BF16* gate, const BF16* up, BF16* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float g = float(gate[index]), u = float(up[index]);
    g = g > 10.0f ? 10.0f : g;
    u = u > 10.0f ? 10.0f : u < -10.0f ? -10.0f : u;
    output[index] = BF16((g / (1.0f + expf(-g))) * u);
}

__global__ void swiglu_lookup_kernel(const uint16_t* gate, const BF16* up, BF16* output,
                                      const float* table, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float u = float(up[index]);
    u = u > 10.0f ? 10.0f : u < -10.0f ? -10.0f : u;
    output[index] = BF16(table[gate[index]] * u);
}

extern "C" int glm_rms_norm_exact(const void* input, const void* weight, void* output,
                                   int width, void* stream) {
    if (width != 128 && width != 512 && width != 1536 && width != 4096) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(rms_norm_exact_kernel, 1, width == 1536 ? 256 : min(width / 4, 512), 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(input), static_cast<const BF16*>(weight),
                      static_cast<BF16*>(output), width);
    return int(hipGetLastError());
}

extern "C" int glm_rms_norm_probe(const void* input, const void* weight, void* output,
                                   float* statistics, int width, void* stream) {
    if (width != 128 && width != 512 && width != 1536 && width != 4096) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(rms_norm_exact_kernel, 1, width == 1536 ? 256 : min(width / 4, 512), 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(input), static_cast<const BF16*>(weight),
                      static_cast<BF16*>(output), width, statistics);
    return int(hipGetLastError());
}

__global__ void rsqrt_probe_kernel(const float* input, float* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = input[i];
    output[i * 3] = rsqrtf(x);
    output[i * 3 + 1] = __builtin_amdgcn_rsqf(x);
    output[i * 3 + 2] = float(1.0 / sqrt(double(x)));
}
extern "C" int glm_rsqrt_probe(const float* input, float* output, int count, void* stream) {
    hipLaunchKernelGGL(rsqrt_probe_kernel, (count + 255) / 256, 256, 0, static_cast<hipStream_t>(stream), input, output, count);
    return int(hipGetLastError());
}

extern "C" int glm_swiglu_exact(const void* gate, const void* up, void* output, int count, void* stream) {
    if (count < 1) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(swiglu_exact_kernel, (count + 255) / 256, 256, 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(gate), static_cast<const BF16*>(up),
                      static_cast<BF16*>(output), count);
    return int(hipGetLastError());
}

extern "C" int glm_swiglu_lookup(const void* gate, const void* up, void* output,
                                  const float* table, int count, void* stream) {
    if (count < 1) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(swiglu_lookup_kernel, (count + 255) / 256, 256, 0, static_cast<hipStream_t>(stream),
                      static_cast<const uint16_t*>(gate), static_cast<const BF16*>(up),
                      static_cast<BF16*>(output), table, count);
    return int(hipGetLastError());
}

extern "C" int glm_hc_pre(const void* x, const void* fn, const float* scale, const float* base,
                           void* out, float* post, float* comb, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(hc_pre_kernel, rows, 256, 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(x), static_cast<const BF16*>(fn), scale, base,
                      static_cast<BF16*>(out), post, comb);
    return int(hipGetLastError());
}

extern "C" int glm_hc_post(const void* y, const void* residual, const float* post, const float* comb,
                            void* out, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(hc_post_kernel, rows, 256, 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(y), static_cast<const BF16*>(residual), post, comb,
                      static_cast<BF16*>(out));
    return int(hipGetLastError());
}

extern "C" int glm_hc_pre_fast(const void* x, const void* fn, const float* scale, const float* base,
                                void* out, float* post, float* comb, float* partial, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(hc_partial_kernel, rows * 100, 64, 0, st, static_cast<const BF16*>(x), static_cast<const BF16*>(fn), partial);
    hipLaunchKernelGGL(hc_finish_kernel<false>, rows, 64, 0, st, partial, scale, base, post, comb);
    hipLaunchKernelGGL(hc_mix_parallel_kernel, rows * Hidden / 64, 64, 0, st, static_cast<const BF16*>(x), partial, static_cast<BF16*>(out));
    return int(hipGetLastError());
}

extern "C" int glm_hc_pre_exact(const void* x, const void* fn, const float* scale, const float* base,
                                 void* out, float* post, float* comb, float* partial, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(hc_partial_exact_kernel<8>, rows * 28, 64, 0, st, static_cast<const BF16*>(x), static_cast<const BF16*>(fn), partial);
    hipLaunchKernelGGL(hc_finish_kernel<true>, rows, 64, 0, st, partial, scale, base, post, comb);
    hipLaunchKernelGGL(hc_mix_parallel_kernel, rows * Hidden / 64, 64, 0, st, static_cast<const BF16*>(x), partial, static_cast<BF16*>(out));
    return int(hipGetLastError());
}

extern "C" int glm_hc_pre_prefetch(const void* x, const void* fn, const float* scale, const float* base,
    void* out, float* post, float* comb, float* partial, int rows, int prefetch, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    auto st = static_cast<hipStream_t>(stream);
    auto input = static_cast<const BF16*>(x), weights = static_cast<const BF16*>(fn);
    if (prefetch == 8) hipLaunchKernelGGL(hc_partial_exact_kernel<8>, rows * 28, 64, 0, st, input, weights, partial);
    else if (prefetch == 16) hipLaunchKernelGGL(hc_partial_exact_kernel<16>, rows * 28, 64, 0, st, input, weights, partial);
    else if (prefetch == 32) hipLaunchKernelGGL(hc_partial_exact_kernel<32>, rows * 28, 64, 0, st, input, weights, partial);
    else if (prefetch == 64) hipLaunchKernelGGL(hc_partial_exact_kernel<64>, rows * 28, 64, 0, st, input, weights, partial);
    else return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(hc_finish_kernel<true>, rows, 64, 0, st, partial, scale, base, post, comb);
    hipLaunchKernelGGL(hc_mix_parallel_kernel, rows * Hidden / 64, 64, 0, st, input, partial, static_cast<BF16*>(out));
    return int(hipGetLastError());
}

extern "C" int glm_hc_post_fast(const void* y, const void* residual, const float* post, const float* comb,
                                 void* out, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(hc_post_parallel_kernel, rows * Hyper / 128, 128, 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(y), static_cast<const BF16*>(residual), post, comb, static_cast<BF16*>(out));
    return int(hipGetLastError());
}

// Nine experts (shared first, then the routed top eight) share activation
// quantization and launches. Expert IDs remain on the device throughout.
__global__ void moe_gate_up_kernel(const uint8_t* x, const float* xs,
    const uint8_t* gw, const float* gs, const uint8_t* uw, const float* us,
    const int64_t* indices, BF16* gates, BF16* ups) {
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); work < 9 * 2 * 256; work += gridDim.x * 4) {
        int group = work / 512, kind = (work / 256) % 2, output = work % 256;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        const uint8_t* w = (kind ? uw : gw) + int64_t(expert) * 256 * Hidden;
        const float* scales = (kind ? us : gs) + expert * 64;
        float value = 0.0f;
        for (int col = lane; col < Hidden; col += 64) {
            float activation = e4m3(x[col]) * xs[col / 128];
            float weight = e4m3(w[int64_t(output) * Hidden + col]) * scales[(output / 128) * 32 + col / 128];
            value += activation * weight;
        }
        value = wave_sum(value);
        if (!lane) (kind ? ups : gates)[group * 256 + output] = BF16(value);
    }
}

__global__ void moe_down_kernel(const uint8_t* x, const float* xs, const uint8_t* weights,
    const float* scales, const int64_t* indices, BF16* output) {
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); work < 9 * Hidden; work += gridDim.x * 4) {
        int group = work / Hidden, column = work % Hidden;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        float value = 0.0f;
        for (int col = lane; col < 256; col += 64) {
            float activation = e4m3(x[group * 256 + col]) * xs[group * 2 + col / 128];
            float weight = e4m3(weights[(int64_t(expert) * Hidden + column) * 256 + col]);
            weight *= scales[expert * 64 + (column / 128) * 2 + col / 128];
            value += activation * weight;
        }
        value = wave_sum(value);
        if (!lane) output[work] = BF16(value);
    }
}

// Four output channels per wave reuse activation decoding and block scales,
// while each channel keeps the legacy per-lane accumulation order.
__global__ void moe_gate_up_tiled_kernel(const uint8_t* x, const float* xs,
    const uint8_t* gw, const float* gs, const uint8_t* uw, const float* us,
    const int64_t* indices, BF16* gates, BF16* ups) {
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); work < 9 * 2 * 64; work += gridDim.x * 4) {
        int group = work / 128, kind = (work / 64) % 2, output = (work % 64) * 4;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        const uint8_t* w = (kind ? uw : gw) + int64_t(expert) * 256 * Hidden;
        const float* scales = (kind ? us : gs) + expert * 64;
        float value[4] = {};
        #pragma unroll 4
        for (int col = lane; col < Hidden; col += 64) {
            float activation = e4m3(x[col]) * xs[col / 128];
            float scale = scales[(output / 128) * 32 + col / 128];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float weight = e4m3(w[int64_t(output + j) * Hidden + col]) * scale;
                value[j] += activation * weight;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) (kind ? ups : gates)[group * 256 + output + j] = BF16(sum);
        }
    }
}

__global__ void moe_down_tiled_kernel(const uint8_t* x, const float* xs, const uint8_t* weights,
    const float* scales, const int64_t* indices, BF16* output) {
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); work < 9 * (Hidden / 4); work += gridDim.x * 4) {
        int group = work / (Hidden / 4), column = (work % (Hidden / 4)) * 4;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        float value[4] = {};
        #pragma unroll
        for (int col = lane; col < 256; col += 64) {
            float activation = e4m3(x[group * 256 + col]) * xs[group * 2 + col / 128];
            float scale = scales[expert * 64 + (column / 128) * 2 + col / 128];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float weight = e4m3(weights[(int64_t(expert) * Hidden + column + j) * 256 + col]) * scale;
                value[j] += activation * weight;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) output[group * Hidden + column + j] = BF16(sum);
        }
    }
}

__global__ void moe_gate_up_lut_kernel(const uint8_t* x, const float* xs,
    const uint8_t* gw, const float* gs, const uint8_t* uw, const float* us,
    const int64_t* indices, BF16* gates, BF16* ups) {
    __shared__ float lookup[256];
    lookup[threadIdx.x] = e4m3(uint8_t(threadIdx.x));
    __syncthreads();
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); work < 9 * 2 * 64; work += gridDim.x * 4) {
        int group = work / 128, kind = (work / 64) % 2, output = (work % 64) * 4;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        const uint8_t* w = (kind ? uw : gw) + int64_t(expert) * 256 * Hidden;
        const float* scales = (kind ? us : gs) + expert * 64;
        float value[4] = {};
        #pragma unroll 4
        for (int step = 0; step < Hidden / 64; ++step) {
            int col = lane + step * 64;
            float activation = lookup[x[col]] * xs[step / 2];
            float scale = scales[(output / 128) * 32 + step / 2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float weight = lookup[w[int64_t(output + j) * Hidden + col]] * scale;
                value[j] += activation * weight;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) (kind ? ups : gates)[group * 256 + output + j] = BF16(sum);
        }
    }
}

__global__ void moe_down_lut_kernel(const uint8_t* x, const float* xs, const uint8_t* weights,
    const float* scales, const int64_t* indices, BF16* output) {
    __shared__ float lookup[256];
    lookup[threadIdx.x] = e4m3(uint8_t(threadIdx.x));
    __syncthreads();
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64); work < 9 * (Hidden / 4); work += gridDim.x * 4) {
        int group = work / (Hidden / 4), column = (work % (Hidden / 4)) * 4;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        float value[4] = {};
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int col = lane + step * 64;
            float activation = lookup[x[group * 256 + col]] * xs[group * 2 + step / 2];
            float scale = scales[expert * 64 + (column / 128) * 2 + step / 2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float weight = lookup[weights[(int64_t(expert) * Hidden + column + j) * 256 + col]] * scale;
                value[j] += activation * weight;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) output[group * Hidden + column + j] = BF16(sum);
        }
    }
}

__global__ void moe_combine_kernel(const BF16* experts, const float* weights, BF16* output) {
    int col = blockIdx.x * 64 + threadIdx.x;
    float value = float(experts[col]);
    // Keep the old multiply then add order and the BF16 expert output boundary.
    for (int slot = 0; slot < 8; ++slot) value += float(experts[(slot + 1) * Hidden + col]) * weights[slot];
    output[col] = BF16(value);
}

// Packed weights are [expert, output/4, K, 4] bytes in the same allocation
// size as the original [expert, output, K]. One coalesced dword replaces four
// byte loads; decoding and the per-output accumulation order stay unchanged.
__global__ void moe_gate_up_packed_kernel(const uint8_t* x, const float* xs,
    const uint32_t* gw, const float* gs, const uint32_t* uw, const float* us,
    const int64_t* indices, BF16* gates, BF16* ups) {
    __shared__ float lookup[256];
    lookup[threadIdx.x] = e4m3(uint8_t(threadIdx.x));
    __syncthreads();
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
         work < 9 * 2 * 64; work += gridDim.x * 4) {
        int group = work / 128, kind = (work / 64) % 2, tile = work % 64;
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        const uint32_t* weights = (kind ? uw : gw) + (int64_t(expert) * 64 + tile) * Hidden;
        const float* scales = (kind ? us : gs) + expert * 64;
        float value[4] = {};
        #pragma unroll 4
        for (int step = 0; step < Hidden / 64; ++step) {
            int col = lane + step * 64;
            float activation = lookup[x[col]] * xs[step / 2];
            float scale = scales[(tile / 32) * 32 + step / 2];
            uint32_t codes = weights[col];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float weight = lookup[(codes >> (j * 8)) & 255] * scale;
                value[j] += activation * weight;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) (kind ? ups : gates)[group * 256 + tile * 4 + j] = BF16(sum);
        }
    }
}

__global__ void moe_down_packed_kernel(const uint8_t* x, const float* xs,
    const uint32_t* weights, const float* scales, const int64_t* indices, BF16* output) {
    __shared__ float lookup[256];
    lookup[threadIdx.x] = e4m3(uint8_t(threadIdx.x));
    __syncthreads();
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
         work < 9 * (Hidden / 4); work += gridDim.x * 4) {
        int group = work / (Hidden / 4), tile = work % (Hidden / 4);
        int expert = group ? int(indices[group - 1]) : 288;
        assert(expert >= 0 && expert < 289);
        float value[4] = {};
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int col = lane + step * 64;
            float activation = lookup[x[group * 256 + col]] * xs[group * 2 + step / 2];
            float scale = scales[expert * 64 + (tile / 32) * 2 + step / 2];
            uint32_t codes = weights[(int64_t(expert) * (Hidden / 4) + tile) * 256 + col];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float weight = lookup[(codes >> (j * 8)) & 255] * scale;
                value[j] += activation * weight;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(value[j]);
            if (!lane) output[group * Hidden + tile * 4 + j] = BF16(sum);
        }
    }
}

extern "C" int glm_moe_gate_up_packed(const uint8_t* x, const float* xs,
    const void* gw, const float* gs, const void* uw, const float* us,
    const int64_t* indices, void* gates, void* ups, void* stream) {
    hipLaunchKernelGGL(moe_gate_up_packed_kernel, 288, 256, 0, static_cast<hipStream_t>(stream),
        x, xs, static_cast<const uint32_t*>(gw), gs, static_cast<const uint32_t*>(uw), us,
        indices, static_cast<BF16*>(gates), static_cast<BF16*>(ups));
    return int(hipGetLastError());
}
extern "C" int glm_moe_down_packed(const void* x, const void* weights, const float* scales,
    const int64_t* indices, void* output, uint8_t* quantized, float* quant_scales, void* stream) {
    auto st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(activation_quant_kernel, 18, 64, 0, st,
                      static_cast<const BF16*>(x), quantized, quant_scales);
    hipLaunchKernelGGL(moe_down_packed_kernel, 320, 256, 0, st, quantized, quant_scales,
                      static_cast<const uint32_t*>(weights), scales, indices, static_cast<BF16*>(output));
    return int(hipGetLastError());
}

extern "C" int glm_moe_gate_up(const uint8_t* x, const float* xs, const uint8_t* gw, const float* gs,
    const uint8_t* uw, const float* us, const int64_t* indices, void* gates, void* ups, int tile, void* stream) {
    if (tile == 4) hipLaunchKernelGGL(moe_gate_up_tiled_kernel, 288, 256, 0, static_cast<hipStream_t>(stream),
        x, xs, gw, gs, uw, us, indices, static_cast<BF16*>(gates), static_cast<BF16*>(ups));
    else hipLaunchKernelGGL(moe_gate_up_kernel, 320, 256, 0, static_cast<hipStream_t>(stream),
        x, xs, gw, gs, uw, us, indices, static_cast<BF16*>(gates), static_cast<BF16*>(ups));
    return int(hipGetLastError());
}

extern "C" int glm_moe_down(const void* x, const uint8_t* weights, const float* scales,
    const int64_t* indices, void* output, uint8_t* quantized, float* quant_scales, int tile, void* stream) {
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(activation_quant_kernel, 9 * 2, 64, 0, st, static_cast<const BF16*>(x), quantized, quant_scales);
    if (tile == 4) hipLaunchKernelGGL(moe_down_tiled_kernel, 320, 256, 0, st, quantized, quant_scales, weights, scales, indices, static_cast<BF16*>(output));
    else hipLaunchKernelGGL(moe_down_kernel, 320, 256, 0, st, quantized, quant_scales, weights, scales, indices, static_cast<BF16*>(output));
    return int(hipGetLastError());
}

extern "C" int glm_moe_combine(const void* experts, const float* weights, void* output, void* stream) {
    hipLaunchKernelGGL(moe_combine_kernel, Hidden / 64, 64, 0, static_cast<hipStream_t>(stream),
        static_cast<const BF16*>(experts), weights, static_cast<BF16*>(output));
    return int(hipGetLastError());
}

extern "C" int glm_moe_gate_up_lut(const uint8_t* x, const float* xs, const uint8_t* gw, const float* gs,
    const uint8_t* uw, const float* us, const int64_t* indices, void* gates, void* ups, int tile, void* stream) {
    if (tile != 4) return glm_moe_gate_up(x, xs, gw, gs, uw, us, indices, gates, ups, tile, stream);
    hipLaunchKernelGGL(moe_gate_up_lut_kernel, 288, 256, 0, static_cast<hipStream_t>(stream),
        x, xs, gw, gs, uw, us, indices, static_cast<BF16*>(gates), static_cast<BF16*>(ups));
    return int(hipGetLastError());
}

extern "C" int glm_moe_down_lut(const void* x, const uint8_t* weights, const float* scales,
    const int64_t* indices, void* output, uint8_t* quantized, float* quant_scales, int tile, void* stream) {
    if (tile != 4) return glm_moe_down(x, weights, scales, indices, output, quantized, quant_scales, tile, stream);
    hipStream_t st = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(activation_quant_kernel, 18, 64, 0, st, static_cast<const BF16*>(x), quantized, quant_scales);
    hipLaunchKernelGGL(moe_down_lut_kernel, 320, 256, 0, st, quantized, quant_scales, weights, scales, indices, static_cast<BF16*>(output));
    return int(hipGetLastError());
}

__device__ __forceinline__ bool top8_before(float a, int ai, float b, int bi) {
    bool an = isnan(a), bn = isnan(b);
    if (an != bn) return an;
    return (an && bn) ? ai < bi : (a > b || (a == b && ai < bi));
}

__global__ void top8_kernel(const float* scores, int64_t* selected) {
    __shared__ float wave_scores[4];
    __shared__ int wave_ids[4], winner;
    int row = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid / 64;
    int first_id = tid, second_id = tid + 256 < 288 ? tid + 256 : INT32_MAX;
    float first = scores[row * 288 + tid];
    float second = second_id < 288 ? scores[row * 288 + second_id] : -INFINITY;
    for (int slot = 0; slot < 8; ++slot) {
        bool choose_second = top8_before(second, second_id, first, first_id);
        float best = choose_second ? second : first;
        int index = choose_second ? second_id : first_id;
        for (int delta = 32; delta; delta /= 2) {
            float other = __shfl_down(best, delta, 64);
            int other_id = __shfl_down(index, delta, 64);
            if (lane + delta < 64 && top8_before(other, other_id, best, index)) {
                best = other; index = other_id;
            }
        }
        if (!lane) { wave_scores[wave] = best; wave_ids[wave] = index; }
        __syncthreads();
        if (!tid) {
            float value = -INFINITY; int chosen = INT32_MAX;
            for (int w = 0; w < 4; ++w) if (top8_before(wave_scores[w], wave_ids[w], value, chosen)) {
                value = wave_scores[w]; chosen = wave_ids[w];
            }
            winner = chosen;
            selected[row * 8 + slot] = chosen;
        }
        __syncthreads();
        if (first_id == winner) { first = -INFINITY; first_id = INT32_MAX; }
        if (second_id == winner) { second = -INFINITY; second_id = INT32_MAX; }
    }
}

__global__ void top8_rank_kernel(const float* scores, int64_t* selected) {
    int row = blockIdx.x / 288, expert = blockIdx.x % 288, lane = threadIdx.x;
    float own = scores[row * 288 + expert];
    int rank = 0;
    for (int other = lane; other < 288; other += 64)
        rank += int(top8_before(scores[row * 288 + other], other, own, expert));
    for (int delta = 32; delta; delta /= 2) rank += __shfl_down(rank, delta, 64);
    if (!lane && rank < 8) selected[row * 8 + rank] = expert;
}

__global__ void top8_rank_biased_kernel(const float* scores, const float* bias, int64_t* selected) {
    int row = blockIdx.x / 288, expert = blockIdx.x % 288, lane = threadIdx.x;
    float own = scores[row * 288 + expert] + bias[expert];
    int rank = 0;
    for (int other = lane; other < 288; other += 64) {
        float value = scores[row * 288 + other] + bias[other];
        rank += int(top8_before(value, other, own, expert));
    }
    for (int delta = 32; delta; delta /= 2) rank += __shfl_down(rank, delta, 64);
    if (!lane && rank < 8) selected[row * 8 + rank] = expert;
}

__global__ void top8_rank_logits_biased_kernel(const float* logits, const float* bias,
                                                int64_t* selected) {
    int row = blockIdx.x / 288, expert = blockIdx.x % 288, lane = threadIdx.x;
    float own = sigmoid(logits[row * 288 + expert]) + bias[expert];
    int rank = 0;
    for (int other = lane; other < 288; other += 64) {
        float value = sigmoid(logits[row * 288 + other]) + bias[other];
        rank += int(top8_before(value, other, own, expert));
    }
    for (int delta = 32; delta; delta /= 2) rank += __shfl_down(rank, delta, 64);
    if (!lane && rank < 8) selected[row * 8 + rank] = expert;
}

extern "C" int glm_top8(const float* scores, int64_t* selected, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(top8_rank_kernel, rows * 288, 64, 0, static_cast<hipStream_t>(stream), scores, selected);
    return int(hipGetLastError());
}

extern "C" int glm_top8_biased(const float* probabilities, const float* bias,
                                 int64_t* selected, int rows, void* stream) {
    if (rows < 1 || rows > 8 || !bias) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(top8_rank_biased_kernel, rows * 288, 64, 0, static_cast<hipStream_t>(stream), probabilities, bias, selected);
    return int(hipGetLastError());
}

extern "C" int glm_top8_logits_biased(const float* logits, const float* bias,
                                        int64_t* selected, int rows, void* stream) {
    if (rows < 1 || rows > 8 || !bias) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(top8_rank_logits_biased_kernel, rows * 288, 64, 0,
                       static_cast<hipStream_t>(stream), logits, bias, selected);
    return int(hipGetLastError());
}

__global__ void routing_weights_kernel(const float* probabilities, const int64_t* indices,
                                         float* output) {
    int row = blockIdx.x, lane = threadIdx.x;
    float chosen = lane < 8 ? probabilities[row * 288 + indices[row * 8 + lane]] : 0.0f;
    float sum = chosen;
    for (int offset = 1; offset < 8; offset <<= 1) sum += __shfl_down(sum, offset, 64);
    float denominator = __shfl(sum, 0, 64);
    if (lane < 8) output[row * 8 + lane] = (chosen / denominator) * 2.5f;
}

__global__ void routing_weights_logits_kernel(const float* logits, const int64_t* indices,
                                                float* output) {
    int row = blockIdx.x, lane = threadIdx.x;
    float chosen = lane < 8 ? sigmoid(logits[row * 288 + indices[row * 8 + lane]]) : 0.0f;
    float sum = chosen;
    for (int offset = 1; offset < 8; offset <<= 1) sum += __shfl_down(sum, offset, 64);
    float denominator = __shfl(sum, 0, 64);
    if (lane < 8) output[row * 8 + lane] = (chosen / denominator) * 2.5f;
}
extern "C" int glm_routing_weights(const float* probabilities, const int64_t* indices,
                                     float* output, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(routing_weights_kernel, rows, 64, 0, static_cast<hipStream_t>(stream), probabilities, indices, output);
    return int(hipGetLastError());
}

extern "C" int glm_routing_weights_logits(const float* logits, const int64_t* indices,
                                            float* output, int rows, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(routing_weights_logits_kernel, rows, 64, 0,
                       static_cast<hipStream_t>(stream), logits, indices, output);
    return int(hipGetLastError());
}

extern "C" int glm_kda(KDAArguments* args, int rows, void* stream) {
    if (rows < 1 || rows > 8 || args->heads != 8) return int(hipErrorInvalidValue);
    hipLaunchKernelGGL(kda_kernel, rows * args->heads, 128, 0, static_cast<hipStream_t>(stream), *args);
    return int(hipGetLastError());
}

extern "C" int glm_kda_abi_bytes() { return sizeof(KDAArguments); }

// Exercise every codec bit pattern on the host even when the shared GPUs are
// occupied. This function never calls HIP or dereferences a device pointer.
extern "C" void glm_fp8_decode_host(const uint8_t* input, float* output, int count) {
    for (int i = 0; i < count; ++i) output[i] = e4m3(input[i]);
    return;
}

extern "C" void glm_fp8_encode_host(const float* input, uint8_t* output, int count) {
    for (int i = 0; i < count; ++i) output[i] = pack_e4m3(input[i]);
    return;
}
