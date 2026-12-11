// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash NoPE MLA/KPool bring-up. Contiguous owned caches, not the
// SGLang paged-cache ABI. Equations follow SGLang e4da960392ebec03a3e2201a77346b7feccaf0d1.
#include "kernel.cpp"
#include <climits>

struct DSACacheArguments {
    const BF16 *kv, *key, *gate, *kv_norm;
    const float *ln_weight, *ln_bias, *ape;
    const int64_t *requests, *positions;
    BF16* kv_cache;
    uint8_t* index_cache;
    float* scales;
    BF16 *tail_key, *tail_gate;
    int slots, capacity, pools, slot_base;
};

__device__ __forceinline__ float wave_max(float value) {
    for (int d = 32; d; d /= 2) value = fmaxf(value, __shfl_down(value, d, 64));
    return __shfl(value, 0, 64);
}

template<bool Maximum = false>
__device__ float block_reduce(float value, float* scratch) {
    int lane = threadIdx.x & 63, wave = threadIdx.x / 64;
    value = Maximum ? wave_max(value) : wave_sum(value);
    if (!lane) scratch[wave] = value;
    __syncthreads();
    float result = scratch[0];
    for (int i = 1; i < 4; ++i)
        result = Maximum ? fmaxf(result, scratch[i]) : result + scratch[i];
    __syncthreads();
    return result;
}

__device__ __forceinline__ void rotate128(float& x0, float& x1) {
    int lane = threadIdx.x & 63;
    for (int stride = 1; stride < 64; stride *= 2) {
        float p0 = __shfl_xor(x0, stride, 64), p1 = __shfl_xor(x1, stride, 64);
        bool upper = lane & stride;
        x0 = upper ? p0 - x0 : x0 + p0;
        x1 = upper ? p1 - x1 : x1 + p1;
    }
    float a = x0 + x1, b = x0 - x1;
    x0 = float(BF16(a * 0.08838834764831845f));
    x1 = float(BF16(b * 0.08838834764831845f));
    return;
}

__device__ __forceinline__ float index_scale(float x0, float x1) {
    float maximum = wave_max(fmaxf(fabsf(x0), fabsf(x1)));
    union { float f; uint32_t u; } bits;
    bits.f = fmaxf(maximum, 1e-4f) * (1.0f / 448.0f);
    uint32_t exponent = (bits.u >> 23) & 255;
    exponent += (bits.u & 0x7fffff) != 0;
    bits.u = exponent << 23;
    return bits.f;
}

__global__ void dsa_write_kernel(DSACacheArguments a) {
    __shared__ float reduction[4], normalized_key[128], pooled[128];
    int row = blockIdx.x, d = threadIdx.x;
    int64_t request = a.requests[row], position = a.positions[row];
    if (request <= 0 || request >= a.slots || position < 0 || position >= a.capacity) return;
    float v0 = float(a.kv[row * 512 + d]), v1 = float(a.kv[row * 512 + d + 256]);
    float inverse = rsqrtf(block_reduce(v0 * v0 + v1 * v1, reduction) / 512.0f + 1e-5f);
    int64_t target = ((request - a.slot_base) * a.capacity + position) * 512;
    a.kv_cache[target + d] = BF16(v0 * inverse * float(a.kv_norm[d]));
    a.kv_cache[target + d + 256] = BF16(v1 * inverse * float(a.kv_norm[d + 256]));
    float key = d < 128 ? float(a.key[row * 128 + d]) : 0.0f;
    float mean = block_reduce(key, reduction) / 128.0f;
    float centered = d < 128 ? key - mean : 0.0f;
    float variance = block_reduce(centered * centered, reduction) / 128.0f;
    if (d < 128) normalized_key[d] = float(BF16(centered * rsqrtf(variance + 1e-6f) * a.ln_weight[d] + a.ln_bias[d]));
    __syncthreads();
    int phase = position % 4;
    int64_t ring = (request - a.slot_base) * 4 * 128;
    if (phase == 3) {
        if (d < 128) {
            float score[4], key_value[4], maximum = -INFINITY;
            for (int j = 0; j < 4; ++j) {
                key_value[j] = j == 3 ? normalized_key[d] : float(a.tail_key[ring + j * 128 + d]);
                score[j] = (j == 3 ? float(a.gate[row * 128 + d]) : float(a.tail_gate[ring + j * 128 + d])) + a.ape[j * 128 + d];
                maximum = fmaxf(maximum, score[j]);
            }
            float numerator = 0.0f, denominator = 0.0f;
            for (int j = 0; j < 4; ++j) {
                float probability = expf(score[j] - maximum);
                numerator += probability * key_value[j];
                denominator += probability;
            }
            pooled[d] = float(BF16(numerator / denominator));
        }
        __syncthreads();
        if (d < 64) {
            float x0 = pooled[d], x1 = pooled[d + 64];
            rotate128(x0, x1);
            float scale = index_scale(x0, x1);
            int64_t slot = (request - a.slot_base) * a.pools + position / 4;
            a.index_cache[slot * 128 + d] = pack_e4m3(x0 / scale);
            a.index_cache[slot * 128 + d + 64] = pack_e4m3(x1 / scale);
            if (!d) a.scales[slot] = scale;
        }
    }
    // No consumer needs the old phase-3 slot: all four keys have been read.
    if (d < 128) {
        a.tail_key[ring + phase * 128 + d] = BF16(normalized_key[d]);
        a.tail_gate[ring + phase * 128 + d] = a.gate[row * 128 + d];
    }
    return;
}

__global__ void index_query_kernel(const BF16* query, uint8_t* output, float* scales) {
    int lane = threadIdx.x;
    int64_t base = int64_t(blockIdx.x) * 128;
    float x0 = float(query[base + lane]), x1 = float(query[base + lane + 64]);
    rotate128(x0, x1);
    float scale = index_scale(x0, x1);
    output[base + lane] = pack_e4m3(x0 / scale);
    output[base + lane + 64] = pack_e4m3(x1 / scale);
    if (!lane) scales[blockIdx.x] = scale;
    return;
}

__global__ void index_score_kernel(const uint8_t* query, const float* qs, const float* weights,
    const int64_t* requests, const int64_t* positions, const uint8_t* keys, const float* ks,
    float* output, int rows, int slots, int pools, int slot_base) {
    int lane = threadIdx.x & 63;
    int row = blockIdx.y;
    int groups = min(pools, max(0, (int(positions[row]) + 1) / 4));
    for (int pool = blockIdx.x * 4 + threadIdx.x / 64; pool < groups; pool += gridDim.x * 4) {
        int64_t request = requests[row];
        float score = -INFINITY;
        if (request > 0 && request < slots) {
            int64_t base = ((request - slot_base) * pools + pool) * 128;
            float k0 = e4m3(keys[base + lane]), k1 = e4m3(keys[base + lane + 64]);
            score = 0.0f;
            for (int head = 0; head < 32; ++head) {
                int qb = (row * 32 + head) * 128;
                float dot = wave_sum(e4m3(query[qb + lane]) * k0 + e4m3(query[qb + lane + 64]) * k1);
                float weight = weights[row * 32 + head] * qs[row * 32 + head];
                weight *= 0.08838834764831845f;
                weight *= 0.1767766952966369f;
                score += fmaxf(dot, 0.0f) * weight;
            }
            score *= ks[(request - slot_base) * pools + pool];
        }
        if (!lane) output[row * pools + pool] = score;
    }
    return;
}

__device__ __forceinline__ bool before(float a, int ai, float b, int bi) {
    return a > b || (a == b && ai < bi);
}

template<bool Merge>
__global__ void pool_sort_kernel(const float* scores, const int* indices, float* output,
    int* out_indices, const int64_t* positions, int width, int lists) {
    __shared__ float value[1024];
    __shared__ int index[1024];
    int row = blockIdx.x / lists, list = blockIdx.x % lists;
    if ((max(int(positions[row]) + 1, 0) / 4) <= 512) return;
    for (int i = threadIdx.x; i < 1024; i += 256) {
        if constexpr (Merge) {
            int source_list = list * 2 + (i >= 512);
            int j = i < 512 ? i : 1023 - i;
            int64_t source = (int64_t(row) * lists * 2 + source_list) * 512 + j;
            value[i] = scores[source]; index[i] = indices[source];
        } else {
            int pool = list * 1024 + i;
            bool valid = pool < width && pool < (positions[row] + 1) / 4;
            value[i] = valid ? scores[int64_t(row) * width + pool] : -INFINITY;
            index[i] = valid ? pool : INT_MAX;
        }
    }
    __syncthreads();
    for (int size = Merge ? 1024 : 2; size <= 1024; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            for (int i = threadIdx.x; i < 1024; i += 256) {
                int other = i ^ stride;
                if (i < other) {
                    bool swap = (i & size) == 0 ? before(value[other], index[other], value[i], index[i])
                                               : before(value[i], index[i], value[other], index[other]);
                    if (swap) {
                        float v = value[i]; value[i] = value[other]; value[other] = v;
                        int j = index[i]; index[i] = index[other]; index[other] = j;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < 512; i += 256) {
        int64_t destination = (int64_t(row) * lists + list) * 512 + i;
        output[destination] = value[i]; out_indices[destination] = index[i];
    }
    return;
}

__global__ void token_selection_kernel(const int* indices, const int64_t* positions, int* selected) {
    int row = blockIdx.x;
    int length = max(int(positions[row]) + 1, 0), groups = length / 4;
    int count = groups <= 512 ? length : 2048 + length % 4;
    for (int i = threadIdx.x; i < 2051; i += 256) {
        int token = -1;
        if (i < count) token = groups <= 512 ? i : (i < 2048 ? indices[row * 512 + i / 4] * 4 + i % 4 : groups * 4 + i - 2048);
        selected[row * 2051 + i] = token;
    }
    return;
}

template<bool Value>
__global__ void latent_project_kernel(const BF16* input, const BF16* weights, BF16* output, int rows) {
    constexpr int N = Value ? 256 : 512, K = Value ? 512 : 256;
    int lane = threadIdx.x & 63;
    for (int work = blockIdx.x * 4 + threadIdx.x / 64; work < rows * 8 * N; work += gridDim.x * 4) {
        int column = work % N, head = (work / N) % 8, row = work / (N * 8);
        float value = 0.0f;
        for (int k = lane; k < K; k += 64) {
            int64_t w = Value ? (int64_t(head) * 512 + 256 + column) * 512 + k
                              : (int64_t(head) * 512 + k) * 512 + column;
            value += float(input[(row * 8 + head) * K + k]) * float(weights[w]);
        }
        value = wave_sum(value);
        if (!lane) output[work] = BF16(value);
    }
    return;
}

template<bool ShortOnly = false>
__global__ void latent_attention_kernel(const BF16* query, const int* selected,
    const int64_t* requests, const int64_t* positions, const BF16* cache, BF16* output,
    int slots, int capacity, int slot_base) {
    __shared__ float scores[2051], q[512], reduction[4];
    int row = blockIdx.x / 8, head = blockIdx.x % 8, tid = threadIdx.x;
    int64_t request = requests[row], position = positions[row];
    int count = min(max(int(position) + 1, 0), 2051);
    if constexpr (ShortOnly) { if (count > 64) return; }
    q[tid] = float(query[(row * 8 + head) * 512 + tid]);
    q[tid + 256] = float(query[(row * 8 + head) * 512 + tid + 256]);
    __syncthreads();
    float local_max = -INFINITY;
    for (int i = tid; i < count; i += 256) {
        int token = selected[row * 2051 + i];
        float score = -INFINITY;
        if (request > 0 && request < slots && token >= 0 && token <= position && token < capacity) {
            const BF16* key = cache + ((request - slot_base) * capacity + token) * 512;
            score = 0.0f;
            for (int k = 0; k < 512; ++k) score += q[k] * float(key[k]);
            score *= 0.0625f;
        }
        scores[i] = score;
        local_max = fmaxf(local_max, score);
    }
    float maximum = block_reduce<true>(local_max, reduction), local_sum = 0.0f;
    for (int i = tid; i < count; i += 256) {
        float probability = isfinite(scores[i]) ? expf(scores[i] - maximum) : 0.0f;
        scores[i] = probability;
        local_sum += probability;
    }
    float denominator = block_reduce(local_sum, reduction);
    for (int column = tid; column < 512; column += 256) {
        float value = 0.0f;
        for (int i = 0; i < count; ++i) {
            int token = selected[row * 2051 + i];
            if (scores[i] > 0.0f) value += scores[i] * float(cache[((request - slot_base) * capacity + token) * 512 + column]);
        }
        output[(row * 8 + head) * 512 + column] = BF16(denominator > 0.0f ? value / denominator : 0.0f);
    }
    return;
}

template<bool Value>
__global__ void latent_project_tiled_kernel(const BF16* input, const BF16* weights,
                                            BF16* output, int rows) {
    constexpr int N = Value ? 256 : 512, K = Value ? 512 : 256;
    int lane = threadIdx.x & 63;
    for (int work = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 64);
         work < rows * 8 * (N / 4); work += gridDim.x * 4) {
        int column = (work % (N / 4)) * 4;
        int head = (work / (N / 4)) % 8, row = work / (8 * (N / 4));
        float values[4] = {};
        #pragma unroll
        for (int k = lane; k < K; k += 64) {
            float x = float(input[(row * 8 + head) * K + k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int64_t w = Value ? (int64_t(head) * 512 + 256 + column + j) * K + k
                                  : (int64_t(head) * N + column + j) * K + k;
                values[j] += x * float(weights[w]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = wave_sum(values[j]);
            if (!lane) output[(row * 8 + head) * N + column + j] = BF16(sum);
        }
    }
}

// Long requests expose independent token dots to the whole device. The dot
// and value sums retain their original ascending order; only their placement
// changes. Short requests keep the original fused kernel.
__global__ void latent_score_parallel_kernel(const BF16* query, const int* selected,
    const int64_t* requests, const int64_t* positions, const BF16* cache,
    float* scores, int slots, int capacity, int slot_base, int chunks) {
    __shared__ float q[512];
    int task = blockIdx.x / chunks, chunk = blockIdx.x % chunks;
    int row = task / 8, head = task % 8, tid = threadIdx.x;
    int count = min(max(int(positions[row]) + 1, 0), 2051);
    if (count <= 64 || chunk * 64 >= count) return;
    for (int k = tid; k < 512; k += 64) q[k] = float(query[task * 512 + k]);
    __syncthreads();
    int i = chunk * 64 + tid;
    if (i >= count) return;
    int token = selected[row * 2051 + i];
    int64_t request = requests[row], position = positions[row];
    float score = -INFINITY;
    if (request > 0 && request < slots && token >= 0 && token <= position && token < capacity) {
        const BF16* key = cache + ((request - slot_base) * capacity + token) * 512;
        score = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 512; ++k) score += q[k] * float(key[k]);
        score *= 0.0625f;
    }
    scores[task * 2051 + i] = score;
}

__global__ void latent_softmax_parallel_kernel(float* scores, float* denominators,
                                                const int64_t* positions) {
    __shared__ float reduction[4];
    int task = blockIdx.x, tid = threadIdx.x;
    int count = min(max(int(positions[task / 8]) + 1, 0), 2051);
    if (count <= 64) return;
    float* values = scores + task * 2051;
    float local_max = -INFINITY;
    for (int i = tid; i < count; i += 256) local_max = fmaxf(local_max, values[i]);
    float maximum = block_reduce<true>(local_max, reduction), local_sum = 0.0f;
    for (int i = tid; i < count; i += 256) {
        float probability = isfinite(values[i]) ? expf(values[i] - maximum) : 0.0f;
        values[i] = probability;
        local_sum += probability;
    }
    float denominator = block_reduce(local_sum, reduction);
    if (!tid) denominators[task] = denominator;
}

__global__ void latent_value_parallel_kernel(const float* scores, const float* denominators,
    const int* selected, const int64_t* requests, const int64_t* positions,
    const BF16* cache, BF16* output, int capacity, int slot_base) {
    int task = blockIdx.x / 8, column = (blockIdx.x % 8) * 64 + threadIdx.x;
    int row = task / 8;
    int count = min(max(int(positions[row]) + 1, 0), 2051);
    if (count <= 64) return;
    int64_t request = requests[row];
    float value = 0.0f;
    for (int base = 0; base < count; base += 8) {
        float probabilities[8], values[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = base + j;
            float probability = i < count ? scores[task * 2051 + i] : 0.0f;
            int token = i < count ? selected[row * 2051 + i] : 0;
            // Zero-probability entries can carry -1. Use the reserved/first
            // cache row so every prefetch remains in bounds, then skip its add.
            int safe_token = probability > 0.0f ? token : 0;
            probabilities[j] = probability;
            values[j] = float(cache[((request - slot_base) * capacity + safe_token) * 512 + column]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (probabilities[j] > 0.0f) value += probabilities[j] * values[j];
    }
    float denominator = denominators[task];
    output[task * 512 + column] = BF16(denominator > 0.0f ? value / denominator : 0.0f);
}

extern "C" int glm_dsa_cache_abi_bytes() { return sizeof(DSACacheArguments); }
extern "C" int glm_dsa_write(DSACacheArguments* args, int rows, void* stream) {
    hipLaunchKernelGGL(dsa_write_kernel, rows, 256, 0, static_cast<hipStream_t>(stream), *args);
    return int(hipGetLastError());
}
extern "C" int glm_dsa_quantize(const void* input, void* output, void* scales, int rows, void* stream) {
    hipLaunchKernelGGL(index_query_kernel, rows * 32, 64, 0, static_cast<hipStream_t>(stream),
                      static_cast<const BF16*>(input), static_cast<uint8_t*>(output), static_cast<float*>(scales));
    return int(hipGetLastError());
}
extern "C" int glm_dsa_score(const void* q, const void* qs, const void* weights, const void* requests,
    const void* positions, const void* keys, const void* ks, void* scores, int rows, int slots, int pools, int slot_base, void* stream) {
    hipLaunchKernelGGL(index_score_kernel, dim3(min(80, (pools + 3) / 4), rows), 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const uint8_t*>(q), static_cast<const float*>(qs), static_cast<const float*>(weights),
        static_cast<const int64_t*>(requests), static_cast<const int64_t*>(positions), static_cast<const uint8_t*>(keys),
        static_cast<const float*>(ks), static_cast<float*>(scores), rows, slots, pools, slot_base);
    return int(hipGetLastError());
}
extern "C" int glm_dsa_sort(const void* values, const void* indices, void* output, void* out_indices,
    const void* positions, int rows, int width, int lists, int merge, void* stream) {
    if (merge) hipLaunchKernelGGL(pool_sort_kernel<true>, rows * lists, 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const float*>(values), static_cast<const int*>(indices), static_cast<float*>(output),
        static_cast<int*>(out_indices), static_cast<const int64_t*>(positions), width, lists);
    else hipLaunchKernelGGL(pool_sort_kernel<false>, rows * lists, 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const float*>(values), nullptr, static_cast<float*>(output), static_cast<int*>(out_indices),
        static_cast<const int64_t*>(positions), width, lists);
    return int(hipGetLastError());
}
extern "C" int glm_dsa_select(const void* indices, const void* positions, void* selected, int rows, void* stream) {
    hipLaunchKernelGGL(token_selection_kernel, rows, 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const int*>(indices), static_cast<const int64_t*>(positions), static_cast<int*>(selected));
    return int(hipGetLastError());
}
extern "C" int glm_dsa_project(const void* input, const void* weights, void* output, int rows, int value, void* stream) {
    if (value) hipLaunchKernelGGL(latent_project_kernel<true>, 80, 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const BF16*>(input), static_cast<const BF16*>(weights), static_cast<BF16*>(output), rows);
    else hipLaunchKernelGGL(latent_project_kernel<false>, 80, 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const BF16*>(input), static_cast<const BF16*>(weights), static_cast<BF16*>(output), rows);
    return int(hipGetLastError());
}
extern "C" int glm_dsa_project_tiled(const void* input, const void* weights, void* output,
                                      int rows, int value, void* stream) {
    if (rows < 1 || rows > 8) return int(hipErrorInvalidValue);
    if (value) hipLaunchKernelGGL(latent_project_tiled_kernel<true>, min(320, rows * 128), 256, 0,
        static_cast<hipStream_t>(stream), static_cast<const BF16*>(input), static_cast<const BF16*>(weights),
        static_cast<BF16*>(output), rows);
    else hipLaunchKernelGGL(latent_project_tiled_kernel<false>, min(320, rows * 256), 256, 0,
        static_cast<hipStream_t>(stream), static_cast<const BF16*>(input), static_cast<const BF16*>(weights),
        static_cast<BF16*>(output), rows);
    return int(hipGetLastError());
}
extern "C" int glm_dsa_attention(const void* query, const void* selected, const void* requests,
    const void* positions, const void* cache, void* output, int rows, int slots, int capacity, int slot_base, void* stream) {
    hipLaunchKernelGGL(latent_attention_kernel<false>, rows * 8, 256, 0, static_cast<hipStream_t>(stream),
        static_cast<const BF16*>(query), static_cast<const int*>(selected), static_cast<const int64_t*>(requests),
        static_cast<const int64_t*>(positions), static_cast<const BF16*>(cache), static_cast<BF16*>(output), slots, capacity, slot_base);
    return int(hipGetLastError());
}

extern "C" int glm_dsa_attention_parallel(const void* query, const void* selected, const void* requests,
    const void* positions, const void* cache, void* output, float* scores, float* denominators,
    int rows, int slots, int capacity, int slot_base, void* stream) {
    if (rows < 1 || rows > 8 || capacity < 1 || slots < 2) return int(hipErrorInvalidValue);
    auto s = static_cast<hipStream_t>(stream);
    auto q = static_cast<const BF16*>(query), kv = static_cast<const BF16*>(cache);
    auto ids = static_cast<const int*>(selected);
    auto req = static_cast<const int64_t*>(requests), pos = static_cast<const int64_t*>(positions);
    auto out = static_cast<BF16*>(output);
    hipLaunchKernelGGL(latent_attention_kernel<true>, rows * 8, 256, 0, s,
                      q, ids, req, pos, kv, out, slots, capacity, slot_base);
    int chunks = (min(capacity, 2051) + 63) / 64;
    hipLaunchKernelGGL(latent_score_parallel_kernel, rows * 8 * chunks, 64, 0, s,
                      q, ids, req, pos, kv, scores, slots, capacity, slot_base, chunks);
    hipLaunchKernelGGL(latent_softmax_parallel_kernel, rows * 8, 256, 0, s, scores, denominators, pos);
    hipLaunchKernelGGL(latent_value_parallel_kernel, rows * 64, 64, 0, s,
                      scores, denominators, ids, req, pos, kv, out, capacity, slot_base);
    return int(hipGetLastError());
}
