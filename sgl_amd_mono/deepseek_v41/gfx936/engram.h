// SPDX-License-Identifier: Apache-2.0
// Per-rank host Engram shards. K2 exchanges the next layer's hashes with
// dispatch and completes the lookup before combine. K1 consumes local rows.
#pragma once

#include <hip/hip_fp8.h>
#include "hc_boundary.h"

namespace dsv41_gfx936::engram {

constexpr int Hashes = 24, Width = 256, Input = Hashes * Width;
constexpr int Hidden = hc::Hidden, Output = (hc::Copies + 1) * Hidden;
constexpr int MaxRows = 6;

struct Exchange {
    int ids[MaxRows * Hashes];
    alignas(256) bf16 values[MaxRows * Input];
};

struct Shard {
    const int64_t* hashes;
    const uint8_t *weights, *scales;
    int start, rows, stride;
};

__device__ inline void prepare(const Shard& a, Exchange* own, int tokens) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i < Hashes * MaxRows)
        own->ids[i] = i < tokens * Hashes ? a.hashes[(i / Hashes) * a.stride + i % Hashes] : -1;
    if (i < tokens * Input / 4)
        reinterpret_cast<uint2*>(own->values)[i] = uint2{};
    __threadfence_system();
}

template <int Ranks, typename Mailbox>
__device__ inline void gather(const Shard& a, const int64_t* peers) {
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    constexpr int PerRank = Hashes * MaxRows;
    for (int job = blockIdx.x + wave * Blocks; job < Ranks * PerRank; job += Blocks * (Threads / 64)) {
        auto* box = &reinterpret_cast<Mailbox*>(peers[job / PerRank])->engram;
        const int idx = job % PerRank;
        const int local = box->ids[idx] - a.start;
        if (local < 0 || local >= a.rows) continue;
        const int64_t offset = int64_t(local) * Width + lane * 4;
        const auto pack = *reinterpret_cast<const uint32_t*>(a.weights + offset);
        const unsigned exponent = a.scales[offset / 32];
        const float scale = __uint_as_float(exponent ? exponent << 23 : 0x00400000u);
        auto* out = box->values + idx * Width + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto byte = static_cast<uint8_t>(pack >> (j * 8));
            const float value = __half2float(__half(__hip_cvt_fp8_to_halfraw(byte, __HIP_E4M3)));
            out[j] = static_cast<bf16>(value * scale);
        }
    }
}

__device__ inline float mul(float x, float y) {
    float z;
    asm("v_mul_f32 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
    return z;
}

struct Gate {
    const bf16* x;
    bf16* kv;
    const bf16 *q_weight, *k_weight;
    bf16* out;
    float eps, clamp;
};

__device__ inline void gate(const Gate& a, int tokens) {
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row >= tokens * hc::Copies) return;
    const int t = row / hc::Copies, c = row % hc::Copies;
    const bf16* x = a.x + row * Hidden;
    const bf16* k = a.kv + t * Output + c * Hidden;
    const bf16* v = a.kv + t * Output + hc::Copies * Hidden;
    __shared__ float parts[3][4];
    float sq = 0.f, sk = 0.f, dot = 0.f;
    // DTK disables contraction in this Triton kernel.
#pragma unroll
    for (int base = tid * 8; base < Hidden; base += Threads * 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = base + i;
            const float q = static_cast<float>(x[j]), key = static_cast<float>(k[j]);
            const float w = float(a.q_weight[c * Hidden + j]) * float(a.k_weight[c * Hidden + j]);
            sq += q * q;
            sk += key * key;
            dot += mul(q * w, key);
        }
    }
    sq = hc::wave_sum(sq);
    sk = hc::wave_sum(sk);
    dot = hc::wave_sum(dot);
    if (tid % 64 == 0) {
        parts[0][tid / 64] = sq;
        parts[1][tid / 64] = sk;
        parts[2][tid / 64] = dot;
    }
    __syncthreads();
    auto total = [&](int i) {
        return (parts[i][0] + parts[i][2]) + (parts[i][1] + parts[i][3]);
    };
    const float scale = __builtin_amdgcn_rsqf(total(0) / Hidden + a.eps) * __builtin_amdgcn_rsqf(total(1) / Hidden + a.eps);
    const float z = (total(2) * scale) * (1.f / sqrtf(float(Hidden)));
    const float p = copysignf(__builtin_amdgcn_sqrtf(fmaxf(fabsf(z), a.clamp)), z);
    const float gate = 1.f / (1.f + hc::triton_exp(-p));
    for (int col = tid; col < Hidden; col += Threads)
        a.out[row * Hidden + col] = static_cast<bf16>(static_cast<float>(x[col]) +
                                                     mul(gate, static_cast<float>(v[col])));
}

}  // namespace dsv41_gfx936::engram
