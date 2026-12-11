// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#include <cstdint>

namespace {

using Bf16 = __bf16;
constexpr int HIDDEN = 5120, INNER = 288, EXPERTS = 384, TOP_K = 6;
constexpr int BLOCKS = 64, LANES = 64, THREADS = 256;

struct Args {
    const Bf16* x;
    const int32_t* ids;
    const float* weights;
    const uint8_t* w13;
    const uint8_t* w2;
    const float* s13;
    const float* s2;
    Bf16* out;
    Bf16* activated;
    float scale;
};

__device__ float bf16_round(float x) {
    return static_cast<float>(static_cast<Bf16>(x));
}

template <int N>
__device__ void quantize(const Bf16* x, int8_t* out, float* scale) {
    __shared__ float wave_max[THREADS / LANES];
    const int tid = threadIdx.x;
    const int lane = tid % LANES;
    float amax = 1e-10f;
    for (int i = tid; i < N; i += THREADS)
        amax = fmaxf(amax, fabsf(static_cast<float>(x[i])));
    for (int offset = LANES / 2; offset; offset /= 2)
        amax = fmaxf(amax, __shfl_xor(amax, offset, LANES));
    if (lane == 0)
        wave_max[tid / LANES] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
    if (tid == 0)
        *scale = amax / 127.0f;
    const float inv = 127.0f / amax;
    for (int i = tid; i < N; i += THREADS)
        out[i] = static_cast<int8_t>(nearbyintf(static_cast<float>(x[i]) * inv));
}

template <int K, int WIDTH>
__device__ int dot_int4(const int8_t* x, const uint8_t* w, int lane) {
    const auto* x4 = reinterpret_cast<const int32_t*>(x);
    const auto* w4 = reinterpret_cast<const uint16_t*>(w);
    int acc = 0;
    for (int i = lane; i < K / 4; i += WIDTH) {
        // The four INT4 nibbles are low-first, stored as signed value + 8.
        const uint32_t packed = w4[i];
        const uint32_t bytes = (packed & 0xf) | ((packed & 0xf0) << 4)
                             | ((packed & 0xf00) << 8) | ((packed & 0xf000) << 12);
        const uint32_t signed_bytes = (bytes + 0x78787878u) ^ 0x80808080u;
        acc = __builtin_amdgcn_sdot4(x4[i], signed_bytes, acc, false);
    }
    for (int offset = WIDTH / 2; offset; offset /= 2)
        acc += __shfl_down(acc, offset, WIDTH);
    return acc;
}

__global__ void routed_int4_gate_up(Args p) {
    alignas(4) __shared__ int8_t input[HIDDEN];
    __shared__ float input_scale;
    const int lane = threadIdx.x % LANES;
    const int wave = (blockIdx.x * THREADS + threadIdx.x) / LANES;
    constexpr int WAVES = BLOCKS * THREADS / LANES;

    quantize<HIDDEN>(p.x, input, &input_scale);
    __syncthreads();

    for (int i = wave; i < TOP_K * INNER; i += WAVES) {
        const int slot = i / INNER, col = i % INNER;
        const int expert = p.ids[slot];
        if (expert < 0 || expert >= EXPERTS) {
            if (lane == 0) p.activated[i] = static_cast<Bf16>(0.0f);
            continue;
        }
        const int channel = expert * (2 * INNER) + col;
        const uint8_t* gate = p.w13 + channel * (HIDDEN / 2);
        const uint8_t* up = gate + INNER * (HIDDEN / 2);
        const int gate_dot = dot_int4<HIDDEN, LANES>(input, gate, lane);
        const int up_dot = dot_int4<HIDDEN, LANES>(input, up, lane);
        if (lane == 0) {
            const float g = fminf(bf16_round(gate_dot * input_scale * p.s13[channel]), 10.0f);
            const float u = fmaxf(-10.0f, fminf(
                bf16_round(up_dot * input_scale * p.s13[channel + INNER]), 10.0f));
            // The HCU SiLU kernel rounds its gate to BF16 before multiplication.
            const float silu = bf16_round(g * (1.0f / (1.0f + expf(-g))));
            p.activated[i] = static_cast<Bf16>(silu * u);
        }
    }
}

__global__ void routed_int4_down(Args p) {
    alignas(4) __shared__ int8_t input[TOP_K][INNER];
    __shared__ float scale[TOP_K];
    const int lane = threadIdx.x % LANES;

    for (int slot = threadIdx.x / LANES; slot < TOP_K; slot += THREADS / LANES) {
        const Bf16* activated = p.activated + slot * INNER;
        float amax = 1e-10f;
        for (int i = lane; i < INNER; i += LANES)
            amax = fmaxf(amax, fabsf(static_cast<float>(activated[i])));
        for (int offset = LANES / 2; offset; offset /= 2)
            amax = fmaxf(amax, __shfl_xor(amax, offset, LANES));
        if (lane == 0) scale[slot] = amax / 127.0f;
        const float inv = 127.0f / amax;
        for (int i = lane; i < INNER; i += LANES)
            input[slot][i] = static_cast<int8_t>(nearbyintf(static_cast<float>(activated[i]) * inv));
    }
    __syncthreads();

    constexpr int WIDTH = 16, TILES = BLOCKS * THREADS / WIDTH;
    const int sublane = threadIdx.x % WIDTH;
    for (int col = (blockIdx.x * THREADS + threadIdx.x) / WIDTH; col < HIDDEN; col += TILES) {
        float sum = 0.0f;
        for (int slot = 0; slot < TOP_K; ++slot) {
            const int expert = p.ids[slot];
            if (expert < 0 || expert >= EXPERTS) continue;
            const int channel = expert * HIDDEN + col;
            const int dot = dot_int4<INNER, WIDTH>(input[slot], p.w2 + channel * (INNER / 2), sublane);
            if (sublane == 0)
                sum += bf16_round(dot * scale[slot] * p.s2[channel] * p.weights[slot]);
        }
        if (sublane == 0)
            p.out[col] = static_cast<Bf16>(sum * p.scale);
    }
}

void routed_moe(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                const at::Tensor& w13, const at::Tensor& w2,
                const at::Tensor& s13, const at::Tensor& s2, at::Tensor out, double scale) {
    const auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == dtype && t.sizes() == shape,
                    "gfx938 channel INT4 MoE expected a contiguous ", dtype, " tensor ", shape,
                    " on ", x.device());
    };
    check(x, at::kBFloat16, {1, HIDDEN});
    check(out, at::kBFloat16, {1, HIDDEN});
    check(ids, at::kInt, {1, TOP_K});
    check(weights, at::kFloat, {1, TOP_K});
    check(w13, at::kByte, {EXPERTS, 2 * INNER, HIDDEN / 2});
    check(w2, at::kByte, {EXPERTS, HIDDEN, INNER / 2});
    check(s13, at::kFloat, {EXPERTS, 2 * INNER, 1});
    check(s2, at::kFloat, {EXPERTS, HIDDEN, 1});
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto activated = at::empty({TOP_K, INNER}, x.options());
    Args args{
        static_cast<const Bf16*>(x.data_ptr()), ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
        w13.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), s13.data_ptr<float>(), s2.data_ptr<float>(),
        static_cast<Bf16*>(out.data_ptr()), static_cast<Bf16*>(activated.data_ptr()),
        static_cast<float>(scale)
    };
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.device().index()).stream();
    hipLaunchKernelGGL(routed_int4_gate_up, dim3(BLOCKS), dim3(THREADS), 0, stream, args);
    C10_HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(routed_int4_down, dim3(BLOCKS), dim3(THREADS), 0, stream, args);
    C10_HIP_CHECK(hipGetLastError());
}
}  // namespace

#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("routed_moe(Tensor x, Tensor ids, Tensor weights, Tensor w13, Tensor w2, "
          "Tensor s13, Tensor s2, Tensor(a!) out, float scale) -> ()");
    m.impl("routed_moe", at::kCUDA, &routed_moe);
}
