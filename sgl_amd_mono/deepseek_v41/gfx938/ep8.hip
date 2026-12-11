// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#include <cstdint>

namespace {
using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x4 = int __attribute__((ext_vector_type(4)));

constexpr int WAVE = 64, WAVES_PER_BLOCK = 4;

template <int N, int K>
__global__ void expert_projection(
    const int8_t* activations, const float* activation_scales,
    const uint32_t* packed, const float* weight_scales, const int32_t* mask,
    __bf16* output, int rows
) {
    const int expert = blockIdx.x;
    const int valid = min(rows, mask[expert]);
    if (valid <= 0) return;

    const int lane = threadIdx.x % WAVE;
    const int wave = blockIdx.y * WAVES_PER_BLOCK + threadIdx.x / WAVE;
    const int n_lane = lane % 16, k_lane = lane / 16;
    const auto* weights = packed + expert * (N * K / 8);
    const int n_base = wave * 16;
    const int n = n_base + n_lane;
    // HIPC N32 interchanges the two 2-bit groups above bit zero.
    const int physical = ((n & 6) << 2) | ((n & 24) >> 2) | (n & 1);
    const auto* column = weights + (n / 32) * 256 + physical * 2
                        + (k_lane / 2) * 64 + k_lane % 2;
    const float weight_scale = weight_scales[expert * N + n];
    for (int first = 0; first < valid; first += 16) {
        const int a_row = first + n_lane;
        const auto* a = activations + (expert * rows + min(a_row, valid - 1)) * K;
        I32x4 acc{};
#pragma unroll 4
        for (int k = 0; k < K; k += 32) {
            // Each N32 tile packs four 16-K pieces of one 64-K block.
            // High and low nibbles represent consecutive groups of four.
            const int offset = (k / 64) * (N / 32) * 256 + (k % 64) * 4;
            const uint32_t word = column[offset];
            const I32x2 weight{
                static_cast<int>(word & 0xf0f0f0f0u),
                static_cast<int>((word << 4) & 0xf0f0f0f0u),
            };
            const auto x = *reinterpret_cast<const I32x2*>(a + k + k_lane * 8);
            acc = __builtin_hcu_mmac_i32_16x16x32_i8(weight, x, acc);
        }
        for (int i = 0; i < 4; ++i) {
            const int row = first + k_lane + 4 * i;
            if (row < valid) {
                const int index = expert * rows + row;
                output[index * N + n] = static_cast<__bf16>(
                    static_cast<float>(acc[i]) * activation_scales[index] * weight_scale
                );
            }
        }
    }
}

void project(const at::Tensor& x, const at::Tensor& sx, const at::Tensor& weights,
             const at::Tensor& sw, const at::Tensor& mask, at::Tensor out) {
    TORCH_CHECK(x.dim() == 3 && out.dim() == 3, "expected expert-major matrices");
    const auto e = x.size(0), rows = x.size(1), k = x.size(2), n = out.size(2);
    TORCH_CHECK(e > 0 && e <= 48 && rows > 0 && rows <= 256, "unsupported expert buffer capacity");
    const auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == dtype && t.sizes() == shape,
                    "expected contiguous ", dtype, " tensor ", shape, " on ", x.device());
    };
    check(x, at::kChar, {e, rows, k});
    check(sx, at::kFloat, {e, rows, 1});
    check(weights, at::kChar, {e, n, k / 2});
    check(sw, at::kFloat, {e, n, 1});
    check(mask, at::kInt, {e});
    check(out, at::kBFloat16, {e, rows, n});
    const auto kernel = k == 5120 && n == 4608 ? expert_projection<4608, 5120>
                        : k == 2304 && n == 5120 ? expert_projection<5120, 2304>
                        : nullptr;
    TORCH_CHECK(kernel, "unsupported HIPC projection ", k, " -> ", n);
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.device().index()).stream();
    hipLaunchKernelGGL(kernel, dim3(e, n / (WAVES_PER_BLOCK * 16)), dim3(WAVE * WAVES_PER_BLOCK), 0, stream,
                       x.data_ptr<int8_t>(), sx.data_ptr<float>(),
                       reinterpret_cast<const uint32_t*>(weights.data_ptr<int8_t>()),
                       sw.data_ptr<float>(), mask.data_ptr<int32_t>(),
                       static_cast<__bf16*>(out.data_ptr()), static_cast<int>(rows));
    C10_HIP_CHECK(hipGetLastError());
}
}  // namespace

#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("project(Tensor x, Tensor sx, Tensor weights, Tensor sw, Tensor mask, Tensor(a!) out) -> ()");
    m.impl("project", at::kCUDA, &project);
}
