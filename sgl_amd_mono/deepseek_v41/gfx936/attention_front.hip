// SPDX-License-Identifier: Apache-2.0
// K1 projections for the channel-INT8 checkpoint.
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <array>
#include <hip/hip_cooperative_groups.h>
#include <optional>
#include <string_view>
#include <torch/library.h>

#include "front_tiles.h"

namespace {

using namespace dsv41_gfx936;
using namespace dsv41_gfx936::front;
constexpr int Stages = 4;

template <bool Profile, bool FusedSwa = false>
__global__ __launch_bounds__(Threads) void attention_front_kernel(Args a) {
    const auto grid = cooperative_groups::this_grid();
    const int block = blockIdx.x;
    const uintptr_t projection_addresses = reinterpret_cast<uintptr_t>(a.input_q) |
        reinterpret_cast<uintptr_t>(a.wqa.weight) | reinterpret_cast<uintptr_t>(a.wkv.weight) |
        reinterpret_cast<uintptr_t>(a.wqb.weight);
    const bool matrix_verify = FusedSwa || (a.tokens == DSparkRows && projection_addresses % alignof(I8x16) == 0);
    galaxyprof::begin<Profile, Stages>(a.timeline);
    if (a.input_scratch) {
        for (int token = block; token < a.tokens; token += Blocks) {
            quantize(a.input + token * Hidden, a.input_scratch + token * Hidden,
                     Hidden, a.input_scale_scratch + token, a.ties_to_even, a.lightop_rms_quant);
            __syncthreads();
        }
    }
    if (Profile || a.input_scratch)
        stage_barrier<Profile, Stages>(a.timeline, 0, grid);

    project_a(a, matrix_verify);
    stage_barrier<Profile, Stages>(a.timeline, 1, grid);
    latent<FusedSwa>(a);
    stage_barrier<Profile, Stages>(a.timeline, 2, grid);
    project_b<FusedSwa>(a, matrix_verify);
    galaxyprof::end<Profile, Stages>(a.timeline);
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
        TORCH_CHECK(addresses % alignof(I8x16) == 0, "Fused SWA requires aligned MMAC operands");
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
}
