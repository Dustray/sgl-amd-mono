// SPDX-License-Identifier: Apache-2.0
// The gfx950 attention back projection and shared expert schedules with DTK W8A8 weights.
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_cooperative_groups.h>
#include <optional>
#include <string_view>
#include <torch/library.h>

#include "attention_output.h"

namespace {

using namespace dsv41_gfx936;
using namespace dsv41_gfx936::dense;
constexpr int Stages = 4;

template <bool Profile, bool Full, bool Rotate>
__global__ __launch_bounds__(Threads) void output_kernel(OutputArgs a) {
    auto grid = cooperative_groups::this_grid();
    begin_timeline<Profile, Stages>(a.timeline);
    if constexpr (Rotate) inverse_rope(a);
    if constexpr (Profile || Rotate) stage_barrier<Profile, Stages>(a.timeline, 0, grid);

    if constexpr (Full)
        grouped_bf16(Rotate ? a.rotated : a.input, a.weight_a, a.latent, a.tokens);
    if constexpr (Profile || Full) stage_barrier<Profile, Stages>(a.timeline, 1, grid);

    const int token = blockIdx.x;
    if (token < a.tokens) {
        const bf16* src;
        if constexpr (Full) {
            src = a.latent + token * Latent;
        } else if (a.group_stride == Rank) {
            src = a.input + token * a.token_stride;
        } else {
            bf16* row = a.latent + token * Latent;
            for (int i = threadIdx.x; i < Latent; i += Threads)
                row[i] = a.input[token * a.token_stride + (i / Rank) * a.group_stride + i % Rank];
            __syncthreads();
            src = row;
        }
        quantize(src, a.quantized + token * Latent, Latent, a.scale + token, true, true);
    }
    stage_barrier<Profile, Stages>(a.timeline, 2, grid);

    int8_project<Latent, Hidden, 2>(a.weight_b, a.quantized, a.scale, a.output, a.tokens);
    end_timeline<Profile, Stages>(a.timeline);
}

template <bool Profile>
__global__ __launch_bounds__(Threads) void shared_kernel(SharedArgs a, int64_t* timeline) {
    auto grid = cooperative_groups::this_grid();
    begin_timeline<Profile, Stages>(timeline);
    shared_input(a);
    if (Profile || a.input_scratch) stage_barrier<Profile, Stages>(timeline, 0, grid);
    shared_gate(a);
    stage_barrier<Profile, Stages>(timeline, 1, grid);
    shared_activate(a);
    stage_barrier<Profile, Stages>(timeline, 2, grid);
    shared_down(a);
    end_timeline<Profile, Stages>(timeline);
}

template <class Kernel>
void launch(const at::Tensor& x, const std::optional<at::Tensor>& timeline, void** arguments, Kernel kernel) {
    if (timeline) check(x, *timeline, at::kLong, {Blocks, 1 + 2 * Stages});
    hipDeviceProp_t props{};
    C10_HIP_CHECK(hipGetDeviceProperties(&props, x.get_device()));
    TORCH_CHECK(std::string_view(props.gcnArchName).substr(0, 6) == "gfx936"
                && props.multiProcessorCount == Blocks && props.cooperativeLaunch,
                "DeepSeek dense requires gfx936 with 80 CUs and cooperative launch");
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.get_device()).stream();
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), arguments, stream));
}

std::tuple<at::Tensor, at::Tensor> output_projection(
    const at::Tensor& x, const at::Tensor& w_b, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& w_a, const std::optional<at::Tensor>& positions,
    const std::optional<at::Tensor>& frequencies, const std::optional<at::Tensor>& timeline) {
    const int tokens = tokens_for(x);
    const bool full = w_a.has_value(), rotate = positions.has_value();
    check(x, x, at::kBFloat16, {tokens, Groups, full ? GroupDim : Rank}, full);
    TORCH_CHECK(x.stride(2) == 1 && rotate == frequencies.has_value() && (!rotate || full),
                "Invalid gfx936 output projection layout");
    check(x, w_b, at::kChar, {Hidden, Latent});
    check(x, scale_b, at::kFloat, {Hidden});
    if (full) check(x, *w_a, at::kBFloat16, {Groups, Rank, GroupDim});
    if (rotate) {
        const auto dtype = positions->scalar_type();
        TORCH_CHECK((dtype == at::kInt || dtype == at::kLong) && frequencies->dim() == 2,
                    "Invalid gfx936 inverse RoPE positions or frequencies");
        check(x, *positions, dtype, {tokens});
        check(x, *frequencies, at::kFloat, {frequencies->size(0), Rope});
    }

    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto latent = full || x.stride(1) != Rank ? at::empty({tokens, Groups, Rank}, x.options()) : x;
    auto output = at::empty({tokens, Hidden}, x.options());
    auto normalized = rotate ? at::empty(x.sizes(), x.options()) : at::Tensor{};
    auto quantized = at::empty({tokens, Latent}, x.options().dtype(at::kChar));
    auto scale = at::empty({tokens}, x.options().dtype(at::kFloat));
    OutputArgs args{
        static_cast<const bf16*>(x.data_ptr()), full ? static_cast<const bf16*>(w_a->data_ptr()) : nullptr,
        {w_b.data_ptr(), scale_b.data_ptr()}, rotate ? positions->data_ptr() : nullptr,
        rotate ? frequencies->data_ptr<float>() : nullptr, tokens, rotate ? int(frequencies->size(0)) : 0,
        x.stride(0), x.stride(1), rotate && positions->scalar_type() == at::kLong,
        rotate ? static_cast<bf16*>(normalized.data_ptr()) : nullptr, static_cast<bf16*>(latent.data_ptr()),
        static_cast<bf16*>(output.data_ptr()), quantized.data_ptr<int8_t>(), scale.data_ptr<float>(),
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
    };
    auto kernel = rotate ? (timeline ? output_kernel<true, true, true> : output_kernel<false, true, true>)
        : full ? (timeline ? output_kernel<true, true, false> : output_kernel<false, true, false>)
               : (timeline ? output_kernel<true, false, false> : output_kernel<false, false, false>);
    void* arguments[] = {&args};
    launch(x, timeline, arguments, kernel);
    return {output, latent};
}

at::Tensor shared_expert(const at::Tensor& x, const at::Tensor& w_up, const at::Tensor& scale_up,
                         const at::Tensor& w_down, const at::Tensor& scale_down,
                         const std::optional<at::Tensor>& input_q, const std::optional<at::Tensor>& input_scale,
                         const std::optional<at::Tensor>& timeline) {
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto output = at::empty_like(x);
    auto buffers = prepare_shared(x, w_up, scale_up, w_down, scale_down, output, input_q, input_scale);
    int64_t* marks = timeline ? timeline->data_ptr<int64_t>() : nullptr;
    void* arguments[] = {&buffers.args, &marks};
    launch(x, timeline, arguments, timeline ? shared_kernel<true> : shared_kernel<false>);
    return output;
}

}  // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("output_projection(Tensor(a) x, Tensor w_b, Tensor scale_b, Tensor? w_a=None, "
          "Tensor? positions=None, Tensor? frequencies=None, Tensor(b!)? timeline=None) -> (Tensor, Tensor(a))");
    m.impl("output_projection", at::kCUDA, &output_projection);
    m.def("shared_expert(Tensor x, Tensor w_up, Tensor scale_up, Tensor w_down, Tensor scale_down, "
          "Tensor? input_q=None, Tensor? input_scale=None, Tensor(a!)? timeline=None) -> Tensor");
    m.impl("shared_expert", at::kCUDA, &shared_expert);
}
