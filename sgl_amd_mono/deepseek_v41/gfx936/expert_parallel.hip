// SPDX-License-Identifier: Apache-2.0
// DeepEP low-latency payload to rank-local BF16 expert outputs, in HIPC N32 layout.
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_cooperative_groups.h>
#include <string_view>
#include <torch/library.h>

#include "expert_tiles.h"

namespace {

using namespace dsv41_gfx936;
using namespace dsv41_gfx936::expert;
constexpr int Stages = 4, TimelineSize = Blocks * (2 + 2 * Stages);

template <bool Profile, bool Shared>
__global__ __launch_bounds__(Threads) void expert_kernel(Args a) {
    auto grid = cooperative_groups::this_grid();
    const int block = blockIdx.x;
    begin_timeline<Profile, Stages>(a.timeline);
    make_work(a);
    if constexpr (Shared) dense::shared_input(a.shared);
    stage_barrier<Profile, Stages>(a.timeline, 0, grid);
    if constexpr (Shared) dense::shared_gate(a.shared);
    gate_up(a);
    stage_barrier<Profile, Stages>(a.timeline, 1, grid);
    if constexpr (Shared) dense::shared_activate(a.shared);
    activate(a);
    stage_barrier<Profile, Stages>(a.timeline, 2, grid);
    if constexpr (Shared) dense::shared_down(a.shared);
    down(a);
    const int tiles = *a.tile_count, active = *a.active_count;
    constexpr int UpTiles = Inter / (2 * MatrixCols), DownTiles = Hidden / (4 * MatrixCols);
    if constexpr (Profile) {
        if (threadIdx.x == 0) {
            // One bit per stage indicates whether this CTA received work.
            const int first_wave = block * (Threads / WaveSize);
            const int bits = (block == 0 || (Shared && a.shared.input_scratch && block < a.shared.tokens))
                | ((first_wave < tiles * UpTiles || (Shared && block < Inter / (2 * MatrixCols))) << 1)
                | ((block < active || (Shared && block < a.shared.tokens)) << 2)
                | ((first_wave < tiles * DownTiles || Shared) << 3);
            a.timeline[Blocks * (1 + 2 * Stages) + block] = bits | (static_cast<int64_t>(active) << Stages);
        }
    }
    end_timeline<Profile, Stages>(a.timeline);
}

at::Tensor launch_experts(const at::Tensor& x, const at::Tensor& x_scale,
                          const at::Tensor& counts, const at::Tensor& gate_up,
                          const at::Tensor& gate_up_scale, const at::Tensor& down,
                          const at::Tensor& down_scale, const std::optional<at::Tensor>& timeline,
                          const dense::SharedArgs* shared) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(1) <= INT32_MAX / (LocalExperts * Hidden),
                "Invalid DeepSeek V4.1 gfx936 DeepEP payload");
    const int capacity = x.size(1), slots = LocalExperts * capacity;
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.sizes() == shape &&
                    t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0,
                    "DeepSeek V4.1 gfx936 DeepEP expected contiguous ", dtype, " ", shape,
                    ", got ", t.scalar_type(), " ", t.sizes());
    };
    check(x, at::kChar, {LocalExperts, capacity, Hidden});
    check(x_scale, at::kFloat, {LocalExperts, capacity, 1});
    check(counts, at::kInt, {LocalExperts});
    check(gate_up, at::kChar, {LocalExperts, 2 * Inter, Hidden / 2});
    check(down, at::kChar, {LocalExperts, Hidden, Inter / 2});
    check(gate_up_scale, at::kFloat, {LocalExperts, 2 * Inter, 1});
    check(down_scale, at::kFloat, {LocalExperts, Hidden, 1});
    if (timeline) check(*timeline, at::kLong, {TimelineSize});

    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, x.get_device()));
    TORCH_CHECK(std::string_view(properties.gcnArchName).substr(0, 6) == "gfx936" &&
                properties.multiProcessorCount == Blocks && properties.cooperativeLaunch,
                "DeepSeek V4.1 DeepEP requires gfx936 with 80 CUs and cooperative launch");
    auto output = at::empty(x.sizes(), x.options().dtype(at::kBFloat16));
    if (slots == 0 && !shared) return output;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(Int2) == 0,
                "DeepSeek V4.1 gfx936 DeepEP requires aligned INT8 input fragments");
    const int tile_slots = LocalExperts * ((capacity + MatrixRows - 1) / MatrixRows);
    auto active = at::empty({2 + slots + tile_slots}, x.options().dtype(at::kInt));
    auto activated = at::empty({slots, Inter}, output.options());
    auto activated_q = at::empty({slots, Inter}, x.options());
    auto activated_scale = at::empty({slots}, x.options().dtype(at::kFloat));
    Args args{
        x.data_ptr<int8_t>(), x_scale.data_ptr<float>(), counts.data_ptr<int>(),
        {gate_up.data_ptr(), gate_up_scale.data_ptr()}, {down.data_ptr(), down_scale.data_ptr()},
        capacity, active.data_ptr<int>(), active.data_ptr<int>() + 1,
        active.data_ptr<int>() + 2, active.data_ptr<int>() + 2 + slots,
        static_cast<bf16*>(activated.data_ptr()),
        activated_scale.data_ptr<float>(), activated_q.data_ptr<int8_t>(),
        static_cast<bf16*>(output.data_ptr()),
        timeline ? timeline->data_ptr<int64_t>() : nullptr,
        shared ? *shared : dense::SharedArgs{},
    };
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.get_device()).stream();
    void* parameters[] = {&args};
    auto kernel = shared ? (timeline ? expert_kernel<true, true> : expert_kernel<false, true>)
                         : (timeline ? expert_kernel<true, false> : expert_kernel<false, false>);
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), parameters, stream));
    return output;
}

at::Tensor masked_experts(const at::Tensor& x, const at::Tensor& x_scale,
                          const at::Tensor& counts, const at::Tensor& gate_up,
                          const at::Tensor& gate_up_scale, const at::Tensor& down,
                          const at::Tensor& down_scale, const std::optional<at::Tensor>& timeline) {
    return launch_experts(x, x_scale, counts, gate_up, gate_up_scale, down, down_scale, timeline, nullptr);
}

at::Tensor masked_and_shared(const at::Tensor& x, const at::Tensor& x_scale,
                             const at::Tensor& counts, const at::Tensor& gate_up,
                             const at::Tensor& gate_up_scale, const at::Tensor& down, const at::Tensor& down_scale,
                             const at::Tensor& sx, const at::Tensor& w_up, const at::Tensor& scale_up,
                             const at::Tensor& w_down, const at::Tensor& scale_down, const at::Tensor& shared_out,
                             const std::optional<at::Tensor>& input_q, const std::optional<at::Tensor>& input_scale,
                             const std::optional<at::Tensor>& timeline) {
    TORCH_CHECK(sx.device() == x.device(), "Expected shared and routed operands on the same gfx936 device");
    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    auto buffers = dense::prepare_shared(sx, w_up, scale_up, w_down, scale_down, shared_out, input_q, input_scale);
    return launch_experts(x, x_scale, counts, gate_up, gate_up_scale, down, down_scale, timeline, &buffers.args);
}

}  // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("masked_experts(Tensor x, Tensor x_scale, Tensor counts, Tensor gate_up, "
          "Tensor gate_up_scale, Tensor down, Tensor down_scale, Tensor(a!)? timeline=None) -> Tensor");
    m.impl("masked_experts", at::kCUDA, &masked_experts);
    m.def("masked_and_shared(Tensor x, Tensor x_scale, Tensor counts, Tensor gate_up, Tensor gate_up_scale, "
          "Tensor down, Tensor down_scale, Tensor sx, Tensor w_up, Tensor scale_up, Tensor w_down, Tensor scale_down, "
          "Tensor(a!) shared_out, Tensor? input_q=None, Tensor? input_scale=None, Tensor(b!)? timeline=None) -> Tensor");
    m.impl("masked_and_shared", at::kCUDA, &masked_and_shared);
}
