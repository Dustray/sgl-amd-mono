// SPDX-License-Identifier: Apache-2.0
// K2's local MoE stages with packed channel INT4 and dynamic INT8 activations.
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>
#include <optional>
#include <string_view>
#include <torch/library.h>

#include "device.h"

namespace {

using namespace dsv41_gfx936;
namespace cg = cooperative_groups;
constexpr int Hidden = 5120, Inter = 2304 / 8, Experts = 384, TopK = 6;
constexpr int Slots = TopK + 1;  // shared expert in the final slot
constexpr int Stages = 5;
struct Args {
    const bf16* x;
    const bf16* router;
    const float* bias;
    Projection routed[3];
    Projection shared[3];
    bf16* output;
    int* ids;
    float* route;
    float* scores;
    bf16* intermediate;
    int8_t* input_q;
    int8_t* intermediate_q;
    float* scales;
    int64_t* timeline;
};

__device__ void router_scores(const Args& a, int block) {
    constexpr int RouterLanes = 32, ExpertsPerBlock = Threads / RouterLanes;
    int lane = threadIdx.x % RouterLanes;
    int expert = block * ExpertsPerBlock + threadIdx.x / RouterLanes;
    float logit = 0.0f;
    for (int k = lane; k < Hidden; k += RouterLanes)
        logit = fmaf(static_cast<float>(a.x[k]), static_cast<float>(a.router[expert * Hidden + k]), logit);
    logit = sum_lanes<RouterLanes>(logit);
    if (lane == 0) a.scores[expert] = sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
    return;
}

__device__ void route_topk(const Args& a) {
    float total = 0.0f;
    for (int pick = 0; pick < TopK; ++pick) {
        float best = -INFINITY;
        int id = -1;
        for (int expert = 0; expert < Experts; ++expert) {
            float score = a.scores[expert] + a.bias[expert];
            if (score > best) {
                best = score;
                id = expert;
            }
        }
        a.ids[pick] = id;
        a.route[pick] = id >= 0 ? a.scores[id] : 0.0f;
        total += a.route[pick];
        if (id >= 0) a.scores[id] = -INFINITY;
    }
    const float scale = 1.5f / fmaxf(total, 1e-20f);
    for (int pick = 0; pick < TopK; ++pick) a.route[pick] *= scale;
    return;
}

template <bool Profile>
__global__ __launch_bounds__(Threads) void moe_kernel(Args a) {
    auto grid = cg::this_grid();
    const int lane = threadIdx.x % Lanes, row = threadIdx.x / Lanes;
    const int block = blockIdx.x;
    constexpr int RouterBlocks = Experts / (Threads / 32);
    galaxyprof::begin<Profile, Stages>(a.timeline);
    if (block < RouterBlocks) router_scores(a, block);
    if (block == RouterBlocks) quantize(a.x, a.input_q, Hidden, a.scales);
    stage_barrier<Profile, Stages>(a.timeline, 0, grid);
    if (block == 0 && threadIdx.x == 0) route_topk(a);
    stage_barrier<Profile, Stages>(a.timeline, 1, grid);

    for (int task = block; task < Slots * (Inter / Rows); task += Blocks) {
        int slot = task / (Inter / Rows);
        int col = task % (Inter / Rows) * Rows + row;
        float gate = 0.0f, up = 0.0f;
        if (slot == TopK) {
            gate = project<false, Hidden>(a.shared[0], col, a.input_q, a.scales[0], lane);
            up = project<false, Hidden>(a.shared[1], col, a.input_q, a.scales[0], lane);
        } else if (a.ids[slot] >= 0) {
            int wrow = a.ids[slot] * Inter + col;
            gate = project<true, Hidden>(a.routed[0], wrow, a.input_q, a.scales[0], lane);
            up = project<true, Hidden>(a.routed[1], wrow, a.input_q, a.scales[0], lane);
        }
        if (lane == 0) {
            gate = fminf(gate, 10.0f);
            up = fminf(fmaxf(up, -10.0f), 10.0f);
            a.intermediate[slot * Inter + col] = static_cast<bf16>(gate / (1.0f + expf(-gate)) * up);
        }
    }
    stage_barrier<Profile, Stages>(a.timeline, 2, grid);
    if (block < Slots)
        quantize(a.intermediate + block * Inter, a.intermediate_q + block * Inter,
                 Inter, a.scales + 1 + block);
    stage_barrier<Profile, Stages>(a.timeline, 3, grid);

    for (int col = block * Rows + row; col < Hidden; col += Blocks * Rows) {
        float routed = 0.0f;
        for (int slot = 0; slot < TopK; ++slot) {
            if (a.ids[slot] < 0) continue;
            float down = project<true, Inter>(a.routed[2], a.ids[slot] * Hidden + col,
                                              a.intermediate_q + slot * Inter, a.scales[1 + slot], lane);
            routed += down * a.route[slot];
        }
        float shared = project<false, Inter>(a.shared[2], col, a.intermediate_q + TopK * Inter,
                                             a.scales[1 + TopK], lane);
        if (lane == 0) a.output[col] = static_cast<bf16>(routed + shared);
    }
    galaxyprof::end<Profile, Stages>(a.timeline);
    return;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> moe(
    const at::Tensor& x, const at::Tensor& router, const at::Tensor& bias,
    at::TensorList weights, at::TensorList scales, const std::optional<at::Tensor>& timeline) {
    TORCH_CHECK(x.is_cuda(), "DeepSeek V4.1 gfx936 MoE requires HIP tensors");
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.sizes() == shape &&
                    t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0,
                    "DeepSeek V4.1 gfx936 MoE expected contiguous ", dtype, " ", shape,
                    " on ", x.device(), ", got ", t.scalar_type(), " ", t.sizes(), " on ", t.device());
    };
    TORCH_CHECK(weights.size() == 6 && scales.size() == 6, "Expected routed and shared w1, w3, w2");
    check(x, at::kBFloat16, {1, Hidden});
    check(router, at::kBFloat16, {Experts, Hidden});
    check(bias, at::kFloat, {Experts});
    if (timeline) check(*timeline, at::kLong, {Blocks, 1 + 2 * Stages});
    for (int i = 0; i < 3; ++i) {
        int n = i == 2 ? Hidden : Inter;
        int k = i == 2 ? Inter : Hidden;
        check(weights[i], at::kInt, {Experts, n, k / 8});
        check(scales[i], at::kBFloat16, {Experts, n});
        check(weights[3 + i], at::kChar, {n, k});
        check(scales[3 + i], at::kFloat, {n});
    }

    at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, x.get_device()));
    TORCH_CHECK(std::string_view(properties.gcnArchName).substr(0, 6) == "gfx936" &&
                properties.multiProcessorCount == Blocks && properties.cooperativeLaunch,
                "DeepSeek V4.1 MoE requires gfx936 with 80 CUs and cooperative launch");
    auto output = at::empty_like(x);
    auto ids = at::empty({TopK}, x.options().dtype(at::kInt));
    auto route = at::empty({TopK}, x.options().dtype(at::kFloat));
    auto float_scratch = at::empty({Experts + 1 + Slots}, x.options().dtype(at::kFloat));
    auto int8_scratch = at::empty({Hidden + Slots * Inter}, x.options().dtype(at::kChar));
    auto intermediate = at::empty({Slots * Inter}, x.options());
    Args args{};
    args.x = static_cast<const bf16*>(x.data_ptr());
    args.router = static_cast<const bf16*>(router.data_ptr());
    args.bias = bias.data_ptr<float>();
    for (int i = 0; i < 3; ++i) {
        args.routed[i] = {weights[i].data_ptr(), scales[i].data_ptr()};
        args.shared[i] = {weights[3 + i].data_ptr(), scales[3 + i].data_ptr()};
    }
    args.output = static_cast<bf16*>(output.data_ptr());
    args.ids = ids.data_ptr<int>();
    args.route = route.data_ptr<float>();
    args.scores = float_scratch.data_ptr<float>();
    args.intermediate = static_cast<bf16*>(intermediate.data_ptr());
    args.input_q = int8_scratch.data_ptr<int8_t>();
    args.intermediate_q = args.input_q + Hidden;
    args.scales = args.scores + Experts;
    args.timeline = timeline ? timeline->data_ptr<int64_t>() : nullptr;
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.get_device()).stream();
    void* parameters[] = {&args};
    auto kernel = timeline ? moe_kernel<true> : moe_kernel<false>;
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(kernel), parameters, stream));
    return {output, ids, route};
}

}  // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("moe(Tensor x, Tensor router, Tensor bias, Tensor[] weights, Tensor[] scales, "
          "Tensor(a!)? timeline=None) -> (Tensor, Tensor, Tensor)");
    m.impl("moe", at::kCUDA, &moe);
    m.def("wall_clock_khz() -> int", &wall_clock_khz);
}
