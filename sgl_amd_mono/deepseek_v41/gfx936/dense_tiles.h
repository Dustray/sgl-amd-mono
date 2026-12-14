// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <optional>

#include "device.h"

namespace dsv41_gfx936::dense {

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));
constexpr int Hidden = 5120, Inter = 2304, MaxRows = 6;
constexpr int WaveSize = 64, Tile = 16, Waves = Blocks * (Threads / WaveSize);

__device__ inline int wave_index() { return (threadIdx.x / WaveSize) * Blocks + blockIdx.x; }

// Use the K1 row-major INT8 MMAC tile. Adjacent output tiles share the activation fragment.
template <int K, int N, int Tiles, bool SwiGLU = false>
__device__ void int8_project(Projection p, const int8_t* x, const float* scale, bf16* out, int tokens) {
    static_assert(K % 32 == 0 && N % (Tile * Tiles) == 0);
    const int lane = threadIdx.x % WaveSize;
    const int column = lane % Tile, depth = lane / Tile;
    const auto* input = reinterpret_cast<const Int2*>(x + (column < tokens ? column : 0) * K);
    const auto* ws = static_cast<const float*>(p.scale);
    for (int tile = wave_index(); tile < N / (Tile * Tiles); tile += Waves) {
        const int n0 = tile * Tile * Tiles + column;
        const auto* gate = reinterpret_cast<const Int2*>(static_cast<const int8_t*>(p.weight) + n0 * K);
        const auto* up = SwiGLU ? gate + N * (K / 8) : nullptr;
        Int4 accum[Tiles]{}, other[Tiles]{};
        for (int k = depth; k < K / 8; k += 4) {
            const Int2 a = column < tokens ? input[k] : Int2{};
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int index = t * Tile * (K / 8) + k;
                accum[t] = __builtin_hcu_mmac_i32_16x16x32_i8(gate[index], a, accum[t]);
                if constexpr (SwiGLU)
                    other[t] = __builtin_hcu_mmac_i32_16x16x32_i8(up[index], a, other[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int n = n0 + t * Tile;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = depth + 4 * i;
                if (row < tokens) {
                    bf16 value = static_cast<bf16>(accum[t][i] * (scale[row] * ws[n]));
                    if constexpr (SwiGLU) {
                        constexpr float Limit = 10.0f;
                        const bf16 up_value = static_cast<bf16>(other[t][i] * (scale[row] * ws[N + n]));
                        const float g = fminf(static_cast<float>(value), Limit);
                        const float u = fminf(fmaxf(static_cast<float>(up_value), -Limit), Limit);
                        const bf16 silu = static_cast<bf16>(g / (1.0f + expf(-g)));
                        value = static_cast<bf16>(static_cast<float>(silu) * u);
                    }
                    out[row * N + n] = value;
                }
            }
        }
    }
}

struct SharedArgs {
    const bf16* input;
    const int8_t* input_q;
    const float* input_scale;
    Projection gate_up, down;
    bf16 *activated, *output;
    int8_t *input_scratch, *activated_q;
    float *input_scale_scratch, *activated_scale;
    int tokens;
};

// The standalone and combined expert launches use the same four stages.
__device__ inline void shared_input(const SharedArgs& a) {
    const int token = blockIdx.x;
    if (a.input_scratch && token < a.tokens)
        quantize(a.input + token * Hidden, a.input_scratch + token * Hidden,
                 Hidden, a.input_scale_scratch + token, true, true);
}

__device__ inline void shared_gate(const SharedArgs& a) {
    int8_project<Hidden, Inter, 2, true>(a.gate_up, a.input_q, a.input_scale, a.activated, a.tokens);
}

__device__ inline void shared_activate(const SharedArgs& a) {
    const int token = blockIdx.x;
    if (token < a.tokens)
        quantize(a.activated + token * Inter, a.activated_q + token * Inter,
                 Inter, a.activated_scale + token, true);
}

__device__ inline void shared_down(const SharedArgs& a) {
    int8_project<Inter, Hidden, 2>(a.down, a.activated_q, a.activated_scale, a.output, a.tokens);
}

inline void check(const at::Tensor& x, const at::Tensor& v, at::ScalarType dtype, at::IntArrayRef shape,
                  bool contiguous = true) {
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == dtype && v.sizes() == shape
                && (!contiguous || v.is_contiguous()), "Invalid gfx936 dense operand, expected ", dtype, " ", shape);
}

inline int tokens_for(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() >= 2
                && x.size(0) > 0 && x.size(0) <= MaxRows, "Expected 1–6 BF16 rows on gfx936");
    return x.size(0);
}

struct SharedBuffers {
    at::Tensor quantized, scale, activated, activated_q, activated_scale;
    SharedArgs args;
};

inline SharedBuffers prepare_shared(const at::Tensor& x, const at::Tensor& w_up, const at::Tensor& scale_up,
                                    const at::Tensor& w_down, const at::Tensor& scale_down, const at::Tensor& out,
                                    const std::optional<at::Tensor>& input_q,
                                    const std::optional<at::Tensor>& input_scale) {
    const int tokens = tokens_for(x);
    check(x, x, at::kBFloat16, {tokens, Hidden});
    check(x, out, at::kBFloat16, {tokens, Hidden});
    check(x, w_up, at::kChar, {2 * Inter, Hidden});
    check(x, scale_up, at::kFloat, {2 * Inter});
    check(x, w_down, at::kChar, {Hidden, Inter});
    check(x, scale_down, at::kFloat, {Hidden});
    TORCH_CHECK(input_q.has_value() == input_scale.has_value(), "Expected paired INT8 and scale operands");
    if (input_q) {
        check(x, *input_q, at::kChar, {tokens, Hidden});
        check(x, *input_scale, at::kFloat, {tokens});
        TORCH_CHECK(reinterpret_cast<uintptr_t>(input_q->data_ptr()) % alignof(Int2) == 0,
                    "Expected an aligned shared expert input");
    }

    SharedBuffers buffers{
        input_q ? *input_q : at::empty(x.sizes(), x.options().dtype(at::kChar)),
        input_scale ? *input_scale : at::empty({tokens}, x.options().dtype(at::kFloat)),
        at::empty({tokens, Inter}, x.options()),
        at::empty({tokens, Inter}, x.options().dtype(at::kChar)),
        at::empty({tokens}, x.options().dtype(at::kFloat)),
        {},
    };
    buffers.args = {
        static_cast<const bf16*>(x.data_ptr()), buffers.quantized.data_ptr<int8_t>(), buffers.scale.data_ptr<float>(),
        {w_up.data_ptr(), scale_up.data_ptr()}, {w_down.data_ptr(), scale_down.data_ptr()},
        static_cast<bf16*>(buffers.activated.data_ptr()), static_cast<bf16*>(out.data_ptr()),
        input_q ? nullptr : buffers.quantized.data_ptr<int8_t>(), buffers.activated_q.data_ptr<int8_t>(),
        input_scale ? nullptr : buffers.scale.data_ptr<float>(), buffers.activated_scale.data_ptr<float>(), tokens,
    };
    return buffers;
}

}  // namespace dsv41_gfx936::dense
