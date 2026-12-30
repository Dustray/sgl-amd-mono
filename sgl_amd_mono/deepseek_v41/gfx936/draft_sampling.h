// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dense_tiles.h"

namespace dsv41_gfx936::markov {

constexpr int Vocab = 129280, Dim = 256, Steps = 5;
constexpr int Waves = 8, SampleThreads = Waves * 64;
static_assert(Vocab == 101 * Blocks * 16 && Blocks == 80);
using Short4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

struct Best {
    float score;
    int id;
};

// Match torch.argmax, including the first index on ties and NaNs.
__device__ inline Best better(Best a, Best b) {
    if (a.score == b.score || (isnan(a.score) && isnan(b.score))) return a.id < b.id ? a : b;
    return a.score > b.score || isnan(a.score) ? a : b;
}

__device__ inline Best wave_best(Best v) {
#pragma unroll
    for (int i = 32; i; i /= 2)
        v = better(v, {__shfl_xor(v.score, i), __shfl_xor(v.id, i)});
    return v;
}

__device__ __forceinline__ float project_token(const Short4* weight, const Short4* x,
                                                int id, int lane, int depth, int start) {
    constexpr int Words = Dim / 4;
    Float4 sum{};
#pragma unroll
    for (int i = 0; i < Words; i += 8) {
        // Four lanes read a contiguous 64-byte row segment. Transpose
        // their pairs in registers to keep the original MMAC K order.
        struct Pair { Short4 lo, hi; };
        const int k = (start + i + 2 * depth) % Words;
        const auto pair = reinterpret_cast<const Pair*>(weight)[(id * Words + k) / 2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int from = lane % 16 + (2 * j + depth / 2) * 16;
            const auto lo = __shfl(__builtin_bit_cast(long long, pair.lo), from);
            const auto hi = __shfl(__builtin_bit_cast(long long, pair.hi), from);
            const auto w = __builtin_bit_cast(Short4, depth % 2 ? hi : lo);
            sum = __builtin_hcu_mmac_f32_16x16x16_bf16(w, x[i / 4 + j], sum);
        }
    }
    return float(bf16(sum[0]));
}

__global__ __launch_bounds__(SampleThreads) void sample_block(
        const bf16* base, const int64_t* anchor, const Short4* embedding, const Short4* weight,
        float* logits, Best* partials, int64_t* tokens, const int* top_k, const float* temperature,
        bool* greedy, float* clamped) {
    constexpr int Tiles = Vocab / (Blocks * 16), Words = Dim / 4;
    const auto grid = cooperative_groups::this_grid();
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, depth = lane / 16;
    const int n = blockIdx.x * 16 + lane % 16;
    // Match DTK's 128-column K stagger per 32 vocab rows. The grid
    // stride preserves it across all 101 tiles assigned to this CU.
    const int start = (n / 32 % 2) * 32;
    int token = int(*anchor);
    if (!blockIdx.x && !tid) {
        *greedy = *top_k <= 1;
        *clamped = *temperature < 1e-5f ? 1e-5f : *temperature;
    }
    __shared__ Best winners[Waves * 16];
#pragma unroll 1
    for (int step = 0; step < Steps; ++step) {
        Short4 x[Words / 4];
#pragma unroll
        for (int i = 0; i < Words; i += 4)
            x[i / 4] = embedding[token * Words + (start + i + depth) % Words];
        Best local{-INFINITY, Vocab};
#pragma unroll 1
        for (int tile = wave; tile < Tiles; tile += Waves) {
            const int id = n + tile * Blocks * 16;
            const float delta = project_token(weight, x, id, lane, depth, start);
            if (!depth) {
                const int off = step * Vocab + id;
                const float score = float(base[off]) + delta;
                logits[off] = score;
                local = better(local, {score, id});
            }
        }
        if (!depth) winners[wave * 16 + lane] = local;
        __syncthreads();
        // Separate rows allow the next projection to start without a
        // second grid barrier while other waves finish reading this row.
        auto* row = partials + step * Blocks;
        if (!wave) {
            Best v = winners[lane];
#pragma unroll
            for (int j = 64; j < Waves * 16; j += 64) v = better(v, winners[j + lane]);
            v = wave_best(v);
            if (!tid) row[blockIdx.x] = v;
        }
        grid.sync();
        Best v = row[lane];
        if (lane + 64 < Blocks) v = better(v, row[lane + 64]);
        token = wave_best(v).id;
        if (!blockIdx.x && !tid) tokens[step] = token;
    }
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sample(
        const at::Tensor& base, const at::Tensor& anchor, const at::Tensor& embedding, const at::Tensor& weight,
        const at::Tensor& top_k, const at::Tensor& temperature) {
    dense::check(base, base, at::kBFloat16, {1, Steps, Vocab});
    dense::check(base, anchor, at::kLong, {1});
    dense::check(base, embedding, at::kBFloat16, {Vocab, Dim});
    dense::check(base, weight, at::kBFloat16, {Vocab, Dim});
    dense::check(base, top_k, at::kInt, {1});
    dense::check(base, temperature, at::kFloat, {1, 1});
    const auto opts = base.options().dtype(at::kFloat);
    auto tokens = at::empty({1, Steps}, base.options().dtype(at::kLong));
    auto logits = at::empty(base.sizes(), opts);
    auto scratch = at::empty({Steps, Blocks, 2}, opts);
    auto greedy = at::empty({1}, base.options().dtype(at::kBool));
    auto clamped = at::empty({1}, opts);
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(base.get_device()).stream();
    void* params[] = {base.data_ptr(), anchor.data_ptr(), embedding.data_ptr(), weight.data_ptr(),
                      logits.data_ptr(), scratch.data_ptr(), tokens.data_ptr(), top_k.data_ptr(),
                      temperature.data_ptr(), greedy.data_ptr(), clamped.data_ptr()};
    void* args[std::size(params)];
    for (size_t i = 0; i < std::size(params); ++i) args[i] = &params[i];
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(sample_block), args, stream, SampleThreads));
    return {tokens, logits, greedy, clamped};
}

constexpr int VerifyRows = Steps + 1, VerifyThreads = VerifyRows * 64;

template <typename T>
__device__ inline void finish_verify(const T* top, const int64_t* ids, const int64_t* draft, const int64_t* prefix,
                                     const int* simulated, int* correct, int64_t* bonus, int* trim, int* commit,
                                     int64_t* lengths, int64_t* output) {
    int matches = 0;
    while (matches < Steps && ids[matches + 1] == top[matches]) ++matches;
    // Simulated acceptance changes the commit length only. The bonus still
    // comes from the first actual mismatch, even for a forced acceptance.
    const int n = simulated ? *simulated : matches;
    const int64_t token = top[matches];
    *correct = n;
    *bonus = token;
    *trim = 0;
    *commit = n + 1;
    *lengths = *prefix + n + 1;
#pragma unroll
    for (int i = 0; i < VerifyRows; ++i)
        output[i] = i == n ? token : (i < Steps ? draft[i] : 0);
}

__global__ void verify_top1(const int64_t* top, const int64_t* ids, const int64_t* draft, const int64_t* prefix,
                            const int* simulated, int* correct, int64_t* bonus, int* trim, int* commit,
                            int64_t* lengths, int64_t* output) {
    finish_verify(top, ids, draft, prefix, simulated, correct, bonus, trim, commit, lengths, output);
}

__global__ __launch_bounds__(VerifyThreads) void verify_block(
        const float* scores, const int64_t* ids, const int64_t* draft, const int64_t* prefix,
        Best* partials, int* correct, int64_t* bonus, int* trim, int* commit, int64_t* lengths, int64_t* output) {
    const int row = threadIdx.x / 64, lane = threadIdx.x % 64;
    const auto grid = cooperative_groups::this_grid();
    // The target's row_argmax skips NaNs and resolves ties to the lowest index.
    Best v{-INFINITY, 0};
#pragma unroll 4
    for (int i = blockIdx.x * 64 + lane; i < Vocab; i += Blocks * 64) {
        float s = scores[row * Vocab + i];
        if (s > v.score) v = {s, i};
    }
    auto* part = partials + row * Blocks;
    v = wave_best(v);
    if (!lane) part[blockIdx.x] = v;
    grid.sync();
    if (blockIdx.x) return;
    v = part[lane];
    if (lane + 64 < Blocks) v = better(v, part[lane + 64]);
    v = wave_best(v);
    __shared__ int top[VerifyRows];
    if (!lane) top[row] = v.id;
    __syncthreads();
    if (!threadIdx.x)
        finish_verify(top, ids, draft, prefix, nullptr, correct, bonus, trim, commit, lengths, output);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
verify(const at::Tensor& scores, const at::Tensor& ids, const at::Tensor& draft, const at::Tensor& prefix,
       const std::optional<at::Tensor>& simulated) {
    const bool compact = scores.scalar_type() == at::kLong;
    if (compact) dense::check(scores, scores, at::kLong, {VerifyRows, 1});
    else dense::check(scores, scores, at::kFloat, {VerifyRows, Vocab});
    TORCH_CHECK(!simulated || compact, "Simulated acceptance requires compact top-1 IDs");
    if (simulated) dense::check(scores, *simulated, at::kInt, {1});
    dense::check(scores, ids, at::kLong, {1, VerifyRows});
    dense::check(scores, draft, at::kLong, {1, Steps});
    dense::check(scores, prefix, at::kLong, {1});
    auto i32 = scores.options().dtype(at::kInt);
    auto correct = at::empty({1}, i32), trim = at::empty({1}, i32), commit = at::empty({1}, i32);
    auto bonus = at::empty_like(prefix), lengths = at::empty_like(prefix), output = at::empty_like(ids);
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(scores.get_device()).stream();
    if (compact) {
        verify_top1<<<1, 1, 0, stream>>>(
            scores.data_ptr<int64_t>(), ids.data_ptr<int64_t>(), draft.data_ptr<int64_t>(), prefix.data_ptr<int64_t>(),
            simulated ? simulated->data_ptr<int>() : nullptr, correct.data_ptr<int>(), bonus.data_ptr<int64_t>(),
            trim.data_ptr<int>(), commit.data_ptr<int>(), lengths.data_ptr<int64_t>(), output.data_ptr<int64_t>());
        C10_HIP_CHECK(hipGetLastError());
        return {correct, bonus, trim, commit, lengths, output};
    }
    auto scratch = at::empty({VerifyRows, Blocks, 2}, scores.options());
    void* params[] = {scores.data_ptr(), ids.data_ptr(), draft.data_ptr(), prefix.data_ptr(), scratch.data_ptr(),
                      correct.data_ptr(), bonus.data_ptr(), trim.data_ptr(), commit.data_ptr(), lengths.data_ptr(),
                      output.data_ptr()};
    void* args[std::size(params)];
    for (size_t i = 0; i < std::size(params); ++i) args[i] = &params[i];
    C10_HIP_CHECK(launch_cooperative(reinterpret_cast<const void*>(verify_block), args, stream, VerifyThreads));
    return {correct, bonus, trim, commit, lengths, output};
}

}  // namespace dsv41_gfx936::markov
