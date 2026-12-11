// Device check for the two bit-exactness claims of the 2026-11-29 accept-rate work (no model, one GPU):
//
//   1. normalize() is bit-identical to the one-wave form of 1404ec7 (HEAD), which the 11-26 4-wave
//      rewrite had re-rounded. Every normalized tensor in the model flows through this.
//   2. router_topk_guarded() picks the same top-10 ids/weights as a one-pass full-K router, i.e. the
//      K-split-2 router gemv can keep its speed without ever flipping the 10th/11th expert.
//
// For (2) the test also reports what the *unguarded* split router does on the same inputs, so the
// run shows the guard is load-bearing rather than vacuous. Build twice to A/B it:
//   hipcc -O3 -std=c++17 --offload-arch=gfx936 -ffp-contract=off tools/verify_flash_next_rounding.cpp -o /tmp/r && /tmp/r
//   ... -DFLASH_ROUTER_GUARD_DISABLE ...   (guard off: expect guarded_mismatch == split_mismatch)
//   ... -DFLASH_ROUTER_GUARD_VALIDATE ...  (recompute every checked expert: missed-change counter must stay 0)
//
// Inputs are random bf16 with a tie-seeking mode: rows whose router logits are deliberately pushed
// so the 10th and 11th experts land within a few bf16 ulps of each other, which is the regime the
// historic layer-33 expert flip lives in and which uniform random rows almost never reach.
#include "../sgl_amd_mono/qwen38_flash_next/gfx936/kernel.cpp"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <utility>

#define CHECK(expression)                                                                               \
    do {                                                                                                \
        hipError_t status_ = (expression);                                                              \
        if (status_ != hipSuccess) {                                                                    \
            std::printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #expression, hipGetErrorString(status_)); \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

// ---------------------------------------------------------------------------------------------
// 1. normalize
// ---------------------------------------------------------------------------------------------

// Verbatim normalize() of 1404ec7 (git show 1404ec7:sgl_amd_mono/qwen38_flash_next/gfx936/kernel.cpp).
__device__ __forceinline__ void normalize_reference(const BFloat16* input, const BFloat16* weight, BFloat16* output, int rows) {
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    constexpr int NormSteps = Hidden / 64;
    wave = (threadIdx.x / 64) * Blocks + blockIdx.x;
    for (int task = wave; task < rows * Branches; task += Blocks * 4) {
        int offset = task * Hidden;
        const BFloat16* scale = weight + (task % Branches) * Hidden;
        float values[NormSteps];
#pragma unroll
        for (int step = 0; step < NormSteps; ++step) values[step] = float(input[offset + lane + step * 64]);
        float sum = 0.0f;
#pragma unroll
        for (int step = 0; step < NormSteps; ++step) sum += values[step] * values[step];
        float inverse = rsqrtf(wave_sum(sum) / Hidden + 1.0e-6f);
#pragma unroll
        for (int step = 0; step < NormSteps; ++step) {
            int column = lane + step * 64;
            output[offset + column] = BFloat16(values[step] * inverse * (1.0f + float(scale[column])));
        }
    }
}

__global__ __launch_bounds__(Threads, 1) void normalize_current_kernel(const BFloat16* input, const BFloat16* weight, BFloat16* output, int rows, int block_offset) {
    normalize(input, weight, output, rows, block_offset);
}

__global__ __launch_bounds__(Threads, 1) void normalize_reference_kernel(const BFloat16* input, const BFloat16* weight, BFloat16* output, int rows) {
    normalize_reference(input, weight, output, rows);
}

// ---------------------------------------------------------------------------------------------
// 2. router
// ---------------------------------------------------------------------------------------------

// The one-pass full-K router gemv of 1404ec7: 32 tiles, one accumulator chained over all of K.
__global__ __launch_bounds__(Threads, 1) void router_reference_kernel(const BFloat16* mixed, const BFloat16* router_weight, BFloat16* logits, int rows) {
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    for (int task = wave; task < rows * RouterTiles; task += Blocks * 4) {
        int row = task / RouterTiles;
        int base = task % RouterTiles * 16;
        float value = matvec16_pipelined(mixed + row * Hidden, router_weight + int64_t(base) * Hidden);
        if (lane < 16) logits[row * Experts + base + lane] = BFloat16(value);
    }
}

// The current K-split-2 router gemv (post_attention barrier 39 window), halves left in partials.
__global__ __launch_bounds__(Threads, 1) void router_split_kernel(const BFloat16* mixed, const BFloat16* router_weight, BFloat16* logits, float* partials, int rows) {
    int wave = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x & 63;
    constexpr int RouterKHalf = Hidden / RouterSplitK;
    for (int task = wave; task < rows * RouterTiles * RouterSplitK; task += Blocks * 4) {
        int row = task / (RouterTiles * RouterSplitK);
        int tile = task / RouterSplitK % RouterTiles;
        int kpart = task % RouterSplitK;
        float value = matvec16_pipelined<RouterKHalf, Hidden>(mixed + row * Hidden + kpart * RouterKHalf, router_weight + int64_t(tile * 16) * Hidden + kpart * RouterKHalf);
        if (lane < 16) partials[((row * RouterTiles + tile) * RouterSplitK + kpart) * 16 + lane] = value;
    }
}

__global__ __launch_bounds__(Threads, 1) void router_combine_kernel(BFloat16* logits, const float* partials, int rows) {
    for (int index = blockIdx.x * Threads + threadIdx.x; index < rows * Experts; index += Blocks * Threads) {
        int row = index / Experts;
        int column = index % Experts;
        const float* slot = partials + ((row * RouterTiles + column / 16) * RouterSplitK) * 16 + column % 16;
        float value = 0.0f;
#pragma unroll
        for (int kpart = 0; kpart < RouterSplitK; ++kpart) value += slot[kpart * 16];
        logits[index] = BFloat16(value);
    }
}

// Plain (unguarded) top-10, for the reference logits and for the split logits.
__global__ __launch_bounds__(Threads, 1) void router_topk_kernel(const BFloat16* logits, int* top_ids, float* top_weights, int rows) {
    if (blockIdx.x < rows && threadIdx.x < 64) router_topk(logits, top_ids, top_weights, blockIdx.x);
}

// The guarded top-10 exactly as post_attention calls it (wave 0 of block 1 + row).
__global__ __launch_bounds__(Threads, 1) void router_guarded_kernel(PostArguments args) {
    if (blockIdx.x >= 1 && blockIdx.x <= args.rows && threadIdx.x < 64) router_topk_guarded(args, blockIdx.x - 1);
}

// ---------------------------------------------------------------------------------------------

static BFloat16 to_bf16(float value) { return BFloat16(value); }

int main(int argc, char** argv) {
    int rows = 8;
    int trials = 64;          // router trials, each `rows` rows
    unsigned seed = 1234u;
    float tie_strength = 1.0f;  // 0 = plain random rows, 1 = push the 10/11 boundary into a tie
    for (int index = 1; index < argc; ++index) {
        if (!std::strcmp(argv[index], "--rows") && index + 1 < argc) rows = std::atoi(argv[++index]);
        else if (!std::strcmp(argv[index], "--trials") && index + 1 < argc) trials = std::atoi(argv[++index]);
        else if (!std::strcmp(argv[index], "--seed") && index + 1 < argc) seed = (unsigned)std::atoi(argv[++index]);
        else if (!std::strcmp(argv[index], "--no-ties")) tie_strength = 0.0f;
    }
    if (rows < 1 || rows > MaxRows) { std::printf("rows must be 1..%d\n", MaxRows); return 1; }
    // Tie mode rescales shared weight rows against one row's ranking, so it runs one row per trial.
    int router_rows = tie_strength > 0.0f ? 1 : rows;

    int device = 0;
    CHECK(hipSetDevice(device));
    hipDeviceProp_t properties;
    CHECK(hipGetDeviceProperties(&properties, device));
    std::printf("device: %s  rows=%d trials=%d seed=%u ties=%s\n", properties.gcnArchName, rows, trials, seed,
                tie_strength > 0.0f ? "on" : "off");
#ifdef FLASH_ROUTER_GUARD_DISABLE
    std::printf("build: router guard DISABLED\n");
#elif defined(FLASH_ROUTER_GUARD_VALIDATE)
    std::printf("build: router guard VALIDATE (recompute every checked expert)\n");
#else
    std::printf("build: router guard on\n");
#endif

    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    // ---------------- normalize ----------------
    {
        size_t count = (size_t)rows * Hyper;
        std::vector<BFloat16> host_input(count), host_weight(Hyper);
        for (size_t index = 0; index < Hyper; ++index) host_weight[index] = to_bf16(normal(generator) * 0.1f);

        BFloat16 *input, *weight, *current, *reference;
        CHECK(hipMalloc(&input, count * sizeof(BFloat16)));
        CHECK(hipMalloc(&weight, Hyper * sizeof(BFloat16)));
        CHECK(hipMalloc(&current, count * sizeof(BFloat16)));
        CHECK(hipMalloc(&reference, count * sizeof(BFloat16)));
        CHECK(hipMemcpy(weight, host_weight.data(), Hyper * sizeof(BFloat16), hipMemcpyHostToDevice));

        // A single input tensor is not a sensitive test: a different square-sum tree moves the fp32
        // variance by an ulp or so, and that only reaches the bf16 output where a value happens to
        // straddle a rounding midpoint (~2^-16 of elements). So sweep many random inputs and
        // accumulate. The 2026-11-26 folded build (-DFLASH_NORMALIZE_FOLDED) must show a nonzero
        // count here, otherwise this check cannot tell the two reduction trees apart at all.
        long long differing_total = 0, words_total = 0;
        int report_trials = trials < 1 ? 1 : trials;
        for (int trial = 0; trial < report_trials; ++trial) {
            for (size_t index = 0; index < count; ++index) host_input[index] = to_bf16(normal(generator));
            CHECK(hipMemcpy(input, host_input.data(), count * sizeof(BFloat16), hipMemcpyHostToDevice));
            // block_offset 0 and the ple 520-521 second-call offset, so both placements are covered.
            for (int pass = 0; pass < 2; ++pass) {
                int block_offset = pass == 0 ? 0 : rows * Branches;
                CHECK(hipMemset(current, 0, count * sizeof(BFloat16)));
                CHECK(hipMemset(reference, 0, count * sizeof(BFloat16)));
                hipLaunchKernelGGL(normalize_current_kernel, dim3(Blocks), dim3(Threads), 0, 0, input, weight, current, rows, block_offset);
                CHECK(hipGetLastError());
                hipLaunchKernelGGL(normalize_reference_kernel, dim3(Blocks), dim3(Threads), 0, 0, input, weight, reference, rows);
                CHECK(hipGetLastError());
                CHECK(hipDeviceSynchronize());

                std::vector<BFloat16> got(count), want(count);
                CHECK(hipMemcpy(got.data(), current, count * sizeof(BFloat16), hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(want.data(), reference, count * sizeof(BFloat16), hipMemcpyDeviceToHost));
                for (size_t index = 0; index < count; ++index) {
                    unsigned short a, b;
                    std::memcpy(&a, &got[index], 2);
                    std::memcpy(&b, &want[index], 2);
                    if (a != b) {
                        if (differing_total == 0) {
                            std::printf("  first difference: trial %d block_offset %d index %zu: got 0x%04x (%g) want 0x%04x (%g)\n",
                                        trial, block_offset, index, a, float(got[index]), b, float(want[index]));
                        }
                        ++differing_total;
                    }
                    ++words_total;
                }
            }
        }
        std::printf("normalize vs 1404ec7 one-wave : %s  (%lld / %lld bf16 words differ over %d inputs)\n",
                    differing_total == 0 ? "BIT-IDENTICAL" : "DIFFERS", differing_total, words_total, report_trials);
#ifdef FLASH_NORMALIZE_FOLDED
        std::printf("  (FLASH_NORMALIZE_FOLDED build: a nonzero count here is expected and proves this\n"
                    "   check can separate the two reduction trees)\n");
        if (differing_total == 0) { std::printf("RESULT: FAIL (check not discriminative)\n"); return 1; }
#else
        if (differing_total != 0) { std::printf("RESULT: FAIL (normalize is no longer bit-exact)\n"); return 1; }
#endif
        CHECK(hipFree(input)); CHECK(hipFree(weight)); CHECK(hipFree(current)); CHECK(hipFree(reference));
    }

    // ---------------- router ----------------
    {
        size_t mixed_count = (size_t)router_rows * Hidden;
        size_t weight_count = (size_t)Experts * Hidden;
        size_t logit_count = (size_t)router_rows * Experts;

        BFloat16 *mixed, *router_weight, *reference_logits, *split_logits, *guarded_logits;
        float *partials, *guard_partials, *reference_weights, *split_weights, *guarded_weights;
        int *reference_ids, *split_ids, *guarded_ids;
        CHECK(hipMalloc(&mixed, mixed_count * sizeof(BFloat16)));
        CHECK(hipMalloc(&router_weight, weight_count * sizeof(BFloat16)));
        CHECK(hipMalloc(&reference_logits, logit_count * sizeof(BFloat16)));
        CHECK(hipMalloc(&split_logits, logit_count * sizeof(BFloat16)));
        CHECK(hipMalloc(&guarded_logits, logit_count * sizeof(BFloat16)));
        CHECK(hipMalloc(&partials, (size_t)PartialFloats * sizeof(float)));
        CHECK(hipMalloc(&guard_partials, (size_t)PartialFloats * sizeof(float)));
        CHECK(hipMalloc(&reference_ids, (size_t)router_rows * Topk * sizeof(int)));
        CHECK(hipMalloc(&split_ids, (size_t)router_rows * Topk * sizeof(int)));
        CHECK(hipMalloc(&guarded_ids, (size_t)router_rows * Topk * sizeof(int)));
        CHECK(hipMalloc(&reference_weights, (size_t)router_rows * Topk * sizeof(float)));
        CHECK(hipMalloc(&split_weights, (size_t)router_rows * Topk * sizeof(float)));
        CHECK(hipMalloc(&guarded_weights, (size_t)router_rows * Topk * sizeof(float)));

        std::vector<BFloat16> host_mixed(mixed_count), host_weight(weight_count);
        for (size_t index = 0; index < weight_count; ++index) host_weight[index] = to_bf16(normal(generator) * 0.05f);
        const std::vector<BFloat16> pristine_weight = host_weight;
        CHECK(hipMemcpy(router_weight, host_weight.data(), weight_count * sizeof(BFloat16), hipMemcpyHostToDevice));

        long long logits_differ = 0, split_mismatch = 0, guarded_mismatch = 0, weight_mismatch = 0, total_rows = 0;
        unsigned long long reference_hash = 1469598103934665603ull;
        unsigned long long guarded_hash = 1469598103934665603ull;
        auto hash_word = [](unsigned long long& hash, unsigned int word) {
            for (int byte = 0; byte < 4; ++byte) {
                hash = (hash ^ ((word >> (byte * 8)) & 255u)) * 1099511628211ull;
            }
        };
        long long tie_rows = 0;
        unsigned long long zeros[4] = {0ull, 0ull, 0ull, 0ull};
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(router_guard_counters), zeros, sizeof(zeros)));

        for (int trial = 0; trial < trials; ++trial) {
            for (size_t index = 0; index < mixed_count; ++index) host_mixed[index] = to_bf16(normal(generator) * 0.5f);
            CHECK(hipMemcpy(mixed, host_mixed.data(), mixed_count * sizeof(BFloat16), hipMemcpyHostToDevice));
            if (tie_strength > 0.0f) {  // tie-pushing rescales weight rows; start each trial from the original
                host_weight = pristine_weight;
                CHECK(hipMemcpy(router_weight, host_weight.data(), weight_count * sizeof(BFloat16), hipMemcpyHostToDevice));
            }

            // Reference logits (one-pass full K) and its top-10.
            hipLaunchKernelGGL(router_reference_kernel, dim3(Blocks), dim3(Threads), 0, 0, mixed, router_weight, reference_logits, router_rows);
            CHECK(hipGetLastError());

            if (tie_strength > 0.0f) {
                // Crowd the 10/11 boundary. A single near-tied pair is not enough: the split and the
                // one-pass logit have to differ *and* that differing logit has to sit at the cutoff,
                // and only ~1.7e-4 of logits differ at all. So rescale the weight rows of the experts
                // ranked 1..TieBand so their logits all land within a few bf16 ulps of the 10th, with
                // a small jitter (exact bf16 ties break by index on both sides and can never flip).
                // That puts ~TieBand logits in the cutoff region per row instead of 1.
                // Rescaling a weight row changes it for every row of the batch, so tie mode runs one
                // row per trial; multi-row coverage comes from the --no-ties pass.
                constexpr int TieBand = 60;
                std::vector<BFloat16> logits(logit_count);
                CHECK(hipMemcpy(logits.data(), reference_logits, logit_count * sizeof(BFloat16), hipMemcpyDeviceToHost));
                std::vector<std::pair<float, int>> ranked(Experts);
                for (int expert = 0; expert < Experts; ++expert) ranked[expert] = {float(logits[expert]), expert};
                std::sort(ranked.begin(), ranked.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
                float tenth = ranked[Topk - 1].first;
                if (tenth > 0.0f) {
                    std::uniform_real_distribution<float> jitter(-4.0f / 256.0f, 4.0f / 256.0f);
                    for (int rank = 1; rank <= TieBand && rank < Experts; ++rank) {
                        float value = ranked[rank].first;
                        int expert = ranked[rank].second;
                        if (!(value > 0.0f)) continue;
                        float factor = tenth * (1.0f + jitter(generator)) / value;
                        for (int column = 0; column < Hidden; ++column) {
                            host_weight[(size_t)expert * Hidden + column] = to_bf16(float(host_weight[(size_t)expert * Hidden + column]) * factor);
                        }
                    }
                    CHECK(hipMemcpy(router_weight, host_weight.data(), weight_count * sizeof(BFloat16), hipMemcpyHostToDevice));
                    ++tie_rows;
                }
                // Recompute the reference with the tie-pushed weights; this is now the row under test.
                hipLaunchKernelGGL(router_reference_kernel, dim3(Blocks), dim3(Threads), 0, 0, mixed, router_weight, reference_logits, router_rows);
                CHECK(hipGetLastError());
            }

            hipLaunchKernelGGL(router_topk_kernel, dim3(Blocks), dim3(Threads), 0, 0, reference_logits, reference_ids, reference_weights, router_rows);
            CHECK(hipGetLastError());

            // Split-K logits + its unguarded top-10.
            CHECK(hipMemset(partials, 0, (size_t)PartialFloats * sizeof(float)));
            hipLaunchKernelGGL(router_split_kernel, dim3(Blocks), dim3(Threads), 0, 0, mixed, router_weight, split_logits, partials, router_rows);
            CHECK(hipGetLastError());
            hipLaunchKernelGGL(router_combine_kernel, dim3(Blocks), dim3(Threads), 0, 0, split_logits, partials, router_rows);
            CHECK(hipGetLastError());
            hipLaunchKernelGGL(router_topk_kernel, dim3(Blocks), dim3(Threads), 0, 0, split_logits, split_ids, split_weights, router_rows);
            CHECK(hipGetLastError());

            // Guarded top-10 on a private copy (the guard may correct logits in place).
            CHECK(hipMemcpy(guarded_logits, split_logits, logit_count * sizeof(BFloat16), hipMemcpyDeviceToDevice));
            CHECK(hipMemcpy(guard_partials, partials, (size_t)PartialFloats * sizeof(float), hipMemcpyDeviceToDevice));
            PostArguments args{};
            args.mixed = mixed;
            args.router_weight = router_weight;
            args.router_logits = guarded_logits;
            args.partials = guard_partials;
            args.top_ids = guarded_ids;
            args.top_weights = guarded_weights;
            args.rows = router_rows;
            hipLaunchKernelGGL(router_guarded_kernel, dim3(Blocks), dim3(Threads), 0, 0, args);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());

            std::vector<BFloat16> want_logits(logit_count), got_logits(logit_count);
            std::vector<int> want_ids(router_rows * Topk), got_split(router_rows * Topk), got_guarded(router_rows * Topk);
            std::vector<float> want_weights(router_rows * Topk), got_guarded_weights(router_rows * Topk);
            CHECK(hipMemcpy(want_logits.data(), reference_logits, logit_count * sizeof(BFloat16), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(got_logits.data(), split_logits, logit_count * sizeof(BFloat16), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(want_ids.data(), reference_ids, router_rows * Topk * sizeof(int), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(got_split.data(), split_ids, router_rows * Topk * sizeof(int), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(got_guarded.data(), guarded_ids, router_rows * Topk * sizeof(int), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(want_weights.data(), reference_weights, router_rows * Topk * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(got_guarded_weights.data(), guarded_weights, router_rows * Topk * sizeof(float), hipMemcpyDeviceToHost));

            for (size_t index = 0; index < logit_count; ++index) {
                unsigned short a, b;
                std::memcpy(&a, &got_logits[index], 2);
                std::memcpy(&b, &want_logits[index], 2);
                if (a != b) ++logits_differ;
            }
            for (int row = 0; row < router_rows; ++row) {
                ++total_rows;
                bool split_bad = false, guarded_bad = false, weights_bad = false;
                for (int selected = 0; selected < Topk; ++selected) {
                    int offset = row * Topk + selected;
                    unsigned int reference_bits, guarded_bits;
                    std::memcpy(&reference_bits, &want_weights[offset], sizeof(reference_bits));
                    std::memcpy(&guarded_bits, &got_guarded_weights[offset], sizeof(guarded_bits));
                    hash_word(reference_hash, static_cast<unsigned int>(want_ids[offset]));
                    hash_word(reference_hash, reference_bits);
                    hash_word(guarded_hash, static_cast<unsigned int>(got_guarded[offset]));
                    hash_word(guarded_hash, guarded_bits);
                    if (got_split[offset] != want_ids[offset]) split_bad = true;
                    if (got_guarded[offset] != want_ids[offset]) guarded_bad = true;
                    if (got_guarded_weights[offset] != want_weights[offset]) weights_bad = true;
                }
                split_mismatch += split_bad;
                guarded_mismatch += guarded_bad;
                weight_mismatch += weights_bad;
                if (guarded_bad && guarded_mismatch <= 5) {
                    std::printf("  row mismatch (trial %d row %d)\n    want   :", trial, row);
                    for (int s = 0; s < Topk; ++s) std::printf(" %d", want_ids[row * Topk + s]);
                    std::printf("\n    guarded:");
                    for (int s = 0; s < Topk; ++s) std::printf(" %d", got_guarded[row * Topk + s]);
                    std::printf("\n    split  :");
                    for (int s = 0; s < Topk; ++s) std::printf(" %d", got_split[row * Topk + s]);
                    std::printf("\n");
                }
            }
        }

        unsigned long long counters[4];
        CHECK(hipMemcpyFromSymbol(counters, HIP_SYMBOL(router_guard_counters), sizeof(counters)));

        std::printf("\nrouter over %lld rows (%lld tie-pushed):\n", total_rows, tie_rows);
        std::printf("  split-vs-one-pass logits differing   : %lld of %lld\n", logits_differ, total_rows * Experts);
        std::printf("  rows where UNGUARDED top-10 differs  : %lld\n", split_mismatch);
        std::printf("  rows where GUARDED  top-10 differs   : %lld  <- must be 0\n", guarded_mismatch);
        std::printf("  rows where guarded weights differ    : %lld  <- must be 0\n", weight_mismatch);
        std::printf("  reference/guarded ID+weight hashes   : %016llx / %016llx\n", reference_hash, guarded_hash);
        std::printf("  guard counters: rows=%llu recomputed=%llu changed=%llu unflagged_changes=%llu\n",
                    counters[0], counters[1], counters[2], counters[3]);
        if (counters[0]) {
            std::printf("  cost: %.2f recomputes per row\n", (double)counters[1] / (double)counters[0]);
        }
#ifdef FLASH_ROUTER_GUARD_VALIDATE
        std::printf("  (VALIDATE build: unflagged_changes must be 0 for the midpoint test to be sound)\n");
        if (counters[3] != 0ull) { std::printf("RESULT: FAIL (midpoint tolerance too tight)\n"); return 1; }
#endif
#ifndef FLASH_ROUTER_GUARD_DISABLE
        if (guarded_mismatch != 0 || weight_mismatch != 0) { std::printf("RESULT: FAIL\n"); return 1; }
        if (split_mismatch == 0) {
            std::printf("WARNING: the unguarded split never flipped an expert in this run, so the guard was not\n"
                        "         exercised. Raise --trials or check the tie-pushing.\n");
        }
#endif
        std::printf("RESULT: PASS\n");
    }
    return 0;
}
