// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "galaxyprof/model.h"
#include "../k3_profile.h"

namespace deepseek {
constexpr int layers = 40;
constexpr int blocks = 80;
constexpr int threads = 256;
constexpr int ranks = 8;
constexpr int verify_rows = 6;
constexpr int decode_rows = 1;
constexpr const char* version = "deepseek_v41:1";

inline constexpr char k1[] = "k1";
inline constexpr char k1_peer[] = "k1_peer";
inline constexpr char k2[] = "k2";
inline constexpr char k3[] = "k3";
constexpr int step_tail = -1;

// These ordinals are part of the DeepSeek v1 activity mask and timestamp layout.
enum class K1Stage {
    EngramQuant, EngramWkv, EngramGate, FfnPost, AttentionNorm, QkvProjection,
    LatentAndCache, QueryAndRope, IndexProjection, IndexStore, IndexLogits,
    RadixHigh, RadixUpper, RadixLower, RadixLow, Top512, Count
};

enum class PeerStage {
    PrefetchFirst, ReadInput, QkvShard, PrefetchSecond, ReadLatent, QueryAndReturn, Count
};

enum class K2Stage {
    MlaSplit, MlaCombine, WoAInput, WoAProjection, WoAResults, WoBQuant, WoBInput,
    WoBTransfer, WoBProjection, WoBReduction, WoBResults, FfnPartials, FfnNorm,
    Router, TopK, Dispatch, Receive, WorkList, RoutedGateUp, RoutedQuant, RoutedDown,
    Combine, FfnPost, Count
};

class DeepSeekModel final : public galaxyprof::Model {
public:
    void register_kernels(galaxyprof::KernelRegistry& registry) const override;
};

const galaxyprof::KernelRegistry& kernels();
std::vector<const char*> layer_kernels(bool owner, bool peer);
} // namespace deepseek
