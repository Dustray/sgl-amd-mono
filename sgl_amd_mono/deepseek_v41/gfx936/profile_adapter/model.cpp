// SPDX-License-Identifier: Apache-2.0
#include "model.h"

namespace deepseek {
namespace kp = k3_profile;

static std::vector<std::string> k3_stages() {
    std::vector<std::string> names(kp::Count);
    names[kp::Verify] = "Verify acceptance and bonus token";
    names[kp::History] = "History, SWA slots, embedding and RMSNorm";
    names[kp::CommitQuant] = "Commit input INT8";
    names[kp::CommitProjection] = "Commit KV projection";
    names[kp::CommitStore] = "Commit SWA store";
    for (int i = 0; i < kp::Layers; ++i) {
        const std::string prefix = "Draft " + std::to_string(i) + " ";
        auto layer = names.begin() + kp::PrepareCount + i * kp::LayerCount;
        layer[kp::Prefix] = prefix + "SWA prefix gather";
        layer[kp::InputQuant] = prefix + "Attention input INT8";
        layer[kp::Qkv] = prefix + "wq_a and wkv";
        layer[kp::Latent] = prefix + "Q latent RMSNorm and SWA write";
        layer[kp::Query] = prefix + "wq_b and RoPE";
        layer[kp::MlaSplit] = prefix + "Sparse MLA split";
        layer[kp::MlaCombine] = prefix + "MLA combine and inverse RoPE";
        layer[kp::WoA] = prefix + "WO_A BF16 projection";
        layer[kp::WoQuant] = prefix + "WO_B input INT8";
        layer[kp::WoB] = prefix + "WO_B INT8 projection";
        layer[kp::AttnPartials] = prefix + "Attention mHC partials";
        layer[kp::AttnPost] = prefix + "Attention mHC post and FFN norm partials";
        layer[kp::AttnNorm] = prefix + "FFN RMSNorm";
        layer[kp::Router] = prefix + "Router and EP epoch";
        layer[kp::TopK] = prefix + "Top-3 routing and input INT8";
        layer[kp::Dispatch] = prefix + "EP dispatch and shared gate+up";
        layer[kp::Receive] = prefix + "EP receive and shared activation";
        layer[kp::WorkList] = prefix + "Expert work list and shared down";
        layer[kp::GateUp] = prefix + "Routed gate+up";
        layer[kp::Activation] = prefix + "Routed activation INT8";
        layer[kp::Down] = prefix + "Routed down";
        layer[kp::Publish] = prefix + "EP combine publish and wait";
        layer[kp::Combine] = prefix + "EP combine";
        layer[kp::FfnPartials] = prefix + "FFN mHC partials";
        layer[kp::FfnPost] = prefix + "FFN mHC post";
        layer[kp::FfnNorm] = prefix + "Next attention RMSNorm";
    }
    names[kp::HeadNorm] = "Head RMSNorm";
    names[kp::Multicast] = "Head input multicast";
    names[kp::Ready] = "Head input ready";
    names[kp::Vocab] = "Vocabulary TP8 BF16 shard";
    for (int i = 0; i < kp::Steps; ++i) {
        auto sample = names.begin() + kp::Markov + i * kp::SampleCount;
        const std::string prefix = "Markov " + std::to_string(i) + " ";
        sample[kp::LocalBest] = prefix + "Projection and local top-1";
        sample[kp::Vote] = prefix + "TP8 vote and wait";
        sample[kp::GlobalBest] = prefix + "Global top-1";
    }
    return names;
}

void DeepSeekModel::register_kernels(galaxyprof::KernelRegistry& registry) const {
    using A = K1Stage;
    registry.add<A>(k1, "K1", k1, {
        {A::EngramQuant, "Engram INT8 quantization"},
        {A::EngramWkv, "Engram WKV"},
        {A::EngramGate, "Engram gate"},
        {A::FfnPost, "FFN post and attention mHC partials"},
        {A::AttentionNorm, "Attention RMSNorm, INT8 and mHC logits"},
        {A::QkvProjection, "wq_a + wkv projections and Sinkhorn"},
        {A::LatentAndCache, "Q latent, SWA store and compressor projections"},
        {A::QueryAndRope, "wq_b, RoPE, compressed KV and index queries"},
        {A::IndexProjection, "Index key projection and query packing"},
        {A::IndexStore, "Index key store and direct pages"},
        {A::IndexLogits, "Index logits"},
        {A::RadixHigh, "Index radix bits 31-24"},
        {A::RadixUpper, "Index radix bits 23-16"},
        {A::RadixLower, "Index radix bits 15-8"},
        {A::RadixLow, "Index radix bits 7-0"},
        {A::Top512, "Index top-512"}
    });

    using P = PeerStage;
    registry.add<P>(k1_peer, "K1 peer", k1, {
        {P::PrefetchFirst, "wq_a + wkv weight prefetch and wq_b first half"},
        {P::ReadInput, "Read normalized input"},
        {P::QkvShard, "wq_a + wkv TP8 shard"},
        {P::PrefetchSecond, "wq_b weight prefetch, second half"},
        {P::ReadLatent, "Read Q latent"},
        {P::QueryAndReturn, "wq_b, RoPE and return"}
    });

    using B = K2Stage;
    registry.add<B>(k2, "K2", k2, {
        {B::MlaSplit, "Sparse MLA split / EP epoch"},
        {B::MlaCombine, "Sparse MLA combine and inverse RoPE"},
        {B::WoAInput, "WO_A input ready"},
        {B::WoAProjection, "wo_a BF16 projection"},
        {B::WoAResults, "WO_A results ready"},
        {B::WoBQuant, "wo_b INT8 quantization"},
        {B::WoBInput, "WO_B input ready"},
        {B::WoBTransfer, "WO_B input transfer"},
        {B::WoBProjection, "wo_b INT8 projection"},
        {B::WoBReduction, "WO_B split-K reduction"},
        {B::WoBResults, "WO_B results ready"},
        {B::FfnPartials, "Attention mHC post and FFN partials"},
        {B::FfnNorm, "FFN RMSNorm and Engram IDs"},
        {B::Router, "Sinkhorn, router and dispatch quantization"},
        {B::TopK, "Top-k routing / shared gate+up"},
        {B::Dispatch, "EP dispatch publish / shared activation"},
        {B::Receive, "Receive expert inputs and gather Engram"},
        {B::WorkList, "Build HIPC work list / shared down"},
        {B::RoutedGateUp, "Routed gate+up"},
        {B::RoutedQuant, "Routed activation quantization"},
        {B::RoutedDown, "Routed down"},
        {B::Combine, "EP combine publish and wait"},
        {B::FfnPost, "EP combine and FFN mHC post"}
    });
    registry.add(k3, "K3", k3, k3_stages());
}

const galaxyprof::KernelRegistry& kernels() {
    static const galaxyprof::KernelRegistry registry(DeepSeekModel{});
    return registry;
}

std::vector<const char*> layer_kernels(bool owner, bool peer) {
    if (owner) return {k1, k2};
    if (peer) return {k1_peer, k2};
    return {k2};
}
} // namespace deepseek
