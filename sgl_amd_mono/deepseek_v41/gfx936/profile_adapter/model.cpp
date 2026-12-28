// SPDX-License-Identifier: Apache-2.0
#include "model.h"

namespace deepseek {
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
