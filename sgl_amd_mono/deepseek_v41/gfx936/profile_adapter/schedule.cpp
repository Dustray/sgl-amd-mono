// SPDX-License-Identifier: Apache-2.0
#include "model.h"
#include "galaxyprof/export.h"
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>

namespace deepseek {
using namespace galaxyprof;
namespace {
using OperationName = std::optional<std::string>;
constexpr auto polling = std::nullopt;
constexpr int first_block = 0;
constexpr int signal_block = blocks - 1;
constexpr int wave_size = 64;
constexpr int waves_per_block = threads / wave_size;
constexpr int hardware_id_bits = std::numeric_limits<uint32_t>::digits;
constexpr int expert_count = 384;
constexpr int router_threads_per_expert = 32;
constexpr int experts_per_block = threads / router_threads_per_expert;
constexpr int router_blocks = expert_count / experts_per_block;
constexpr int top_k = 6;
constexpr int routed_rows = verify_rows * top_k;
constexpr int shared_blocks = blocks - ranks;
constexpr int input_groups = 2;
constexpr int residual_begin = input_groups * verify_rows;
constexpr int norm_end = residual_begin + verify_rows * ranks;
constexpr int residual_end = router_blocks - verify_rows;
constexpr int residual_scatter_begin = blocks - input_groups * ranks;
constexpr int shared_quant_begin = router_blocks + verify_rows;
constexpr int index_weights_begin = blocks - waves_per_block;
constexpr int query_send_begin = 16;
constexpr int latent_send_begin = blocks - input_groups * ranks;
constexpr int history_blocks = 64;
constexpr int projection_blocks = blocks - verify_rows;
constexpr int latent_blocks_per_row = 2;
constexpr int raw_qkv_block = latent_blocks_per_row * decode_rows;
constexpr int decode_mix_block = raw_qkv_block + decode_rows;
constexpr int verify_mix_begin = verify_rows * latent_blocks_per_row;
constexpr int verify_mix_end = verify_mix_begin + verify_rows;
constexpr int peer_index_begin = 48;
constexpr int striped_index_begin = 48;
constexpr char verify_post[] = "FFN post, attention mHC partials and SWA history check";

template<class Stage>
constexpr int ordinal(Stage stage) {
    return static_cast<int>(stage);
}

// Each kernel owns its phase meanings. The low bits are per-block activity;
// the remaining bits identify the layout shared by the entire launch.
template<class Stage>
struct StageLayout {
    std::array<uint32_t, blocks> flags{};
    std::vector<std::string> names;
    uint32_t layout;

    explicit StageLayout(const Launch& launch) : names(launch.stages) {
        if (launch.blocks() != blocks || names.size() != ordinal(Stage::Count) || launch.marks.size() != launch.words())
            throw std::runtime_error("Invalid DeepSeek stage layout");
        for (int block = 0; block < blocks; ++block)
            flags[block] = uint64_t(launch.marks[block * launch.width()]) >> hardware_id_bits;
        layout = flags.front() >> ordinal(Stage::Count);
        for (auto mask : flags) {
            if (mask >> ordinal(Stage::Count) != layout)
                throw std::runtime_error("Inconsistent activity layout");
        }
    }

    bool active(int block, Stage stage) const {
        return flags[block] & (1u << ordinal(stage));
    }
    std::string& label(Stage stage) { return names[ordinal(stage)]; }
    const std::string& label(Stage stage) const { return names[ordinal(stage)]; }
};

struct PeerSchedule : StageLayout<PeerStage> {
    using S = PeerStage;
    enum class Variant { Direct = 1, LocalRope = 3, LocalRopeAndIndex = 7, Post = 11, PostAndIndex = 15 };
    const Variant variant;
    const bool post;

    explicit PeerSchedule(const Launch& launch)
        : StageLayout(launch), variant(static_cast<Variant>(layout)),
          post(variant == Variant::Post || variant == Variant::PostAndIndex) {
        switch (variant) {
        case Variant::Direct: break;
        case Variant::Post:
        case Variant::LocalRope:
            label(S::QueryAndReturn) = "wq_b and local RoPE";
            break;
        case Variant::PostAndIndex:
        case Variant::LocalRopeAndIndex:
            label(S::QueryAndReturn) = "wq_b, local RoPE and index query TP8 shard";
            break;
        default: throw std::runtime_error("Unknown K1 peer layout");
        }
        if (post) {
            label(S::ReadInput) = verify_post;
            label(S::QkvShard) = "Read normalized input and wq_a + wkv TP8 shard";
        }
    }

    Task task(S stage, int block) const {
        Task result;
        if (active(block, stage)) {
            result.name = label(stage);
            if (stage == S::QueryAndReturn && block < peer_index_begin &&
                (variant == Variant::LocalRopeAndIndex || variant == Variant::PostAndIndex))
                result.name = "wq_b and local RoPE";
        }
        result.peer = (!post && stage == S::ReadInput) || stage == S::ReadLatent;
        result.annotate_prior_wait = stage != S::PrefetchFirst;
        result.include_barrier_in_peer_wait = stage == S::PrefetchFirst || stage == S::PrefetchSecond ||
                                              (post && stage == S::ReadInput);
        if (result.include_barrier_in_peer_wait) result.barrier = "peer";
        return result;
    }
};

struct K1Schedule : StageLayout<K1Stage> {
    using S = K1Stage;
    enum class Variant {
        Local = 1, QueryBatch = 2, QkvShard = 3, History = 5, EarlyQkv = 7, StripedQuery = 15,
        StripedHistory = 31, Post = 63, DistributedPost = 127
    };
    const Variant variant;
    const int rank, rows;
    const bool mtp, sharded, striped_history, striped, early, split;

    K1Schedule(const Record& record, const Launch& launch)
        : StageLayout(launch), variant(static_cast<Variant>(layout & 127u)), rank(record.rank), rows(launch.rows),
          mtp(record.mtp), sharded(variant != Variant::Local && variant != Variant::History &&
                                   variant != Variant::QueryBatch),
          striped_history(variant == Variant::StripedHistory || variant == Variant::Post ||
                          variant == Variant::DistributedPost),
          striped(variant == Variant::StripedQuery || striped_history),
          early(variant == Variant::EarlyQkv || striped),
          split(striped || variant == Variant::History || sends_latent()) {
        if (layout > 127u && ((variant != Variant::DistributedPost && variant != Variant::QueryBatch) ||
                             (layout >> 7) > 2))
            throw std::runtime_error("Unknown K1 layout");
        switch (variant) {
        case Variant::Local:
        case Variant::QueryBatch:
        case Variant::QkvShard:
        case Variant::History:
        case Variant::EarlyQkv:
        case Variant::StripedQuery:
        case Variant::Post:
        case Variant::DistributedPost:
        case Variant::StripedHistory: break;
        default: throw std::runtime_error("Unknown K1 layout");
        }
        if (sharded) label(S::QkvProjection) = "wq_a + wkv TP8 shard, Sinkhorn and QKV gather";
        if (variant == Variant::QueryBatch) {
            label(S::LatentAndCache) = "Gather DP query latents, SWA store and compressor projections";
            label(S::QueryAndRope) = "Batched wq_b TP8, RoPE, query return and index queries";
        }
        if (early && !mtp) {
            label(S::FfnPost) = "FFN post and mixed input";
            label(S::AttentionNorm) = "QKV input publish and attention mHC partials";
            label(S::QkvProjection) = "wq_a + wkv TP8 shard, attention mHC logits, Sinkhorn and QKV gather";
        }
        if (striped && mtp) label(S::AttentionNorm) = "Attention RMSNorm, INT8 and QKV input publish";
        if (variant == Variant::History) {
            label(S::AttentionNorm) = "Attention RMSNorm, INT8, mHC logits and SWA history check";
            label(S::QueryAndRope) = "wq_b, RoPE, Q latent and SWA delta, compressed KV and index queries";
        }
        if (striped_history) {
            label(S::FfnPost) = mtp ? verify_post : "FFN post, mixed input and SWA history check";
            label(S::QueryAndRope) = "wq_b, RoPE, SWA delta, compressed KV and index queries";
        }
        if (variant == Variant::Post || variant == Variant::DistributedPost)
            label(S::AttentionNorm) = "Attention RMSNorm, INT8, QKV input publish and mHC gather";
        if (striped && active(decode_mix_block, S::LatentAndCache)) {
            label(S::QkvProjection) = "wq_a + wkv TP8 shard, attention mHC logits and QKV gather";
            label(S::LatentAndCache) = "Q latent, SWA store, attention Sinkhorn and compressor projections";
        }
    }

    bool sends_latent() const {
        int count = 0;
        for (int block = latent_send_begin; block < shared_blocks; ++block)
            if (active(block, S::QueryAndRope)) ++count;
        return count == ranks - 1;
    }

    std::string projection(int block) const {
        if (sharded && active(signal_block, S::QkvProjection)) {
            if (striped && active(decode_mix_block, S::LatentAndCache)) {
                const int mix_begin = mtp ? verify_mix_begin : decode_mix_block;
                if (block >= mix_begin && block < mix_begin + rows)
                    return "wq_a + wkv TP8 shard and attention mHC logits";
                return "wq_a + wkv TP8 shard";
            }
            if (block != projection_blocks) return "wq_a + wkv TP8 shard";
            if (early) return "wq_a + wkv TP8 shard and Attention mHC logits + Sinkhorn";
            return "wq_a + wkv TP8 shard and Attention Sinkhorn";
        }
        if (block >= projection_blocks) return "Attention Sinkhorn";
        return sharded ? "wq_a + wkv TP8 shard" : "wq_a + wkv projections";
    }

    std::string latent(int block) const {
        if (variant == Variant::QueryBatch) {
            if (block < verify_mix_begin)
                return block % latent_blocks_per_row ? "KV norm, RoPE + SWA store" :
                                                       "Q latent RMSNorm + INT8 and publish";
            if (block < norm_end) return block < verify_mix_begin + int(layout >> 7) * 32 ?
                "Gather DP query latents and compressor projection" : "Gather DP query latents";
        }
        if (variant == Variant::DistributedPost) {
            const int ratio = layout >> 7;
            if (block < ranks)
                return block % latent_blocks_per_row ? "KV norm, RoPE + SWA store" :
                                                       "Q latent RMSNorm + INT8 and publish";
            if (block < verify_mix_begin)
                return block % latent_blocks_per_row ? "KV norm, RoPE + SWA store and wq_b prefetch" :
                                                       "Q latent RMSNorm + INT8, publish and wq_b prefetch";
            const bool compress = block < verify_mix_begin + ratio * 32;
            if (block < verify_mix_end) return compress ? "Attention Sinkhorn, compressor and wq_b prefetch" :
                                                          "Attention Sinkhorn and wq_b prefetch";
            if (block >= shared_blocks && active(ranks, S::IndexProjection)) {
                if (compress) return "Compressor projection and index weight prefetch";
                return block >= index_weights_begin && block < index_weights_begin + 2 ?
                    "Index head weights and index weight prefetch" : "Index weight prefetch";
            }
            return compress ? "Compressor projection and wq_b prefetch" : "wq_b weight prefetch";
        }
        const bool query = block % latent_blocks_per_row == 0;
        if (striped_history && block < rows * latent_blocks_per_row && query)
            return "Q latent RMSNorm + INT8 and publish";
        if (striped && mtp && block >= verify_mix_begin && block < verify_mix_end)
            return active(verify_mix_end, S::LatentAndCache) ?
                "Attention Sinkhorn and compressor projection" : "Attention Sinkhorn";
        if (striped && !mtp && block == decode_mix_block) return "Attention Sinkhorn";
        if (sharded && !mtp && block == raw_qkv_block) return "Copy raw QKV / compressor projection";
        if (block < verify_mix_begin) return query ? "Q latent RMSNorm + INT8" : "KV norm, RoPE + SWA store";
        return block < index_weights_begin ? "Compressor projection" : "Index head weights";
    }

    std::string query(int block) const {
        if (variant == Variant::QueryBatch) {
            if (block >= shared_blocks) return "Index queries";
            return block < rows && (layout >> 7) ? "TP8 wq_b, RoPE, query return and compressed KV store" :
                                                   "TP8 wq_b, RoPE and query return";
        }
        if (variant == Variant::DistributedPost) {
            const bool compression = layout >> 7;
            if (block < ranks) {
                const bool local = block == rank;
                if (block < rows && compression)
                    return local ? "Local SWA and compressed KV store" : "SWA send and compressed KV store";
                return local ? "Local SWA" : "SWA send";
            }
            if (block >= shared_blocks && active(ranks, S::IndexProjection))
                return "Index queries";
            return "wq_b and RoPE";
        }
        if (striped) {
            if (block >= query_send_begin && block < query_send_begin + ranks) {
                const bool local = block == query_send_begin + rank;
                if (striped_history)
                    return local ? "wq_b, RoPE + local SWA" : "wq_b, RoPE + SWA send";
                return local ? "wq_b and RoPE" : "wq_b, RoPE + Q latent send";
            }
            if (block >= striped_index_begin && active(index_weights_begin, S::LatentAndCache))
                return "wq_b, RoPE + index queries";
            if (block < rows && active(verify_mix_end, S::LatentAndCache))
                return "wq_b, RoPE + compressed KV store";
            return "wq_b and RoPE";
        }
        if (split && block >= latent_send_begin) {
            if (variant == Variant::History && block < shared_blocks)
                return block == latent_send_begin + rank ? "Local SWA" : "Send Q latent and SWA";
            return block < shared_blocks ? "Send Q latent" : "Index queries";
        }
        if (block < rows && active(verify_mix_begin, S::LatentAndCache))
            return "wq_b, RoPE + compressed KV store";
        if (!split && block >= striped_index_begin && active(index_weights_begin, S::LatentAndCache))
            return "wq_b, RoPE + index queries";
        return "wq_b and RoPE";
    }

    Task task(S stage, int block) const {
        Task result;
        if (!active(block, stage)) return result;
        result.name = label(stage);
        switch (stage) {
        case S::AttentionNorm:
            if (variant == Variant::History && block >= rows && block < rows + history_blocks) {
                result.name = "SWA history check";
                result.peer = true;
            } else if (sharded && block < rows) {
                result.name = "Attention RMSNorm, INT8 and QKV input publish";
            } else if (variant == Variant::DistributedPost) {
                result.name = (block - rows) / (ranks - 1) < rows ?
                    "Gather residual and attention mHC partials" : "Gather residual";
                result.peer = true;
            } else if (variant == Variant::Post) {
                const bool local = (block - rows) / ranks == rank;
                // Older captures assigned all eight local blocks to statistics.
                if (active(rows + (rank + 1) * ranks - 1, stage)) {
                    result.name = local ? "Gather attention mHC partials" : "Gather residual";
                    result.peer = true;
                } else {
                    if (local) result.name = "Copy local DSpark auxiliary output";
                    else if ((block - rows) % ranks < rows) result.name = "Gather residual and attention mHC partials";
                    else result.name = "Gather residual";
                    result.peer = !local;
                }
            } else if (early) {
                result.name = "Attention mHC partials";
            } else {
                result.name = block < projection_blocks ? "Attention RMSNorm and INT8" : "Attention mHC logits";
            }
            break;
        case S::QkvProjection: result.name = projection(block); break;
        case S::LatentAndCache:
            result.name = latent(block);
            result.peer = variant == Variant::QueryBatch && block >= verify_mix_begin && block < norm_end &&
                          (block - verify_mix_begin) / verify_rows != rank;
            break;
        case S::QueryAndRope: {
            result.name = query(block);
            const int send = variant == Variant::DistributedPost ? 0 : striped ? query_send_begin : latent_send_begin;
            result.peer = variant == Variant::QueryBatch ? block < latent_send_begin :
                          split && block >= send && block < send + ranks && block != send + rank;
            break;
        }
        case S::IndexProjection:
            if (variant == Variant::QueryBatch && block == signal_block) {
                result.name = "Wait for wq_b shards";
                result.peer = true;
            } else result.name = block < ranks ? "Index key projection" : "Index query packing";
            break;
        case S::IndexStore:
            if (!active(first_block, S::IndexProjection)) {
                result.name = "Direct pages";
            } else {
                // Legacy masks use the bit below the highest set layout bit as the selection marker.
                const int highest_bit = hardware_id_bits - 1 - __builtin_clz(flags.front());
                const int marker = highest_bit - 1;
                if (flags[block] & (1u << marker)) result.name = "Index key store";
            }
            break;
        default: break;
        }
        return result;
    }
};

struct K2Schedule : StageLayout<K2Stage> {
    using S = K2Stage;
    enum class Variant {
        ExpertParallel = 1,
        MultiTp = 2,
        SharedInput = 3,
        LocalDispatch = 5,
        SharedActivation = 7,
        RoutedCopy = 9,
        RoutedScatter = 11,
        RoutedResidual = 13,
        SharedTp = 15
    };
    // Additional flags in the high portion of the K2 layout word.
    static constexpr uint32_t qkv_shard_bit = 1u << 4;
    static constexpr uint32_t local_heads_bit = 1u << 5;
    static constexpr uint32_t post_shard_bit = 1u << 6;
    static constexpr uint32_t next_post_bit = 1u << 7;
    static constexpr uint32_t pull_kv_bit = 1u << 8;
    static constexpr uint32_t layout_flags = qkv_shard_bit | local_heads_bit | post_shard_bit | next_post_bit | pull_kv_bit;

    const Variant variant;
    const int rows, source_rows;
    const bool qkv_shard, local_heads, split_query;

    K2Schedule(const Record& record, const Launch& launch)
        : StageLayout(launch), variant(static_cast<Variant>(layout & ~layout_flags)),
          rows(launch.rows), source_rows(record.mtp ? verify_rows : decode_rows),
          qkv_shard(layout & qkv_shard_bit), local_heads(layout & local_heads_bit),
          split_query(active(signal_block, S::WoBTransfer)) {
        switch (variant) {
        case Variant::LocalDispatch:
        case Variant::RoutedCopy:
        case Variant::RoutedScatter:
        case Variant::RoutedResidual:
            routed_labels();
            break;
        case Variant::SharedInput:
        case Variant::SharedActivation:
        case Variant::SharedTp:
            shared_labels();
            break;
        case Variant::MultiTp:
            if (source_rows == verify_rows) {
                label(S::MlaCombine) = "Sparse MLA combine, inverse RoPE and WO_A scatter";
                label(S::WoAInput) = "Pack DP rows for WO_A";
                label(S::WoAProjection) = "WO_A TP8 BF16 projection and return";
            }
            label(S::TopK) = "Shared gate+up, Top-k routing and DP input exchange";
            label(S::Dispatch) = "Shared activation quantization and Engram gather";
            label(S::WorkList) = "Group routes by expert and compute shared down";
            label(S::RoutedGateUp) = "Grouped TP8 routed gate+up";
            label(S::RoutedQuant) = "Gather routed activation shards and quantize";
            label(S::RoutedDown) = "Grouped TP8 routed down";
            label(S::Combine) = "TP8 weighted combine and return";
            label(S::FfnPost) = "Shared add and FFN mHC post";
            break;
        case Variant::ExpertParallel:
            if (active(verify_rows, S::Dispatch)) {
                label(S::TopK) = "Top-k routing";
                label(S::Dispatch) = "EP dispatch publish / shared gate+up";
                label(S::Receive) = "Receive expert inputs, shared activation and gather Engram";
            }
            break;
        default: throw std::runtime_error("Unknown K2 layout");
        }
        if (split_query) {
            // Query exchange shifts the early projection stages by one slot.
            label(S::WoBQuant) = label(S::WoAResults);
            label(S::WoAResults) = label(S::WoAProjection);
            label(S::WoAProjection) = label(S::WoAInput);
            label(S::MlaSplit) = "Query exchange";
            label(S::MlaCombine) = rows ? "Sparse MLA split" : "wq_b, RoPE and return";
            label(S::WoAInput) = "Sparse MLA combine, inverse RoPE and WO_A scatter";
            label(S::WoBInput) = "WO_B INT8 quantization and scatter";
            label(S::WoBTransfer) = "WO_B input ready";
        }
        if (qkv_shard && !rows) {
            label(S::MlaSplit) = "wq_a + wkv input wait and copy";
            label(S::MlaCombine) = "wq_a + wkv TP8 shard";
            label(S::WoAInput) = "wq_b, RoPE and return";
        }
        if (local_heads) local_head_labels();
        if (!rows && active(first_block, S::FfnPost)) label(S::FfnPost) = "Engram WKV";
    }

    bool residual_layout() const {
        return variant == Variant::LocalDispatch || variant == Variant::RoutedResidual;
    }

    bool routed() const {
        return residual_layout() || variant == Variant::RoutedScatter || variant == Variant::RoutedCopy;
    }

    bool shared() const {
        return variant == Variant::SharedInput || variant == Variant::SharedActivation || variant == Variant::SharedTp;
    }

    bool striped_norm() const {
        return source_rows == verify_rows && active(norm_end - 1, S::FfnNorm);
    }

    void routed_labels() {
        if (residual_layout()) {
            label(S::WoBReduction) = "WO_B split-K reduction and attention mHC post";
            label(S::WoBResults) = "FFN partials and residual staging";
            label(S::FfnPartials) = "Gather FFN partials and mixed input";
        }
        if (variant == Variant::RoutedResidual) {
            label(S::FfnNorm) = "FFN RMSNorm, shared INT8 and Engram IDs";
            label(S::Router) = "TP8 router scores and shared gate+up";
            label(S::TopK) = "Top-k, dispatch, shared reduction, residual gather and Sinkhorn";
        } else if (variant == Variant::RoutedScatter) {
            label(S::FfnNorm) = "FFN RMSNorm, shared INT8 scatter, Sinkhorn and Engram IDs";
            label(S::Router) = "TP8 router scores and shared gate+up";
            label(S::TopK) = "Top-k, dispatch quantization and shared reduction";
        }
        if (variant == Variant::LocalDispatch) {
            const bool striped = striped_norm();
            label(S::FfnNorm) = striped ? "FFN RMSNorm, shared INT8 and Engram IDs" :
                                        "FFN RMSNorm, shared INT8, mHC logits and Engram IDs";
            label(S::Router) = "Router scores and broadcast with shared gate+up";
            label(S::TopK) = striped ? "Local dispatch INT8, shared reduction, mHC logits and Sinkhorn" :
                                     "Local dispatch INT8, shared reduction and Sinkhorn";
            label(S::Dispatch) = "Wait for router scores";
            label(S::Receive) = "Local Top-k and residual gather";
            label(S::WorkList) = "Gather Engram";
            label(S::RoutedGateUp) = "Routed gate+up and shared activation quantization";
        } else {
            label(S::Dispatch) = "Shared activation quantization";
            label(S::Receive) = "EP dispatch publish and wait";
            label(S::WorkList) = "Copy routed and shared inputs and gather Engram";
        }
        label(S::RoutedQuant) = "Routed activation quantization / shared down";
        label(S::RoutedDown) = "Routed down by output column";
        label(S::Combine) = "TP8 weighted combine, shared add and return";
        label(S::FfnPost) = "FFN output and mHC post";
    }

    void shared_labels() {
        label(S::TopK) = "Top-k routing / shared input copy";
        label(S::Dispatch) = "EP dispatch publish / shared gate+up";
        label(S::Receive) = variant == Variant::SharedInput ?
            "Receive expert inputs, shared activation and gather Engram" : "Receive expert inputs and gather Engram";
        label(S::WorkList) = "Build HIPC work list";
        if (variant == Variant::SharedTp) label(S::RoutedGateUp) = "Routed gate+up / shared activation exchange";
        if (variant == Variant::SharedActivation)
            label(S::RoutedGateUp) = "Routed gate+up / shared activation gather and quantization";
        label(S::RoutedQuant) = "Routed activation quantization / shared down";
    }

    void local_head_labels() {
        if (layout & pull_kv_bit)
            label(S::MlaSplit) = "Wait for selected KV and pull delta";
        else label(S::MlaSplit) = rows ? "Selected KV delta publish" :
            (active(first_block, S::MlaSplit) ? "Local query projection and KV wait" : "Wait for selected KV");
        if ((layout & post_shard_bit) && !rows && active(first_block, S::MlaSplit) && !(layout & pull_kv_bit))
            label(S::MlaSplit) = "FFN post, attention mHC partials, SWA history check, local query projection and KV wait";
        label(S::MlaCombine) = source_rows == verify_rows ? "Local-head sparse MLA split" : "Local-head MLA QK and KV decode";
        if (source_rows == verify_rows && std::any_of(flags.begin(), flags.end(), [](auto mask) {
                return mask & (1u << ordinal(S::WoAInput));
            }))
            label(S::MlaCombine) = "Local-head sparse MLA split, QK and KV decode";
        label(S::WoAInput) = "Local-head MLA softmax and PV";
        label(S::WoAProjection) = "Local-head MLA combine and inverse RoPE";
        label(S::WoBQuant) = "WO_A local max and scale exchange";
        label(S::WoBInput) = "WO_B INT8 shard and multicast";
        label(S::WoBTransfer) = "Wait for WO_B shards";
    }

    OperationName local_dispatch(S stage, int block) const {
        const bool sinkhorn = block >= verify_rows && block < verify_rows + rows;
        const bool striped = striped_norm();
        switch (stage) {
        case S::FfnNorm: {
            const bool norm = striped ? block >= residual_begin && block < norm_end : block < source_rows;
            if (!rows) return norm ? "FFN RMSNorm and shared INT8" : "Engram buffer initialization";
            if (block == signal_block) return "Publish router mask and hash IDs";
            if (!norm && (striped || !sinkhorn)) return "Engram buffer initialization";
            std::string task = sinkhorn ? "FFN mHC logits" : "FFN RMSNorm and shared INT8";
            if (active(first_block, S::WorkList) && block < top_k * source_rows) task += " + Engram setup";
            return task;
        }
        case S::Router: return block < shared_blocks ? "Shared gate+up" : "Router scores and broadcast";
        case S::TopK:
            if (sinkhorn && striped) return "Local dispatch INT8, shared SwiGLU, FFN mHC logits and Sinkhorn";
            if (sinkhorn) return "Local dispatch INT8, shared SwiGLU and FFN Sinkhorn";
            if (block < shared_blocks) return "Local dispatch INT8 and shared SwiGLU";
            if (block == signal_block) return "Local dispatch INT8 and publish router scores";
            return "Local dispatch INT8";
        case S::Dispatch: return polling;
        case S::Receive: return block < shared_blocks ? "Collect attention residual" : "Local Top-k";
        case S::RoutedGateUp:
            if (rows && (layout & next_post_bit) && block >= shared_blocks)
                return block >= blocks - source_rows ?
                    "Routed gate+up, shared activation quantization and mHC coefficients for next K1" :
                    "Routed gate+up and mHC coefficients for next K1";
            return block >= blocks - source_rows ? "Routed gate+up and shared activation quantization" : "Routed gate+up";
        default: return label(stage);
        }
    }

    OperationName routed_task(S stage, int block) const {
        if (residual_layout()) {
            if (stage == S::WoBResults) return label(stage);
            if (stage == S::FfnPartials) {
                if (block == signal_block) return "Publish FFN shards";
                return rows ? "Gather FFN partials and mixed input" : "Gather FFN mixed input";
            }
        }
        if (variant == Variant::LocalDispatch && stage >= S::FfnNorm && stage <= S::RoutedGateUp)
            return local_dispatch(stage, block);
        if (variant == Variant::RoutedResidual && stage == S::FfnNorm)
            return block < source_rows ? "FFN RMSNorm and shared INT8" : "Engram buffer initialization";
        if (variant == Variant::RoutedResidual && stage == S::TopK && block >= residual_begin && block < router_blocks)
            return block < residual_end ? "Collect attention residual" : "FFN Sinkhorn";
        if (variant == Variant::RoutedScatter || variant == Variant::RoutedResidual) {
            if (stage == S::FfnNorm) {
                if (block == signal_block) return polling;
                if (block >= router_blocks) return "FFN Sinkhorn";
                if (block < ranks * rows) return "FFN RMSNorm, shared INT8 and scatter";
                return "Engram buffer initialization";
            }
            if (stage == S::Router) return block < shared_blocks ? "Shared gate+up" : "Router scores";
            if (stage == S::TopK) {
                if (block == signal_block) return "Publish router scores";
                if (block < verify_rows) return "Shared gate+up reduction and SwiGLU";
                if (block < residual_begin) return "Dispatch quantization";
                return block < shared_blocks + rows ? "Top-k routing" : "Clear dispatch routes";
            }
            if (stage == S::Dispatch) return rows ? "Shared activation quantization" : "Publish shared activation";
        }
        if (stage == S::Receive) return polling;
        if (stage == S::WorkList) {
            if (block >= input_groups * source_rows) return "Gather Engram";
            std::string task = block < source_rows ? "Copy routed input" : "Copy shared activation";
            if (active(signal_block, S::WorkList)) task += " and gather Engram";
            return task;
        }
        if (stage == S::RoutedQuant) return block < routed_rows ? "Routed activation quantization" : "Shared down";
        return label(stage);
    }

    OperationName shared_task(S stage, int block) const {
        const int shared_rows = variant == Variant::SharedTp ? source_rows : decode_rows;
        switch (stage) {
        case S::TopK:
            if (block >= blocks - shared_rows)
                return block < shared_blocks + rows ? "Top-k routing and shared expert input copy" :
                                                      "Shared expert input copy";
            return block < shared_blocks + rows ? "Top-k routing" : "Clear dispatch routes";
        case S::Dispatch:
            if (block == signal_block) return polling;
            return "Shared gate+up";
        case S::Receive:
            if (block < router_blocks) return "Receive expert inputs";
            if (block != signal_block) return "Gather Engram";
            return variant == Variant::SharedInput ? "Shared activation gather and quantization" :
                                                     "Publish shared activation and gather Engram";
        case S::RoutedGateUp:
            if (variant == Variant::SharedInput) return label(stage);
            if (block < blocks - shared_rows) return "Routed gate+up";
            if (variant == Variant::SharedTp)
                return rows ? "Shared activation quantization and publish" : "Shared INT8 activation wait and copy";
            return "Shared activation gather and quantization";
        case S::RoutedQuant:
            return block >= top_k * shared_rows ? "Shared down" : "Routed activation quantization";
        default: return label(stage);
        }
    }

    std::string expert_parallel_task(S stage, int block) const {
        switch (stage) {
        case S::FfnNorm:
            if (block >= rows) return "Engram buffer initialization";
            if (!active(verify_rows, S::FfnNorm)) return "FFN RMSNorm";
            break;
        case S::Router:
            if (block < router_blocks) return "Router scores";
            if (block < shared_quant_begin) return "FFN Sinkhorn";
            if (block < shared_quant_begin + verify_rows) return "Dispatch quantization";
            if (block < shared_quant_begin + 2 * verify_rows) return "Shared input quantization";
            throw std::out_of_range("Router work outside the assigned blocks");
        case S::TopK:
            if (block < shared_blocks) return "Shared gate+up";
            return block < shared_blocks + rows ? "Top-k routing" : "Clear dispatch routes";
        case S::Dispatch:
            return active(verify_rows, S::Dispatch) ? "Shared gate+up" : "Shared activation quantization";
        case S::Receive:
            if (active(verify_rows, S::Dispatch)) {
                const std::string suffix = active(shared_quant_begin, S::Receive) ? " and gather Engram" : "";
                if (block >= router_blocks && block < router_blocks + rows)
                    return "Shared activation quantization" + suffix;
                if (block < router_blocks) return "Receive expert inputs" + suffix;
            }
            if (block >= router_blocks) return "Gather Engram";
            if (!active(router_blocks, S::Receive)) return "Receive expert inputs";
            break;
        case S::WorkList:
            if (block != first_block) return "Shared down";
            break;
        default: break;
        }
        return label(stage);
    }

    OperationName operation(S stage, int block) const {
        if (variant == Variant::MultiTp) {
            if (stage == S::TopK && block >= shared_blocks)
                return block < shared_blocks + rows ? "Top-k and gather DP routes and inputs" :
                                                      "Gather DP routes and inputs";
            if (stage == S::Dispatch) {
                if (block >= rows) return "Gather Engram";
                if (!active(verify_rows, stage)) return "Shared activation quantization";
            }
            if (stage == S::WorkList && !rows) return "Group routes by expert";
            if ((stage >= S::MlaCombine && stage <= S::WoBResults) || stage >= S::Dispatch)
                return label(stage);
        }
        if (local_heads && stage <= S::WoAProjection) {
            if (stage == S::MlaSplit && !rows && !(layout & pull_kv_bit) && !active(first_block, stage)) return polling;
            return label(stage);
        }
        if (local_heads && stage >= S::WoBQuant && stage <= S::WoBTransfer) {
            if (stage == S::WoBTransfer) return polling;
            return label(stage);
        }

        const auto& name = label(stage);
        if (split_query && stage <= S::WoBTransfer) {
            if (stage == S::MlaSplit) {
                if (qkv_shard && !rows) return name;
                return polling;
            }
            if (stage == S::MlaCombine || stage == S::WoAInput || stage == S::WoBInput) return name;
            // Interpret the shifted slots by their original operations.
            switch (stage) {
            case S::WoAProjection: stage = S::WoAInput; break;
            case S::WoAResults: stage = S::WoAProjection; break;
            case S::WoBQuant: stage = S::WoAResults; break;
            case S::WoBTransfer: stage = S::WoBInput; break;
            default: break;
            }
        }
        if (residual_layout() && stage == S::WoAProjection && block >= residual_scatter_begin)
            return (layout & post_shard_bit) ? "Scatter attention mHC coefficients" : "Scatter attention residual";
        if (rows && (layout & next_post_bit) && !routed()) {
            if (stage == S::FfnNorm && block >= rows && block < rows + history_blocks)
                return "Stage residual for next K1";
            if (stage == S::Receive && block >= shared_quant_begin && block < shared_quant_begin + ranks)
                return "Send mHC coefficients for next K1";
        }
        if (routed() && (stage >= S::Receive || (variant != Variant::RoutedCopy && stage >= S::FfnNorm) ||
                         (residual_layout() && stage >= S::WoBResults)))
            return routed_task(stage, block);
        if (shared() && stage >= S::TopK && stage <= S::RoutedQuant) return shared_task(stage, block);
        if ((stage == S::Dispatch || stage == S::Combine) && block == signal_block) return polling;
        if (stage == S::WoAInput || stage == S::WoBInput) {
            if (!rows) return polling;
            return stage == S::WoAInput ? "Publish WO_A input" : "Publish WO_B input";
        }
        if (stage == S::WoAResults || stage == S::WoBResults) {
            if (rows) return polling;
            return stage == S::WoAResults ? "Publish WO_A results" : "Publish WO_B results";
        }
        if (stage == S::MlaCombine && active(signal_block, S::WoAInput))
            return "Sparse MLA combine, inverse RoPE and WO_A scatter";
        if (stage == S::WoBQuant && rows && active(rows, S::WoBQuant))
            return "WO_B INT8 quantization and scatter";
        if (!rows) {
            if (stage == S::MlaSplit) return "EP epoch";
            if (stage == S::FfnNorm) return "Clear Engram IDs";
            if (stage == S::TopK) return "Clear dispatch routes";
            if (stage == S::WorkList) return "Build HIPC work list";
        }
        if (stage >= S::FfnNorm && stage <= S::WorkList) return expert_parallel_task(stage, block);
        return name;
    }

    bool peer_transfer(S stage, int block) const {
        if (residual_layout()) {
            if (stage == S::WoBResults) return false;
            if (stage == S::FfnPartials) return true;
            if (variant == Variant::LocalDispatch && stage >= S::FfnNorm && stage <= S::WorkList) {
                return ((stage == S::FfnNorm || stage == S::TopK) && block == signal_block) ||
                       (stage == S::Router && block >= shared_blocks) || stage == S::WorkList ||
                       (stage == S::Receive && block < shared_blocks);
            }
            if (stage == S::WoAProjection && !split_query && !local_heads && block >= residual_scatter_begin)
                return true;
            if (stage == S::WoAResults && split_query && block >= residual_scatter_begin)
                return true;
            if (variant == Variant::RoutedResidual && stage == S::TopK &&
                block >= residual_begin && block < residual_end) return true;
        }
        if (!rows && (variant == Variant::RoutedScatter || variant == Variant::RoutedResidual) &&
            ((stage == S::TopK && block == signal_block) || stage == S::Dispatch)) return true;
        if (local_heads)
            return stage == S::MlaSplit || stage == S::WoBQuant || stage == S::WoBInput ||
                   stage == S::WoBTransfer || stage == S::WoBResults;
        if (split_query)
            return stage == S::WoAProjection || stage == S::WoBQuant || stage == S::WoBTransfer ||
                   stage == S::WoBResults;
        return stage == S::WoAInput || stage == S::WoAResults || stage == S::WoBInput ||
               stage == S::WoBTransfer || stage == S::WoBResults || (stage == S::MlaSplit && !rows);
    }

    Task task(S stage, int block) const {
        Task result;
        if (active(block, stage)) {
            auto name = operation(stage, block);
            result.polling = !name;
            if (name) result.name = std::move(*name);
        }
        result.show_poll = local_heads && (stage == S::MlaSplit || stage == S::WoBTransfer);
        if (variant == Variant::MultiTp) {
            result.peer = (stage == S::TopK && block >= shared_blocks) ||
                          (stage == S::Dispatch && active(verify_rows, stage)) || stage == S::RoutedQuant;
            if ((source_rows == verify_rows && (stage == S::MlaCombine || stage == S::WoAProjection)) ||
                stage == S::RoutedGateUp || stage == S::Combine)
                result.barrier = "grid+peer";
            if (stage == S::WoBProjection) result.barrier = "block";
            return result;
        }
        result.mixed = stage == S::MlaSplit && !split_query && rows && active(signal_block, S::WoAInput)
                       && block == signal_block;
        result.peer = peer_transfer(stage, block);
        if (stage == S::WoBProjection && !split_query && !active(signal_block, S::WoAInput))
            result.barrier = "block";
        if (routed()) {
            if (stage == S::RoutedDown || (variant != Variant::RoutedCopy && stage == S::TopK) ||
                (variant == Variant::LocalDispatch && stage == S::Dispatch)) result.barrier = "block";
            else if (stage == S::RoutedGateUp || stage == S::Combine) result.barrier = "grid+peer";
        }
        return result;
    }
};

Schedule k3_schedule(const Launch& launch) {
    namespace kp = k3_profile;
    const auto& kernel = kernels().at(k3);
    if (launch.blocks() != blocks || launch.stages.size() != kp::Count || launch.marks.size() != launch.words())
        throw std::runtime_error("Invalid K3 stage layout");
    const auto flags = uint64_t(launch.marks.front()) >> hardware_id_bits;
    const bool layout = flags == kp::Sharded, multi = flags == kp::Multi;
    if (flags && !layout && !multi) throw std::runtime_error("Unknown K3 schedule");
    for (int block = 1; block < blocks; ++block)
        if ((uint64_t(launch.marks[block * launch.width()]) >> hardware_id_bits) != flags)
            throw std::runtime_error("Inconsistent K3 schedule");

    // The owner and peers execute different operations in the same barrier
    // interval. Preserve the original registration for unsharded captures.
    const bool owner = launch.rows != 0;
    auto names = launch.stages;
    if (layout) {
        for (int i = 0; i < kp::Layers; ++i) {
            const auto prefix = "Draft " + std::to_string(i) + " ";
            auto layer = names.begin() + kp::PrepareCount + i * kp::LayerCount;
            layer[kp::Prefix] = prefix + (owner ? "SWA prefix gather and EP epoch" : "EP epoch");
            layer[kp::InputQuant] = prefix + (owner ? "Attention input INT8 and residual scatter" :
                                                       "Wait for attention mHC residual");
            if (!owner) layer[kp::Qkv] = prefix + "Attention mHC partials";
            layer[kp::Latent] = prefix + (owner ? "Q latent, SWA write and mHC squares" : "Wait for SWA and Q latent");
            layer[kp::Query] = prefix + (owner ? "SWA multicast, local wq_b and RoPE" : "Local wq_b and RoPE");
            layer[kp::MlaSplit] = prefix + "Local-head sparse MLA split";
            layer[kp::MlaCombine] = prefix + "Local-head MLA combine and inverse RoPE";
            layer[kp::WoA] = prefix + "WO_A BF16 shard";
            layer[kp::WoQuant] = prefix + (owner ? "WO_B input INT8 multicast" : "Wait for WO_B input");
            layer[kp::WoB] = prefix + "WO_B INT8 shard";
            layer[kp::AttnPartials] = prefix + "Attention mHC reduction and Sinkhorn";
            layer[kp::Router] = prefix + "Router";
            layer[kp::TopK] = prefix + "Top-3 routing, input INT8 and residual scatter";
            layer[kp::Dispatch] = prefix + "EP dispatch publish and wait";
            layer[kp::Receive] = prefix + "EP receive, FFN mHC partials and shared gate+up";
            layer[kp::WorkList] = prefix + "Expert work list and shared activation ready";
            layer[kp::GateUp] = prefix + "Routed gate+up and shared activation exchange";
            layer[kp::Activation] = prefix + "Routed activation INT8 and shared down";
            layer[kp::FfnPartials] = prefix + "FFN mHC reduction and Sinkhorn";
        }
    }
    if (multi) {
        names[kp::HeadNorm] = owner ? "Head RMSNorm and publish" : "Clear idle head input";
        names[kp::Multicast] = "Gather DP hidden states and bonus tokens";
        names[kp::Vocab] = "Batched TP8 vocabulary projection";
    }
    return {kernel.title, kernel.category, names, [&launch, layout, multi, owner, names = std::move(names)](int stage, int block) {
        Task task;
        const auto* times = launch.marks.data() + block * launch.width() + 1 + 2 * stage;
        const int index = stage - kp::PrepareCount;
        const int op = index % kp::LayerCount;
        if (layout && index >= 0 && stage < kp::Head &&
            (op == kp::WoA || op == kp::WoQuant || op == kp::WoB ||
             (!owner && (op == kp::InputQuant || op == kp::Latent))))
            task.barrier = "grid+peer";
        if (multi && stage == kp::HeadNorm) task.barrier = "grid+peer";
        if (times[0] == times[1]) return task;
        task.name = names[stage];
        if (stage >= kp::PrepareCount && stage < kp::Head) {
            const auto prefix = "Draft " + std::to_string(index / kp::LayerCount) + " ";
            constexpr int local = 16, slots = expert_count / ranks;
            switch (op) {
            case kp::Prefix:
                if (layout && block == signal_block) task.peer = true;
                break;
            case kp::InputQuant:
                if (layout && !owner) task.polling = true;
                else if (layout && block >= kp::Steps) {
                    task.name = prefix + "Attention mHC residual scatter";
                    task.peer = true;
                } else if (layout) task.name = prefix + "Attention input INT8";
                break;
            case kp::Latent:
                if (layout && !owner) task.polling = true;
                else if (layout && block >= 2 * kp::Steps) task.name = prefix + "Attention mHC squares";
                else task.name = prefix + (block % 2 ? "SWA write" : "Q latent RMSNorm and INT8");
                break;
            case kp::WoQuant:
                if (layout) {
                    task.peer = true;
                    task.polling = !owner;
                    if (owner && block == signal_block) task.name = prefix + "WO_B input publish";
                }
                break;
            case kp::Router:
                if (layout) break;
                if (!owner) task.name = prefix + "EP epoch";
                else if (block != signal_block) task.name = prefix + "Router";
                task.peer = block == signal_block;
                break;
            case kp::TopK:
                if (block < verify_rows) task.name = prefix + (block < launch.rows ? "Top-3 routing" : "Clear routes");
                else if (layout && block >= verify_rows + launch.rows * (1 + ranks)) {
                    task.name = prefix + "FFN mHC residual scatter";
                    task.peer = true;
                } else task.name = prefix + (block < verify_rows + launch.rows ? "Dispatch input INT8" : "Shared input INT8");
                break;
            case kp::Dispatch:
                task.polling = block == signal_block;
                task.name = prefix + (task.polling ? "EP dispatch publish and wait" : "Shared gate+up");
                task.barrier = "grid+peer";
                break;
            case kp::Receive:
                task.peer = block < local;
                if (layout && block >= slots) task.name = prefix + "Shared gate+up shard";
                else if (layout && block >= local) {
                    // The FFN reuses the attention projection's exact peer job mapping.
                    const auto* qkv = launch.marks.data() + (block - local) * launch.width() +
                                      1 + 2 * (stage - kp::Receive + kp::Qkv);
                    if (owner && block < local + kp::Steps * 4) task.name = prefix + "FFN mHC squares";
                    else if (!owner && qkv[0] != qkv[1]) task.name = prefix + "FFN mHC partials";
                    else task.name = prefix + "Clear unused expert counts";
                } else if (!task.peer) task.name = prefix + "Clear unused expert counts";
                else if (layout || block >= launch.rows) task.name = prefix + "EP receive";
                break;
            case kp::WorkList:
                if (layout && block == signal_block) {
                    task.name = prefix + "Shared activation ready";
                    task.peer = true;
                } else if (layout || !owner) task.name = prefix + "Expert work list";
                else if (block) task.name = prefix + "Shared down";
                break;
            case kp::GateUp:
                if (layout) {
                    task.peer = block >= blocks - kp::Steps;
                    task.name = prefix + (task.peer ? (owner ? "Shared activation wait and INT8" :
                                                              "Shared activation wait and copy") : "Routed gate+up");
                }
                break;
            case kp::Activation:
                if (layout)
                    task.name = prefix + (block >= kp::Steps * top_k ? "Shared down shard" : "Routed activation INT8");
                break;
            case kp::Publish:
                task.polling = true;
                task.barrier = "grid+peer";
                break;
            }
        } else if (multi && stage >= kp::Head && stage < kp::Markov) {
            task.peer = stage == kp::Multicast;
        } else if (stage == kp::Multicast || stage == kp::Ready) {
            task.peer = true;
            task.polling = stage == kp::Ready && !owner;
            if (task.polling) task.name = "Wait for head input";
        } else if (stage >= kp::Markov && (stage - kp::Markov) % kp::SampleCount == kp::Vote) {
            task.peer = true;
            task.polling = block == ranks;
            task.barrier = "grid+peer";
        }
        if (layout && task.polling) task.barrier = "grid+peer";
        task.show_poll = task.polling;
        return task;
    }, [](int stage) {
        if (stage < kp::PrepareCount || stage >= kp::Head) return step_tail;
        return (stage - kp::PrepareCount) / kp::LayerCount;
    }};
}

template<class Layout>
Schedule make_schedule(const Launch& launch, Layout layout) {
    const auto& kernel = kernels().at(launch.kernel);
    return {kernel.title, kernel.category, layout.names,
            [layout = std::move(layout)](int stage, int block) {
                return layout.task(static_cast<typename Layout::S>(stage), block);
            }};
}
} // namespace

Schedule schedule(const Record& record, const Launch& launch) {
    if (launch.kernel == k1) return make_schedule(launch, K1Schedule(record, launch));
    if (launch.kernel == k1_peer) return make_schedule(launch, PeerSchedule(launch));
    if (launch.kernel == k2) return make_schedule(launch, K2Schedule(record, launch));
    if (launch.kernel == k3) return k3_schedule(launch);
    throw std::invalid_argument("Unknown DeepSeek kernel: " + launch.kernel);
}
} // namespace deepseek
