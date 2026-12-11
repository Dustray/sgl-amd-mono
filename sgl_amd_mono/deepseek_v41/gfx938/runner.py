# SPDX-License-Identifier: Apache-2.0
"""gfx938 tensor bindings and the K1 -> index -> K2 layer entry.

The order and the pending FFN post handoff follow deepseek_v41/spec.py's
gfx950 entry. The DP/EP weights and KV pages are bound for the local ISA.
"""

from contextvars import ContextVar
from typing import NamedTuple

import torch

from .flydsl_front import HEAD_DIM, HIDDEN, Q_RANK, QKV_ROWS
from .flydsl_k1 import INDEX_HEADS, INDEX_WIDTH, IndexWeights, K1Seam, K1Workspace
from .flydsl_k2 import ABSORBED_WIDTH, GROUPS, HEADS, AttentionMhc
from .flydsl_kv import ROPE
from .flydsl_output import GROUP_WIDTH, OUTPUT_RANK
from .flydsl_seam import STREAMS
from .k2 import FFNWeights, K2Workspace, RouterWeights


prepared_index_query = ContextVar("dsv41_gfx938_prepared_index_query", default=None)


class LayerWeights(NamedTuple):
    qkv: tuple
    query: tuple
    query_norm: torch.Tensor
    kv_norm: torch.Tensor
    output: tuple
    sink: torch.Tensor
    ffn: FFNWeights
    index: IndexWeights | None


def _tensor(tensor, shape, dtype, device):
    return (
        isinstance(tensor, torch.Tensor) and tensor.shape == shape and tensor.dtype == dtype
        and tensor.device == device and tensor.is_contiguous()
    )


def _w8a8(linear, out_dim, in_dim, device):
    from compressed_tensors.quantization import QuantizationStrategy
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )

    scheme = getattr(linear, "scheme", None)
    if (
        not isinstance(scheme, CompressedTensorsW8A8Int8)
        or scheme.is_static_input_scheme or not scheme.input_symmetric
        or scheme.strategy != QuantizationStrategy.CHANNEL or scheme.w8a8_strategy != 1
        or getattr(linear, "bias", None) is not None
    ):
        raise ValueError("expected dynamic, channel W8A8 projection")
    weight, scale = linear.weight.t(), linear.weight_scale
    if not (_tensor(weight, (out_dim, in_dim), torch.int8, device)
            and _tensor(scale, (out_dim, 1), torch.float32, device)):
        raise ValueError(f"invalid packed W8A8 projection shape {out_dim} x {in_dim}")
    return weight, scale


def _index_weights(indexer, device):
    if (
        indexer is None or indexer.n_local_heads != INDEX_HEADS or indexer.n_heads != INDEX_HEADS
        or indexer.index_head_dim != INDEX_WIDTH // INDEX_HEADS
        or not _tensor(indexer.weights_proj.weight, (INDEX_HEADS, HIDDEN), torch.bfloat16, device)
    ):
        return None
    try:
        query = _w8a8(indexer.wq_b, INDEX_WIDTH, Q_RANK, device)
    except ValueError:
        return None
    return IndexWeights(*query, indexer.weights_proj.weight, indexer.head_weight_scale)


def bind_layer(layer, device):
    attn, moe = layer.self_attn, layer.mlp
    layer._init_boundaries()
    hc, ffn_hc = layer.attn_hc, layer.ffn_hc
    shared, experts = moe.shared_experts, moe.experts
    if (
        hc is None or ffn_hc is None or not hc.cfg.pre_from_prev or hc.cfg.mult != STREAMS
        or hc.cfg.hidden != HIDDEN or layer.hc_boundary_fused or not layer.local_boundary.norm_fusable
        or attn.attn_tp_size != 1 or attn.n_local_heads != HEADS or attn.n_local_groups != GROUPS
        or attn.o_lora_rank != OUTPUT_RANK or attn.q_lora_rank != Q_RANK or attn.head_dim != HEAD_DIM
        or attn.qk_rope_head_dim != ROPE or not attn.fuse_wqa_wkv or attn.q_head_norm
        or attn.use_fused_qk_norm_rope or attn.compress_ratio not in (0, 1, 2)
        or attn.accepts_mxfp8_swizzled_input()
        or getattr(attn, "wo_a_fp8", False) or getattr(attn, "use_fused_wo_a", False)
        or getattr(attn, "use_flashinfer_mxfp8_wo_b", False) or getattr(attn, "fused_rmsnorm_fake_quant", False)
        or shared is None or moe.num_fused_shared_experts or not experts.use_hcu_w4a8_reference
        or experts.num_local_experts != 48 or experts.num_experts != 384 or experts.moe_tp_size != 1
        or getattr(experts, "w4a8_ll_padded_intermediate_size", None) != 2304
        or experts.moe_runner_config.activation != "silu" or experts.moe_runner_config.swiglu_limit != 10.0
    ):
        raise ValueError("unsupported gfx938 monokernel layer geometry")

    qkv = _w8a8(attn.wqkv_a, QKV_ROWS, HIDDEN, device)
    query = _w8a8(attn.wq_b, HEADS * HEAD_DIM, Q_RANK, device)
    wo_a = attn.wo_a.weight.view(GROUPS, OUTPUT_RANK, GROUP_WIDTH)
    wo_b = _w8a8(attn.wo_b, HIDDEN, ABSORBED_WIDTH, device)
    dense = (*_w8a8(shared.gate_up_proj, 4608, HIDDEN, device),
             *_w8a8(shared.down_proj, HIDDEN, 2304, device))
    routed = (
        getattr(experts, "w13_weight_low_latency", experts.w13_weight), experts.w13_weight_scale,
        getattr(experts, "w2_weight_low_latency", experts.w2_weight), experts.w2_weight_scale,
    )
    gate = moe.gate.weight
    hashed = moe.is_hash
    correction = moe.topk.tid2eid if hashed else moe.gate.e_score_correction_bias
    if hashed:
        if moe.topk.score_func != "sqrtsoftplus" or moe.topk.enable_waterfill or correction.shape[1] != 6:
            raise ValueError("unsupported hash router")
        correction_shape = correction.shape
    else:
        topk = moe.topk.topk_config
        if (topk.use_grouped_topk or topk.scoring_func != "sqrtsoftplus" or topk.top_k != 6
                or topk.num_fused_shared_experts):
            raise ValueError("unsupported biased router")
        correction_shape = (384,)
    tests = (
        (wo_a, (GROUPS, OUTPUT_RANK, GROUP_WIDTH), torch.bfloat16),
        (attn.attn_sink, (HEADS,), torch.float32),
        (attn.q_norm.weight, (Q_RANK,), torch.bfloat16),
        (attn.kv_norm.weight, (HEAD_DIM,), torch.bfloat16),
        (hc.norm.weight, (HIDDEN,), torch.bfloat16),
        (ffn_hc.norm.weight, (HIDDEN,), torch.bfloat16),
        (gate, (384, HIDDEN), torch.bfloat16),
        (correction, correction_shape, torch.int32 if hashed else torch.float32),
        (routed[0], (48, 4608, HIDDEN // 2), torch.int8),
        (routed[1], (48, 4608, 1), torch.float32),
        (routed[2], (48, HIDDEN, 2304 // 2), torch.int8),
        (routed[3], (48, HIDDEN, 1), torch.float32),
    )
    if not all(_tensor(tensor, shape, dtype, device) for tensor, shape, dtype in tests):
        raise ValueError("invalid gfx938 K1/K2 tensor layout")
    for mix in (hc, ffn_hc):
        if not all(_tensor(t, shape, torch.float32, device) for t, shape in (
            (mix.fn, (24, HIDDEN * STREAMS)), (mix.scale, (3,)), (mix.base, (24,)),
        )):
            raise ValueError("invalid mHC coefficients")
    scale = moe.routed_scaling_factor
    scale_topk = experts.should_fuse_routed_scaling_factor_in_topk
    router = RouterWeights(gate, correction, hashed, scale if scale_topk else 1.0, hashed or topk.renormalize)
    ffn = FFNWeights(router, routed, dense, ffn_hc.fn, ffn_hc.scale, ffn_hc.base, 1.0 if scale_topk else scale)
    return LayerWeights(
        qkv, query, attn.q_norm.weight, attn.kv_norm.weight, (wo_a, *wo_b), attn.attn_sink, ffn,
        _index_weights(attn.indexer, device),
    )


def _pages(raw, page_size):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    if raw.stride(0) != KVLayout.V4.page_bytes(page_size):
        raise ValueError("gfx938 K2 needs the V4 packed FP8 KV pages")
    width = KVLayout.V4.bytes_per_token
    return raw[:, :page_size * width].view(raw.shape[0], page_size, 1, width)


class LayerRunner:
    def __init__(self, layers, transport):
        self.weights = {}
        for layer in layers:
            try:
                self.weights[layer.layer_id] = bind_layer(layer, transport.device)
            except (AttributeError, ValueError, RuntimeError) as error:
                raise ValueError(f"layer {layer.layer_id}: {error}") from error
        self.k1 = K1Workspace(transport.device, peer_failure=transport.status)
        self.k2 = K2Workspace(transport)

    def forward(self, layer, positions, residual, prev_pre, pending, token_ids, batch, *, materialize_post=False):
        from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
        from sglang.srt.model_executor.runner_utils.capture_mode import skip_low_ratio_indexer

        L = self.weights[layer.layer_id]
        attn = layer.self_attn
        backend = get_attn_backend()
        pool = get_token_to_kv_pool()
        layer_id = layer.layer_id
        rows = positions.shape[0]
        if pool.request_window is not None or pool.uniform_fp8 or pool.is_bf16_attention_kv_cache:
            raise ValueError("gfx938 monokernel needs a direct V4 FP8 KV pool")
        raw = pool.get_swa_raw_buffer(layer_id)
        page_size = pool.get_swa_key_page_size()
        loc = backend.get_swa_out_cache_loc(batch)
        if loc.shape != (rows,) or loc.dtype != torch.int32:
            raise ValueError("unexpected K1 SWA slot layout")
        materialized = residual if pending is None else torch.empty_like(residual)
        norm = layer.attn_hc.norm
        seam = K1Seam(residual, prev_pre, norm.weight, norm.variance_epsilon, pending,
                      materialized if pending is not None else None)
        ratio = attn.compress_ratio
        index = None
        if L.index is not None and not skip_low_ratio_indexer(ratio):
            metadata = backend.forward_metadata
            index_pos = getattr(metadata, "low_ratio_pos_i64", None)
            if (getattr(metadata, "low_ratio_req_indices", None) is None
                    or index_pos is None or index_pos.shape != positions.shape):
                index_pos = positions
            if index_pos.dtype in (torch.int32, torch.int64) and index_pos.is_contiguous():
                index = (L.index, index_pos)
        x = residual.new_empty((rows, HIDDEN))
        q_lora, q, *queries = self.k1.forward(
            x, *L.qkv, L.query_norm, *L.query, L.kv_norm, None, attn.freqs_cis,
            positions, loc, raw, page_size, attn.q_norm.variance_epsilon, attn.eps, seam=seam, index=index,
        )

        # Index/cache sources use the normalized K1 input and Q LoRA. The
        # selected pages are then inputs to the complete K2 launch.
        if ratio and (attn.compressor is not None or attn.indexer is not None):
            token = prepared_index_query.set(queries[0] if queries else None)
            try:
                backend.forward_low_ratio_sources(layer=attn, x=x, q_lora=q_lora, positions=positions, forward_batch=batch)
            finally:
                prepared_index_query.reset(token)
        meta = backend.forward_metadata.core_attn_metadata
        extra, ids, lengths = None, None, None
        if ratio:
            extra = _pages(pool.get_extra_key_buffer(layer_id), pool.get_extra_key_page_size(layer_id))
            ids, lengths = meta.sparse_page_indices(ratio)[:rows], meta.sparse_topk_lengths(ratio)[:rows]
        hc = layer.attn_hc
        ffn_norm = layer.ffn_hc.norm
        mhc = AttentionMhc(materialized, hc.fn, hc.scale, hc.base, ffn_norm.weight,
                           hc.cfg.rms_eps, hc.cfg.eps, ffn_norm.variance_epsilon, hc.cfg.sinkhorn_iters)
        return self.k2.forward(
            q, _pages(raw, page_size), meta.swa_page_indices[:rows], meta.swa_topk_lengths[:rows],
            L.sink, backend.softmax_scale, *L.output, extra, ids, lengths,
            rope=(torch.view_as_real(attn.freqs_cis).view(-1), positions), mhc=mhc, ffn=L.ffn,
            token_ids=token_ids, valid_count=batch.moe_num_token_non_padded(), materialize_post=materialize_post,
        )

    def check(self):
        self.k1.check()
        self.k2.check()
