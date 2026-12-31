# SPDX-License-Identifier: Apache-2.0
"""Target K1 for ordinary decode and six-row DSpark verification."""

import torch

from .. import CANDIDATES
from .k1 import ops
from .serving import _compare, _count


def _projection(linear, n, k):
    weight, scale = linear.weight, getattr(linear, "weight_scale", None)
    # DTK W8A8 strategy 1 exposes a transpose view of row-major weights.
    strategy = getattr(getattr(linear, "scheme", None), "w8a8_strategy", None)
    if strategy == 1:
        weight = weight.t()
    if (
        strategy not in (1, 3) or weight.dtype != torch.int8
        or weight.shape != (n, k) or not weight.is_contiguous()
        or scale is None or scale.dtype != torch.float32 or scale.numel() != n
        or not scale.is_contiguous()
    ):
        raise ValueError(f"unsupported INT8 layout for {linear.__class__.__name__}, {n}x{k}")
    return weight, scale.view(-1)


def _index_weights(attn):
    # Non-source layers reuse both the compressed KV and the last top-k
    # selection for their ratio. Only the source layers own projections.
    if not attn.compress_ratio or attn.indexer is None:
        return ()
    indexer, compressor = attn.indexer, attn.compressor
    q = _projection(indexer.wq_b, 4096, 1280)
    weights = (*q, indexer.weights_proj.weight)
    if compressor is not None:
        wkv = compressor.wkv if attn.compress_ratio == 1 else compressor.wkv_gate
        weights += (wkv.weight, compressor.norm.weight, indexer.wk.weight, indexer.k_norm.weight)
    return weights


def _index_inputs(backend, attn, batch, weights, shadow):
    if not weights:
        return (), 0, ()
    ratio = attn.compress_ratio
    metadata, pool = backend.forward_metadata, backend.token_to_kv_pool
    i = attn.layer_id
    core = metadata.core_attn_metadata
    index = metadata.c1_indexer_metadata if ratio == 1 else metadata.c2_indexer_metadata
    if index.compressed_page_size != 64 or core.index_topk != 512 or core.page_size != 256:
        raise ValueError("gfx936 K1 requires 64-slot index pages, 256-slot KV pages and top-512")
    comparisons = []

    def writable(tensor, name):
        if not shadow:
            return tensor
        copy = tensor.clone()
        comparisons.append((name, copy, tensor))
        return copy

    args = (
        *weights[:3], writable(pool.get_index_k_with_scale_buffer(i), "index_k"),
        index.page_table, index.compressed_seq_lens, writable(core.sparse_page_indices(ratio), "selection"),
    )
    ring_size = 0
    if attn.compressor is not None:
        if pool.get_extra_key_bytes_per_token(i) != 584 or pool.get_extra_key_page_size(i) != 256 // ratio:
            raise ValueError("gfx936 K1 requires V4 compressed KV pages")
        slots = core.c1_out_loc if ratio == 1 else core.c2_out_loc
        args += (*weights[3:], slots, writable(pool.get_extra_key_buffer_for_write(i), "compressed_kv"))
        if ratio == 2:
            state = pool.get_attention_compress_states(i)
            ring_size = state.ring_size
            args += (batch.req_pool_indices, core.raw_out_loc, writable(state.kv_score_buffer.kv_score, "ring"))
    return args, ring_size, comparisons


def _output_views(buffers):
    # Idle peers, ordinary decode and DSpark share the same backing storage.
    full = tuple(buffers)
    return {0: tuple(t[:0] for t in full), 1: tuple(t[:1] for t in full), 6: full}


class FullK1:
    def __init__(self, model, embeddings, queries):
        self.op = ops()
        device = embeddings.device
        self.scratch = None
        # Only K2 reads these rows. Its outputs and the DSpark auxiliary buffer
        # are separate, so the next K1 can reuse all the same storage.
        buffers = (torch.empty((6, *shape), device=device, dtype=dtype) for shape, dtype in (
            ((4, 5120), torch.bfloat16), ((4,), torch.float32),
            ((4,), torch.float32), ((4, 4), torch.float32), ((5120,), torch.bfloat16),
            ((1792,), torch.bfloat16), ((1280,), torch.bfloat16),
        ))
        self.outputs = _output_views((queries, *buffers))
        self.layers = {}
        self.shards = {}
        candidates = None
        for layer in model.layers:
            attn = layer.self_attn
            if (layer.hc_mult, layer.hc_sinkhorn_iters, layer.hc_eps, layer.rms_norm_eps) != (4, 20, 1e-6, 1e-20):
                raise ValueError("Unexpected V4.1 mHC geometry")
            norm = layer._input_layernorm_weight_bf16
            if norm is None:
                norm = layer.input_layernorm.weight
            w, scale = _projection(attn.wqkv_a, 1792, 5120)
            weights = (
                norm, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
                w[:1280], scale[:1280], w[1280:], scale[1280:], *_projection(attn.wq_b, 32768, 1280),
                attn.q_norm.weight, attn.kv_norm.weight,
            )
            engram = layer.engram
            embed = ()
            if engram is not None:
                table = engram.embed
                if table.tp_size != 8 or table.dim != 256 or engram.eps != 1e-20 or engram.clamp_value != 1e-6:
                    raise ValueError("Expected per-rank FP8 Engram tables for gfx936")
                self.shards[attn.layer_id - 1] = (
                    engram.layer_hash_index, (*table._table_ptrs(), table.row_start, table.rows),
                )
                p = _projection(engram.wkv, 25600, 6144)
                embed = (embeddings, *p, engram.q_weight, engram.k_weight)
            ix = attn.indexer
            blocks = None
            if ix is not None and (ix.is_candidate_source or ix.uses_candidates):
                if (attn.compress_ratio != 1 or ix.candidate_block_size != CANDIDATES["candidate_block_size"]
                        or ix.candidate_topk_blocks != CANDIDATES["candidate_topk_blocks"]
                        or ix.is_candidate_source != (attn.compressor is not None)):
                    raise ValueError("Unsupported gfx936 index candidate layout")
                if ix.is_candidate_source:
                    candidates = torch.empty((6, ix.candidate_topk_blocks), dtype=torch.int32, device=device)
                if candidates is None:
                    raise ValueError("Missing candidate source before reindexing")
                blocks = candidates
            self.layers[attn.layer_id] = weights, embed, _index_weights(attn), blocks

    def run(self, attn, state, pending, positions, batch, backend, slots, freq, aux, step, peers, rank, counter=None,
            engram_wkv_tp8=False, qkv_tp8=False, window=(), local_query=None, batch_query=False):
        policy, phase, capture = step
        if not positions.numel() or batch.forward_mode.is_idle():
            return self.outputs[0], ()
        if self.scratch is None:
            # Ratio 1 expands each full KV page into four 64-slot index pages.
            capacity = (backend.req_to_token.shape[1] + 255) // 256 * 256
            self.scratch = torch.empty(self.op.scratch_bytes(capacity), device=positions.device, dtype=torch.uint8)
        shadow = policy == "shadow"
        i = attn.layer_id
        weights, embed, index_weights, blocks = self.layers[i]
        pool = backend.token_to_kv_pool
        cache = pool.get_swa_raw_buffer(i)
        index, ring, comparisons = _index_inputs(backend, attn, batch, index_weights, shadow)
        if blocks is not None:
            index += (blocks,)
        if shadow:
            copy = cache.clone()
            comparisons = (*comparisons, ("swa", copy, cache))
            cache = copy
        timeline = capture.timeline("k1", i, positions) if capture else None
        rows = positions.numel()
        outputs = self.outputs[rows]
        if embed and rows != 6:
            embed = (embed[0][:rows], *embed[1:])
        x, residual, post, comb = pending
        if batch_query:
            window = (None, None, None, -1, False, True)
        elif local_query is not None:
            outputs = (local_query[:rows], *outputs[1:])
            window = (None, None, None, -1, True)
        elif window:
            window = (*window, i)
        self.op.launch(
            weights, residual, state.pre, () if x is None else (x, post, comb), positions, freq, slots, cache,
            pool.get_swa_key_page_size(), embed, index, attn.compress_ratio if index else 0, ring,
            outputs, self.scratch, aux, timeline, peers if rank >= 0 else None, rank, counter, engram_wkv_tp8, qkv_tp8,
            *window,
        )
        _count(f"K1.{policy}.{phase}")
        _count(f"K1.{policy}.rows", rows)
        _count(f"K1.{policy}.layer.{i}")
        _count(f"K1.{policy}.fused_swa")
        return outputs, comparisons


def compare_front(attn, actual, comparisons, q, residual, coefficients, x, x_quant):
    from .serving import _counts

    raw, _ = attn.wqkv_a(x_quant if x_quant is not None else x)
    latent, _ = attn._normalize_q_lora(raw[:, :1280].clone())
    reference = (q, residual, *coefficients.tensors(), x, raw, latent)
    names = ("q", "residual", "pre", "post", "comb", "norm", "qkv", "q_latent")
    for name, candidate, native in zip(names, actual, reference):
        key = f"K1.full.shadow.{name}"
        _compare(key, candidate, native)
        if name in ("qkv", "q_latent", "q"):
            _counts[f"K1.shadow.nrmse.{name}"] = _counts[f"{key}.nrmse"]
    for name, candidate, native in comparisons:
        if name == "selection":
            # Native adaptive top-k can permute the same selected pages.
            _count("K1.shadow.selection_order_differences", int((candidate != native).any(dim=-1).sum()))
            candidate, native = candidate.sort().values, native.sort().values
        _count(f"K1.shadow.{name}_byte_mismatches",
               int((candidate.view(torch.uint8) != native.view(torch.uint8)).sum()))
