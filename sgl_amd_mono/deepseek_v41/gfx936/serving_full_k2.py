# SPDX-License-Identifier: Apache-2.0
"""Target K2 at the native mHC boundary in DTK's TP8/EP8/DP8 serving path."""

from math import prod

import torch

from sgl_amd_mono.common.peer import PeerBuffer

from .k2 import ops
from .serving_dense import _compare, _count, _down_projection
from .serving_k1 import _projection


class FullK2:
    def __init__(self, model, parallel):
        self.device = model.embed_tokens.weight.device
        self.rank = parallel.tp_rank
        self.op = ops()
        mailbox_bytes, scratch_bytes, khz = self.op.sizes()
        self.shadow_offsets = self.op.shadow_offsets()
        self.timeout = 10_000 * khz
        self.mailbox = PeerBuffer(mailbox_bytes, parallel.tp_group.cpu_group, self.rank, 8, self.device)
        self.scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=self.device)
        self.layers = {}
        for layer in model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            layout = (attn.attn_tp_size, attn.n_local_heads, attn.n_local_groups, attn.o_lora_rank)
            if layout != (1, 64, 8, 1024) or mlp.num_fused_shared_experts:
                raise ValueError(f"Unsupported gfx936 full K2 geometry in layer {attn.layer_id}")
            wo_b = _down_projection(attn.wo_b, 5120, 8192)
            shared = mlp.shared_experts
            up = _projection(shared.gate_up_proj, 4608, 5120)
            down = _down_projection(shared.down_proj, 5120, 2304)
            experts = mlp.experts
            if not experts.use_hcu_w4a8_reference or experts.w4a8_ll_padded_intermediate_size != 2304:
                raise ValueError("gfx936 full K2 requires the HIPC W4A8 EP weight layout")
            norm_weight = layer._post_attention_layernorm_weight_bf16
            if norm_weight is None:
                norm_weight = layer.post_attention_layernorm.weight
            weights = (
                attn.wo_a.weight.view(8, 1024, 4096), wo_b.weight, wo_b.scale,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, norm_weight,
                mlp.gate.weight, getattr(experts, "w13_weight_low_latency", experts.w13_weight),
                experts.w13_weight_scale, getattr(experts, "w2_weight_low_latency", experts.w2_weight),
                experts.w2_weight_scale, up.weight, up.scale, down.weight, down.scale,
            )
            freq = torch.view_as_real(attn.freqs_cis).flatten(-2)
            self.layers[attn.layer_id] = (weights, self._outputs(), freq)

    def _outputs(self):
        return tuple(torch.empty((6, *shape), dtype=dtype, device=self.device) for shape, dtype in (
            ((5120,), torch.bfloat16), ((4, 5120), torch.bfloat16), ((4,), torch.float32),
            ((4,), torch.float32), ((4, 4), torch.float32), ((4, 5120), torch.bfloat16),
        ))

    def run(self, layer, q, positions, ids, batch, backend, residual, coefficients, defer, timeline):
        attn, mlp = layer.self_attn, layer.mlp
        weights, buffers, freq = self.layers[attn.layer_id]
        swa, extra, pages = _cache_inputs(backend, attn, q.shape[0])
        pre, post, comb = coefficients.tensors()
        outputs = tuple(t[:q.shape[0]] for t in buffers)
        self.op.launch(
            q, positions, freq, attn.attn_sink, swa, extra, *pages, backend.softmax_scale,
            weights, (residual, pre, post, comb), outputs,
            None if mlp.is_hash else mlp.gate.e_score_correction_bias,
            mlp.topk.tid2eid if mlp.is_hash else None, ids, batch.moe_num_token_non_padded(),
            self.mailbox.addresses, self.mailbox.bytes, self.scratch, self.rank, self.timeout,
            mlp.routed_scaling_factor, mlp.experts.should_fuse_routed_scaling_factor_in_topk,
            layer.hc_eps, layer.rms_norm_eps, layer.post_attention_layernorm.variance_epsilon,
            layer.hc_sinkhorn_iters, not defer, timeline,
        )
        return outputs

    def shadow_intermediates(self, rows):
        shapes = ((64, 512), (5120,), (5120,), (5120,))
        return tuple(
            self.scratch.narrow(0, offset, 2 * rows * prod(shape))
            .view(torch.bfloat16).view(rows, *shape)
            for offset, shape in zip(self.shadow_offsets[:4], shapes)
        )

    def shadow_routes(self, rows):
        weight_offset, id_offset = self.shadow_offsets[4:]
        weights = self.scratch.narrow(0, weight_offset, rows * 6 * 4).view(torch.float32)
        ids = self.mailbox.bytes.narrow(0, id_offset, rows * 6 * 4).view(torch.int32)
        return ids.view(rows, 6), weights.view(rows, 6)


def _cache_inputs(backend, attn, rows):
    if rows == 0:
        return (), (), (0, 0, 0)
    meta = backend.forward_metadata.core_attn_metadata
    pool = backend.token_to_kv_pool
    if pool.get_swa_key_bytes_per_token() != 584 or pool.is_bf16_attention_kv_cache:
        raise ValueError("gfx936 full K2 requires the V4 FP8/BF16 SWA pages")
    swa = (pool.get_swa_raw_buffer(attn.layer_id), meta.swa_page_indices[:rows], meta.swa_topk_lengths[:rows])
    ratio = attn.compress_ratio
    swa_page = pool.get_swa_key_page_size()
    if not ratio:
        return swa, (), (swa_page, 0, 0)
    extra = (
        pool.get_extra_key_buffer(attn.layer_id), meta.sparse_page_indices(ratio)[:rows],
        meta.sparse_topk_lengths(ratio)[:rows],
    )
    return swa, extra, (swa_page, pool.get_extra_key_page_size(attn.layer_id),
                        pool.get_extra_key_bytes_per_token(attn.layer_id))


def precompile(original, self):
    result = original(self)
    # DTK's DSpark draft shares this precompile method. Only the target
    # owns the V4.1 decoder backbone where the full K2 hook runs.
    backbone = getattr(self, "model", None)
    if self.config.model_type != "deepseek_v41" or backbone is None:
        return result

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (parallel.tp_size, parallel.moe_ep_size, parallel.attn_dp_size,
            parallel.attn_tp_size, parallel.moe_tp_size, parallel.pp_size) != (8, 8, 8, 1, 1, 1):
        raise ValueError("gfx936 full K2 requires TP8/EP8/DP8 on one node")
    backbone._mono_full_k2 = FullK2(backbone, parallel)
    return result


def run_layer(original, model, i, state, *, positions, input_ids, forward_batch, input_ids_global,
              capture_dspark):
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
        _gfx95_dense_post_attention_norm,
        hc_boundary,
    )
    from sglang.srt.models.deepseek_v4_mhc import HcPending, HcState

    from .serving import _step

    step = _step.get()
    runner = getattr(model, "_mono_full_k2", None)
    global_rows = forward_batch.global_num_tokens_cpu
    if step is None or runner is None or not global_rows or max(global_rows) > 6:
        return original(
            model, i, state, positions=positions, input_ids=input_ids, forward_batch=forward_batch,
            input_ids_global=input_ids_global, capture_dspark=capture_dspark,
        )

    layer = model.layers[i]
    next_layer = i + 1
    defer = (next_layer < model.end_layer and model.layers[next_layer].engram is None
             and not (capture_dspark and next_layer in model.dspark_layers_to_capture))
    pending = tuple(state.streams) if isinstance(state.streams, HcPending) else (None, state.streams, None, None)
    residual, x, coefficients = hc_boundary(
        layer, *pending, state.pre, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
    )
    x, x_quant = layer._input_norm(x, allow_aiter_quant=False, coefficients=coefficients)
    attn, backend = layer.self_attn, get_attn_backend()
    if x.shape[0]:
        q, kv = attn._forward_prepare(x, positions, forward_batch, backend, x_quant=x_quant)
        if kv is not None:
            backend.store_cache(attn.layer_id, kv, forward_batch)
    else:
        q = x.view(0, 64, 512)
    timeline = None
    if step[2] is not None:
        timeline = step[2].dense_timeline("full", i, q, {})
    out, res, pre, post, comb, materialized = runner.run(
        layer, q, positions, input_ids_global, forward_batch, backend, residual, coefficients, defer, timeline,
    )
    policy, phase = step[:2]
    _count(f"K2.full.{policy}.{phase}")
    _count(f"K2.full.{policy}.layer.{i}")
    if policy == "shadow":
        actual_mla, actual_attn, actual_ffn, actual_shared = runner.shadow_intermediates(q.shape[0])
        native_mla, y = _reference_attention(attn, q, positions, forward_batch, backend)
        native_res, ffn, native_coefficients = hc_boundary(
            layer, y, residual, coefficients.post, coefficients.comb, coefficients.pre,
            layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
        )
        ffn = _gfx95_dense_post_attention_norm(layer, ffn, native_coefficients)
        native = layer._run_moe_ffn_dp_sync(
            ffn, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global,
        )
        # Replay the native experts on K2's own FFN input to separate the EP
        # payload and MoE stages from error propagated through attention/mHC.
        router_output = None

        def capture_routes(_dispatcher, _hidden_states, topk_output):
            nonlocal router_output
            router_output = topk_output

        handle = layer.mlp.experts.dispatcher.register_pre_dispatch_hook(capture_routes)
        try:
            same_input = layer._run_moe_ffn_dp_sync(
                actual_ffn, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global,
            )
        finally:
            handle.remove()
        n_pre, n_post, n_comb = native_coefficients.tensors()
        valid = forward_batch.moe_num_token_non_padded()
        rows = q.shape[0] if valid is None else max(0, min(q.shape[0], int(valid)))
        if rows > 0:
            native_shared = layer.mlp._forward_shared_experts(actual_ffn)
            if router_output is not None:
                ids, weights = runner.shadow_routes(rows)
                ids, order = ids.sort(dim=-1)
                native_ids, native_order = router_output.topk_ids[:rows].sort(dim=-1)
                _count("K2.full.shadow.route_id_mismatches", int((ids != native_ids).sum()))
                _compare("K2.full.shadow.route_weights", weights.gather(1, order),
                         router_output.topk_weights[:rows].gather(1, native_order))
            for name, actual, reference in (
                ("mla", actual_mla, native_mla), ("attention", actual_attn, y),
                ("ffn_input", actual_ffn, ffn), ("moe_same_input", out, same_input),
                ("shared_same_input", actual_shared, native_shared),
                ("moe", out, native), ("residual", res, native_res),
                ("pre", pre, n_pre), ("post", post, n_post), ("comb", comb, n_comb),
            ):
                _compare(f"K2.full.shadow.{name}", actual[:rows], reference[:rows])
        return (HcState(HcPending(native, native_res, n_post, n_comb), n_pre) if defer
                else HcState(layer.hc_post(native, native_res, n_post, n_comb), n_pre))
    pool = backend.token_to_kv_pool
    if pool.request_window is not None and not forward_batch.forward_mode.is_idle():
        pool.request_window.commit(pool._swa_local_layer_id(attn.layer_id))
    return HcState(HcPending(out, res, post, comb), pre) if defer else HcState(materialized, pre)


def _reference_attention(attn, q, positions, batch, backend):
    from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul, fused_rope_inplace

    if not q.shape[0]:
        return q, q.view(0, 5120)
    out = backend.forward(
        q, q, q, attn.attn_mqa, batch, compress_ratio=attn.compress_ratio,
        attn_sink=attn.attn_sink, save_kv_cache=False,
    )
    mla = out.clone()
    fused_rope_inplace(out[..., -64:], None, attn.freqs_cis, positions=positions, inverse=True)
    latent = _apply_wo_a_bf16_matmul(
        out.view(-1, 8, 4096), attn.wo_a.weight.view(8, 1024, 4096),
        is_decode=batch.forward_mode.is_decode(), is_target_verify=batch.forward_mode.is_target_verify(),
        is_prefill=False, fast_path=True, fuse_mxfp8_quant=False, fp8_grid=False, emit_fp8=False,
    )
    return mla, attn._project_wo_b(latent)
