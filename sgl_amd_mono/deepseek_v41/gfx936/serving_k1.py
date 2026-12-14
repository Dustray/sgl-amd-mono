# SPDX-License-Identifier: Apache-2.0
"""K1's channel-INT8 projections at the native V4.1 pre-attention boundary."""

import os
from dataclasses import replace
from pathlib import Path

import torch

from .attention_front import AttentionFrontWeights, SwaCache
from .moe import Projection


class UnsupportedK1(ValueError):
    pass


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
        raise UnsupportedK1(f"unsupported INT8 layout for {linear.__class__.__name__}, {n}x{k}")
    return Projection(weight, scale.view(-1))


def _attention_weights(layer):
    cached = getattr(layer, "_mono_gfx936_weights", None)
    if cached is None:
        combined = _projection(layer.wqkv_a, 1792, 5120)
        wqa = Projection(combined.weight[:1280], combined.scale[:1280])
        wkv = Projection(combined.weight[1280:], combined.scale[1280:])
        wqb = _projection(layer.wq_b, 32768, 1280)
        cached = AttentionFrontWeights(wqa, wkv, wqb, layer.q_norm.weight, layer.kv_norm.weight)
        layer._mono_gfx936_weights = cached
    return cached


def _compare(actual, reference):
    difference = (actual.float() - reference.float()).norm()
    return difference / reference.float().norm().clamp_min(1e-12)


def _swa_cache(layer, x, positions, forward_batch, backend, q_out):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    if x.shape[0] != 6 or positions.shape != (6,) or not positions.is_contiguous():
        return None
    if q_out is not None and (q_out.shape != (6, 64, 512) or not q_out.is_contiguous()):
        return None
    pool = get_token_to_kv_pool()
    if pool.get_swa_key_layout() is not KVLayout.V4 or pool.uniform_fp8 or pool.is_bf16_attention_kv_cache:
        return None
    slots = backend.get_swa_out_cache_loc(forward_batch)
    buffer = pool.get_swa_raw_buffer(layer.layer_id)
    frequencies = torch.view_as_real(layer.freqs_cis).flatten(-2)
    raw_page_bytes = (pool.swa_page_size * 584 + 575) // 576 * 576
    if (
        slots.shape != (6,) or slots.dtype != torch.int32 or not slots.is_contiguous()
        or frequencies.dtype != torch.float32 or not frequencies.is_contiguous()
        or buffer.dtype != torch.uint8 or buffer.ndim != 2 or buffer.shape[1] != raw_page_bytes
        or not buffer.is_contiguous() or not 0 < pool.swa_page_size <= 256
    ):
        return None
    return SwaCache(positions, frequencies, buffer, slots, pool.swa_page_size)


def _prepare(
    original, self, x, positions, forward_batch, attn_backend, q_out=None,
    x_quant=None, q_rope_out=None, k_nope_out=None, k_rope_out=None,
    overlap_layer_split_prefetch=False, *, shadow, capture,
):
    from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla, fused_rope_inplace
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton
    from sglang.srt.environ import envs
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput

    if (
        not self.is_dsv41 or self.n_local_heads != 64 or self.q_head_norm
        or not self.fuse_wqa_wkv or self.use_fused_qk_norm_rope or self.eps != 1e-20
        or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[1:] != (5120,)
        or overlap_layer_split_prefetch or is_unified_kv_triton()
        or envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get()
        or (x_quant is not None and not isinstance(x_quant, Int8PerTokenInput))
        or any(tensor is not None for tensor in (q_rope_out, k_nope_out, k_rope_out))
        or (q_out is not None and q_out.dtype != torch.bfloat16)
        or self.compress_ratio not in (0, 1, 2)
        or (self.compress_ratio == 0 and (self.compressor is not None or self.indexer is not None))
    ):
        raise UnsupportedK1(f"unsupported native pre-attention boundary in layer {self.layer_id}")

    weights = _attention_weights(self)
    operand = None if x_quant is None else (x_quant.q, x_quant.scale)
    swa = _swa_cache(self, x, positions, forward_batch, attn_backend, q_out)
    if operand is not None and operand[0].data_ptr() % 8:
        swa = None
    fused = swa is not None
    if shadow and fused:
        # Validate the exact cache layout without changing the native request's cache.
        slots = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)
        swa = replace(swa, buffer=torch.zeros_like(swa.buffer[:1]),
                      slots=torch.where(swa.slots >= 0, slots, -1))
    timeline = capture.timeline(self.layer_id, x, operand, fused_swa=fused) if capture is not None else None
    # LightOp combines the two FP32 scales before multiplying the dot product.
    q, raw, latent = weights(
        x, timeline=timeline, raw_qkv=True, quantized=operand, ties_to_even=True, scale_product_first=True,
        lightop_rms_quant=True, swa=swa, q_output=q_out if fused and not shadow else None,
    )
    if shadow:
        native_input = x if x_quant is None else x_quant
        ref_raw, _ = self.wqkv_a(native_input)
        ref_latent, ref_quant = self._normalize_q_lora(ref_raw[:, :1280].clone())
        ref_q, _ = self.wq_b(ref_quant)
        raw_ref_q = ref_q
        if fused:
            ref_q = ref_q.view_as(q).clone()
            fused_rope_inplace(ref_q[..., -self.qk_rope_head_dim:], None, self.freqs_cis, positions=positions)
            ref_swa = torch.zeros_like(swa.buffer)
            fused_k_norm_rope_flashmla(
                ref_raw[:, 1280:], weights.kv_norm, self.eps, self.freqs_cis, positions,
                swa.slots, ref_swa, swa.page_size,
            )
            cache_errors = int((swa.buffer != ref_swa).sum())
        else:
            cache_errors = None
        errors = torch.stack((
            _compare(raw, ref_raw),
            _compare(latent, ref_latent),
            _compare(q, ref_q.view_as(q)),
        )).tolist()
        if any(errors) or cache_errors:
            from sglang.srt.runtime_context import get_parallel

            rank = get_parallel().tp_rank
            path = Path(os.environ["SGLANG_AMD_DSV41_VALIDATION_DIR"]) / f"k1-shadow-rank{rank}.pt"
            if not path.exists():
                fixture = {
                    "layer": self.layer_id, "errors": errors, "input": x.cpu(),
                    "input_quant": None if operand is None else [tensor.cpu() for tensor in operand],
                    "native_qkv": ref_raw.cpu(), "native_latent": ref_latent.cpu(), "native_q": raw_ref_q.cpu(),
                    "native_q_quant": (
                        [ref_quant.q.cpu(), ref_quant.scale.cpu()]
                        if isinstance(ref_quant, Int8PerTokenInput) else None
                    ),
                }
                if cache_errors:
                    fixture["swa"] = {
                        "page_size": swa.page_size, "slots": swa.slots.cpu(), "positions": positions.cpu(),
                        "frequencies": swa.frequencies[positions.to(torch.int64)].cpu(),
                        "native": ref_swa.cpu(), "actual": swa.buffer.cpu(),
                    }
                torch.save(fixture, path)
        result = original(
            self, x, positions, forward_batch, attn_backend, q_out,
            x_quant=x_quant, q_rope_out=q_rope_out, k_nope_out=k_nope_out, k_rope_out=k_rope_out,
            overlap_layer_split_prefetch=overlap_layer_split_prefetch,
        )
        return result, errors, fused, cache_errors

    if not fused:
        fused_rope_inplace(q[..., -self.qk_rope_head_dim:], None, self.freqs_cis, positions=positions)
        if q_out is not None:
            q_out.copy_(q)
            q = q_out
        self._compute_kv_to_cache(x, positions, forward_batch, attn_backend, qkv_a=raw)
    if self.compress_ratio in (1, 2) and (self.compressor is not None or self.indexer is not None):
        attn_backend.forward_low_ratio_sources(
            layer=self, x=x, q_lora=latent, positions=positions, forward_batch=forward_batch,
        )
    return (q, None), None, fused, None


def attention_prepare(original, self, x, *args, shadow, capture=None, **kwargs):
    from .serving import _counts

    phase = "shadow" if shadow else "candidate"
    try:
        result, errors, fused, cache_errors = _prepare(
            original, self, x, *args, shadow=shadow, capture=capture, **kwargs,
        )
    except UnsupportedK1 as error:
        _counts[f"K1.{phase}.unsupported"] = str(error)
        return original(self, x, *args, **kwargs)
    key = f"K1.{phase}.rows"
    _counts[key] = _counts.get(key, 0) + x.shape[0]
    _counts[f"K1.{phase}.layer.{self.layer_id}"] = True
    if fused:
        key = f"K1.{phase}.fused_swa"
        _counts[key] = _counts.get(key, 0) + 1
    if cache_errors is not None:
        key = "K1.shadow.swa_byte_mismatches"
        _counts[key] = _counts.get(key, 0) + cache_errors
    if errors is not None:
        for name, error in zip(("qkv", "q_latent", "q"), errors):
            key = f"K1.shadow.nrmse.{name}"
            _counts[key] = max(error, _counts.get(key, 0.0))
    return result
