# SPDX-License-Identifier: Apache-2.0
"""Fuse output projection and shared expert work at the native K2 boundaries."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch

from .dense import output_projection, shared_expert
from .moe import Projection
from .serving_k1 import UnsupportedK1, _projection


_attention = ContextVar("dsv41_gfx936_attention_output", default=None)
_moe = ContextVar("dsv41_gfx936_moe", default=None)


@dataclass
class _Attention:
    layer: object
    positions: torch.Tensor
    down: Projection
    mode: str
    phase: str
    capture: object
    rope: tuple | None = None
    result: tuple | None = None


@dataclass
class SharedWork:
    x: torch.Tensor
    weights: tuple[Projection, Projection]
    quantized: tuple
    out: torch.Tensor
    reference: torch.Tensor | None
    stream: torch.cuda.Stream
    key: str
    phase: str
    layer: int

    def finish(self, *, joint):
        if joint:
            _count(f"{self.key}.{self.phase}")
            _count(f"{self.key}.layer.{self.layer}")
        else:
            _count(f"{self.key}.unsupported")
            self.out.copy_(shared_expert(self.x, *self.weights, quantized=self.quantized))
        if self.reference is not None:
            _compare(self.key, self.out, self.reference)


@dataclass
class _Moe:
    layer: object
    pending: SharedWork | None = None


def moe_forward(original, layer, *args, **kwargs):
    if layer._fuse_shared_experts_inside_sbo:
        from sglang.srt.batch_overlap.single_batch_overlap import SboFlags

        if SboFlags.enable_combine_shared_two_stream_overlap():
            return original(layer, *args, **kwargs)
    scope = _Moe(layer)
    token = _moe.set(scope)
    try:
        result = original(layer, *args, **kwargs)
        if scope.pending is not None:
            raise RuntimeError("Deferred shared expert did not reach the masked DeepEP compute hook")
        return result
    finally:
        _moe.reset(token)


def take_shared(experts):
    scope = _moe.get()
    if scope is None or scope.layer.experts is not experts:
        return None
    work = scope.pending
    scope.pending = None
    if work is not None:
        stream = torch.cuda.current_stream(work.out.device)
        if stream != work.stream:
            stream.wait_stream(work.stream)
            work.out.record_stream(stream)
    return work


def _count(key, amount=1):
    from .serving import _counts

    _counts[key] = _counts.get(key, 0) + amount


def _compare(key, value, reference):
    from .serving import _counts

    bits = (value.view(torch.int16) != reference.view(torch.int16)).sum()
    a, b = value.float(), reference.float()
    error = (a - b).norm() / b.norm().clamp_min(1e-12)
    _count(f"{key}.bit_mismatches", int(bits))
    name = f"{key}.nrmse"
    _counts[name] = max(_counts.get(name, 0.0), float(error))


def _bf16_rows(x, tail):
    return (isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16 and x.shape[1:] == tail
            and 0 < x.shape[0] <= 6 and x.stride(-1) == 1)


def _down_projection(layer, n, k):
    if layer.bias is not None or layer.use_decode_attn_tp or layer.use_dp_attention_reduce:
        raise UnsupportedK1("dense down requires a bias-free local output")
    return _projection(layer, n, k)


def attention_forward(original, layer, x, positions, forward_batch, *args, step, **kwargs):
    mode = step[3][0]
    if mode not in {"project", "project-shadow", "back", "back-shadow"}:
        raise ValueError(f"Unknown gfx936 output mode {mode!r}")
    if (
        not layer.is_dsv41 or layer.attn_tp_size != 1 or layer.n_local_groups != 8
        or layer.head_dim != 512 or layer.qk_rope_head_dim != 64 or layer.o_lora_rank != 1024
        or not _bf16_rows(x, (5120,))
    ):
        _count(f"K2.output.{mode}.unsupported")
        return original(layer, x, positions, forward_batch, *args, **kwargs)

    cached = getattr(layer, "_mono_gfx936_wo_b", None)
    if cached is None:
        try:
            cached = _down_projection(layer.wo_b, 5120, 8192)
        except UnsupportedK1:
            _count(f"K2.output.{mode}.unsupported")
            return original(layer, x, positions, forward_batch, *args, **kwargs)
        layer._mono_gfx936_wo_b = cached
    state = _Attention(layer, positions, cached, mode, step[1], step[2])
    token = _attention.set(state)
    try:
        result = original(layer, x, positions, forward_batch, *args, **kwargs)
        if state.rope is not None:
            raise RuntimeError("gfx936 inverse RoPE was deferred without reaching WO_A")
        return result
    finally:
        _attention.reset(token)


def attention_rope(original, q, k, freqs_cis, positions, inverse=False):
    state = _attention.get()
    if (
        state is not None and state.mode.startswith("back") and state.rope is None
        and inverse and k is None and freqs_cis is state.layer.freqs_cis and positions is state.positions
        and positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
        and q is not None and _bf16_rows(q, (64, 64)) and q.shape[0] > 1 and q.stride() == (32768, 512, 1)
        and not any((state.layer.use_fused_wo_a, state.layer.wo_a_fp8, state.layer.wo_a_int8,
                     state.layer.wo_a_channelwise_fp8, state.layer.use_npu_arch35_mxfp8_wo_a))
    ):
        state.rope = (original, q, freqs_cis, positions)
        return None
    return original(q, k, freqs_cis, positions, inverse=inverse)


def attention_wo_a(original, o, wo_a, *args, **kwargs):
    state = _attention.get()
    if state is None or not state.mode.startswith("back"):
        return original(o, wo_a, *args, **kwargs)

    deferred = state.rope
    state.rope = None
    supported = (
        _bf16_rows(o, (8, 4096)) and o.shape[0] > 1 and o.is_contiguous()
        and wo_a.dtype == torch.bfloat16 and wo_a.shape == (8, 1024, 4096) and wo_a.is_contiguous()
        and not any(kwargs.get(flag) for flag in ("fuse_mxfp8_quant", "fp8_grid", "emit_fp8"))
        and (deferred is None or deferred[1].data_ptr() == o.data_ptr() + 448 * o.element_size())
    )
    if not supported:
        if deferred is not None:
            rope, q, frequencies, positions = deferred
            rope(q, None, frequencies, positions, inverse=True)
        return original(o, wo_a, *args, **kwargs)

    positions = frequencies = None
    if deferred is not None:
        positions = deferred[3]
        frequencies = torch.view_as_real(deferred[2]).flatten(-2)
    timeline = _timeline(state.capture, "output", state.layer.layer_id, o,
                         rope=deferred is not None, wo_a=True)
    out, latent = output_projection(o, state.down, weight_a=wo_a, positions=positions,
                                    frequencies=frequencies, timeline=timeline)
    if deferred is not None:
        _count(f"K2.output.{state.mode}.rope")
    if state.mode == "back-shadow":
        if deferred is not None:
            rope, q, frequencies, positions = deferred
            rope(q, None, frequencies, positions, inverse=True)
        native = original(o, wo_a, *args, **kwargs)
        _compare("K2.output.back-shadow.wo_a", latent, native)
        state.result = (out, native)
        return native
    state.result = (out, latent)
    return latent


def attention_wo_b(original, layer, o, defer_all_reduce):
    state = _attention.get()
    if state is None or state.layer is not layer:
        return original(layer, o, defer_all_reduce)
    key = f"K2.output.{state.mode}"
    if state.result is not None and state.result[1] is o:
        candidate = state.result[0]
    elif _bf16_rows(o, (8, 1024)) and (state.mode.startswith("project") or o.shape[0] == 1):
        # The DTK one-row WO_A may select a different reduction kernel.
        timeline = _timeline(state.capture, "output", layer.layer_id, o, rope=False, wo_a=False)
        candidate, _ = output_projection(o, state.down, timeline=timeline)
    else:
        _count(f"{key}.unsupported")
        return original(layer, o, defer_all_reduce)
    _count(f"{key}.{state.phase}")
    _count(f"{key}.layer.{layer.layer_id}")
    if state.mode.endswith("-shadow"):
        native = original(layer, o, defer_all_reduce)
        _compare(key, candidate, native)
        return native
    return candidate


def _timeline(capture, name, layer, x, **options):
    return None if capture is None else capture.dense_timeline(name, layer, x, options)


def shared_experts(original, layer, x, gemm_output_zero_allocator=None, pre_quant_input=None, *, step):
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput

    mode = step[3][1]
    if mode not in {"shadow", "candidate", "joint", "joint-shadow"}:
        raise ValueError(f"Unknown gfx936 shared expert mode {mode!r}")
    key = f"K2.shared.{mode}"
    shared = getattr(layer, "shared_experts", None)
    try:
        if (
            not _bf16_rows(x, (5120,)) or not x.is_contiguous() or layer.num_fused_shared_experts
            or shared is None or shared.swiglu_limit != 10.0
            or not shared.down_proj.supports_fused_silu_mul_quant_input()
        ):
            raise UnsupportedK1("unsupported shared expert geometry")
        weights = getattr(shared, "_mono_gfx936_dense_weights", None)
        if weights is None:
            weights = (_projection(shared.gate_up_proj, 4608, 5120),
                       _down_projection(shared.down_proj, 5120, 2304))
            shared._mono_gfx936_dense_weights = weights
        prequant = pre_quant_input if pre_quant_input is not None else getattr(x, "_hip_mxfp8_operand", None)
        if isinstance(prequant, Int8PerTokenInput):
            quantized = (prequant.q, prequant.scale)
        elif prequant is not None:
            raise UnsupportedK1("unsupported shared expert prequantized input")
        else:
            quantized = layer._shared_expert_input_quant_args
        if quantized is None:
            quantized = (None, None)
        else:
            q, scale = quantized
            if (q.shape != x.shape or q.dtype != torch.int8 or q.data_ptr() % 8 or not q.is_contiguous()
                    or scale.dtype != torch.float32 or scale.numel() != x.shape[0] or not scale.is_contiguous()):
                raise UnsupportedK1("unsupported shared expert INT8 input")
            quantized = (q, scale.view(-1))
    except UnsupportedK1:
        _count(f"{key}.unsupported")
        return original(layer, x, gemm_output_zero_allocator, pre_quant_input)

    if mode.startswith("joint"):
        scope = _moe.get()
        if scope is None or scope.layer is not layer or scope.pending is not None:
            _count(f"{key}.unsupported")
            return original(layer, x, gemm_output_zero_allocator, pre_quant_input)
        reference = original(layer, x, gemm_output_zero_allocator, pre_quant_input) if mode == "joint-shadow" else None
        out = torch.empty_like(x)
        scope.pending = SharedWork(x, weights, quantized, out, reference, torch.cuda.current_stream(x.device),
                                   key, step[1], layer.layer_id)
        return out if reference is None else reference

    timeline = _timeline(step[2], "shared", layer.layer_id, x, prequantized=quantized[0] is not None)
    candidate = shared_expert(x, *weights, quantized=quantized, timeline=timeline)
    _count(f"{key}.{step[1]}")
    _count(f"{key}.layer.{layer.layer_id}")
    if mode == "shadow":
        native = original(layer, x, gemm_output_zero_allocator, pre_quant_input)
        _compare(key, candidate, native)
        return native
    return candidate
