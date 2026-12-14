# SPDX-License-Identifier: Apache-2.0
"""Validate K2's EP-local FFN at the native DeepEP dispatch boundary."""

import os
from pathlib import Path

import torch

from .expert_parallel import masked_and_shared, masked_experts


def expert_compute(original, layer, dispatch, phase, *, capture=None):
    from sglang.srt.layers.moe.ep_moe.layer import _use_w4a8_masked_hipc

    from .serving import _counts

    shared = None
    if os.environ.get("SGLANG_AMD_DSV41_DENSE_VALIDATION"):
        from .serving_dense import take_shared

        shared = take_shared(layer)
    path = Path(os.environ["SGLANG_AMD_DSV41_VALIDATION_DIR"]) / "k2-mode"
    mode = path.read_text().strip() if path.is_file() else "native"
    if mode == "native":
        if shared is not None:
            shared.finish(joint=False)
        return original(layer, dispatch)
    if mode not in {"shadow", "candidate"}:
        raise ValueError(f"Unknown gfx936 K2 mode {mode!r}")
    x, scale, mask = dispatch.hidden_states, dispatch.hidden_states_scale, dispatch.masked_m
    if (
        not getattr(layer, "use_hcu_w4a8_reference", False) or not _use_w4a8_masked_hipc
        or layer.moe_runner_config.swiglu_limit != 10.0
        or getattr(layer, "w4a8_ll_padded_intermediate_size", None) != 2304
        or x.dtype != torch.int8 or x.ndim != 3 or x.shape[0] != 48 or x.shape[-1] != 5120
        or scale is None or scale.dtype != torch.float32 or mask.dtype != torch.int32
    ):
        _counts[f"K2.{mode}.unsupported"] = True
        if shared is not None:
            shared.finish(joint=False)
        return original(layer, dispatch)

    gate_up = getattr(layer, "w13_weight_low_latency", layer.w13_weight)
    down = getattr(layer, "w2_weight_low_latency", layer.w2_weight)
    key = f"K2.{mode}.{phase}"
    timeline = None
    if mode == "candidate" and capture is not None:
        timeline = capture.expert_timeline(layer.layer_id, x, shared=True) if shared is not None else (
            capture.expert_timeline(layer.layer_id, x)
        )
    payload = (x, scale, mask, gate_up, layer.w13_weight_scale, down, layer.w2_weight_scale)
    if shared is None:
        result = masked_experts(*payload, timeline=timeline)
    else:
        result = masked_and_shared(*payload, shared.x, *shared.weights, shared.out, shared.quantized,
                                   timeline=timeline)
        shared.finish(joint=True)
    _counts[key] = _counts.get(key, 0) + 1
    if mode == "candidate":
        return result
    native = original(layer, dispatch)
    active = torch.arange(x.shape[1], device=x.device)[None, :] < mask[:, None]
    actual = result[active]
    reference = native[active]
    matches = actual.view(torch.int16) == reference.view(torch.int16)
    mismatch_key = "K2.shadow.bit_mismatches"
    _counts[mismatch_key] = _counts.get(mismatch_key, 0) + int((~matches).sum())
    actual_fp32, reference_fp32 = actual.float(), reference.float()
    error = float((actual_fp32 - reference_fp32).norm() / reference_fp32.norm().clamp_min(1e-12))
    active_key = "K2.shadow.active_rows"
    _counts[active_key] = _counts.get(active_key, 0) + actual.shape[0]
    key = "K2.shadow.nrmse"
    _counts[key] = max(error, _counts.get(key, 0.0))
    return native
