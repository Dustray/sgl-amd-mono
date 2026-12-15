# SPDX-License-Identifier: Apache-2.0
"""Two-launch target layers for the DTK TP8/EP8/DP8 recipe."""

import os
from contextvars import ContextVar
from math import isfinite
from pathlib import Path

import torch


_step = ContextVar("dsv41_gfx936_step", default=None)
_exchanges = ContextVar("dsv41_gfx936_exchanges", default=None)
_counts = {}


def _check_exchange(fault):
    code = fault.item()
    if code:
        raise RuntimeError(
            f"gfx936 K2 timeout on rank {(code >> 8) - 1} waiting for rank {(code >> 5) & 7} "
            f"at stage {code & 31}"
        )


def _run_batch(original, self, *args, **kwargs):
    # Overlap can launch the next batch before the previous result is
    # consumed. Keep each check with the result that owns it.
    pending = []
    token = _exchanges.set(pending)
    try:
        result = original(self, *args, **kwargs)
        if pending:
            result._dsv41_exchanges = pending
        return result
    finally:
        _exchanges.reset(token)


def _process_batch_result(original, self, batch, result):
    for event, fault in getattr(result, "_dsv41_exchanges", ()):
        event.synchronize()
        _check_exchange(fault)
    return original(self, batch, result)


def _target_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import model_forward

        return model_forward("target", _run_target_forward, original, self, input_ids, positions,
                             forward_batch, *args, **kwargs)
    return _run_target_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs)


def _draft_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    from .serving_profile import model_forward

    return model_forward("draft", original, self, input_ids, positions, forward_batch, *args, **kwargs)


def _run_target_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    from sglang.srt.runtime_context import get_parallel, get_spec

    if forward_batch.is_extend_in_batch or forward_batch.dp_spec_prefill_coordination_applied:
        # The scheduler supplies these flags to every DP rank. During a
        # short prefill an idle peer can have global_forward_mode=None,
        # and must still join the prefill rank's native DeepEP calls.
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)

    mode = forward_batch.forward_mode
    if mode.is_idle() and forward_batch.global_forward_mode is not None:
        mode = forward_batch.global_forward_mode
    if self.config.model_type != "deepseek_v41" or not (
        mode.is_target_verify() or mode.is_decode_or_idle()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)

    validation = os.environ.get("SGLANG_AMD_DSV41_VALIDATION_DIR")
    policy = (Path(validation) / "mode").read_text().strip() if validation else "candidate"
    if policy == "native":
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    parallel = get_parallel()
    algorithm = get_spec().speculative_algorithm
    if (
        policy not in {"shadow", "candidate"}
        or (parallel.tp_size, parallel.moe_ep_size, parallel.attn_dp_size) != (8, 8, 8)
        or (parallel.attn_tp_size, parallel.moe_tp_size, parallel.pp_size) != (1, 1, 1)
        or algorithm not in (None, "DSPARK")
    ):
        raise RuntimeError(f"Unsupported DeepSeek V4.1 validation policy/topology: {policy}")
    phase = "target_verify" if mode.is_target_verify() else "decode"
    if forward_batch.forward_mode.is_idle():
        phase = "idle_verify" if algorithm == "DSPARK" else "idle"
    capture = None
    if policy == "candidate" and os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import begin_step

        capture = begin_step(parallel.tp_rank, forward_batch)
    token = _step.set((policy, phase, capture))
    try:
        result = original(self, input_ids, positions, forward_batch, *args, **kwargs)
        if capture is not None:
            capture.finish()
        return result
    finally:
        _step.reset(token)


def _count(key, amount=1):
    _counts[key] = _counts.get(key, 0) + amount


def _compare(key, value, reference):
    dtype = torch.int32 if value.dtype == torch.float32 else torch.int16
    bits = (value.view(dtype) != reference.view(dtype)).sum()
    a, b = value.float(), reference.float()
    error = float((a - b).norm() / b.norm().clamp_min(1e-12))
    _count(f"{key}.bit_mismatches", int(bits))
    name = f"{key}.nrmse"
    previous = _counts.get(name, 0.0)
    _counts[name] = max(previous, error) if previous is not None and isfinite(error) else None


def _internal_state(original, self, recv_req):
    from sglang.srt.runtime_context import get_parallel

    result = original(self, recv_req)
    result.internal_state["amd_deepseek_v41_gfx936"] = dict(_counts, rank=get_parallel().tp_rank)
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import PROFILE_STATE, profile_status

        result.internal_state[PROFILE_STATE] = profile_status()
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from .serving_full_k2 import precompile, run_layers
    from . import rank_cache

    if os.environ.get(rank_cache.CACHE_ENV):
        rank_cache.register()

    target = "sglang.srt.models.deepseek_v4"
    HookRegistry.register(f"{target}.DeepseekV4ForCausalLM.forward", _target_forward, HookType.AROUND)
    HookRegistry.register(f"{target}.DeepseekV4Model._forward_layers_hc_pre_from_prev", run_layers, HookType.AROUND)
    HookRegistry.register(f"{target}.DeepseekV4ForCausalLM.precompile_kernels_after_loading",
                          precompile, HookType.AROUND)
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        HookRegistry.register(
            "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.forward",
            _draft_forward, HookType.AROUND,
        )
    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    HookRegistry.register(f"{scheduler}.run_batch", _run_batch, HookType.AROUND)
    HookRegistry.register(f"{scheduler}.process_batch_result", _process_batch_result, HookType.AROUND)
    HookRegistry.register(f"{scheduler}.get_internal_state", _internal_state, HookType.AROUND)
