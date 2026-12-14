# SPDX-License-Identifier: Apache-2.0
"""Opt-in target-step validation on the DTK TP8/EP8/DP8 DSpark recipe."""

import os
from contextvars import ContextVar
from pathlib import Path


_step = ContextVar("dsv41_gfx936_step", default=None)
_counts = {}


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

    mode = forward_batch.forward_mode
    if mode.is_idle() and forward_batch.global_forward_mode is not None:
        mode = forward_batch.global_forward_mode
    if self.config.model_type != "deepseek_v41" or not (
        mode.is_target_verify() or mode.is_decode_or_idle()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)

    policy = (Path(os.environ["SGLANG_AMD_DSV41_VALIDATION_DIR"]) / "mode").read_text().strip()
    if policy == "native":
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    parallel = get_parallel()
    if (
        policy not in {"shadow", "candidate"}
        or (parallel.tp_size, parallel.moe_ep_size, parallel.attn_dp_size) != (8, 8, 8)
        or (parallel.attn_tp_size, parallel.moe_tp_size, parallel.pp_size) != (1, 1, 1)
        or get_spec().speculative_algorithm != "DSPARK"
    ):
        raise RuntimeError(f"Unsupported DeepSeek V4.1 validation policy/topology: {policy}")
    phase = "target_verify" if mode.is_target_verify() else "decode"
    capture = None
    if policy == "candidate" and phase == "target_verify" and os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import begin_verify

        capture = begin_verify(parallel.tp_rank, forward_batch)
    token = _step.set((policy, phase, capture))
    try:
        result = original(self, input_ids, positions, forward_batch, *args, **kwargs)
        if capture is not None:
            capture.finish()
        return result
    finally:
        _step.reset(token)


def _attention_prepare(original, self, x, *args, **kwargs):
    step = _step.get()
    if step is None or not x.shape[0]:
        return original(self, x, *args, **kwargs)
    from .serving_k1 import attention_prepare

    result = attention_prepare(original, self, x, *args, shadow=step[0] == "shadow", capture=step[2], **kwargs)
    key = f"K1.{step[0]}.{step[1]}"
    _counts[key] = _counts.get(key, 0) + 1
    return result


def _internal_state(original, self, recv_req):
    result = original(self, recv_req)
    result.internal_state["amd_deepseek_v41_gfx936"] = dict(_counts)
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import PROFILE_STATE, profile_status

        result.internal_state[PROFILE_STATE] = profile_status()
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.models.deepseek_v4"
    HookRegistry.register(f"{target}.DeepseekV4ForCausalLM.forward", _target_forward, HookType.AROUND)
    HookRegistry.register(f"{target}.MQALayer._forward_prepare", _attention_prepare, HookType.AROUND)
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        HookRegistry.register(
            "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.forward",
            _draft_forward, HookType.AROUND,
        )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_internal_state", _internal_state, HookType.AROUND,
    )
