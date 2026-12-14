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

    if os.environ.get("SGLANG_AMD_DSV41_FULL_K2") and (
        forward_batch.is_extend_in_batch or forward_batch.dp_spec_prefill_coordination_applied
    ):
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
    dense = None
    if os.environ.get("SGLANG_AMD_DSV41_DENSE_VALIDATION"):
        directory = Path(os.environ["SGLANG_AMD_DSV41_VALIDATION_DIR"])
        dense = tuple((directory / f"{name}-mode").read_text().strip()
                      for name in ("output", "shared"))
    token = _step.set((policy, phase, capture, dense))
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


def _expert_compute(original, self, dispatch_output):
    step = _step.get()
    if step is None:
        return original(self, dispatch_output)
    from .serving_k2 import expert_compute

    return expert_compute(original, self, dispatch_output, step[1], capture=step[2])


def _attention_forward(original, self, x, positions, forward_batch, *args, **kwargs):
    step = _step.get()
    if step is None or step[3][0] == "native" or not x.shape[0]:
        return original(self, x, positions, forward_batch, *args, **kwargs)
    from .serving_dense import attention_forward

    return attention_forward(original, self, x, positions, forward_batch, *args, step=step, **kwargs)


def _attention_rope(original, *args, **kwargs):
    step = _step.get()
    if step is None or step[3][0] == "native":
        return original(*args, **kwargs)
    from .serving_dense import attention_rope

    return attention_rope(original, *args, **kwargs)


def _attention_wo_a(original, *args, **kwargs):
    step = _step.get()
    if step is None or step[3][0] == "native":
        return original(*args, **kwargs)
    from .serving_dense import attention_wo_a

    return attention_wo_a(original, *args, **kwargs)


def _attention_wo_b(original, self, o, defer_all_reduce=False):
    step = _step.get()
    if step is None or step[3][0] == "native":
        return original(self, o, defer_all_reduce)
    from .serving_dense import attention_wo_b

    return attention_wo_b(original, self, o, defer_all_reduce)


def _shared_experts(original, self, x, *args, **kwargs):
    step = _step.get()
    if step is None or step[3][1] == "native" or not x.shape[0]:
        return original(self, x, *args, **kwargs)
    from .serving_dense import shared_experts

    return shared_experts(original, self, x, *args, step=step, **kwargs)


def _moe_forward(original, self, *args, **kwargs):
    step = _step.get()
    if step is None or not step[3][1].startswith("joint"):
        return original(self, *args, **kwargs)
    from .serving_dense import moe_forward

    return moe_forward(original, self, *args, **kwargs)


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
    if os.environ.get("SGLANG_AMD_DSV41_FULL_K2"):
        from .serving_full_k2 import precompile, run_layer

        HookRegistry.register(f"{target}.DeepseekV4ForCausalLM.precompile_kernels_after_loading",
                              precompile, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.models.deepseek_common.amd.deepseek_v4_hip.forward_layer_fused_boundary",
            run_layer, HookType.AROUND,
        )
    if os.environ.get("SGLANG_AMD_DSV41_DENSE_VALIDATION"):
        for name, hook in (
            ("MQALayer.forward", _attention_forward),
            ("MQALayer._project_wo_b", _attention_wo_b),
            ("fused_rope_inplace", _attention_rope),
            ("_apply_wo_a_bf16_matmul", _attention_wo_a),
        ):
            HookRegistry.register(f"{target}.{name}", hook, HookType.AROUND)
        moe = "sglang.srt.models.deepseek_v2.DeepseekV2MoE"
        HookRegistry.register(f"{moe}._forward_shared_experts", _shared_experts, HookType.AROUND)
        HookRegistry.register(f"{moe}.forward_deepep", _moe_forward, HookType.AROUND)
    if os.environ.get("SGLANG_AMD_DSV41_K2_VALIDATION"):
        HookRegistry.register(
            "sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.forward_groupgemm_w4a8_marlin_masked",
            _expert_compute, HookType.AROUND,
        )
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        HookRegistry.register(
            "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.forward",
            _draft_forward, HookType.AROUND,
        )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_internal_state", _internal_state, HookType.AROUND,
    )
