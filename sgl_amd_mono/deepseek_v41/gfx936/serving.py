# SPDX-License-Identifier: Apache-2.0
"""Two-launch target layers for the DTK TP8/EP8/DP8 recipe."""

import os
from contextvars import ContextVar
from math import isfinite
from pathlib import Path

import torch

from . import GRAPH_ENV
from . import serving_head


_step = ContextVar("dsv41_gfx936_step", default=None)
_dp_counts = ContextVar("dsv41_gfx936_dp_counts", default=None)
_decode_policy = ContextVar("dsv41_gfx936_decode_policy", default=None)
_exchanges = ContextVar("dsv41_gfx936_exchanges", default=None)
_capture_counts = ContextVar("dsv41_gfx936_capture_counts", default=None)
_counts = {}


def _decode_rows(batch):
    rows = batch.global_num_tokens_cpu
    counts = _dp_counts.get()
    if counts and rows and len(rows) == len(counts):
        return tuple(n if active else 0 for n, active in zip(rows, counts))
    return rows


def _check_exchange(fault):
    code = fault.item()
    if code:
        stage = code & 31
        if stage in (28, 30, 31):
            kernel = {28: "K2 Engram WKV", 30: "K1", 31: "K2"}[stage]
            raise RuntimeError(f"gfx936 {kernel} graph grid timeout on rank {(code >> 8) - 1}")
        stage_name = {17: "K1 FFN post input", 19: "K1 FFN post output",
                      22: "K1 index query", 23: "K2 wq_a/wkv input", 24: "K1 wq_a/wkv output",
                      25: "K2 shared quantized activation", 26: "K2 shared activation",
                      27: "K2 shared input", 29: "K1 Engram WKV"}.get(stage, "K2")
        raise RuntimeError(
            f"gfx936 {stage_name} timeout on rank {(code >> 8) - 1} waiting for rank {(code >> 5) & 7} "
            f"at stage {stage}"
        )


def _run_batch(original, self, batch, *args, **kwargs):
    # Overlap can launch the next batch before the previous result is
    # consumed. Keep each check with the result that owns it.
    pending = []
    # The draft KV commit runs after both model forwards, also on prefill.
    # Keep the decode policy fixed across preparation, sampling and commit.
    policy = _decode_policy.set(_policy() if batch.forward_mode.is_decode() else None)
    # DSpark can pad idle peers before constructing the ForwardBatch. Keep
    # the request mask from the scheduler for both draft and target forwards.
    rows = batch.global_num_tokens
    counts = _dp_counts.set(tuple(rows) if isinstance(rows, (list, tuple)) and 0 < rows.count(0) < 7 else None)
    token = _exchanges.set(pending)
    try:
        result = original(self, batch, *args, **kwargs)
        if pending:
            result._dsv41_exchanges = pending
        return result
    finally:
        _exchanges.reset(token)
        _dp_counts.reset(counts)
        _decode_policy.reset(policy)


def _process_batch_result(original, self, batch, result):
    for event, fault in getattr(result, "_dsv41_exchanges", ()):
        event.synchronize()
        _check_exchange(fault)
    return original(self, batch, result)


def _target_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import model_forward

        return model_forward("target", forward_batch, _run_target_forward, original, self, input_ids, positions,
                             forward_batch, *args, **kwargs)
    return _run_target_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs)


def _policy():
    current = _decode_policy.get()
    if current is not None:
        return current
    validation = os.environ.get("SGLANG_AMD_DSV41_VALIDATION_DIR")
    return (Path(validation) / "mode").read_text().strip() if validation else "candidate"


def _run_target_forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    from sglang.srt.runtime_context import get_parallel, get_spec

    if forward_batch.is_extend_in_batch or forward_batch.dp_spec_prefill_coordination_applied:
        # The scheduler supplies these flags to every DP rank. During a
        # short prefill an idle peer can have global_forward_mode=None,
        # and must still join the prefill rank's expert exchanges.
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)

    mode = forward_batch.forward_mode
    if mode.is_idle() and forward_batch.global_forward_mode is not None:
        mode = forward_batch.global_forward_mode
    if self.config.model_type != "deepseek_v41" or not (
        mode.is_target_verify() or mode.is_decode_or_idle()
    ):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)

    policy = _policy()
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

        capture = begin_step(forward_batch)
    token = _step.set((policy, phase, capture))
    try:
        if policy == "candidate" and os.environ.get(serving_head.HEAD_ENV) == "1":
            result = serving_head.forward(original, self, input_ids, positions, forward_batch,
                                          parallel, *args, **kwargs)
        else:
            result = original(self, input_ids, positions, forward_batch, *args, **kwargs)
        if capture is not None:
            capture.finish()
        return result
    finally:
        _step.reset(token)


def _count(key, amount=1):
    counts = _capture_counts.get()
    if counts is None:
        counts = _counts
    counts[key] = counts.get(key, 0) + amount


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
    state = dict(_counts, rank=get_parallel().tp_rank)
    state["graph.enabled"] = os.environ.get(GRAPH_ENV) == "1"
    if os.environ.get(serving_head.HEAD_ENV) == "1":
        state["head.enabled"] = True
    result.internal_state["amd_deepseek_v41_gfx936"] = state
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import PROFILE_STATE, profile_status

        result.internal_state[PROFILE_STATE] = profile_status()
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from .serving_full_k2 import precompile, run_layers
    from . import rank_cache, serving_decode, serving_draft

    if os.environ.get(GRAPH_ENV) == "1":
        if os.environ.get("HIP_GRAPH_ACCUMULATE_DISPATCH") != "0":
            raise ValueError("Set HIP_GRAPH_ACCUMULATE_DISPATCH=0 before HIP initialization")

    if os.environ.get(rank_cache.CACHE_ENV):
        rank_cache.register()

    if os.environ.get("SGLANG_AMD_DSV41_ALIGN_RADIX") == "1":
        cache = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache"
        HookRegistry.register(f"{cache}.checkpoint", serving_decode.checkpoint, HookType.AROUND)
        HookRegistry.register(f"{cache}.match_prefix", serving_decode.match_prefix, HookType.AROUND)

    if os.environ.get(serving_head.HEAD_ENV) == "1":
        HookRegistry.register("sglang.srt.speculative.dspark_components.dspark_verify."
                              "TargetVerifyExecutor._forward_prepared_verify", serving_head.verify_forward, HookType.AROUND)
        HookRegistry.register("sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation",
                              serving_head.worker_forward, HookType.AROUND)
        HookRegistry.register("sglang.srt.layers.logits_processor.LogitsProcessor.forward",
                              serving_head.logits_forward, HookType.AROUND)
        HookRegistry.register("sglang.srt.layers.sampler.Sampler.forward", serving_head.sample, HookType.AROUND)
        HookRegistry.register("sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
                              serving_head.destroy_group, HookType.AROUND)

    target = "sglang.srt.models.deepseek_v4"
    HookRegistry.register(f"{target}.DeepseekV4ForCausalLM.forward", _target_forward, HookType.AROUND)
    HookRegistry.register(f"{target}.DeepseekV4Model._forward_layers_hc_pre_from_prev", run_layers, HookType.AROUND)
    HookRegistry.register(f"{target}.DeepseekV4ForCausalLM.precompile_kernels_after_loading",
                          precompile, HookType.AROUND)
    draft = "sglang.srt.models.deepseek_v4_dspark"
    HookRegistry.register(f"{draft}.DeepseekV4ForCausalLMDSpark.precompile_kernels_after_loading",
                          serving_draft.precompile, HookType.AROUND)
    HookRegistry.register(f"{draft}.DeepseekV4ForCausalLMDSpark.forward", serving_draft.forward, HookType.AROUND)
    HookRegistry.register(f"{draft}.DeepseekV4ForCausalLMDSpark._write_context_hidden_kv",
                          serving_draft.commit_kv, HookType.AROUND)
    HookRegistry.register(f"{draft}.DSparkAttention.forward", serving_draft.attention, HookType.AROUND)
    HookRegistry.register(f"{draft}.DSparkV4Stage._run_ffn", serving_draft.ffn, HookType.AROUND)
    spec = "sglang.srt.speculative.dspark_components"
    HookRegistry.register(f"{spec}.dspark_draft.sample_draft_block", serving_draft.sample_draft_block, HookType.AROUND)
    HookRegistry.register(f"{spec}.dspark_verify.TargetVerifyExecutor.accept_and_finalize",
                          serving_draft.accept_and_finalize, HookType.AROUND)
    proposer = f"{spec}.dspark_draft.DraftBlockProposer"
    if os.environ.get(serving_draft.K3_ENV) == "1" and os.environ.get(serving_head.HEAD_ENV) == "1":
        HookRegistry.register(f"{spec}.dspark_worker_v2.DSparkWorkerV2._forward_decode",
                              serving_draft.decode, HookType.AROUND)
        HookRegistry.register(f"{proposer}.propose", serving_draft.propose, HookType.AROUND)
        HookRegistry.register(f"{proposer}.run_idle_participation", serving_draft.idle, HookType.AROUND)
        HookRegistry.register(f"{draft}.project_through_lm_head", serving_draft.project_draft_head, HookType.AROUND)
        HookRegistry.register(f"{spec}.dspark_verify.TargetVerifyExecutor.commit_hidden",
                              serving_draft.commit_hidden, HookType.AROUND)
    HookRegistry.register(f"{proposer}._fill_num_token_non_padded", serving_decode.draft_count, HookType.AROUND)
    HookRegistry.register(f"{proposer}._fill_dp_moe_sync_metadata", serving_decode.draft_sync, HookType.AROUND)
    batch = "sglang.srt.model_executor.forward_batch_info.ForwardBatch"
    HookRegistry.register(f"{batch}.init_mlp_sync_metadata", serving_decode.target_sync, HookType.AROUND)
    HookRegistry.register(f"{batch}.prepare_mlp_sync_batch", serving_decode.prepare_sync, HookType.AROUND)
    HookRegistry.register(f"{batch}.set_local_num_token_non_padded", serving_decode.set_local_count, HookType.AROUND)
    HookRegistry.register(f"{batch}.prepare_hcu_moe_valid_token_mask", serving_decode.prepare_mask, HookType.AROUND)
    HookRegistry.register("sglang.srt.managers.schedule_batch.alloc_for_decode",
                          serving_decode.alloc_for_decode, HookType.AROUND)
    HookRegistry.register("sglang.srt.managers.scheduler_components.dp_attn.all_gather_single",
                          serving_decode.gather_schedule, HookType.AROUND)
    HookRegistry.register(f"{spec}.dspark_worker_v2.alloc_verify_window",
                          serving_decode.alloc_verify_window, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.engram.EngramHasher.commit_after_verify",
                          serving_decode.commit_after_verify, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend.init_forward_metadata",
                          serving_decode.init_metadata, HookType.AROUND)
    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    HookRegistry.register(f"{scheduler}.run_batch", _run_batch, HookType.AROUND)
    HookRegistry.register(f"{scheduler}.process_batch_result", _process_batch_result, HookType.AROUND)
    HookRegistry.register(f"{scheduler}.get_internal_state", _internal_state, HookType.AROUND)
