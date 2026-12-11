# SPDX-License-Identifier: Apache-2.0
"""Use the gfx938 FlyDSL kernels in DeepSeek V4.1 decode."""

import logging
import os
from contextvars import ContextVar
from functools import cache
from importlib import import_module

import torch

_decode_layer = ContextVar("dsv41_flydsl_decode_layer", default=None)
_decode_experts = ContextVar("dsv41_flydsl_decode_experts", default=None)
_decode_rope = ContextVar("dsv41_flydsl_decode_rope", default=(None, None))
_k1_pending_post = ContextVar("dsv41_flydsl_k1_pending_post", default=None)
_k1_input = ContextVar("dsv41_flydsl_k1_input", default=None)
_k2_attention_output = ContextVar("dsv41_flydsl_k2_attention_output", default=None)
_k2_residual = ContextVar("dsv41_flydsl_k2_residual", default=None)
_k2_attention_mhc = ContextVar("dsv41_flydsl_k2_attention_mhc", default=None)
_decode_engram = ContextVar("dsv41_flydsl_decode_engram", default=None)
_decode_embedding = ContextVar("dsv41_flydsl_decode_embedding", default=None)
_decode_lm_head = ContextVar("dsv41_flydsl_decode_lm_head", default=None)
_decode_index_packing = ContextVar("dsv41_flydsl_decode_index_packing", default=False)
_decode_sampling = ContextVar("dsv41_flydsl_decode_sampling", default=False)
_decode_collective = ContextVar("dsv41_flydsl_decode_collective", default=None)
_decode_collective_stage = ContextVar("dsv41_flydsl_decode_collective_stage", default=None)
_decode_logit_processor = ContextVar("dsv41_flydsl_decode_logit_processor", default=None)
_decode_dp_engram = ContextVar("dsv41_flydsl_decode_dp_engram", default=None)
_decode_ep_transport = ContextVar("dsv41_flydsl_decode_ep_transport", default=None)
_verify_ep_transport = ContextVar("dsv41_flydsl_verify_ep_transport", default=None)
_verify_layer = ContextVar("dsv41_flydsl_verify_layer", default=None)
_verify_body = ContextVar("dsv41_flydsl_verify_body", default=None)
_verify_commit_model = ContextVar("dsv41_flydsl_verify_commit_model", default=None)
_registered = False
_verify_int4 = False
_logged = set()
logger = logging.getLogger(__name__)


@cache
def _on_gfx938(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx938"


def _decode_eligible(config, tensor, batch):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.attention.deepseek_v4_backend import _get_logical_forward_mode

    return (
        config.model_type == "deepseek_v41" and tensor.is_cuda and _on_gfx938(tensor.device)
        and not is_batch_invariant_mode_enabled() and _get_logical_forward_mode(batch).is_decode()
    )


def _usable_norm(norm, device):
    weight = norm.weight
    return (
        weight.dtype == torch.bfloat16 and weight.shape == (5120,) and weight.device == device
        and weight.is_contiguous() and not norm.cast_x_before_out_mul and norm.variance_size_override is None
    )


def _target_verify_transport(model, ids, batch):
    transport = getattr(model, "_dsv41_flydsl_ep_transport", None)
    if (
        transport is not None and transport.verify_width and batch.forward_mode.is_target_verify()
        and ids.ndim == 1 and ids.shape[0] in transport.capture_rows
        and batch.global_num_tokens_cpu == [ids.shape[0]] * transport.ranks
        and ids.is_cuda and _on_gfx938(ids.device)
        and torch.cuda.is_current_stream_capturing()
    ):
        return transport
    return None


def around_body(original, model, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors=None):
    from sglang.srt.models import deepseek_v4 as native

    transport = _target_verify_transport(model, input_ids, forward_batch)
    if transport is not None:
        # Preserve the target's hidden snapshots, Engram history and KV metadata.
        token = _verify_ep_transport.set(transport)
        body_token = _verify_body.set(model)
        embed_token = _decode_embedding.set(getattr(model, "embed_tokens", None) if input_embeds is None else None)
        dp_engram_token = _decode_dp_engram.set(getattr(model, "_dsv41_flydsl_dp_engram", None))
        try:
            return original(model, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors)
        finally:
            _decode_dp_engram.reset(dp_engram_token)
            _decode_embedding.reset(embed_token)
            _verify_body.reset(body_token)
            _verify_ep_transport.reset(token)

    embed = model.embed_tokens if model.pp_group.is_first_rank else None
    if (
        embed is None or model.pp_group.world_size != 1 or model.hc_mult != 4
        or not model.hc_pre_from_prev_sublayer
        or pp_proxy_tensors is not None or input_embeds is not None or input_ids.shape not in ((1,), (2,))
        or not _decode_eligible(model.config, input_ids, forward_batch)
        or not _usable_norm(model.norm, input_ids.device)
        or getattr(embed, "weight", None) is None or embed.weight.dtype != torch.bfloat16
        or getattr(embed, "output_dtype", None) not in (None, torch.bfloat16)
        or model.dspark_layers_to_capture is not None or model._can_run_tbo(forward_batch)
        or getattr(forward_batch, "pd_hidden_capture_layer_ids", None) is not None
        or native.is_cp_v2_active(forward_batch) or native.dsa_use_prefill_cp(forward_batch)
        or (native.get_parallel().attn_dp_size > 1 and native.get_moe_a2a_backend().is_none())
    ):
        return original(model, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    collective_token = _decode_collective.set(getattr(model, "_dsv41_flydsl_tp", None))
    dp_engram_token = _decode_dp_engram.set(getattr(model, "_dsv41_flydsl_dp_engram", None))
    ep_token = _decode_ep_transport.set(getattr(model, "_dsv41_flydsl_ep_transport", None))
    try:
        token = _decode_embedding.set(embed)
        try:
            hidden = _with_tp_reduction(embed, "embedding", input_ids)
        finally:
            _decode_embedding.reset(token)
        streams = flydsl_seam.broadcast(hidden)
        _mark_stage("mHC input broadcast", model.start_layer)
        for attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, attr):
                delattr(forward_batch, attr)
        input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)
        streams, pre, tail = model._forward_layers_hc_pre_from_prev(
            positions, streams, forward_batch, input_ids, input_ids_global, False, [], None,
        )
    finally:
        _decode_ep_transport.reset(ep_token)
        _decode_dp_engram.reset(dp_engram_token)
        _decode_collective.reset(collective_token)
    assert tail is None, "decode must return the full local token rows"
    hidden = flydsl_seam.combine_norm(streams, pre, model.norm.weight, model.norm.variance_epsilon)
    _mark_stage("mHC final combine and RMSNorm", model.end_layer - 1)
    return hidden, streams.flatten(1)


def around_local_embedding(original, embed, input_):
    from sglang.srt.layers import vocab_parallel_embedding as vocab

    if embed is not _decode_embedding.get() or not isinstance(embed.quant_method, vocab.UnquantizedEmbeddingMethod):
        return original(embed, input_)
    weight = embed.weight
    shard = embed.shard_indices
    if (
        not input_.is_contiguous() or input_.dtype not in (torch.int32, torch.int64)
        or weight.ndim != 2 or weight.shape[1] != 5120 or not weight.is_contiguous()
        or weight.device != input_.device or weight.dtype != torch.bfloat16 or shard.num_added_elements
        or shard.num_org_elements > weight.shape[0]
    ):
        return original(embed, input_)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    with vocab.use_symmetric_memory(vocab.get_parallel().tp_group, disabled=not vocab.is_allocation_symmetric()):
        result = flydsl_seam.embed(input_, weight, shard.org_vocab_start_index, shard.org_vocab_end_index)
    transport = _verify_ep_transport.get()
    prefix = _verify_stage_prefix(transport) if transport is not None else ""
    _mark_stage(prefix + "BF16 vocabulary embedding", 0)
    return result


def around_logits(original, model, input_ids, hidden_states, forward_batch):
    body = getattr(model, "model", None)
    transport = _target_verify_transport(body, input_ids, forward_batch)
    if transport is not None or _decode_eligible(model.config, input_ids, forward_batch):
        token = _decode_lm_head.set(model.lm_head)
        verify_token = _verify_ep_transport.set(transport)
        collective = getattr(body, "_dsv41_flydsl_tp", None)
        collective_token = _decode_collective.set(collective)
        processor_token = _decode_logit_processor.set(model.logits_processor if collective is not None else None)
        try:
            return original(model, input_ids, hidden_states, forward_batch)
        finally:
            _decode_logit_processor.reset(processor_token)
            _decode_collective.reset(collective_token)
            _verify_ep_transport.reset(verify_token)
            _decode_lm_head.reset(token)
    return original(model, input_ids, hidden_states, forward_batch)


def around_lm_head(original, processor, hidden_states, lm_head, embedding_bias=None):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    hidden, head = hidden_states, lm_head
    transport = _verify_ep_transport.get()
    token_counts = transport.capture_rows if transport is not None else (1, 2)
    if (
        head is not _decode_lm_head.get() or embedding_bias is not None
        or hidden.ndim != 2 or hidden.shape[0] not in token_counts or hidden.shape[1] != 5120
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous() or getattr(head, "bias", None) is not None or hasattr(head, "apply_lora")
        or processor.rl_on_policy_target is not None
        or should_apply_lm_head_quant_method(head, getattr(head, "quant_method", None))
    ):
        return original(processor, hidden, head, embedding_bias)
    weight = getattr(head, "weight", None)
    if (
        weight is None or weight.ndim != 2 or weight.shape[1] != 5120 or weight.shape[0] % 16
        or weight.dtype != torch.bfloat16 or weight.device != hidden.device or not weight.is_contiguous()
    ):
        return original(processor, hidden, head, embedding_bias)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

    result = flydsl_output.project_dense_bf16(hidden, weight, output_fp32=processor.use_fp32_lm_head)
    prefix = "DSPARK target " if transport is not None else ""
    _mark_stage(prefix + "BF16 LM head projection", 0)
    return result


def around_verify_broadcast(original, x, hc_mult):
    body = _verify_body.get()
    if (
        body is None or hc_mult != 4 or x.ndim != 2 or x.shape[0] not in _verify_ep_transport.get().capture_rows
        or x.shape[1] != 5120 or x.dtype != torch.bfloat16 or not x.is_contiguous()
    ):
        return original(x, hc_mult)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    result = flydsl_seam.broadcast(x)
    _mark_stage("DSPARK target mHC input broadcast", body.start_layer)
    return result


def around_verify_combine(original, x_flat, pre, hc, out_dtype):
    body = _verify_body.get()
    if (
        body is None or _verify_layer.get() is not None or hc != 4 or out_dtype != torch.bfloat16
        or x_flat.ndim != 2 or x_flat.shape[1] != 20480 or x_flat.shape[0] not in _verify_ep_transport.get().capture_rows
        or x_flat.dtype not in (torch.bfloat16, torch.float32) or not x_flat.is_contiguous()
        or pre is None or pre.shape != (x_flat.shape[0], 4) or pre.dtype != torch.float32
        or pre.device != x_flat.device or not pre.is_contiguous()
    ):
        return original(x_flat, pre, hc, out_dtype)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    result = flydsl_seam.combine(x_flat, pre)
    transport = _verify_ep_transport.get()
    end_layer = body.end_layer if hasattr(body, "end_layer") else len(body.stages)
    _mark_stage(_verify_stage_prefix(transport) + "mHC final combine", end_layer - 1)
    return result


def around_verify_final_norm(original, norm, x, residual=None, post_residual_addition=None, quant_linear=None):
    body = _verify_body.get()
    if (
        body is None or norm is not getattr(body, "norm", None) or residual is not None
        or post_residual_addition is not None or quant_linear is not None
        or x.ndim != 2 or x.shape[0] not in _verify_ep_transport.get().capture_rows or x.shape[1] != 5120
        or x.dtype != torch.bfloat16 or not x.is_contiguous() or not _usable_norm(norm, x.device)
    ):
        return original(norm, x, residual, post_residual_addition, quant_linear)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    result = flydsl_seam.combine_norm(x.unsqueeze(1), None, norm.weight, norm.variance_epsilon)
    _mark_stage("DSPARK target final RMSNorm", body.end_layer - 1)
    return result


def around_model_sampling(original, runner, logits_output, forward_batch):
    config = runner.model_config.hf_text_config
    logits = logits_output.next_token_logits
    if logits is None or not _decode_eligible(config, logits, forward_batch):
        return original(runner, logits_output, forward_batch)
    token = _decode_sampling.set(True)
    try:
        return original(runner, logits_output, forward_batch)
    finally:
        _decode_sampling.reset(token)


def around_greedy_sampling(
    original, sampler, logits_output, sampling_info, return_logprob, top_logprobs_nums, token_ids_logprobs, positions,
):
    from sglang.srt.layers import sampler as native

    logits = logits_output.next_token_logits
    if (
        not _decode_sampling.get() or not sampling_info.is_all_greedy or native._use_aiter
        or sampler.enable_deterministic or logits.shape not in ((1, 129280), (2, 129280))
        or logits.dtype != torch.float32 or not logits.is_contiguous()
    ):
        return original(
            sampler, logits_output, sampling_info, return_logprob, top_logprobs_nums, token_ids_logprobs, positions,
        )

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_sampler

    native.maybe_detect_nan(logits, "sampler: next_token_logits")
    processed = sampler._preprocess_logits(logits, sampling_info)
    next_ids, logprobs = flydsl_sampler.greedy(processed.contiguous(), return_logprob)
    _mark_stage("greedy token selection", 0)
    if return_logprob:
        result = sampler.output_logprob_processor.compute_logprobs(
            logprobs, top_logprobs_nums, token_ids_logprobs, next_ids,
        )
        result.write_output_to(logits_output)
    sampler._sync_token_ids_across_tp(next_ids, sampling_info)
    if any(sampling_info.return_sampling_masks or []):
        sampler._attach_greedy_sampling_mask_to_output(logits_output, sampling_info, next_ids)
    return next_ids


def around_graph_init(original, runner, capture_decode_cuda_graph=True):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ragged_verify import RaggedVerifyMode, read_ragged_verify_mode

    parallel = get_parallel()
    config = runner.model_config.hf_text_config
    backend = get_moe_a2a_backend()
    speculative = runner.spec_algorithm.is_speculative()
    tp_reduce = (
        not speculative and os.environ.get("SGLANG_AMD_DSV41_FLYDSL_TP_REDUCE") == "1"
        and parallel.attn_tp_size == parallel.moe_tp_size == 8 and backend.is_none()
    )
    dp8ep8 = capture_decode_cuda_graph and parallel.attn_dp_size == parallel.moe_ep_size == 8 and backend.is_deepep()
    monokernel = os.environ.get("SGLANG_AMD_DSV41_MONOKERNEL") == "1"
    if monokernel and (
        not dp8ep8 or speculative or config.model_type != "deepseek_v41"
        or runner.model_config.quantization != "compressed-tensors" or config.vision_n_layers != 0
        or runner.server_args.enable_eplb or runner.server_args.ep_num_redundant_experts
        or envs.SGLANG_SIMULATED_EXPERT_BALANCE.get() or is_batch_invariant_mode_enabled()
    ):
        raise ValueError("gfx938 monokernel requires text-only DP8/EP8 channel INT4 decode with fixed expert placement")
    dp_engram = dp8ep8 and not speculative and os.environ.get("SGLANG_AMD_DSV41_FLYDSL_DP_ENGRAM") == "1"
    ep_transport = dp8ep8 and not speculative and (
        monokernel or os.environ.get("SGLANG_AMD_DSV41_FLYDSL_EP_TRANSPORT") == "1"
    )
    dspark_ep = (
        dp8ep8 and runner.spec_algorithm.is_dspark()
        and os.environ.get("SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP") == "1"
        and read_ragged_verify_mode() == RaggedVerifyMode.STATIC
    )
    verify_width = runner.decode_num_tokens_per_req() if dspark_ep else 0
    dspark_ep = verify_width in (5, 6)
    dp_engram = dp_engram or (dspark_ep and not runner.is_draft_worker)
    if (
        config.model_type != "deepseek_v41" or runner.model_config.quantization != "compressed-tensors"
        or (runner.is_draft_worker and not dspark_ep)
        or parallel.tp_size != 8 or parallel.pp_size != 1 or parallel.attn_cp_size != 1
        or not (tp_reduce or dp_engram or ep_transport or dspark_ep)
        or not runner.server_args.disable_overlap_schedule or is_batch_invariant_mode_enabled()
        or runner.device != "cuda"
    ):
        return original(runner, capture_decode_cuda_graph)

    import torch.distributed as dist

    body = runner.model if runner.is_draft_worker else runner.model.model
    group = parallel.tp_group
    device = torch.device("cuda", runner.gpu_id)
    compatible = torch.tensor([int(_on_gfx938(device))], dtype=torch.int32)
    dist.all_reduce(compatible, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not compatible.item():
        raise RuntimeError("DeepSeek FlyDSL peer collectives require gfx938 on all eight ranks")
    attribute = "_dsv41_flydsl_tp" if tp_reduce else "_dsv41_flydsl_dp_engram"
    active = getattr(body, attribute, None)
    if (tp_reduce or dp_engram) and active is None:
        from sgl_amd_mono.deepseek_v41.gfx938.flydsl_collective import TensorParallelReduce

        capture_rows = (verify_width, 2 * verify_width) if dspark_ep else (1, 2)
        reducer = TensorParallelReduce(
            group.cpu_group, group.rank_in_group, group.world_size, device, timeout=15.0, max_rows=max(capture_rows),
        )
        reducer.verify_startup(group.cpu_group, dp_engram=dp_engram, capture_rows=capture_rows)
        active = (tuple(group.ranks), reducer)
        setattr(body, attribute, active)
    transport = getattr(body, "_dsv41_flydsl_ep_transport", None)
    if (ep_transport or dspark_ep) and transport is None:
        from sgl_amd_mono.deepseek_v41.gfx938.flydsl_ep8_transport import ExpertParallelTransport

        ep_group = parallel.moe_ep_group
        if parallel.nnodes != 1 or list(ep_group.ranks) != list(group.ranks):
            raise RuntimeError("DeepSeek FlyDSL EP transport requires the local rank-ordered EP8 group")
        transport = ExpertParallelTransport(
            ep_group.cpu_group, ep_group.rank_in_group, ep_group.world_size, device, verify_width=verify_width,
            experts=16 if runner.is_draft_worker else 48, topk=3 if runner.is_draft_worker else 6,
        )
        transport.verify_startup(ep_group.cpu_group)
        if monokernel:
            from sgl_amd_mono.deepseek_v41.gfx938.runner import LayerRunner

            bind_error = None
            try:
                transport.layer_runner = LayerRunner(body.layers, transport)
            except ValueError as error:
                bind_error = str(error)
            errors = [None] * ep_group.world_size
            dist.all_gather_object(errors, bind_error, group=ep_group.cpu_group)
            if any(errors):
                raise ValueError(f"Unable to bind gfx938 monokernel: {next(error for error in errors if error)}")
        elif not runner.is_draft_worker:
            verify_k1 = dspark_ep and verify_width == 6
            k1_default = "1" if verify_k1 else "0"
            if (ep_transport or verify_k1) and os.environ.get("SGLANG_AMD_DSV41_FLYDSL_FUSED_K1", k1_default) == "1":
                from sgl_amd_mono.deepseek_v41.gfx938.flydsl_k1 import K1Workspace

                transport.k1_front = K1Workspace(device, peer_failure=transport.status)
                transport.k1_mhc = os.environ.get("SGLANG_AMD_DSV41_FLYDSL_K1_MHC") == "1"
        if (
            not monokernel and not runner.is_draft_worker and (ep_transport or (dspark_ep and verify_width == 6))
            and os.environ.get("SGLANG_AMD_DSV41_FLYDSL_K2_ATTN") == "1"
        ):
            from sgl_amd_mono.deepseek_v41.gfx938.flydsl_k2 import AttentionBackWorkspace

            transport.k2_attention = AttentionBackWorkspace(device, peer_failure=transport.status)
            transport.k2_mhc = os.environ.get("SGLANG_AMD_DSV41_FLYDSL_K2_MHC") == "1"
        if dspark_ep and not runner.is_draft_worker and verify_width == 6:
            if os.environ.get("SGLANG_AMD_DSV41_FLYDSL_FUSED_ROUTED_FFN") == "1":
                from sgl_amd_mono.deepseek_v41.gfx938.flydsl_ep8 import RoutedFFNWorkspace

                transport.routed_ffn = RoutedFFNWorkspace(
                    device, transport.experts, 8 * max(transport.capture_rows), peer_failure=transport.status,
                )
        body._dsv41_flydsl_ep_transport = transport
    result = original(runner, capture_decode_cuda_graph)
    torch.cuda.synchronize(device)
    if active is not None:
        active[1].check()
    if transport is not None:
        _check_layer_transport(transport)
    return result


def around_runner_forward(original, runner, forward_batch, *args, **kwargs):
    result = original(runner, forward_batch, *args, **kwargs)
    body = runner.model if runner.is_draft_worker else getattr(runner.model, "model", None)
    active = getattr(body, "_dsv41_flydsl_tp", None)
    transport = getattr(body, "_dsv41_flydsl_ep_transport", None)
    mode = forward_batch.forward_mode
    global_mode = getattr(forward_batch, "global_forward_mode", None)
    decode = mode.is_decode()
    if active is None:
        active = getattr(body, "_dsv41_flydsl_dp_engram", None)
        decode = decode or (global_mode is not None and global_mode.is_decode())
    verify = transport is not None and transport.verify_width and (
        mode.is_target_verify() or (global_mode is not None and global_mode.is_target_verify())
    )
    if active is not None and (decode or verify) and not torch.cuda.is_current_stream_capturing():
        active[1].check()
    if transport is not None and (decode or verify) and not torch.cuda.is_current_stream_capturing():
        _check_layer_transport(transport)
    return result


def _check_layer_transport(transport):
    layer_runner = getattr(transport, "layer_runner", None)
    if layer_runner is not None:
        layer_runner.check()
    else:
        transport.check()


def _with_tp_reduction(original, stage, *args, **kwargs):
    if _decode_collective.get() is None or (_decode_layer.get() is None and stage != "embedding"):
        return original(*args, **kwargs)
    token = _decode_collective_stage.set(stage)
    try:
        return original(*args, **kwargs)
    finally:
        _decode_collective_stage.reset(token)


def around_attn_tp_reduction(original, attn, o, defer_all_reduce=False):
    return _with_tp_reduction(original, "attention", attn, o, defer_all_reduce)


def around_moe_tp_reduction(original, hidden_states):
    return _with_tp_reduction(original, "expert", hidden_states)


def around_tp_all_reduce(original, group, input_):
    active = _decode_collective.get()
    stage = _decode_collective_stage.get()
    if (
        active is None or stage is None or tuple(group.ranks) != active[0]
        or input_.shape not in ((1, 5120), (2, 5120)) or input_.dtype != torch.bfloat16
        or input_.device != active[1].device or not input_.is_contiguous() or input_.storage_offset() % 2
    ):
        return original(group, input_)
    result = active[1].reduce(input_)
    decoder = _decode_layer.get()
    _mark_stage(f"TP {stage} reduction", decoder.layer_id if decoder is not None else 0)
    return result


def around_engram_tp_reduction(original, embed, values):
    collective = _decode_collective.get()
    engram = _decode_engram.get()
    if (
        collective is None or engram is None or embed is not engram.embed
        or values.shape not in ((1, 24, 256), (2, 24, 256)) or values.dtype != torch.bfloat16
        or values.device != collective[1].device or not values.is_contiguous() or values.storage_offset() % 2
    ):
        return original(embed, values)
    words = values.view(torch.int32).flatten(1)
    out = collective[1].reduce_packed(words).view(torch.bfloat16).view_as(values)
    _mark_stage("TP Engram lookup reduction", engram.layer_hash_index, location="table")
    return out


def around_engram_dp_lookup(original, embed, indices, forward_batch):
    from sglang.srt.layers.dp_attention import get_global_dp_buffer_len

    collective = _decode_dp_engram.get()
    engram = _decode_engram.get()
    if collective is None or engram is None or embed is not engram.embed or forward_batch is None:
        return original(embed, indices, forward_batch)
    reducer = collective[1]
    padding = forward_batch.dp_padding_mode
    counts = forward_batch.global_num_tokens_cpu
    transport = _verify_ep_transport.get()
    token_counts = transport.capture_rows if transport is not None else (1, 2)
    # The full decode Graph pads every DP slot to its captured batch size.
    # Both padding modes then place each rank's rows in the same order.
    if (
        not torch.cuda.is_current_stream_capturing() or padding is None
        or indices.ndim != 2 or indices.shape[0] not in token_counts or indices.shape[1] != 24
        or indices.dtype != torch.long
        or counts != [indices.shape[0]] * reducer.ranks
        or indices.device != reducer.device or embed.dim != 256
        or embed.tp_size != reducer.ranks or get_global_dp_buffer_len() != indices.shape[0] * reducer.ranks
    ):
        return original(embed, indices, forward_batch)
    gathered = reducer.gather_engram_ids(indices.contiguous())
    owned = embed._owned_rows(gathered)
    out = reducer.scatter_engram_rows(owned)
    prefix = "DSPARK target " if transport is not None else ""
    _mark_stage(prefix + "DP Engram gather and reduce-scatter", engram.layer_hash_index, location="table")
    return out


def _gather_tp_logits(original, owner, logits, selected):
    active = _decode_collective.get()
    if (
        not selected or active is None or logits.shape not in ((1, 16160), (2, 16160))
        or logits.dtype != torch.bfloat16 or logits.device != active[1].device
        or not logits.is_contiguous() or logits.storage_offset() % 2
    ):
        return original(owner, logits)
    result = active[1].gather_logits(logits)
    _mark_stage("TP vocabulary logits gather", 0)
    return result


def around_tp_logits_gather(original, gatherer, x):
    processor = _decode_logit_processor.get()
    selected = processor is not None and gatherer is processor._logits_gatherer
    return _gather_tp_logits(original, gatherer, x, selected)


def around_attn_tp_logits_gather(original, processor, logits):
    return _gather_tp_logits(original, processor, logits, processor is _decode_logit_processor.get())


def around_layer(original, layer, positions, state, input_ids, forward_batch, *args, **kwargs):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.attention.deepseek_v4_backend import _get_logical_forward_mode
    from sglang.srt.models.deepseek_v4_mhc import HcPending

    streams = state.streams
    transport = _verify_ep_transport.get()
    mode = _get_logical_forward_mode(forward_batch)
    layer_runner = getattr(_decode_ep_transport.get(), "layer_runner", None)
    if layer_runner is not None and mode.is_decode() and torch.cuda.is_current_stream_capturing():
        return _monokernel_layer(layer_runner, layer, positions, state, input_ids, forward_batch, *args, **kwargs)
    pending = None
    seam_transport = _decode_ep_transport.get() if mode.is_decode() else transport
    if (
        isinstance(streams, HcPending) and (mode.is_decode() or mode.is_target_verify())
        and getattr(seam_transport, "k1_mhc", False)
    ):
        pending = streams
        streams = state.streams = torch.empty_like(pending.residual)
    eligible = (
        layer.config.model_type == "deepseek_v41"
        and isinstance(streams, torch.Tensor)
        and streams.is_cuda
        and _on_gfx938(streams.device)
        and not is_batch_invariant_mode_enabled()
    )
    enabled = eligible and mode.is_decode()
    verify_layer = (
        eligible and transport is not None and mode.is_target_verify()
        and streams.shape[0] in transport.capture_rows
    )
    global_mode = getattr(forward_batch, "global_forward_mode", None)
    remote_decode = eligible and mode.is_idle() and global_mode is not None and global_mode.is_decode()
    token = _decode_layer.set(layer if enabled else None)
    verify_token = _verify_layer.set(layer if verify_layer else None)
    experts = getattr(getattr(layer, "mlp", None), "experts", None)
    ep_token = _decode_experts.set(experts if enabled or remote_decode else None)
    rope_token = _decode_rope.set((positions if enabled or verify_layer else None, None))
    post_token = _k1_pending_post.set(pending)
    input_token = _k1_input.set(None)
    k2_token = _k2_attention_output.set(None)
    k2_residual_token = _k2_residual.set(streams if enabled or verify_layer else None)
    k2_mhc_token = _k2_attention_mhc.set(None)
    try:
        out = original(layer, positions, state, input_ids, forward_batch, *args, **kwargs)
        if _k1_pending_post.get() is not None or _k1_input.get() is not None:
            raise RuntimeError(f"DeepSeek gfx938 layer {layer.layer_id} did not consume its deferred K1 input")
        return out
    finally:
        _k2_attention_mhc.reset(k2_mhc_token)
        _k2_residual.reset(k2_residual_token)
        _k2_attention_output.reset(k2_token)
        _k1_input.reset(input_token)
        _k1_pending_post.reset(post_token)
        _decode_rope.reset(rope_token)
        _decode_experts.reset(ep_token)
        _verify_layer.reset(verify_token)
        _decode_layer.reset(token)


def _monokernel_layer(runner, layer, positions, state, input_ids, forward_batch, input_ids_global=None, seam_open=True):
    from sglang.srt.models.deepseek_v4_mhc import HcPending, HcState

    streams = state.streams
    if isinstance(streams, HcPending):
        residual = streams.residual
        pending = streams.rows, streams.post, streams.comb
    else:
        residual = streams
        pending = None
    pre = state.pre
    state.release()
    defer_post = seam_open and layer._next_layer is not None and not layer._next_layer.hc_boundary_fused
    token = _decode_layer.set(layer)
    try:
        result = runner.forward(
            layer, positions, residual, pre, pending, input_ids_global if input_ids_global is not None else input_ids,
            forward_batch, materialize_post=not defer_post,
        )
    finally:
        _decode_layer.reset(token)
    _mark_stage("single-launch monokernel K1", layer.layer_id)
    _mark_stage("single-launch monokernel K2", layer.layer_id)
    if defer_post:
        return HcState(HcPending(result.hidden, result.residual, result.post, result.comb), result.pre)
    _mark_stage("monokernel K2 materialized FFN post", layer.layer_id)
    return HcState(result.residual, result.pre)


def _layer_decode_scope():
    target = _verify_layer.get()
    if target is not None:
        transport = _verify_ep_transport.get()
        return target, transport.capture_rows, _verify_stage_prefix(transport)
    return _decode_layer.get(), (1, 2), ""


def _verify_stage_prefix(transport):
    return "DSPARK draft " if getattr(transport, "experts", 48) == 16 else "DSPARK target "


def around_gate_projection(original, gate, hidden_states, gemm_output_zero_allocator=None, forward_batch=None):
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec

    layer, token_counts, stage_prefix = _layer_decode_scope()
    experts = 128 if stage_prefix == "DSPARK draft " else 384
    if (
        layer is None or gate is not layer.mlp.gate or not gate.is_deepseek_v4
        or hidden_states.ndim != 2 or hidden_states.shape[0] not in token_counts or hidden_states.shape[1] != 5120 or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous() or gate.weight.shape != (experts, 5120)
        or gate.weight.dtype != torch.bfloat16 or not gate.weight.is_contiguous()
        or gate.weight.device != hidden_states.device
        or hidden_states.shape[0] <= gate.tiny_router_gemm_max_tokens
        or get_exec().deterministic.enable_deterministic_inference
        or envs.SGLANG_USE_AITER.get() or envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() not in ("auto", "cublas")
    ):
        return original(gate, hidden_states, gemm_output_zero_allocator, forward_batch)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

    result = flydsl_output.project_dense_bf16(hidden_states, gate.weight, output_fp32=True, round_bf16=True)
    _mark_stage(stage_prefix + "BF16 MoE router projection", layer.layer_id)
    return result


def around_biased_topk(original, hidden_states, gating_output, correction_bias, topk, renormalize, **options):
    layer, token_counts, stage_prefix = _layer_decode_scope()
    scale = options.get("routed_scaling_factor")
    experts, choices = (128, 3) if stage_prefix == "DSPARK draft " else (384, 6)
    if (
        layer is None or topk != choices or options.get("scoring_func", "sqrtsoftplus") != "sqrtsoftplus"
        or not options.get("sqrtsoftplus_log1p") or options.get("num_fused_shared_experts", 0)
        or options.get("packed_out") is not None or options.get("router_logits_partials") is not None
        or gating_output.ndim != 2 or gating_output.shape[0] not in token_counts
        or gating_output.shape[1] != experts or gating_output.dtype != torch.float32
        or gating_output.shape[0] != hidden_states.shape[0] or not gating_output.is_contiguous()
        or correction_bias is None or correction_bias.shape != (experts,) or correction_bias.dtype != torch.float32
        or correction_bias.device != gating_output.device or not correction_bias.is_contiguous()
        or scale is None or scale <= 0.0
    ):
        return original(hidden_states, gating_output, correction_bias, topk, renormalize, **options)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_router

    result = flydsl_router.topk(
        gating_output, correction_bias, renormalize=renormalize, choices=choices,
        scale=scale if options.get("apply_routed_scaling_factor_on_output") else 1.0,
    )
    _mark_stage(stage_prefix + f"sqrt-softplus top-{choices}", layer.layer_id)
    return result


def around_router_fused_padding(original, *args, **kwargs):
    # Keep the route IDs and padding visible to the FlyDSL hooks below.
    return _verify_layer.get() is None and original(*args, **kwargs)


def _route_padding_shape(topk, count, dtype, token_counts, choices):
    return (
        topk.ndim == 2 and topk.shape[0] in token_counts and topk.shape[1] == choices
        and topk.dtype == dtype and topk.is_contiguous()
        and (
            count is None or (
                count.dtype in (torch.int32, torch.int64) and count.device == topk.device
                and count.numel() == 1 and count.is_contiguous()
            )
        )
    )


def around_route_ids(original, topk_ids, expert_location_dispatch_info, num_token_non_padded, output_int64=False):
    layer, token_counts, stage_prefix = _layer_decode_scope()
    choices = 3 if stage_prefix == "DSPARK draft " else 6
    if (
        layer is None or expert_location_dispatch_info is not None
        or not _route_padding_shape(topk_ids, num_token_non_padded, torch.int32, token_counts, choices)
    ):
        return original(topk_ids, expert_location_dispatch_info, num_token_non_padded, output_int64)
    if num_token_non_padded is None and not output_int64:
        return topk_ids

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_router

    result = flydsl_router.pad_routes(topk_ids, num_token_non_padded, ids=True, wide=output_int64)
    _mark_stage(stage_prefix + "MoE route ID padding and cast", layer.layer_id)
    return result


def around_route_weights(original, topk_weights, num_token_non_padded=None):
    layer, token_counts, stage_prefix = _layer_decode_scope()
    choices = 3 if stage_prefix == "DSPARK draft " else 6
    if (
        layer is None or num_token_non_padded is None
        or not _route_padding_shape(topk_weights, num_token_non_padded, torch.float32, token_counts, choices)
    ):
        return original(topk_weights, num_token_non_padded)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_router

    flydsl_router.pad_routes(topk_weights, num_token_non_padded, ids=False)
    _mark_stage(stage_prefix + "MoE route weight padding", layer.layer_id)
    return None


def around_low_ratio_compress(original, backend, layer, x, req, pos, *, draft_len=1, extend_offsets=None):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.environ import envs

    target = _verify_layer.get()
    decoder = _decode_layer.get() or target
    transport = _verify_ep_transport.get() if target is not None else None
    widths = transport.capture_rows if transport is not None else (1, 2)
    expected_draft_len = transport.verify_width if transport is not None else 1
    if (
        decoder is None or layer is not decoder.self_attn or draft_len != expected_draft_len or extend_offsets is not None
        or layer.compress_ratio not in (1, 2) or x.shape[0] not in widths or x.shape[1:] != (5120,)
        or x.dtype != torch.bfloat16 or not x.is_contiguous()
    ):
        return original(backend, layer, x, req, pos, draft_len=draft_len, extend_offsets=extend_offsets)

    comp = layer.compressor
    ratio = layer.compress_ratio
    layer_id = layer.layer_id
    pool = backend.token_to_kv_pool
    core = backend.forward_metadata.core_metadata
    location = core.raw_out_loc
    linear = comp.wkv if ratio == 1 else comp.wkv_gate
    if (
        pool.uniform_fp8 or pool.get_extra_key_layout(layer_id) is not KVLayout.V4
        or comp.norm.weight.shape != (512,) or comp.norm.weight.dtype != torch.bfloat16
        or comp.norm.weight.device != x.device or not comp.norm.weight.is_contiguous()
        or linear.weight.shape != (ratio * 512, 5120) or linear.weight.dtype != torch.bfloat16
        or linear.weight.device != x.device or not linear.weight.is_contiguous() or linear.bias is not None
        or layer.freqs_cis.dtype != torch.complex64 or layer.freqs_cis.shape[-1] != 32
        or not layer.freqs_cis.is_contiguous() or layer.freqs_cis.device != x.device
        or not all(
            t is not None and t.shape == (x.shape[0],) and t.dtype in (torch.int32, torch.int64)
            and t.is_contiguous() and t.device == x.device for t in (req, pos, location)
        )
        or (
            ratio == 2 and (
                envs.SGLANG_USE_AITER.get() or envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() not in ("auto", "cublas")
            )
        )
    ):
        return original(backend, layer, x, req, pos, draft_len=draft_len, extend_offsets=extend_offsets)

    cache = pool.get_extra_key_buffer_for_write(layer_id)
    page_size = pool.get_extra_key_page_size(layer_id)
    if (
        cache is None or cache.ndim != 2 or not cache.is_contiguous() or cache.element_size() != 1
        or cache.device != x.device or cache.shape[1] != KVLayout.V4.page_bytes(page_size)
    ):
        return original(backend, layer, x, req, pos, draft_len=draft_len, extend_offsets=extend_offsets)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_compress, flydsl_output

    state = None
    ring_size = 1
    out_loc = core.c1_out_loc
    if ratio == 2:
        comp_state = pool.get_attention_compress_states(layer_id)
        state = comp_state.kv_score_buffer.kv_score
        ring_size = comp_state.ring_size
        out_loc = core.c2_out_loc
        if (
            state.dtype != torch.float32 or state.shape[-1] != 1024 or not state.is_contiguous()
            or state.device != x.device or ring_size <= (draft_len if draft_len > 1 else 0)
        ):
            return original(backend, layer, x, req, pos, draft_len=draft_len, extend_offsets=extend_offsets)

    projected = flydsl_output.project_dense_bf16(x, linear.weight, output_fp32=ratio == 2, round_bf16=True)
    freqs = torch.view_as_real(layer.freqs_cis).flatten(-2)
    latent = flydsl_compress.pool_norm_store(
        projected, state, comp.norm.weight, pos, req, location, freqs, cache, comp.norm.eps, page_size, ring_size,
        draft_len=draft_len,
    )
    stage = f"C{ratio} projection, pooling and KV store"
    _mark_stage(f"DSPARK target {stage}" if target is not None else stage, layer_id)
    indexer = layer.indexer
    if indexer is None or not indexer.owns_k:
        return None
    if pool.low_ratio_index_k_is_split(layer_id):
        from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import store_index_k_split

        return store_index_k_split(pool, layer, indexer, latent, freqs, pos, out_loc, layer_id)
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_k_norm_rope_pack_store

    index_k_norm_rope_pack_store(
        indexer.forward_wk(latent), indexer.k_norm.weight.data, indexer.k_norm.eps, freqs, pos, out_loc,
        pool.get_index_k_with_scale_buffer(layer_id), ratio=ratio,
    )


def around_combine(original, hc, state, quantized):
    layer, token_counts, stage_prefix = _layer_decode_scope()
    residual = state.residual
    if (
        layer is None or quantized is not None or residual.ndim != 3 or residual.shape[0] not in token_counts or residual.shape[1:] != (4, 5120)
        or residual.dtype != torch.bfloat16 or not residual.is_contiguous()
        or not _usable_norm(hc.norm, residual.device)
    ):
        return original(hc, state, quantized)
    pre = state.pre
    if pre is not None and (
        pre.shape != (residual.shape[0], 4) or pre.dtype != torch.float32
        or pre.device != residual.device or not pre.is_contiguous()
    ):
        return original(hc, state, quantized)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam
    transport = _verify_ep_transport.get() if layer is _verify_layer.get() else _decode_ep_transport.get()
    if hc is getattr(layer, "attn_hc", None) and getattr(transport, "k1_mhc", False):
        from sgl_amd_mono.deepseek_v41.gfx938.flydsl_k1 import K1Seam

        x = torch.empty((residual.shape[0], residual.shape[-1]), dtype=residual.dtype, device=residual.device)
        pending = _k1_pending_post.get()
        norm, eps = hc.norm.weight, hc.norm.variance_epsilon
        if pending is None:
            seam = K1Seam(residual, pre, norm, eps)
            stats_stream = None
        else:
            seam = K1Seam(pending.residual, pre, norm, eps, (pending.rows, pending.post, pending.comb), residual)
            stats_stream = layer.hc_stats_stream
            _k1_pending_post.set(None)
        _k1_input.set((x, seam, stats_stream))
        return x

    result = flydsl_seam.combine_norm(residual, pre, hc.norm.weight, hc.norm.variance_epsilon)
    _mark_stage(stage_prefix + "mHC combine and RMSNorm", layer.layer_id)
    return result


def around_mix_stats(original, hc, residual):
    layer, token_counts, stage_prefix = _layer_decode_scope()
    if layer is None or residual.ndim != 3 or residual.shape[0] not in token_counts or residual.shape[1:] != (4, 5120):
        return original(hc, residual)

    projected = _k2_attention_mhc.get()
    if projected is not None and projected[0] is hc and projected[1] is residual:
        _mark_stage(stage_prefix + "mHC mix and Sinkhorn", layer.layer_id)
        return projected[3].coefficients

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_mhc_stats

    if (
        hc.cfg.pre_from_prev and hc.cfg.mult == 4 and hc.cfg.hidden == 5120
        and residual.dtype == torch.bfloat16 and residual.is_contiguous()
        and all(
            weight.dtype == torch.float32 and weight.shape == shape
            and weight.device == residual.device and weight.is_contiguous()
            for weight, shape in ((hc.fn, (24, 20480)), (hc.scale, (3,)), (hc.base, (24,)))
        )
    ):
        result = flydsl_mhc_stats.mix_stats(
            residual, hc.fn, hc.scale, hc.base, hc.cfg.rms_eps, hc.cfg.eps, hc.cfg.sinkhorn_iters,
        )
        _mark_stage(stage_prefix + "mHC mix and Sinkhorn", layer.layer_id)
        return result
    return original(hc, residual)


def around_post(original, hc, y, residual, coefficients, next):
    from sglang.srt.environ import envs
    from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcPending, HcState

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    layer, token_counts, stage_prefix = _layer_decode_scope()
    projected = _k2_attention_mhc.get()
    if projected is not None and (
        projected[0] is hc and projected[1] is residual and projected[2] is y
        and projected[3].coefficients is coefficients and next is layer.local_boundary
    ):
        _k2_attention_mhc.set(None)
        ready = projected[3]
        _mark_stage(stage_prefix + "K2 mHC attention post", layer.layer_id)
        _mark_stage(stage_prefix + "mHC", layer.layer_id)
        return HcState(ready.updated, coefficients[0], HcNormed(ready.ffn_input))
    rows = y.shape[0]
    if (
        layer is None
        or (next is not None and (next.accepts_mxfp8 or not next.norm_fusable))
        or not (rows in token_counts if stage_prefix else 0 < rows <= 8)
        or not hc.cfg.pre_from_prev
        or hc.cfg.mult != flydsl_seam.STREAMS
        or hc.cfg.hidden != flydsl_seam.HIDDEN
        or envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        or envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
        or os.environ.get("AITER_MHC_POST_KERNEL", "auto") not in ("auto", "v3")
    ):
        return original(hc, y, residual, coefficients, next)

    pre, post, comb = coefficients
    if post.ndim == 3 and post.shape[-1] == 1:
        post = post.squeeze(-1)
    streams, hidden = flydsl_seam.STREAMS, flydsl_seam.HIDDEN
    norm = next.norm.weight if next is not None else None
    tensors = (
        (y, torch.bfloat16, (rows, hidden)),
        (residual, torch.bfloat16, (rows, streams, hidden)),
        (pre, torch.float32, (rows, streams)),
        (post, torch.float32, (rows, streams)),
        (comb, torch.float32, (rows, streams, streams)),
    )
    if norm is not None:
        tensors += ((norm, torch.bfloat16, (hidden,)),)
    if not all(
        tensor.dtype == dtype and tensor.shape == shape
        and tensor.device == y.device and tensor.is_contiguous()
        for tensor, dtype, shape in tensors
    ):
        return original(hc, y, residual, coefficients, next)

    verify = layer is _verify_layer.get()
    transport = _verify_ep_transport.get() if verify else _decode_ep_transport.get()
    if (
        hc is getattr(layer, "ffn_hc", None) and getattr(transport, "k1_mhc", False)
        and next is not None and norm is not None and _usable_norm(next.norm, y.device)
    ):
        body = _verify_body.get()
        next_layer = getattr(layer, "_next_layer", None)
        if (
            next_layer is not None and next_layer.engram is None
            and not next_layer.hc_boundary_fused
            and (not verify or (body is not None and next_layer.layer_id not in (body.dspark_layers_to_capture or ())))
        ):
            _mark_stage(stage_prefix + "mHC", layer.layer_id)
            return HcState(HcPending(y, residual, post, comb), pre)

    updated, normalized = flydsl_seam.post_combine_norm(
        y, residual, pre, post, comb, norm, next.norm.variance_epsilon if next is not None else 0.0,
    )
    _mark_stage(stage_prefix + "mHC", layer.layer_id)
    return HcState(updated, pre, HcNormed(normalized) if normalized is not None else None)


def _channel_int8_weights(scheme, layer, x, rows, width, *, contiguous=True, token_counts=(1, 2)):
    from compressed_tensors.quantization import QuantizationStrategy
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )

    if (
        not isinstance(scheme, CompressedTensorsW8A8Int8)
        or scheme.is_static_input_scheme or not scheme.input_symmetric
        or scheme.strategy != QuantizationStrategy.CHANNEL or scheme.w8a8_strategy != 1
        or not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16
        or x.ndim != 2 or x.shape[0] not in token_counts or x.shape[1] != width
        or (contiguous and not x.is_contiguous())
    ):
        return None
    weight = layer.weight.t()
    scales = layer.weight_scale
    if (
        weight.dtype != torch.int8 or weight.shape != (rows, width)
        or scales.dtype != torch.float32 or scales.shape != (rows, 1)
        or weight.device != x.device or scales.device != x.device
        or not weight.is_contiguous() or not scales.is_contiguous()
    ):
        return None
    return weight, scales


def around_projection(original, scheme, layer, x, bias, input_quant_args=None, silu_quant_args=None):
    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_front

    target = _verify_layer.get()
    decoder = _decode_layer.get() or target
    if bias is not None or input_quant_args is not None or silu_quant_args is not None:
        return original(scheme, layer, x, bias, input_quant_args, silu_quant_args)
    transport = _verify_ep_transport.get()
    token_counts = transport.capture_rows if transport is not None else (1, 2)
    stage_prefix = _verify_stage_prefix(transport) if transport is not None else ""
    engram = _decode_engram.get()
    if engram is not None and layer is engram.wkv:
        packed = _channel_int8_weights(scheme, layer, x, 25600, 6144, token_counts=token_counts)
        if packed is not None:
            from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

            output = flydsl_output.project_w8a8(x, *packed)
            _mark_stage(stage_prefix + "W8A8 Engram projection", engram.layer_hash_index, location="table")
            return output
    if decoder is None:
        return original(scheme, layer, x, bias, input_quant_args, silu_quant_args)

    attn = decoder.self_attn
    indexer = getattr(attn, "indexer", None)
    shared = getattr(getattr(decoder, "mlp", None), "shared_experts", None)
    blocks = None
    if layer is getattr(attn, "wqkv_a", None):
        rows, width = flydsl_front.QKV_ROWS, flydsl_front.HIDDEN
        stage = "W8A8 Q/KV projection"
    elif stage_prefix == "DSPARK draft " and layer is getattr(attn, "wq_a", None):
        rows, width = flydsl_front.Q_RANK, flydsl_front.HIDDEN
        stage = "W8A8 Q projection"
    elif stage_prefix == "DSPARK draft " and layer is getattr(attn, "wkv", None):
        rows, width = flydsl_front.HEAD_DIM, flydsl_front.HIDDEN
        stage = "W8A8 KV projection"
    elif layer is getattr(attn, "wq_b", None) and attn.n_local_heads in (8, 64):
        rows, width = attn.n_local_heads * flydsl_front.HEAD_DIM, flydsl_front.Q_RANK
        stage = "W8A8 query expansion"
    elif layer is getattr(indexer, "wq_b", None) and indexer.n_local_heads == 32 and indexer.index_head_dim == 128:
        from sgl_amd_mono.deepseek_v41.gfx938.runner import prepared_index_query

        prepared = prepared_index_query.get()
        if prepared is not None and x is prepared.q_lora:
            _mark_stage("K1 indexer query projection", decoder.layer_id)
            return prepared.query
        rows, width = 4096, flydsl_front.Q_RANK
        stage = "W8A8 indexer query expansion"
    elif layer is getattr(attn, "wo_b", None) and attn.n_local_groups in (1, 8) and attn.o_lora_rank == 1024:
        rows, width = flydsl_front.HIDDEN, attn.n_local_groups * attn.o_lora_rank
        stage = "W8A8 output expansion"
    elif shared is not None and layer is shared.gate_up_proj and layer.output_size_per_partition in (576, 4608):
        rows, width = layer.output_size_per_partition, flydsl_front.HIDDEN
        blocks = 144
        stage = "W8A8 shared gate/up"
    elif shared is not None and layer is shared.down_proj and layer.input_size_per_partition in (288, 2304):
        rows, width = flydsl_front.HIDDEN, layer.input_size_per_partition
        stage = "W8A8 shared down"
    else:
        return original(scheme, layer, x, bias, input_quant_args, silu_quant_args)
    packed = _channel_int8_weights(scheme, layer, x, rows, width, token_counts=token_counts)
    if packed is None:
        return original(scheme, layer, x, bias, input_quant_args, silu_quant_args)

    if layer is getattr(attn, "wo_b", None):
        from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

        output = flydsl_output.project_w8a8(x, *packed)
    else:
        output = flydsl_front.project(x, *packed, blocks=blocks)
    _mark_stage(stage_prefix + stage if target is not None else stage, decoder.layer_id)
    return output


def around_wo_a(
    original, o, wo_a, is_decode, is_target_verify=False, fuse_mxfp8_quant=False,
    is_prefill=False, fast_path=False, fp8_grid=False, emit_fp8=False,
):
    decoder = _decode_layer.get()
    target = _verify_layer.get()
    ordinary = decoder is not None and is_decode and not is_target_verify and not is_prefill
    verify = target is not None and is_target_verify
    if (ordinary or verify) and not any((fuse_mxfp8_quant, fp8_grid, emit_fp8)):
        from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

        attention_layer = target if verify else decoder
        projected = _k2_attention_output.get()
        if projected is not None and (
            projected[0] is attention_layer.self_attn and o.data_ptr() == projected[1]
            and wo_a.data_ptr() == projected[2]
        ):
            prefix = _verify_stage_prefix(_verify_ep_transport.get()) if verify else ""
            _mark_stage(prefix + "BF16 grouped output projection", attention_layer.layer_id)
            return projected[3]
        token_counts = _verify_ep_transport.get().capture_rows if verify else (1, 2)
        groups = attention_layer.self_attn.n_local_groups
        width, rank = flydsl_output.GROUP_WIDTH, flydsl_output.OUTPUT_RANK
        if (
            groups in (1, 8) and o.shape[0] in token_counts and o.shape[1:] == (groups, width)
            and wo_a.shape == (groups, rank, width)
            and o.dtype == wo_a.dtype == torch.bfloat16 and o.device == wo_a.device
            and o.is_contiguous() and wo_a.is_contiguous()
        ):
            result = flydsl_output.project_wo_a(o, wo_a)
            prefix = _verify_stage_prefix(_verify_ep_transport.get()) if verify else ""
            stage = prefix + "BF16 grouped output projection"
            _mark_stage(stage, attention_layer.layer_id)
            return result
    return original(o, wo_a, is_decode, is_target_verify, fuse_mxfp8_quant, is_prefill, fast_path, fp8_grid, emit_fp8)


def around_project_wo_b(original, attn, o, defer_all_reduce=False):
    projected = _k2_attention_output.get()
    if (
        projected is not None and projected[0] is attn and o is projected[3]
        and attn.attn_tp_size == 1 and not defer_all_reduce
    ):
        _k2_attention_output.set(None)
        layer, _, prefix = _layer_decode_scope()
        _mark_stage(prefix + "W8A8 output expansion", layer.layer_id)
        _mark_stage(prefix + "single-launch K2 output handoff", layer.layer_id)
        return projected[4]
    return original(attn, o, defer_all_reduce)


def _packed_query(attn, q_lora, token_counts=(1, 2)):
    from sglang.srt.environ import envs

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_front

    norm = attn.q_norm
    projection = attn.wq_b
    if (
        not envs.SGLANG_USE_AITER.get() and not getattr(attn, "fused_rmsnorm_fake_quant", False)
        and not norm.cast_x_before_out_mul and norm.variance_size_override is None
        and norm.variance_epsilon >= 2.0 ** -100
        and norm.weight.shape == (attn.q_lora_rank,) and norm.weight.dtype == q_lora.dtype
        and norm.weight.device == q_lora.device and norm.weight.is_contiguous()
        and getattr(projection, "bias", None) is None
    ):
        return _channel_int8_weights(
            getattr(projection, "scheme", None), projection, q_lora,
            attn.n_local_heads * attn.head_dim, attn.q_lora_rank, contiguous=False, token_counts=token_counts,
        )
    return None


def _take_k1_input(x):
    entry = _k1_input.get()
    if entry is not None and entry[0] is x:
        _k1_input.set(None)
        return entry[1], entry[2]
    return None, None


def _materialize_k1_input(x, seam, stats_stream):
    if seam is not None:
        seam.materialize(x)
        if stats_stream is not None:
            stats_stream.wait_stream(torch.cuda.current_stream(x.device))


def around_prepare_multi_stream(original, attn, x, *args, **kwargs):
    _materialize_k1_input(x, *_take_k1_input(x))
    return original(attn, x, *args, **kwargs)


def around_prepare(
    original, attn, x, positions, forward_batch, attn_backend, q_out=None, x_quant=None,
    q_rope_out=None, k_nope_out=None, k_rope_out=None, overlap_layer_split_prefetch=False,
):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_front, flydsl_kv

    seam, stats_stream = _take_k1_input(x)

    def native():
        _materialize_k1_input(x, seam, stats_stream)
        return original(
            attn, x, positions, forward_batch, attn_backend, q_out, x_quant,
            q_rope_out, k_nope_out, k_rope_out, overlap_layer_split_prefetch,
        )

    target = _verify_layer.get()
    decoder = _decode_layer.get() or target
    token_counts = _verify_ep_transport.get().capture_rows if target is not None else (1, 2)
    if (
        decoder is None or decoder.self_attn is not attn
        or not attn.fuse_wqa_wkv or attn.q_head_norm or attn.use_fused_qk_norm_rope
        or attn.compress_ratio not in (0, 1, 2) or attn.n_local_heads not in (8, 64)
        or attn.q_lora_rank != flydsl_front.Q_RANK or attn.head_dim != flydsl_front.HEAD_DIM
        or attn.qk_rope_head_dim != flydsl_kv.ROPE
        or x.ndim != 2 or x.shape[0] not in token_counts or x.shape[1] != flydsl_front.HIDDEN
        or x.dtype != torch.bfloat16 or not x.is_contiguous()
        or x_quant is not None or q_rope_out is not None or k_nope_out is not None or k_rope_out is not None
        or overlap_layer_split_prefetch or is_unified_kv_triton()
        or envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get()
    ):
        return native()

    pool = get_token_to_kv_pool()
    if pool.kv_layout is not KVLayout.V4 or pool.uniform_fp8 or pool.is_bf16_attention_kv_cache:
        return native()
    loc = attn_backend.get_swa_out_cache_loc(forward_batch)
    cache = pool.get_swa_raw_buffer(attn.layer_id)
    page_size = pool.swa_page_size
    norm = attn.kv_norm.weight
    freqs = attn.freqs_cis
    if cache.numel() >= 2**31 or freqs.numel() * 2 >= 2**31:
        return native()
    rows = x.shape[0]
    q_shape = (rows, attn.n_local_heads, attn.head_dim)
    tensors = (
        (positions, (torch.int32, torch.int64), (rows,)),
        (loc, (torch.int32,), (rows,)),
        (cache, (torch.uint8,), (cache.shape[0], KVLayout.V4.page_bytes(page_size))),
        (norm, (torch.bfloat16,), (attn.head_dim,)),
        (freqs, (torch.complex64,), (freqs.shape[0], flydsl_kv.ROPE // 2)),
    )
    if q_out is not None:
        tensors += ((q_out, (torch.bfloat16,), q_shape),)
    if not all(
        t.dtype in dtypes and t.shape == shape and t.device == x.device and t.is_contiguous()
        for t, dtypes, shape in tensors
    ):
        return native()

    packed = _packed_query(attn, x[:, :attn.q_lora_rank], token_counts)
    transport = _verify_ep_transport.get() if target is not None else _decode_ep_transport.get()
    k1 = getattr(transport, "k1_front", None)
    qkv_projection = attn.wqkv_a
    packed_qkv = None
    if k1 is not None and attn.n_local_heads == 64 and getattr(qkv_projection, "bias", None) is None:
        packed_qkv = _channel_int8_weights(
            getattr(qkv_projection, "scheme", None), qkv_projection, x, flydsl_front.QKV_ROWS, flydsl_front.HIDDEN,
            token_counts=token_counts,
        )
    if packed is not None and packed_qkv is not None:
        q_lora, q = k1.forward(
            x, *packed_qkv, attn.q_norm.weight, *packed, norm, q_out, freqs, positions, loc, cache,
            page_size, attn.q_norm.variance_epsilon, attn.eps, seam=seam,
        )
        if stats_stream is not None:
            stats_stream.wait_stream(torch.cuda.current_stream(x.device))
        prefix = "DSPARK target " if target is not None else ""
        if seam is not None:
            stage = "K1 previous mHC post" if seam.pending is not None else "K1 mHC combine"
            _mark_stage(
                prefix + stage, decoder.layer_id,
            )
        _mark_stage(prefix + "single-launch K1 attention front", decoder.layer_id)
    elif packed is not None:
        _materialize_k1_input(x, seam, stats_stream)
        qkv, _ = qkv_projection(x)
        batch_mmac = target is not None and attn.n_local_heads == 64 and rows in (6, 12)
        q_lora, q = flydsl_kv.query_and_store(
            qkv, attn.q_norm.weight, *packed, norm, q_out, freqs, positions, loc, cache,
            page_size, attn.q_norm.variance_epsilon, attn.eps, batch_mmac=batch_mmac,
        )
        stage = "batched MMAC query expansion" if batch_mmac else "fused query expansion, Q RoPE and SWA KV write"
        _mark_stage(stage, decoder.layer_id)
    else:
        if rows != 1:
            return native()
        _materialize_k1_input(x, seam, stats_stream)
        qkv, _ = qkv_projection(x)
        q_lora, kv = qkv.split((attn.q_lora_rank, attn.head_dim), dim=-1)
        q_lora, q_for_wqb = attn._normalize_q_lora(q_lora)
        q, _ = attn.wq_b(q_for_wqb)
        q = flydsl_kv.rope_and_store(q.view(q_shape), q_out, kv, norm, freqs, positions, loc, cache, page_size, attn.eps)
    if attn.compress_ratio in (1, 2) and (attn.compressor is not None or attn.indexer is not None):
        attn_backend.forward_low_ratio_sources(
            layer=attn, x=x, q_lora=q_lora, positions=positions, forward_batch=forward_batch,
        )
    stage = "DSPARK target Q RoPE and SWA KV write" if target is not None else "Q RoPE and SWA KV write"
    _mark_stage(stage, decoder.layer_id)
    return q, None


def _mark_stage(stage, layer_id, *, location="layer"):
    key = (stage, layer_id, torch.cuda.is_current_stream_capturing())
    if key not in _logged:
        logger.info("DeepSeek V4.1 gfx938 FlyDSL %s decode active (%s %d, graph_capture=%s)", stage, location, *key[1:])
        _logged.add(key)


def around_engram(original, engram, x, hash_ids, forward_batch=None, *, cp_all_tokens=False):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.attention.deepseek_v4_backend import _get_logical_forward_mode
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )

    mode = _get_logical_forward_mode(forward_batch) if forward_batch is not None else None
    global_mode = getattr(forward_batch, "global_forward_mode", None)
    transport = _verify_ep_transport.get()
    verify = transport is not None and mode is not None and mode.is_target_verify()
    rows = x.shape[0]
    enabled = (
        not cp_all_tokens and mode is not None
        and (rows in transport.capture_rows if verify else rows <= 2 and (
            mode.is_decode() or (mode.is_idle() and global_mode is not None and global_mode.is_decode())
        ))
        and x.ndim == 3 and x.shape[1:] == (4, 5120) and x.is_cuda and _on_gfx938(x.device)
        and isinstance(getattr(engram.wkv, "scheme", None), CompressedTensorsW8A8Int8)
        and not is_batch_invariant_mode_enabled()
    )
    token = _decode_engram.set(engram if enabled else None)
    try:
        return original(engram, x, hash_ids, forward_batch, cp_all_tokens=cp_all_tokens)
    finally:
        _decode_engram.reset(token)


def around_engram_lookup(original, embed, indices):
    engram = _decode_engram.get()
    if (
        engram is None or embed is not engram.embed or embed.host_table is not None
        or embed.dim != 256 or embed.rows <= 0 or not indices.numel() or indices.dtype != torch.long
        or embed.weight.dtype != torch.float8_e4m3fn or embed.scale.dtype != torch.float8_e8m0fnu
        or embed.weight.shape != (embed.rows, 256) or embed.scale.shape != (embed.rows, 8)
        or embed.weight.device != indices.device or embed.scale.device != indices.device
        or not embed.weight.is_contiguous() or not embed.scale.is_contiguous()
    ):
        return original(embed, indices)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_engram

    output = flydsl_engram.gather(indices.contiguous(), embed.weight, embed.scale, embed.row_start)
    prefix = "DSPARK target " if _verify_ep_transport.get() is not None else ""
    _mark_stage(prefix + "FP8 Engram gather", engram.layer_hash_index, location="table")
    return output


def around_engram_hash(original, hasher, input_ids, forward_batch):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    transport = _verify_ep_transport.get()
    mode = forward_batch.forward_mode
    verify = transport is not None and mode.is_target_verify()
    token_counts = transport.capture_rows if verify else (1, 2)
    if (
        not (verify or mode.is_decode()) or input_ids.ndim != 1 or input_ids.numel() not in token_counts
        or not input_ids.is_cuda or not _on_gfx938(input_ids.device) or is_batch_invariant_mode_enabled()
        or hasher.image_token_id is not None or hasher.max_ngram_size != 4
        or hasher.multipliers.shape != (2, 4) or hasher.primes.shape != (2, 3, 8)
        or hasher.offsets.shape != (2, 24) or hasher.history is None
        or hasher.history.ndim != 2 or hasher.history.shape[1] != 3 or hasher.history.dtype != torch.int32
    ):
        return original(hasher, input_ids, forward_batch)
    pos = forward_batch.positions
    req = forward_batch.req_pool_indices
    draft_width = 1
    if verify:
        draft_width = int(forward_batch.spec_info.draft_token_num)
        if draft_width != transport.verify_width:
            return original(hasher, input_ids, forward_batch)
    locations = req if verify else forward_batch.out_cache_loc
    if (
        pos is None or pos.shape != input_ids.shape
        or req is None or req.shape != (input_ids.numel() // draft_width,)
        or locations is None or (not verify and locations.shape != input_ids.shape)
        or pos.dtype not in (torch.int32, torch.int64)
        or not all(
            t.dtype == torch.int64 for t in (input_ids, req, locations, hasher.token_map, hasher.multipliers,
                                            hasher.primes, hasher.offsets)
        )
        or not all(
            t.device == input_ids.device and t.is_contiguous()
            for t in (input_ids, pos, req, locations, hasher.history, hasher.token_map,
                      hasher.multipliers, hasher.primes, hasher.offsets)
        )
    ):
        return original(hasher, input_ids, forward_batch)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_engram

    result = flydsl_engram.hash_ids(
        input_ids, pos, req, locations, hasher.history, hasher.token_map,
        hasher.multipliers, hasher.primes, hasher.offsets, hasher.pad_id, draft_width=draft_width,
    )
    stage = "DSPARK target Engram ngram hash" if verify else "Engram ngram hash and history update"
    _mark_stage(stage, 0)
    return result


def around_engram_gate(original, x, kv, q_weight, k_weight, eps, clamp_value):
    engram = _decode_engram.get()
    if (
        engram is not None and x.dtype == kv.dtype == torch.bfloat16 and kv.shape == (x.shape[0], 25600)
        and q_weight.shape == k_weight.shape == (4, 5120)
        and q_weight.dtype == k_weight.dtype == torch.bfloat16
        and all(t.device == x.device and t.is_contiguous() for t in (x, kv, q_weight, k_weight))
    ):
        from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_engram

        output = flydsl_engram.gate(x, kv, q_weight, k_weight, eps, clamp_value)
        prefix = "DSPARK target " if _verify_ep_transport.get() is not None else ""
        _mark_stage(prefix + "Engram gate", engram.layer_hash_index, location="table")
        return output
    return original(x, kv, q_weight, k_weight, eps, clamp_value)


def around_engram_verify_commit(original, hasher, verify_ids_2d, req_pool_indices, commit_lens):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_parallel

    ids, slots, lengths = verify_ids_2d, req_pool_indices, commit_lens
    history = hasher.history
    if (
        ids.ndim != 2 or ids.shape not in ((1, 5), (2, 5), (1, 6), (2, 6)) or not ids.is_cuda or not _on_gfx938(ids.device)
        or slots.shape != ids.shape[:1] or lengths.shape != slots.shape or lengths.dtype != torch.int32
        or ids.dtype not in (torch.int32, torch.int64) or slots.dtype not in (torch.int32, torch.int64)
        or history is None or history.ndim != 2 or history.shape[1] != 3 or history.dtype != torch.int32
        or hasher.image_token_id is not None or hasher.max_ngram_size != 4
        or not all(t.device == ids.device and t.is_contiguous() for t in (ids, slots, lengths, history))
        or get_parallel().attn_dp_size != 8 or is_batch_invariant_mode_enabled()
    ):
        return original(hasher, ids, slots, lengths)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_engram

    flydsl_engram.commit_drafts(history, ids, slots, lengths)
    _mark_stage("DSPARK target Engram accepted history update", 0)
    return None


def around_routed_weights(original, scheme, layer, dispatch_output):
    decoder = _decode_layer.get()
    if decoder is None or getattr(decoder.mlp, "experts", None) is not layer:
        return original(scheme, layer, dispatch_output)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_moe

    from .deepseek_v41_int4 import apply_routed_weights

    def route(*args, **kwargs):
        result = flydsl_moe.routed_moe(*args, **kwargs)
        _mark_stage("W4A8 routed experts", decoder.layer_id)
        return result

    return apply_routed_weights(original, scheme, layer, dispatch_output, route, verify=_verify_int4)


def around_masked_experts(original, layer, dispatch_output):
    if layer is not _decode_experts.get():
        return original(layer, dispatch_output)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_ep8

    from .deepseek_v41_int4_ep8 import apply_masked_moe

    transport = _verify_ep_transport.get()
    local_experts = transport.experts if transport is not None else 48
    routed_ffn = getattr(transport, "routed_ffn", None)
    stage = "DSPARK draft W4A8 EP8 masked experts" if local_experts == 16 else "W4A8 EP8 masked experts"

    def project(*args):
        result = flydsl_ep8.project(*args)
        _mark_stage(stage, layer.moe_runner_config.layer_id)
        return result

    def fused(*args):
        output = routed_ffn.forward(*args)
        _mark_stage(stage, layer.moe_runner_config.layer_id)
        _mark_stage("DSPARK target single-launch routed FFN", layer.moe_runner_config.layer_id)
        return output

    return apply_masked_moe(
        original, layer, dispatch_output, project, activate=flydsl_ep8.activate, local_experts=local_experts,
        fused=fused if routed_ffn is not None else None,
    )


def around_shared_activation(original, input, output, swiglu_limit):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if (
        decoder is None or input.ndim != 2 or input.shape[0] not in token_counts or input.shape[1] not in (576, 4608)
        or output.shape != (input.shape[0], input.shape[1] // 2) or swiglu_limit != 10.0
        or input.dtype != torch.bfloat16 or output.dtype != torch.bfloat16 or output.device != input.device
        or not input.is_contiguous() or not output.is_contiguous()
    ):
        return original(input, output, swiglu_limit)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_moe

    flydsl_moe.shared_activation(input, output, swiglu_limit)
    _mark_stage(stage_prefix + "shared expert clamped SwiGLU", decoder.layer_id)
    return None


def around_shared_mlp(
    original, mlp, x, forward_batch=None, gemm_output_zero_allocator=None,
    input_quant_args=None, gateup_pre_quant=None,
):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if (
        decoder is None or mlp is not getattr(decoder.mlp, "shared_experts", None)
        or mlp.swiglu_limit != 10.0 or mlp.use_fused_clamp_act_mul
        or input_quant_args is not None or gateup_pre_quant is not None
        or not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] not in token_counts or x.shape[1] != 5120
    ):
        return original(mlp, x, forward_batch, gemm_output_zero_allocator, input_quant_args, gateup_pre_quant)
    gate = mlp.gate_up_proj
    channels = gate.output_size_per_partition
    if (
        channels not in (576, 4608) or gate.bias is not None or gate.gather_output
        or mlp.down_proj.weight.dtype != torch.int8
    ):
        return original(mlp, x, forward_batch, gemm_output_zero_allocator, input_quant_args, gateup_pre_quant)
    packed = _channel_int8_weights(gate.scheme, gate, x, channels, 5120, token_counts=token_counts)
    if packed is None:
        return original(mlp, x, forward_batch, gemm_output_zero_allocator, input_quant_args, gateup_pre_quant)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_front

    activated = flydsl_front.project_shared_activation(x, *packed)
    _mark_stage(stage_prefix + "W8A8 shared gate/up", decoder.layer_id)
    _mark_stage(stage_prefix + "shared expert clamped SwiGLU", decoder.layer_id)
    _mark_stage(stage_prefix + "fused shared gate/up and SwiGLU", decoder.layer_id)
    return mlp.down_proj(activated)[0]


def around_shared_merge(original, experts, routed, shared, routed_scaling_factor):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if (
        decoder is None or experts is not decoder.mlp.experts
        or not getattr(experts, "is_hcu_w4a8_triton_converted", False)
        or routed.ndim != 2 or routed.shape[0] not in token_counts or routed.shape[1] != 5120 or shared is None or shared.shape != routed.shape
        or routed.dtype != torch.bfloat16 or shared.dtype != routed.dtype or shared.device != routed.device
        or not routed.is_contiguous() or not shared.is_contiguous()
    ):
        return original(experts, routed, shared, routed_scaling_factor)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_moe

    result = flydsl_moe.add_expert_output_(routed, shared)
    _mark_stage(stage_prefix + "routed and shared expert add", decoder.layer_id)
    return result


def around_deepep_merge(original, moe, hidden_states, forward_batch, input_ids_global=None):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph
    from sglang.srt.models import deepseek_v2 as native

    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if (
        decoder is None or moe is not decoder.mlp or not getattr(moe.experts, "use_hcu_w4a8_reference", False)
        or hidden_states.ndim != 2 or hidden_states.shape[0] not in token_counts or hidden_states.shape[1] != 5120
        or hidden_states.dtype != torch.bfloat16 or (moe.is_nextn and stage_prefix != "DSPARK draft ")
        or getattr(moe, "is_hash", False) or moe.num_fused_shared_experts != 0
        or moe.shared_experts is None or moe._fuse_shared_experts_inside_sbo or native._use_aiter
        or native.envs.SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO.get()
        or is_in_breakable_cuda_graph()
    ):
        return original(moe, hidden_states, forward_batch, input_ids_global)

    logits = moe.gate(hidden_states, forward_batch=forward_batch)
    current = torch.cuda.current_stream(hidden_states.device)
    if moe.alt_stream is None:
        shared = moe._forward_shared_experts(hidden_states)
    else:
        moe.alt_stream.wait_stream(current)
        with torch.cuda.stream(moe.alt_stream):
            shared = moe._forward_shared_experts(hidden_states)
            shared.record_stream(moe.alt_stream)
            event = moe.alt_stream.record_event()
    valid = forward_batch.moe_num_token_non_padded()
    if moe.gate.e_score_correction_bias_vl is not None:
        topk = native.vision_topk(moe, logits, input_ids_global, num_token_non_padded=valid)
    else:
        topk = moe.topk(
            hidden_states, logits, num_token_non_padded=valid,
            expert_location_dispatch_info=(
                None if moe.is_nextn else native.ExpertLocationDispatchInfo.init_new(layer_id=moe.layer_id)
            ),
        )
    transport = _decode_ep_transport.get()
    if transport is not None and torch.cuda.is_current_stream_capturing():
        routed = _run_ep_transport(transport, moe.experts, hidden_states, topk, decoder.layer_id)
    else:
        routed = moe.experts(hidden_states=hidden_states, topk_output=topk)
    if moe.alt_stream is not None:
        current.wait_event(event)
    scale = 1.0 if moe.experts.should_fuse_routed_scaling_factor_in_topk else moe.routed_scaling_factor
    if (
        shared.shape != routed.shape or shared.dtype != torch.bfloat16 or routed.dtype != shared.dtype
        or shared.device != routed.device or not shared.is_contiguous() or not routed.is_contiguous()
    ):
        return shared.add_(routed, alpha=scale)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_moe

    result = flydsl_moe.add_expert_output_(shared, routed, scale)
    _mark_stage(stage_prefix + "routed and shared expert add", decoder.layer_id)
    return result


def _run_ep_transport(transport, experts, hidden, topk, layer_id):
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLDispatchOutput
    ids, weights = topk.topk_ids, topk.topk_weights
    if (
        experts.num_experts != transport.experts * transport.ranks or experts.num_local_experts != transport.experts
        or experts.moe_ep_rank != transport.rank or experts.moe_tp_size != 1
        or ids.shape != (hidden.shape[0], transport.topk) or weights.shape != ids.shape
        or ids.dtype not in (torch.int32, torch.int64) or weights.dtype != torch.float32
        or not all(t.is_contiguous() and t.device == transport.device for t in (hidden, ids, weights))
    ):
        raise RuntimeError(f"DeepSeek gfx938 EP transport received an unsupported layout in layer {layer_id}")
    packed, scales, counts, placement = transport.dispatch(hidden, ids)
    get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(counts)
    dispatch = DeepEPLLDispatchOutput(packed, scales, ids, weights, counts, packed.shape[1])
    token = _decode_experts.set(experts)
    try:
        projected = experts.forward_groupgemm_w4a8_marlin_masked(dispatch)
    finally:
        _decode_experts.reset(token)
    result = transport.combine(projected, weights, placement)
    prefix = _verify_stage_prefix(transport) if transport.verify_width else ""
    stage = prefix + "EP8 dispatch and combine"
    _mark_stage(stage, layer_id)
    return result


def around_verify_experts(original, layer, hidden_states, topk_output):
    transport = _verify_ep_transport.get()
    if (
        transport is None or not getattr(layer, "use_hcu_w4a8_reference", False)
        or layer.deprecate_flag or layer.num_fused_shared_experts != 0
        or hidden_states.shape[0] not in transport.capture_rows or hidden_states.shape[1:] != (5120,)
        or hidden_states.dtype != torch.bfloat16
    ):
        return original(layer, hidden_states, topk_output)
    return _run_ep_transport(transport, layer, hidden_states, topk_output, layer.layer_id)


def around_dspark_greedy_accept(
    original, *, candidates, target_logits, verify_num_draft_tokens, cutoff_verify_lens=None, fused_argmax=False,
):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ragged_verify import RaggedVerifyMode, read_ragged_verify_mode

    if (
        target_logits is None or cutoff_verify_lens is not None or not fused_argmax or verify_num_draft_tokens not in (5, 6)
        or candidates.shape not in ((1, verify_num_draft_tokens), (2, verify_num_draft_tokens))
        or candidates.dtype != torch.int64
        or target_logits.shape != (candidates.numel(), 129280) or target_logits.dtype != torch.float32
        or not (candidates.is_contiguous() and target_logits.is_contiguous())
        or candidates.device != target_logits.device or not target_logits.is_cuda or not _on_gfx938(target_logits.device)
        or get_parallel().attn_dp_size != 8 or read_ragged_verify_mode() != RaggedVerifyMode.STATIC
    ):
        return original(
            candidates=candidates, target_logits=target_logits, verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens, fused_argmax=fused_argmax,
        )
    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_sampler

    result = flydsl_sampler.verify_greedy(candidates, target_logits, fused_argmax=fused_argmax)
    _mark_stage("DSPARK greedy accept and bonus", 0)
    return result


def _dspark_static_ep8_tensor(tensor):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ragged_verify import RaggedVerifyMode, read_ragged_verify_mode

    return (tensor.is_cuda and _on_gfx938(tensor.device) and get_parallel().attn_dp_size == 8
            and read_ragged_verify_mode() == RaggedVerifyMode.STATIC)


def around_finalize_accept(original, *, correct_len, cap_trim_lens, prefix_lens):
    from sglang.kernels.ops.speculative.dspark.dspark_accept import FinalizeAcceptLensResult

    if (
        correct_len.shape not in ((1,), (2,)) or not _dspark_static_ep8_tensor(correct_len)
        or not all(t.shape == correct_len.shape and t.device == correct_len.device and t.is_contiguous()
                   and t.dtype in (torch.int32, torch.int64) for t in (correct_len, cap_trim_lens, prefix_lens))
    ):
        return original(correct_len=correct_len, cap_trim_lens=cap_trim_lens, prefix_lens=prefix_lens)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_sampler

    commit, length, trim = flydsl_sampler.finalize_accept(correct_len, cap_trim_lens, prefix_lens)
    _mark_stage("DSPARK accepted lengths", 0)
    return FinalizeAcceptLensResult(commit_lens=commit, new_seq_lens=length, cap_trim_lens=trim)


def around_finalize_accept_class(original, cls, **args):
    return around_finalize_accept(lambda **kwargs: original(cls, **kwargs), **args)


def around_out_tokens(original, cls, *, draft_tokens, correct_len, bonus, verify_num_draft_tokens, gamma):
    if (
        verify_num_draft_tokens not in (5, 6) or gamma != verify_num_draft_tokens - 1
        or draft_tokens.shape not in ((1, gamma), (2, gamma)) or not _dspark_static_ep8_tensor(draft_tokens)
        or correct_len.shape != bonus.shape or correct_len.shape != draft_tokens.shape[:1]
        or correct_len.dtype not in (torch.int32, torch.int64) or bonus.dtype != draft_tokens.dtype
        or bonus.dtype != torch.int64
        or not all(t.device == draft_tokens.device and t.is_contiguous() for t in (draft_tokens, correct_len, bonus))
    ):
        return original(cls, draft_tokens=draft_tokens, correct_len=correct_len, bonus=bonus,
                        verify_num_draft_tokens=verify_num_draft_tokens, gamma=gamma)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_sampler

    result = flydsl_sampler.finalize_tokens(draft_tokens, correct_len, bonus, verify_num_draft_tokens)
    _mark_stage("DSPARK accepted output tokens", 0)
    return result


def around_commit_layout(original, cls, *, req_pool_indices, req_to_token, prefix_lens, block_pos_offsets,
                         full_to_swa_mapping, commit_lens, stride):
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import CommitInjectLayoutResult

    slots = req_pool_indices
    if (
        stride not in (5, 6) or slots.shape not in ((1,), (2,)) or not _dspark_static_ep8_tensor(slots)
        or prefix_lens.shape != slots.shape or commit_lens.shape != slots.shape
        or req_to_token.ndim != 2 or req_to_token.numel() >= 2**31
        or block_pos_offsets.ndim != 1 or block_pos_offsets.numel() < stride
        or full_to_swa_mapping.ndim != 1 or full_to_swa_mapping.numel() >= 2**31
        or not all(t.device == slots.device and t.dtype in (torch.int32, torch.int64) and t.is_contiguous()
                   for t in (slots, req_to_token, prefix_lens, block_pos_offsets, full_to_swa_mapping, commit_lens))
    ):
        return original(cls, req_pool_indices=slots, req_to_token=req_to_token, prefix_lens=prefix_lens,
                        block_pos_offsets=block_pos_offsets, full_to_swa_mapping=full_to_swa_mapping,
                        commit_lens=commit_lens, stride=stride)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_sampler

    loc, pos = flydsl_sampler.commit_layout(slots, req_to_token, prefix_lens, block_pos_offsets,
                                           full_to_swa_mapping, commit_lens, stride)
    _mark_stage("DSPARK accepted KV locations", 0)
    return CommitInjectLayoutResult(swa_loc=loc, positions=pos)


def around_index_head_weights(original, indexer, x):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if decoder is not None and indexer is getattr(decoder.self_attn, "indexer", None):
        from sgl_amd_mono.deepseek_v41.gfx938.runner import prepared_index_query

        prepared = prepared_index_query.get()
        if prepared is not None and x is prepared.hidden:
            _mark_stage("K1 indexer head weights", decoder.layer_id)
            return prepared.heads
        weight = indexer.weights_proj.weight
        if (
            x.ndim == 2 and x.shape[0] in token_counts and x.shape[1] == 5120 and weight.shape == (32, 5120)
            and x.device == weight.device and x.dtype == weight.dtype == torch.bfloat16
            and x.is_contiguous() and weight.is_contiguous()
        ):
            from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

            result = flydsl_output.project_bf16(x, weight)
            _mark_stage(stage_prefix + "BF16 indexer head weights", decoder.layer_id)
            return result
    return original(indexer, x)


def around_index_key_projection(original, indexer, latent):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if decoder is not None and indexer is getattr(decoder.self_attn, "indexer", None):
        weight = indexer.wk.weight
        if (
            latent.ndim == 2 and latent.shape[0] in token_counts and latent.shape[1] == 512 and weight.shape == (128, 512)
            and latent.device == weight.device and latent.dtype == weight.dtype == torch.bfloat16
            and latent.is_contiguous() and weight.is_contiguous() and indexer.wk.bias is None
        ):
            from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output

            result = flydsl_output.project_dense_bf16(latent, weight)
            _mark_stage(stage_prefix + "BF16 indexer key projection", decoder.layer_id)
            return result
    return original(indexer, latent)


def around_index_decode(original, backend, layer, x, q_lora, pos, req=None):
    decoder, token_counts, _ = _layer_decode_scope()
    if (
        decoder is None or layer is not decoder.self_attn or x.ndim != 2 or x.shape[0] not in token_counts or x.shape[1] != 5120
        or x.dtype != torch.bfloat16 or layer.indexer.n_local_heads != 32
        or layer.indexer.index_head_dim != 128 or pos.shape != x.shape[:1]
        or pos.dtype not in (torch.int32, torch.int64) or not pos.is_contiguous()
        or layer.freqs_cis.dtype != torch.complex64 or layer.freqs_cis.shape[-1] != 32
        or not layer.freqs_cis.is_contiguous()
    ):
        return original(backend, layer, x, q_lora, pos, req)
    token = _decode_index_packing.set(True)
    try:
        return original(backend, layer, x, q_lora, pos, req)
    finally:
        _decode_index_packing.reset(token)


def around_index_pack_support(original):
    return _decode_index_packing.get() or original()


def around_index_query_pack(original, input, freqs_cis, positions, head_weights, weight_scale):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if (
        decoder is None or input.ndim != 3 or input.shape[0] not in token_counts or input.shape[1:] != (32, 128)
        or input.dtype != torch.bfloat16 or head_weights.dtype != torch.bfloat16
        or head_weights.shape != input.shape[:2] or positions.shape != input.shape[:1]
        or positions.dtype not in (torch.int32, torch.int64)
        or freqs_cis.ndim != 2 or freqs_cis.shape[1] != 64 or freqs_cis.dtype != torch.float32
        or not all(t.device == input.device and t.is_contiguous() for t in (input, freqs_cis, positions, head_weights))
    ):
        return original(input, freqs_cis, positions, head_weights, weight_scale)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_index_pack
    from sgl_amd_mono.deepseek_v41.gfx938.runner import prepared_index_query

    prepared = prepared_index_query.get()
    if (prepared is not None and input.data_ptr() == prepared.query.data_ptr()
            and head_weights is prepared.heads and positions.data_ptr() == prepared.positions.data_ptr()):
        _mark_stage("K1 packed indexer query handoff", decoder.layer_id)
        return prepared.packed

    result = flydsl_index_pack.queries(input, freqs_cis, positions, head_weights, weight_scale)
    _mark_stage(stage_prefix + "indexer Q RoPE and FP4 pack", decoder.layer_id)
    return result


def around_index_key_store(original, input, norm_weight, eps, freqs_cis, positions, loc, cache, *, ratio):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if (
        decoder is None or input.ndim != 2 or input.shape[0] not in token_counts or input.shape[1] != 128 or ratio not in (1, 2)
        or input.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16 or norm_weight.shape != (128,)
        or positions.shape != input.shape[:1] or positions.dtype not in (torch.int32, torch.int64)
        or loc.shape != input.shape[:1] or loc.dtype != torch.int64
        or freqs_cis.ndim != 2 or freqs_cis.shape[1] != 64 or freqs_cis.dtype != torch.float32
        or cache.ndim != 2 or cache.shape[1] % 68 or cache.dtype != torch.uint8
        or not all(
            t.device == input.device and t.is_contiguous() for t in (input, norm_weight, freqs_cis, positions, loc, cache)
        )
    ):
        return original(input, norm_weight, eps, freqs_cis, positions, loc, cache, ratio=ratio)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_index_pack

    flydsl_index_pack.store_keys(input, norm_weight, eps, freqs_cis, positions, loc, cache, ratio)
    _mark_stage(stage_prefix + "indexer K norm, RoPE and FP4 store", decoder.layer_id)
    return None


def around_candidate_span(original):
    layer, _, _ = _layer_decode_scope()
    if layer is not None:
        cfg = layer.config
        span = getattr(cfg, "candidate_block_size", 0) * getattr(cfg, "candidate_topk_blocks", 0)
        if 0 < getattr(cfg, "max_position_embeddings", 0) <= span:
            return True
    return original()


def around_index_topk(
    original, logits, metadata, page_indices, raw_indices=None, candidate_mask=None, *, rows=None, topk_metadata=None,
):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    if decoder is not None and candidate_mask is None and rows is None and topk_metadata is None:
        lens = metadata.compressed_seq_lens
        table = metadata.page_table
        size = metadata.compressed_page_size
        if (
            logits.ndim == 2 and logits.shape[0] in token_counts and 0 < logits.shape[1] <= 16384
            and logits.dtype == torch.float32 and logits.stride(1) == 1
            and size > 0 and table.ndim == 2 and table.shape[1] * size >= logits.shape[1]
            and page_indices.shape == (logits.shape[0], 512) and page_indices.stride(1) == 1
            and table.shape[0] == logits.shape[0] and table.stride(1) == 1
            and lens.numel() == logits.shape[0] and lens.is_contiguous()
            and all(t.dtype == torch.int32 and t.device == logits.device for t in (lens, table, page_indices))
            and (
                raw_indices is None or (
                    raw_indices.shape == page_indices.shape and raw_indices.stride(1) == 1
                    and raw_indices.device == logits.device and raw_indices.dtype == torch.int32
                )
            )
        ):
            from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_index_topk

            flydsl_index_topk.select_paged(logits, lens, table, page_indices, raw_indices, size)
            _mark_stage(stage_prefix + "paged indexer top-512", decoder.layer_id)
            return None
    return original(logits, metadata, page_indices, raw_indices, candidate_mask, rows=rows, topk_metadata=topk_metadata)


def around_index_scores(
    original, q, k_cache, weights, context_lens, block_table, schedule, max_context_len,
    table_block_size, rows_per_request=1,
):
    decoder, token_counts, stage_prefix = _layer_decode_scope()
    transport = _verify_ep_transport.get() if _verify_layer.get() is not None else None
    row_groups = (1, transport.verify_width) if transport is not None else (1,)
    if (
        decoder is not None and rows_per_request in row_groups and table_block_size == 64
        and 0 < max_context_len <= 4096 and max_context_len % table_block_size == 0
    ):
        packed, q_scales = q
        rows = packed.shape[0]
        if (
            rows in token_counts and packed.dtype in (torch.int8, torch.uint8) and packed.shape == (rows, 1, 32, 64)
            and q_scales.shape == (rows, 1, 32) and q_scales.dtype == torch.int32
            and weights.shape == (rows, 32) and weights.dtype == torch.float32
            and k_cache.ndim == 4 and k_cache.shape[0] > 0 and k_cache.shape[1:] == (64, 1, 68)
            and k_cache.dtype == torch.uint8 and k_cache.numel() < 2**31
            and context_lens.shape in ((rows,), (rows, 1)) and context_lens.dtype == torch.int32
            and block_table.shape == (rows, max_context_len // table_block_size) and block_table.dtype == torch.int32
            and packed.is_cuda and all(
                t.device == packed.device and t.is_contiguous()
                for t in (packed, q_scales, weights, k_cache, context_lens, block_table)
            )
        ):
            from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_indexer

            logits = flydsl_indexer.paged_scores(
                packed, q_scales, k_cache, weights, context_lens, block_table, max_context_len,
            )
            _mark_stage(stage_prefix + "paged FP4 index scores", decoder.layer_id)
            return logits
    return original(
        q, k_cache, weights, context_lens, block_table, schedule, max_context_len,
        table_block_size, rows_per_request,
    )


def _is_v4_cache(cache, device):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    width = KVLayout.V4.bytes_per_token
    return (
        cache.device == device
        and cache.dtype in (torch.uint8, torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        and cache.ndim == 4
        and cache.shape[0] > 0 and cache.shape[1] > 0 and cache.shape[2:] == (1, width)
        and cache.stride(0) == KVLayout.V4.page_bytes(cache.shape[1])
        and cache.stride(0) * cache.shape[0] < 2**31
        and cache.stride(1) == width and cache.stride(-1) == 1
    )


def _is_sparse_table(indices, length, device, chunk, rows):
    return (
        indices is not None and length is not None
        and indices.dtype == length.dtype == torch.int32
        and indices.device == length.device == device
        and indices.shape[:-1] in ((rows,), (rows, 1)) and length.numel() == rows
        and indices.shape[-1] > 0 and indices.shape[-1] % chunk == 0
        and indices.is_contiguous() and length.is_contiguous()
    )


def _k2_output_weights(attn, q, token_counts):
    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_k2, flydsl_output
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_front import HIDDEN

    if (
        attn.attn_tp_size != 1 or attn.n_local_groups != flydsl_k2.GROUPS
        or attn.o_lora_rank != flydsl_output.OUTPUT_RANK
        or getattr(attn, "use_flashinfer_mxfp8_wo_b", False)
        or getattr(attn.wo_b, "bias", None) is not None
    ):
        return None
    wo_a = getattr(attn.wo_a, "weight", None)
    if (
        wo_a is None or wo_a.dtype != torch.bfloat16 or wo_a.device != q.device
        or wo_a.numel() != flydsl_k2.ABSORBED_WIDTH * flydsl_output.GROUP_WIDTH
        or not wo_a.is_contiguous()
    ):
        return None
    wo_b = attn.wo_b
    probe = q.view(q.shape[0], -1)[:, :flydsl_k2.ABSORBED_WIDTH]
    packed = _channel_int8_weights(
        getattr(wo_b, "scheme", None), wo_b, probe, HIDDEN, flydsl_k2.ABSORBED_WIDTH,
        contiguous=False, token_counts=token_counts,
    )
    if packed is None:
        return None
    return wo_a, *packed


def _k2_mhc_input(layer, residual, rows, device):
    from sglang.srt.environ import envs
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_k2 import AttentionMhc

    hc = getattr(layer, "attn_hc", None)
    boundary = getattr(layer, "local_boundary", None)
    if (
        hc is None or boundary is None or boundary.accepts_mxfp8 or not boundary.norm_fusable
        or not _usable_norm(boundary.norm, device)
        or not hc.cfg.pre_from_prev or hc.cfg.mult != 4 or hc.cfg.hidden != 5120
        or envs.SGLANG_OPT_USE_FLASHINFER_MHC.get() or envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
        or os.environ.get("AITER_MHC_POST_KERNEL", "auto") not in ("auto", "v3")
        or residual is None or residual.shape != (rows, 4, 5120)
        or residual.dtype != torch.bfloat16 or residual.device != device or not residual.is_contiguous()
        or not all(
            weight.shape == shape and weight.dtype == torch.float32 and weight.device == device and weight.is_contiguous()
            for weight, shape in ((hc.fn, (24, 20480)), (hc.scale, (3,)), (hc.base, (24,)))
        )
    ):
        return None
    return AttentionMhc(
        residual, hc.fn, hc.scale, hc.base, boundary.norm.weight,
        hc.cfg.rms_eps, hc.cfg.eps, boundary.norm.variance_epsilon, hc.cfg.sinkhorn_iters,
    )


def around_sparse_decode(original, backend, **arguments):
    from sglang.srt.layers.attention.deepseek_v4_backend import _get_logical_forward_mode

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_attention
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_front import HEAD_DIM
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_seam import WAVE

    target = _verify_layer.get()
    decoder = _decode_layer.get() or target
    mode = _get_logical_forward_mode(arguments["forward_batch"])
    if (
        decoder is None or decoder.layer_id != arguments["layer_id"]
        or not (mode.is_decode() or (target is not None and mode.is_target_verify()))
        or arguments["compress_ratio"] not in (0, 1, 2)
        or backend._dsv4_bf16_flashmla_decode or backend.head_dim_v != HEAD_DIM
    ):
        return original(backend, **arguments)

    q = arguments["q"]
    sink = arguments["attn_sink"]
    heads = decoder.self_attn.n_local_heads
    rows = q.shape[0]
    token_counts = _verify_ep_transport.get().capture_rows if target is not None else (1, 2)
    if (
        rows not in token_counts or q.shape[:-2] not in ((rows,), (rows, 1)) or q.shape[-1] != HEAD_DIM
        or q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous()
        or heads not in (8, 64) or q.shape[-2] < heads
        or sink is None or sink.dtype != torch.float32 or sink.device != q.device
        or sink.ndim != 1 or sink.numel() < heads or not sink.is_contiguous()
    ):
        return original(backend, **arguments)

    chunk = flydsl_attention.CHUNK
    swa = arguments["swa_k_cache"]
    swa_ids = arguments["swa_page_indices"]
    swa_len = arguments["swa_topk_lengths"]
    if not _is_v4_cache(swa, q.device) or not _is_sparse_table(swa_ids, swa_len, q.device, chunk, rows):
        return original(backend, **arguments)
    extra = arguments["extra_k_cache"]
    extra_ids = arguments["extra_indices"]
    extra_len = arguments["extra_topk_lengths"]
    slots = swa_ids.shape[-1]
    if extra is not None:
        if not _is_v4_cache(extra, q.device) or not _is_sparse_table(extra_ids, extra_len, q.device, chunk, rows):
            return original(backend, **arguments)
        slots += extra_ids.shape[-1]
    elif arguments["compress_ratio"] != 0:
        return original(backend, **arguments)
    if slots > WAVE * chunk:
        return original(backend, **arguments)

    # The model only consumes its local heads from the padded FlashMLA output.
    attn = decoder.self_attn
    positions, _ = _decode_rope.get()
    rope = None
    if (
        positions is not None and positions.shape == (rows,)
        and positions.device == q.device and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous() and not getattr(attn, "wo_a_fp8", False)
        and not getattr(attn, "use_fused_wo_a", False)
    ):
        from sgl_amd_mono.deepseek_v41.gfx938.flydsl_kv import NOPE, ROPE

        freqs = attn.freqs_cis
        if (
            attn.qk_rope_head_dim == ROPE and freqs.shape[-1] == ROPE // 2
            and freqs.dtype == torch.complex64 and freqs.device == q.device and freqs.is_contiguous()
        ):
            rope = torch.view_as_real(freqs).view(-1), positions.view(-1)
    transport = _verify_ep_transport.get() if target is not None else _decode_ep_transport.get()
    k2 = getattr(transport, "k2_attention", None)
    prefix = _verify_stage_prefix(transport) if target is not None else ""
    weights = _k2_output_weights(attn, q, token_counts) if k2 is not None and heads == 64 and rope is not None else None
    if weights is not None:
        mhc = _k2_mhc_input(decoder, _k2_residual.get(), rows, q.device) if getattr(transport, "k2_mhc", False) else None
        result, grouped, output, *epilog = k2.forward(
            q, swa, swa_ids, swa_len, sink, backend.softmax_scale, *weights, extra, extra_ids, extra_len,
            rope=rope, mhc=mhc,
        )
        if epilog:
            _k2_attention_mhc.set((decoder.attn_hc, mhc.residual, output, epilog[0]))
            stats_stream = decoder.hc_stats_stream
            if stats_stream is not None:
                stats_stream.wait_stream(torch.cuda.current_stream(q.device))
        _k2_attention_output.set((attn, result.data_ptr(), weights[0].data_ptr(), grouped, output))
        _mark_stage(prefix + "single-launch K2 attention back", decoder.layer_id)
    else:
        result = flydsl_attention.sparse_attention(
            q, heads, swa, swa_ids, swa_len, sink, backend.softmax_scale, extra, extra_ids, extra_len, rope=rope,
        )
    if rope is not None:
        _decode_rope.set((positions, result.data_ptr() + NOPE * result.element_size()))
        _mark_stage("sparse MLA inverse RoPE", decoder.layer_id)
    stage = prefix + "paged sparse MLA"
    _mark_stage(stage, decoder.layer_id)
    return result


def around_rope(original, q, k, freqs_cis, positions, inverse=False):
    expected_pos, rotated_ptr = _decode_rope.get()
    if (
        rotated_ptr is not None and inverse and k is None and positions is expected_pos
        and q.data_ptr() == rotated_ptr
    ):
        return None
    return original(q, k, freqs_cis, positions, inverse)


def around_draft_body(original, model, input_ids, positions, forward_batch, input_embeds=None,
                      get_embedding=False, pp_proxy_tensors=None):
    transport = _target_verify_transport(model, input_ids, forward_batch)
    if transport is None:
        return original(model, input_ids, positions, forward_batch, input_embeds, get_embedding, pp_proxy_tensors)

    token = _verify_ep_transport.set(transport)
    body_token = _verify_body.set(model)
    try:
        return original(model, input_ids, positions, forward_batch, input_embeds, get_embedding, pp_proxy_tensors)
    finally:
        _verify_body.reset(body_token)
        _verify_ep_transport.reset(token)


def around_draft_embed(original, model, input_ids):
    if model is not _verify_body.get() or model.embed_tokens is None or model.hc_mult != 4:
        return original(model, input_ids)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    token = _decode_embedding.set(model.embed_tokens)
    try:
        rows = model.embed_tokens(input_ids)
    finally:
        _decode_embedding.reset(token)
    if rows.dtype != torch.bfloat16 or rows.shape != (input_ids.numel(), 5120) or not rows.is_contiguous():
        return rows.unsqueeze(1).repeat(1, model.hc_mult, 1)
    result = flydsl_seam.broadcast(rows)
    _mark_stage("DSPARK draft mHC input broadcast", 0)
    return result


def around_draft_stage(original, layer, positions, hidden_states, forward_batch, prev_pre=None):
    from sglang.srt.models.deepseek_v4_mhc import HcState

    if _verify_ep_transport.get() is None or hidden_states.ndim != 3 or hidden_states.shape[1:] != (4, 5120):
        return original(layer, positions, hidden_states, forward_batch, prev_pre)

    def run(layer, positions, state, _, batch):
        return original(layer, positions, state.streams, batch, prev_pre)

    return around_layer(run, layer, positions, HcState(hidden_states), None, forward_batch)


def around_draft_post(original, layer, x, residual, post, comb):
    active, token_counts, prefix = _layer_decode_scope()
    if (
        active is not layer or prefix != "DSPARK draft " or x.ndim != 2 or x.shape[0] not in token_counts
        or x.shape[1] != 5120 or not layer.hc_pre_from_prev_sublayer
        or post.shape != (x.shape[0], 4) or comb.shape != (x.shape[0], 4, 4)
        or residual.shape != (x.shape[0], 4, 5120)
        or x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16
        or post.dtype != torch.float32 or comb.dtype != torch.float32
        or not all(t.device == x.device and t.is_contiguous() for t in (x, residual, post, comb))
        or os.environ.get("AITER_MHC_POST_KERNEL", "auto") not in ("auto", "v3")
    ):
        return original(layer, x, residual, post, comb)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_seam

    result, _ = flydsl_seam.post_combine_norm(x, residual, post, post, comb, None, 0.0)
    _mark_stage("DSPARK draft mHC", layer.layer_id)
    return result


def around_draft_query(original, attn, x, positions, q_out=None):
    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_front, flydsl_kv

    layer, token_counts, prefix = _layer_decode_scope()
    if (
        prefix != "DSPARK draft " or attn is not layer.self_attn or attn.n_local_heads != 64 or attn.head_dim != 512
        or not attn._use_fast_kernel or attn.rope_head_dim != 64
        or x.ndim != 2 or x.shape[0] not in token_counts or x.dtype != torch.bfloat16
        or positions.shape != x.shape[:1] or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous() or not attn.freqs_cis.is_contiguous()
        or (q_out is not None and (
            q_out.shape != (x.shape[0], 64, 512) or q_out.dtype != x.dtype or not q_out.is_contiguous()
        ))
    ):
        return original(attn, x, positions, q_out)

    q, _ = attn.wq_a(x)
    packed = _packed_query(attn, q, token_counts)
    if packed is None:
        return original(attn, x, positions, q_out)
    _, query = flydsl_front.normalize_and_project(q, attn.q_norm.weight, attn.q_norm.variance_epsilon, *packed)
    eps = attn.eps if attn.q_head_norm else None
    result = flydsl_kv.rotate_draft(query.view(-1, 64, 512), q_out, attn.freqs_cis, positions, eps)
    _mark_stage("DSPARK draft query expansion and RoPE", layer.layer_id)
    return result


def around_draft_store(original, attn, *, kv, positions, forward_batch, attn_backend, pool):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton

    layer, token_counts, prefix = _layer_decode_scope()
    if (
        prefix == "DSPARK draft " and attn is layer.self_attn and pool.kv_layout is KVLayout.V4
        and not (pool.uniform_fp8 or pool.is_bf16_attention_kv_cache or is_unified_kv_triton())
        and kv.ndim == 2 and kv.shape[0] in token_counts and kv.shape[1] == 512 and kv.dtype == torch.bfloat16
        and positions.shape == kv.shape[:1] and positions.dtype in (torch.int32, torch.int64)
        and all(t.is_contiguous() and t.device == kv.device for t in (kv, positions, attn.freqs_cis, attn.kv_norm.weight))
    ):
        loc = attn_backend.get_swa_out_cache_loc(forward_batch)
        cache = pool.get_swa_raw_buffer(attn.layer_id)
        page = pool.swa_page_size
        if (
            loc.shape == positions.shape and loc.dtype == torch.int32 and loc.is_contiguous()
            and cache.ndim == 2 and cache.shape[1] == KVLayout.V4.page_bytes(page)
            and cache.numel() < 2**31 and cache.is_contiguous() and cache.dtype == torch.uint8
        ):
            from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_kv

            flydsl_kv.store_draft(kv, attn.kv_norm.weight, attn.freqs_cis, positions, loc, cache, page, attn.eps)
            _mark_stage("DSPARK draft SWA KV write", layer.layer_id)
            return None
    return original(attn, kv=kv, positions=positions, forward_batch=forward_batch, attn_backend=attn_backend, pool=pool)


def around_draft_sampler(original, sampler, hidden_states, input_ids):
    model = sampler.model
    transport = getattr(model, "_dsv41_flydsl_ep_transport", None)
    if (
        transport is None or hidden_states.shape[0] not in transport.capture_rows
        or not torch.cuda.is_current_stream_capturing()
    ):
        return original(sampler, hidden_states, input_ids)
    token = _verify_ep_transport.set(transport)
    body_token = _verify_body.set(model)
    try:
        return original(sampler, hidden_states, input_ids)
    finally:
        _verify_body.reset(body_token)
        _verify_ep_transport.reset(token)


def around_draft_logits(original, model, hidden):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    if model is not _verify_body.get() or model.lm_head is None or not model._opt_markov_w2_tp_shard:
        return original(model, hidden)
    head = model.lm_head
    norm = model.stages[-1].norm
    if (
        hidden.ndim != 2 or hidden.shape[1] != 5120 or hidden.shape[0] not in (5, 10)
        or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
        or head.weight.shape != (129280, 5120) or head.weight.dtype != torch.bfloat16
        or not head.weight.is_contiguous() or head.weight.device != hidden.device
        or should_apply_lm_head_quant_method(head, head.quant_method) or not _usable_norm(norm, hidden.device)
    ):
        return original(model, hidden)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output, flydsl_seam

    x = flydsl_seam.combine_norm(hidden.unsqueeze(1), None, norm.weight, norm.variance_epsilon)
    logits = flydsl_output.project_dense_bf16(x, head.weight, output_fp32=model._use_fp32_lm_head)
    _mark_stage("DSPARK draft final RMSNorm and LM head", 0)
    return logits


def around_draft_markov(original, head, base_logits, *, first_prev_tokens):
    body = _verify_body.get()
    shard = head._tp_shard
    if (
        body is None or head is not body.markov_head or not head.supports_sharded_greedy
        or shard.tp_size != 1 or shard.org_vocab_start != 0 or shard.org_vocab_end != 129280
        or base_logits.shape not in ((1, 5, 129280), (2, 5, 129280)) or not base_logits.is_contiguous()
        or base_logits.dtype not in (torch.bfloat16, torch.float32)
        or first_prev_tokens.shape != base_logits.shape[:1]
        or first_prev_tokens.dtype not in (torch.int32, torch.int64)
    ):
        return original(head, base_logits, first_prev_tokens=first_prev_tokens)
    embedding, projection = head.markov_w1.weight, head.markov_w2.weight
    if not all(
        w.shape == (129280, 256) and w.device == base_logits.device and w.dtype == torch.bfloat16 and w.is_contiguous()
        for w in (embedding, projection)
    ):
        return original(head, base_logits, first_prev_tokens=first_prev_tokens)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_output, flydsl_sampler, flydsl_seam

    tokens = []
    previous = first_prev_tokens.contiguous()
    for step in range(base_logits.shape[1]):
        latent = flydsl_seam.embed(previous, embedding, 0, 129280)
        bias = flydsl_output.project_dense_bf16(latent, projection)
        previous = flydsl_sampler.greedy_markov(base_logits, bias, step)
        tokens.append(previous)
    _mark_stage("DSPARK draft Markov greedy proposals", 0)
    return torch.stack(tokens, dim=1)


def around_draft_commit(original, model, *, main_hidden, swa_loc, positions, pool):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import is_unified_kv_triton

    def native():
        return original(model, main_hidden=main_hidden, swa_loc=swa_loc, positions=positions, pool=pool)

    transport = getattr(model, "_dsv41_flydsl_ep_transport", None)
    width = transport.verify_width + int(model.sample_from_anchor) if transport is not None else 0
    commit_rows = (width, width * 2)
    if (
        transport is None or main_hidden.ndim != 2 or main_hidden.shape[0] not in commit_rows
        or main_hidden.shape[1] != 15360 or main_hidden.dtype != torch.bfloat16 or not main_hidden.is_contiguous()
        or not (_verify_commit_model.get() is model or torch.cuda.is_current_stream_capturing())
        or is_unified_kv_triton()
        or pool.kv_layout is not KVLayout.V4 or pool.uniform_fp8 or pool.is_bf16_attention_kv_cache
        or positions.shape != main_hidden.shape[:1] or swa_loc.shape != positions.shape
        or positions.dtype not in (torch.int32, torch.int64) or swa_loc.dtype not in (torch.int32, torch.int64)
        or not all(t.device == main_hidden.device and t.is_contiguous() for t in (positions, swa_loc))
    ):
        return native()
    stage0 = model.stages[0]
    weight = stage0.main_proj.weight
    norm = stage0.main_norm
    if (
        weight.shape != (5120, 15360) or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
        or weight.device != main_hidden.device or not _usable_norm(norm, main_hidden.device)
    ):
        return native()

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_front, flydsl_kv, flydsl_output, flydsl_seam

    main = flydsl_output.project_dense_bf16(main_hidden, weight)
    main = flydsl_seam.combine_norm(main.unsqueeze(1), None, norm.weight, norm.variance_epsilon)
    page = pool.swa_page_size
    sources = []
    for stage in model.stages:
        attn = stage.self_attn
        packed = _channel_int8_weights(
            getattr(attn.wkv, "scheme", None), attn.wkv, main, 512, 5120, token_counts=commit_rows,
        )
        cache = pool.get_swa_raw_buffer(attn.layer_id)
        if (
            packed is None or cache.ndim != 2 or cache.shape[1] != KVLayout.V4.page_bytes(page)
            or cache.numel() >= 2**31 or not cache.is_contiguous() or cache.dtype != torch.uint8
        ):
            return native()
        sources.append((attn, packed, cache))
    loc = swa_loc.to(torch.int32)
    for attn, packed, cache in sources:
        kv = flydsl_front.project(main, *packed)
        flydsl_kv.store_draft(kv, attn.kv_norm.weight, attn.freqs_cis, positions, loc, cache, page, attn.eps)
        _mark_stage("DSPARK committed target KV for draft", attn.layer_id)
    return None


def around_target_hidden_inject(original, injector, *, pool, target_hidden, cache_loc, positions, cache_loc_2d,
                                commit_lens, state_slot=None, final_pos=None):
    model = injector.draft_model
    transport = getattr(model, "_dsv41_flydsl_ep_transport", None)
    eligible = (
        transport is not None and cache_loc_2d is not None and commit_lens is not None
        and cache_loc_2d.ndim == 2 and cache_loc_2d.shape[0] in (1, 2)
        and cache_loc_2d.shape[1] == transport.verify_width + int(model.sample_from_anchor)
        and state_slot is None and final_pos is None and _dspark_static_ep8_tensor(target_hidden)
    )
    token = _verify_commit_model.set(model if eligible else None)
    try:
        return original(injector, pool=pool, target_hidden=target_hidden, cache_loc=cache_loc, positions=positions,
                        cache_loc_2d=cache_loc_2d, commit_lens=commit_lens, state_slot=state_slot, final_pos=final_pos)
    finally:
        _verify_commit_model.reset(token)


def around_committed_swa(original, cache_loc, full_to_swa_mapping, commit_lens, width):
    if (
        _verify_commit_model.get() is None or cache_loc.ndim != 1
        or width not in (5, 6) or commit_lens.shape not in ((1,), (2,))
        or cache_loc.numel() != commit_lens.numel() * width or full_to_swa_mapping.ndim != 1
        or full_to_swa_mapping.numel() >= 2**31
        or not all(t.device == cache_loc.device and t.dtype in (torch.int32, torch.int64) and t.is_contiguous()
                   for t in (cache_loc, full_to_swa_mapping, commit_lens))
    ):
        return original(cache_loc, full_to_swa_mapping, commit_lens, width)

    from sgl_amd_mono.deepseek_v41.gfx938 import flydsl_sampler

    result = flydsl_sampler.committed_swa(cache_loc, full_to_swa_mapping, commit_lens, width)
    _mark_stage("DSPARK accepted SWA locations", 0)
    return result


def register():
    global _registered, _verify_int4
    if _registered or os.environ.get("SGLANG_AMD_DSV41_FLYDSL_0518") != "1":
        return

    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # On this SGLang build, registry discovery imports Inkling's CUDA CUTLASS DSL.
    # Its MLIR bindings conflict with FlyDSL's bindings in the same interpreter.
    disabled_models = envs.SGLANG_DISABLED_MODEL_ARCHS.get()
    if "inkling" not in disabled_models:
        envs.SGLANG_DISABLED_MODEL_ARCHS.set(",".join((*disabled_models, "inkling")))

    import_module("sgl_amd_mono.deepseek_v41.gfx938.flydsl_seam")
    _verify_int4 = os.environ.get("SGLANG_AMD_DSV41_INT4_VERIFY") == "1"

    HookRegistry.register(
        "sglang.srt.models.deepseek_v4.DeepseekV4DecoderLayer.forward_hc_pre_from_prev",
        around_layer, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.models.deepseek_v4.DeepseekV4Model.forward", around_body, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.logits_from_body_output", around_logits, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.vocab_parallel_embedding.VocabParallelEmbedding._embed_local_shard",
        around_local_embedding, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head", around_lm_head, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.sample", around_model_sampling, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.layers.sampler.Sampler.forward", around_greedy_sampling, HookType.AROUND)
    enable_tp_reduce = os.environ.get("SGLANG_AMD_DSV41_FLYDSL_TP_REDUCE") == "1"
    enable_dp_engram = os.environ.get("SGLANG_AMD_DSV41_FLYDSL_DP_ENGRAM") == "1"
    enable_ep_transport = (
        os.environ.get("SGLANG_AMD_DSV41_MONOKERNEL") == "1"
        or os.environ.get("SGLANG_AMD_DSV41_FLYDSL_EP_TRANSPORT") == "1"
    )
    enable_verify_ep = os.environ.get("SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP") == "1"
    if enable_tp_reduce or enable_dp_engram or enable_ep_transport or enable_verify_ep:
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.init_cuda_graphs", around_graph_init, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.forward", around_runner_forward, HookType.AROUND,
        )
    if enable_verify_ep:
        HookRegistry.register("sglang.kernels.ops.layernorm.mhc.hc_broadcast", around_verify_broadcast, HookType.AROUND)
        HookRegistry.register("sglang.kernels.ops.layernorm.mhc.hc_combine", around_verify_combine, HookType.AROUND)
        HookRegistry.register("sglang.srt.layers.layernorm.RMSNorm.forward_hip", around_verify_final_norm, HookType.AROUND)
        draft_module = "sglang.srt.models.deepseek_v4_dspark."
        for name, hook in (
            ("DeepseekV4ForCausalLMDSpark.forward", around_draft_body),
            ("DeepseekV4ForCausalLMDSpark.forward_embed", around_draft_embed),
            ("DSparkV4Stage.forward", around_draft_stage),
            ("DSparkAttention._compute_q", around_draft_query),
            ("DSparkAttention._store_block_kv", around_draft_store),
            ("DeepseekV4ForCausalLMDSpark._logits_from_x_post_hc", around_draft_logits),
            ("DSparkV4MarkovHead.sample_block_greedy_fused", around_draft_markov),
            ("DeepseekV4ForCausalLMDSpark.write_target_hidden_kv", around_draft_commit),
            ("_apply_wo_a_bf16_matmul", around_wo_a),
            ("fused_rope_inplace", around_rope),
        ):
            HookRegistry.register(draft_module + name, hook, HookType.AROUND)
        HookRegistry.register("sglang.srt.models.deepseek_v4.DeepseekV4DecoderLayer.hc_post", around_draft_post, HookType.AROUND)
        HookRegistry.register("sglang.srt.layers.engram.EngramHasher.commit_after_verify", around_engram_verify_commit,
                              HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.speculative.dspark_components.dspark_draft_sampler.DsparkDraftSampler.__call__",
            around_draft_sampler, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.forward_impl", around_verify_experts, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.kernels.ops.speculative.dspark.dspark_accept.accept_greedy_triton",
            around_dspark_greedy_accept, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.speculative.dspark_components.dspark_verify.finalize_accept_lens_triton",
            around_finalize_accept, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.kernels.ops.speculative.dspark.dspark_accept.FinalizeAcceptLens.triton",
            around_finalize_accept_class, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.speculative.dspark_components.dspark_kv_inject.TargetHiddenKvInjector._inject_mla",
            around_target_hidden_inject, HookType.AROUND,
        )
        HookRegistry.register("sglang.kernels.ops.speculative.dspark.commit_swa.committed_swa_locations",
                              around_committed_swa, HookType.AROUND)
        HookRegistry.register(
            "sglang.kernels.ops.speculative.dspark.dspark_verify_window.BuildOutTokens.execute",
            around_out_tokens, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.kernels.ops.speculative.dspark.dspark_verify_window.BuildCommitInjectLayout.execute",
            around_commit_layout, HookType.AROUND,
        )
    if enable_dp_engram or enable_verify_ep:
        HookRegistry.register(
            "sglang.srt.layers.engram.EngramEmbedding._dp_sharded_lookup", around_engram_dp_lookup, HookType.AROUND,
        )
    if enable_tp_reduce:
        HookRegistry.register(
            "sglang.srt.models.deepseek_v4.MQALayer._project_wo_b", around_attn_tp_reduction, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.models.deepseek_v2.post_experts_all_reduce", around_moe_tp_reduction, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce", around_tp_all_reduce, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.engram.EngramEmbedding._reduce_owned_rows", around_engram_tp_reduction, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer.__call__",
            around_tp_logits_gather, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.logits_processor.LogitsProcessor._gather_attn_tp_logits",
            around_attn_tp_logits_gather, HookType.AROUND,
        )
    HookRegistry.register("sglang.srt.models.deepseek_v4_mhc._combine", around_combine, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.deepseek_v4_mhc._post_fusion", around_post, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.deepseek_v4_mhc._mix_stats_impl", around_mix_stats, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.deepseek_v2.MoEGate.forward", around_gate_projection, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.moe.topk.biased_topk_lightop_impl", around_biased_topk, HookType.AROUND)
    if enable_verify_ep:
        HookRegistry.register("sglang.srt.layers.moe.topk.biased_topk_jit_kernel_impl", around_biased_topk, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.layers.moe.topk._can_use_lightop_moe_gate_pad_int64_fusion",
            around_router_fused_padding, HookType.AROUND,
        )
    HookRegistry.register("sglang.srt.layers.moe.topk._topk_ids_postprocess_torch", around_route_ids, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.moe.topk._zero_topk_weights_padded_region", around_route_weights, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend._low_ratio_compress_fused",
        around_low_ratio_compress, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.models.deepseek_v4.MQALayer._forward_prepare", around_prepare, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.models.deepseek_v4.MQALayer._forward_prepare_multi_stream_hip",
        around_prepare_multi_stream, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.models.deepseek_v4.fused_rope_inplace", around_rope, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.deepseek_v4._apply_wo_a_bf16_matmul", around_wo_a, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.deepseek_v4.MQALayer._project_wo_b", around_project_wo_b, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend._forward_flash_mla_decode",
        around_sparse_decode, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w8a8_int8.CompressedTensorsW8A8Int8.apply_weights",
        around_projection, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w4a8_int8_moe.HCUCompressedTensorsW4A8Int8DynamicMoE.apply_weights",
        around_routed_weights, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.forward_groupgemm_w4a8_marlin_masked",
        around_masked_experts, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.models.deepseek_v2.silu_and_mul_clamp", around_shared_activation, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.deepseek_v2.DeepseekV2MLP.forward", around_shared_mlp, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.models.deepseek_v2.maybe_fuse_routed_scale_and_shared_add", around_shared_merge, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_deepep", around_deepep_merge, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.layers.attention.dsv4.dsv41_sparse.DeepseekV41Indexer.head_weights_raw",
        around_index_head_weights, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.dsv4.dsv41_sparse.DeepseekV41Indexer.forward_wk",
        around_index_key_projection, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend._low_ratio_index_topk_decode",
        around_index_decode, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend._supports_index_q_rope_pack",
        around_index_pack_support, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope.index_q_rope_pack_weights",
        around_index_query_pack, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope.index_k_norm_rope_pack_store",
        around_index_key_store, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend._every_request_fits", around_candidate_span, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.deepseek_v4_backend.topk_transform_paged_from_metadata",
        around_index_topk, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.attention.dsv4.lightop_indexer.paged_mqa_logits_fp4",
        around_index_scores, HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.layers.engram.Engram.forward", around_engram, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.engram.engram_gate", around_engram_gate, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.engram.EngramEmbedding._owned_rows", around_engram_lookup, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.engram.EngramHasher.forward", around_engram_hash, HookType.AROUND)
    _registered = True
