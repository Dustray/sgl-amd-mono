# SPDX-License-Identifier: Apache-2.0
"""SGLang DTK hooks for the gfx938 channel INT4 routed MoE."""

import logging
import os
from contextvars import ContextVar

import torch

from sgl_amd_mono.deepseek_v41.gfx938 import moe

_registered = False
_decode = ContextVar("dsv41_int4_gfx938_decode", default=False)
_verify = False
logger = logging.getLogger(__name__)


def around_model_forward(original, model, input_ids, positions, forward_batch, *args, **kwargs):
    enabled = (
        model.config.model_type == "deepseek_v41"
        and model.vision is None
        and model.tp_size == 8
        and forward_batch.forward_mode.is_decode()
        and input_ids.shape == (1,)
        and input_ids.is_cuda
        and moe.on_gfx938(input_ids.device)
    )
    token = _decode.set(enabled)
    try:
        return original(model, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _decode.reset(token)


def _supports(layer, config, dispatch):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if (
        not isinstance(dispatch, StandardDispatchOutput)
        or not isinstance(dispatch.topk_output, StandardTopKOutput)
        or dispatch.hidden_states_scale is not None
        or dispatch.hidden_states_pre_quant is not None
        or is_batch_invariant_mode_enabled()
    ):
        return False
    if (
        not getattr(layer, "is_hcu_w4a8_triton_converted", False)
        or layer.moe_tp_size != 8
        or layer.moe_ep_size != 1
        or config.num_experts != moe.EXPERTS
        or config.num_local_experts != moe.EXPERTS
        or config.activation != "silu"
        or config.swiglu_limit != 10.0
        or not config.is_gated
        or config.no_combine
        or config.apply_router_weight_on_input
        or config.gemm1_alpha is not None
        or config.gemm1_clamp_limit is not None
    ):
        return False
    x = dispatch.hidden_states
    weights, ids, _ = dispatch.topk_output
    tensors = (
        (x, torch.bfloat16, (1, moe.HIDDEN)),
        (ids, torch.int32, (1, moe.TOP_K)),
        (weights, torch.float32, (1, moe.TOP_K)),
        (layer.w13_weight_packed, torch.uint8, (moe.EXPERTS, 2 * moe.INTERMEDIATE, moe.HIDDEN // 2)),
        (layer.w2_weight_packed, torch.uint8, (moe.EXPERTS, moe.HIDDEN, moe.INTERMEDIATE // 2)),
        (layer.w13_weight_scale, torch.float32, (moe.EXPERTS, 2 * moe.INTERMEDIATE, 1)),
        (layer.w2_weight_scale, torch.float32, (moe.EXPERTS, moe.HIDDEN, 1)),
    )
    return all(
        t.dtype == dtype and t.shape == shape and t.device == x.device and t.is_contiguous()
        for t, dtype, shape in tensors
    )


def around_apply_weights(original, scheme, layer, dispatch_output):
    if not _decode.get():
        return original(scheme, layer, dispatch_output)
    return apply_routed_weights(original, scheme, layer, dispatch_output, moe.routed_moe, verify=_verify)


def apply_routed_weights(original, scheme, layer, dispatch_output, route, *, verify):
    if not (
        scheme.runner_backend.is_triton()
        and _supports(layer, scheme.moe_runner_config, dispatch_output)
    ):
        return original(scheme, layer, dispatch_output)

    from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.runtime_context import get_parallel

    config = scheme.moe_runner_config
    x = dispatch_output.hidden_states
    weights, ids, _ = dispatch_output.topk_output
    capturing = torch.cuda.is_current_stream_capturing()
    reference = None
    if verify and not capturing:
        native_dispatch = dispatch_output._replace(hidden_states=x.clone())
        reference = original(scheme, layer, native_dispatch).hidden_states
    if config.inplace:
        out = x
    else:
        with use_symmetric_memory(get_parallel().tp_group, disabled=not is_allocation_symmetric()):
            out = torch.empty_like(x)
    scale = 1.0 if config.routed_scaling_factor is None else config.routed_scaling_factor
    route(
        x, ids, weights, layer.w13_weight_packed, layer.w2_weight_packed,
        layer.w13_weight_scale, layer.w2_weight_scale, out=out, scale=scale,
    )
    if reference is not None:
        if not torch.equal(out.view(torch.int16), reference.view(torch.int16)):
            error = (out.float() - reference.float()).abs().max().item()
            raise RuntimeError(f"gfx938 INT4 routed MoE differs at layer {config.layer_id}, max_abs={error}")
        if not getattr(scheme, "_dsv41_int4_mono_verified", False):
            logger.info("gfx938 channel INT4 routed MoE bitwise shadow passed (layer %s)", config.layer_id)
            scheme._dsv41_int4_mono_verified = True
    logged = "_dsv41_int4_mono_graph_logged" if capturing else "_dsv41_int4_mono_logged"
    if not getattr(scheme, logged, False):
        logger.info(
            "gfx938 channel INT4 routed MoE active (layer %s, graph_capture=%s)",
            config.layer_id, capturing,
        )
        setattr(scheme, logged, True)
    return StandardCombineInput(hidden_states=out)


def register():
    global _registered, _verify
    if _registered or os.environ.get("SGLANG_AMD_DSV41_INT4_MONO_0518") != "1":
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import get_bool_env_var

    if not get_bool_env_var("SGLANG_USE_LIGHTOP") or any(
        get_bool_env_var(name) for name in ("SGLANG_USE_AITER", "SGLANG_ROCM_USE_AITER_MOE")
    ):
        raise RuntimeError("gfx938 channel INT4 routed MoE needs the DTK Triton/LightOp policy")

    _verify = os.environ.get("SGLANG_AMD_DSV41_INT4_VERIFY") == "1"
    HookRegistry.register(
        "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.forward",
        around_model_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.compressed_tensors.schemes."
        "compressed_tensors_w4a8_int8_moe.HCUCompressedTensorsW4A8Int8DynamicMoE.apply_weights",
        around_apply_weights,
        HookType.AROUND,
    )
    _registered = True
