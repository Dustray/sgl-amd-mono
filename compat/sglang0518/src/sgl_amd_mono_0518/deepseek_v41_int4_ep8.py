# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx938 DeepEP low-latency projections on DTK SGLang 0.5.18."""

import logging
import os

import torch

from sgl_amd_mono.deepseek_v41.gfx938 import ep8, moe

_registered = False
logger = logging.getLogger(__name__)


def _supported(layer, dispatch, w13, w2, local_experts):
    from sglang.srt.layers.moe.ep_moe.layer import _use_w4a8_masked_hipc

    x = dispatch.hidden_states
    sx = dispatch.hidden_states_scale
    mask = dispatch.masked_m
    if x.ndim != 3 or not x.is_cuda or not moe.on_gfx938(x.device):
        return False
    experts, capacity, hidden = x.shape
    inner = ep8.INTERMEDIATE
    return (
        _use_w4a8_masked_hipc
        and layer.moe_ep_size == 8
        and layer.moe_tp_size == 1
        and layer.moe_runner_config.activation == "silu"
        and layer.moe_runner_config.swiglu_limit == 10.0
        and getattr(layer, "w4a8_ll_padded_intermediate_size", None) == inner
        and experts == local_experts
        and 0 < capacity <= 256
        and hidden == ep8.HIDDEN
        and all(
            tensor is not None and tensor.dtype == dtype and tensor.shape == shape
            and tensor.is_contiguous() and tensor.device == x.device
            for tensor, dtype, shape in (
                (x, torch.int8, (experts, capacity, hidden)),
                (sx, torch.float32, (experts, capacity, 1)),
                (mask, torch.int32, (experts,)),
                (w13, torch.int8, (experts, 2 * inner, hidden // 2)),
                (w2, torch.int8, (experts, hidden, inner // 2)),
                (layer.w13_weight_scale, torch.float32, (experts, 2 * inner, 1)),
                (layer.w2_weight_scale, torch.float32, (experts, hidden, 1)),
            )
        )
    )


def around_masked_moe(original, layer, dispatch_output):
    return apply_masked_moe(original, layer, dispatch_output, ep8.project)


def apply_masked_moe(original, layer, dispatch_output, project, *, activate=None, local_experts=48, fused=None):
    if not getattr(layer, "use_hcu_w4a8_reference", False):
        return original(layer, dispatch_output)
    w13 = getattr(layer, "w13_weight_low_latency", layer.w13_weight)
    w2 = getattr(layer, "w2_weight_low_latency", layer.w2_weight)
    if not _supported(layer, dispatch_output, w13, w2, local_experts):
        return original(layer, dispatch_output)

    x = dispatch_output.hidden_states
    mask = dispatch_output.masked_m
    if fused is not None:
        output = fused(
            x, dispatch_output.hidden_states_scale, w13, layer.w13_weight_scale, w2, layer.w2_weight_scale, mask,
        )
    else:
        gate_up = project(x, dispatch_output.hidden_states_scale, w13, layer.w13_weight_scale, mask)
        if activate is None:
            from lightop import fuse_silu_mul_clamp_quant_ep

            a2, a2_scale = fuse_silu_mul_clamp_quant_ep(
                input=gate_up, limit=10.0, mask_m=mask,
                expect_m=min(x.shape[1], dispatch_output.expected_m),
            )
        else:
            a2, a2_scale = activate(gate_up, mask)
        del gate_up
        output = project(a2, a2_scale, w2, layer.w2_weight_scale, mask)
    capturing = torch.cuda.is_current_stream_capturing()
    logged = "_dsv41_ep8_graph_logged" if capturing else "_dsv41_ep8_eager_logged"
    if not getattr(layer, logged, False):
        logger.info(
            "gfx938 INT4 EP8 projections active (layer %s, experts=%s, graph_capture=%s)",
            layer.moe_runner_config.layer_id, x.shape[0], capturing,
        )
        setattr(layer, logged, True)
    return output


def around_hipc(original, activations, weights, output, masked_m, expected_m):
    # This DTK DeepGEMM writes output and returns tile metadata. The SGLang
    # wrapper declares a Tensor return, with output as its fake implementation.
    original(activations, weights, output, masked_m, expected_m)
    return output


def register():
    global _registered
    mono = os.environ.get("SGLANG_AMD_DSV41_INT4_EP8_0518") == "1"
    hipc = os.environ.get("SGLANG_AMD_DSV41_HIPC_COMPAT_0518") == "1"
    if _registered or not (mono or hipc):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if hipc:
        HookRegistry.register(
            "sglang.srt.layers.moe.ep_moe.layer.m_grouped_w4a8_gemm_nt_masked_hipc",
            around_hipc, HookType.AROUND,
        )
    if mono:
        HookRegistry.register(
            "sglang.srt.layers.moe.ep_moe.layer.DeepEPMoE.forward_groupgemm_w4a8_marlin_masked",
            around_masked_moe, HookType.AROUND,
        )
    _registered = True
