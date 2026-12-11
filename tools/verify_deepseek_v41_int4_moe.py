#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare gfx938 routed MoE with DTK Triton using real INT4 checkpoint slices."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["SGLANG_USE_AITER"] = "0"
os.environ["SGLANG_ROCM_USE_AITER_MOE"] = "0"
os.environ["SGLANG_USE_LIGHTOP"] = "1"
os.environ["SGLANG_USE_INT4_W4A8"] = "1"
os.environ["SGLANG_OPT_SWIGLU_CLAMP_FUSION"] = "false"
os.environ["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"

import torch
from safetensors import safe_open

from sgl_amd_mono.deepseek_v41.gfx938.moe import EXPERTS, HIDDEN, INTERMEDIATE, load_moe

EXPERT_IDS = (0, 4, 32, 71, 192, 383)
MODEL = Path("/dsv41flash/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8")


def load_slice(model, weight_map, layer, rank, device):
    h, n = HIDDEN, INTERMEDIATE
    w13 = torch.empty((EXPERTS, 2 * n, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.empty((EXPERTS, h, n // 2), dtype=torch.uint8, device=device)
    s13 = torch.empty((EXPERTS, 2 * n, 1), dtype=torch.float32, device=device)
    s2 = torch.empty((EXPERTS, h, 1), dtype=torch.float32, device=device)
    start, end = rank * n, (rank + 1) * n

    def read(expert, projection, suffix, index):
        name = f"layers.{layer}.ffn.experts.{expert}.{projection}.{suffix}"
        with safe_open(model / weight_map[name], framework="pt", device="cpu") as shard:
            return shard.get_slice(name)[index].contiguous()

    for expert in EXPERT_IDS:
        for i, projection in enumerate(("w1", "w3")):
            dest = slice(i * n, (i + 1) * n)
            w13[expert, dest].copy_(
                read(expert, projection, "weight_packed", slice(start, end)).view(torch.uint8)
            )
            s13[expert, dest].copy_(
                read(expert, projection, "weight_scale", slice(start, end))
            )
        w2[expert].copy_(
            read(expert, "w2", "weight_packed", (slice(None), slice(start // 8, end // 8)))
            .view(torch.uint8)
        )
        s2[expert].copy_(read(expert, "w2", "weight_scale", slice(None)))
    return SimpleNamespace(
        is_hcu_w4a8_triton_converted=True, moe_tp_size=8, moe_ep_size=1,
        w13_weight_packed=w13, w2_weight_packed=w2, w13_weight_scale=s13, w2_weight_scale=s2,
    )


@torch.inference_mode()
def verify(args):
    backend = "flydsl" if args.flydsl else "int4"
    os.environ["SGLANG_PLUGINS"] = f"sgl_amd_mono_dsv41_{backend}_0518"
    os.environ["SGLANG_AMD_DSV41_FLYDSL_0518"] = "1" if args.flydsl else "0"
    os.environ["SGLANG_AMD_DSV41_INT4_MONO_0518"] = "0" if args.flydsl else "1"
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_int8_moe import (
        HCUCompressedTensorsW4A8Int8DynamicMoE,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import prepare_server_args

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _decode_layer
    from sgl_amd_mono_0518.deepseek_v41_int4 import around_model_forward

    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    load_plugins()
    if not args.flydsl:
        load_moe()
    server_args = prepare_server_args([
        "--model-path", str(args.model_path), "--quantization", "compressed-tensors",
        "--tp-size", "8", "--context-length", "4096", "--moe-runner-backend", "triton",
        "--trust-remote-code", "--json-model-override-args",
        '{"vision_n_layers":0,"max_position_embeddings":4096}',
    ])
    server_args.resolve_once()
    publish(server_args, role="scheduler")
    initialize_moe_config()

    weight_map = json.loads((args.model_path / "model.safetensors.index.json").read_text())["weight_map"]
    fake_model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"), vision=None, tp_size=8)
    input_ids = torch.zeros((1,), device=device, dtype=torch.int64)
    rng = torch.Generator(device=device).manual_seed(42)
    reports = []
    for layer in args.layers:
        for rank in args.ranks:
            experts = load_slice(args.model_path, weight_map, layer, rank, device)
            scheme = HCUCompressedTensorsW4A8Int8DynamicMoE.__new__(HCUCompressedTensorsW4A8Int8DynamicMoE)
            scheme.create_moe_runner(experts, MoeRunnerConfig(
                num_experts=EXPERTS, num_local_experts=EXPERTS, layer_id=layer,
                inplace=True, swiglu_limit=10.0, layer=experts,
                routed_scaling_factor=1.5 if rank == 7 else None,
            ))
            x = torch.empty((1, HIDDEN), device=device, dtype=torch.bfloat16)
            ids = torch.empty((1, len(EXPERT_IDS)), device=device, dtype=torch.int32)
            weights = torch.empty_like(ids, dtype=torch.float32)
            decoder = SimpleNamespace(layer_id=layer, mlp=SimpleNamespace(experts=experts))

            def run(mode, states):
                topk = StandardTopKOutput(weights, ids, None)
                dispatch = StandardDispatchOutput(states, None, topk)
                if args.flydsl:
                    token = _decode_layer.set(decoder if mode.is_decode() else None)
                    try:
                        return scheme.apply_weights(experts, dispatch).hidden_states
                    finally:
                        _decode_layer.reset(token)
                return around_model_forward(
                    lambda *_: scheme.apply_weights(experts, dispatch).hidden_states,
                    fake_model, input_ids, input_ids, SimpleNamespace(forward_mode=mode),
                )

            graph = torch.cuda.CUDAGraph()
            for case, amplitude in enumerate((0.0, 0.1, 1.0, 4.0, 10.0)):
                permutation = torch.randperm(len(EXPERT_IDS), generator=rng, device=device)
                ids.copy_(torch.tensor(EXPERT_IDS, device=device, dtype=torch.int32)[permutation])
                weights.copy_(torch.rand(weights.shape, device=device, generator=rng).softmax(-1))
                states = torch.randn(x.shape, device=device, dtype=x.dtype, generator=rng) * amplitude
                ref = run(ForwardMode.EXTEND, states.clone())
                eager = run(ForwardMode.DECODE, states.clone())
                assert scheme._dsv41_int4_mono_logged
                if case == 0:
                    x.copy_(states)
                    with torch.cuda.graph(graph):
                        run(ForwardMode.DECODE, x)
                    assert scheme._dsv41_int4_mono_graph_logged
                x.copy_(states)
                graph.replay()
                assert torch.equal(eager, x), (layer, rank, case, "graph mismatch")
                diff = eager.float() - ref.float()
                metrics = {
                    "layer": layer, "rank": rank, "amplitude": amplitude,
                    "bit_equal": torch.equal(eager, ref),
                    "max_abs": diff.abs().max().item(),
                    "nrmse": (diff.norm() / ref.float().norm().clamp_min(1e-12)).item(),
                }
                reports.append(metrics)
                print(json.dumps(metrics), flush=True)
                assert metrics["bit_equal"], metrics
            if args.timing:
                from tools.verify_deepseek_v41_flydsl import graph_time

                def timed(mode):
                    x.copy_(states)
                    return run(mode, x)

                reports[-1]["graph_us"] = [
                    graph_time(lambda: timed(ForwardMode.EXTEND)),
                    graph_time(lambda: timed(ForwardMode.DECODE)),
                ]
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 20, 39])
    parser.add_argument("--ranks", type=int, nargs="+", choices=range(8), default=[0, 7])
    parser.add_argument("--flydsl", action="store_true", help="check the registered FlyDSL decode path")
    parser.add_argument("--timing", action="store_true", help="also time matching Graph captures")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = verify(args)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
