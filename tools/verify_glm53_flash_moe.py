#!/usr/bin/env python3
"""Verify packed nine-expert GPU execution against the frozen serial kernels."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936 import reference
from sgl_amd_mono.glm53_flash.gfx936.program import Program
from sgl_amd_mono.glm53_flash.gfx936.runtime import Experts, route
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint
from tools.benchmark_glm53_flash_kernels import legacy_program, timing
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def verify(args, report):
    report["gpu_usage_before"] = require_idle()
    current = Program(args.device, args.output.parent, activation_quantization="fp8")
    old = legacy_program(args.device, args.output.parent, args.baseline_binary)
    report["compiled_program"] = current.manifest

    def compare(name, actual, expected):
        check = {"name": name, **metrics(actual, expected)}
        check["accepted"] = check["finite"] and check["bit_equal"]
        report["checks"].append(check)
        if not check["accepted"]:
            raise RuntimeError(f"Grouped-expert mismatch: {check}")

    for rank in args.ranks:
        with Checkpoint(
            args.model_path, rank, read_backend="numpy", cache_readers=True
        ) as checkpoint:
            for layer in args.layers:
                experts = Experts(
                    checkpoint, layer, current.device, packed=args.pack_weights
                )
                for case in range(4):
                    torch.manual_seed(42 + rank * 100 + layer * 10 + case)
                    x = torch.randn(
                        1, 4096, dtype=torch.bfloat16, device=current.device
                    ) * (0.1 if case < 2 else 3.0)
                    if case == 3:
                        x.zero_()
                    indices, weights = route(x, experts.router, experts.bias)
                    ids = [288, *indices[0].cpu().tolist()]
                    reference_weights = [experts.expert(expert) for expert in ids]

                    def serial(details=False):
                        gates, ups, activated, downs = [], [], [], []
                        for g, u, d in reference_weights:
                            gate, up = old.linear(x, g), old.linear(x, u)
                            act = reference.swiglu(gate, up)
                            down = old.linear(act, d)
                            gates.append(gate)
                            ups.append(up)
                            activated.append(act)
                            downs.append(down)
                        value = downs[0].float()
                        for slot in range(8):
                            value.add_(downs[slot + 1].float() * weights[0, slot])
                        result = value.bfloat16()
                        if details:
                            return result, {
                                "gate": torch.cat(gates),
                                "up": torch.cat(ups),
                                "activated": torch.cat(activated),
                                "down": torch.cat(downs),
                            }
                        return result

                    expected, state = serial(True)
                    actual, detail = current.grouped_moe(
                        x,
                        experts.weights,
                        experts.scales,
                        indices,
                        weights,
                        return_details=True,
                        packed_weights=experts.packed,
                    )
                    prefix = f"rank{rank}/layer{layer}/case{case}"
                    compare(prefix + "/result", actual, expected)
                    for name, tensor in state.items():
                        compare(prefix + "/" + name, detail[name], tensor)
                    q, scales = reference.quantize_activation(detail["activated"].cpu())
                    compare(
                        prefix + "/activation_quantized",
                        detail["down_quantized"],
                        q.view(torch.uint8),
                    )
                    compare(
                        prefix + "/activation_scales", detail["down_scales"], scales
                    )
                    print(
                        prefix + ": all outputs/intermediates/quantization bit-equal",
                        flush=True,
                    )
                    if case == 0:
                        before = timing(serial, launches=16)
                        selected_tile = current.moe_tile
                        control_weights = experts.weights
                        if experts.packed:
                            control_weights = [
                                w.view(torch.uint8)
                                .reshape(289, w.shape[1] // 4, w.shape[2], 4)
                                .permute(0, 1, 3, 2)
                                .contiguous()
                                .reshape_as(w)
                                .view(torch.float8_e4m3fn)
                                for w in experts.weights
                            ]
                        else:
                            current.moe_tile = 1
                        untiled = timing(
                            lambda: current.grouped_moe(
                                x, control_weights, experts.scales, indices, weights
                            ),
                            launches=16,
                        )
                        current.moe_tile = selected_tile
                        after = timing(
                            lambda: current.grouped_moe(
                                x,
                                experts.weights,
                                experts.scales,
                                indices,
                                weights,
                                packed_weights=experts.packed,
                            ),
                            launches=16,
                        )
                        row = {
                            "name": prefix,
                            "before": before,
                            "after": after,
                            "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                            "grouped_unpacked_tile4"
                            if experts.packed
                            else "grouped_tile1": untiled,
                            "packing_speedup"
                            if experts.packed
                            else "tiling_speedup": untiled["gpu_us"] / after["gpu_us"],
                        }
                        report["benchmarks"].append(row)
                        print(
                            f"{prefix}: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us, {row['gpu_speedup']:.2f}x",
                            flush=True,
                        )
                experts = None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--baseline-binary", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ranks", type=int, nargs="+", default=[0, 7])
    p.add_argument("--layers", type=int, nargs="+", default=[3, 43])
    p.add_argument(
        "--pack-weights",
        action="store_true",
        help="compare interleaved four-output FP8 weight layout, including CPU load packing",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": False,
        "checks": [],
        "benchmarks": [],
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    try:
        verify(args, report)
        report["passed"] = True
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
