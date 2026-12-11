#!/usr/bin/env python3
"""Check packed KDA projections/cache updates and stable top-8 against old kernels."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936.program import Program
from sgl_amd_mono.glm53_flash.gfx936.runtime import KDAAttention
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint
from tools.benchmark_glm53_flash_kernels import legacy_program, timing
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def verify(args, report):
    report["gpu_usage_before"] = require_idle(args.device)
    torch.cuda.set_device(args.device)
    current = Program(args.device, args.output.parent, activation_quantization="fp8")
    old = legacy_program(args.device, args.output.parent, args.baseline_binary)
    report["compiled_program"] = current.manifest

    def check(name, actual, expected):
        value = {"name": name, **metrics(actual, expected)}
        value["accepted"] = value["finite"] and value["bit_equal"]
        report["checks"].append(value)
        if not value["accepted"]:
            raise RuntimeError(f"KDA/top8 old/new mismatch: {value}")

    for rows in (1, 2, 8):
        for case in range(5):
            torch.manual_seed(42 + rows + case)
            if case == 0:
                scores = torch.randn(rows, 288, device=current.device)
            elif case == 1:
                scores = torch.zeros(rows, 288, device=current.device)
            elif case == 2:
                scores = torch.randint(
                    -3, 4, (rows, 288), device=current.device
                ).float()
            elif case == 3:
                scores = torch.full((rows, 288), -torch.inf, device=current.device)
            else:
                scores = torch.randn(rows, 288, device=current.device)
                scores[:, :8] = torch.nan
                scores[:, 8:16] = torch.inf
                scores[:, 16] = -0.0
            check(
                f"top8/rows{rows}/case{case}",
                current.top8(scores),
                torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :8],
            )
            if rows == 1 and case == 0:
                before = timing(
                    lambda: torch.argsort(scores, dim=-1, descending=True, stable=True)[
                        :, :8
                    ]
                )
                after = timing(lambda: current.top8(scores))
                report["benchmarks"].append(
                    {
                        "name": "top8",
                        "before": before,
                        "after": after,
                        "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                    }
                )
                print(
                    f"top8: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us",
                    flush=True,
                )

    for rank in args.ranks:
        with Checkpoint(
            args.model_path, rank, read_backend="numpy", cache_readers=True
        ) as checkpoint:
            for layer in args.layers:
                weights = checkpoint.kda(layer, current.device)
                reference = KDAAttention(dict(weights), old)
                optimized = KDAAttention(dict(weights), current)
                for step in range(args.steps):
                    torch.manual_seed(101 + rank * 100 + layer * 10 + step)
                    x = torch.randn(
                        1, 4096, dtype=torch.bfloat16, device=current.device
                    )
                    before, after = reference(x), optimized(x)
                    name = f"rank{rank}/layer{layer}/step{step}"
                    check(name + "/output", after, before)
                    check(name + "/conv", optimized.conv, reference.conv)
                    check(name + "/state", optimized.state, reference.state)
                print(
                    f"rank{rank}/layer{layer}: {args.steps} output/conv/state updates bit-equal",
                    flush=True,
                )
                if rank == args.ranks[0] and layer == args.layers[0]:
                    before = timing(lambda: reference(x), launches=16)
                    after = timing(lambda: optimized(x), launches=16)
                    row = {
                        "name": "KDA_attention",
                        "before": before,
                        "after": after,
                        "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                    }
                    report["benchmarks"].append(row)
                    print(
                        f"KDA: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us ({row['gpu_speedup']:.2f}x)",
                        flush=True,
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--baseline-binary", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ranks", type=int, nargs="+", default=[0, 7])
    p.add_argument("--layers", type=int, nargs="+", default=[0, 44])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "checks": [], "benchmarks": []}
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
