#!/usr/bin/env python3
"""Real-weight old/new GLM kernel comparisons and CUDA-event microbenchmarks.

The optional baseline binary comes from a frozen source snapshot. CUDA graphs
remove Python gaps from device timings; eager host timings are reported apart.
This does not claim full-model native accuracy or end-to-end CU utilization.
"""

import argparse
import ctypes
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936.program import Program
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint, LinearWeight
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def timing(function, launches=32, repeats=7):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            _result = function()
    measurements = []
    for _ in range(repeats):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        measurements.append(start.elapsed_time(end) * 1000 / launches)
    torch.cuda.synchronize()
    began = time.perf_counter()
    for _ in range(launches):
        _result = function()
    torch.cuda.synchronize()
    return {
        "gpu_us": statistics.median(measurements),
        "eager_wall_us": (time.perf_counter() - began) * 1e6 / launches,
        "graph_samples_us": measurements,
    }


def legacy_program(device, cache_dir, binary):
    previous = Program(device, cache_dir, activation_quantization="fp8")
    library = ctypes.CDLL(str(Path(binary).resolve()))
    for name in (
        "glm_linear",
        "glm_quantize_activation",
        "glm_linear_fp8_input",
        "glm_hc_pre",
        "glm_hc_post",
        "glm_kda",
    ):
        target, source = getattr(library, name), getattr(previous.library, name)
        target.argtypes, target.restype = source.argtypes, source.restype
    previous.library, previous.optimized = library, False
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--baseline-binary", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 8])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "passed": False,
        "checks": [],
        "benchmarks": [],
        "gpu_usage_before": require_idle(),
    }
    try:
        current = Program(
            args.device, args.output.parent, activation_quantization="fp8"
        )
        previous = legacy_program(args.device, args.output.parent, args.baseline_binary)
        report["compiled_program"] = current.manifest

        def check(name, actual, expected, exact=True, limit=0.002):
            row = {"name": name, **metrics(actual, expected)}
            row["accepted"] = row["finite"] and (
                row["bit_equal"] if exact else row["nrmse"] <= limit
            )
            report["checks"].append(row)
            if not row["accepted"]:
                raise RuntimeError(f"Old/new kernel mismatch: {row}")

        def compare(name, old, new):
            a, b = timing(old), timing(new)
            row = {
                "name": name,
                "before": a,
                "after": b,
                "gpu_speedup": a["gpu_us"] / b["gpu_us"],
            }
            report["benchmarks"].append(row)
            print(
                f"{name}: {a['gpu_us']:.2f} -> {b['gpu_us']:.2f} us, {row['gpu_speedup']:.2f}x",
                flush=True,
            )

        with Checkpoint(
            args.model_path, args.rank, read_backend="numpy", cache_readers=True
        ) as checkpoint:
            for layer in (0, 3, 43):
                hc = checkpoint.hc(layer, device=current.device)
                for rows in args.rows:
                    torch.manual_seed(42 + layer * 100 + rows)
                    x = torch.randn(
                        rows, 4, 4096, dtype=torch.bfloat16, device=current.device
                    )
                    old = previous.hc_pre(x, *hc)
                    new = current.hc_pre(x, *hc)
                    for part, a, b in zip(("mixed", "post", "comb"), new, old):
                        check(f"hc/layer{layer}/rows{rows}/{part}", a, b)
                    y = torch.randn(rows, 4096, dtype=x.dtype, device=x.device)
                    check(
                        f"hc_post/layer{layer}/rows{rows}",
                        current.hc_post(y, x, *old[1:]),
                        previous.hc_post(y, x, *old[1:]),
                    )
                    if layer == 0:
                        compare(
                            f"hc_pre/rows{rows}",
                            lambda: previous.hc_pre(x, *hc),
                            lambda: current.hc_pre(x, *hc),
                        )
                        compare(
                            f"hc_post/rows{rows}",
                            lambda: previous.hc_post(y, x, *old[1:]),
                            lambda: current.hc_post(y, x, *old[1:]),
                        )
            weights = []
            for label, group in (
                ("dense", checkpoint.dense(0)),
                ("expert", checkpoint.expert(3, 0)),
            ):
                weights.extend(
                    (
                        label + "/" + name,
                        LinearWeight(
                            w.weight.to(current.device),
                            None if w.scale is None else w.scale.to(current.device),
                        ),
                    )
                    for name, w in zip(("gate", "up", "down"), group)
                )
            kda = checkpoint.kda(0, current.device)
            weights.append(("kda/q_proj", LinearWeight(kda["q_proj.weight"])))
            weights.append(
                (
                    "tail/lm_head",
                    LinearWeight(
                        checkpoint.tensor("lm_head.weight", 0, current.device)
                    ),
                )
            )
            for name, weight in weights:
                for rows in args.rows:
                    torch.manual_seed(rows + 17)
                    x = torch.randn(
                        rows,
                        weight.weight.shape[1],
                        dtype=torch.bfloat16,
                        device=current.device,
                    )
                    check(
                        f"linear/{name}/rows{rows}",
                        current.linear(x, weight),
                        previous.linear(x, weight),
                    )
                    compare(
                        f"linear/{name}/rows{rows}",
                        lambda: previous.linear(x, weight),
                        lambda: current.linear(x, weight),
                    )
        report["passed"] = True
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
