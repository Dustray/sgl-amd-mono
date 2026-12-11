#!/usr/bin/env python3
"""Tune mHC load lookahead while preserving each lane's scalar sum order."""

import argparse
import ctypes
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936.program import Program
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint
from tools.benchmark_glm53_flash_kernels import timing
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def verify(args, report):
    report["gpu_usage_before"] = require_idle(args.device)
    torch.cuda.set_device(args.device)
    program = Program(args.device, args.output.parent, activation_quantization="fp8")
    report["compiled_program"] = program.manifest
    old = ctypes.CDLL(str(args.baseline_binary.resolve()))
    old.glm_hc_pre_exact.argtypes = program.library.glm_hc_pre_exact.argtypes
    old.glm_hc_pre_exact.restype = program.library.glm_hc_pre_exact.restype
    for rank in (0, 7):
        with Checkpoint(args.model_path, rank, read_backend="numpy") as checkpoint:
            for layer in (0, 3, 43):
                weights = checkpoint.hc(layer, device=program.device)
                for rows in (1, 2, 8):
                    for case, scale in enumerate((0.0, 0.1, 10.0)):
                        torch.manual_seed(42 + rows + case)
                        x = (
                            torch.randn(
                                (rows, 4, 4096),
                                dtype=torch.bfloat16,
                                device=program.device,
                            )
                            * scale
                        )

                        def reference():
                            mixed = torch.empty(
                                (rows, 4096), dtype=x.dtype, device=program.device
                            )
                            post = torch.empty(
                                (rows, 4), dtype=torch.float32, device=program.device
                            )
                            comb = torch.empty(
                                (rows, 4, 4), dtype=torch.float32, device=program.device
                            )
                            scratch = torch.empty(
                                (rows, 104), dtype=torch.float32, device=program.device
                            )
                            program._call(
                                old.glm_hc_pre_exact,
                                *(
                                    t.data_ptr()
                                    for t in (x, *weights, mixed, post, comb, scratch)
                                ),
                                rows,
                            )
                            return mixed, post, comb

                        expected = reference()
                        for prefetch in (8, 16, 32, 64):
                            program.hc_prefetch = prefetch
                            actual = program.hc_pre(x, *weights)
                            for name, value, target in zip(
                                ("mixed", "post", "comb"), actual, expected
                            ):
                                check = {
                                    "name": f"rank{rank}/layer{layer}/rows{rows}/case{case}/prefetch{prefetch}/{name}",
                                    **metrics(value, target),
                                }
                                check["accepted"] = (
                                    check["finite"] and check["bit_equal"]
                                )
                                report["checks"].append(check)
                                if not check["accepted"]:
                                    raise RuntimeError(
                                        f"mHC load prefetch changes arithmetic: {check}"
                                    )
                            if rows == 1 and case == 1 and layer in (0, 43):
                                measurement = timing(
                                    lambda: program.hc_pre(x, *weights)
                                )
                                row = {
                                    "rank": rank,
                                    "layer": layer,
                                    "prefetch": prefetch,
                                    **measurement,
                                }
                                report["benchmarks"].append(row)
                                print(
                                    f"rank{rank}/layer{layer}/prefetch{prefetch}: {measurement['gpu_us']:.2f} us",
                                    flush=True,
                                )
    print(f"{len(report['checks'])} exact comparisons passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--baseline-binary", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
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
