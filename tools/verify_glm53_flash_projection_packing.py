#!/usr/bin/env python3
"""Check same-input projection packing with real GLM weights and old boundaries."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936.program import Program
from sgl_amd_mono.glm53_flash.gfx936.weights import (
    Checkpoint,
    LinearWeight,
    pack_output_projections,
)
from tools.benchmark_glm53_flash_kernels import timing
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def verify(args, report):
    report["gpu_usage_before"] = require_idle()
    program = Program(args.device, args.output.parent, activation_quantization="fp8")
    report["compiled_program"] = program.manifest
    for rank in (0, 7):
        with Checkpoint(
            args.model_path, rank, read_backend="numpy", cache_readers=True
        ) as checkpoint:
            groups = []
            for layer in (3, 43):
                w = checkpoint.dsa(layer, program.device)
                groups += [
                    (
                        f"rank{rank}/layer{layer}/q_a_kv_a",
                        [w["q_a_proj"], w["kv_a_proj_with_mqa"]],
                    ),
                    (
                        f"rank{rank}/layer{layer}/indexer_key_gate",
                        [
                            w["indexer.wk"],
                            LinearWeight(w["indexer.index_kpool_compress_gate"]),
                        ],
                    ),
                ]
            groups.append(
                (
                    f"rank{rank}/layer0/dense_gate_up",
                    checkpoint.dense(0, program.device)[:2],
                )
            )
            for name, weights in groups:
                packed, views = pack_output_projections(weights)
                if any(
                    view.weight.untyped_storage().data_ptr()
                    != packed.weight.untyped_storage().data_ptr()
                    for view in views
                ):
                    raise RuntimeError("Packed projection retained duplicate storage")
                for rows in (1, 2, 8):
                    for case, scale in enumerate((0.1, 10.0, 0.0)):
                        torch.manual_seed(42 + rows * 10 + case)
                        x = (
                            torch.randn(
                                (rows, weights[0].weight.shape[1]),
                                dtype=torch.bfloat16,
                                device=program.device,
                            )
                            * scale
                        )
                        expected = [program.linear(x, weight) for weight in weights]
                        actual = program.linear(x, packed)
                        offset = 0
                        for part, value in enumerate(expected):
                            result = actual[:, offset : offset + value.shape[1]]
                            check = {
                                "name": f"{name}/rows{rows}/case{case}/part{part}",
                                **metrics(result, value),
                            }
                            check["accepted"] = check["finite"] and check["bit_equal"]
                            report["checks"].append(check)
                            if not check["accepted"]:
                                raise RuntimeError(
                                    f"Packed projection differs: {check}"
                                )
                            offset += value.shape[1]
                        if rows == 1 and case == 0:
                            before = timing(
                                lambda: tuple(
                                    program.linear(x, weight) for weight in weights
                                )
                            )
                            after = timing(lambda: program.linear(x, packed))
                            row = {
                                "name": name,
                                "before": before,
                                "after": after,
                                "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                            }
                            report["benchmarks"].append(row)
                            print(
                                f"{name}: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us, {row['gpu_speedup']:.2f}x",
                                flush=True,
                            )
    print(
        f"{len(report['checks'])} real-weight output comparisons bit-equal", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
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
