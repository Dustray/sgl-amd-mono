#!/usr/bin/env python3
"""Compare parallel DSA attention with a frozen kernel at cache boundaries.

Uses populated BF16 latent caches and the original summation order. GPU event
timings replay graphs, so Python launch gaps are excluded from both sides.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936.dsa import DSACache
from sgl_amd_mono.glm53_flash.gfx936.dsa_program import DSAProgram
from tools.benchmark_glm53_flash_kernels import timing
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def verify(args, report):
    report["gpu_usage_before"] = require_idle()
    program = DSAProgram(args.device, args.output.parent, activation_quantization="fp8")
    report["compiled_program"] = program.manifest
    old = ctypes.CDLL(str(args.baseline_binary.resolve()))
    old.glm_dsa_attention.argtypes = program.library.glm_dsa_attention.argtypes
    old.glm_dsa_attention.restype = program.library.glm_dsa_attention.restype
    old.glm_dsa_project.argtypes = program.library.glm_dsa_project.argtypes
    old.glm_dsa_project.restype = program.library.glm_dsa_project.restype
    torch.manual_seed(42)
    for rows in args.rows:
        weights = torch.randn((4096, 512), dtype=torch.bfloat16, device=program.device)
        packed = weights.reshape(8, 512, 512)[:, :256].transpose(1, 2).contiguous()
        for value in (False, True):
            for scale in (0.1, 8.0, 0.0):
                inputs = (
                    torch.randn(
                        (rows, 8, 512 if value else 256),
                        dtype=torch.bfloat16,
                        device=program.device,
                    )
                    * scale
                )

                def baseline_project():
                    output = torch.empty(
                        (rows, 8, 256 if value else 512),
                        dtype=torch.bfloat16,
                        device=program.device,
                    )
                    program._call(
                        old.glm_dsa_project,
                        inputs.data_ptr(),
                        weights.data_ptr(),
                        output.data_ptr(),
                        rows,
                        int(value),
                    )
                    return output

                def current_project():
                    return (
                        program.value_project(inputs, weights)
                        if value
                        else program.absorb(inputs, packed)
                    )

                check = {
                    "name": "value_projection" if value else "absorb_projection",
                    "rows": rows,
                    "scale": scale,
                    **metrics(current_project(), baseline_project()),
                }
                check["accepted"] = check["finite"] and check["bit_equal"]
                report["checks"].append(check)
                if not check["accepted"]:
                    raise RuntimeError(f"Packed DSA projection differs: {check}")
                if rows == 1 and scale == 0.1:
                    before, after = timing(baseline_project), timing(current_project)
                    row = {
                        "name": check["name"],
                        "before": before,
                        "after": after,
                        "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                    }
                    report["benchmarks"].append(row)
                    print(
                        f"{check['name']}: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us",
                        flush=True,
                    )
        cache = DSACache(rows, args.capacity, program.device)
        cache.kv.copy_(torch.randn_like(cache.kv))
        for length in args.lengths:
            if length > args.capacity:
                continue
            for case in range(3):
                query = torch.randn(
                    (rows, 8, 512), dtype=torch.bfloat16, device=program.device
                )
                query.mul_(0.1 if case == 0 else 8.0)
                if case == 2:
                    query.zero_()
                positions = [max(0, length - 1 - 17 * row) for row in range(rows)]
                requests = list(range(1, rows + 1))
                if rows > 1 and case == 2:
                    requests[-1], positions[-1] = 0, -1
                ids, pos = program.metadata(requests, positions)
                selected = torch.full(
                    (rows, 2051), -1, dtype=torch.int32, device=program.device
                )
                for row, position in enumerate(positions):
                    count = min(position + 1, 2051)
                    if count:
                        tokens = torch.randperm(position + 1, device=program.device)[
                            :count
                        ]
                        selected[row, :count].copy_(tokens)

                def baseline():
                    output = torch.empty_like(query)
                    program._call(
                        old.glm_dsa_attention,
                        *(
                            value.data_ptr()
                            for value in (query, selected, ids, pos, cache.kv, output)
                        ),
                        rows,
                        rows + 1,
                        args.capacity,
                    )
                    return output

                def current():
                    return program.attend(query, selected, ids, pos, cache)

                actual, expected = current(), baseline()
                check = {
                    "rows": rows,
                    "length": length,
                    "case": case,
                    **metrics(actual, expected),
                }
                check["accepted"] = check["finite"] and check["bit_equal"]
                report["checks"].append(check)
                if not check["accepted"]:
                    raise RuntimeError(f"Parallel attention differs: {check}")
                if case == 0 and rows == 1:
                    before, after = (
                        timing(baseline, launches=16),
                        timing(current, launches=16),
                    )
                    row = {
                        "length": length,
                        "before": before,
                        "after": after,
                        "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                    }
                    report["benchmarks"].append(row)
                    print(
                        f"length{length}: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us, {row['gpu_speedup']:.2f}x",
                        flush=True,
                    )
        print(
            f"rows{rows}: outputs bit-equal across lengths, random/saturated/tied queries and padded rows",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-binary", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[1, 2, 63, 64, 65, 128, 256, 512, 1024, 2048, 2051, 2052, 4096],
    )
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 8])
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
