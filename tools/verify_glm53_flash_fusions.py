#!/usr/bin/env python3
"""Verify fused GLM normalization/activation against the unfused torch path."""

import argparse
import ctypes
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch

from sgl_amd_mono.glm53_flash.gfx936 import reference
from sgl_amd_mono.glm53_flash.gfx936.program import Program
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint
from tools.benchmark_glm53_flash_kernels import timing
from tools.verify_glm53_flash_gfx936 import metrics, require_idle


@torch.inference_mode()
def verify(args, report):
    report["gpu_usage_before"] = require_idle()
    program = Program(args.device, args.output.parent, activation_quantization="fp8")
    report["compiled_program"] = program.manifest

    def compare(name, actual, expected):
        check = {"name": name, **metrics(actual, expected)}
        check["accepted"] = check["finite"] and check["bit_equal"]
        report["checks"].append(check)
        if not check["accepted"]:
            mismatches = (
                (actual.view(torch.int16) != expected.view(torch.int16))
                .flatten()
                .nonzero()
                .flatten()
            )
            check["mismatched_elements"] = mismatches.numel()
            check["examples"] = [
                {
                    "index": int(i),
                    "actual": float(actual.flatten()[i]),
                    "expected": float(expected.flatten()[i]),
                }
                for i in mismatches[:8].tolist()
            ]
            raise RuntimeError(f"Fused operation differs: {check}")

    def measure(name, old, new):
        before, after = timing(old), timing(new)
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

    torch.manual_seed(42)
    # Check the operation where BF16-only random tests missed a one-ULP error.
    # Raw gfx936 rsqrt/DTK OCML are approximate; installed torch rounds once.
    probe = program.library.glm_rsqrt_probe
    probe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    probe.restype = ctypes.c_int
    inverse_inputs = 10.0 ** torch.empty(65536, device=program.device).uniform_(-30, 30)
    inverse_outputs = torch.empty((65536, 3), device=program.device)
    program._call(
        probe,
        inverse_inputs.data_ptr(),
        inverse_outputs.data_ptr(),
        inverse_inputs.numel(),
    )
    compare("rsqrt/65536_fp32_inputs", inverse_outputs[:, 2], inverse_inputs.rsqrt())
    with Checkpoint(args.model_path, 0, read_backend="numpy") as checkpoint:
        for layer in (0, 3, 43):
            for norm in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                weight = checkpoint.tensor(
                    checkpoint.layer(layer) + norm, device=program.device
                )
                for case, scale in enumerate((0.0, 0.001, 0.1, 1.0, 10.0, 1000.0)):
                    x = (
                        torch.randn(
                            (1, 4096), dtype=torch.bfloat16, device=program.device
                        )
                        * scale
                    )
                    compare(
                        f"rms/layer{layer}/{norm}/case{case}",
                        program.rms_norm(x, weight),
                        reference.rms_norm(x, weight),
                    )
                if layer == 0:
                    measure(
                        "rms/" + norm,
                        lambda: reference.rms_norm(x, weight),
                        lambda: program.rms_norm(x, weight),
                    )
        for width in (128, 512, 1536, 4096):
            weight = torch.randn(width, dtype=torch.bfloat16, device=program.device)
            for case in range(64):
                x = torch.randn(
                    (1, width), dtype=torch.bfloat16, device=program.device
                ) * 10.0 ** ((case % 9) - 4)
                compare(
                    f"rms/width{width}/random{case}",
                    program.rms_norm(x, weight),
                    reference.rms_norm(x, weight),
                )
            if width == 1536:
                measure(
                    "rms/width1536",
                    lambda: reference.rms_norm(x, weight),
                    lambda: program.rms_norm(x, weight),
                )
    codes = (
        torch.arange(65536, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .to(program.device)
    )
    gates = codes[torch.isfinite(codes)].contiguous()
    for case in range(4):
        up = (
            torch.ones_like(gates)
            if case == 0
            else torch.randn_like(gates) * (0.1, 1, 1000)[case - 1]
        )
        compare(
            f"swiglu/exhaustive_finite_bf16/case{case}",
            program.swiglu(gates, up),
            reference.swiglu(gates, up),
        )
    gates = torch.randn((9, 256), dtype=torch.bfloat16, device=program.device) * 20
    ups = torch.randn_like(gates) * 20
    measure(
        "swiglu/9x256",
        lambda: reference.swiglu(gates, ups),
        lambda: program.swiglu(gates, ups),
    )
    print(f"{len(report['checks'])} exact checks passed", flush=True)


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
