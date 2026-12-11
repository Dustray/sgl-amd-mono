#!/usr/bin/env python3
"""Check stable routing IDs and fused eight-expert weight normalization."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")

import torch
import torch.nn.functional as F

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

    def check(logits, bias, name):
        probabilities = logits.sigmoid()
        scores = probabilities + bias
        expected_ids = torch.argsort(scores, descending=True, stable=True)[
            :, :8
        ].contiguous()
        if program.router_fused_sigmoid:
            indices = program.top8_logits_biased(logits, bias)
        elif program.router_fused_bias:
            indices = program.top8_biased(probabilities, bias)
        else:
            indices = program.top8(scores)
        if not torch.equal(indices, expected_ids):
            raise RuntimeError(f"Routing IDs differ: {name}")

        def reference():
            selected = probabilities.gather(1, indices)
            return selected / selected.sum(1, keepdim=True) * 2.5

        actual = (
            program.routing_weights_logits(logits, indices)
            if program.router_fused_sigmoid
            else program.routing_weights(probabilities, indices)
        )
        expected = reference()
        row = {"name": name, **metrics(actual, expected)}
        row["accepted"] = row["finite"] and row["bit_equal"]
        report["checks"].append(row)
        if not row["accepted"]:
            row["actual"] = actual.cpu().tolist()
            row["expected"] = expected.cpu().tolist()
            raise RuntimeError(f"Routing weight normalization differs: {row}")
        return indices, reference

    torch.manual_seed(42)
    for rows in (1, 2, 8):
        for case in range(256):
            logits = torch.randn((rows, 288), device=program.device) * (case % 20)
            probabilities = logits.sigmoid()
            bias = torch.randn(288, device=program.device) * 0.25
            ids, reference = check(logits, bias, f"rows{rows}/random{case}")
            if rows == 1 and case == 20:
                before, after = (
                    timing(reference),
                    timing(lambda: program.routing_weights(probabilities, ids)),
                )
                report["benchmark"] = {
                    "before": before,
                    "after": after,
                    "gpu_speedup": before["gpu_us"] / after["gpu_us"],
                }
                print(
                    f"route weights: {before['gpu_us']:.2f} -> {after['gpu_us']:.2f} us",
                    flush=True,
                )
                if program.router_fused_bias:
                    old_select = timing(lambda: program.top8(probabilities + bias))
                    new_select = timing(
                        lambda: program.top8_biased(probabilities, bias)
                    )
                    report["selection_benchmark"] = {
                        "before": old_select,
                        "after": new_select,
                        "gpu_speedup": old_select["gpu_us"] / new_select["gpu_us"],
                    }
                if program.router_fused_sigmoid:
                    old_select = timing(lambda: program.top8(logits.sigmoid() + bias))
                    new_select = timing(
                        lambda: program.top8_logits_biased(logits, bias)
                    )
                    report["sigmoid_selection_benchmark"] = {
                        "before": old_select,
                        "after": new_select,
                        "gpu_speedup": old_select["gpu_us"] / new_select["gpu_us"],
                    }

                    def old_pipeline():
                        probabilities = logits.sigmoid()
                        selected = program.top8(probabilities + bias)
                        return program.routing_weights(probabilities, selected)

                    def new_pipeline():
                        selected = program.top8_logits_biased(logits, bias)
                        return program.routing_weights_logits(logits, selected)

                    old_route, new_route = timing(old_pipeline), timing(new_pipeline)
                    report["sigmoid_pipeline_benchmark"] = {
                        "before": old_route,
                        "after": new_route,
                        "gpu_speedup": old_route["gpu_us"] / new_route["gpu_us"],
                    }
    with Checkpoint(args.model_path, 0, read_backend="numpy") as checkpoint:
        for layer in (3, 43):
            prefix = checkpoint.layer(layer) + "mlp."
            weight = checkpoint.tensor(
                prefix + "gate.weight", device=program.device
            ).float()
            bias = checkpoint.tensor(
                prefix + "gate.e_score_correction_bias", device=program.device
            )
            for case in range(16):
                x = (
                    torch.randn((1, 4096), device=program.device, dtype=torch.bfloat16)
                    * 0.1
                )
                logits = F.linear(x.float(), weight)
                check(logits, bias, f"layer{layer}/real_router{case}")
    print(f"{len(report['checks'])} FP32 routing comparisons bit-equal", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "checks": []}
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
