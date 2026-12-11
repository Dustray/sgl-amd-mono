#!/usr/bin/env python3
"""GLM-5.3-Flash original FP8 checkpoint: gfx936 component bring-up.

Inspect all target tensor headers without loading weights or using GPUs:
  python3 tools/verify_glm53_flash_gfx936.py --inspect-only
Build the gfx936 HIP library without initializing HIP or needing a free card:
  python3 tools/verify_glm53_flash_gfx936.py --compile-only
CPU real-weight reference smoke (default: layers 0/3, ranks 0/7, rows 1/2):
  OMP_NUM_THREADS=4 python3 tools/verify_glm53_flash_gfx936.py
Compare the HIP components and mutated states to CPU on a FREE gfx936 card:
  python3 tools/verify_glm53_flash_gfx936.py --device cuda:0

These are component checks, not an integrated serving or TP8-collective test.
Activation policy defaults to BF16; --activation-quantization fp8 enables dynamic
128-channel E4M3FN activations. --native-fp8 also compares native quantizers and
the installed SGLang/LightOp dense GEMM. This is not whole-model acceptance.
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from sgl_amd_mono.common.gpus import gpu_usage
from sgl_amd_mono.glm53_flash.gfx936 import reference
from sgl_amd_mono.glm53_flash.gfx936.contract import (
    DEFAULT_MODEL,
    ContractError,
    inspect_model,
    native_support,
)
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint, LinearWeight

ROOT = Path(__file__).resolve().parents[1]


def metrics(actual, expected):
    a, b = actual.detach().cpu().float(), expected.detach().cpu().float()
    delta = a - b
    return {
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        "nrmse": float(
            delta.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)
        ),
        "max_abs": float(delta.abs().max()),
        "bit_equal": bool(torch.equal(a, b)),
    }


def require_idle(device=None):
    usage = gpu_usage()
    if usage is None or not set(range(8)).issubset(usage):
        raise ContractError(
            "Cannot verify all eight cards' usage; GPU validation requires readable hy-smi"
        )
    checked = set(range(8))
    if device is not None:
        target = torch.device(device)
        if target.type != "cuda" or target.index is None or target.index not in checked:
            raise ContractError("Single-GPU validation requires an explicit cuda:0..7")
        checked = {target.index}
    busy = {
        str(k): {"vram_percent": v[0], "compute_percent": v[1]}
        for k, v in usage.items()
        if k in checked and (v[0] > 5 or v[1] > 10)
    }
    if busy:
        raise ContractError(
            f"GPU validation waits for free cards; current occupancy: {busy}"
        )
    return usage


def verify(args, report):
    program = None
    if args.device != "cpu":
        report["gpu_usage_before"] = require_idle()
        from sgl_amd_mono.glm53_flash.gfx936.program import Program

        program = Program(
            args.device,
            args.cache_dir,
            activation_quantization=args.activation_quantization,
        )
        report["compiled_program"] = program.manifest
    checks = report["component_checks"] = []

    def compare(name, actual, expected, limit=0.006, exact=False):
        check = metrics(actual, expected)
        check.update(
            name=name,
            limit=limit,
            accepted=check["finite"]
            and (check["bit_equal"] if exact else check["nrmse"] <= limit),
        )
        checks.append(check)
        if not check["accepted"]:
            raise ContractError(f"Component check failed: {check}")

    def to_device(weight):
        return LinearWeight(
            weight.weight.to(args.device),
            None if weight.scale is None else weight.scale.to(args.device),
        )

    def matvec(name, x, weight):
        expected = reference.linear(x, weight, args.activation_quantization)
        values = x.float()
        if args.activation_quantization == "fp8" and weight.scale is not None:
            q, scale = reference.quantize_activation(x)
            values = q.float() * scale.repeat_interleave(128, -1)
        fp64 = F.linear(values.double(), weight.dequantize().double()).to(x.dtype)
        compare(name + "/cpu_vs_fp64", expected, fp64)
        if program is not None:
            device_x, device_w = x.to(args.device), to_device(weight)
            actual = program.linear(device_x, device_w)
            compare(name + "/hip_vs_cpu", actual, expected)
            if args.activation_quantization == "fp8" and weight.scale is not None:
                check_quantization(name, device_x)
                if args.native_fp8:
                    from sglang.srt.layers.quantization.fp8_utils import (
                        hipblaslt_w8a8_block_fp8_linear,
                    )

                    native = hipblaslt_w8a8_block_fp8_linear(
                        device_x,
                        device_w.weight.T.contiguous(),
                        [128, 128],
                        device_w.scale.T.contiguous(),
                    )
                    compare(name + "/hip_vs_native_dense_gemm", actual, native)
        return expected

    def check_quantization(name, x):
        expected_q, expected_s = reference.quantize_activation(x.cpu())
        actual_q, actual_s = program.quantize_activation(x)
        compare(
            name + "/activation/bytes_vs_cpu",
            actual_q,
            expected_q.view(torch.uint8),
            exact=True,
        )
        compare(name + "/activation/scales_vs_cpu", actual_s, expected_s, exact=True)
        if args.native_fp8:
            from lightop.quant import per_token_group_quant_fp8 as lightop_quant
            from sglang.kernels.ops.quantization.fp8_kernel import (
                per_token_group_quant_fp8 as triton_quant,
            )

            for label, quantizer in (
                ("sglang_triton", triton_quant),
                ("lightop", lightop_quant),
            ):
                q, scale = quantizer(x, 128, column_major_scales=False)
                if q.dtype != torch.float8_e4m3fn:
                    raise ContractError(
                        f"Native gfx936 FP8 dtype is unexpected: {q.dtype}"
                    )
                compare(
                    name + f"/activation/bytes_vs_{label}",
                    actual_q,
                    q.view(torch.uint8),
                    exact=True,
                )
                compare(
                    name + f"/activation/scales_vs_{label}", actual_s, scale, exact=True
                )

    if program is not None and args.activation_quantization == "fp8":
        torch.manual_seed(314159)
        for rows in (1, 2, 8):
            for width in (128, 256, 1536, 4096):
                x = torch.randn(rows, width, dtype=torch.bfloat16, device=args.device)
                x[:, :128] = 0
                x[:, 0] = -0.0
                if width >= 256:
                    x[:, 128] = 448
                    x[:, 129:133] = torch.tensor(
                        [1.0625, 1.1875, -1.0625, -1.1875],
                        dtype=x.dtype,
                        device=x.device,
                    )
                check_quantization(f"quantization/rows{rows}/width{width}", x)

    for rank in args.ranks:
        checkpoint = Checkpoint(args.model_path, rank)
        for layer_id in args.layers:
            prefix = checkpoint.layer(layer_id)
            fn, scale, base = checkpoint.hc(layer_id)
            mlp = (
                checkpoint.dense(layer_id)
                if layer_id < 3
                else checkpoint.expert(layer_id, args.expert)
            )
            kda = checkpoint.kda(layer_id) if layer_id % 4 != 3 else None
            if kda is None:
                dsa = checkpoint.dsa(layer_id)
            for rows in args.rows:
                torch.manual_seed(42 + rank * 100 + layer_id * 10 + rows)
                label = f"rank{rank}/layer{layer_id}/rows{rows}"
                x = (torch.randn(rows, 4, 4096) * 0.1).to(torch.bfloat16)
                mixed, post, comb = reference.hc_pre(x, fn, scale, base)
                # Twenty Sinkhorn iterations finish with column normalization.
                # Peaked real logits can leave row sums away from 1; that finite-
                # iteration residual is diagnostic, not an arithmetic failure.
                report.setdefault("sinkhorn_row_residuals", []).append(
                    {"name": label, "max_abs": float((comb.sum(-1) - 1).abs().max())}
                )
                compare(
                    label + "/sinkhorn_columns", comb.sum(-2), torch.ones(rows, 4), 5e-5
                )
                if program is not None:
                    actual = program.hc_pre(
                        *(t.to(args.device) for t in (x, fn, scale, base))
                    )
                    for part, a, b, limit in zip(
                        ("mixed", "post", "residual_mix"),
                        actual,
                        (mixed, post, comb),
                        (0.006, 1e-4, 1e-4),
                    ):
                        compare(label + "/hc_pre/" + part, a, b, limit)
                norm = checkpoint.tensor(prefix + "post_attention_layernorm.weight")
                mlp_input = reference.rms_norm(mixed, norm)
                gate = matvec(label + "/mlp_gate", mlp_input, mlp[0])
                up = matvec(label + "/mlp_up", mlp_input, mlp[1])
                activated = reference.swiglu(gate, up)
                down = matvec(label + "/mlp_down", activated, mlp[2])
                output = reference.hc_post(down, x, post, comb)
                if not torch.isfinite(output).all():
                    raise ContractError(f"Nonfinite CPU mHC/MLP result: {label}")
                if program is not None:
                    actual = program.hc_post(
                        *(t.to(args.device) for t in (down, x, post, comb))
                    )
                    compare(label + "/hc_post", actual, output)
                if kda is None:
                    for key in ("q_a_proj", "q_b_proj", "o_proj"):
                        w = dsa[key]
                        inputs = (torch.randn(rows, w.weight.shape[1]) * 0.1).to(
                            torch.bfloat16
                        )
                        matvec(label + "/dsa/" + key, inputs, w)
                    continue
                input_norm = checkpoint.tensor(prefix + "input_layernorm.weight")
                attn_input = reference.rms_norm(mixed, input_norm)
                projections = [
                    matvec(
                        label + "/kda/" + name,
                        attn_input,
                        LinearWeight(kda[name + "_proj.weight"]),
                    )
                    for name in ("q", "k", "v", "b", "f_a", "g_a")
                ]
                qkv = torch.stack(projections[:3], 1).reshape(rows, 3, 8, 128)
                beta = projections[3]
                forget = reference.linear(
                    projections[4], LinearWeight(kda["f_b_proj.weight"])
                ).reshape(rows, 8, 128)
                gate = reference.linear(
                    projections[5], LinearWeight(kda["g_b_proj.weight"])
                ).reshape(rows, 8, 128)
                conv_weight = torch.stack(
                    [kda[name + "_conv1d.weight"] for name in ("q", "k", "v")]
                ).reshape(3, 8, 128, 4)
                conv = (torch.randn(rows, 3, 8, 128, 3) * 0.01).to(torch.bfloat16)
                state = torch.randn(rows, 8, 128, 128) * 0.01
                fixed = (
                    qkv,
                    beta,
                    forget,
                    gate,
                    conv_weight,
                    kda["A_log"],
                    kda["dt_bias"].reshape(8, 128),
                    kda["o_norm.weight"],
                )
                if program is not None:
                    device_fixed = tuple(t.to(args.device) for t in fixed)
                    device_conv, device_state = (
                        conv.to(args.device),
                        state.to(args.device),
                    )
                for step in range(args.steps):
                    expected = reference.kda_step(*fixed, conv, state)
                    if (
                        not torch.isfinite(expected).all()
                        or not torch.isfinite(state).all()
                    ):
                        raise ContractError(
                            f"Nonfinite CPU KDA state: {label} step {step}"
                        )
                    if program is not None:
                        actual = program.kda_step(
                            *device_fixed, device_conv, device_state
                        )
                        compare(f"{label}/kda_step{step}/output", actual, expected)
                        compare(
                            f"{label}/kda_step{step}/conv",
                            device_conv,
                            conv,
                            exact=True,
                        )
                        compare(
                            f"{label}/kda_step{step}/state", device_state, state, 1e-4
                        )
            del mlp, kda
    report["device_components_validated"] = program is not None
    report["tp8_collectives_validated"] = False
    report["full_model_validated"] = False


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--inspect-only", action="store_true")
    action.add_argument("--compile-only", action="store_true")
    parser.add_argument(
        "--device", default="cpu", help="cpu or cuda:N; GPU runs require all cards free"
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=[0, 7])
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 3])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2])
    parser.add_argument(
        "--expert", type=int, default=0, help="0..287 routed; 288 shared"
    )
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument(
        "--activation-quantization", choices=("bf16", "fp8"), default="bf16"
    )
    parser.add_argument(
        "--native-fp8",
        action="store_true",
        help="Compare FP8 activations and dense linears with installed SGLang/LightOp",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--output", type=Path, help="optional machine-readable JSON report"
    )
    args = parser.parse_args()
    if not all(0 <= x < 8 for x in args.ranks) or not all(
        0 <= x < 45 for x in args.layers
    ):
        parser.error("ranks must be 0..7 and layers 0..44")
    if (
        not all(1 <= x <= 8 for x in args.rows)
        or args.steps < 1
        or not 0 <= args.expert <= 288
    ):
        parser.error("rows must be 1..8, steps positive, expert 0..288")
    if args.device != "cpu" and not args.device.startswith("cuda:"):
        parser.error("--device must be cpu or cuda:N")
    if args.native_fp8 and (
        args.activation_quantization != "fp8" or args.device == "cpu"
    ):
        parser.error(
            "--native-fp8 requires --activation-quantization fp8 and --device cuda:N"
        )
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "native_sglang": native_support(),
        "serving_ready": False,
        "device_components_validated": False,
        "full_model_validated": False,
        "reference_policy": f"FP32 dequantized-weight component oracle; {args.activation_quantization} activations; not whole-model native accuracy acceptance",
    }
    source = ROOT / "sgl_amd_mono/glm53_flash/gfx936"
    report["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["sources_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source.iterdir())
        if p.suffix in (".cpp", ".py")
    }
    try:
        if args.compile_only:
            from sgl_amd_mono.glm53_flash.gfx936.program import build, check_fp8_codec

            binary, manifest = build(args.cache_dir)
            report.update(
                compiled_binary=str(binary),
                compiled_program=manifest,
                fp8_codec=check_fp8_codec(binary),
            )
        else:
            report["checkpoint"] = inspect_model(args.model_path)
            report["checkpoint"]["audit"] = Checkpoint(args.model_path).audit()
            if not args.inspect_only:
                verify(args, report)
        report["component_bringup_completed"] = True
    except (ContractError, OSError, RuntimeError) as error:
        report.update(component_bringup_completed=False, error=str(error))
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    print(rendered, end="")
    return int(not report["component_bringup_completed"])


if __name__ == "__main__":
    raise SystemExit(main())
