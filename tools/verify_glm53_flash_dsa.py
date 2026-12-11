#!/usr/bin/env python3
"""Real-weight gfx936 DSA/KPool validation, including ownership and top-k boundaries.

CPU: OMP_NUM_THREADS=4 python3 tools/verify_glm53_flash_dsa.py
HIP: OMP_NUM_THREADS=4 python3 tools/verify_glm53_flash_dsa.py --device cuda:0
Build/codec only: python3 tools/verify_glm53_flash_dsa.py --compile-only
Optionally compare compression with the pinned upstream Triton implementation:
  ... --upstream-source /path/to/sglang/srt/layers/attention/dsa/kpool_fp8_index.py

The reference checks each kernel on its actual inputs, not a looser full-output
threshold after a top-k cutoff changes. This validates the owned contiguous-cache
DSA module, not SGLang paged caches, TP8 collectives or dynamic-FP8 activations.
"""

import argparse
import ast
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional, Tuple

import torch

from sgl_amd_mono.glm53_flash.gfx936 import dsa_reference as reference
from sgl_amd_mono.glm53_flash.gfx936.contract import (
    DEFAULT_MODEL,
    ContractError,
    inspect_model,
)
from sgl_amd_mono.glm53_flash.gfx936.dsa import DSAAttention, DSACache
from sgl_amd_mono.glm53_flash.gfx936.program import build, check_fp8_codec
from sgl_amd_mono.glm53_flash.gfx936.reference import linear
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint, LinearWeight
from tools.verify_glm53_flash_gfx936 import metrics, require_idle

CASES = ([0, 2], [3, 6, 7, -1], [2047, 2048, 2050, 2051, 4095, 8191, 16381, -1])


def upstream_compressor(path):
    import triton
    import triton.language as tl

    source = path.read_text()
    wanted = {
        "_kpool_cache_k_offsets",
        "_hadamard128_stage",
        "_hadamard128",
        "_kpool_softmax_rotate_write_cache_kernel",
        "kpool_softmax_rotate_write_cache",
    }
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    if len(nodes) != len(wanted):
        raise ContractError(
            "Upstream source does not contain the pinned KPool entry points"
        )
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    # Triton's dependency compiler requires a real module name for nested jit
    # calls; an anonymous exec namespace gives functions __module__=None.
    module = ModuleType("_glm53_kpool_oracle_" + source_hash[:16])
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    namespace.update(
        {
            "torch": torch,
            "triton": triton,
            "tl": tl,
            "Optional": Optional,
            "Tuple": Tuple,
            "INDEX_HEAD_DIM": 128,
            "BLOCK_SIZE_K": 64,
            "_preshuffle_tile": lambda: 0,
            "KPOOL_SCORE_DTYPES": (torch.float16, torch.bfloat16, torch.float32),
        }
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    function = namespace["kpool_softmax_rotate_write_cache"]

    def compress(keys, gates, ape):
        device = keys.device
        pool = SimpleNamespace(index_page_size=64, index_head_dim=128)
        buffer = torch.empty((1, 64 * 132), dtype=torch.uint8, device=device)
        locations = torch.zeros(keys.shape[0], dtype=torch.int64, device=device)
        return function(
            pool,
            buffer,
            keys,
            gates,
            ape,
            locations,
            round_scale=True,
            return_compressed=True,
            write_cache=False,
        )

    return compress, source_hash


def weights_to(weights, device):
    return {
        name: (
            LinearWeight(
                w.weight.to(device), None if w.scale is None else w.scale.to(device)
            )
            if isinstance(w, LinearWeight)
            else w.to(device)
        )
        for name, w in weights.items()
    }


def seed_cache(positions, steps):
    # Reordered request slots, and request 0 for padding, expose indexing mistakes.
    requests = list(range(len(positions), 0, -1))
    requests = [r if p >= 0 else 0 for r, p in zip(requests, positions)]
    capacity = max(16, ((max(positions) + steps + 255) // 256) * 256)
    cache = DSACache(len(positions), capacity)
    cache.kv.copy_((torch.randn(cache.kv.shape) * 0.1).bfloat16())
    cache.index.copy_(
        torch.randn(cache.index.shape).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    cache.scale.fill_(1 / 128)
    cache.tail_key.copy_((torch.randn(cache.tail_key.shape) * 0.1).bfloat16())
    cache.tail_gate.copy_((torch.randn(cache.tail_gate.shape) * 0.1).bfloat16())
    for request, position in zip(requests, positions):
        if request:
            cache.lengths[request] = position
    return cache, requests


def run(args, report):
    program = None
    if args.device != "cpu":
        report["gpu_usage_before"] = require_idle()
        from sgl_amd_mono.glm53_flash.gfx936.dsa_program import DSAProgram

        program = DSAProgram(args.device, args.cache_dir)
        report["compiled_program"] = program.manifest
    native = None
    if args.upstream_source:
        if program is None:
            raise ContractError("The upstream Triton comparison needs a GPU")
        native, source_hash = upstream_compressor(args.upstream_source)
        report["upstream_sha256"] = source_hash
    checks = report["checks"] = []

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
            raise ContractError(f"DSA validation failed: {check}")

    def predicate(name, value):
        checks.append({"name": name, "accepted": bool(value)})
        if not value:
            raise ContractError(f"DSA validation failed: {name}")

    for rank in args.ranks:
        checkpoint = Checkpoint(args.model_path, rank)
        for layer in args.layers:
            weights = checkpoint.dsa(layer)
            device_weights = weights_to(weights, args.device)
            for case_index, initial_positions in enumerate(CASES):
                torch.manual_seed(31 + rank + layer * 10 + case_index)
                cache, requests = seed_cache(initial_positions, args.steps)
                device_cache = cache.clone(args.device)
                attention = DSAAttention(device_weights, device_cache, program)
                positions = list(initial_positions)
                label = f"rank{rank}/layer{layer}/case{case_index}"
                for step in range(args.steps):
                    tag = f"{label}/step{step}"
                    x = (torch.randn(len(requests), 4096) * 0.1).bfloat16()
                    before = {
                        name: t.clone() for name, t in device_cache.buffers().items()
                    }
                    result, details = attention(
                        x.to(args.device), requests, positions, return_details=True
                    )
                    details = {
                        name: value.detach().cpu() for name, value in details.items()
                    }
                    args_write = (
                        details["raw_kv"],
                        details["raw_key"],
                        details["gate"],
                        weights["kv_a_layernorm.weight"],
                        weights["indexer.k_norm.weight"].float(),
                        weights["indexer.k_norm.bias"].float(),
                        weights["indexer.index_kpool_compress_ape"].float(),
                    )
                    reference.write_cache(*args_write, requests, positions, cache)
                    touched = {name: [] for name in cache.buffers()}
                    for request, position in zip(requests, positions):
                        if not request:
                            continue
                        touched["kv"].append((request, position))
                        touched["tail_key"].append((request, position % 4))
                        touched["tail_gate"].append((request, position % 4))
                        if position % 4 == 3:
                            touched["index"].append((request, position // 4))
                            touched["scale"].append((request, position // 4))
                    for name, tensor in device_cache.buffers().items():
                        for index in touched[name]:
                            actual = tensor[index].detach().cpu()
                            expected = getattr(cache, name)[index]
                            if name == "index":
                                a = actual.view(torch.float8_e4m3fn).float()
                                b = expected.view(torch.float8_e4m3fn).float()
                                compare(f"{tag}/written_index/{index}", a, b)
                            else:
                                compare(
                                    f"{tag}/written_{name}/{index}",
                                    actual,
                                    expected,
                                    exact=name in ("tail_gate", "scale"),
                                )
                            # Keep the next step's oracle on the actual old state.
                            getattr(cache, name)[index].copy_(actual)
                            before[name][index].copy_(tensor[index])
                        predicate(
                            f"{tag}/untouched_{name}",
                            torch.equal(
                                tensor.view(torch.uint8), before[name].view(torch.uint8)
                            ),
                        )
                    iq, iq_scale = reference.quantize_index(
                        reference.hadamard(details["raw_index_query"])
                    )
                    compare(
                        tag + "/query_bytes", details["index_query"], iq, exact=True
                    )
                    compare(
                        tag + "/query_scale",
                        details["index_query_scale"],
                        iq_scale,
                        exact=True,
                    )
                    scores = reference.index_scores(
                        details["index_query"],
                        details["index_query_scale"],
                        details["head_weights"],
                        requests,
                        positions,
                        cache,
                    )
                    valid = torch.isfinite(scores)
                    predicate(
                        tag + "/score_mask",
                        torch.isfinite(details["scores"][valid]).all(),
                    )
                    if valid.any():
                        compare(
                            tag + "/scores",
                            details["scores"][valid],
                            scores[valid],
                            1e-5,
                        )
                    expected_selection = reference.select_tokens(
                        details["scores"], positions
                    )
                    compare(
                        tag + "/selected_exact_own_topk",
                        details["selected"],
                        expected_selection,
                        exact=True,
                    )
                    absorbed = reference.absorb(
                        details["query"], weights["kv_b_proj"].weight
                    )
                    compare(tag + "/absorbed_query", details["absorbed"], absorbed)
                    latent = reference.attend(
                        details["absorbed"],
                        details["selected"],
                        requests,
                        positions,
                        cache,
                    )
                    compare(tag + "/latent_attention", details["latent"], latent)
                    values = reference.value_project(
                        details["latent"], weights["kv_b_proj"].weight
                    )
                    compare(tag + "/value_projection", details["values"], values)
                    expected_output = linear(
                        details["values"].flatten(1), weights["o_proj"]
                    )
                    for row, request in enumerate(requests):
                        if not request:
                            expected_output[row].zero_()
                    compare(tag + "/output_projection", result, expected_output)
                    if native:
                        for request, position in zip(requests, positions):
                            if request and position % 4 == 3:
                                k = device_cache.tail_key[
                                    request : request + 1
                                ].contiguous()
                                g = device_cache.tail_gate[
                                    request : request + 1
                                ].contiguous()
                                q, scale = native(
                                    k,
                                    g,
                                    device_weights[
                                        "indexer.index_kpool_compress_ape"
                                    ].float(),
                                )
                                written = (
                                    device_cache.index[request, position // 4]
                                    .view(torch.float8_e4m3fn)
                                    .float()
                                )
                                compare(
                                    f"{tag}/native_compressed/{request}",
                                    written,
                                    q[0].float(),
                                )
                                compare(
                                    f"{tag}/native_scale/{request}",
                                    device_cache.scale[request, position // 4],
                                    scale[0],
                                    exact=True,
                                )
                    positions = [
                        p + 1 if r else -1 for r, p in zip(requests, positions)
                    ]
                predicate(
                    label + "/length_commit",
                    all(
                        device_cache.lengths[r] == p
                        for r, p in zip(requests, positions)
                        if r
                    ),
                )
            del device_weights
    if program:
        # Exercise every merge level up to the model's million-token score width,
        # with crowded ties and unequal row lengths, independently of cache size.
        for width in (513, 1025, 4097, 262144):
            torch.manual_seed(width)
            scores = torch.randint(-4, 5, (2, width)).float()
            positions = [width * 4 - 1, min(width, 517) * 4 + 2]
            actual = program.select_tokens(
                scores.to(args.device), torch.tensor(positions, device=args.device)
            )
            compare(
                f"topk_width{width}/exact",
                actual,
                reference.select_tokens(scores, positions),
                exact=True,
            )
    report["device_validated"] = program is not None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ranks", type=int, nargs="+", default=[0, 7])
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 43])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--upstream-source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        any(not 0 <= r < 8 for r in args.ranks)
        or any(l % 4 != 3 or not 0 <= l < 45 for l in args.layers)
        or args.steps < 1
        or (args.device != "cpu" and not args.device.startswith("cuda:"))
    ):
        parser.error(
            "Requires ranks 0..7, DSA layers 3..43, positive steps, and cpu or cuda:N"
        )
    directory = Path(__file__).resolve().parents[1] / "sgl_amd_mono/glm53_flash/gfx936"
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "serving_ready": False,
        "tp8_collectives_validated": False,
        "device_validated": False,
        "sources_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.iterdir()
            if p.suffix in (".cpp", ".py")
        },
    }
    try:
        if args.compile_only:
            binary, manifest = build(args.cache_dir, "dsa.cpp")
            report.update(
                binary=str(binary),
                compiled_program=manifest,
                codec=check_fp8_codec(binary),
            )
        else:
            report["checkpoint"] = inspect_model(args.model_path)
            run(args, report)
        report["completed"] = True
    except Exception as error:
        report.update(
            completed=False, error=str(error), error_type=type(error).__name__
        )
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(text)
        temporary.replace(args.output)
    print(text, end="")
    return int(not report["completed"])


if __name__ == "__main__":
    raise SystemExit(main())
