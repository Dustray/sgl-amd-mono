#!/usr/bin/env python3
"""Experimental GLM-5.3-Flash TP8 text completion using the gfx936 HIP path.

python3 tools/run_glm53_flash_gfx936.py --prompt '1+1=' --max-new-tokens 8
python3 tools/run_glm53_flash_gfx936.py --chat --prompt '你好，请介绍自己。'

Launches eight owned workers after the shared-GPU idle gate. Loads only target
text weights, retains original block-FP8 storage, and serially prefills through
the decode recurrence. This is NOT an SGLang API server or a serving benchmark.
Intermediates are BF16. --activation-quantization fp8 quantizes FP8-weight
linear inputs dynamically per token and 128 channels. Whole-model native
accuracy acceptance is still pending.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sgl_amd_mono.glm53_flash.gfx936.contract import DEFAULT_MODEL, inspect_model

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def stage_weights(source, destination):
    """Read shared-storage shards sequentially into an owned node-local directory."""
    source, destination = Path(source), Path(destination)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    if any(Path(name).name != name for name in names):
        raise ValueError("Checkpoint shard names must be plain filenames")
    required = sum((source / name).stat().st_size for name in names)
    if shutil.disk_usage(destination).free < required + 2**30:
        raise RuntimeError(
            f"Weight staging needs {required / 2**30:.2f} GiB plus 1 GiB free"
        )
    start = time.perf_counter()

    def copy(name):
        original, target = source / name, destination / name
        before = original.stat()
        # A large sequential read avoids network-filesystem mmap fault storms.
        with original.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
        after = original.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source shard changed while staging: {name}")
        if target.stat().st_size != before.st_size:
            raise RuntimeError(f"Incomplete staged shard: {name}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for done, _ in enumerate(pool.map(copy, names), 1):
            print(f"Staged weights: {done}/{len(names)} shards", flush=True)
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        path = source / name
        if path.exists():
            shutil.copyfile(path, destination / name)
    return {
        "source_model_path": str(source.resolve()),
        "staged_bytes": required,
        "shards": len(names),
        "stage_s": time.perf_counter() - start,
    }


def validate_staged_weights(source, staged):
    """Check that a retained checkpoint copy matches the source before reusing it."""
    source, staged = Path(source), Path(staged)
    index_name = "model.safetensors.index.json"
    for name in ("config.json", index_name):
        if (source / name).read_bytes() != (staged / name).read_bytes():
            raise RuntimeError(f"Staged checkpoint has a different {name}: {staged}")
    index = json.loads((source / index_name).read_text())
    names = sorted(set(index["weight_map"].values()))
    if any(Path(name).name != name for name in names):
        raise ValueError("Checkpoint shard names must be plain filenames")
    for name in names:
        target = staged / name
        if not target.is_file() or target.stat().st_size != (source / name).stat().st_size:
            raise RuntimeError(f"Staged checkpoint is missing or incomplete: {target}")
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        if (source / name).exists() and (source / name).read_bytes() != (staged / name).read_bytes():
            raise RuntimeError(f"Staged checkpoint has a different {name}: {staged}")
    return {"reused": True, "model_path": str(staged.resolve()), "shards": len(names)}


def worker(args):
    import torch
    import torch.distributed as distributed

    from sgl_amd_mono.glm53_flash.gfx936.runtime import Model

    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 8 or torch.cuda.device_count() != 8:
        raise RuntimeError("GLM bring-up requires exactly eight visible gfx936 GPUs")
    torch.set_num_threads(args.threads)
    torch.cuda.set_device(local)
    distributed.init_process_group("nccl", timeout=timedelta(seconds=args.timeout))
    progress_path = args.output_dir / f"rank-{rank}.json"
    started = time.perf_counter()

    def progress(layers, allocated):
        save(
            progress_path,
            {
                "rank": rank,
                "stage": "loading",
                "loaded_layers": layers,
                "allocated_gib": allocated / 2**30,
                "elapsed_s": time.perf_counter() - started,
            },
        )

    model = Model(
        args.model_path,
        rank,
        f"cuda:{local}",
        args.context_length,
        cache_dir=args.output_dir / "runtime",
        progress=progress,
        activation_quantization=args.activation_quantization,
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    save(
        progress_path,
        {
            "rank": rank,
            "stage": "loaded",
            "loaded_layers": 45,
            "allocated_gib": torch.cuda.memory_allocated() / 2**30,
            "load_s": load_seconds,
        },
    )
    distributed.barrier(device_ids=[local])
    request = json.loads((args.output_dir / "request.json").read_text())
    outputs = []
    cases = list(request["input_ids"])
    if args.verify_reset:
        cases.append(cases[0])
    previous = {}
    with torch.inference_mode():
        for case, input_ids in enumerate(cases):
            model.reset()
            step_times = []
            logits = None
            for position, token in enumerate(input_ids):
                save(
                    progress_path,
                    {
                        "rank": rank,
                        "stage": "prefill",
                        "case": case,
                        "position": position,
                        "input_tokens": len(input_ids),
                    },
                )
                before = time.perf_counter()
                logits = model.step(token, logits=position == len(input_ids) - 1)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - before)
            generated, decode_times, fingerprints = [], [], []
            for index in range(args.max_new_tokens):
                if args.verify_reset and rank == 0:
                    fingerprints.append(
                        hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest()
                    )
                token = (
                    logits.argmax(-1).to(torch.int64)
                    if rank == 0
                    else torch.zeros(1, dtype=torch.int64, device=f"cuda:{local}")
                )
                distributed.broadcast(token, src=0)
                token_id = int(token.item())
                generated.append(token_id)
                save(
                    progress_path,
                    {
                        "rank": rank,
                        "stage": "decode",
                        "case": case,
                        "generated_tokens": len(generated),
                        "last_token_id": token_id,
                    },
                )
                if (
                    not args.ignore_eos and token_id in request["eos_token_ids"]
                ) or index + 1 == args.max_new_tokens:
                    break
                before = time.perf_counter()
                logits = model.step(token_id)
                torch.cuda.synchronize()
                decode_times.append(time.perf_counter() - before)
            output = {
                "input_ids": input_ids,
                "output_ids": generated,
                "prefill_step_wall_s": step_times,
                "decode_step_wall_s": decode_times,
                "completed_forward_steps": model.position,
                "finite_logits": bool(torch.isfinite(logits).all()),
            }
            if args.verify_reset and rank == 0:
                output["logits_sha256"] = fingerprints
                key = tuple(input_ids)
                if key in previous:
                    original = outputs[previous[key]]
                    if (
                        original["output_ids"] != generated
                        or original["logits_sha256"] != fingerprints
                    ):
                        raise RuntimeError(
                            f"Reset changed token IDs or logits: cases {previous[key]} and {case}"
                        )
                    output["reset_reference_case"] = previous[key]
                    output["reset_bit_equal"] = True
                else:
                    previous[key] = case
            outputs.append(output)
    if rank == 0:
        save(
            args.output_dir / "result.json",
            {
                "completed": True,
                "load_s_rank0": load_seconds,
                "cases": outputs,
                "backend": "glm53_flash_gfx936_standalone_tp8",
                "layers": 45,
                "tp_size": 8,
                "native_accuracy_accepted": False,
                "sglang_serving": False,
                "reset_verified": args.verify_reset,
                "activation_policy": f"{args.activation_quantization}; original block-FP8 weights; serial recurrence prefill",
            },
        )
    distributed.barrier(device_ids=[local])
    save(
        progress_path,
        {
            "rank": rank,
            "stage": "complete",
            "cases": len(outputs),
            "load_s": load_seconds,
            "allocated_gib": torch.cuda.memory_allocated() / 2**30,
        },
    )
    model.close()
    distributed.destroy_process_group()
    return 0


def encode(args):
    from tokenizers import Tokenizer

    path = Path(args.model_path)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    prompts = args.prompt or ["1+1="]
    if args.chat:
        from transformers import PreTrainedTokenizerFast

        chat = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            chat_template=(path / "chat_template.jinja").read_text(),
            eos_token="<|endoftext|>",
        )
        encoded = [
            chat.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="low",
                clear_thinking=True,
            )
            for p in prompts
        ]
        input_ids = [
            list(item["input_ids"] if isinstance(item, Mapping) else item)
            for item in encoded
        ]
    else:
        input_ids = [tokenizer.encode(p).ids for p in prompts]
    if any(
        not ids or len(ids) + args.max_new_tokens > args.context_length
        for ids in input_ids
    ):
        raise ValueError(
            "Every nonempty prompt plus generated tokens must fit --context-length"
        )
    text_config = json.loads((path / "config.json").read_text())["text_config"]
    return tokenizer, {
        "prompts": prompts,
        "input_ids": input_ids,
        "eos_token_ids": text_config["eos_token_id"],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument(
        "--activation-quantization",
        choices=("bf16", "fp8"),
        default="bf16",
        help="fp8: dynamic per-token 128-channel E4M3FN quantization on FP8-weight linears",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument(
        "--verify-reset",
        action="store_true",
        help="Repeat the first prompt after all cases and require identical full logits and token IDs",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--stage-weights-dir",
        type=Path,
        help="Node-local temporary parent (e.g. /dev/shm); stages ~306 GiB, removes it on exit",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.max_new_tokens, args.context_length, args.threads, args.timeout) < 1:
        parser.error("Token counts, threads and timeout must be positive")
    if args.worker:
        return worker(args)
    source_model_path = args.model_path
    inspect_model(source_model_path)
    if args.stage_weights_dir:
        with tempfile.TemporaryDirectory(
            prefix="monokernel-glm53-", dir=args.stage_weights_dir
        ) as directory:
            staging = stage_weights(source_model_path, directory)
            args.model_path = directory
            return launch(args, staging)
    return launch(args, {"source_model_path": source_model_path})


def launch(args, staging):
    from tools.verify_glm53_flash_gfx936 import require_idle

    inspect_model(args.model_path)
    tokenizer, request = encode(args)
    usage = require_idle()
    if args.output_dir is None:
        args.output_dir = (
            ROOT
            / "monokernel_reports/glm53_flash_gfx936"
            / datetime.now(timezone.utc).strftime("standalone_%Y%m%d_%H%M%S")
        )
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save(args.output_dir / "request.json", request)
    source = ROOT / "sgl_amd_mono/glm53_flash/gfx936"
    snapshot = args.output_dir / "source"
    snapshot.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.suffix in (".py", ".cpp"):
            (snapshot / path.name).write_bytes(path.read_bytes())
    (snapshot / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    save(
        args.output_dir / "launch.json",
        {
            "weight_staging": staging,
            "arguments": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            "gpu_usage_before": usage,
            "sources_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source.iterdir()
                if p.suffix in (".py", ".cpp")
            },
        },
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(Path(__file__).resolve()),
        "--worker",
        "--model-path",
        args.model_path,
        "--context-length",
        str(args.context_length),
        "--activation-quantization",
        args.activation_quantization,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--threads",
        str(args.threads),
        "--timeout",
        str(args.timeout),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.ignore_eos:
        command.append("--ignore-eos")
    if args.verify_reset:
        command.append("--verify-reset")
    print(
        f"GLM TP8 bring-up: {args.output_dir}; worker log: {args.output_dir / 'worker.log'}",
        flush=True,
    )
    with (args.output_dir / "worker.log").open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=ROOT,
        )
        save(
            args.output_dir / "worker-process.json",
            {"pid": process.pid, "command": command},
        )
        try:
            status = process.wait(timeout=args.timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if status:
        print(
            f"GLM workers exited {status}; inspect {args.output_dir / 'worker.log'}",
            file=sys.stderr,
        )
        return status
    report = json.loads((args.output_dir / "result.json").read_text())
    report["all_ranks_completed"] = all(
        json.loads((args.output_dir / f"rank-{rank}.json").read_text()).get("stage")
        == "complete"
        for rank in range(8)
    )
    if not report["all_ranks_completed"]:
        raise RuntimeError("GLM workers exited without all eight completion records")
    report["tp8_collectives_exercised"] = True
    for case in report["cases"]:
        case["output_text"] = tokenizer.decode(
            case["output_ids"], skip_special_tokens=False
        )
    save(args.output_dir / "result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
