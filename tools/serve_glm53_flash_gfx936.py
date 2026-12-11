#!/usr/bin/env python3
"""Launch single-request GLM-5.3-Flash FP8 TP8 serving through SGLang.

Uses the verified owned-cache serial decoder for prefill and decode. No MTP,
vision, prefix cache, overlap or native-prefill performance claim. Owned GPU
body graphs are available with --body-graph and validate replay against eager.
The default node-local staging directory needs about 306 GiB free.
"""

import argparse
import hashlib
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from sgl_amd_mono.glm53_flash.gfx936.contract import DEFAULT_MODEL, inspect_model
from sgl_amd_mono.glm53_flash.gfx936.serving import MAX_CONTEXT_LENGTH
from tools.run_glm53_flash_gfx936 import (
    ROOT,
    save,
    stage_weights,
    validate_staged_weights,
)
from tools.verify_glm53_flash_gfx936 import require_idle


def _mirror_log(stream, log):
    console_open = True
    while chunk := os.read(stream.fileno(), 65536):
        log.write(chunk)
        log.flush()
        if console_open:
            try:
                remaining = memoryview(chunk)
                while remaining:
                    remaining = remaining[os.write(sys.stdout.fileno(), remaining) :]
            except OSError:
                console_open = False


def _stop_owned_process(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def launch(args, model_path, staging):
    usage = require_idle()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        SGLANG_AMD_GLM53_FLASH_0518="1",
        SGLANG_USE_FUSED_TOPK_SOFTMAX="0",
        SGLANG_AMD_GLM53_FLASH_REPORT_DIR=str(args.output_dir / "runtime"),
        OMP_NUM_THREADS="4",
        HIP_GRAPH_ACCUMULATE_DISPATCH="0",
    )
    for name in (
        "SGLANG_AMD_FLASH_NEXT_0518",
        "SGLANG_AMD_MONO_0518",
    ):
        environment[name] = "0"
    environment["SGLANG_AMD_GLM53_BODY_GRAPH"] = (
        "1" if getattr(args, "body_graph", False) else "0"
    )
    environment["SGLANG_AMD_PROFILE_RANGES"] = "1" if args.profile else "0"
    if args.profile:
        event_dir = args.output_dir / "profile_events"
        event_dir.mkdir(exist_ok=True)
        environment["SGLANG_AMD_PROFILE_EVENT_DIR"] = str(event_dir)
    else:
        environment.pop("SGLANG_AMD_PROFILE_EVENT_DIR", None)
    command = [
        sys.executable,
        "-u",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--tokenizer-path",
        args.model_path,
        "--served-model-name",
        "GLM-5.3-Flash",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tp-size",
        "8",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--attention-backend",
        "amd_glm53_owned",
        "--moe-runner-backend",
        "triton",
        "--no-ple-offload-embedding",
        "--reasoning-parser",
        "glm45",
        "--tool-call-parser",
        "glm47",
        "--page-size",
        "64",
        "--context-length",
        str(args.context_length),
        "--max-total-tokens",
        str(args.context_length),
        "--max-running-requests",
        "1",
        "--chunked-prefill-size",
        "64",
        "--mem-fraction-static",
        "0.85",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--enable-metrics",
        "--stream-interval",
        "1",
        "--watchdog-timeout",
        "1800",
    ]
    snapshot = args.output_dir / "source"
    snapshot.mkdir(exist_ok=True)
    files = list((ROOT / "sgl_amd_mono/glm53_flash/gfx936").rglob("*.py"))
    files += list((ROOT / "sgl_amd_mono/glm53_flash/gfx936").glob("*.cpp"))
    files += [
        ROOT / "compat/sglang0518/src/sgl_amd_mono_0518" / name
        for name in ("glm53.py", "glm53_config.py")
    ]
    files += [
        ROOT / "sgl_amd_mono/common" / name
        for name in (
            "profiling.py",
            "profile_trace.py",
            "operator_profile.py",
            "operator_graph_profile.py",
        )
    ]
    files += [
        ROOT / "compat/sglang0518/src/sgl_amd_mono_0518/flash_next.py",
        Path(__file__).resolve(),
    ]
    hashes = {}
    for path in files:
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT)
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(
        args.output_dir / "launch.json",
        {
            "command": command,
            "weight_staging": staging,
            "gpu_usage_before": usage,
            "sources_sha256": hashes,
            "experimental_owned_cache": True,
            "native_prefill": False,
            "native_accuracy_accepted": False,
        },
    )
    with (args.output_dir / "server.log").open("wb") as log:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE if args.console_log else log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=ROOT,
        )
        mirror = None
        if args.console_log:
            mirror = threading.Thread(
                target=_mirror_log, args=(process.stdout, log), daemon=True
            )
            mirror.start()
        save(
            args.output_dir / "server-process.json",
            {"pid": process.pid, "command": command},
        )
        print(
            f"Starting GLM TP8 at http://{args.host}:{args.port}; pid={process.pid}; log={args.output_dir / 'server.log'}",
            flush=True,
        )
        try:
            return process.wait()
        except KeyboardInterrupt:
            _stop_owned_process(process)
            return 130
        except BaseException:
            _stop_owned_process(process)
            raise
        finally:
            if mirror is not None:
                mirror.join(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30253)
    parser.add_argument("--context-length", type=int, default=MAX_CONTEXT_LENGTH)
    parser.add_argument("--stage-weights-dir", type=Path, default=Path("/dev/shm"))
    parser.add_argument(
        "--staged-model-path",
        type=Path,
        help="reuse an existing complete checkpoint copy without staging it again",
    )
    parser.add_argument(
        "--no-stage",
        action="store_true",
        help="load directly from --model-path without copying weights to /dev/shm",
    )
    parser.add_argument(
        "--body-graph",
        action="store_true",
        help="capture the owned GPU body and validate logits/caches against eager",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="enable per-layer/operator torch profiler ranges",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--console-log",
        action="store_true",
        help="mirror the SGLang server log to the launching terminal",
    )
    args = parser.parse_args()
    if not 1 <= args.context_length <= MAX_CONTEXT_LENGTH:
        parser.error(f"--context-length must be 1..{MAX_CONTEXT_LENGTH}")
    if args.no_stage and args.staged_model_path is not None:
        parser.error("--no-stage cannot be combined with --staged-model-path")
    inspect_model(args.model_path)
    require_idle()
    with socket.socket() as probe:
        probe.bind((args.host, args.port))
    if args.output_dir is None:
        args.output_dir = (
            ROOT
            / "monokernel_reports/glm53_flash_gfx936"
            / datetime.now(timezone.utc).strftime("serving_%Y%m%d_%H%M%S")
        )
    args.output_dir = args.output_dir.resolve()
    if args.staged_model_path is not None:
        staged_path = args.staged_model_path.resolve()
        inspect_model(staged_path)
        staged = validate_staged_weights(args.model_path, staged_path)
        return launch(
            args,
            str(staged_path),
            staged,
        )
    if args.no_stage:
        return launch(
            args,
            str(Path(args.model_path).resolve()),
            {"direct": True, "model_path": str(Path(args.model_path).resolve())},
        )
    with tempfile.TemporaryDirectory(
        prefix="monokernel-glm53-serving-", dir=args.stage_weights_dir
    ) as directory:
        staging = stage_weights(args.model_path, directory)
        return launch(args, directory, staging)


if __name__ == "__main__":
    raise SystemExit(main())
