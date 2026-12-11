"""Build and reload the Qwen TP8 presharded cache without changing source weights."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from qwen_tp8_cache import BUILD_SOURCE, DEFAULT_ROOT, MARKER, build_manifest, cache_ready, finalize, source_identity


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master")


def request(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=600 if data else 15) as response:
        body = response.read()
        return json.loads(body) if body and "json" in response.headers.get("Content-Type", "") else body.decode()


def source_files(model_path):
    return {path.name: (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
            for path in model_path.glob("model-*.safetensors")}


def serve_once(args, directory, label, *, mtp, build=False, force_original=False, generate=True):
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"port {args.port} is already in use")
    name = label
    command = ["bash", str(ROOT / "launch_api.sh"), "--model", "qwen", "--mode", "native",
               "--mtp", "on" if mtp else "off", "--graph", "off", "--context-length", "4096",
               "--port", str(args.port), "--model-path", str(args.model_path),
               "--qwen-cache-root", str(args.root), "--report-dir", str(directory / name / "runtime")]
    if build:
        command.append("--build-qwen-cache")
    if args.allow_busy_gpus:
        command.append("--allow-busy-gpus")
    command += ["--", "--skip-server-warmup", "--random-seed", "42"]
    if force_original:
        command += ["--load-format", "auto"]
    run_dir = directory / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (run_dir / "server.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    print(f"{name}: started PID {process.pid}, log {run_dir / 'server.log'}", flush=True)
    try:
        deadline = time.monotonic() + args.startup_timeout
        last_notice = 0
        url = f"http://127.0.0.1:{args.port}"
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"{name} service exited {process.returncode}; see {run_dir / 'server.log'}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            elapsed = int(args.startup_timeout - (deadline - time.monotonic()))
            if elapsed - last_notice >= 30:
                print(f"{name}: loading {elapsed}s, /dev/shm free {os.statvfs(args.root.parent).f_bavail * os.statvfs(args.root.parent).f_frsize / 1024**3:.1f} GiB", flush=True)
                last_notice = elapsed
            time.sleep(3)
        else:
            raise TimeoutError(f"{name} service did not become healthy within {args.startup_timeout}s")
        info = request(url + "/server_info")
        if info.get("tp_size") != 8:
            raise RuntimeError(f"{name} service did not start with TP8")
        ids = None
        samples = []
        if generate:
            for _ in range(3 if mtp else 1):
                request(url + "/flush_cache", {})
                output = request(url + "/generate", {"input_ids": [17, 18, 19],
                                                      "sampling_params": {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True}})
                ids = output.get("output_ids")
                if not isinstance(ids, list) or len(ids) != 4:
                    raise RuntimeError(f"{name} generation did not return four IDs: {output}")
                samples.append({"output_ids": ids, "meta_info": output.get("meta_info")})
        (run_dir / "validation.json").write_text(json.dumps({"tp_size": 8, "output_ids": ids,
                            "model_path": info.get("model_path"),
                            "samples": samples}, indent=2) + "\n")
        print(f"{name}: healthy" + (f"; generated {[s['output_ids'] for s in samples]}" if ids else ""), flush=True)
        return ids
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--port", type=int, default=30171)
    parser.add_argument("--startup-timeout", type=int, default=3600)
    parser.add_argument("--allow-busy-gpus", action="store_true")
    parser.add_argument("--mtp-generation-only", action="store_true",
                        help="test native MTP generation from an existing complete TP8 cache")
    parser.add_argument("--mtp-original-only", action="store_true",
                        help="test native MTP generation directly from the original checkpoint")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "monokernel_reports" / "qwen_tp8_cache_prepare")
    args = parser.parse_args()
    args.model_path = args.model_path.resolve(strict=True)
    args.root = args.root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    before_identity = source_identity(args.model_path)
    before_files = source_files(args.model_path)
    if len(before_files) != 131:
        raise RuntimeError(f"expected 131 original Qwen shards; found {len(before_files)}")
    if args.mtp_generation_only and args.mtp_original_only:
        parser.error("select only one MTP test mode")
    if args.mtp_original_only:
        serve_once(args, args.output_dir, "mtp_original", mtp=True, force_original=True)
        return
    if args.mtp_generation_only:
        if not cache_ready(args.model_path, args.root, require_draft=True):
            raise RuntimeError("MTP generation test needs a complete target+draft TP8 cache")
        serve_once(args, args.output_dir, "mtp_generation", mtp=True)
        return
    marker_path = args.root / MARKER
    build_source_path = args.root / BUILD_SOURCE
    if marker_path.exists() and json.loads(marker_path.read_text()).get("source") != before_identity:
        raise RuntimeError("TP8 cache belongs to a changed checkpoint; use a new --root")
    if build_source_path.exists() and json.loads(build_source_path.read_text()) != before_identity:
        raise RuntimeError("checkpoint changed since TP8 cache build began; use a new --root")
    if not marker_path.exists() and not build_source_path.exists():
        if list(args.root.glob("*/TP-8-sig-*/READY")):
            raise RuntimeError("existing TP8 files have no source identity; use a new --root")
        args.root.mkdir(parents=True, exist_ok=True)
        build_source_path.write_text(json.dumps(before_identity, indent=2) + "\n")
    if not cache_ready(args.model_path, args.root, require_draft=True):
        try:
            build_manifest(args.model_path, args.root, require_draft=True)
            print("complete TP8 files already exist; finalizing manifest", flush=True)
        except (OSError, ValueError):
            total = sum(size for _, size, _ in before_files.values())
            free = os.statvfs(args.root.parent).f_bavail * os.statvfs(args.root.parent).f_frsize
            if free < total * 1.15 + 16 * 1024**3:
                raise RuntimeError(f"/dev/shm needs at least {(total * 1.15 + 16 * 1024**3) / 1024**3:.1f} GiB free; has {free / 1024**3:.1f} GiB")
            serve_once(args, args.output_dir, "build", mtp=True, build=True, generate=False)
        manifest = finalize(args.model_path, args.root, require_draft=True)
        (args.output_dir / "cache-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        print(f"existing complete TP8 cache: {args.root}", flush=True)
    if not cache_ready(args.model_path, args.root, require_draft=True):
        raise RuntimeError("TP8 cache did not pass readiness checks")
    original_ids = serve_once(args, args.output_dir, "original", mtp=False, force_original=True)
    reload_ids = serve_once(args, args.output_dir, "reload", mtp=False)
    if reload_ids != original_ids:
        raise RuntimeError(f"reload changed greedy output IDs: {original_ids} -> {reload_ids}")
    serve_once(args, args.output_dir, "mtp_reload", mtp=True, generate=False)
    if source_identity(args.model_path) != before_identity or source_files(args.model_path) != before_files:
        raise RuntimeError("original checkpoint changed during cache preparation")
    print(f"TP8 cache ready and reload verified: {args.root}", flush=True)


if __name__ == "__main__":
    main()
