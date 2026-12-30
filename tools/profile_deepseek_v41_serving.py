#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace DeepSeek V4.1 gfx936 HIP kernels, copies and per-CU decode stages."""

import argparse
import asyncio
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import aiohttp

from bench_deepseek_v41 import (
    TOPOLOGY, case_inputs, check_server, decode_environment, required_context, running_server, server_arguments,
)
from bench_flash_next import ROOT, generate, save, server_info
from sgl_amd_mono.common.gpus import check_gpus_idle
from sgl_amd_mono.deepseek_v41.gfx936 import PEER_K1_ENV
from tools.profile_flash_next_serving import hipprof_control


RANKS = range(TOPOLOGY["tp_size"])


def hipprof_command(directory, session):
    if shutil.which("hipprof") is None:
        raise RuntimeError("hipprof was not found on PATH. Pass --no-hipprof to capture device stages only.")
    return [
        "hipprof", "--hip-trace", "--follow-fork", "--trace-off", "--session", session,
        "--output-type", "2", "-o", str(directory / "serving"), "-d", str(directory),
    ]


async def _pinned_wave(url, inputs, output_tokens):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        results = await asyncio.gather(*(
            generate(session, url, ids, output_tokens, routed_dp_rank=rank, capture_clock=True)
            for rank, ids in enumerate(inputs)
        ))
    for rank, result in enumerate(results):
        if result.get("dp_rank") != rank:
            raise RuntimeError(f"Request did not exercise the expected DP rank {rank}")
    return results


def _check_workers(info, key):
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import PROFILE_STATE

    states = [entry.get(PROFILE_STATE, {}) for entry in info.get("internal_states", [])]
    if sorted(state["rank"] for state in states if state.get(key)) != list(RANKS):
        raise RuntimeError(f"Expected eight {key} DeepSeek profile workers. Worker states: {states}")
    return states


def capture_decode(args, directory, url, *, session=None):
    from sgl_amd_mono.common.galaxyprof import save_requests
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import LAYERS

    info = server_info(url)
    check_server(info, args.model_path, args.input_tokens, args.output_tokens, args.batch_size, no_mtp=args.no_mtp)
    graph = {state.get("amd_deepseek_v41_gfx936", {}).get("graph.enabled", False)
             for state in info["internal_states"]}
    if graph != {args.graph}:
        raise ValueError("Monokernel layer graph mode differs from the requested --graph setting")
    ranks = list(range(args.batch_size))
    inputs = case_inputs(args.model_path, args.input_tokens, args.batch_size, args.seed)
    save(directory / "inputs.json", {"input_ids": inputs, "ranks": ranks,
                                     "sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest()})
    for _ in range(args.warmup):
        asyncio.run(_pinned_wave(url, inputs, min(args.output_tokens, 8)))
    runtime = directory / "runtime"
    runtime.mkdir(exist_ok=True)
    (runtime / "stop").unlink(missing_ok=True)
    capture_id = uuid.uuid4().hex
    save(runtime / "arm.json", {"ranks": list(RANKS), "request_ranks": ranks,
                                "steps": args.cu_steps, "skip": args.cu_skip,
                                "mtp": not args.no_mtp, "id": capture_id})
    _check_workers(server_info(url), "armed")
    print(f"Capturing {args.cu_steps} decode steps after skipping {args.cu_skip} on all {len(RANKS)} ranks, "
          f"requests on {ranks}", flush=True)
    if session:
        hipprof_control(session, "--start")
        time.sleep(1)
    try:
        results = asyncio.run(_pinned_wave(url, inputs, args.output_tokens))
        if any(bool(r.get("spec_verify_ct")) == args.no_mtp for r in results):
            raise RuntimeError("Unexpected speculative decoding mode in profile response")
        save(directory / "requests.json", results)
        save_requests("deepseek", runtime / "requests.gprof", capture_id, results)
    finally:
        if session:
            hipprof_control(session, "--stop")
            hipprof_control(session, "--flush")
        (runtime / "stop").touch()
        info = server_info(url)
        save(directory / "server_info.json", info)
        states = _check_workers(info, "saved")
    captured = {state["rank"]: state["verifies"] for state in states}
    first = captured[ranks[0]]
    if (len(first) != args.cu_steps or any(count != LAYERS for _, count in first)
            or any(entries != first for entries in captured.values())):
        raise RuntimeError(f"Decode capture did not cover the same {args.cu_steps} rounds on all selected ranks: {captured}")


def profile_environment(args, runtime):
    return decode_environment(args.graph) | {"SGLANG_AMD_DSV41_PROFILE_DIR": str(runtime)}


def profile_serving(args, directory):
    from sgl_amd_mono.common.galaxyprof import library, prefix as install_prefix
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import BLOCKS, LAYERS

    exporter = install_prefix() / "bin" / "galaxyprof-deepseek"
    if not os.access(exporter, os.X_OK):
        raise RuntimeError(f"Missing {exporter}. Install galaxyprof and its DeepSeek adapter or set GALAXYPROF_PREFIX.")
    library("deepseek")
    check_gpus_idle(require=not args.allow_busy_gpus)
    runtime = directory / "runtime"
    runtime.mkdir()
    overrides = profile_environment(args, runtime)
    session = f"dsv41-cu-{os.getpid()}-{uuid.uuid4().hex[:8]}" if args.hipprof else None
    prefix = hipprof_command(directory, session) if session else ()
    if not session:
        print("HIP kernel and copy collection disabled (--no-hipprof). Capturing device stages only.", flush=True)
    with running_server(args, directory, command_prefix=prefix, environment_overrides=overrides) as url:
        capture_decode(args, directory, url, session=session)
    command = [str(exporter), "merge", "--run-dir", str(directory)]
    if session:
        hip_trace = directory / "serving.db"
        if not hip_trace.is_file() or not hip_trace.stat().st_size:
            raise RuntimeError(f"Missing hipprof trace {hip_trace}. See {directory / 'server.log'}")
    else:
        command.append("--no-hipprof")
    subprocess.run(command, check=True)
    output = directory / "deepseek_v41_serving_per_cu.pftrace"
    summary = json.loads((directory / "trace-summary.json").read_text())
    per_rank = LAYERS * args.cu_steps
    peer_k1 = args.batch_size == 1 and overrides[PEER_K1_ENV] == "1"
    k1, k2 = per_rank * (len(RANKS) if peer_k1 else args.batch_size), per_rank * len(RANKS)
    if (summary["cu_tracks"] != BLOCKS * len(RANKS) or summary["k1_launches"] != k1
            or summary["k2_full_launches"] != k2):
        raise RuntimeError(f"Incomplete CU capture. See {directory / 'trace-summary.json'}")
    print(f"{summary['cu_tracks']} physical CU tracks, {k1} K1, {k2} K2 and {summary['k3_launches']} K3 launches")
    if summary["hip"]:
        for rank in RANKS:
            counts = summary["hip"]["launches_by_rank"].get(str(rank), {})
            expected = 2 if peer_k1 or rank < args.batch_size else 1
            if counts.get("kernels_per_layer_histogram") != {str(expected): per_rank}:
                raise RuntimeError(f"Rank {rank} expected {expected} target kernels per layer: {counts}")
            print(f"Rank {rank}  target layers {counts['target_layer_kernels']} HIP kernels, "
                  f"full step {counts['first_k1_to_next_first_k1' if expected == 2 else 'first_k2_to_next_first_k2']}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serving"], help="trace physical CU activity on TP8/EP8/DP8")
    server_arguments(parser)
    parser.add_argument("--input-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1, help="one request per active DP rank, always trace all 8 GPUs")
    parser.add_argument("--warmup", type=int, help="default 2, or 0 for routed TP8")
    parser.add_argument("--graph", action="store_true",
                        help="profile local HIP graphs for BS1 target layers and the eligible greedy head, "
                             "keeping SGLang graphs disabled")
    parser.add_argument("--cu-steps", type=int, default=2, help="synchronized decode steps to capture")
    parser.add_argument("--cu-skip", type=int, default=8,
                        help="decode steps to skip before capturing (default: 8)")
    parser.add_argument("--hipprof", action=argparse.BooleanOptionalAction, default=True,
                        help="capture HIP kernel and copy tracks (default: enabled)")
    parser.add_argument("--profile-backend", choices=("galaxyprof",), default="galaxyprof", help="galaxyprof is now the default")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    routed_capture = os.environ.get("SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8") == "1"
    if args.warmup is None:
        args.warmup = 0 if routed_capture else 2
    if routed_capture and args.warmup > 0:
        parser.error("Routed TP8 releases EP weights after the first prefill. Use --warmup 0.")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if args.cu_skip < 0:
        parser.error("--cu-skip must be nonnegative")
    if not 1 <= args.batch_size <= 8 or args.input_tokens < 1 or args.output_tokens < 2:
        parser.error("Require batch size 1–8, positive input tokens and at least two output tokens")
    if args.graph and args.batch_size != 1:
        parser.error("--graph requires --batch-size 1")
    if not 1 <= args.cu_steps < args.output_tokens:
        parser.error("--cu-steps must be positive and smaller than --output-tokens")
    minimum = required_context(args.input_tokens, args.output_tokens)
    if args.context_length < minimum:
        parser.error(f"Generating the requested tokens requires --context-length >= {minimum}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = (args.output_dir or ROOT / "profiles" / f"deepseek_v41_serving_{stamp}").resolve()
    directory.mkdir(parents=True)
    print(profile_serving(args, directory), flush=True)


if __name__ == "__main__":
    main()
