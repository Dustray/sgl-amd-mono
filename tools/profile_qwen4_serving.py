# SPDX-License-Identifier: Apache-2.0
"""Capture Qwen4 gfx936 TP4 Monokernel decode stages as a per-CU Perfetto trace."""

import argparse
import gzip
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from datetime import datetime
from tempfile import TemporaryDirectory

import requests

from bench_flash_next import server_exit_detail, stop_server
from sgl_amd_mono.common.gpus import gpu_usage
from tools import merge_flash_next_stage_timing as merger
from tools.profile_flash_next_serving import ROOT, prompts, request_json, save, stage_progress


DEFAULT_MODEL = Path("/public/home/panyq/yiny/modelscope/models/Qwen--Qwen4-35B-A3B/snapshots/master")
QWEN4_SEGMENTS = {
    "entry": {612: "tp.publish wait"},
    "gdn": {310: "qkvz fold", 313: "output fold", 316: "qkvz K4 dots + beta/alpha projection", 317: "output K2 dots"},
    "post": {
        10: "attn peer epoch + residual gates", 11: "attn.publish", 13: "attn.reduce + inject.add", 14: "attn.peer wait",
        20: "attn inject gates", 21: "attn inject add",
        40: "router logits + shared gate + residual gates + shared expert gate/up",
        41: "top8 select", 42: "routed expert gate+up gemv", 44: "SiLU + expert down gemv", 45: "combine routed/shared experts",
        46: "moe peer epoch", 47: "moe.publish", 49: "moe.reduce", 50: "moe.peer wait", 52: "moe inject add",
        55: "moe.reduce + inject add",
    },
}
WAIT_OR_GAP = re.compile(r"\b(?:wait|gap)\b", re.IGNORECASE)


def selected_cards():
    cards = tuple(int(card) for card in (os.environ.get("HIP_VISIBLE_DEVICES") or "0,1,2,3").split(","))
    if len(cards) != 4 or len(set(cards)) != 4 or min(cards) < 0:
        raise ValueError("HIP_VISIBLE_DEVICES must select four distinct physical card IDs")
    return cards


def wait_until_ready(server, url, log_path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            detail = server_exit_detail(log_path)
            raise RuntimeError(f"Qwen4 server exited with {server.returncode}; see {log_path}\n{detail}")
        try:
            if requests.get(url + "/health", timeout=3).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError(f"Qwen4 server did not become ready within {timeout}s; see {log_path}")


def generate(url, input_ids, output_tokens):
    result = request_json(url, "/generate", {
        "input_ids": input_ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": output_tokens, "ignore_eos": True},
    })
    meta = result["meta_info"]
    if (meta["prompt_tokens"], meta["completion_tokens"], meta.get("cached_tokens", 0), meta.get("num_retractions", 0)) != (
        len(input_ids), output_tokens, 0, 0,
    ):
        raise RuntimeError(f"Request token/cache/retraction contract failed: {meta}")
    return result


def validate_decode(info, steps, decode_graph):
    expected = {"tp_size": 4, "dtype": "bfloat16", "cuda_graph_backend_decode": "full" if decode_graph else "disabled",
                "cuda_graph_backend_prefill": "disabled", "speculative_algorithm": None}
    for key, value in expected.items():
        if info[key] != value:
            raise RuntimeError(f"Qwen4 profile requires {key}={value!r}; server reported {info[key]!r}")
    state = info["internal_states"][0].get("amd_qwen4_gfx936")
    if state is None or state["decode_steps"] != steps or state["kernel_executions"] != steps * 83:
        raise RuntimeError(f"Expected {steps} Qwen4 Monokernel decode steps with 83 launches per step")
    graph_steps, eager_steps = (steps, 0) if decode_graph else (0, steps)
    if (state["graph_replays"], state["eager_steps"], state["captured_batch_sizes"]) != (
        graph_steps, eager_steps, [1] if decode_graph else [],
    ):
        raise RuntimeError(f"Expected {graph_steps} Graph replays and {eager_steps} eager steps, got "
                           f"{state['graph_replays']} Graph replays, {state['eager_steps']} eager steps, "
                           f"and capture batch sizes {state['captured_batch_sizes']}")


def capture(arguments, directory, prompt, cards):
    runtime = directory / "runtime"
    runtime.mkdir()
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", arguments.port))
        port = connection.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    first_step = 3 * arguments.warmup + 1
    overrides = {
        "HIP_VISIBLE_DEVICES": ",".join(map(str, cards)),
        "QWEN4_MODEL_PATH": str(arguments.model_path),
        "SGLANG_AMD_FLASH_REPORT_DIR": str(runtime),
        "SGLANG_AMD_QWEN4_PROFILE_DIR": str(runtime),
        "SGLANG_AMD_QWEN4_PROFILE_FIRST_STEP": str(first_step),
        "SGLANG_AMD_QWEN4_PROFILE_STEPS": str(arguments.cu_steps),
    }
    command = ["bash", str(ROOT / "launch_qwen4_mono.sh"), "--port", str(port), "--skip-server-warmup", "--random-seed", "42"]
    if arguments.decode_graph:
        command += ["--cuda-graph-backend-decode", "full", "--cuda-graph-max-bs-decode", "1",
                    "--cuda-graph-bs-decode", "1", "--disable-cuda-graph-padding"]
    log_path = directory / "server.log"
    with log_path.open("w") as log:
        server = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **overrides},
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    launch = {"pid": server.pid, "command": command, "environment_overrides": overrides, "stopped": False}
    try:
        save(directory / "launch.json", launch)
        print(f"Qwen4 loading, PID {server.pid}; log: {log_path}", flush=True)
        wait_until_ready(server, url, log_path, arguments.startup_timeout)
        for _ in range(arguments.warmup):
            generate(url, prompt["input_ids"], 4)
        validate_decode(request_json(url, "/server_info"), first_step - 1, arguments.decode_graph)
        decode_mode = "Graph" if arguments.decode_graph else "eager"
        print(f"Capturing {decode_mode} decode steps {first_step} through {first_step + arguments.cu_steps - 1}", flush=True)
        save(directory / "response.json", generate(url, prompt["input_ids"], arguments.output_tokens))
        info = request_json(url, "/server_info")
        validate_decode(info, first_step + arguments.output_tokens - 2, arguments.decode_graph)
        save(directory / "server_info.json", info)
    finally:
        stop_server(server)
        launch.update(stopped=True, returncode=server.returncode)
        save(directory / "launch.json", launch)


def normalize_perfetto(source, output):
    """Remove wait spans and encode boundaries consistently at Perfetto's ns resolution."""
    with gzip.open(source, "rt") as stream:
        trace = json.load(stream)
    events = [event for event in trace["traceEvents"] if not (
        merger.is_idle(event) or event["ph"] == "X" and WAIT_OR_GAP.search(event["name"])
    )]
    grid = {}
    for event in events:
        if event["ph"] != "X":
            continue
        start = round(event["ts"] * 1000)
        end = round((event["ts"] + event["dur"]) * 1000)
        # Keep decimal input inside the correct integer-nanosecond bucket.
        event["ts"] = (start + 0.01) / 1000
        event["dur"] = (end - start + 0.01) / 1000
        if event["cat"] == "grid_stage":
            grid.setdefault(event["pid"], []).append((start, end, event))
    # Adjacent all-CU spans can overlap while some blocks advance to the next stage.
    for rank, spans in grid.items():
        lane_ends = []
        for start, end, event in sorted(spans, key=lambda span: span[:2]):
            lane = next((i for i, last in enumerate(lane_ends) if last <= start), len(lane_ends))
            if lane == len(lane_ends):
                lane_ends.append(end)
                if lane:
                    events.append({"ph": "M", "name": "thread_name", "pid": rank, "tid": merger.GRID_TID + lane,
                                   "args": {"name": f"grid (all CUs): overlapping stages {lane + 1}"}})
            else:
                lane_ends[lane] = end
            event["tid"] += lane
    trace["traceEvents"] = events
    with gzip.open(output, "wt", compresslevel=1) as stream:
        json.dump(trace, stream, separators=(",", ":"))


def export_capture(directory, expected_steps, decode_graph):
    import torch

    from sgl_amd_mono.qwen38_flash_next.gfx936 import cu_timing, stage_timing

    original_segments, original_sync_stages = stage_timing.SEGMENTS, merger.SYNC_STAGES
    stage_timing.SEGMENTS = {**original_segments, **{
        kind: {**original_segments[kind], **labels} for kind, labels in QWEN4_SEGMENTS.items()
    }}
    merger.SYNC_STAGES = (614, 14, 50, 514, 634)
    output = directory / "qwen4_tp4_per_cu_compute.perfetto.json.gz"
    expected_graph_steps = expected_steps if decode_graph else []
    try:
        with TemporaryDirectory(dir=directory, prefix=".merge-") as temporary:
            work = Path(temporary)
            ranks = []
            for rank in range(4):
                raw = torch.load(directory / "runtime" / f"rank-{rank}.pt", weights_only=True, map_location="cpu")
                if raw["rank"] != rank or raw["steps"] != expected_steps or len(raw["blocks"]) != 80:
                    raise RuntimeError(f"Unexpected Qwen4 timing capture for rank {rank}")
                if raw["graph_steps"] != expected_graph_steps:
                    raise RuntimeError(f"Unexpected Qwen4 Graph replay steps on rank {rank}: {raw['graph_steps']}")
                if rank == 0:
                    stages = raw["stages"][:, 0]
                    if (stages == 612).any():
                        stage_timing.SEGMENTS["entry"][613] = "tp.reduce + expand branches"
                        stage_timing.SEGMENTS["entry"][620] = "entry.complete"
                    if not (stages == 46).any():
                        stage_timing.SEGMENTS["post"][44] = "SiLU + expert down gemv + MoE peer epoch"
                        stage_timing.SEGMENTS["post"][47] = "moe combine + publish"
                    elif not (stages == 45).any():
                        stage_timing.SEGMENTS["post"][46] = "moe combine + peer epoch"
                base = min(int(block[0, 1]) for block in raw["blocks"])
                stage = stage_timing.export_trace(raw["stages"], work / f"stage-timing-decode-rank-{rank}.json",
                                                  raw["clock_khz"], rank, base=base)
                cu = cu_timing.export_trace(raw["blocks"], work / f"cu-timing-decode-rank-{rank}.json",
                                            raw["clock_khz"], rank, base=base)
                if stage["steps"] != len(expected_steps) or cu["compute_units"] != 80 or cu["migrated_launch_count"]:
                    raise RuntimeError(f"Incomplete Qwen4 stage or CU trace on rank {rank}")
                ranks.append({"rank": rank, "physical_cus": cu["compute_units"],
                              "kernel_binaries": {name: item["binary_sha256"] for name, item in raw["programs"].items()}})
            progress = stage_progress("qwen4", "cu-timing merge")
            traces = merger.load(work, progress=progress)
            cu_traces = merger.load_cu(work, progress=progress)
            for _, _, spans in traces:
                for event in spans:
                    if event["name"] == "ple" and event.get("args", {}).get("depth") == merger.LAUNCH_DEPTH:
                        event["name"] = "layer 1 ple"
            for _, _, events in cu_traces:
                for event in events:
                    args = event.get("args", {})
                    if args.get("kernel") == "ple":
                        args["layer"] = 1
                    elif args.get("kernel") == "tail":
                        args["layer"] = 40
            merged = work / "merged.json.gz"
            alignment = merger.merge(traces, merged, cu_traces, progress=progress)
            del traces, cu_traces
            normalize_perfetto(merged, work / output.name)
            (work / output.name).replace(output)
    finally:
        stage_timing.SEGMENTS, merger.SYNC_STAGES = original_segments, original_sync_stages
    save(directory / "trace-summary.json", {"trace": str(output), "absolute_decode_steps": expected_steps,
                                           "graph_replay_steps": expected_graph_steps,
                                           "ranks": ranks, "alignment": alignment})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mono", "monokernel"), default="monokernel", help="Qwen4 TP4 Monokernel mode")
    parser.add_argument("--cu-stages", action="store_true", help="record per-CU stages (enabled by default)")
    parser.add_argument("--cu-steps", type=int, default=2)
    parser.add_argument("--input-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, help="request output cap (default: --cu-steps plus the prefill token)")
    parser.add_argument("--batch-size", type=int, choices=(1,), default=1)
    parser.add_argument("--decode-graph", action=argparse.BooleanOptionalAction, default=True,
                        help="capture full Decode Graph replay (default: enabled)")
    parser.add_argument("--warmup", type=int, default=2, help="number of untimed four-token warmup requests")
    parser.add_argument("--model-path", type=Path, default=os.environ.get("QWEN4_MODEL_PATH", DEFAULT_MODEL))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--port", type=int, default=0, help="HTTP port (default: choose an available port)")
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument("--allow-busy-gpus", action="store_true")
    arguments = parser.parse_args()
    if arguments.output_tokens is None:
        arguments.output_tokens = arguments.cu_steps + 1
    if not 1 <= arguments.cu_steps < arguments.output_tokens:
        parser.error("--cu-steps must be positive and <= --output-tokens - 1")
    longest_output = max(arguments.output_tokens, 4) if arguments.warmup else arguments.output_tokens
    if arguments.warmup < 0 or arguments.input_tokens < 1 or arguments.input_tokens + longest_output > 4096:
        parser.error("input must be positive, warmups nonnegative, and every request must fit the 4096-token context")
    if not 0 <= arguments.port <= 65535 or arguments.startup_timeout < 1:
        parser.error("--port must be in 0..65535 and --startup-timeout must be positive")
    try:
        cards = selected_cards()
    except ValueError as error:
        parser.error(str(error))
    usage = gpu_usage(samples=1)
    busy = {card: usage[card] for card in cards if usage and card in usage and (usage[card][0] > 5 or usage[card][1] > 10)}
    if busy:
        message = f"Selected TP4 cards are busy (VRAM %, compute %): {busy}"
        if not arguments.allow_busy_gpus:
            parser.error(message)
        print(message, flush=True)
    arguments.model_path = arguments.model_path.resolve()
    prompt, = prompts(arguments.model_path / "tokenizer-compat", arguments.input_tokens, arguments.batch_size)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = arguments.output_dir or ROOT / "profiles" / f"{stamp}_qwen4_tp4_csteps{arguments.cu_steps}"
    directory = directory.resolve()
    directory.mkdir(parents=True)
    save(directory / "prompt.json", prompt)
    save(directory / "capture.json", {"mode": arguments.mode, "devices": cards, "gpu_before": usage,
                                      "decode_graph_backend": "full" if arguments.decode_graph else "disabled",
                                      "warmups": arguments.warmup, "output_tokens": arguments.output_tokens})
    capture(arguments, directory, prompt, cards)
    first_step = 3 * arguments.warmup + 1
    output = export_capture(directory, list(range(first_step, first_step + arguments.cu_steps)), arguments.decode_graph)
    print(output)


if __name__ == "__main__":
    main()
