#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark DeepSeek V4.1 Flash W4A8 on BW1000 TP8/EP8/DP8 with or without DSpark."""

import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import aiohttp
import requests

from bench_flash_next import ROOT, generate, make_inputs, mean, save, server_info, summarize, wave_metrics, write_csv
from sgl_amd_mono.common.gpus import check_gpus_idle
from sgl_amd_mono.deepseek_v41.gfx936 import GRAPH_ENV, PEER_K1_ENV
from sgl_amd_mono.deepseek_v41.gfx936.rank_cache import CACHE_ENV, MODEL, ROUTED_ENV
from tools.deepseek_v41_cache import resolve_cache


SERVER_MODULE = "sglang.launch_server"
TOPOLOGY = {"tp_size": 8, "ep_size": 8, "attn_dp_size": 8}
BLOCK_SIZE = 5
PAGE_SIZE = 256
RECIPE_ENV = {
    "SGLANG_PLUGINS": "sgl_amd_mono",
    "SGLANG_AMD_DSV41_FULL_K2": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "NCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "SGLANG_OPT_SWIGLU_CLAMP_FUSION": "false",
    "SGLANG_USE_AITER": "0",
    "SGLANG_USE_AITER_AG": "0",
    "SGLANG_ROCM_USE_AITER_MOE": "0",
    "SGLANG_USE_LIGHTOP": "1",
    "SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT": "1",
    "SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE": "1",
    "SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM": "1",
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
    "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "per_rank",
    "SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "per_rank",
    "SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION": "1",
    "SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA": "1",
    "SGLANG_OPT_FLASHMLA_SPARSE_PREFILL": "1",
    "SGLANG_HCU_OPT_ENGRAM_GATE": "1",
    "SGLANG_USE_W4A8_MASKED_HIPC": "1",
    "SGLANG_USE_W4A8_CONTIGUOUS_HIPC": "1",
    "LIGHTOP_PREFILL_SPARSE_PREP_FUSION": "3",
    "SGLANG_DSV4_HC_BF16X3_MIN_ROWS": "4096",
    "SGLANG_DSV41_PAGED_MQA_LOGITS_FREE_MEM_FRACTION": "0.05",
    "SGLANG_KVALLOC_KERNEL": "0",
    "HSA_USERPTR_FOR_PAGED_MEM": "0",
    "SGLANG_HCU_FUSED_MHC_BOUNDARY": "1",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "PYTHONUNBUFFERED": "1",
}


def server_arguments(parser):
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--no-mtp", action="store_true", help="ordinary one-token decode without DSpark")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--weight-cache", type=Path, help="require a verified rank cache matching the expert layout")
    cache.add_argument("--no-weight-cache", action="store_true", help="load the original checkpoint")
    parser.add_argument("--port", type=int, default=33147)
    parser.add_argument("--dist-port", type=int, help="default: allocate a free loopback port")
    parser.add_argument("--context-length", type=int, default=262144)
    parser.add_argument("--mem-fraction-static", type=float, default=0.96)
    parser.add_argument("--startup-timeout", type=int, default=2400)
    parser.add_argument("--allow-busy-gpus", action="store_true", help="warn if the launch GPUs are busy")
    parser.add_argument("--seed", type=int, default=42)


def weight_cache_environment(args):
    if args.no_weight_cache:
        return {CACHE_ENV: ""}
    root = resolve_cache(args.model_path, args.weight_cache)
    if not root:
        return {CACHE_ENV: ""}
    # The source checkpoint is not read by the cache loader. Retain its page cache.
    return {CACHE_ENV: root, "SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE": "0"}


def decode_environment(graph):
    visibility = "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"
    # The same feature switches serve ordinary decode and DSpark with or without replay.
    switches = (visibility, PEER_K1_ENV, "SGLANG_AMD_DSV41_QKV_TP8", "SGLANG_AMD_DSV41_ENGRAM_WKV_TP8",
                "SGLANG_AMD_DSV41_SHARED_EXPERT_TP8",
                "SGLANG_AMD_DSV41_GREEDY_HEAD")
    overrides = {name: os.environ.get(name, "1") for name in switches}
    overrides[ROUTED_ENV] = os.environ.get(ROUTED_ENV, "0")
    overrides[GRAPH_ENV] = str(int(graph))
    if "SGLANG_AMD_DSV41_K3" in os.environ:
        overrides["SGLANG_AMD_DSV41_K3"] = os.environ["SGLANG_AMD_DSV41_K3"]
    if "SGLANG_SIMULATE_ACC_LEN" in os.environ:
        overrides["SGLANG_SIMULATE_ACC_LEN"] = os.environ["SGLANG_SIMULATE_ACC_LEN"]
    if graph:
        # DTK otherwise coalesces the stack into opaque dispatch batches.
        overrides["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"
    return overrides


def required_context(input_len, output_len):
    # DTK accepts input_len < context - 6 and caps generation at context - input_len - 2.
    return input_len + max(7, output_len + 2)


def server_command(args, dist_port):
    # DTK budgets ceil(input / page) pages plus the output, one page and
    # one token. Two spare pages cover the worst case of input rounding.
    pages = (args.context_length + PAGE_SIZE - 1) // PAGE_SIZE
    command = [
        sys.executable, "-m", SERVER_MODULE, "--model-path", str(args.model_path),
        "--host", "127.0.0.1", "--port", str(args.port), "--dist-init-addr", f"127.0.0.1:{dist_port}",
        "--tp-size", "8", "--ep-size", "8", "--dp-size", "8",
        "--enable-dp-attention", "--enable-dp-lm-head",
        "--moe-runner-backend", "deep_gemm", "--moe-a2a-backend", "deepep", "--deepep-mode", "auto",
        "--trust-remote-code", "--json-model-override-args", '{"vision_n_layers":0}',
        "--disable-radix-cache", "--disable-cuda-graph", "--cuda-graph-backend-prefill", "disabled",
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--context-length", str(args.context_length),
        "--max-total-tokens", str(max(2048, (pages + 2) * PAGE_SIZE)),
        "--chunked-prefill-size", "2048", "--max-running-requests", "8",
        "--dist-timeout", "900", "--watchdog-timeout", "900",
        "--random-seed", str(args.seed), "--enable-cache-report", "--stream-interval", "1",
        "--skip-server-warmup",
    ]
    if not args.no_mtp:
        command.extend([
            "--speculative-algorithm", "DSPARK", "--speculative-dspark-block-size", str(BLOCK_SIZE),
            "--speculative-moe-a2a-backend", "deepep", "--speculative-moe-runner-backend", "deep_gemm",
        ])
    return command


def launch_command(directory, command, overrides):
    environment = os.environ | overrides
    with (directory / "server.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-c",
             "from triton.runtime import driver; print(driver.active.get_current_target())"],
            cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            check=True, timeout=120,
        )
        return subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def stop_serving(server, wrapped):
    if server.poll() is None and wrapped:
        for process in Path("/proc").glob("[0-9]*"):
            pid = int(process.name)
            try:
                if os.getpgid(pid) != server.pid:
                    continue
                cmd = (process / "cmdline").read_bytes().split(b"\0")
                if cmd[1:3] == [b"-m", SERVER_MODULE.encode()]:
                    os.kill(pid, signal.SIGTERM)
                    break
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        else:
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=20)
            raise

    # Reap the owned workers even if the main process already exited.
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=20)


@contextmanager
def running_server(args, directory, *, command_prefix=(), environment_overrides=None):
    with socket.socket() as http:
        http.bind(("127.0.0.1", args.port))
        dist_port = available_dist_port(args.dist_port)
    with TemporaryDirectory(prefix="monokernel-dsv41-triton-") as cache:
        overrides = RECIPE_ENV | {"TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR", cache)}
        overrides.update(weight_cache_environment(args))
        overrides.update(environment_overrides or {})
        command = [*command_prefix, *server_command(args, dist_port)]
        launch = {"command": command, "environment_overrides": overrides}
        save(directory / "launch.json", launch)
        server = launch_command(directory, command, overrides)
        url = f"http://127.0.0.1:{args.port}"
        print(f"Loading DeepSeek V4.1 on {url}, PID {server.pid}. Log {directory / 'server.log'}", flush=True)
        try:
            launch["pid"] = server.pid
            save(directory / "launch.json", launch)
            deadline = time.monotonic() + args.startup_timeout
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with {server.returncode}. See {directory / 'server.log'}")
                try:
                    # /health can enqueue single-rank generation on a cold DSpark server.
                    # Wait for all schedulers without injecting work before the warmup.
                    response = requests.get(f"{url}/server_info", timeout=(3, 90))
                    if response.ok and len(response.json().get("internal_states", ())) == TOPOLOGY["tp_size"]:
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Server startup exceeded {args.startup_timeout} seconds")
            yield url
        finally:
            stop_serving(server, wrapped=bool(command_prefix))
            launch["returncode"] = server.returncode
            save(directory / "launch.json", launch)


def available_dist_port(requested):
    from sglang.srt.server_args import envs
    from sglang.srt.utils.network import get_free_port_below_ephemeral, is_port_available

    # DP8 derives its ZMQ endpoints from the rendezvous port. Keep the whole
    # range below ephemeral ports so outgoing connections cannot occupy it.
    derived_count = 6 + (TOPOLOGY["attn_dp_size"] if envs.SGLANG_RUST_SERVER.get() else 0)
    for _ in range(1 if requested else 64):
        port = requested or get_free_port_below_ephemeral(high=29999 - derived_count)
        base = port - derived_count - 1 if port + derived_count > 65535 else port + 1
        ports = [port, *range(base, base + derived_count)]
        busy = [value for value in ports if not is_port_available(value)]
        if not busy:
            return port
        if requested:
            raise ValueError(f"--dist-port {requested} requires available ports {ports}. Busy ports: {busy}")
    raise RuntimeError("Could not allocate a free DeepSeek DP8 port range after 64 candidates")


def check_server(info, model_path, input_len, output_len, batch_size, *, no_mtp=False):
    expected = TOPOLOGY | {
        "speculative_algorithm": None if no_mtp else "DSPARK",
        "speculative_dspark_block_size": None if no_mtp else BLOCK_SIZE,
        "enable_dp_attention": True, "enable_dp_lm_head": True,
        "moe_a2a_backend": "deepep", "moe_runner_backend": "deep_gemm",
        "disable_radix_cache": True, "disable_cuda_graph": True, "stream_interval": 1,
    }
    # SGLang resolves the legacy --dp-size 8 with DP attention to attn_dp_size=8
    # and a single scheduler replica. Older servers report just dp_size.
    actual = {"attn_dp_size": info.get("dp_size")} | info
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"Expected {field}={value!r}, server reports {actual.get(field)!r}")
    if info.get("incremental_streaming_output"):
        raise ValueError("The benchmark requires cumulative output IDs in the stream")
    if Path(info["model_path"]).resolve() != model_path.resolve():
        raise ValueError(f"Expected model {model_path}, server reports {info['model_path']}")
    minimum = required_context(input_len, output_len)
    if info["context_length"] < minimum:
        raise ValueError(f"Generating the requested tokens requires --context-length >= {minimum}")
    capacity = info.get("max_total_tokens")
    paged_input = (input_len + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
    if capacity is not None and capacity < paged_input + output_len + PAGE_SIZE + 1:
        raise ValueError("The server KV pool cannot hold the paged prompt, requested output and decode reserve")
    if batch_size > info["max_running_requests"]:
        raise ValueError("Workload exceeds the server running-request limit")


def case_inputs(model_path, length, batch_size, seed):
    # Keep a profile's inputs identical to the same case in a benchmark matrix.
    return make_inputs(model_path, [length], batch_size, seed)[length]


async def _pinned_wave(url, prompts, output_tokens, first_rank, no_mtp):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        started = time.perf_counter()
        results = await asyncio.gather(*(generate(session, url, ids, output_tokens, routed_dp_rank=rank)
                                         for rank, ids in enumerate(prompts, first_rank)))
        elapsed = time.perf_counter() - started
        for rank, result in enumerate(results, first_rank):
            if result.get("dp_rank") != rank or bool(result.get("spec_verify_ct")) == no_mtp:
                raise RuntimeError(f"Unexpected decode mode or DP rank, expected rank {rank}")
        return wave_metrics(results, elapsed, output_tokens)


async def timed_wave(url, ids, output_tokens, rank, *, no_mtp=False):
    return await _pinned_wave(url, [ids], output_tokens, rank, no_mtp)


def _benchmark_wave(url, prompts, output_len, *, no_mtp=False):
    return asyncio.run(_pinned_wave(url, prompts, output_len, 0, no_mtp))


def run_benchmark(args, directory, url):
    info = server_info(url)
    save(directory / "server_info.json", info)
    check_server(info, args.model_path, max(args.input_len), max(args.output_len), max(args.batch_size), no_mtp=args.no_mtp)
    graph = {state.get("amd_deepseek_v41_gfx936", {}).get("graph.enabled", False)
             for state in info["internal_states"]}
    if graph != {args.graph}:
        raise ValueError("Monokernel layer graph mode differs from the requested --graph setting")
    inputs = {length: case_inputs(args.model_path, length, max(args.batch_size), args.seed)
              for length in args.input_len}
    save(directory / "inputs.json", inputs)

    phase = "decode" if args.no_mtp else "target_verify"
    keys = {"k1_launches": f"K1.candidate.{phase}", "full_k2_launches": f"K2.full.candidate.{phase}"}
    peer = "idle" if args.no_mtp else "idle_verify"
    mode = "graph" if args.graph else "eager"
    keys["peer_k1_launches"] = f"K1.candidate.{peer}"
    keys["greedy_head_calls"] = f"head.{mode}.{phase}"
    if os.environ.get("SGLANG_AMD_DSV41_K3") == "1":
        keys.update(k3_launches="K3.launch", k3_proposals_reused="K3.reuse")
    if args.graph:
        keys["graph_replays"] = f"graph.{phase}.replays"
        keys["graph_peer_replays"] = f"graph.{peer}.replays"
        keys["multi_source_replays"] = f"K2.multi.{phase}"

    def launches():
        states = [s["amd_deepseek_v41_gfx936"] for s in server_info(url)["internal_states"]]
        totals = {key: sum(s.get(counter, 0) for s in states) for key, counter in keys.items()}
        if args.graph:
            # All ranks replay once per step, including idle expert peers.
            steps = [s.get(keys["graph_replays"], 0) + s.get(keys["graph_peer_replays"], 0)
                     for s in states]
            if (sorted(s["rank"] for s in states) != list(range(8))
                    or len(set(steps)) != 1):
                raise RuntimeError(f"Inconsistent monokernel graph replays across ranks: {steps}")
        return totals, {s["rank"]: s.get(f"graph.{phase}.replays", 0) for s in states}

    report = {
        "complete": False, "argv": sys.argv, "url": url, "variant": "full_k2", "mtp": not args.no_mtp,
        "graph": args.graph,
        "input_sha256": {length: hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                         for length, ids in inputs.items()},
        "cases": [],
    }
    try:
        for batch in sorted(args.batch_size):
            for n in args.input_len:
                for m in args.output_len:
                    prompts = inputs[n][:batch]
                    for _ in range(args.warmups):
                        _benchmark_wave(url, prompts, min(m, 64), no_mtp=args.no_mtp)
                    before, before_by_rank = launches()
                    samples = []
                    for iteration in range(args.repeats):
                        sample = _benchmark_wave(url, prompts, m, no_mtp=args.no_mtp)
                        samples.append(sample)
                        decode_tps = sample["decode_tps"]
                        decode = f"{decode_tps:.2f} tok/s" if decode_tps is not None else "-"
                        print(f"B{batch} {n}→{m} #{iteration + 1}  "
                              f"TTFT {sample['requests'][0]['ttft_s'] * 1000:.2f} ms  "
                              f"decode {decode}", flush=True)
                    summary = summarize((batch, n, m), samples)
                    after, after_by_rank = launches()
                    summary.update({k: value - before[k] for k, value in after.items()})
                    k1, k2 = summary["k1_launches"], summary["full_k2_launches"]
                    if k1 <= 0 or k1 % 40 or k1 != k2:
                        raise RuntimeError(f"Expected paired target launches, got {k1} K1 and {k2} full K2")
                    if args.graph:
                        expected = [0] * 8
                        for sample in samples:
                            for r in sample["requests"]:
                                expected[r["dp_rank"]] += m - 1 if args.no_mtp else r["spec_verify_ct"]
                        # The overlap scheduler can enqueue one more step per request before EOS.
                        replays = [after_by_rank[i] - before_by_rank[i] for i in range(8)]
                        if (any(not n <= replays[i] <= n + (len(samples) if n else 0)
                                for i, n in enumerate(expected)) or sum(replays) * 40 != k1):
                            raise RuntimeError(f"Expected {expected} active steps plus optional overlap, "
                                               f"got {replays} with {k1} K1 launches")
                        if batch > 1 and not summary["multi_source_replays"]:
                            raise RuntimeError("No concurrent multi-source TP8 graph steps")
                        summary["graph_replays_by_rank"] = replays
                    report["cases"].append(summary | {"samples": samples})
                    save(directory / "results.json", report)
                    line = (f"B{batch} {n}→{m} mean  TTFT {mean(summary, 'ttft_s', 1000)} ms  "
                            f"TPOT {mean(summary, 'tpot_s', 1000)} ms  E2E {mean(summary, 'e2e_s')} s")
                    if not args.no_mtp:
                        line += (f"  accept len {mean(summary, 'accept_length')}  "
                                 f"accept rate {mean(summary, 'accept_rate', 100)}%")
                    print(line, flush=True)
        write_csv(directory / "summary.csv", report["cases"], "deepseek_v41",
                  "full_k2_graph" if args.graph else "full_k2")
        report["complete"] = True
    finally:
        save(directory / "results.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    server_arguments(parser)
    parser.add_argument("--url", help="attach to a running server with the same recipe")
    parser.add_argument("--graph", action="store_true",
                        help="replay target layers and the eligible greedy head with local HIP graphs "
                             "(recommended with DSpark, SGLang graphs stay disabled)")
    parser.add_argument("--batch-size", type=int, nargs="+", default=[1])
    parser.add_argument("--input-len", type=int, nargs="+", default=[512])
    parser.add_argument("--output-len", type=int, nargs="+", default=[64])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not all(1 <= batch <= 8 for batch in args.batch_size):
        parser.error("--batch-size must be between 1 and 8")
    if args.graph and max(args.batch_size) > 1 and not args.url and os.environ.get(ROUTED_ENV) != "1":
        parser.error(f"Multi-request --graph requires {ROUTED_ENV}=1")
    if min(args.input_len) < 1 or min(args.output_len) < 2 or args.warmups < 0 or args.repeats < 1:
        parser.error("Require positive prompt/repeat counts, at least two output tokens and nonnegative warmups")
    minimum = required_context(max(args.input_len), max(args.output_len))
    if not args.url and args.context_length < minimum:
        parser.error(f"Generating the requested tokens requires --context-length >= {minimum}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = (args.output_dir or ROOT / "bench_results" / f"deepseek_v41_full_k2_{stamp}").resolve()
    directory.mkdir(parents=True)
    if args.url:
        run_benchmark(args, directory, args.url.rstrip("/"))
    else:
        check_gpus_idle(require=not args.allow_busy_gpus)
        with running_server(args, directory, environment_overrides=decode_environment(args.graph)) as url:
            run_benchmark(args, directory, url)
    print(f"Results {directory}", flush=True)


if __name__ == "__main__":
    main()
