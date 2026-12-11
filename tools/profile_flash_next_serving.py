import argparse
import asyncio
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import requests

from sgl_amd_mono.common.gpus import check_gpus_idle, gpu_usage
from sgl_amd_mono.common.profile_trace import merge_profiles

ROOT = Path(__file__).resolve().parents[1]


# Per-CU capture sizing, measured 2026-11-13 on 512->64 b1 (one decode step): ~3150 marks per block,
# 254k span events and 66 MB JSON per rank.
CU_MARKS_PER_STEP = 3400
CU_EVENTS_PER_STEP_PER_RANK = 254_000


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prompts(model_path, length, batch_size):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    passage = "A distributed inference system processes requests, maintains its key value cache, and generates one token at a time. Explain the process with concrete examples. "
    results = []
    for prefix in ("Alpha: ", "Beta: ")[:batch_size]:
        token_ids = tokenizer.encode(prefix + passage * (length // 20 + 20), add_special_tokens=False)[:length]
        text = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
        if tokenizer.encode(text, add_special_tokens=False) != token_ids:
            raise ValueError("Prompt does not round-trip to the exact requested token count")
        results.append({"text": text, "input_ids": token_ids, "sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()})
    return results


def request_json(url, endpoint, payload=None):
    timeout = 3600 if endpoint in ("/start_profile", "/stop_profile") else 600
    response = requests.get(url + endpoint, timeout=timeout) if payload is None else requests.post(url + endpoint, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json() if "json" in response.headers.get("content-type", "") else response.text


async def generate(session, url, prompt, output_tokens, index):
    payload = {"text": prompt["text"], "stream": True, "sampling_params": {"temperature": 0, "max_new_tokens": output_tokens, "ignore_eos": True}}
    started = time.time_ns()
    monotonic = time.perf_counter()
    arrivals = []
    events = []
    final = None
    async with session.post(url + "/generate", json=payload) as response:
        response.raise_for_status()
        async for raw in response.content:
            if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                continue
            final = json.loads(raw[6:])
            if "error" in final:
                raise RuntimeError(final)
            count = len(final.get("output_ids", []))
            if count > len(arrivals):
                received = time.time_ns()
                for token in range(len(arrivals), count):
                    arrivals.append((received - started) / 1e9)
                    events.append({"ph": "i", "s": "t", "cat": "client", "name": f"response/token.{token + 1}", "pid": os.getpid(), "tid": index, "ts": received / 1000})
    elapsed = time.perf_counter() - monotonic
    if final is None or len(final.get("output_ids", [])) != output_tokens:
        raise ValueError("Generation did not return the requested number of output tokens")
    metadata = final["meta_info"]
    if metadata["prompt_tokens"] != len(prompt["input_ids"]) or metadata.get("cached_tokens", 0) or metadata.get("num_retractions", 0):
        raise ValueError(f"Request token/cache/retraction contract failed: {metadata}")
    events.append({"ph": "X", "cat": "client", "name": f"request/{index}/HTTP_generate", "pid": os.getpid(), "tid": index, "ts": started / 1000, "dur": (time.time_ns() - started) / 1000, "args": {"input_tokens": len(prompt["input_ids"]), "output_tokens": output_tokens}})
    return {"e2e_s": elapsed, "ttft_s": arrivals[0], "decode_s": arrivals[-1] - arrivals[0], "output_ids": final["output_ids"], "text": final.get("text"), "meta_info": metadata, "token_arrivals_s": arrivals}, events


async def generate_batch(url, inputs, output_tokens):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1200)) as session:
        return await asyncio.gather(*(generate(session, url, prompt, output_tokens, index) for index, prompt in enumerate(inputs)))


def shadow_state(info):
    states = [state["amd_flash_next_monokernel"] for state in info.get("internal_states", []) if "amd_flash_next_monokernel" in state]
    return [{"rank": state["tp_rank"], "acceptance_status": state["acceptance_status"], "whole_decoder_monokernel": state["whole_decoder_monokernel"], "completed_decode_steps": state["completed_decode_steps"], "shadow_checks": len(state["shadow_checks"]), "full_model_shadow_checks": len(state["full_model_shadow_checks"]), "executions": state["executions"]} for state in states]


def stage_progress(mode, label):
    """One progress line per long merge step, with elapsed time since the phase started.

    Reading ~2 GB JSON per rank and writing the merged trace can take many minutes, so a
    progress print distinguishes 'slow' from 'stuck'."""
    started = [time.perf_counter()]

    def show(message):
        now = time.perf_counter()
        print(f"{mode}: [{label}] {message} (+{now - started[0]:.1f}s)", flush=True)
        started[0] = now

    return show


def merge_cu_timing(arguments, mode, directory):
    """Fold the per-rank per-CU captures (runtime/cu-timing-decode-rank-*.json) into one
    gzip Perfetto file next to the main trace, so --cu-stages needs no manual merge step."""
    from tools.merge_flash_next_stage_timing import (
        load,
        load_cu,
        merge,
        print_alignment,
        summarize,
        summarize_cu,
    )

    runtime = directory / "runtime"
    first = arguments.warmup * 3 + 1
    last = first + arguments.cu_steps - 1
    if not any(runtime.glob("stage-timing-*-rank-*.json")) or not any(runtime.glob("cu-timing-*-rank-*.json")):
        raise FileNotFoundError(f"No stage/cu-timing-*-rank-*.json in {runtime}: export runs once the server completes decode "
                                f"step {last} (steps {first}..{last}); check completed_decode_steps in server_info_after.json "
                                "and AMD_FLASH_*_TIMING lines in server.log")
    progress = stage_progress(mode, "cu-timing merge")
    traces = load(runtime, progress=progress)
    cu_traces = load_cu(runtime, progress=progress)
    output = directory / ("inference.mono_only.cu_stages.json.gz" if arguments.mono_only else "inference.perfetto.cu_stages.json.gz")
    alignment = merge(traces, output, cu_traces, progress=progress)
    print_alignment(alignment)
    summary_path = directory / "cu_stages-summary.json"
    summary_path.write_text(json.dumps({"ranks": [rank for rank, _, _ in traces], "alignment": alignment, "segments": summarize(traces),
                                        "compute_units": summarize_cu(cu_traces)}, indent=2) + "\n")
    rows = summarize_cu(cu_traces)
    fractions = sorted({row["compute_fraction"] for row in rows})
    print(f"{mode}: per-CU trace exported: {output} ({len(rows)} rank/CU rows, "
          f"compute fraction {fractions[0] * 100:.1f}%-{fractions[-1] * 100:.1f}%)", flush=True)
    return output


def validate_profile_server(arguments, mode, info):
    # Share model/mode identity, context and cache guards with the benchmark.
    from argparse import Namespace

    from bench_flash_next import check_server

    check_server(Namespace(model=arguments.model, mode="mono" if mode == "monokernel" else "native",
                           graph=arguments.decode_graph, batch_size=[arguments.batch_size],
                           profile=True, input_len=[arguments.input_tokens],
                           output_len=[arguments.output_tokens], turns=1), info)
    if arguments.model == "glm":
        ranges = [state.get("amd_profile_ranges", {}) for state in info.get("internal_states", [])]
        if not any(state.get("model") == "glm" and state.get("operator_ranges") for state in ranges):
            raise RuntimeError("GLM operator profiling ranges were not installed")


def capture(arguments, mode, directory, url, inputs):
    raw_directory = directory / "ranks"
    raw_directory.mkdir()
    host_directory = directory / "host"
    host_directory.mkdir(exist_ok=True)
    event_directory = Path(arguments.host_event_dir).resolve() if arguments.host_event_dir else host_directory
    if not event_directory.is_dir():
        raise ValueError(f"Missing frontend event directory: {event_directory}")
    validate_profile_server(arguments, mode, request_json(url, "/server_info"))
    for iteration in range(arguments.warmup):
        request_json(url, "/flush_cache", {})
        asyncio.run(generate_batch(url, inputs, 4))
        print(f"{mode}: warmup {iteration + 1}/{arguments.warmup} complete", flush=True)
    request_json(url, "/flush_cache", {})
    before = request_json(url, "/server_info")
    if arguments.model == "qwen" and (mode == "monokernel") != bool(shadow_state(before)):
        raise RuntimeError("Live server route does not match the requested profiling mode")
    if any("amd_flash_accuracy_trace" in state for state in before.get("internal_states", [])):
        raise RuntimeError("Accuracy-logit recording must be disabled while profiling")
    if not any("amd_profile_ranges" in state for state in before.get("internal_states", [])):
        raise RuntimeError("Model profiling ranges were not installed")
    configuration = {"output_dir": str(raw_directory), "activities": ["CPU", "GPU"], "with_stack": arguments.with_stack, "record_shapes": True, "profile_by_stage": False, "merge_profiles": False, "profile_id": f"{mode}-full", "detailed_annotations": True}
    save(directory / "capture.json", {"mode": mode, "configuration": configuration, "inputs": inputs, "output_tokens": arguments.output_tokens, "server_info_before": before, "profile_is_accuracy_acceptance": False})
    active = event_directory / "capture.active"
    window_start = time.time_ns() / 1000
    with active.open("x") as marker:
        marker.write(str(window_start))
    started = False
    try:
        request_json(url, "/start_profile", configuration)
        started = True
        print(f"{mode}: capturing full {arguments.input_tokens}->{arguments.output_tokens}, batch {arguments.batch_size}", flush=True)
        results = asyncio.run(generate_batch(url, inputs, arguments.output_tokens))
    finally:
        try:
            if started:
                request_json(url, "/stop_profile", {})
        finally:
            active.unlink(missing_ok=True)
    window_end = time.time_ns() / 1000
    saved_capture = json.loads((directory / "capture.json").read_text())
    saved_capture["capture_window_absolute_us"] = {"start_us": window_start, "end_us": window_end}
    save(directory / "capture.json", saved_capture)
    if event_directory != host_directory:
        for path in event_directory.glob("host-*.jsonl"):
            events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            events = [event for event in events if window_start <= event["ts"] <= window_end]
            (host_directory / path.name).write_text("".join(json.dumps(event) + "\n" for event in events))
    save(directory / "requests.json", [result for result, _ in results])
    after = request_json(url, "/server_info")
    save(directory / "server_info_after.json", after)
    before_shadow, after_shadow = shadow_state(before), shadow_state(after)
    if [(state["shadow_checks"], state["full_model_shadow_checks"]) for state in before_shadow] != [(state["shadow_checks"], state["full_model_shadow_checks"]) for state in after_shadow]:
        raise RuntimeError("Accuracy shadow work contaminated the measured request")
    if arguments.model == "qwen" and mode == "monokernel" and (not before_shadow or after_shadow[0]["completed_decode_steps"] <= before_shadow[0]["completed_decode_steps"]):
        raise RuntimeError("Captured decode did not exclusively use the requested fused route")
    if arguments.model == "glm":
        from bench_flash_next import audit_mono, runtime_states

        glm_audit = audit_mono("glm", runtime_states(before, "glm"), runtime_states(after, "glm"),
                               [{"batch_size": 1, "prompt_len": arguments.input_tokens}],
                               arguments.input_tokens, arguments.output_tokens)
    trace_paths = list(raw_directory.glob("*TP-*.trace.json.gz"))
    client_events = [event for _, events in results for event in events]
    save(host_directory / "client.json", client_events)
    stage_directory = directory / "runtime" if arguments.kernel_stages and mode == "monokernel" else None
    trace_name = "inference.mono_only.json.gz" if arguments.mono_only else "inference.perfetto.json.gz"
    print(f"{mode}: merging {len(trace_paths)} rank traces into {trace_name}", flush=True)
    merge_progress = stage_progress(mode, "trace merge")
    summary = merge_profiles(trace_paths, directory / trace_name, host_directory, client_events, expected_ranks=8, expected_decode_steps=arguments.output_tokens - 1 if arguments.batch_size == 1 else None, include_python_functions=arguments.keep_python_functions, expected_decode_token_rows=arguments.batch_size * (arguments.output_tokens - 1), device_stage_directory=stage_directory, mono_only=arguments.mono_only, progress=merge_progress,
                             operator_model="glm" if arguments.model == "glm" else None,
                             expected_token_steps=arguments.input_tokens + arguments.output_tokens - 1 if arguments.model == "glm" else None,
                             graph_template_directory=next((state.get("amd_profile_ranges", {}).get("graph_operator_directory") for state in before.get("internal_states", []) if state.get("amd_profile_ranges", {}).get("graph_operator_directory")), None))
    cu_trace = merge_cu_timing(arguments, mode, directory) if arguments.cu_stages and mode == "monokernel" else None
    if cu_trace:
        summary["cu_stage_trace"] = str(cu_trace)
    for before_state, after_state in zip(before_shadow, after_shadow):
        expected = next(state["phases"]["DECODE"]["forwards"] for state in summary["ranks"] if state["rank"] == after_state["rank"])
        if after_state["completed_decode_steps"] - before_state["completed_decode_steps"] != expected:
            raise RuntimeError("Fused route counters do not match captured decode forwards")
    progress = stage_progress(mode, "report")
    progress("writing summary.json")
    if arguments.model == "glm":
        summary["mono_audit"] = glm_audit
    summary["model"] = arguments.model
    summary["capture_window"] = {"start_us": window_start - summary["base_time_ns"] / 1000, "end_us": window_end - summary["base_time_ns"] / 1000}
    summary["shadow_state_before"] = before_shadow
    summary["shadow_state_after"] = after_shadow
    summary["profile_is_accuracy_acceptance"] = False
    summary["prompt_tokens"] = arguments.input_tokens
    summary["output_tokens"] = arguments.output_tokens
    summary["batch_size"] = arguments.batch_size
    save(directory / "summary.json", summary)
    if not any("_tokenize_texts" in name for name in summary["host_ranges"]):
        raise RuntimeError("Actual text tokenization range was not captured")
    if not any("_decode_batch_token_id_output" in name for name in summary["host_ranges"]):
        raise RuntimeError("Detokenization range was not captured")
    print(f"{mode}: trace exported: {summary['trace']} ({summary['total_events']} events)", flush=True)
    return summary


def stop_under_hipprof(server, port):
    """hipprof writes the trace when the process it wraps exits, so signal the traced server itself:
    a signal to hipprof would kill the exporter before it runs."""
    traced = [int(path.name) for path in Path("/proc").iterdir() if path.name.isdigit()
              and b"sglang.launch_server" in (path / "cmdline").read_bytes() if f"--port\x00{port}".encode() in (path / "cmdline").read_bytes()]
    if not traced:
        print("no traced sglang process found; signalling the hipprof group instead", flush=True)
        os.killpg(server.pid, signal.SIGTERM)
    for pid in traced:
        os.kill(pid, signal.SIGTERM)
    print(f"stopped the server ({traced}); hipprof is exporting its trace, this can take minutes", flush=True)
    try:
        server.wait(timeout=3600)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=60)
        raise RuntimeError("hipprof did not finish exporting within an hour")


def hipprof_control(session, instruction):
    command = ["hipprof", "--session-client", session, instruction]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed: {result.stdout}{result.stderr}")
    return result.stdout.strip()


def hipprof_capture(arguments, mode, directory, url, inputs, session):
    """Trace only the measured request: the server runs under `hipprof --trace-off`, and the
    session client turns tracing on around this one generate call."""
    for iteration in range(arguments.warmup):
        request_json(url, "/flush_cache", {})
        asyncio.run(generate_batch(url, inputs, 4))
        print(f"{mode}: warmup {iteration + 1}/{arguments.warmup} complete", flush=True)
    request_json(url, "/flush_cache", {})
    before = request_json(url, "/server_info")
    if (mode == "monokernel") != bool(shadow_state(before)):
        raise RuntimeError("Live server route does not match the requested profiling mode")
    save(directory / "capture.json", {"mode": mode, "tool": "hipprof", "session": session, "inputs": inputs,
                                      "output_tokens": arguments.output_tokens, "server_info_before": before, "profile_is_accuracy_acceptance": False})
    hipprof_control(session, "--start")
    try:
        print(f"{mode}: hipprof tracing {arguments.input_tokens}->{arguments.output_tokens}, batch {arguments.batch_size}", flush=True)
        results = asyncio.run(generate_batch(url, inputs, arguments.output_tokens))
    finally:
        hipprof_control(session, "--stop")
        hipprof_control(session, "--flush")
    save(directory / "requests.json", [result for result, _ in results])
    after = request_json(url, "/server_info")
    save(directory / "server_info_after.json", after)
    before_shadow, after_shadow = shadow_state(before), shadow_state(after)
    if [(state["shadow_checks"], state["full_model_shadow_checks"]) for state in before_shadow] != [(state["shadow_checks"], state["full_model_shadow_checks"]) for state in after_shadow]:
        raise RuntimeError("Accuracy shadow work contaminated the traced request")
    steps = None
    if mode == "monokernel":
        steps = after_shadow[0]["completed_decode_steps"] - before_shadow[0]["completed_decode_steps"]
        if steps != arguments.output_tokens - 1:
            raise RuntimeError(f"Traced request ran {steps} fused decode steps, expected {arguments.output_tokens - 1}")
    summary = {"tool": "hipprof", "mode": mode, "prompt_tokens": arguments.input_tokens, "output_tokens": arguments.output_tokens,
               "batch_size": arguments.batch_size, "mono_decode_steps": steps, "shadow_state_before": before_shadow,
               "shadow_state_after": after_shadow, "profile_is_accuracy_acceptance": False,
               "client": {key: results[0][0][key] for key in ("e2e_s", "ttft_s", "decode_s")}}
    save(directory / "summary.json", summary)
    return summary


def run_glm_service(arguments, directory, inputs):
    directory.mkdir()
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", arguments.port)) == 0:
            raise RuntimeError(f"Port {arguments.port} is already in use")
    service_dir = directory / "serving"
    command = [sys.executable, "-u", str(ROOT / "tools/serve_glm53_flash_gfx936.py"),
               "--profile", "--model-path", arguments.model_path, "--port", str(arguments.port),
               "--stage-weights-dir", str(arguments.stage_weights_dir), "--output-dir", str(service_dir)]
    if arguments.decode_graph:
        command.append("--body-graph")
    with (directory / "launcher.log").open("w") as log:
        server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save(directory / "launch.json", {"pid": server.pid, "command": command})
    print(f"glm: staging/loading TP8; log: {directory / 'launcher.log'}", flush=True)
    try:
        url = f"http://127.0.0.1:{arguments.port}"
        deadline = time.monotonic() + arguments.startup_timeout
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"GLM launcher exited {server.returncode}; see {directory / 'launcher.log'}")
            try:
                if requests.get(url + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("GLM startup timed out")
        local = argparse.Namespace(**vars(arguments))
        local.host_event_dir = str(service_dir / "profile_events")
        return capture(local, "monokernel", directory, url, inputs)
    finally:
        if server.poll() is None:
            # The launcher owns a separate SGLang process group and handles
            # KeyboardInterrupt by stopping that group before cleaning staging.
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=90)
            except subprocess.TimeoutExpired:
                record = service_dir / "server-process.json"
                if record.exists():
                    owned = json.loads(record.read_text())
                    pid = owned["pid"]
                    command_path = Path(f"/proc/{pid}/cmdline")
                    if command_path.exists():
                        actual = command_path.read_bytes().split(b"\0")[:-1]
                        expected = [part.encode() for part in owned["command"]]
                        if actual != expected or os.getpgid(pid) != pid:
                            raise RuntimeError("Refusing to stop a GLM process whose identity changed")
                        os.killpg(pid, signal.SIGKILL)
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=20)


def run_service(arguments, mode, directory, inputs):
    if arguments.model == "glm":
        return run_glm_service(arguments, directory, inputs)
    directory.mkdir()
    (directory / "host").mkdir()
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", arguments.port)) == 0:
            raise RuntimeError(f"Port {arguments.port} is already in use")
    environment = os.environ.copy()
    overrides = {"SGLANG_AMD_GLM53_FLASH_0518": "0", "SGLANG_AMD_FLASH_NEXT_0518": "1" if mode == "monokernel" else "0", "SGLANG_AMD_MONO_0518": "0", "SGLANG_AMD_PROFILE_RANGES": "0" if arguments.hipprof else "1", "SGLANG_AMD_PROFILE_EVENT_DIR": str(directory / "host"), "SGLANG_AMD_FLASH_REPORT_DIR": str(directory / "runtime"), "SGLANG_AMD_FLASH_ACCURACY_REFERENCE": "0", "SGLANG_AMD_FLASH_SHADOW_STEPS": "1", "SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL": "0", "SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES": "1", "SGLANG_PROFILE_V2": "0", "QWEN_FLASH_NEXT_MODEL_PATH": arguments.model_path}
    if arguments.kernel_stages and mode == "monokernel":
        overrides["SGLANG_AMD_FLASH_STAGE_TIMING"] = "1"
        overrides["SGLANG_AMD_FLASH_STAGE_TIMING_STEP"] = str(arguments.warmup * 3 + 1)
        overrides["SGLANG_AMD_FLASH_STAGE_TIMING_STEPS"] = str(arguments.output_tokens - 1)
    if arguments.cu_stages and mode == "monokernel":
        # Every block records ~3.2k marks per decode step; size the per-block buffer for the
        # requested steps (default 8192 holds only ~2) so long captures do not set `dropped`.
        overrides["SGLANG_AMD_FLASH_STAGE_TIMING"] = "1"
        overrides["SGLANG_AMD_FLASH_CU_TIMING"] = "1"
        overrides["SGLANG_AMD_FLASH_STAGE_TIMING_STEP"] = str(arguments.warmup * 3 + 1)
        overrides["SGLANG_AMD_FLASH_STAGE_TIMING_STEPS"] = str(arguments.cu_steps)
        overrides["SGLANG_AMD_FLASH_CU_TIMING_RECORDS"] = str(max(1 << 13, arguments.cu_steps * CU_MARKS_PER_STEP + 1024))
    if arguments.decode_graph:
        overrides["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"
    environment.update(overrides)
    environment.pop("SGLANG_AMD_FLASH_ACCURACY_TRACE_DIR", None)
    launcher = "launch_qwen_flash_next_monokernel.sh" if mode == "monokernel" else "launch_qwen_flash_next.sh"
    command = ["bash", str(ROOT / launcher), "--port", str(arguments.port), "--skip-server-warmup", "--enable-metrics", "--enable-cache-report", "--stream-interval", "1", "--max-running-requests", str(arguments.batch_size)]
    session = None
    if arguments.hipprof:
        session = f"flashnext-{mode}-{os.getpid()}"
        (directory / "hipprof").mkdir()
        command = ["hipprof", "--hip-trace", "--follow-fork", "--trace-off", "--session", session,
                   "--output-type", "2", "-o", str(directory / "hipprof" / f"{mode}.pftrace"),
                   "-d", str(directory / "hipprof"), *command]
    if arguments.cu_stages and mode == "monokernel":
        # The per-CU export runs inside the scheduler's decode step and writes ~66 MB JSON per step
        # per rank (32 steps: ~2.1 GB, ~7 min); the default 300 s watchdog kills the server mid-write.
        command += ["--watchdog-timeout", str(max(300, 60 * arguments.cu_steps))]
    if arguments.decode_graph:
        batch_sizes =[str(size) for size in range(1, arguments.batch_size + 1)]
        command += ["--cuda-graph-backend-decode", "full", "--cuda-graph-max-bs-decode", str(arguments.batch_size), "--cuda-graph-bs-decode", *batch_sizes, "--disable-cuda-graph-padding"]
    with (directory / "server.log").open("w") as log:
        server = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    launch = {"pid": server.pid, "command": command, "environment_overrides": overrides, "started_at": datetime.now(timezone.utc).isoformat(), "stopped": False}
    save(directory / "launch.json", launch)
    print(f"{mode}: loading model, PID {server.pid}; log: {directory / 'server.log'}", flush=True)
    url = f"http://127.0.0.1:{arguments.port}"
    try:
        deadline = time.monotonic() + arguments.startup_timeout
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"{mode} server exited with {server.returncode}; see {directory / 'server.log'}")
            try:
                if requests.get(url + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise TimeoutError(f"{mode} startup exceeded {arguments.startup_timeout} seconds")
        if arguments.hipprof:
            return hipprof_capture(arguments, mode, directory, url, inputs, session)
        return capture(arguments, mode, directory, url, inputs)
    finally:
        if server.poll() is None:
            if arguments.hipprof:
                stop_under_hipprof(server, arguments.port)
            else:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=20)
        launch.update(stopped=True, returncode=server.returncode, stopped_at=datetime.now(timezone.utc).isoformat())
        save(directory / "launch.json", launch)


def report(directory, summaries):
    model_name = "GLM-5.3-Flash" if any(summary.get("model") == "glm" for summary in summaries.values()) else "Flash-Next"
    lines = [f"# {model_name} TP8 / gfx936 全推理 Profile", "", "范围：文本分词、调度器 CPU / ATen / HIP API、全部 prefill 与 decode forward、八卡 GPU kernels / memcpy、反分词及客户端流式响应。文件为 Perfetto 可导入的 Chrome Trace JSON gzip。", ""]
    if model_name == "GLM-5.3-Flash":
        lines += ["GLM 使用 owned-cache 串行 token prefill；非原生 prefill、非整模型融合。glm/ 是 CPU 发射范围；GLM operators GPU 行来自实际 HIP kernel 时长，按发射关联归属到算子。逐层 GPU 统计见 monokernel/gpu_operators.csv。", ""]
    for mode, summary in summaries.items():
        if mode == "monokernel" and summary.get("device_kernel_stages"):
            lines.append("核内阶段时间已按 rank 和 kernel 发射顺序对齐到 GPU kernel，并嵌入同一份 Perfetto trace；阶段时间来自设备端 wall clock。")
            break
    else:
        lines.append("mHC、KDA、DSA、MLP 和 TP 通信按层标记；GPU 算子时间来自关联的实际 kernel。" if model_name == "GLM-5.3-Flash" else "核内阶段计时未启用；TP peer 通信等待包含在对应融合 kernel 内。")
    lines += ["", "Profile 开销包含在本轮请求耗时中，不能替代独立性能基准。融合路径的精度验收状态单独保留；本采集不宣称精度通过。", "", "| 模式 | 输入→输出 / batch | 事件数 | 每卡 Prefill / Decode forward | 文件 |", "| --- | --- | ---: | --- | --- |"]
    for mode, summary in summaries.items():
        phases = summary["ranks"][0]["phases"]
        prefills = sum(value["forwards"] for phase, value in phases.items() if phase != "DECODE")
        trace_name = "inference.mono_only.json.gz" if summary.get("mono_only") else "inference.perfetto.json.gz"
        lines.append(f"| {mode} | {summary['prompt_tokens']}→{summary['output_tokens']} / {summary['batch_size']} | {summary['total_events']} | {prefills} / {phases['DECODE']['forwards']} | [{mode} trace]({mode}/{trace_name}) |")
    for mode, summary in summaries.items():
        lines += ["", f"## {mode}：rank 0 GPU kernel 累计耗时前十", "", "累计耗时按 kernel duration 相加，存在并行时不等于请求耗时。完整八卡 CPU / GPU / 标记统计见同目录 operators.csv，CPU 与模块时间为 inclusive。", "", "| Kernel | 次数 | 累计 ms | 平均 μs |", "| --- | ---: | ---: | ---: |"]
        for row in summary["top_gpu_kernels_rank0"][:10]:
            lines.append(f"| `{row['name'].replace('|', '/')}` | {row['count']} | {row['total_us'] / 1000:.3f} | {row['mean_us']:.3f} |")
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Capture full native/fused TP8 inference as a Perfetto-compatible trace")
    parser.add_argument("--model", choices=("qwen", "glm"), default="qwen")
    parser.add_argument("--mode", choices=("native", "mono", "monokernel", "both"), default="both")
    parser.add_argument("--stage-weights-dir", type=Path, default=Path("/dev/shm"), help="GLM node-local checkpoint staging")
    parser.add_argument("--model-path")
    parser.add_argument("--input-tokens", type=int)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--with-stack", action="store_true")
    parser.add_argument("--decode-graph", action="store_true", help="Capture decode CUDA graphs for exactly the profiled batch sizes")
    parser.add_argument("--hipprof", action="store_true", help="Trace with hipprof (HIP API/kernel/copy) instead of the torch profiler; writes a .pftrace per mode")
    parser.add_argument("--keep-python-functions", action="store_true")
    parser.add_argument("--mono-only", action="store_true", help="export only Monokernel-related events (fused kernels, device stages, inference/ step markers) to a much smaller merged trace; validation still uses the full per-rank traces")
    parser.add_argument("--kernel-stages", action ="store_true", help="embed every measured Monokernel decode step's device-stage spans in the torch-profiler Perfetto trace")
    parser.add_argument("--cu-stages", action="store_true", help="also record what every compute unit ran (one Perfetto row per CU) into <dir>/runtime/cu-timing-decode-rank-*.json; merge with tools/merge_flash_next_stage_timing.py")
    parser.add_argument("--cu-steps", type=int, default=1, help="decode steps to record with --cu-stages, 1..output_tokens-1 (the per-CU buffer is sized automatically; each step adds ~66 MB JSON per rank)")
    parser.add_argument("--port", type=int, default=30160)
    parser.add_argument("--url", help="Attach to an existing server with profiling ranges already enabled")
    parser.add_argument("--host-event-dir", help="Frontend event directory configured on an attached server")
    parser.add_argument("--allow-busy-gpus", action="store_true", help="only warn, instead of refusing to start, when another job is using the GPUs")
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument("--output-dir", type=Path, help="default: profiles/<stamp>_<mode>_<flags>, stamp = %%Y%%m%%d_%%H%%M%%S, flags encode graph/hipprof/mono-only/kernel-stages/cu-stages/in-out/batch")
    parser.add_argument("--resume", action="store_true", help="Append missing modes to an existing run directory without replacing captures")
    arguments = parser.parse_args()
    if arguments.input_tokens is None:
        arguments.input_tokens = 16 if arguments.model == "glm" else 512
    if arguments.output_tokens is None:
        arguments.output_tokens = 4 if arguments.model == "glm" else 64
    if arguments.mode == "mono":
        arguments.mode = "monokernel"  # Retain the established Qwen trace directory names.
    if arguments.model_path is None:
        from bench_flash_next import MODELS

        arguments.model_path = MODELS[arguments.model].checkpoint
    if arguments.model == "glm":
        if arguments.mode != "monokernel" or arguments.batch_size != 1:
            parser.error("GLM currently requires --mode mono --batch-size 1")
        if any((arguments.hipprof, arguments.kernel_stages, arguments.cu_stages, arguments.mono_only)):
            parser.error("GLM supports full eager/body-graph operator profiles; hipprof/Qwen device stages/mono-only are unavailable")
    if arguments.kernel_stages and (arguments.mode != "monokernel" or arguments.hipprof or arguments.url):
        parser.error("--kernel-stages requires a launched --mode monokernel torch-profiler capture")
    if arguments.cu_stages and (arguments.mode != "monokernel" or arguments.url):
        parser.error("--cu-stages requires a launched --mode monokernel capture")
    if arguments.cu_stages and arguments.kernel_stages:
        parser.error("--cu-stages and --kernel-stages record different step counts; run them separately")
    if arguments.mono_only and (arguments.hipprof or arguments.mode == "native"):
        parser.error("--mono-only requires a torch-profiler capture (not --hipprof) and --mode monokernel")
    if arguments.url and (arguments.mode == "both" or not arguments.host_event_dir):
        parser.error("Attaching requires one explicit --mode and --host-event-dir")
    if arguments.host_event_dir and not arguments.url:
        parser.error("--host-event-dir is only used with --url")
    if arguments.input_tokens < 1 or arguments.output_tokens < 2 or arguments.warmup < 1 or arguments.input_tokens + arguments.output_tokens > 4096:
        parser.error("Require input>=1, output>=2, warmup>=1, input+output<=4096")
    if arguments.cu_stages and not 1 <= arguments.cu_steps <= arguments.output_tokens - 1:
        # The measured request has output_tokens - 1 decode steps (the first token comes from prefill);
        # export fires on the last requested step, so asking for more never exports anything.
        parser.error(f"--cu-steps must be in 1..{arguments.output_tokens - 1} (decode steps of one {arguments.output_tokens}-token request)")
    if arguments.cu_stages and arguments.cu_steps > 4:
        events = arguments.cu_steps * CU_EVENTS_PER_STEP_PER_RANK
        print(f"warning: --cu-steps {arguments.cu_steps} = ~{events / 1e6:.0f}M span events per rank "
              f"(~{events * 260 / 2**30:.1f} GiB JSON per rank, ~{events * 8 * 260 / 2**30:.0f} GiB merged uncompressed); "
              "the Perfetto UI cannot open much beyond ~1-2 GiB, and per-rank export/merge holds it all in host RAM", flush=True)
    if arguments.output_dir is None:
        # Auto-name the run directory: stamp + mode + every flag that changes what is captured,
        # so re-running with different arguments never collides with an older directory.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        flags = ([arguments.model] if arguments.model != "qwen" else []) + [arguments.mode]
        if arguments.decode_graph:
            flags.append("graph")
        if arguments.hipprof:
            flags.append("hipprof")
        if arguments.mono_only:
            flags.append("monoonly")
        if arguments.kernel_stages:
            flags.append("kstages")
        if arguments.cu_stages:
            flags.append("cu")
        flags.append(f"{arguments.input_tokens}-{arguments.output_tokens}")
        flags.append(f"b{arguments.batch_size}")
        if arguments.warmup != 2:
            flags.append(f"w{arguments.warmup}")
        if arguments.cu_stages and arguments.cu_steps != 1:
            flags.append(f"csteps{arguments.cu_steps}")
        arguments.output_dir = ROOT / "profiles" / f"{stamp}_{'_'.join(flags)}"
    directory = arguments.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=arguments.resume)
    previous_manifest = json.loads((directory / "manifest.json").read_text()) if arguments.resume and (directory / "manifest.json").exists() else None
    selected_modes = ("native", "monokernel") if arguments.mode == "both" else (arguments.mode,)
    for mode in selected_modes:
        if (directory / mode).exists():
            parser.error(f"Capture already exists, refusing to overwrite: {directory / mode}")
    paths = [ROOT / "sgl_amd_mono/common/profiling.py", ROOT / "sgl_amd_mono/common/profile_trace.py", Path(__file__).resolve(), ROOT / "compat/sglang0518/src/sgl_amd_mono_0518/flash_next.py"]
    paths.extend((ROOT / "sgl_amd_mono/qwen38_flash_next/gfx936").glob("*.py"))
    paths.extend((ROOT / "sgl_amd_mono/qwen38_flash_next/gfx936").glob("*.cpp"))
    if arguments.model == "glm":
        paths = [ROOT / "sgl_amd_mono/common" / name for name in ("profiling.py", "profile_trace.py", "operator_profile.py", "operator_graph_profile.py")]
        paths += list((ROOT / "sgl_amd_mono/glm53_flash/gfx936").rglob("*.py"))
        paths += list((ROOT / "sgl_amd_mono/glm53_flash/gfx936").glob("*.cpp"))
        paths += [Path(__file__).resolve(), ROOT / "tools/serve_glm53_flash_gfx936.py", ROOT / "compat/sglang0518/src/sgl_amd_mono_0518/glm53.py"]
    manifest = {"arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(arguments).items()}, "started_at": datetime.now(timezone.utc).isoformat(), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}, "complete": False}
    if previous_manifest is not None:
        manifest["history"] = [previous_manifest]
    save(directory / "manifest.json", manifest)
    summaries = {}
    try:
        if arguments.hipprof and arguments.url:
            parser.error("--hipprof must launch the server itself so it can wrap it")
        if arguments.url:
            usage = gpu_usage()
            manifest["gpu_usage_before"] = {str(card): {"vram_percent": values[0], "compute_percent": values[1]} for card, values in (usage or {}).items()}
        else:
            manifest["gpu_usage_before"] = check_gpus_idle(require=not arguments.allow_busy_gpus)
        save(directory / "manifest.json", manifest)
        inputs = prompts(arguments.model_path, arguments.input_tokens, arguments.batch_size)
        for mode in selected_modes:
            if arguments.url:
                (directory / mode).mkdir()
                summaries[mode] = capture(arguments, mode, directory / mode, arguments.url.rstrip("/"), inputs)
            else:
                summaries[mode] = run_service(arguments, mode, directory / mode, inputs)
            if not arguments.hipprof:
                report(directory, summaries)
        if not arguments.hipprof:
            for mode in ("native", "monokernel"):
                path = directory / mode / "summary.json"
                if mode not in summaries and path.exists():
                    summaries[mode] = json.loads(path.read_text())
            report(directory, summaries)
        manifest["captured_modes"] = sorted(summaries)
        manifest["complete"] = True
    except BaseException as error:
        manifest["error"] = repr(error)
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save(directory / "manifest.json", manifest)


if __name__ == "__main__":
    main()
