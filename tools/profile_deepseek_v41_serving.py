#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Capture DeepSeek V4.1 Flash serving with hipprof or profile K1/K2 device stages."""

import argparse
import asyncio
from datetime import datetime
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import aiohttp

from bench_deepseek_v41 import MODEL, case_inputs, check_server, running_server, server_arguments
from bench_flash_next import ROOT, generate, save, server_info, wave
from sgl_amd_mono.common.gpus import check_gpus_idle
from tools.profile_flash_next_serving import hipprof_control


# The second item is the number of blocks assigned work in the stage.
BLOCKS = 80
STAGES = {
    "k1": (
        ("input INT8 quantization", 1),
        ("wq_a and wkv projections", BLOCKS),
        ("latent RMSNorm and Q quantization", 2),
        ("wq_b projection", BLOCKS),
    ),
    "k2": (
        ("router scores and input quantization", 49),
        ("router top-6", 1),
        ("expert gate/up and SwiGLU", BLOCKS),
        ("expert activation INT8 quantization", 7),
        ("expert down projection and combine", BLOCKS),
    ),
}


def hipprof_command(directory, session):
    if shutil.which("hipprof") is None:
        raise RuntimeError("hipprof was not found on PATH")
    return [
        "hipprof", "--hip-trace", "--follow-fork", "--trace-off", "--session", session,
        "--output-type", "2", "-o", str(directory / "serving"), "-d", str(directory),
    ]


def capture_serving(args, directory, url, session):
    info = server_info(url)
    save(directory / "server_info.json", info)
    check_server(info, args.model_path, args.input_tokens, args.output_tokens, args.batch_size)
    inputs = case_inputs(args.model_path, args.input_tokens, args.batch_size, args.seed)
    for _ in range(args.warmup):
        wave(url, inputs, min(args.output_tokens, 8), flush=False)
    save(directory / "inputs.json", {"input_ids": inputs, "sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest()})
    hipprof_control(session, "--start")
    try:
        # The session command returns before every worker turns on collection.
        time.sleep(1)
        results = wave(url, inputs, args.output_tokens, flush=False)
    finally:
        hipprof_control(session, "--stop")
        hipprof_control(session, "--flush")
        time.sleep(1)
    save(directory / "requests.json", results)
    return results


def exported_serving_trace(directory):
    traces = sorted(path for path in directory.glob("*.pftrace") if path.stat().st_size)
    if not traces:
        raise RuntimeError(f"hipprof did not export a .pftrace. See {directory / 'server.log'}")
    return traces


def profile_serving(args, directory):
    if args.cu_stages:
        return profile_verify(args, directory)
    check_gpus_idle(require=not args.allow_busy_gpus)
    session = f"dsv41-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    with running_server(args, directory, command_prefix=hipprof_command(directory, session)) as url:
        result = capture_serving(args, directory, url, session)
    traces = exported_serving_trace(directory)
    save(directory / "summary.json", {"traces": [path.name for path in traces], "capture": result})
    return traces


async def _pinned_wave(url, inputs, output_tokens):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        results = await asyncio.gather(*(
            generate(session, url, ids, output_tokens, routed_dp_rank=rank, capture_clock=True)
            for rank, ids in enumerate(inputs)
        ))
    for rank, result in enumerate(results):
        if result.get("dp_rank") != rank or not result.get("spec_verify_ct"):
            raise RuntimeError(f"Request did not exercise DSpark on the expected DP rank {rank}")
    return results


def _check_workers(info, key):
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import PROFILE_STATE

    states = [entry.get(PROFILE_STATE, {}) for entry in info.get("internal_states", [])]
    if sorted(state["rank"] for state in states if state.get(key)) != list(range(8)):
        raise RuntimeError(f"Expected eight {key} DeepSeek profile workers. Worker states: {states}")
    return states


def capture_verify(args, directory, url, *, session=None):
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import LAYERS

    info = server_info(url)
    check_server(info, args.model_path, args.input_tokens, args.output_tokens, args.batch_size)
    ranks = list(range(args.batch_size))
    inputs = case_inputs(args.model_path, args.input_tokens, args.batch_size, args.seed)
    save(directory / "inputs.json", {"input_ids": inputs, "ranks": ranks,
                                     "sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest()})
    for _ in range(args.warmup):
        asyncio.run(_pinned_wave(url, inputs, min(args.output_tokens, 8)))
    runtime = directory / "runtime"
    runtime.mkdir(exist_ok=True)
    (runtime / "stop").unlink(missing_ok=True)
    save(runtime / "arm.json", {"ranks": ranks, "steps": args.cu_steps, "id": uuid.uuid4().hex})
    _check_workers(server_info(url), "armed")
    print(f"Capturing {args.cu_steps} DSpark verify rounds on DP ranks {ranks}", flush=True)
    if session:
        hipprof_control(session, "--start")
        time.sleep(1)
    try:
        results = asyncio.run(_pinned_wave(url, inputs, args.output_tokens))
        save(directory / "requests.json", results)
    finally:
        if session:
            hipprof_control(session, "--stop")
            hipprof_control(session, "--flush")
        (runtime / "stop").touch()
        info = server_info(url)
        save(directory / "server_info.json", info)
        states = _check_workers(info, "saved")
    captured = {state["rank"]: state["verifies"] for state in states if state["rank"] in ranks}
    first = captured[ranks[0]]
    if (len(first) != args.cu_steps or any(count != LAYERS for _, count in first)
            or any(entries != first for entries in captured.values())):
        raise RuntimeError(f"Verify capture did not cover the same {args.cu_steps} rounds on all selected ranks: {captured}")


def profile_verify(args, directory):
    from tools.merge_deepseek_v41_serving_profile import export_serving_profile

    try:
        import perfetto.trace_builder.proto_builder  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Per-CU .pftrace export requires the perfetto Python package") from error
    check_gpus_idle(require=not args.allow_busy_gpus)
    runtime = directory / "runtime"
    runtime.mkdir()
    (directory / "mode").write_text("candidate\n")
    overrides = {"SGLANG_PLUGINS": "sgl_amd_mono", "SGLANG_AMD_DSV41_VALIDATION_DIR": str(directory),
                 "SGLANG_AMD_DSV41_PROFILE_DIR": str(runtime)}
    if args.full_k2:
        overrides["SGLANG_AMD_DSV41_FULL_K2"] = "1"
    if args.k2 or args.shared_expert == "joint":
        (directory / "k2-mode").write_text("candidate\n")
        overrides["SGLANG_AMD_DSV41_K2_VALIDATION"] = "1"
    if args.output_projection or args.shared_expert:
        (directory / "output-mode").write_text(f"{args.output_projection or 'native'}\n")
        shared_mode = {None: "native", "standalone": "candidate", "joint": "joint"}[args.shared_expert]
        (directory / "shared-mode").write_text(f"{shared_mode}\n")
        overrides["SGLANG_AMD_DSV41_DENSE_VALIDATION"] = "1"
    session = f"dsv41-cu-{os.getpid()}-{uuid.uuid4().hex[:8]}" if args.hipprof else None
    prefix = hipprof_command(directory, session) if session else ()
    with running_server(args, directory, command_prefix=prefix, environment_overrides=overrides) as url:
        capture_verify(args, directory, url, session=session)
    hip_traces = exported_serving_trace(directory) if session else []
    processor = args.trace_processor or shutil.which("trace_processor") or shutil.which("trace_processor_shell")
    output = export_serving_profile(
        directory, range(args.batch_size), args.cu_steps,
        hip_trace=hip_traces[0] if hip_traces else None, trace_processor=processor,
    )
    if args.full_k2:
        from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import LAYERS

        summary = json.loads((directory / "trace-summary.json").read_text())
        expected = LAYERS * args.batch_size * args.cu_steps
        if summary["k2_full_launches"] != expected:
            raise RuntimeError(f"Profile has {summary['k2_full_launches']} full K2 launches, expected {expected}")
    return [output, *hip_traces]


def export_kernel_timeline(launches, trace, clock_khz, rank, *, verify_rows=0, prequantized=False):
    from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import TrackEvent
    from perfetto.trace_builder.proto_builder import TraceProtoBuilder

    from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import cu_key, cu_label

    if clock_khz <= 0:
        raise ValueError(f"Invalid HIP wall clock rate {clock_khz} kHz")
    origin = min(row[1] for launch in launches for row in launch["rows"])
    builder = TraceProtoBuilder()
    group = builder.add_packet().track_descriptor
    group.uuid = 1
    group.name = (f"DeepSeek V4.1 DSpark DP rank {rank}" if verify_rows
                  else f"DeepSeek V4.1 TP shard {rank}")
    tracks = {}
    spans = {"compute": 0, "grid wait": 0, "inactive": 0}
    if verify_rows:
        # The two projections use all CUs. Raw QKV replay only normalizes Q.
        verify_blocks = (range(0 if prequantized else verify_rows), range(BLOCKS),
                         range(0, 2 * verify_rows, 2), range(BLOCKS))

    def event(ticks, track, event_type):
        packet = builder.add_packet()
        packet.trusted_packet_sequence_id = 1
        packet.timestamp = (ticks - origin) * 1_000_000 // clock_khz
        packet.track_event.track_uuid = track
        packet.track_event.type = event_type
        return packet.track_event

    def span(track, start, end, name, category, launch, block):
        if start == end:
            return
        begin = event(start, track, TrackEvent.TYPE_SLICE_BEGIN)
        begin.name = name
        begin.categories.append(category)
        for key, value in (("step", launch["step"]), ("layer", launch["layer"]), ("block", block)):
            begin.debug_annotations.add(name=key, int_value=value)
        event(end, track, TrackEvent.TYPE_SLICE_END)
        spans[category] += 1

    for launch in launches:
        component = launch["component"]
        stages = STAGES[component]
        placements = {}
        for block, (hw_id, *ticks) in enumerate(launch["rows"]):
            if hw_id < 0 or len(ticks) != 2 * len(stages) or ticks[0] <= 0 or ticks != sorted(ticks):
                raise ValueError(f"Missing or unordered {component} marks at step {launch['step']}, block {block}")
            cu = cu_key(hw_id)
            lane = placements.get(cu, 0)
            placements[cu] = lane + 1
            key = (cu, lane)
            if key not in tracks:
                desc = builder.add_packet().track_descriptor
                desc.uuid = tracks[key] = len(tracks) + 2
                desc.parent_uuid = group.uuid
                desc.name = cu_label(cu) + (f" ({lane + 1})" if lane else "")
            track = tracks[key]
            for index, (name, active_blocks) in enumerate(stages):
                label = f"{component.upper()}/{name}"
                start, end = ticks[2 * index:2 * index + 2]
                assigned = block in verify_blocks[index] if verify_rows else block < active_blocks
                category = "compute" if assigned else "inactive"
                span(track, start, end, label, category, launch, block)
                if index + 1 < len(stages):
                    span(track, end, ticks[2 * index + 2], f"{label} / grid wait", "grid wait", launch, block)
        launch["compute_units"] = len(placements)

    trace.write_bytes(builder.serialize())
    return {"tracks": len(tracks), "spans": spans}


def profile_kernels(args, directory):
    try:
        import perfetto.trace_builder.proto_builder  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Kernel .pftrace export requires the perfetto Python package") from error
    import torch

    from sgl_amd_mono.deepseek_v41.gfx936 import attention_front, moe
    from sgl_amd_mono.deepseek_v41.gfx936.checkpoint import Checkpoint

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    checkpoint = Checkpoint(args.model_path)
    fixture = None
    quantized = None
    layer = args.layer
    if args.serving_fixture:
        fixture = torch.load(args.serving_fixture, weights_only=True, map_location="cpu")
        layer = fixture["layer"]
        x = fixture["input"].to(device)
        if x.shape != (6, moe.HIDDEN):
            raise ValueError("A DSpark K1 profile requires six rows from a serving shadow fixture")
        if fixture["input_quant"] is not None:
            quantized = tuple(tensor.to(device) for tensor in fixture["input_quant"])
        k1 = checkpoint.load_attention_front(layer, args.rank, device, full_query_heads=True)
        weights = {"k1": partial(k1, raw_qkv=True, quantized=quantized, ties_to_even=True,
                                 scale_product_first=True, lightop_rms_quant=True)}
    else:
        load = {"k1": checkpoint.load_attention_front, "k2": checkpoint.load_moe}
        weights = {name: load[name](layer, args.rank, device) for name in args.component}
        generator = torch.Generator(device=device).manual_seed(args.seed)
        x = torch.randn((1, moe.HIDDEN), device=device, generator=generator, dtype=torch.bfloat16)
    clock_khz = (attention_front if "k1" in weights else moe)._ops().wall_clock_khz()
    expected = {name: op(x) for name, op in weights.items()}
    if fixture is not None:
        for actual, name in zip(expected["k1"], ("native_q", "native_qkv", "native_latent")):
            if not torch.equal(actual.cpu().view_as(fixture[name]), fixture[name]):
                raise RuntimeError(f"K1 profiling fixture differs from native {name}")
    for _ in range(args.warmup):
        for op in weights.values():
            op(x)
    buffers = [
        (step, name, torch.full((BLOCKS, 1 + 2 * len(STAGES[name])), -1, device=device, dtype=torch.int64))
        for step in range(args.steps)
        for name in weights
    ]
    torch.cuda.synchronize(device)
    if args.graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            results = [weights[name](x, timeline=buffer) for _, name, buffer in buffers]
        graph.replay()
    else:
        results = [weights[name](x, timeline=buffer) for _, name, buffer in buffers]
    torch.cuda.synchronize(device)

    launches = []
    for (step, name, buffer), outputs in zip(buffers, results):
        if not all(torch.equal(actual, want) for actual, want in zip(outputs, expected[name])):
            raise RuntimeError(f"{name} profiling changed the output on step {step}")
        launches.append({"step": step, "layer": layer, "component": name, "rows": buffer.tolist()})
    trace = directory / "kernel-stages.pftrace"
    verify_rows = x.shape[0] if fixture is not None else 0
    summary = export_kernel_timeline(
        launches, trace, clock_khz, args.rank, verify_rows=verify_rows, prequantized=quantized is not None,
    )
    save(directory / "device-timestamps.json", {
        "model": str(args.model_path), "tp_size": 8, "rank": args.rank, "device": str(device),
        "clock_khz": clock_khz, "graph": args.graph, "seed": args.seed,
        "serving_fixture": str(args.serving_fixture) if fixture is not None else None,
        "stages": {key: [name for name, _ in stages] for key, stages in STAGES.items()}, "launches": launches,
    })
    save(directory / "summary.json", summary | {
        "trace": trace.name, "graph": args.graph, "launches": len(launches), "output_bit_equal": True,
    })
    return [trace]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("serving", help="launch TP8/EP8/DP8 DSpark and trace HIP launches")
    server_arguments(serving)
    serving.add_argument("--input-tokens", type=int, default=512)
    serving.add_argument("--output-tokens", type=int)
    serving.add_argument("--batch-size", type=int, help="concurrent requests, pinned one per rank with --cu-stages")
    serving.add_argument("--warmup", type=int, default=2)
    serving.add_argument("--cu-stages", action="store_true", help="capture the real DSpark request across physical CUs")
    serving.add_argument("--cu-steps", type=int, default=2, help="synchronized DSpark target verify rounds to capture")
    serving.add_argument("--full-k2", action="store_true", help="capture the complete K2 layer launch")
    serving.add_argument("--k2", action="store_true", help="capture the experimental fused K2 expert stage")
    serving.add_argument("--output-projection", choices=("project", "back"),
                         help="capture fused wo_b or include inverse RoPE and wo_a")
    serving.add_argument("--shared-expert", choices=("standalone", "joint"),
                         help="capture the fused shared expert on its own or in the routed K2 launch")
    serving.add_argument("--hipprof", action="store_true", help="include native HIP GPU streams in the per-CU capture")
    serving.add_argument("--trace-processor", type=Path, help="Perfetto executable for merging native HIP streams")
    kernels = commands.add_parser("kernels", help="capture per-CU stages of the gfx936 TP8 checkpoint components")
    kernels.add_argument("--model-path", type=Path, default=MODEL)
    kernels.add_argument("--component", nargs="+", choices=tuple(STAGES))
    kernels.add_argument("--serving-fixture", type=Path, help="profile a six-row K1 shadow fixture")
    kernels.add_argument("--device", default="cuda:0")
    kernels.add_argument("--rank", type=int, choices=range(8), default=0,
                         help="checkpoint TP shard or serving fixture DP rank")
    kernels.add_argument("--layer", type=int, default=0)
    kernels.add_argument("--steps", type=int, default=2)
    kernels.add_argument("--warmup", type=int, default=2)
    kernels.add_argument("--seed", type=int, default=42)
    kernels.add_argument("--graph", action="store_true")
    for command in (serving, kernels):
        command.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if args.command == "serving":
        if args.output_tokens is None:
            args.output_tokens = 16 if args.cu_stages else 8
        if args.batch_size is None:
            args.batch_size = 8 if args.cu_stages else 1
        if not 1 <= args.batch_size <= 8 or args.input_tokens < 1 or args.output_tokens < 2:
            parser.error("Require batch size 1–8, positive input tokens and at least two output tokens")
        if args.cu_stages and not 1 <= args.cu_steps < args.output_tokens:
            parser.error("--cu-steps must be positive and smaller than --output-tokens")
        if args.full_k2 and (args.k2 or args.output_projection or args.shared_expert):
            parser.error("--full-k2 is a separate candidate from the partial K2 variants")
        if (args.full_k2 or args.k2 or args.output_projection or args.shared_expert) and not args.cu_stages:
            parser.error("K2 options require --cu-stages")
        if args.input_tokens + args.output_tokens > args.context_length:
            parser.error("The requested token counts exceed --context-length")
        profile = profile_serving
    else:
        if args.layer < 0 or args.steps < 1:
            parser.error("Require a nonnegative layer and positive step count")
        args.component = args.component or (["k1"] if args.serving_fixture else list(STAGES))
        if args.serving_fixture and args.component != ["k1"]:
            parser.error("--serving-fixture requires the K1 component")
        profile = profile_kernels
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = (args.output_dir or ROOT / "profiles" / f"deepseek_v41_{args.command}_{stamp}").resolve()
    directory.mkdir(parents=True)
    for trace in profile(args, directory):
        print(trace, flush=True)


if __name__ == "__main__":
    main()
