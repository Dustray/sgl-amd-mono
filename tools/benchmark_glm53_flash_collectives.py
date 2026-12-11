#!/usr/bin/env python3
"""Measure the TP8 BF16 4096-element collective independently of model kernels.

Communicator choices are controls, not accepted model changes. Every arm compares
all outputs with the default communicator before it can be considered further.
CUDA graphs remove host launch gaps; copy-only graph time is reported apart.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def worker(args):
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    graph = None
    copy_graph = None
    communicator = None
    peer_group = None
    cpu_group = None
    try:
        if args.name == "pynccl":
            from sglang.srt.distributed.device_communicators.pynccl import (
                PyNcclCommunicator,
            )

            cpu_group = dist.new_group(backend="gloo")
            communicator = PyNcclCommunicator(cpu_group, torch.device(f"cuda:{rank}"))
            if not communicator.available:
                raise RuntimeError("PyNccl communicator is unavailable")
        elif args.name == "qwen_peer":
            from sgl_amd_mono.qwen38_flash_next.gfx936.program import PeerGroup

            cpu_group = dist.new_group(backend="gloo")
            peer_group = PeerGroup(torch.device(f"cuda:{rank}"), rank, cpu_group)

        def all_reduce(output):
            if peer_group is not None:
                peer_group.reduce(output, output=output)
            elif communicator is None:
                dist.all_reduce(output)
            else:
                with communicator.change_state(enable=True):
                    communicator.all_reduce(output)

        torch.manual_seed(42 + rank)
        inputs = torch.randn((32, 4096), dtype=torch.bfloat16, device=f"cuda:{rank}")
        scales = torch.tensor(
            [10.0 ** ((case % 7) - 3) for case in range(32)], device=inputs.device
        )
        inputs.mul_(scales[:, None])
        output = torch.empty_like(inputs[0])
        collected = []
        for row in inputs:
            output.copy_(row)
            all_reduce(output)
            collected.append(output.cpu())
        collected = torch.stack(collected)
        reference_path = args.output_dir.parent / "default/outputs.pt"
        if args.name == "default" and rank == 0:
            torch.save(collected, reference_path)
        dist.barrier(device_ids=[rank])
        reference = torch.load(reference_path, map_location="cpu", weights_only=True)
        exact = torch.equal(collected, reference)
        error = (collected.float() - reference.float()).abs()
        for _ in range(4):
            output.copy_(inputs[0])
            all_reduce(output)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(64):
                output.copy_(inputs[0])
                all_reduce(output)
        copy_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(copy_graph):
            for _ in range(64):
                output.copy_(inputs[0])

        def measure(captured):
            samples = []
            for _ in range(12):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                captured.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / 64)
            return {"gpu_us": statistics.median(samples), "samples_us": samples}

        timing, copy = measure(graph), measure(copy_graph)
        launch = None
        if rank == 0:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profile:
                output.copy_(inputs[0])
                all_reduce(output)
                torch.cuda.synchronize()
            path = args.output_dir / "collective.trace.json"
            profile.export_chrome_trace(str(path))
            events = json.loads(path.read_text())["traceEvents"]
            launch = [
                {
                    "name": e["name"],
                    "duration_us": e["dur"],
                    "grid": e.get("args", {}).get("grid"),
                    "block": e.get("args", {}).get("block"),
                }
                for e in events
                if e.get("cat") == "kernel"
                and ("ncclDevKernel" in e["name"] or "reduce_kernel" in e["name"])
            ]
        else:
            # Every rank must participate in the profiled rank-zero collective.
            output.copy_(inputs[0])
            all_reduce(output)
        save(
            args.output_dir / f"rank-{rank}.json",
            {
                "rank": rank,
                "name": args.name,
                "outputs_exact_default": exact,
                "mismatched_elements": int((collected != reference).sum()),
                "max_absolute_error": error.max().item(),
                "copy_plus_allreduce": timing,
                "copy_only": copy,
                "estimated_allreduce_us": timing["gpu_us"] - copy["gpu_us"],
                "launch": launch,
            },
        )
    finally:
        torch.cuda.synchronize()
        for captured in (graph, copy_graph):
            if captured is not None:
                captured.reset()
        if communicator is not None:
            communicator.nccl.ncclCommDestroy(communicator.comm)
        if peer_group is not None:
            peer_group.close(cpu_group)
        if cpu_group is not None:
            dist.destroy_process_group(cpu_group)
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--name", default="default")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=(
            "default",
            "channels1",
            "channels2",
            "channels8",
            "channels16",
            "pynccl",
            "qwen_peer",
        ),
        default=["default", "channels1", "channels2", "channels8", "channels16"],
    )
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    from tools.verify_glm53_flash_gfx936 import require_idle

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(exist_ok=False, parents=True)
    reports = []
    if args.arms[0] != "default":
        parser.error("The default arm must run first to record reference outputs")
    for name in args.arms:
        channels = (
            int(name.removeprefix("channels")) if name.startswith("channels") else None
        )
        require_idle()
        directory = args.output_dir / name
        directory.mkdir()
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        if channels is not None:
            env["NCCL_MIN_NCHANNELS"] = env["NCCL_MAX_NCHANNELS"] = str(channels)
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            "8",
            __file__,
            "--worker",
            "--name",
            name,
            "--output-dir",
            str(directory),
        ]
        began = time.time()
        with (directory / "worker.log").open("w") as log:
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            save(directory / "process.json", {"pid": process.pid, "command": command})
            try:
                code = process.wait(timeout=600 if name == "qwen_peer" else 180)
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
        if code:
            raise RuntimeError(f"{name} exited {code}")
        ranks = [
            json.loads((directory / f"rank-{rank}.json").read_text())
            for rank in range(8)
        ]
        row = {
            "name": name,
            "elapsed_s": time.time() - began,
            "outputs_exact_default": all(r["outputs_exact_default"] for r in ranks),
            "median_rank_us": statistics.median(
                r["estimated_allreduce_us"] for r in ranks
            ),
            "ranks": ranks,
        }
        reports.append(row)
        save(args.output_dir / "results.json", {"arms": reports})
        print(
            name,
            row["outputs_exact_default"],
            round(row["median_rank_us"], 3),
            "us",
            flush=True,
        )


if __name__ == "__main__":
    main()
