"""Compare complete TP8 post-attention launches from two compiled kernel libraries.

Launch with torchrun after checking all cards are idle. Each rank reads original
checkpoint slices. This checks bitwise preservation of the former kernel, including
route IDs/weights, eager and graph execution, and the rows used by MTP verify.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
import torch.distributed as distributed
from safetensors import safe_open

from sgl_amd_mono.qwen38_flash_next.gfx936.program import (
    HIPProgram, PeerGroup, PostArguments, PostAttention, SyncArguments,
)
from sgl_amd_mono.qwen38_flash_next.gfx936.stage_timing import StageTiming, launches


class ReplicatedPeers:
    """Single-device diagnostic: all eight peer pointers alias this rank's data.

    The actual kernel and ABI remain intact, but this exercises no cross-device
    transport. It is useful for compiler/resource comparisons on a free card.
    """

    def __init__(self, device):
        self.device = device
        self.program = HIPProgram.get(device)
        self.memory = torch.zeros(self.program.information["peer_bytes"] // 4, dtype=torch.int32, device=device)
        self.memory[:16].fill_(0x3fffffff)
        self.state = torch.zeros(8, dtype=torch.int32, device=device)

    def arguments(self):
        pointers = (ctypes.c_void_p * 8)(*[self.memory.data_ptr()] * 8)
        return SyncArguments(pointers, self.state.data_ptr(), 0, self.program.timeout_ticks)

    def check(self):
        assert self.state[2].item() == 0 and self.memory[16].item() == 0

    def close(self, group):
        self.check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-library", required=True, type=Path)
    parser.add_argument("--candidate-library", required=True, type=Path, nargs="+")
    parser.add_argument("--model-path", type=Path, default=Path("/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master"))
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 33])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--timing-replays", type=int, default=16)
    parser.add_argument("--replicated-peers", action="store_true", help="single-card compiler diagnostic; does not validate TP8 transport")
    parser.add_argument("--report-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.timing_replays < 0 or any(not 1 <= rows <= 8 for rows in args.rows):
        parser.error("iterations must be positive, timing-replays nonnegative, and rows in 1..8")
    rank = 0 if args.replicated_peers else int(os.environ["RANK"])
    device = torch.device("cuda", 0 if args.replicated_peers else int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if not args.replicated_peers:
        distributed.init_process_group("gloo")
    peers = ReplicatedPeers(device) if args.replicated_peers else PeerGroup(device, rank, distributed.group.WORLD)
    def barrier():
        if not args.replicated_peers:
            distributed.barrier()
    programs = []
    paths = [args.baseline_library, *args.candidate_library]
    labels = [path.stem for path in paths]
    for path in paths:
        library = ctypes.CDLL(str(path.resolve()))
        library.flash_post.argtypes = [ctypes.POINTER(PostArguments), ctypes.c_void_p]
        programs.append(SimpleNamespace(library=library, check=HIPProgram.check))
    mapping = json.loads((args.model_path / "model.safetensors.index.json").read_text())["weight_map"]
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {"rank": rank, "replicated_peers": args.replicated_peers, "checks": [], "timings": [], "passed": False,
              "timing_scope": {"window_us": "barrier 33 release through barrier 39 release", "post_us": "start mark 701 through barrier 48 release; excludes the final inject add"},
              "libraries": [str(path) for path in paths]}
    report_path = args.report_dir / f"rank-{rank}.json"

    for layer_id in args.layers:
        def weight(suffix, selection=None):
            name = f"model.language_model.layers.{layer_id}.{suffix}"
            with safe_open(args.model_path / mapping[name], framework="pt", device="cpu") as f:
                value = f.get_tensor(name) if selection is None else f.get_slice(name)[selection]
                return value.contiguous().to(device)

        def parameter(value):
            return SimpleNamespace(weight=value)

        def connection(prefix, names):
            return SimpleNamespace(**{name: parameter(weight(f"{prefix}.{name}.weight")) for name in names})

        gate_up = torch.cat([weight("mlp.experts.gate_up_proj", (slice(None), slice(offset + rank * 80, offset + (rank + 1) * 80), slice(None))) for offset in (0, 640)], dim=1)
        down = weight("mlp.experts.down_proj", (slice(None), slice(None), slice(rank * 80, (rank + 1) * 80)))
        shared_up = torch.cat([weight(f"mlp.shared_expert.{name}_proj.weight", (slice(rank * 80, (rank + 1) * 80), slice(None))) for name in ("gate", "up")])
        shared_down = weight("mlp.shared_expert.down_proj.weight", (slice(None), slice(rank * 80, (rank + 1) * 80)))
        mlp = SimpleNamespace(shared_expert=SimpleNamespace(gate_up_proj=parameter(shared_up), down_proj=parameter(shared_down)), num_fused_shared_experts=0, gate=parameter(weight("mlp.gate.weight")), shared_expert_gate=parameter(weight("mlp.shared_expert_gate.weight")), experts=SimpleNamespace(w13_weight=gate_up, w2_weight=down))
        layer = SimpleNamespace(attn_hyper_connection=connection("attn_hyper_connection", ("block_inject_weight",)), mlp_hyper_connection=connection("mlp_hyper_connection", ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")), mlp=mlp)
        posts = [PostAttention(layer, peers) for _ in programs]
        for post, program in zip(posts, programs):
            post.program = program
        for rows in args.rows:
            generator = torch.Generator(device=device).manual_seed(20261202 + layer_id * 8 + rows)
            hidden = torch.randn(rows, 10240, generator=generator, device=device, dtype=torch.bfloat16)
            normalized = torch.empty_like(hidden)
            attention = torch.empty(rows, 2560, device=device, dtype=torch.bfloat16)
            for mode in ("eager", "graph"):
                graphs, graph_outputs = [], []
                if mode == "graph":
                    for post in posts:
                        barrier()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            output = post(attention, (hidden, normalized))
                        graphs.append(graph)
                        graph_outputs.append(output)
                for iteration in range(args.iterations):
                    hidden.normal_(generator=generator)
                    normalized.normal_(generator=generator)
                    attention.normal_(generator=generator).mul_(0.01)
                    outputs = []
                    for index, post in enumerate(posts):
                        torch.cuda.synchronize(device)
                        barrier()
                        before = post.executions.item()
                        if mode == "graph":
                            graphs[index].replay()
                            output = graph_outputs[index]
                        else:
                            output = post(attention, (hidden, normalized))
                        peers.check()
                        assert post.executions.item() == before + 1, "missing eager/graph kernel execution"
                        outputs.append(output)
                    for index in range(1, len(posts)):
                        exact = {"output": torch.equal(outputs[0].view(torch.int16), outputs[index].view(torch.int16))}
                        for name in ("reduced_attention", "post_attention", "normalized", "lowrank", "gates", "mixed", "router_logits", "top_ids", "top_weights", "inject_gates", "projected", "activated", "expert_output", "local_moe", "reduced_moe"):
                            left, right = (getattr(posts[i], name)[:rows] for i in (0, index))
                            # Compare raw bits, including FP32 gates, BF16 signed zero and route IDs.
                            exact[name] = torch.equal(left.view(torch.uint8), right.view(torch.uint8))
                        finite = all(torch.isfinite(outputs[i]).all().item() for i in (0, index))
                        check = {"layer": layer_id, "rows": rows, "mode": mode, "iteration": iteration, "variant": labels[index], "finite": finite, "exact": exact}
                        report["checks"].append(check)
                        report_path.write_text(json.dumps(report, indent=2) + "\n")
                        assert finite and all(exact.values()), check
            print(json.dumps({"rank": rank, "layer": layer_id, "rows": rows, "passed": True}), flush=True)
            if args.timing_replays:
                timing = StageTiming(device, rank, records=max(8192, args.timing_replays * len(programs) * 40))
                for program in programs:
                    timing.attach(program)
                timing.reset()
                order = []
                for repeat in range(args.timing_replays):
                    for index in (range(len(programs)) if repeat % 2 == 0 else reversed(range(len(programs)))):
                        torch.cuda.synchronize(device)
                        barrier()
                        graphs[index].replay()
                        torch.cuda.synchronize(device)
                        order.append(index)
                records, dropped = timing.read()
                timing.detach()
                recorded = list(launches(records))
                assert not dropped and len(recorded) == len(order)
                ticks_per_us = peers.program.information["clock_khz"] / 1000
                samples = {i: {"window_us": [], "post_us": []} for i in range(len(programs))}
                for launch, index in zip(recorded, order):
                    marks = dict(launch["marks"])
                    samples[index]["window_us"].append((marks[39] - marks[33]) / ticks_per_us)
                    samples[index]["post_us"].append((marks[48] - marks[701]) / ticks_per_us)
                for index, values in samples.items():
                    report["timings"].append({"layer": layer_id, "rows": rows, "variant": labels[index], **values, "median_window_us": statistics.median(values["window_us"]), "median_post_us": statistics.median(values["post_us"])})
                (args.report_dir / f"stages-layer-{layer_id}-rows-{rows}-rank-{rank}.json").write_text(json.dumps({"records": records.tolist(), "order": order, "ticks_per_us": ticks_per_us}) + "\n")
                peers.check()
                report_path.write_text(json.dumps(report, indent=2) + "\n")
        del posts, layer, mlp, gate_up, down, shared_up, shared_down
    report["passed"] = True
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    peers.close(distributed.group.WORLD)
    if not args.replicated_peers:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
