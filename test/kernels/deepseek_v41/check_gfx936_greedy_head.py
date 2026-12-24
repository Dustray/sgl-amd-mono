# SPDX-License-Identifier: Apache-2.0
"""Check the BF16 decode and verify heads against native matmul + argmax on gfx936."""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

from sgl_amd_mono.common.gpus import check_gpus_idle
from sgl_amd_mono.deepseek_v41.gfx936.greedy_head import ops, pack_weight, sharded_top1


def native(hidden, weight):
    return (hidden @ weight.T).float().argmax(dim=-1)


def check_edges(project, hidden):
    weight = torch.zeros((81, 5120), device=hidden.device, dtype=hidden.dtype)
    hidden.zero_()
    hidden[0, 0] = 1
    weight[15, 0] = weight[16, 0] = weight[80, 0] = 8
    assert project(hidden, weight).item() == native(hidden, weight).item() == 15
    weight[80, 0] = 16
    assert project(hidden, weight).item() == native(hidden, weight).item() == 80
    weight[63, 0] = weight[64, 0] = float("nan")
    assert project(hidden, weight).item() == native(hidden, weight).item() == 63
    weight.fill_(float("-inf"))
    hidden.fill_(1)
    assert project(hidden, weight).item() == native(hidden, weight).item() == 0


def measure(graphs, launches):
    samples = [[], []]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for repeat in range(12):
        for i in (repeat % 2, 1 - repeat % 2):
            events[0].record()
            graphs[i].replay()
            events[1].record()
            events[1].synchronize()
            samples[i].append(events[0].elapsed_time(events[1]) * 1000 / launches)
    return [statistics.median(s) for s in samples]


def check_sharded(tokens):
    rank = int(os.environ["LOCAL_RANK"])
    if rank == 0:
        check_gpus_idle(require=True)
    torch.cuda.set_device(rank)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    dist.init_process_group("nccl")
    graph = None
    try:
        assert dist.get_world_size() == 8
        torch.manual_seed(5324)
        rows = 129280 // 8
        hidden = torch.empty((tokens, 5120), **opts)
        local = torch.empty((rows, 5120), **opts)
        weight = torch.randn((129280, 5120), **opts) if rank == 0 else None
        dist.scatter(local, list(weight.split(rows)) if rank == 0 else None)
        packed = pack_weight(local)
        del local

        def project():
            return sharded_top1(hidden, packed, rows * rank, source=0, return_score=True)

        for repeat in range(18):
            if rank == 0:
                hidden.normal_()
                if repeat == 0:
                    # All vocabulary rows tie across all eight shards.
                    hidden.zero_()
            actual, score = project()
            if rank == 0:
                logits = (hidden @ weight.T).float()
                expected = logits.argmax(dim=-1)
                expected_score = logits.gather(1, expected[:, None])
            else:
                expected = torch.empty_like(actual)
                expected_score = torch.empty_like(score)
            dist.broadcast(expected, src=0)
            dist.broadcast(expected_score, src=0)
            assert torch.equal(expected, actual), (rank, repeat, expected, actual)
            assert torch.equal(score, expected_score), (rank, repeat, expected_score, score)

        dist.barrier()
        times = []
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(18):
            start.record()
            project()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000)
        if rank == 0:
            base = []
            for _ in range(18):
                start.record()
                native(hidden, weight)
                end.record()
                end.synchronize()
                base.append(start.elapsed_time(end) * 1000)
            print(f"Eight-rank projection matched 18 inputs; median {statistics.median(base):.2f} "
                  f"-> {statistics.median(times):.2f} us including both collectives", flush=True)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, _ = project()
        for _ in range(8):
            if rank == 0:
                hidden.normal_()
            graph.replay()
            expected = native(hidden, weight) if rank == 0 else torch.empty_like(captured)
            dist.broadcast(expected, src=0)
            assert torch.equal(expected, captured), (rank, expected, captured)
        if rank == 0:
            print("Eight graph replays matched the native vocabulary head", flush=True)
    finally:
        if graph is not None:
            torch.cuda.synchronize()
            graph.reset()
        dist.destroy_process_group()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--sharded", action="store_true", help="compare eight vocabulary shards under torchrun")
    parser.add_argument("--rows", type=int, choices=(1, 6), default=1, help="rows per sharded projection")
    args = parser.parse_args()
    if args.sharded:
        check_sharded(args.rows)
        return
    check_gpus_idle(require=True, cards=(args.device,))
    torch.cuda.set_device(args.device)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    project = ops().project_top1
    hidden = torch.empty((1, 5120), **opts)
    weight = torch.randn((129280, 5120), **opts)
    check_edges(project, hidden)

    graphs, captured = [], []
    launches = 8
    for op in (native, project):
        hidden.normal_()
        op(hidden, weight)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(launches):
                token = op(hidden, weight)
        graphs.append(graph)
        captured.append(token)

    for _ in range(16):
        hidden.normal_()
        expected = native(hidden, weight)
        assert torch.equal(project(hidden, weight), expected)
        for graph in graphs:
            graph.replay()
        assert all(torch.equal(token, expected) for token in captured)

    base, fused = measure(graphs, launches)
    print(f"16 eager/Graph inputs and four edge cases matched; median {base:.2f} -> {fused:.2f} us")


if __name__ == "__main__":
    main()
