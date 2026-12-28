#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the rank-local 288-channel routed-expert TP8 prototype.

This deliberately exercises only the standalone MoE operator.  It does not
alter the full-K2 EP8 serving path.  Every rank loads its own intermediate
channel shard, computes the same six routed experts, and all-reduces the
rank-local output.  The reference is reduced in the same way so that the
check covers both the 288-channel kernel and the TP sum.
"""

import argparse
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from tools.verify_deepseek_v41_gfx936 import _nrmse, _reference_moe
from sgl_amd_mono.deepseek_v41.gfx936.checkpoint import Checkpoint, DEFAULT_MODEL
from sgl_amd_mono.deepseek_v41.gfx936.moe import HIDDEN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--output", type=str)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 8:
        raise SystemExit(f"routed-expert TP8 requires WORLD_SIZE=8, got {world_size}")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    device = torch.device("cuda", local_rank)
    try:
        checkpoint = Checkpoint(args.model)
        weights = checkpoint.load_moe(args.layer, rank, device)
        generator = torch.Generator(device=device).manual_seed(41)
        trials = [torch.zeros((1, HIDDEN), device=device, dtype=torch.bfloat16)]
        trials.extend(
            torch.randn((1, HIDDEN), device=device, generator=generator).bfloat16() * scale
            for scale in (0.1, 1.0, 3.0, 10.0)
        )
        if args.trials < 1 or args.trials > len(trials):
            raise SystemExit(f"--trials must be in [1, {len(trials)}]")
        dist.barrier()
        replay = None
        graph = None
        graph_input = None
        if args.graph:
            graph_input = trials[0].clone()
            weights(graph_input)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = weights(graph_input)
            graph.replay()
            torch.cuda.synchronize(device)
        results = []
        for index, x in enumerate(trials[:args.trials]):
            actual, ids, route = weights(x)
            if graph is not None:
                graph_input.copy_(x)
                graph.replay()
                torch.cuda.synchronize(device)
                for replay_value, eager_value in zip(replay, (actual, ids, route)):
                    torch.testing.assert_close(replay_value, eager_value, rtol=0, atol=0)
            expected, expected_ids, expected_route = _reference_moe(x, weights)
            torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
            torch.testing.assert_close(route, expected_route, rtol=1e-5, atol=1e-6)
            dist.all_reduce(actual)
            dist.all_reduce(expected)
            error = _nrmse(actual, expected)
            result = {"rank": rank, "trial": index, "nrmse": error}
            results.append(result)
            if rank == 0:
                print(json.dumps(result), flush=True)
            if error > 0.005:
                raise AssertionError(f"TP8 trial {index} failed: {result}")
        dist.barrier()
        if rank == 0 and args.output:
            with open(args.output, "w") as output:
                json.dump({"layer": args.layer, "world_size": world_size, "graph": args.graph,
                           "cases": results}, output, indent=2)
                output.write("\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
