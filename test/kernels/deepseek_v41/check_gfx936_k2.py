# SPDX-License-Identifier: Apache-2.0
"""Exercise complete gfx936 K2 on eight peer-accessible GPUs."""

import argparse
import json
import socket
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.deepseek_v41.gfx936.k2 import ops


def rank_check(rank, port, report):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=8)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    sm = dict(device=device, dtype=torch.bfloat16)
    fp = dict(device=device, dtype=torch.float32)
    i8 = dict(device=device, dtype=torch.int8)
    i32 = dict(device=device, dtype=torch.int32)
    op = ops()
    msize, ssize, khz = op.sizes()
    mailbox = PeerBuffer(msize, dist.group.WORLD, rank, 8, device)
    scratch = torch.empty(ssize, device=device, dtype=torch.uint8)
    assert (scratch.data_ptr() + op.shadow_offsets()[2]) % 16 == 0
    gate_up = torch.empty(48, 4608, 2560, **i8)
    down = torch.empty(48, 5120, 1152, **i8)
    gate_up[0].fill_(0x11)
    down[0].fill_(0x11)
    gate_scale = (rank + 1) * 0.00010
    down_scale = (rank + 1) * 0.001
    weights = [
        torch.zeros(8, 1024, 4096, **sm),
        torch.zeros(5120, 8192, **i8), torch.ones(5120, **fp),
        torch.zeros(24, 20480, **fp), torch.ones(3, **fp), torch.zeros(24, **fp),
        torch.ones(5120, **sm), torch.zeros(384, 5120, **sm),
        gate_up, torch.full((48, 4608, 1), gate_scale / 16, **fp),
        down, torch.full((48, 5120, 1), down_scale / 16, **fp),
        torch.zeros(4608, 5120, **i8), torch.ones(4608, **fp),
        torch.zeros(5120, 2304, **i8), torch.ones(5120, **fp),
    ]
    freq = torch.zeros(8, 64, **fp)
    freq[:, ::2] = 1
    sink = torch.full((64,), -100., **fp)
    cache = torch.zeros(1, 64*585, device=device, dtype=torch.uint8)
    cache[:, 64*576:64*584] = 127
    pick = [[48 * ((i+j) % 8) for j in range(6)] for i in range(8)]
    table = torch.tensor(pick, **i32)
    bias = torch.full((384,), -1.0, **fp)
    bias[table[rank].long()] = torch.arange(6, 0, -1, **fp)
    timeline = torch.empty(80, 31, device=device, dtype=torch.int64)

    def round_reference(r):
        gs = (r + 1) * 0.00010
        ds = (r + 1) * 0.001
        v = torch.tensor(5120 * gs, dtype=torch.bfloat16).float()
        act = (torch.nn.functional.silu(v).bfloat16().float() * v).bfloat16().float()
        return (act * (2304 * ds)).bfloat16().float()
    cases = []
    for width in (0, 1, 2, 3, 4, 5, 6):
        m = (width + rank) % 7
        use_hash = width % 2 == 0
        q = torch.zeros(m, 64, 512, **sm)
        positions = torch.zeros(m, **i32)
        ids = torch.arange(rank, rank + m, **i32) % 8
        valid = max(0, m - (m == 6))
        count = torch.tensor(valid, **i32)
        lens = torch.full((m,), 1, **i32)
        idx = torch.zeros(m, 64, **i32)
        residual = torch.arange(1, 5, **sm)[None, :, None].expand(m, 4, 5120).contiguous()
        attn_pre = torch.full((m, 4), 0.25, **fp)
        attn_post = torch.ones(m, 4, **fp)
        attn_comb = torch.full((m, 4, 4), 0.25, **fp)
        y = torch.empty(m, 5120, **sm)
        r = torch.empty_like(residual)
        pre = torch.empty_like(attn_pre)
        post = torch.empty_like(attn_post)
        comb = torch.empty_like(attn_comb)
        materialized = torch.empty_like(residual)

        def call():
            op.launch(
                q, positions, freq, sink, (cache, idx, lens),
                (cache.view(torch.float8_e4m3fn), idx, lens), 64, 64, 584, 512**-.5,
                weights, (residual, attn_pre, attn_post, attn_comb), (y, r, pre, post, comb, materialized),
                None if use_hash else bias, table if use_hash else None, ids, count,
                mailbox.addresses, mailbox.bytes, scratch, rank, khz * 10_000,
                1.5, True, 1e-6, 1e-20, 1e-20, 20, True, timeline,
            )
        dist.barrier()
        call()
        torch.cuda.synchronize()
        want = []
        for t in range(m):
            edge = rank + t if use_hash else rank
            selected = [(edge + j) % 8 for j in range(6)]
            want.append((sum(round_reference(e) * 0.25 for e in selected)).bfloat16().item() if t < valid else 0)
        expected = torch.tensor(want, **sm)[:, None].expand(m, 5120)
        assert torch.equal(r, torch.full_like(r, 2.5))
        assert torch.equal(y, expected), (rank, m, y[:, 0], expected[:, 0])
        eager = [v.clone() for v in (y, r, pre, post, comb, materialized)]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        for _ in range(2):
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            assert all(torch.equal(a, b) for a, b in zip(eager, (y, r, pre, post, comb, materialized)))
        assert (timeline[:, 1:] > 0).all()
        assert ((timeline[:, 0] >> 32) & (1 << 15)).all()
        cases.append(dict(width=m, active=valid, hash_routing=use_hash, eager_match=True, graph_replays=2))
        print(f"rank {rank} rotation {width} rows {m} passed", flush=True)
    if report:
        Path(report, f"peer-rank-{rank}.json").write_text(json.dumps(cases, indent=2) + "\n")
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(rank_check, args=(port, args.output_dir), nprocs=8, start_method="fork")


if __name__ == "__main__":
    main()
