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
from sgl_amd_mono.deepseek_v41.gfx936.serving_full_k2 import _pack_decode_wo_a
from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import BLOCKS, STAGES


def check_draft_sample(op, device):
    gen = torch.Generator(device=device).manual_seed(2701)
    opts = dict(device=device, generator=gen, dtype=torch.bfloat16)
    base = torch.randn(1, 5, 129280, **opts)
    embedding = torch.randn(129280, 256, **opts) * 0.05
    weight = torch.randn(129280, 256, **opts) * 0.5
    # Tie across a tile boundary and exercise both K stagger positions.
    weight[31:33].zero_()
    base[0, 1, 31:33] = 100
    anchor = torch.tensor([129279], device=device)
    tokens, logits, greedy, temp = op.draft_sample(
        base, anchor, embedding, weight, torch.ones(1, device=device, dtype=torch.int32),
        torch.zeros(1, 1, device=device),
    )
    for i in range(5):
        bias = torch.nn.functional.linear(embedding[anchor], weight)
        scores = base[:, i].float() + bias.float()
        assert torch.equal(logits[:, i].view(torch.int32), scores.view(torch.int32))
        anchor = scores.argmax(dim=-1)
        assert torch.equal(tokens[:, i], anchor)
    assert tokens[0, 1].item() == 31
    assert greedy.item() and torch.equal(temp, torch.full_like(temp, 1e-5))


def sparse_inputs(device, rank, rows, extra_width=512):
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    gen = torch.Generator(device=device).manual_seed(2701 + rank)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    def pages(width, lengths):
        kv = rand(width // 64, 64, 512) * 0.4
        buf = torch.zeros(width // 64, 64 * 585, device=device, dtype=torch.uint8)
        data = buf[:, :64 * 576].view(-1, 64, 576)
        data[..., :448] = (kv[..., :448] * 128).to(torch.float8_e4m3fn).view(torch.uint8)
        data[..., 448:] = kv[..., 448:].bfloat16().view(torch.uint8)
        buf[:, 64 * 576:64 * 584] = 120
        idx = torch.arange(width, device=device, dtype=torch.int32).repeat(rows, 1)
        return buf, idx, torch.tensor(lengths[-rows:], device=device, dtype=torch.int32)

    q, sink = rand(rows, 64, 512).bfloat16(), rand(64) * 5
    swa = pages(128, [1, 31, 63, 64, 65, 128])
    extra = pages(extra_width, [0, 1, 64, 129, 511, 512])
    ref, _ = flash_mla_with_kvcache(
        q=q.unsqueeze(1), k_cache=swa[0][:, :64 * 584].view(-1, 64, 1, 584),
        block_table=None, cache_seqlens=None, head_dim_v=512,
        tile_scheduler_metadata=get_mla_metadata()[0], softmax_scale=512**-.5,
        is_fp8_kvcache=True, indices=swa[1].unsqueeze(1), topk_length=swa[2], attn_sink=sink,
        extra_k_cache=extra[0][:, :64 * 584].view(-1, 64, 1, 584),
        extra_indices_in_kvcache=extra[1].unsqueeze(1), extra_topk_length=extra[2],
    )
    return q, sink, swa, extra, ref.reshape_as(q)


def rank_check(rank, port, report, bs1):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=8)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    sm = dict(device=device, dtype=torch.bfloat16)
    fp = dict(device=device, dtype=torch.float32)
    i8 = dict(device=device, dtype=torch.int8)
    i32 = dict(device=device, dtype=torch.int32)
    op = ops()
    if bs1 and rank == 0:
        check_draft_sample(op, device)
    msize, ssize, khz = op.sizes()
    mailbox = PeerBuffer(msize, dist.group.WORLD, rank, 8, device)
    scratch = torch.empty(ssize, device=device, dtype=torch.uint8)
    assert (scratch.data_ptr() + op.shadow_offsets()[2]) % 16 == 0
    gate_up = torch.empty(48, 4608, 2560, **i8)
    down = torch.empty(48, 5120, 1152, **i8)
    # Distinct local expert IDs exercise the short gate/up and down passes.
    local_experts = 8 if bs1 else 1
    gate_up[:local_experts].fill_(0x11)
    if bs1:
        # Opposite signs distinguish the two packed words in each HIPC pair.
        gate_up[:local_experts].view(-1, 8)[:, 4:] = -1
    down[:local_experts].fill_(0x11)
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
    if bs1:
        angle = torch.arange(32, **fp)
        freq[1, ::2], freq[1, 1::2] = angle.cos(), angle.sin()
    cache = torch.zeros(1, 64*585, device=device, dtype=torch.uint8)
    cache[:, 64*576:64*584] = 127
    pick = [[48 * ((i + j) % 8) + i % local_experts for j in range(6)] for i in range(8)]
    table = torch.tensor(pick, **i32)
    bias = torch.full((384,), -1.0, **fp)
    bias[table[rank].long()] = 1.0 if bs1 else torch.arange(6, 0, -1, **fp)
    stages = len(STAGES["k2"])
    timeline = torch.empty(BLOCKS, 1 + 2 * stages, device=device, dtype=torch.int64)
    # Each rank owns four FP8 rows. The sliced hashes have the same stride as
    # a single Engram layer in the two-layer hash tensor.
    table_values = torch.arange(4, **fp) + rank * 4 + 1
    shard = table_values[:, None].expand(4, 256).to(torch.float8_e4m3fn).contiguous()
    scales = torch.full((4, 8), 128, device=device, dtype=torch.uint8)
    shard_args = (shard.data_ptr(), scales.data_ptr(), rank * 4, 4)
    offset = op.engram_offset()

    def round_reference(r, input_sum):
        gs = (r + 1) * 0.00010
        ds = (r + 1) * 0.001
        v = torch.tensor(input_sum * gs, dtype=torch.bfloat16).float()
        act = (torch.nn.functional.silu(v).bfloat16().float() * v).bfloat16().float()
        return (act * (2304 * ds)).bfloat16().float()
    cases = []
    scenarios = [(1, 0), (1, 7)] if bs1 else [(i, -1) for i in range(7)]
    for width, source in scenarios + [(6, 0), (6, 7)]:
        input_sum = 5120
        if width == 6:
            # Channel 0 is exactly 0.5 in INT8 units. The shared expert
            # consumes 1 from fused RMSNorm and the routed experts see 0.
            weights[6].fill_(254 / 256)
            weights[6][0] = 1 / 256
            input_sum = 5119 * (254 / 256)
            weights[12][:, 0] = 1
            weights[13].fill_(128)
            weights[14][:, 0] = 1
        if bs1:
            # Match the second word's sign so the analytic dot stays unchanged.
            weights[6].view(-1, 16)[:, 8:] = -weights[6][1]
        m = (width + rank) % 7
        if source >= 0:
            m = width if rank == source else 0
            # Give every replica identical, nonzero projection weights. Compare
            # both K halves and all groups against the local projection.
            gen = torch.Generator(device=device).manual_seed(3031 + source)
            weights[0].normal_(std=0.02, generator=gen)
            weights[1].random_(-8, 8, generator=gen)
            weights[2].fill_(0.001)
        use_hash = width % 2 == 0
        choices = pick
        lookup = table
        if bs1 and use_hash and source == 7:
            # Tokens 7,0,1,2,3,4 send 2+3+3+3+3+2 rows to expert 0.
            choices = [[0, 0, 0 if i < 4 else 192, 48, 96, 144] for i in range(8)]
            lookup = torch.tensor(choices, **i32)
        positions = torch.full((m,), int(bs1 and source == 7), **i32)
        ids = torch.arange(rank, rank + m, **i32) % 8
        valid = m - int(m == 6 and source < 0)
        count = torch.tensor(valid, **i32)
        lens = torch.full((m,), 1, **i32)
        idx = torch.zeros(m, 64, **i32)
        if m == 6 or (m == 1 and source >= 0):
            # Rank 7's six-row case keeps a long-context index buffer with a short live prefix.
            extra_width = 4096 if m == 6 and source == 7 else 512
            q, sink, swa, extra, reference = sparse_inputs(device, rank, m, extra_width)
        else:
            q, sink = torch.zeros(m, 64, 512, **sm), torch.full((64,), -100., **fp)
            swa, extra = (cache, idx, lens), (cache.view(torch.float8_e4m3fn), idx, lens)
            # DTK's V4 dequantizer maps an E4M3 zero at unit scale to 2^-35.
            reference = torch.zeros_like(q)
            reference[..., :448] = 2.0**-35
        mla = scratch.narrow(0, op.shadow_offsets()[0], q.numel() * 2).view(torch.bfloat16).view_as(q)
        residual = torch.arange(1, 5, **sm)[None, :, None].expand(m, 4, 5120).contiguous()
        attn_pre = torch.full((m, 4), 0.25, **fp)
        attn_post = torch.ones(m, 4, **fp)
        if source >= 0:
            attn_post.zero_()  # Keep the analytic FFN reference independent of WO.
        attn_comb = torch.full((m, 4, 4), 0.25, **fp)
        y = torch.empty(m, 5120, **sm)
        r = torch.empty_like(residual)
        pre = torch.empty_like(attn_pre)
        post = torch.empty_like(attn_post)
        comb = torch.empty_like(attn_comb)
        materialized = torch.empty_like(residual)
        hashes = (torch.arange(m * 48, device=device).view(m, 48) + rank) % 33 - 1
        hashes = hashes[:, 24:]
        gathered = mailbox.bytes.narrow(0, offset, m * 6144 * 2).view(torch.bfloat16).view(m, 24, 256)
        values = torch.arange(1, 33, **fp).to(torch.float8_e4m3fn).float() * 2
        expected_rows = torch.where(hashes >= 0, values[hashes], 0).bfloat16()

        decode_weights = weights
        if source >= 0 and width == 1:
            decode_weights = (_pack_decode_wo_a(weights[0][rank]), *weights[1:])

        def call(owner=source):
            op.launch(
                q, positions, freq, sink, swa, extra, 64, 64, 584, 512**-.5,
                decode_weights if owner >= 0 else weights,
                (residual, attn_pre, attn_post, attn_comb), (y, r, pre, post, comb, materialized),
                None if use_hash else bias, lookup if use_hash else None, ids, count,
                mailbox.addresses, mailbox.bytes, scratch, rank, khz * 10_000,
                1.5, True, 1e-6, 1e-20, 1e-20, 20, True, timeline,
                hashes, shard_args, owner, width,
            )
        dist.barrier()
        if source >= 0:
            attn = scratch.narrow(0, op.shadow_offsets()[1], y.numel() * 2).view(torch.bfloat16).view_as(y)
            call(-1)
            local = attn.clone()
            attn.zero_()
        call()
        torch.cuda.synchronize()
        assert mailbox.bytes.narrow(0, op.fault_offset(), 4).view(torch.int32).item() == 0
        if source >= 0:
            assert torch.equal(attn, local)
            if m:
                assert local.view(m, 8, -1).abs().amax(dim=(0, 2)).gt(0).all()
                if bs1 and not use_hash:
                    # Equal scores must select lower IDs first across 64-expert groups.
                    routes = mailbox.bytes.narrow(0, op.shadow_offsets()[5], 6 * 4).view(torch.int32)
                    assert routes.tolist() == sorted(pick[rank])
        want = []
        for t in range(m):
            edge = rank + t if use_hash else rank
            selected = [e // 48 for e in choices[edge % 8]]
            want.append((sum(round_reference(e, input_sum) * 0.25 for e in selected)).bfloat16().item()
                        if t < valid else 0)
        expected = torch.tensor(want, **sm)[:, None].expand(m, 5120)
        if width == 6:
            shared = scratch.narrow(0, op.shadow_offsets()[3], y.numel() * 2).view(torch.bfloat16).view_as(y)
            value = torch.nn.functional.silu(torch.tensor(1.)).bfloat16().item()
            assert torch.equal(shared, torch.full_like(shared, value))
            expected = expected + value
        assert torch.equal(mla, reference), (rank, m, (mla != reference).sum())
        assert torch.equal(r, torch.full_like(r, 2.5))
        assert torch.equal(gathered, expected_rows[..., None].expand_as(gathered))
        assert torch.equal(y, expected), (rank, m, y[:, 0], expected[:, 0])
        # Every channel is constant here. Match hc_post's FP32 accumulation
        # and its final BF16 truncation on the standalone materialization path.
        z = 2.5 * comb[:, 0]
        z = (z.double() + expected[:, :1].double() * post.double()).float()
        for j in range(1, 4):
            z = (z.double() + 2.5 * comb[:, j].double()).float()
        bits = (z.view(torch.int32) >> 16).to(torch.int16)
        assert torch.equal(materialized.view(torch.int16), bits[..., None].expand_as(materialized))
        if not bs1:
            eager = [v.clone() for v in (y, r, pre, post, comb, materialized)]
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call()
            for _ in range(2):
                dist.barrier()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(mla, reference)
                if source >= 0:
                    assert torch.equal(attn, local)
                assert all(torch.equal(a, b) for a, b in zip(eager, (y, r, pre, post, comb, materialized)))
                assert torch.equal(gathered, expected_rows[..., None].expand_as(gathered))
        assert (timeline[:, 1:] > 0).all()
        assert (timeline[:, 2:] >= timeline[:, 1:-1]).all()
        activity = timeline[:, 0] >> 32
        assert (activity & (1 << stages)).all()
        if m == 0:
            # Only CTA 0 clears this peer's Engram IDs. No local RMSNorm.
            assert (activity & (1 << 12)).nonzero().flatten().tolist() == [0]
            assert (activity & 1).nonzero().flatten().tolist() == [BLOCKS - 1]
        if source >= 0:
            if m == 1:
                # Ten 64-key splits, four head tiles and two PV shards.
                assert (activity & 1).all()
            assert (activity & (1 << 1)).count_nonzero() == min(m * 64, BLOCKS)
            assert (activity & (1 << 3)).count_nonzero() == 64
            assert (activity & (1 << 5)).count_nonzero() == 8 * m
            assert not (activity & (1 << 7)).any()
            assert (activity & (1 << 8)).all()
            assert (activity & (1 << 9)).all()
            routed = [e for t in range(width) for e in choices[(source + t) % 8] if e // 48 == rank]
            gate_blocks = 72 if len(set(routed)) <= 2 else BLOCKS
            assert (activity & (1 << 18)).count_nonzero() == (gate_blocks if routed else 0)
            assert (activity & (1 << 19)).count_nonzero() == len(routed)
            assert (activity & (1 << 20)).count_nonzero() == (BLOCKS if routed else 0)
            assert (activity & (1 << 22)).count_nonzero() == (BLOCKS if m else 0)
        elif m == 0:
            assert not (activity & (1 << 8)).any()
        assert (activity & (1 << 21)).nonzero().flatten().tolist() == [BLOCKS - 1]
        cases.append(dict(width=m, source=source, active=valid, hash_routing=use_hash, eager_match=True,
                          graph_replays=0 if bs1 else 2))
        print(f"rank {rank} rotation {width} source {source} rows {m} passed", flush=True)
    if report:
        Path(report, f"peer-rank-{rank}.json").write_text(json.dumps(cases, indent=2) + "\n")
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bs1", action="store_true", help="only eager single-source decode and DSpark on DP 0 and 7")
    args = parser.parse_args()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(rank_check, args=(port, args.output_dir, args.bs1), nprocs=8, start_method="fork")


if __name__ == "__main__":
    main()
