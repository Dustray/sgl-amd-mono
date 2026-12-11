# SPDX-License-Identifier: Apache-2.0
"""Exercise the gfx938 FlyDSL TP reduction on distinct HIP IPC ranks."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing


def inputs(ranks, rows, seed):
    shape = (rows, 5120)
    generator = torch.Generator().manual_seed(seed)
    shards = []
    for rank in range(ranks):
        noise = torch.randn(shape, generator=generator)
        # Independent rank inputs with signed rows and cancellation.
        noise[:, ::7] *= 2 ** (rank - ranks // 2)
        shards.append(noise.bfloat16())
    reference = shards[0].float()
    for shard in shards[1:]:
        reference = reference + shard.float()
    return shards, reference.bfloat16()


def graph_time(graph):
    for _ in range(8):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(80):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (80 * 12)


def capture_sglang_collectives(reducer, x, packed, logits):
    from sgl_amd_mono_0518 import deepseek_v41_flydsl as hooks
    from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import MultimemAllGatherer
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.engram import EngramEmbedding
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.plugins.hook_registry import HookRegistry

    hooks.register()
    HookRegistry.apply_hooks()
    group = SimpleNamespace(ranks=tuple(range(reducer.ranks)))
    embed = SimpleNamespace()
    engram = SimpleNamespace(embed=embed, layer_hash_index=0)
    gatherer = SimpleNamespace()
    processor = SimpleNamespace(_logits_gatherer=gatherer)
    values = packed.view(torch.bfloat16).reshape(2, 24, 256)

    def reduce(_owner, source, *_args):
        return GroupCoordinator.all_reduce(group, source)

    collective = hooks._decode_collective.set((group.ranks, reducer))
    layer = hooks._decode_layer.set(SimpleNamespace(layer_id=0))
    table = hooks._decode_engram.set(engram)
    head = hooks._decode_logit_processor.set(processor)
    try:
        first = hooks._with_tp_reduction(reduce, "embedding", None, x[1])
        packed_out = EngramEmbedding._reduce_owned_rows(embed, values).view(torch.int32).reshape_as(packed)
        second = hooks.around_attn_tp_reduction(reduce, None, x[2])
        gathered = MultimemAllGatherer.__call__(gatherer, logits)
        last = hooks.around_moe_tp_reduction(lambda source: reduce(None, source), x[1])
        attn_gathered = LogitsProcessor._gather_attn_tp_logits(processor, logits)
    finally:
        hooks._decode_logit_processor.reset(head)
        hooks._decode_engram.reset(table)
        hooks._decode_layer.reset(layer)
        hooks._decode_collective.reset(collective)
    return first, packed_out, second, gathered, last, attn_gathered


def verify_dp_engram(reducer, *, verify_width=0):
    from sgl_amd_mono_0518 import deepseek_v41_flydsl as hooks
    from sglang.srt.layers.dp_attention import DpPaddingMode, set_dp_buffer_len
    from sglang.srt.layers.engram import EngramEmbedding
    from sglang.srt.plugins.hook_registry import HookRegistry

    hooks.register()
    HookRegistry.apply_hooks()
    rows_per_shard = 12
    table_rows = reducer.ranks * rows_per_shard
    start = reducer.rank * rows_per_shard
    cols = torch.arange(table_rows * 256, device=reducer.device).view(table_rows, 256)
    payload = (((cols * 31 + 7) % 127) | ((cols % 2) << 7)).to(torch.uint8).view(torch.float8_e4m3fn)
    exponents = (cols[:, ::32] // 17 % 18 + 115).to(torch.uint8).view(torch.float8_e8m0fnu)
    native = SimpleNamespace(host_table=None, dim=256, rows=table_rows, row_start=0, weight=payload, scale=exponents)
    native._table_ptrs = lambda: (payload.data_ptr(), exponents.data_ptr())
    native._empty = lambda indices: EngramEmbedding._empty(native, indices)
    table = EngramEmbedding._owned_rows(native, torch.arange(table_rows, device=reducer.device))
    embed = SimpleNamespace(
        tp_size=reducer.ranks, host_table=None, dim=256, row_start=start, rows=rows_per_shard,
        weight=payload.narrow(0, start, rows_per_shard), scale=exponents.narrow(0, start, rows_per_shard),
    )
    embed._owned_rows = lambda indices: EngramEmbedding._owned_rows(embed, indices)
    engram = SimpleNamespace(embed=embed, layer_hash_index=0)
    collective = hooks._decode_dp_engram.set((tuple(range(reducer.ranks)), reducer))
    owner = hooks._decode_engram.set(engram)
    capture_rows = (verify_width, 2 * verify_width) if verify_width else (1, 2)
    transport = SimpleNamespace(capture_rows=capture_rows) if verify_width else None
    speculative = hooks._verify_ep_transport.set(transport)
    stage = "DP Engram gather and reduce-scatter"
    if verify_width:
        stage = "DSPARK target " + stage
    try:
        cases = [(mode, rows) for mode in (DpPaddingMode.MAX_LEN, DpPaddingMode.SUM_LEN) for rows in capture_rows]
        for padding, rows in cases:
            counts = [rows] * reducer.ranks
            batch = SimpleNamespace(dp_padding_mode=padding, global_num_tokens_cpu=counts)
            set_dp_buffer_len(reducer.ranks * rows, rows, padding.is_max_len(), counts)
            indices = torch.zeros((rows, 24), dtype=torch.long, device=reducer.device)
            base = torch.arange(rows * 24, device=reducer.device).reshape_as(indices)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = EngramEmbedding._dp_sharded_lookup(embed, indices, batch)
            assert (stage, 0, True) in hooks._logged
            for replay in range(16):
                indices.copy_((base * 7 + reducer.rank * rows * 29 + replay * 17) % (table_rows + 3) - 1)
                if replay % 2 and reducer.rank == replay % reducer.ranks:
                    indices.fill_(1 << 32)
                valid = (indices >= 0) & (indices < table_rows)
                reference = torch.where(valid[..., None], table[indices.clamp(0, table_rows - 1)], 0)
                graph.replay()
                reducer.check()
                actual_bits = got.view(torch.int16)
                reference_bits = reference.view(torch.int16)
                if not torch.equal(actual_bits, reference_bits):
                    differences = actual_bits != reference_bits
                    raise AssertionError((
                        reducer.rank, rows, replay, differences.sum().item(),
                        actual_bits[differences][:12].tolist(), reference_bits[differences][:12].tolist(),
                        (got.float() - reference.float()).abs().max().item(),
                    ))
            graph.reset()
    finally:
        hooks._verify_ep_transport.reset(speculative)
        hooks._decode_engram.reset(owner)
        hooks._decode_dp_engram.reset(collective)
    return 64


def run(rank, ranks, rendezvous, output, timing, sglang_hooks, dp_engram, verify_width):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    assert torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx938"
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=ranks, timeout=timedelta(seconds=120),
    )
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_collective import (
        ENGRAM_WORDS, VOCAB_SHARD, TensorParallelReduce,
    )

    group = dist.group.WORLD
    capture_rows = (verify_width, 2 * verify_width) if verify_width else (1, 2)
    reducer = TensorParallelReduce(group, rank, ranks, device, timeout=15.0, max_rows=max(capture_rows))
    reducer.verify_startup(group, dp_engram=dp_engram, capture_rows=capture_rows)
    x = {rows: torch.empty((rows, 5120), dtype=torch.bfloat16, device=device) for rows in (1, 2)}
    expected = {}
    packed = torch.empty((2, ENGRAM_WORDS), dtype=torch.int32, device=device)
    logits = torch.empty((2, VOCAB_SHARD), dtype=torch.bfloat16, device=device)
    slots = torch.arange(2 * ENGRAM_WORDS, device=device, dtype=torch.int32).reshape_as(packed)
    col = torch.arange(2 * VOCAB_SHARD, device=device).reshape_as(logits)

    def update(rows, seed):
        shards, result = inputs(ranks, rows, seed)
        x[rows].copy_(shards[rank])
        expected[rows] = result.to(device)

    # Both specializations warm up before the first graph, and ranks take turns
    # entering the launch late.
    for sample, rows in enumerate((1, 2, 1, 2)):
        update(rows, sample)
        if rank == sample % ranks:
            time.sleep(0.025)
        out = reducer.reduce(x[rows])
        reducer.check()
        assert torch.equal(out, expected[rows]), (rank, sample, rows)

    mixed = torch.cuda.CUDAGraph()
    if sglang_hooks:
        capture_sglang_collectives(reducer, x, packed, logits)
        reducer.check()
    with torch.cuda.graph(mixed):
        if sglang_hooks:
            first, packed_out, second, gathered, last, attn_gathered = capture_sglang_collectives(
                reducer, x, packed, logits,
            )
        else:
            first = reducer.reduce(x[1])
            packed_out = reducer.reduce_packed(packed)
            second = reducer.reduce(x[2])
            gathered = reducer.gather_logits(logits)
            last = reducer.reduce(x[1])
    for replay in range(32):
        for rows in (1, 2):
            update(rows, 200 + replay * 2 + rows)
        words = slots * 913807 - 10000 * replay
        packed.copy_(torch.where((slots + replay) % ranks == rank, words, 0))
        shards = [((col + replay * 13 + peer * 137) % 512 - 256).bfloat16() for peer in range(ranks)]
        logits.copy_(shards[rank])
        if rank == replay % ranks and replay % 4 == 0:
            time.sleep(0.025)
        mixed.replay()
        reducer.check()
        assert torch.equal(first, expected[1]) and torch.equal(second, expected[2])
        assert torch.equal(last, expected[1]), (rank, replay)
        expected_logits = torch.cat(shards, dim=1)
        assert torch.equal(packed_out, words) and torch.equal(gathered, expected_logits), (rank, replay)
        if sglang_hooks:
            assert torch.equal(attn_gathered, expected_logits), (rank, replay)

    report = {
        "rank": rank, "ranks": ranks, "eager_bf16_cases": 4, "mixed_graph_replays": 32,
        "collectives_per_replay": 6 if sglang_hooks else 5, "startup_checked": True,
        "sglang_hooks": sglang_hooks,
    }
    if dp_engram:
        report["dp_engram_graph_replays"] = verify_dp_engram(reducer, verify_width=verify_width)
    if timing:
        native_group = dist.new_group(backend="nccl", timeout=timedelta(seconds=120))
        times = {}
        for rows in (1, 2):
            source = x[rows]
            dest = torch.empty_like(source)
            dist.barrier(group=group)
            native_graph = torch.cuda.CUDAGraph()
            dest.copy_(source)
            dist.all_reduce(dest, group=native_group)
            with torch.cuda.graph(native_graph):
                for _ in range(12):
                    dest.copy_(source)
                    dist.all_reduce(dest, group=native_group)
            mono_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(mono_graph):
                for _ in range(12):
                    mono_out = reducer.reduce(source)
            dist.barrier(group=group)
            native_us = graph_time(native_graph)
            dist.barrier(group=group)
            mono_us = graph_time(mono_graph)
            reducer.check()
            assert torch.equal(mono_out, expected[rows])
            times[str(rows)] = {
                "rccl_with_input_copy_us": native_us, "flydsl_us": mono_us,
                "rccl_max_abs": (dest.float() - expected[rows].float()).abs().max().item(),
            }
            native_graph.reset()
            mono_graph.reset()
        report["graph"] = times
        dist.barrier(group=group)
        dist.destroy_process_group(native_group)

    # The bounded wait must fail without an HCU exception. A late caller
    # observes the same poisoned tile even though it never published data.
    broken = TensorParallelReduce(group, rank, ranks, device, timeout=0.25)
    for turn in (0, 1):
        if turn or rank:
            invalid = broken.reduce(x[1])
            try:
                broken.check()
            except RuntimeError as error:
                assert "peer wait failed" in str(error)
            else:
                raise AssertionError((rank, turn, "a missing rank was not reported"))
            assert torch.isnan(invalid).all().item()
        dist.barrier(group=group)
    report["missing_rank_reported"] = True
    if output:
        Path(output, f"rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--sglang-hooks", action="store_true")
    parser.add_argument("--dp-engram", action="store_true")
    parser.add_argument("--verify-width", type=int, choices=(5, 6), default=0)
    args = parser.parse_args()
    if args.verify_width and not args.dp_engram:
        parser.error("--verify-width requires --dp-engram")
    assert torch.cuda.device_count() == args.ranks, "Expose only the idle cards assigned to this test"
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    if args.sglang_hooks or args.dp_engram:
        os.environ["SGLANG_AMD_DSV41_FLYDSL_0518"] = "1"
        os.environ["SGLANG_AMD_DSV41_FLYDSL_TP_REDUCE"] = str(int(args.sglang_hooks))
        os.environ["SGLANG_AMD_DSV41_FLYDSL_DP_ENGRAM"] = str(int(args.dp_engram))
    with tempfile.TemporaryDirectory(prefix="dsv41-tp-") as directory:
        address = (Path(directory) / "rendezvous").as_uri()
        multiprocessing.spawn(
            run, args=(args.ranks, address, args.output, args.timing, args.sglang_hooks, args.dp_engram, args.verify_width),
            nprocs=args.ranks,
        )


if __name__ == "__main__":
    main()
