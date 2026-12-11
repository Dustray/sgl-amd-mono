# SPDX-License-Identifier: Apache-2.0
"""Single-node dispatch and combine for small gfx938 W4A8 EP batches."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.peer import PeerBuffer

from .flydsl_collective import CLOCK_HZ, HIDDEN, PEER_CACHE, _peer_read, _peer_write, _wait_peers
from .flydsl_front import _pack_int8
from .flydsl_layer_sync import ATTENTION_BACK_FAILURE, K1_FAILURE, ROUTED_FFN_FAILURE
from .flydsl_output import _unpack_bf16_pair

EXPERTS = 48
TOPK = 6
MAX_ROWS = 12
THREADS = 128
WAVE = 64
HEADER = 16
TOKEN_WORDS = HIDDEN // 4
RESULT_WORDS = HIDDEN // 2
PACKET_WORDS = HEADER + TOKEN_WORDS
RESULTS = HEADER + MAX_ROWS * PACKET_WORDS
DISPATCH_AMAX_MIN = 1e-6


@flyc.jit
def _buffer(addresses, peer, ranks):
    bases = fx.recast_iter(fx.Int64, fx.get_iter(addresses))
    return bo.create_buffer_resource_from_addr(
        fx.ptr_load(bases + peer), num_records_bytes=(RESULTS + ranks * MAX_ROWS * TOPK * RESULT_WORDS) * 4,
    )


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _publish_tokens(
    x: fx.Tensor, ids: fx.Tensor, addresses: fx.Tensor,
    rank: Constexpr[int], ranks: Constexpr[int], id_bits: Constexpr[int], topk: Constexpr[int],
):
    maxima = fx.SharedAllocator().allocate(fx.Array[fx.Float32, THREADS // WAVE]).peek().ptr
    publish_token(x, ids, addresses, rank, ranks, id_bits, topk, fx.block_idx.x, THREADS, maxima)


@flyc.jit
def publish_token(x, ids, addresses, rank, ranks, id_bits, topk, token, threads, maxima):
    tid = fx.thread_idx.x
    local = _buffer(addresses, rank, ranks)
    if _peer_read(local, 0) == 0:
        base = HEADER + token * PACKET_WORDS
        if tid < topk:
            offset = token * topk + tid
            if const_expr(id_bits == 64):
                route = fx.Int32(fx.ptr_load(fx.recast_iter(fx.Int64, fx.get_iter(ids)) + offset))
            else:
                route = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(ids)) + offset)
            _peer_write(local, base + 1 + tid, route)

        source = fx.get_iter(x) + token * HIDDEN
        maximum = fx.Float32(DISPATCH_AMAX_MIN)
        for column in range(tid, HIDDEN, threads):
            maximum = maximum.maximumf(fmath.absf(fx.Float32(fx.ptr_load(source + column))))
        for step in (32, 16, 8, 4, 2, 1):
            maximum = maximum.maximumf(maximum.shuffle_xor(step, WAVE))
        if tid % WAVE == 0:
            fx.ptr_store(maximum, maxima + tid // WAVE)
        gpu.barrier()
        for wave in range_constexpr(threads // WAVE):
            maximum = maximum.maximumf(fx.ptr_load(maxima + wave))
        if tid == 0:
            scale = maximum * fx.Float32(1.0 / 127.0)
            _peer_write(local, base, fx.Int32(arith.bitcast(T.i32, as_ir_value(scale))))
        inv = fx.Float32(127.0) / maximum
        for column in range(tid, TOKEN_WORDS, threads):
            _peer_write(local, base + HEADER + column, _pack_int8(source, column, inv))
        rocdl.s_waitcnt(0)


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _exchange(
    addresses: fx.Tensor, deadline: fx.Int64, rank: Constexpr[int], ranks: Constexpr[int], phase: Constexpr[int],
):
    exchange(addresses, deadline, rank, ranks, phase)


@flyc.jit
def exchange(addresses, deadline, rank, ranks, phase):
    # The two exchanges alternate on one stream. Before overwriting a phase's
    # payload, every rank has entered the other phase and finished reading it.
    if fx.thread_idx.x == 0:
        peers = [_buffer(addresses, peer, ranks) for peer in range_constexpr(ranks)]
        local = peers[rank]
        if _peer_read(local, 0) == 0:
            epoch = _peer_read(local, phase) + 1
            _peer_write(local, phase, epoch)
            rocdl.s_waitcnt(0)
            if _wait_peers(peers, phase, 0, epoch, ranks, deadline):
                _peer_write(local, 0, fx.Int32(phase))
                rocdl.s_waitcnt(0)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _receive_tokens(
    addresses: fx.Tensor, packed: fx.Tensor, scales: fx.Tensor, counts: fx.Tensor, placement: fx.Tensor,
    rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int], experts: Constexpr[int], topk: Constexpr[int],
):
    capacity = ranks * rows
    layout = fx.SharedAllocator()
    tokens = layout.allocate(fx.Array[fx.Int32, capacity]).peek().ptr
    wave_counts = layout.allocate(fx.Array[fx.Int32, 2]).peek().ptr
    receive_expert_tokens(
        addresses, packed, scales, counts, placement, rank, ranks, rows, experts, topk,
        fx.block_idx.x, THREADS, tokens, wave_counts,
    )


@flyc.jit
def receive_expert_tokens(addresses, packed, scales, counts, placement, rank, ranks,
                          rows, experts, topk, expert, threads, tokens, wave_counts):
    tid = fx.thread_idx.x
    capacity = ranks * rows
    local = _buffer(addresses, rank, ranks)
    target = bo.create_buffer_resource(packed, num_records_bytes=experts * capacity * HIDDEN)
    wave, lane = tid // WAVE, tid % WAVE
    # Verify can contribute 96 tokens to a single expert. Use both waves
    # and keep the compacted rows in source-rank and token order.
    slots_per_wave = capacity if rows <= 2 else (capacity + 1) // 2
    token = wave * slots_per_wave + lane
    slot_mask = fx.Int32(0)
    if wave < 2 and lane < slots_per_wave and token < capacity and _peer_read(local, 0) == 0:
        source = _buffer(addresses, token // rows, ranks)
        route = HEADER + (token % rows) * PACKET_WORDS + 1
        for slot in range_constexpr(topk):
            match = _peer_read(source, route + slot) == rank * experts + expert
            slot_mask = slot_mask | (fx.Int32(match) << slot)
    selected = slot_mask != 0
    active = fx.Int64(rocdl.ballot(T.i64, as_ir_value(selected)))
    wave_count = fx.Int32(fmath.ctpop(active))
    offset = fx.Int32(0)
    if const_expr(rows > 2):
        if wave < 2 and lane == 0:
            fx.ptr_store(wave_count, wave_counts + wave)
        gpu.barrier()
        first_wave = fx.ptr_load(wave_counts)
        count = first_wave + fx.ptr_load(wave_counts + 1)
        offset = (wave == 0).select(fx.Int32(0), first_wave)
    else:
        if tid == 0:
            fx.ptr_store(wave_count, wave_counts)
    if selected:
        row = offset + fx.Int32(fmath.ctpop(active & ((fx.Int64(1) << fx.Int64(lane)) - 1)))
        fx.ptr_store(token, tokens + row)
        for slot in range_constexpr(topk):
            if (slot_mask & (1 << slot)) != 0:
                placement[token * topk + slot] = expert * capacity + row
    gpu.barrier()
    if const_expr(rows <= 2):
        count = fx.ptr_load(wave_counts)
    if tid == 0:
        counts[expert] = count
    for row in range(count):
        token = fx.ptr_load(tokens + row)
        source = _buffer(addresses, token // rows, ranks)
        base = HEADER + (token % rows) * PACKET_WORDS
        dest = expert * capacity + row
        if tid == 0:
            scales[dest] = fx.Float32(arith.bitcast(T.f32, as_ir_value(_peer_read(source, base))))
        for chunk in range(tid, TOKEN_WORDS // 4, threads):
            column = chunk * 4
            payload = bo.buffer_load(source, base + HEADER + column, vec_width=4, dtype=T.i32, cache_modifier=PEER_CACHE)
            bo.buffer_store(payload, target, dest * TOKEN_WORDS + column)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _publish_results(
    addresses: fx.Tensor, projected: fx.Tensor, placement: fx.Tensor,
    rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int], routes_per_block: Constexpr[int],
    experts: Constexpr[int], topk: Constexpr[int],
):
    publish_routes(
        addresses, projected, placement, rank, ranks, rows, routes_per_block, experts, topk,
        fx.block_idx.x, THREADS,
    )


@flyc.jit
def publish_routes(addresses, projected, placement, rank, ranks, rows, routes_per_block,
                   experts, topk, tile, threads):
    threads_per_route = threads // routes_per_block
    tid = fx.thread_idx.x
    route = tile * routes_per_block + tid // threads_per_route
    token = route // topk
    source = _buffer(addresses, token // rows, ranks)
    local = _buffer(addresses, rank, ranks)
    expert = _peer_read(source, HEADER + (token % rows) * PACKET_WORDS + 1 + route % topk)
    if _peer_read(local, 0) == 0 and expert >= rank * experts and expert < (rank + 1) * experts:
        row = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(placement)) + route)
        result = bo.create_buffer_resource(projected, num_records_bytes=experts * ranks * rows * HIDDEN * 2)
        for chunk in range(tid % threads_per_route, RESULT_WORDS // 4, threads_per_route):
            column = chunk * 4
            value = bo.buffer_load(result, row * RESULT_WORDS + column, vec_width=4, dtype=T.i32)
            bo.buffer_store(value, local, RESULTS + route * RESULT_WORDS + column, cache_modifier=PEER_CACHE)
        rocdl.s_waitcnt(0)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _receive_results(
    addresses: fx.Tensor, weights: fx.Tensor, out: fx.Tensor,
    rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int], experts: Constexpr[int], topk: Constexpr[int],
):
    receive_result_tile(
        addresses, weights, out, rank, ranks, rows, experts, topk,
        fx.block_idx.y, fx.block_idx.x * THREADS + fx.thread_idx.x,
    )


@flyc.jit
def receive_result_tile(addresses, weights, out, rank, ranks, rows, experts, topk, row, column):
    local = _buffer(addresses, rank, ranks)
    lo = fx.Float32(0.0)
    hi = fx.Float32(0.0)
    if _peer_read(local, 0) == 0:
        for slot in range_constexpr(topk):
            expert = _peer_read(local, HEADER + row * PACKET_WORDS + 1 + slot)
            if expert >= 0 and expert < ranks * experts:
                source = _buffer(addresses, expert // experts, ranks)
                route = (rank * rows + row) * topk + slot
                first, second = _unpack_bf16_pair(_peer_read(source, RESULTS + route * RESULT_WORDS + column))
                weight = fx.Float32(weights[row * topk + slot])
                lo = fmath.fma(first, weight, lo)
                hi = fmath.fma(second, weight, hi)
    else:
        lo = fx.Float32(float("nan"))
        hi = fx.Float32(float("nan"))
    dest = row * HIDDEN + column * 2
    out[dest] = fx.BFloat16(lo)
    out[dest + 1] = fx.BFloat16(hi)


@flyc.jit
def _launch_dispatch(
    x: fx.Tensor, ids: fx.Tensor, addresses: fx.Tensor, deadline: fx.Int64,
    packed: fx.Tensor, scales: fx.Tensor, counts: fx.Tensor, placement: fx.Tensor,
    rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int], id_bits: Constexpr[int],
    experts: Constexpr[int], topk: Constexpr[int], stream: fx.Stream,
):
    _publish_tokens(x, ids, addresses, rank, ranks, id_bits, topk).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream)
    _exchange(addresses, deadline, rank, ranks, 1).launch(grid=(1, 1, 1), block=(WAVE, 1, 1), stream=stream)
    _receive_tokens(addresses, packed, scales, counts, placement, rank, ranks, rows, experts, topk).launch(
        grid=(experts, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


@flyc.jit
def _launch_combine(
    projected: fx.Tensor, weights: fx.Tensor, placement: fx.Tensor, addresses: fx.Tensor, deadline: fx.Int64,
    out: fx.Tensor, rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int],
    experts: Constexpr[int], topk: Constexpr[int], stream: fx.Stream,
):
    routes_per_block = 2 if rows > 2 else 1
    _publish_results(addresses, projected, placement, rank, ranks, rows, routes_per_block, experts, topk).launch(
        grid=(ranks * rows * topk // routes_per_block, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )
    _exchange(addresses, deadline, rank, ranks, 2).launch(grid=(1, 1, 1), block=(WAVE, 1, 1), stream=stream)
    _receive_results(addresses, weights, out, rank, ranks, rows, experts, topk).launch(
        grid=(RESULT_WORDS // THREADS, rows, 1), block=(THREADS, 1, 1), stream=stream,
    )


class ExpertParallelTransport:
    """HIP IPC transport with alternating phases on one ordered stream per rank."""

    def __init__(self, group, rank, ranks, device, *, verify_width=0, timeout=15.0, experts=EXPERTS, topk=TOPK):
        if ranks not in (2, 4, 8):
            raise ValueError("gfx938 expert transport requires two, four or eight local ranks")
        self.device = device
        self.rank = rank
        self.ranks = ranks
        if verify_width not in (0, 5, 6):
            raise ValueError("gfx938 EP transport supports ordinary decode and DSPARK verify widths 5 and 6")
        if (experts, topk) not in ((EXPERTS, TOPK), (16, 3)):
            raise ValueError("Unsupported gfx938 expert geometry")
        self.experts = experts
        self.topk = topk
        self.verify_width = verify_width
        self.capture_rows = (verify_width, 2 * verify_width) if verify_width else (1, 2)
        self.deadline = int(CLOCK_HZ * timeout)
        self.k1_front = None
        self.k2_attention = None
        self.routed_ffn = None
        nbytes = (RESULTS + ranks * MAX_ROWS * TOPK * RESULT_WORDS) * 4
        with torch.cuda.device(device):
            self.peer = PeerBuffer(nbytes, group, rank, ranks, device)
            self.status = self.peer.bytes.view(torch.int32)[:1]
            torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def dispatch(self, x, ids):
        rows = x.shape[0]
        if rows not in self.capture_rows:
            raise ValueError(f"gfx938 expert dispatch expected rows in {self.capture_rows}, got {rows}")
        capacity = self.ranks * rows
        packed = torch.empty((self.experts, capacity, HIDDEN), dtype=torch.int8, device=self.device)
        scales = torch.empty((self.experts, capacity, 1), dtype=torch.float32, device=self.device)
        counts = torch.empty((self.experts,), dtype=torch.int32, device=self.device)
        placement = torch.empty((capacity * self.topk,), dtype=torch.int32, device=self.device)
        _launch_dispatch(
            x.view(-1), ids.view(-1), self.peer.addresses, self.deadline,
            packed.view(torch.int32).view(-1), scales.view(-1), counts, placement,
            self.rank, self.ranks, rows, ids.element_size() * 8, self.experts, self.topk,
            torch.cuda.current_stream(self.device),
        )
        return packed, scales, counts, placement

    def combine(self, projected, weights, placement):
        rows = weights.shape[0]
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        _launch_combine(
            projected.view(torch.int32).view(-1), weights.view(-1), placement,
            self.peer.addresses, self.deadline, out.view(-1), self.rank, self.ranks, rows,
            self.experts, self.topk, torch.cuda.current_stream(self.device),
        )
        return out

    def check(self):
        failed = self.status.item()
        if failed == K1_FAILURE and self.k1_front is not None:
            self.k1_front.check()
        if failed == ATTENTION_BACK_FAILURE and self.k2_attention is not None:
            self.k2_attention.check()
        if failed == ROUTED_FFN_FAILURE and self.routed_ffn is not None:
            self.routed_ffn.check()
        if failed:
            raise RuntimeError(f"DeepSeek gfx938 EP rank {self.rank} peer wait failed in phase {failed}")

    def verify_startup(self, group):
        destination = (self.rank + 1) % self.ranks
        source = (self.rank - 1) % self.ranks
        matches = True
        for rows in self.capture_rows:
            x = torch.full((rows, HIDDEN), self.rank + 1, dtype=torch.bfloat16, device=self.device)
            ids = torch.full((rows, self.topk), -1, dtype=torch.int64, device=self.device)
            ids[:, 0] = destination * self.experts + 3
            weights = torch.zeros_like(ids, dtype=torch.float32)
            weights[:, 0] = 1.0
            packed, scales, counts, placement = self.dispatch(x, ids)
            projected = torch.full(packed.shape, self.rank + 1, dtype=torch.bfloat16, device=self.device)
            out = self.combine(projected, weights, placement)
            expected_counts = torch.zeros_like(counts)
            expected_counts[3] = rows
            matches &= torch.equal(counts, expected_counts)
            matches &= torch.eq(packed[3, :rows], 127).all().item()
            expected_scale = torch.full_like(scales[3, :rows], source + 1).mul_(1.0 / 127.0)
            matches &= torch.equal(scales[3, :rows], expected_scale)
            matches &= torch.eq(out, destination + 1).all().item()
        status = torch.tensor([int(matches)], dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
        self.check()
        if not status.item():
            raise RuntimeError("DeepSeek gfx938 EP transport disagreed with its startup reference")
