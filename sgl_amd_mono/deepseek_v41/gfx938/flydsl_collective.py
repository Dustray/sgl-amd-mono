# SPDX-License-Identifier: Apache-2.0
"""Small decode collectives on gfx938 with HIP IPC and FlyDSL."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl._mlir.dialects import llvm
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import buffer_ops as bo
from flydsl.expr.typing import T

from sgl_amd_mono.common.peer import PeerBuffer

from .flydsl_output import _unpack_bf16_pair

HIDDEN = 5120
ENGRAM_HEADS = 24
ENGRAM_DIM = 256
ENGRAM_WORDS = ENGRAM_HEADS * ENGRAM_DIM // 2
VOCAB_SHARD = 129280 // 8
THREADS = 128
TILES = (VOCAB_SHARD // 2 + THREADS - 1) // THREADS
MAX_ROWS = 2
ERROR_WORDS = ((TILES + 15) // 16) * 16
TILE_HEADER = 16
# The gfx9 raw buffer policy uses GLC and SLC for the uncached IPC mappings.
PEER_CACHE = 3
CLOCK_HZ = 100_000_000
BF16_SUM = 0
PACKED_SUM = 1
ALL_GATHER = 2
PACKED_SCATTER = 3


@flyc.jit
def _peer_read(view, offset):
    return fx.Int32(bo.buffer_load(view, offset, vec_width=1, dtype=T.i32, cache_modifier=PEER_CACHE))


@flyc.jit
def _peer_write(view, offset, value):
    bo.buffer_store(value, view, offset, cache_modifier=PEER_CACHE)


@flyc.jit
def _poll_state(views, flag_offset, error_offset, expected, ranks):
    pending = fx.Boolean(False)
    failed = fx.Boolean(False)
    for rank in range_constexpr(ranks):
        pending = pending | (_peer_read(views[rank], flag_offset) != expected)
        failed = failed | (_peer_read(views[rank], error_offset) != 0)
    return pending, failed


@flyc.jit
def _wait_peers(views, flag_offset, error_offset, expected, ranks, deadline):
    pending, failed = _poll_state(views, flag_offset, error_offset, expected, ranks)
    if pending & ~failed:
        start = fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))
        polls = fx.Int32(0)
        while pending & ~failed:
            rocdl.s_sleep(2)
            pending, failed = _poll_state(views, flag_offset, error_offset, expected, ranks)
            polls = polls + 1
            if (polls & 63) == 0:
                now = fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))
                failed = failed | (now - start > deadline)
    return failed


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _reduce_tp(
    x: fx.Tensor, out: fx.Tensor, addresses: fx.Tensor, deadline: fx.Int64,
    rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int],
    words: Constexpr[int], mode: Constexpr[int], max_rows: Constexpr[int],
):
    tile = fx.block_idx.x
    tid = fx.thread_idx.x
    tile_words = TILE_HEADER + max_rows * ranks * THREADS
    buffer_words = ERROR_WORDS + TILES * tile_words
    tag = ERROR_WORDS + tile * tile_words
    ready, consumed = tag, tag + 1
    table = fx.recast_iter(fx.Int64, fx.get_iter(addresses))
    views = [
        bo.create_buffer_resource_from_addr(fx.ptr_load(table + peer), num_records_bytes=buffer_words * 4)
        for peer in range_constexpr(ranks)
    ]
    local = views[rank]
    controls = fx.SharedAllocator().allocate(fx.Array[fx.Int32, 2]).peek().ptr
    if tid == 0:
        previous = _peer_read(local, ready)
        failed = _wait_peers(views, consumed, tile, previous, ranks, deadline)
        fx.ptr_store(previous + 1, controls)
        fx.ptr_store(fx.Int32(failed), controls + 1)
        if failed:
            _peer_write(local, tile, fx.Int32(1))
    gpu.barrier()
    can_publish = fx.ptr_load(controls + 1) == 0
    column = tile * THREADS + tid
    if can_publish:
        source = fx.recast_iter(fx.Int32, fx.get_iter(x))
        if column < words:
            input_rows = rows * ranks if mode == PACKED_SCATTER else rows
            for row in range_constexpr(input_rows):
                word = fx.ptr_load(source + row * words + column)
                _peer_write(local, tag + TILE_HEADER + row * THREADS + tid, word)
        rocdl.s_waitcnt(0)
        gpu.barrier()
        if tid == 0:
            epoch = fx.ptr_load(controls)
            _peer_write(local, ready, epoch)
            rocdl.s_waitcnt(0)
            failed = _wait_peers(views, ready, tile, epoch, ranks, deadline)
            fx.ptr_store(fx.Int32(failed), controls + 1)
            if failed:
                _peer_write(local, tile, fx.Int32(2))
        gpu.barrier()
    if fx.ptr_load(controls + 1) == 0:
        if column < words:
            for row in range_constexpr(rows):
                src = tag + TILE_HEADER + row * THREADS + tid
                dst = row * words + column
                if const_expr(mode == BF16_SUM):
                    first, second = _unpack_bf16_pair(_peer_read(views[0], src))
                    for peer in range_constexpr(1, ranks):
                        lo, hi = _unpack_bf16_pair(_peer_read(views[peer], src))
                        first = first + lo
                        second = second + hi
                    out[dst * 2] = fx.BFloat16(first)
                    out[dst * 2 + 1] = fx.BFloat16(second)
                elif const_expr(mode == PACKED_SUM or mode == PACKED_SCATTER):
                    if const_expr(mode == PACKED_SCATTER):
                        src = src + rank * rows * THREADS
                    bits = fx.Int32(0)
                    for peer in range_constexpr(ranks):
                        bits = bits + _peer_read(views[peer], src)
                    fx.ptr_store(bits, fx.recast_iter(fx.Int32, fx.get_iter(out)) + dst)
                else:
                    dst = row * ranks * words + column
                    target = fx.recast_iter(fx.Int32, fx.get_iter(out)) + dst
                    for peer in range_constexpr(ranks):
                        fx.ptr_store(_peer_read(views[peer], src), target + peer * words)
        # The writer may recycle its payload once our reads of it drain.
        rocdl.s_waitcnt(0)
        gpu.barrier()
        if tid == 0:
            _peer_write(local, consumed, fx.ptr_load(controls))
    else:
        if column < words:
            for row in range_constexpr(rows):
                dst = row * words + column
                if const_expr(mode == BF16_SUM):
                    out[dst * 2] = fx.BFloat16(float("nan"))
                    out[dst * 2 + 1] = fx.BFloat16(float("nan"))
                else:
                    target = fx.recast_iter(fx.Int32, fx.get_iter(out))
                    if const_expr(mode != ALL_GATHER):
                        fx.ptr_store(fx.Int32(0x7FC07FC0), target + dst)
                    else:
                        dst = row * ranks * words + column
                        for peer in range_constexpr(ranks):
                            fx.ptr_store(fx.Int32(0x7FC07FC0), target + dst + peer * words)


@flyc.jit
def _launch(
    x: fx.Tensor, out: fx.Tensor, addresses: fx.Tensor, deadline: fx.Int64,
    rank: Constexpr[int], ranks: Constexpr[int], rows: Constexpr[int],
    words: Constexpr[int], mode: Constexpr[int], max_rows: Constexpr[int], stream: fx.Stream,
):
    _reduce_tp(x, out, addresses, deadline, rank, ranks, rows, words, mode, max_rows).launch(
        grid=((words + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


class TensorParallelReduce:
    """Peer collectives on an ordered execution stream per rank."""

    def __init__(self, group, rank, ranks, device, *, timeout=5.0, max_rows=MAX_ROWS):
        if ranks not in (2, 4, 8):
            raise ValueError("The gfx938 peer reduction requires two, four or eight ranks")
        self.device = device
        self.rank = rank
        self.ranks = ranks
        self.max_rows = max_rows
        self.deadline = int(timeout * CLOCK_HZ)
        with torch.cuda.device(device):
            buffer_words = ERROR_WORDS + TILES * (TILE_HEADER + self.max_rows * ranks * THREADS)
            self.peer = PeerBuffer(buffer_words * 4, group, rank, ranks, device)
            self.errors = self.peer.bytes.view(torch.int32)[:TILES]
            torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def reduce(self, x):
        out = torch.empty_like(x)
        self._submit(x.view(torch.int32), out, BF16_SUM)
        return out

    def reduce_packed(self, x):
        out = torch.empty_like(x)
        self._submit(x, out, PACKED_SUM)
        return out

    def gather_logits(self, x):
        out = torch.empty((x.shape[0], x.shape[1] * self.ranks), dtype=x.dtype, device=x.device)
        self._submit(x.view(torch.int32), out.view(torch.int32), ALL_GATHER)
        return out

    def gather_engram_ids(self, indices):
        rows = indices.shape[0]
        out = torch.empty((self.ranks * rows, ENGRAM_HEADS), dtype=indices.dtype, device=indices.device)
        self._submit(indices.view(torch.int32).view(1, -1), out.view(torch.int32), ALL_GATHER)
        return out

    def scatter_engram_rows(self, values):
        rows = values.shape[0] // self.ranks
        out = torch.empty((rows, ENGRAM_HEADS, ENGRAM_DIM), dtype=values.dtype, device=values.device)
        self._submit(values.view(torch.int32).flatten(1), out.view(torch.int32), PACKED_SCATTER)
        return out

    def _submit(self, source, dest, mode):
        rows = source.shape[0] // self.ranks if mode == PACKED_SCATTER else source.shape[0]
        if not 0 < rows <= self.max_rows or not 0 < source.shape[1] <= TILES * THREADS:
            raise ValueError("FlyDSL peer collective input exceeds its startup buffer")
        _launch(
            source.view(-1), dest.view(-1), self.peer.addresses, self.deadline,
            self.rank, self.ranks, rows, source.shape[1], mode, self.max_rows, torch.cuda.current_stream(source.device),
        )

    def check(self):
        errors = self.errors.tolist()
        if any(errors):
            raise RuntimeError(f"DeepSeek gfx938 FlyDSL TP rank {self.rank} peer wait failed, tile status {errors}")

    def verify_startup(self, group, *, dp_engram=False, capture_rows=(1, 2)):
        # Initialize the shape-specific kernels before graph capture and check
        # that the exchanged IPC handles refer to the expected rank buffers.
        matches = True
        for rows in capture_rows:
            x = torch.full((rows, HIDDEN), self.rank + 1, dtype=torch.bfloat16, device=self.device)
            expected = torch.full_like(x, self.ranks * (self.ranks + 1) // 2)
            matches &= torch.equal(self.reduce(x), expected)

            word = -2147483648
            packed = torch.full((rows, ENGRAM_WORDS), word if self.rank == 0 else 0, dtype=torch.int32, device=self.device)
            matches &= torch.equal(self.reduce_packed(packed), torch.full_like(packed, word))

            logits = torch.full((rows, VOCAB_SHARD), self.rank + 1, dtype=torch.bfloat16, device=self.device)
            shards = torch.arange(1, self.ranks + 1, dtype=logits.dtype, device=self.device)
            reference = shards.repeat_interleave(VOCAB_SHARD).expand(rows, -1)
            matches &= torch.equal(self.gather_logits(logits), reference)

            if dp_engram:
                ids = torch.arange(self.ranks * rows * ENGRAM_HEADS, device=self.device, dtype=torch.long)
                ids = (ids * 3214797391).view(-1, ENGRAM_HEADS)
                matches &= torch.equal(self.gather_engram_ids(ids.narrow(0, self.rank * rows, rows)), ids)
                packed_rows = torch.arange(self.ranks * rows * ENGRAM_WORDS, device=self.device, dtype=torch.int32)
                owned = torch.where(packed_rows % self.ranks == self.rank, packed_rows, 0)
                owned = owned.view(-1, ENGRAM_HEADS, ENGRAM_DIM // 2).view(torch.bfloat16)
                local = packed_rows.view(-1, ENGRAM_WORDS).narrow(0, self.rank * rows, rows)
                matches &= torch.equal(self.scatter_engram_rows(owned).view(torch.int32).flatten(1), local)

        agreed = torch.tensor([int(matches)], dtype=torch.int32)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        self.check()
        if not agreed.item():
            raise RuntimeError("DeepSeek gfx938 FlyDSL TP warmup disagreed with a rank-ordered reference")
