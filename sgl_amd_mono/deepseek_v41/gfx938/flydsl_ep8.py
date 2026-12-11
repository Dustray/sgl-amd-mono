# SPDX-License-Identifier: Apache-2.0
"""DeepEP low-latency HIPC W4A8 projections for gfx938."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .ep8 import HIDDEN, INTERMEDIATE
from .flydsl_front import _pack_int8, mmac_i8
from .flydsl_layer_sync import ROUTED_FFN_FAILURE, phase_barrier
from .flydsl_seam import THREADS, WAVE

TILE = 16
BLOCK_TILE = TILE * (THREADS // WAVE)
WAVE_COUNT = THREADS // WAVE
GRID_BLOCKS = 320
ACTIVATION_PARTS = 4
WEIGHT_CACHE_HINT = 2


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _project_masked(
    x: fx.Tensor, sx: fx.Tensor, w: fx.Tensor, sw: fx.Tensor, mask: fx.Tensor, out: fx.Tensor,
    experts: Constexpr[int], rows: Constexpr[int], n: Constexpr[int], k: Constexpr[int],
):
    scratch = fx.SharedAllocator().allocate(fx.Array[fx.Int32, THREADS * 4]).peek().ptr
    _masked_projection(x, sx, w, sw, mask, out, scratch, experts, rows, n, k, GRID_BLOCKS)


@flyc.jit
def _active_experts(mask_ptr, experts):
    lane = fx.thread_idx.x % WAVE
    valid = fx.Int32(0)
    if lane < experts:
        valid = fx.Int32(fx.ptr_load(mask_ptr + lane))
    active = fx.Int64(rocdl.ballot(T.i64, as_ir_value(valid > 0)))
    active_count = fx.Int32(fmath.ctpop(active))
    ordinal = fx.Int32(fmath.ctpop(active & ((fx.Int64(1) << fx.Int64(lane)) - 1)))
    return valid, active_count, ordinal


@flyc.jit
def _expert_at(valid, ordinal, task):
    member = (valid > 0) & (ordinal == task)
    return fx.Int32(fmath.cttz(fx.Int64(rocdl.ballot(T.i64, as_ir_value(member)))))


@flyc.jit
def _masked_projection(x, sx, w, sw, mask, out, scratch, experts, rows, n, k, blocks):
    mask_ptr = fx.recast_iter(fx.Int32, fx.get_iter(mask))
    valid, active_count, ordinal = _active_experts(mask_ptr, experts)
    x_rsrc = bo.create_buffer_resource(x, num_records_bytes=experts * rows * k)
    w_rsrc = bo.create_buffer_resource(w, num_records_bytes=experts * n * k // 2)
    # Every wave reads the same mask, so blocks take the split-K barriers together.
    if active_count <= 4:
        _project_tiles(x_rsrc, sx, w_rsrc, sw, mask_ptr, out, valid, active_count, ordinal, scratch, rows, n, k, 2, blocks)
    else:
        _project_tiles(x_rsrc, sx, w_rsrc, sw, mask_ptr, out, valid, active_count, ordinal, scratch, rows, n, k, 1, blocks)


@flyc.jit
def _project_tiles(x_rsrc, sx, w_rsrc, sw, mask_ptr, out, valid, active_count, ordinal, scratch, rows, n, k, split_k, blocks):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    n_lane = lane % TILE
    k_lane = lane // TILE
    wave = tid // WAVE
    columns = BLOCK_TILE // split_k
    waves_per_split = WAVE_COUNT // split_k
    wave_split = wave // waves_per_split
    wave_column = wave % waves_per_split
    tiles_per_split = k // (128 * split_k)
    k_brick_stride = (n // 32) * 256
    staged_k_stride = 512 // split_k
    for task in range(fx.block_idx.x, (n // columns) * active_count, blocks):
        expert = _expert_at(valid, ordinal, task % active_count)
        n_tile = task // active_count * columns
        col = n_tile + wave_column * TILE + n_lane
        # HIPC N32 exchanges the two pairs of column bits above bit zero.
        physical = ((col & 6) << 2) | ((col & 24) >> 2) | (col & 1)
        count = fx.ptr_load(mask_ptr + expert)
        count = (count < rows).select(count, fx.Int32(rows))
        # Each wave stages a contiguous HIPC 32-N, 64-K brick with vector loads.
        # Unsplit CTAs cover two column bricks. Split CTAs stage separate K ranges.
        if const_expr(split_k == 1):
            load_n = wave % 2
            load_k = wave // 2
            brick_in_lds = (wave // 2) * 256
        else:
            load_n = 0
            load_k = 2 * tiles_per_split * wave_split + wave % 2
            brick_in_lds = wave_split * 512
        weight_base = (
            expert * (n * k // 8) + (n_tile // 32 + load_n) * 256
            + load_k * k_brick_stride + lane * 4
        )
        weight_in_lds = brick_in_lds + physical * 2 + k_lane // 2 * 64 + k_lane % 2
        weight_scale = fx.Float32(sw[expert * n + col])
        for first in range(0, count, TILE):
            row = first + n_lane
            row = (row < count).select(row, count - 1)
            a = (expert * rows + row) * (k // 4) + 2 * k_lane
            acc = fx.Vector.filled(4, 0, fx.Int32)
            for tile in range(tiles_per_split):
                packed = fx.Vector(bo.buffer_load(
                    w_rsrc, weight_base + 2 * tile * k_brick_stride,
                    vec_width=4, dtype=T.i32, cache_modifier=WEIGHT_CACHE_HINT,
                ))
                fx.ptr_store(packed, scratch + tid * 4)
                gpu.barrier()
                for step in range_constexpr(4):
                    chunk = 4 * (wave_split * tiles_per_split + tile) + step
                    word = fx.Int32(fx.ptr_load(scratch + weight_in_lds + step // 2 * staged_k_stride + step % 2 * 128))
                    high = fx.Int32(-252645136)
                    b = fx.Vector.from_elements([word & high, (word << 4) & high], fx.Int32).bitcast(fx.Int64)[0]
                    a_word = fx.Vector(bo.buffer_load(x_rsrc, a + chunk * 8, vec_width=2, dtype=T.i32)).bitcast(fx.Int64)[0]
                    acc = mmac_i8(b, a_word, acc)
                gpu.barrier()
            if const_expr(split_k > 1):
                # All weight reads are complete before reusing LDS for the integer partials.
                for elem in range_constexpr(4):
                    fx.ptr_store(acc[elem], scratch + tid * 4 + elem)
                gpu.barrier()
            if wave_split == 0:
                for elem in range_constexpr(4):
                    row = first + k_lane + 4 * elem
                    if row < count:
                        value = fx.Int32(acc[elem])
                        for part in range_constexpr(1, split_k):
                            value = value + fx.ptr_load(scratch + ((part * waves_per_split * WAVE + tid) * 4 + elem))
                        index = expert * rows + row
                        out[index * n + col] = fx.BFloat16(fx.Float32(value) * fx.Float32(sx[index]) * weight_scale)
            if const_expr(split_k > 1):
                gpu.barrier()


@flyc.jit
def _launch(
    x: fx.Tensor, sx: fx.Tensor, w: fx.Tensor, sw: fx.Tensor, mask: fx.Tensor, out: fx.Tensor,
    experts: Constexpr[int], rows: Constexpr[int], n: Constexpr[int], k: Constexpr[int],
    stream: fx.Stream,
):
    _project_masked(x, sx, w, sw, mask, out, experts, rows, n, k).launch(
        grid=(GRID_BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


def project(x, sx, w, sw, mask):
    experts, rows, k = x.shape
    n = sw.shape[1]
    out = torch.empty((experts, rows, n), device=x.device, dtype=torch.bfloat16)
    _launch(
        x.view(torch.int64).view(-1), sx.view(-1), w.view(torch.int32).view(-1), sw.view(-1), mask, out.view(-1),
        experts, rows, n, k, torch.cuda.current_stream(x.device),
    )
    return out


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _activate(gate_up: fx.Tensor, mask: fx.Tensor, act: fx.Tensor, scales: fx.Tensor, rows: Constexpr[int]):
    lds = fx.SharedAllocator()
    values = lds.allocate(fx.Array[fx.BFloat16, INTERMEDIATE]).peek().ptr
    maxima = lds.allocate(fx.Array[fx.Float32, THREADS // WAVE]).peek().ptr
    mask_ptr = fx.recast_iter(fx.Int32, fx.get_iter(mask))
    _activate_rows(gate_up, mask_ptr, act, scales, rows, fx.block_idx.x, fx.block_idx.y, values, maxima)


@flyc.jit
def _activate_rows(gate_up, mask_ptr, act, scales, rows, expert, first, values, maxima):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    count = fx.ptr_load(mask_ptr + expert)
    count = (count < rows).select(count, fx.Int32(rows))
    for row in range(first, count, ACTIVATION_PARTS):
        index = expert * rows + row
        base = index * 2 * INTERMEDIATE
        amax = fx.Float32(1e-10)
        for tile in range(INTERMEDIATE // THREADS):
            i = tile * THREADS + tid
            gate = fx.Float32(gate_up[base + i])
            up = fx.Float32(gate_up[base + INTERMEDIATE + i])
            hi = as_ir_value(fx.Float32(10.0))
            gate = fx.Float32(arith.minimumf(as_ir_value(gate), hi))
            up = fx.Float32(arith.minimumf(as_ir_value(up.maximumf(fx.Float32(-10.0))), hi))
            silu = fx.BFloat16(gate * (fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-gate))))
            value = fx.BFloat16(fx.Float32(silu) * up)
            fx.ptr_store(value, values + i)
            amax = amax.maximumf(fmath.absf(fx.Float32(value)))
        for step in (32, 16, 8, 4, 2, 1):
            amax = amax.maximumf(amax.shuffle_xor(step, WAVE))
        if lane == 0:
            fx.ptr_store(amax, maxima + tid // WAVE)
        gpu.barrier()
        for i in range_constexpr(THREADS // WAVE):
            amax = amax.maximumf(fx.ptr_load(maxima + i))
        if tid == 0:
            scales[index] = amax / fx.Float32(127.0)
        inv = fx.Float32(127.0) / amax
        words = INTERMEDIATE // 4
        for i in range(tid, words, THREADS):
            act[index * words + i] = _pack_int8(values, i, inv)
        gpu.barrier()


@flyc.jit
def _launch_activate(
    gate_up: fx.Tensor, mask: fx.Tensor, act: fx.Tensor, scales: fx.Tensor,
    experts: Constexpr[int], rows: Constexpr[int], stream: fx.Stream,
):
    _activate(gate_up, mask, act, scales, rows).launch(
        grid=(experts, ACTIVATION_PARTS, 1), block=(THREADS, 1, 1), stream=stream,
    )


def activate(gate_up, mask):
    experts, rows, _ = gate_up.shape
    act = torch.empty((experts, rows, INTERMEDIATE), dtype=torch.int8, device=gate_up.device)
    scales = torch.empty((experts, rows, 1), dtype=torch.float32, device=gate_up.device)
    _launch_activate(
        gate_up.view(-1), mask, act.view(torch.int32).view(-1), scales.view(-1),
        experts, rows, torch.cuda.current_stream(gate_up.device),
    )
    return act, scales


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _routed_ffn(
    x: fx.Tensor, sx: fx.Tensor, w13: fx.Tensor, s13: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor,
    mask: fx.Tensor, gate_up: fx.Tensor, act: fx.Tensor, act_scale: fx.Tensor, out: fx.Tensor,
    state: fx.Tensor, peer_failure: fx.Tensor, deadline: fx.Int64, experts: Constexpr[int], rows: Constexpr[int],
    blocks: Constexpr[int],
):
    lds = fx.SharedAllocator()
    tiles = lds.allocate(fx.Array[fx.Int32, THREADS * 4]).peek().ptr
    status = lds.allocate(fx.Array[fx.Int32, 1]).peek().ptr
    values = lds.allocate(fx.Array[fx.BFloat16, INTERMEDIATE]).peek().ptr
    maxima = lds.allocate(fx.Array[fx.Float32, WAVE_COUNT]).peek().ptr
    _masked_projection(x, sx, w13, s13, mask, gate_up, tiles, experts, rows, 2 * INTERMEDIATE, HIDDEN, blocks)
    ready = phase_barrier(state, status, 0, blocks, deadline, peer_failure, ROUTED_FFN_FAILURE)

    if ready:
        activate_experts(gate_up, mask, act, act_scale, experts, rows, blocks, values, maxima)
    ready = phase_barrier(state, status, 1, blocks, deadline, peer_failure, ROUTED_FFN_FAILURE)

    if ready:
        _masked_projection(
            act, act_scale, w2, s2, mask, out, tiles, experts, rows, HIDDEN, INTERMEDIATE, blocks,
        )
    else:
        for index in range(fx.block_idx.x * THREADS + fx.thread_idx.x, experts * rows * HIDDEN, blocks * THREADS):
            out[index] = fx.BFloat16(0.0)


@flyc.jit
def activate_experts(gate_up, mask, act, scales, experts, rows, blocks, values, maxima):
    mask_ptr = fx.recast_iter(fx.Int32, fx.get_iter(mask))
    valid, active, ordinal = _active_experts(mask_ptr, experts)
    for task in range(fx.block_idx.x, active * ACTIVATION_PARTS, blocks):
        expert = _expert_at(valid, ordinal, task % active)
        _activate_rows(gate_up, mask_ptr, act, scales, rows, expert, task // active, values, maxima)


@flyc.jit
def _launch_routed_ffn(
    x: fx.Tensor, sx: fx.Tensor, w13: fx.Tensor, s13: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor,
    mask: fx.Tensor, gate_up: fx.Tensor, act: fx.Tensor, act_scale: fx.Tensor, out: fx.Tensor,
    state: fx.Tensor, peer_failure: fx.Tensor, deadline: fx.Int64, experts: Constexpr[int], rows: Constexpr[int],
    blocks: Constexpr[int], stream: fx.Stream,
):
    _routed_ffn(
        x, sx, w13, s13, w2, s2, mask, gate_up, act, act_scale, out, state, peer_failure,
        deadline, experts, rows, blocks,
    ).launch(grid=(blocks, 1, 1), block=(THREADS, 1, 1), stream=stream)


class RoutedFFNWorkspace:
    """Scratch reused by the local expert part of K2 on the decode stream."""

    def __init__(self, device, experts, capacity, *, blocks=320, timeout=0.25, peer_failure=None):
        if blocks not in (64, 128, 256, 320):
            raise ValueError("Invalid gfx938 routed FFN workgroup count")
        self.experts = experts
        self.capacity = capacity
        self.blocks = blocks
        self.deadline = int(timeout * 100_000_000)
        state_words = 7 if blocks == 320 else 4
        self.state = torch.zeros(state_words, dtype=torch.int32, device=device)
        self.error = self.state[-1]
        self.peer_failure = torch.zeros(1, dtype=torch.int32, device=device) if peer_failure is None else peer_failure
        tokens = experts * capacity
        self.gate_up = torch.empty(tokens * 2 * INTERMEDIATE, dtype=torch.bfloat16, device=device)
        self.act = torch.empty(tokens * (INTERMEDIATE // 4), dtype=torch.int32, device=device)
        self.act_scale = torch.empty(tokens, dtype=torch.float32, device=device)

    def forward(self, x, sx, w13, s13, w2, s2, mask):
        experts, rows, hidden = x.shape
        if experts != self.experts or not 0 < rows <= self.capacity or hidden != HIDDEN:
            raise ValueError("gfx938 routed FFN inputs exceed the decode workspace")
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
        _launch_routed_ffn(
            x.view(torch.int64).view(-1), sx.view(-1), w13.view(torch.int32).view(-1), s13.view(-1),
            w2.view(torch.int32).view(-1), s2.view(-1), mask, self.gate_up, self.act, self.act_scale,
            out.view(-1), self.state, self.peer_failure, self.deadline, experts, rows, self.blocks,
            torch.cuda.current_stream(x.device),
        )
        return out

    def check(self):
        status = self.error.item()
        if status:
            raise RuntimeError(f"DeepSeek gfx938 FlyDSL routed FFN phase wait failed (mask {status:#x})")
