# SPDX-License-Identifier: Apache-2.0
"""Channel W4A8 routed experts over the installed TP8 Triton weight layout."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_front import _pack_int8, clamped_swiglu
from .flydsl_seam import THREADS, WAVE
from .moe import EXPERTS, HIDDEN, INTERMEDIATE, TOP_K

BLOCKS = 64
WAVES = THREADS // WAVE
DOWN_LANES = 16


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _shared_epilogue(
    first: fx.Tensor, second: fx.Tensor, out: fx.Tensor, limit: fx.Float32,
    width: Constexpr[int], activation: Constexpr[bool],
):
    c = fx.block_idx.x * THREADS + fx.thread_idx.x
    row = fx.block_idx.y
    if c < width:
        if const_expr(activation):
            g = fx.Float32(first[row * 2 * width + c])
            u = fx.Float32(first[row * 2 * width + width + c])
            value = clamped_swiglu(g, u, limit)
        else:
            value = fmath.fma(fx.Float32(second[row * width + c]), limit, fx.Float32(first[row * width + c]))
        out[row * width + c] = fx.BFloat16(value)


@flyc.jit
def _launch_shared_epilogue(
    first: fx.Tensor, second: fx.Tensor, out: fx.Tensor, limit: fx.Float32, rows: fx.Int32,
    width: Constexpr[int], activation: Constexpr[bool], stream: fx.Stream,
):
    _shared_epilogue(first, second, out, limit, width, activation).launch(
        grid=((width + THREADS - 1) // THREADS, rows, 1), block=(THREADS, 1, 1), stream=stream,
    )


def shared_activation(gate_up, out, limit):
    _launch_shared_epilogue(
        gate_up.view(-1), out.view(-1), out.view(-1), limit, out.shape[0], out.shape[1], True,
        torch.cuda.current_stream(out.device),
    )


def add_expert_output_(accumulator, contribution, scale=1.0):
    _launch_shared_epilogue(
        accumulator.view(-1), contribution.view(-1), accumulator.view(-1), scale,
        accumulator.shape[0], accumulator.shape[1], False, torch.cuda.current_stream(accumulator.device),
    )
    return accumulator


@flyc.jit
def _dot_int4(x, weight, lane, width, words):
    acc = fx.Int32(0)
    for index in range(lane, words, width):
        a = fx.ptr_load(x + index)
        packed = fx.Int32(fx.ptr_load(weight + index)) & 65535
        b = ((packed & 15) | ((packed & 240) << 4)
             | ((packed & 3840) << 8) | ((packed & 61440) << 12))
        b = (b + 0x78787878) ^ fx.Int32(-2139062144)
        acc = fx.Int32(llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.sdot4",
            [as_ir_value(v) for v in (a, b, acc, fx.Boolean(False))], [], [],
        ))
    return acc


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _gate_up(x: fx.Tensor, ids: fx.Tensor, w13: fx.Tensor, s13: fx.Tensor, activated: fx.Tensor):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    lds = fx.SharedAllocator()
    packed = lds.allocate(fx.Array[fx.Int32, HIDDEN // 4]).peek().ptr
    partials = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    row = fx.get_iter(x)
    amax = fx.Float32(1e-10)
    for i in range(tid, HIDDEN, THREADS):
        amax = amax.maximumf(fmath.absf(fx.Float32(fx.ptr_load(row + i))))
    for mask in (32, 16, 8, 4, 2, 1):
        amax = amax.maximumf(amax.shuffle_xor(mask, WAVE))
    if lane == 0:
        fx.ptr_store(amax, partials + tid // WAVE)
    gpu.barrier()
    for wave in range_constexpr(WAVES):
        amax = amax.maximumf(fx.ptr_load(partials + wave))
    scale = amax / fx.Float32(127.0)
    inv = fx.Float32(127.0) / amax
    for i in range(tid, HIDDEN // 4, THREADS):
        fx.ptr_store(_pack_int8(row, i, inv), packed + i)
    gpu.barrier()

    experts = fx.recast_iter(fx.Int32, fx.get_iter(ids))
    weights = fx.recast_iter(fx.Int16, fx.get_iter(w13))
    first = fx.block_idx.x * WAVES + tid // WAVE
    for i in range(first, TOP_K * INTERMEDIATE, BLOCKS * WAVES):
        expert = fx.ptr_load(experts + i // INTERMEDIATE)
        if (expert >= 0) & (expert < EXPERTS):
            channel = expert * (2 * INTERMEDIATE) + i % INTERMEDIATE
            gate = weights + channel * (HIDDEN // 4)
            up = gate + INTERMEDIATE * (HIDDEN // 4)
            g = _dot_int4(packed, gate, lane, WAVE, HIDDEN // 4)
            u = _dot_int4(packed, up, lane, WAVE, HIDDEN // 4)
            for mask in (32, 16, 8, 4, 2, 1):
                g = g + g.shuffle_xor(mask, WAVE)
                u = u + u.shuffle_xor(mask, WAVE)
            if lane == 0:
                gate_bf = fx.Float32(fx.BFloat16(fx.Float32(g) * scale * fx.Float32(s13[channel])))
                up_bf = fx.Float32(fx.BFloat16(fx.Float32(u) * scale * fx.Float32(s13[channel + INTERMEDIATE])))
                gval = fx.Float32(arith.minimumf(as_ir_value(gate_bf), as_ir_value(fx.Float32(10.0))))
                uval = fx.Float32(arith.minimumf(as_ir_value(up_bf.maximumf(fx.Float32(-10.0))),
                                                as_ir_value(fx.Float32(10.0))))
                silu = fx.BFloat16(gval * (fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-gval))))
                activated[i] = fx.BFloat16(fx.Float32(silu) * uval)
        elif lane == 0:
            activated[i] = fx.BFloat16(0.0)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _down(
    activated: fx.Tensor, ids: fx.Tensor, routing: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor,
    out: fx.Tensor, routed_scale: fx.Float32,
):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    lds = fx.SharedAllocator()
    packed = lds.allocate(fx.Array[fx.Int32, TOP_K * (INTERMEDIATE // 4)]).peek().ptr
    scales = lds.allocate(fx.Array[fx.Float32, TOP_K]).peek().ptr
    input_ptr = fx.get_iter(activated)
    for slot in range(tid // WAVE, TOP_K, WAVES):
        row = input_ptr + slot * INTERMEDIATE
        amax = fx.Float32(1e-10)
        for i in range(lane, INTERMEDIATE, WAVE):
            amax = amax.maximumf(fmath.absf(fx.Float32(fx.ptr_load(row + i))))
        for mask in (32, 16, 8, 4, 2, 1):
            amax = amax.maximumf(amax.shuffle_xor(mask, WAVE))
        if lane == 0:
            fx.ptr_store(amax / fx.Float32(127.0), scales + slot)
        inv = fx.Float32(127.0) / amax
        for i in range(lane, INTERMEDIATE // 4, WAVE):
            fx.ptr_store(_pack_int8(row, i, inv), packed + slot * (INTERMEDIATE // 4) + i)
    gpu.barrier()

    sublane = tid % DOWN_LANES
    experts = fx.recast_iter(fx.Int32, fx.get_iter(ids))
    weights = fx.recast_iter(fx.Int16, fx.get_iter(w2))
    threads_per_grid = BLOCKS * THREADS
    first = (fx.block_idx.x * THREADS + tid) // DOWN_LANES
    for col in range(first, HIDDEN, threads_per_grid // DOWN_LANES):
        total = fx.Float32(0.0)
        for slot in range_constexpr(TOP_K):
            expert = fx.ptr_load(experts + slot)
            if (expert >= 0) & (expert < EXPERTS):
                channel = expert * HIDDEN + col
                a = packed + slot * (INTERMEDIATE // 4)
                b = weights + channel * (INTERMEDIATE // 4)
                acc = _dot_int4(a, b, sublane, DOWN_LANES, INTERMEDIATE // 4)
                for mask in (8, 4, 2, 1):
                    acc = acc + acc.shuffle_xor(mask, WAVE)
                value = fx.Float32(acc) * fx.ptr_load(scales + slot)
                value = value * fx.Float32(s2[channel]) * fx.Float32(routing[slot])
                total = total + fx.Float32(fx.BFloat16(value))
        if sublane == 0:
            out[col] = fx.BFloat16(total * routed_scale)


@flyc.jit
def _launch(
    x: fx.Tensor, ids: fx.Tensor, routing: fx.Tensor, w13: fx.Tensor, w2: fx.Tensor,
    s13: fx.Tensor, s2: fx.Tensor, out: fx.Tensor, activated: fx.Tensor,
    scale: fx.Float32, stream: fx.Stream,
):
    _gate_up(x, ids, w13, s13, activated).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)
    _down(activated, ids, routing, w2, s2, out, scale).launch(
        grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


def routed_moe(x, ids, weights, w13, w2, s13, s2, *, out, scale):
    activated = torch.empty((TOP_K * INTERMEDIATE,), dtype=x.dtype, device=x.device)
    _launch(
        x.view(-1), ids.view(-1), weights.view(-1), w13.view(torch.int16).view(-1),
        w2.view(torch.int16).view(-1), s13.view(-1), s2.view(-1), out.view(-1), activated,
        scale, torch.cuda.current_stream(x.device),
    )
    return out
