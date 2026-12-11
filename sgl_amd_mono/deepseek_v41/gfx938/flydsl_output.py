# SPDX-License-Identifier: Apache-2.0
"""BF16 and channel W8A8 projections for small decode batches."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_front import _pack_int8
from .flydsl_seam import THREADS, WAVE

GROUP_WIDTH = 4096
OUTPUT_RANK = 1024
WAVES = THREADS // WAVE
LOAD_WORDS = 4
WEIGHT_CACHE_HINT = 2
W8A8_LANES = 16


@flyc.jit
def _unpack_bf16_pair(word):
    return (
        fx.Float32(arith.bitcast(T.f32, as_ir_value(word << 16))),
        fx.Float32(arith.bitcast(T.f32, as_ir_value(word & fx.Int32(-65536)))),
    )


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _bf16_dot(
    x: fx.Tensor, weight: fx.Tensor, out: fx.Tensor,
    rows: Constexpr[int], groups: Constexpr[int], group_width: Constexpr[int], group_rows: Constexpr[int],
):
    bf16_dot_tile(x, weight, out, rows, groups, group_width, group_rows, fx.block_idx.x)


@flyc.jit
def bf16_dot_tile(x, weight, out, rows, groups, group_width, group_rows, tile):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    row = tile * WAVES + tid // WAVE
    group = row // group_rows
    x_ptr = fx.recast_iter(fx.Int32, fx.get_iter(x)) + group * (group_width // 2)
    w_ptr = fx.recast_iter(fx.Int32, fx.get_iter(weight)) + row * (group_width // 2)
    even = fx.Vector.filled(rows, 0.0, fx.Float32)
    odd = fx.Vector.filled(rows, 0.0, fx.Float32)
    for tile in range(group_width // (8 * WAVE)):
        for i in range_constexpr(4):
            index = (tile * 4 + i) * WAVE + lane
            b0, b1 = _unpack_bf16_pair(fx.ptr_load(w_ptr + index))
            inputs = [
                _unpack_bf16_pair(fx.ptr_load(x_ptr + token * groups * (group_width // 2) + index))
                for token in range(rows)
            ]
            even = fx.Vector.from_elements([fmath.fma(inputs[t][0], b0, even[t]) for t in range(rows)], fx.Float32)
            odd = fx.Vector.from_elements([fmath.fma(inputs[t][1], b1, odd[t]) for t in range(rows)], fx.Float32)
    for token in range_constexpr(rows):
        total = even[token] + odd[token]
        for mask in (32, 16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(mask, WAVE)
        if lane == 0:
            out[token * groups * group_rows + row] = fx.BFloat16(total)


@flyc.jit
def _launch_bf16_dot(
    x: fx.Tensor, weight: fx.Tensor, out: fx.Tensor, rows: Constexpr[int], groups: Constexpr[int],
    group_width: Constexpr[int], group_rows: Constexpr[int], stream: fx.Stream,
):
    _bf16_dot(x, weight, out, rows, groups, group_width, group_rows).launch(
        grid=(groups * group_rows // WAVES, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _grouped_bf16_dot(
    x: fx.Tensor, weight: fx.Tensor, out: fx.Tensor,
    rows: Constexpr[int], groups: Constexpr[int], lanes: Constexpr[int],
    group_width: Constexpr[int], group_rows: Constexpr[int],
    output_fp32: Constexpr[bool], round_bf16: Constexpr[bool],
):
    _grouped_dot_tile(
        x, weight, out, rows, groups, lanes, group_width, group_rows, output_fp32, round_bf16, fx.block_idx.x,
    )


@flyc.jit
def _grouped_dot_tile(x, weight, out, rows, groups, lanes, group_width, group_rows, output_fp32, round_bf16, tile):
    tid = fx.thread_idx.x
    lane = tid % lanes
    col = tile * (THREADS // lanes) + tid // lanes
    group = col // group_rows
    stride = group_width // 2
    input_rsrc = bo.create_buffer_resource(x, num_records_bytes=rows * groups * group_width * 2)
    weight_rsrc = bo.create_buffer_resource(weight, num_records_bytes=groups * group_rows * group_width * 2)
    x_base = group * stride + lane * LOAD_WORDS
    w_base = col * stride + lane * LOAD_WORDS
    even = fx.Vector.filled(rows, 0.0, fx.Float32)
    odd = fx.Vector.filled(rows, 0.0, fx.Float32)
    for tile in range(stride // (LOAD_WORDS * lanes)):
        offset = tile * LOAD_WORDS * lanes
        packed_weight = fx.Vector(bo.buffer_load(
            weight_rsrc, w_base + offset, vec_width=LOAD_WORDS, dtype=T.i32, cache_modifier=WEIGHT_CACHE_HINT,
        ))
        packed_input = [fx.Vector(bo.buffer_load(
            input_rsrc, x_base + token * groups * stride + offset, vec_width=LOAD_WORDS, dtype=T.i32,
        )) for token in range(rows)]
        for i in range_constexpr(LOAD_WORDS):
            b0, b1 = _unpack_bf16_pair(fx.Int32(packed_weight[i]))
            inputs = [_unpack_bf16_pair(fx.Int32(packed_input[token][i])) for token in range(rows)]
            even = fx.Vector.from_elements([fmath.fma(inputs[t][0], b0, even[t]) for t in range(rows)], fx.Float32)
            odd = fx.Vector.from_elements([fmath.fma(inputs[t][1], b1, odd[t]) for t in range(rows)], fx.Float32)
    for token in range_constexpr(rows):
        total = even[token] + odd[token]
        for step in (32, 16, 8, 4, 2, 1):
            if const_expr(step < lanes):
                total = total + total.shuffle_xor(step, WAVE)
        if lane == 0:
            offset = token * groups * group_rows + col
            if const_expr(output_fp32):
                if const_expr(round_bf16):
                    total = fx.Float32(fx.BFloat16(total))
                out[offset] = total
            else:
                out[offset] = fx.BFloat16(total)


@flyc.jit
def _launch_wo_a(
    x: fx.Tensor, weight: fx.Tensor, out: fx.Tensor,
    rows: Constexpr[int], groups: Constexpr[int], lanes: Constexpr[int],
    group_width: Constexpr[int], group_rows: Constexpr[int],
    output_fp32: Constexpr[bool], round_bf16: Constexpr[bool], stream: fx.Stream,
):
    _grouped_bf16_dot(x, weight, out, rows, groups, lanes, group_width, group_rows, output_fp32, round_bf16).launch(
        grid=(groups * group_rows // (THREADS // lanes), 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


def project_wo_a(x, weight):
    rows, groups, _ = x.shape
    out = torch.empty((rows, groups, OUTPUT_RANK), device=x.device, dtype=x.dtype)
    lanes = WAVE if groups == 1 else 16
    _launch_wo_a(
        x.view(torch.int32).view(-1), weight.view(torch.int32).view(-1), out.view(-1),
        rows, groups, lanes, GROUP_WIDTH, OUTPUT_RANK, False, False, torch.cuda.current_stream(x.device),
    )
    return out


def project_dense_bf16(x, weight, *, output_fp32=False, round_bf16=False):
    rows, width = x.shape
    channels = weight.shape[0]
    out = torch.empty((rows, channels), dtype=torch.float32 if output_fp32 else x.dtype, device=x.device)
    _launch_wo_a(
        x.view(torch.int32).view(-1), weight.view(torch.int32).view(-1), out.view(-1),
        rows, 1, 16, width, channels, output_fp32, round_bf16, torch.cuda.current_stream(x.device),
    )
    return out


def project_bf16(x, weight):
    rows, width = x.shape
    out_rows = weight.shape[0]
    out = torch.empty((rows, out_rows), device=x.device, dtype=torch.bfloat16)
    _launch_bf16_dot(
        x.view(torch.int32).view(-1), weight.view(torch.int32).view(-1), out.view(-1),
        rows, 1, width, out_rows, torch.cuda.current_stream(x.device),
    )
    return out


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _quantize(x: fx.Tensor, out: fx.Tensor, scale: fx.Tensor, k: Constexpr[int]):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    lds = fx.SharedAllocator()
    maxima = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    token = fx.block_idx.z
    x_ptr = fx.get_iter(x) + token * k
    maximum = fx.Float32(1e-10)
    for tile in range(k // THREADS):
        val = fx.Float32(fx.ptr_load(x_ptr + tile * THREADS + tid))
        maximum = maximum.maximumf(fmath.absf(val))
    for step in (32, 16, 8, 4, 2, 1):
        maximum = maximum.maximumf(maximum.shuffle_xor(step, WAVE))
    if lane == 0:
        fx.ptr_store(maximum, maxima + tid // WAVE)
    gpu.barrier()
    for i in range_constexpr(WAVES):
        maximum = maximum.maximumf(fx.ptr_load(maxima + i))
    if tid == 0:
        scale[token] = maximum / fx.Float32(127.0)
    inv = fx.Float32(127.0) / maximum
    for tile in range(k // (THREADS * 4)):
        index = tile * THREADS + tid
        out[token * (k // 4) + index] = _pack_int8(x_ptr, index, inv)


@flyc.jit
def _sdot4(a, b, acc):
    return fx.Int32(llvm.call_intrinsic(
        T.i32, "llvm.amdgcn.sdot4", [as_ir_value(v) for v in (a, b, acc, fx.Boolean(False))], [], [],
    ))


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _wo_b_dot(
    x: fx.Tensor, sx: fx.Tensor, w: fx.Tensor, sw: fx.Tensor, out: fx.Tensor,
    k: Constexpr[int], rows: Constexpr[int], channels: Constexpr[int],
):
    tid = fx.thread_idx.x
    lane = tid % W8A8_LANES
    row = fx.block_idx.x * (THREADS // W8A8_LANES) + tid // W8A8_LANES
    input_rsrc = bo.create_buffer_resource(x, num_records_bytes=rows * k)
    weight_rsrc = bo.create_buffer_resource(w, num_records_bytes=channels * k)
    stride = k // 4
    x_base = lane * LOAD_WORDS
    w_base = row * stride + lane * LOAD_WORDS
    acc = fx.Vector.filled(rows, 0, fx.Int32)
    for tile in range(stride // (LOAD_WORDS * W8A8_LANES)):
        offset = tile * LOAD_WORDS * W8A8_LANES
        packed_weight = fx.Vector(bo.buffer_load(
            weight_rsrc, w_base + offset, vec_width=LOAD_WORDS, dtype=T.i32, cache_modifier=WEIGHT_CACHE_HINT,
        ))
        packed_input = [fx.Vector(bo.buffer_load(
            input_rsrc, x_base + token * stride + offset, vec_width=LOAD_WORDS, dtype=T.i32,
        )) for token in range(rows)]
        for i in range_constexpr(LOAD_WORDS):
            b = fx.Int32(packed_weight[i])
            acc = fx.Vector.from_elements([
                _sdot4(fx.Int32(packed_input[t][i]), b, acc[t]) for t in range(rows)
            ], fx.Int32)
    for token in range_constexpr(rows):
        total = fx.Int32(acc[token])
        for step in (8, 4, 2, 1):
            total = total + total.shuffle_xor(step, WAVE)
        if lane == 0:
            out[token * channels + row] = fx.BFloat16(fx.Float32(total) * fx.Float32(sx[token]) * fx.Float32(sw[row]))


@flyc.jit
def _launch_wo_b(
    x: fx.Tensor, weight: fx.Tensor, scale: fx.Tensor, out: fx.Tensor,
    quant: fx.Tensor, token_scale: fx.Tensor, k: Constexpr[int], rows: Constexpr[int],
    channels: Constexpr[int], stream: fx.Stream,
):
    _quantize(x, quant, token_scale, k).launch(grid=(1, 1, rows), block=(THREADS, 1, 1), stream=stream)
    _wo_b_dot(quant, token_scale, weight, scale, out, k, rows, channels).launch(
        grid=(channels // (THREADS // W8A8_LANES), 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


def project_w8a8(x, weight, scale):
    rows, k = x.shape
    channels = weight.shape[0]
    out = torch.empty((rows, channels), dtype=x.dtype, device=x.device)
    quant = torch.empty((rows * k // 4,), dtype=torch.int32, device=x.device)
    token_scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    _launch_wo_b(
        x.view(-1), weight.view(torch.int32).view(-1), scale.view(-1), out.view(-1),
        quant, token_scale, k, rows, channels, torch.cuda.current_stream(x.device),
    )
    return out
