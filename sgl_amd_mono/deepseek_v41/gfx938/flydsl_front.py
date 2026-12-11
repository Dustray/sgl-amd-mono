# SPDX-License-Identifier: Apache-2.0
"""K1's channel W8A8 attention projections on gfx938."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_seam import HIDDEN, THREADS, WAVE

Q_RANK = 1280
HEAD_DIM = 512
ROPE_DIM = 64
QKV_ROWS = Q_RANK + HEAD_DIM
QKV_BLOCKS = 64
QUERY_BLOCKS = {8 * HEAD_DIM: 256, 64 * HEAD_DIM: 512}
WAVES = THREADS // WAVE
MMAC_TILE = 16
MMAC_COLUMNS = MMAC_TILE * WAVES


@flyc.jit
def mmac_i8(a, b, acc):
    """The DTK HCU integer matrix intrinsic takes three immediate flags."""
    a = fx.Vector.from_elements([a], fx.Int64).bitcast(fx.Int32)
    b = fx.Vector.from_elements([b], fx.Int64).bitcast(fx.Int32)
    flag = fx.Boolean(False)
    return fx.Vector(llvm.call_intrinsic(
        T.vec(4, T.i32), "llvm.hcu.mmac.i32.16x16x32.i8",
        [as_ir_value(v) for v in (a, b, acc, flag, flag, flag)], [], [],
    ))


@flyc.jit
def _int8_dot_tile(packed, weight, rows, channels, width, column_tile, k_tile, k_steps):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    tile_column = lane % MMAC_TILE
    k_lane = lane // MMAC_TILE
    col = column_tile * MMAC_COLUMNS + tid // WAVE * MMAC_TILE + tile_column
    x_rsrc = bo.create_buffer_resource(packed, num_records_bytes=rows * width)
    w_rsrc = bo.create_buffer_resource(weight, num_records_bytes=channels * width)
    # Out-of-bounds loads zero the unused rows of the 16-row operand.
    x_base = tile_column * (width // 4) + 2 * k_lane + k_tile * 8
    w_base = col * (width // 4) + 2 * k_lane + k_tile * 8
    acc = fx.Vector.filled(4, 0, fx.Int32)
    for step in range(k_steps):
        offset = step * 8
        w = fx.Vector(bo.buffer_load(
            w_rsrc, w_base + offset, vec_width=2, dtype=T.i32, cache_modifier=2,
        )).bitcast(fx.Int64)[0]
        x = fx.Vector(bo.buffer_load(
            x_rsrc, x_base + offset, vec_width=2, dtype=T.i32,
        )).bitcast(fx.Int64)[0]
        acc = mmac_i8(w, x, acc)
    return acc, col, k_lane


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _quantize_project(
    x: fx.Tensor, weight: fx.Tensor, scales: fx.Tensor, out: fx.Tensor,
    norm: fx.Tensor, normed: fx.Tensor, eps: fx.Float32,
    width: Constexpr[int], rows: Constexpr[int], blocks: Constexpr[int], normalize: Constexpr[bool],
    swiglu: Constexpr[bool],
):
    lds = fx.SharedAllocator()
    _project_rows(
        lds, x, weight, scales, out, norm, normed, eps, width, rows, blocks, normalize,
        scales, x, False, width, 1, swiglu,
    )


@flyc.jit
def _project_rows(
    lds, x, weight, scales, out, norm, normed, eps, width, rows, blocks, normalize,
    freqs, position, rotate, x_stride, pos_stride, swiglu=False,
):
    words = width // 4
    tid = fx.thread_idx.x
    lane = tid % WAVE
    token = fx.block_idx.z
    input_ptr = fx.get_iter(x) + token * x_stride
    if const_expr(normalize):
        input_ptr = _normalize(lds, input_ptr, norm, normed, eps, width, tid, token * width)
    x_words = lds.allocate(fx.Array[fx.Int32, words]).peek().ptr
    scale = _quantize_row(lds, input_ptr, x_words, width)
    gpu.barrier()

    weight_words = fx.recast_iter(fx.Int32, fx.get_iter(weight))
    lane_span = WAVE // 2 if rotate else WAVE
    rows_per_block = THREADS // lane_span
    first_row = fx.block_idx.x * rows_per_block + tid // lane_span
    for tile in range(rows // (blocks * rows_per_block)):
        row = first_row + tile * blocks * rows_per_block
        acc = fx.Int32(0)
        up_acc = fx.Int32(0)
        for col in range(lane % lane_span, words, lane_span):
            a = fx.ptr_load(x_words + col)
            b = fx.ptr_load(weight_words + row * words + col)
            acc = fx.Int32(llvm.call_intrinsic(
                T.i32, "llvm.amdgcn.sdot4",
                [as_ir_value(v) for v in (a, b, acc, fx.Boolean(False))], [], [],
            ))
            if const_expr(swiglu):
                b_up = fx.ptr_load(weight_words + (rows + row) * words + col)
                up_acc = fx.Int32(llvm.call_intrinsic(
                    T.i32, "llvm.amdgcn.sdot4",
                    [as_ir_value(v) for v in (a, b_up, up_acc, fx.Boolean(False))], [], [],
                ))
        for offset in (32, 16, 8, 4, 2, 1) if not rotate else (16, 8, 4, 2, 1):
            acc = acc + acc.shuffle_xor(offset, WAVE)
            if const_expr(swiglu):
                up_acc = up_acc + up_acc.shuffle_xor(offset, WAVE)
        value = fx.BFloat16(fx.Float32(acc) * scale * fx.Float32(scales[row]))
        if const_expr(rotate):
            twin = fx.Float32(value).shuffle_xor(WAVE // 2, WAVE)
            if lane % lane_span == 0:
                dim = row % HEAD_DIM
                if dim >= HEAD_DIM - ROPE_DIM:
                    pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(position)) + token * pos_stride)
                    pair = (dim - (HEAD_DIM - ROPE_DIM)) & -2
                    cosine = fx.Float32(freqs[pos * ROPE_DIM + pair])
                    sine = fx.Float32(freqs[pos * ROPE_DIM + pair + 1])
                    sine = (dim % 2 == 0).select(-sine, sine)
                    value = fx.BFloat16(fmath.fma(fx.Float32(value), cosine, twin * sine))
                out[token * rows + row] = value
        elif lane == 0:
            if const_expr(swiglu):
                up = fx.BFloat16(fx.Float32(up_acc) * scale * fx.Float32(scales[rows + row]))
                value = clamped_swiglu(fx.Float32(value), fx.Float32(up), fx.Float32(10.0))
            out[token * rows + row] = value


@flyc.jit
def _quantize_row(lds, input_ptr, packed, width):
    """Pack one BF16 row and return its per-token W8A8 scale."""
    words = width // 4
    tid = fx.thread_idx.x
    maxima = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    maximum = fx.Float32(1e-10)
    for col in range(tid, width, THREADS):
        value = fx.Float32(fx.ptr_load(input_ptr + col))
        maximum = maximum.maximumf(fmath.absf(value))
    for offset in (32, 16, 8, 4, 2, 1):
        maximum = maximum.maximumf(maximum.shuffle_xor(offset, WAVE))
    if tid % WAVE == 0:
        fx.ptr_store(maximum, maxima + tid // WAVE)
    gpu.barrier()
    for wave in range_constexpr(WAVES):
        maximum = maximum.maximumf(fx.ptr_load(maxima + wave))
    inv = fx.Float32(127.0) / maximum
    for tile in range(words // THREADS):
        col = tile * THREADS + tid
        fx.ptr_store(_pack_int8(input_ptr, col, inv), packed + col)
    if tid < words % THREADS:
        col = words // THREADS * THREADS + tid
        fx.ptr_store(_pack_int8(input_ptr, col, inv), packed + col)
    return maximum / fx.Float32(127.0)


@flyc.jit
def clamped_swiglu(gate, up, limit):
    hi = as_ir_value(limit)
    g = fx.Float32(arith.minimumf(as_ir_value(gate), hi))
    u = fx.Float32(arith.minimumf(as_ir_value(up.maximumf(-limit)), hi))
    return fx.BFloat16((g / (fx.Float32(1.0) + fmath.exp(-g))) * u)


@flyc.jit
def _normalize(lds, x, weight, normed, eps, width, tid, normed_start, store_normed=None):
    """Round the normalized Q row to BF16 before the per-token quantization."""
    result = lds.allocate(fx.Array[fx.BFloat16, width]).peek().ptr
    partials = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    square = fx.Float32(0.0)
    if tid < width // 8:
        for element in range_constexpr(8):
            value = fx.Float32(fx.ptr_load(x + tid * 8 + element))
            square = square + value * value
    for offset in (32, 16, 8, 4, 2, 1):
        square = square + square.shuffle_xor(offset, WAVE)
    if tid % WAVE == 0:
        fx.ptr_store(square, partials + tid // WAVE)
    gpu.barrier()
    total = fx.ptr_load(partials + tid % WAVES)
    for offset in (2, 1):
        total = total + total.shuffle_xor(offset, WAVE)
    mean = total / fx.Float32(width)
    rstd = fx.Float32(rocdl.rsq(T.f32, as_ir_value(mean + eps)))
    for tile in range(width // THREADS):
        col = tile * THREADS + tid
        value = fx.Float32(fx.ptr_load(x + col))
        value = fx.BFloat16(value * rstd * fx.Float32(weight[col]))
        fx.ptr_store(value, result + col)
        if const_expr(store_normed is not None):
            if const_expr(store_normed):
                normed[normed_start + col] = value
        elif fx.block_idx.x == 0:
            normed[normed_start + col] = value
    gpu.barrier()
    return result


@flyc.jit
def _pack_int8(x, col, inv):
    bits = fx.Int32(0)
    for byte in range_constexpr(4):
        value = fx.Float32(fx.ptr_load(x + 4 * col + byte))
        q = fx.Int32(fmath.roundeven(value * inv))
        bits = bits | ((q & 255) << (8 * byte))
    return bits


@flyc.jit
def _launch(
    x: fx.Tensor, weight: fx.Tensor, scales: fx.Tensor, out: fx.Tensor,
    norm: fx.Tensor, normed: fx.Tensor, eps: fx.Float32,
    width: Constexpr[int], rows: Constexpr[int], blocks: Constexpr[int],
    normalize: Constexpr[bool], swiglu: Constexpr[bool], tokens: Constexpr[int], stream: fx.Stream,
):
    _quantize_project(x, weight, scales, out, norm, normed, eps, width, rows, blocks, normalize, swiglu).launch(
        grid=(blocks, 1, tokens), block=(THREADS, 1, 1), stream=stream,
    )


def project(x, weight, scales, *, blocks=None):
    """Project BF16 decode tokens against row-major INT8 weights and FP32 scales."""
    return _project(x, weight, scales, x, x, 0.0, False, blocks)


def project_shared_activation(x, weight, scales):
    channels = weight.shape[0] // 2
    blocks = 72 if channels == 288 else 144
    return _project(x, weight, scales, x, x, 0.0, False, blocks, swiglu=True)


def normalize_and_project(x, norm, eps, weight, scales):
    """Return the BF16 Q LoRA row for the indexer and the expanded query heads."""
    normed = torch.empty_like(x, memory_format=torch.contiguous_format)
    return normed, _project(x, weight, scales, norm, normed, eps, True)


def _project(x, weight, scales, norm, normed, eps, normalize, blocks=None, *, swiglu=False):
    rows, width = weight.shape
    if swiglu:
        rows //= 2
    if blocks is None:
        blocks = QUERY_BLOCKS[rows] if width == Q_RANK else QKV_BLOCKS
    out = torch.empty((x.shape[0], rows), dtype=x.dtype, device=x.device)
    _launch(
        x.view(-1), weight.view(torch.int32).view(-1), scales.view(-1), out.view(-1),
        norm.view(-1), normed.view(-1), eps, width, rows, blocks, normalize, swiglu, x.shape[0],
        torch.cuda.current_stream(x.device),
    )
    return out
