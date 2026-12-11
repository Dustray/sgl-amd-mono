# SPDX-License-Identifier: Apache-2.0
"""K1 query RoPE and the packed V4 sliding-window KV write on gfx938."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_front import (
    HEAD_DIM, MMAC_COLUMNS, QKV_ROWS, Q_RANK, QUERY_BLOCKS, ROPE_DIM,
    _int8_dot_tile, _normalize, _project_rows, _quantize_row,
)
from .flydsl_seam import WAVE

ROPE = ROPE_DIM
NOPE = HEAD_DIM - ROPE
DATA_BYTES = NOPE + 2 * ROPE
SCALE_BYTES = 8
KV_THREADS = HEAD_DIM // 2
SCALE_LANES = 32
# The DTK FlashMLA writer budgets 224 when choosing its UE8M0 scale and
# encodes the resulting values with the HIP E4M3FN conversion.
FP8_MAX = 224.0


@flyc.jit
def _fp8_byte(value):
    """E4M3FN conversion, including subnormals and signed zero."""
    magnitude = fx.Float32(arith.minimumf(as_ir_value(fmath.absf(value)), as_ir_value(fx.Float32(FP8_MAX))))
    bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(magnitude)))
    normal = ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - ((127 - 7) << 3)
    subnormal = fx.Int32(fmath.roundeven(magnitude * fx.Float32(512.0)))
    code = (magnitude < fx.Float32(2.0 ** -6)).select(subnormal, normal)
    sign = fx.Int32(arith.bitcast(T.i32, as_ir_value(value))) >> 24
    return code | (sign & 0x80)


@flyc.kernel(known_block_size=[KV_THREADS, 1, 1])
def _rope_and_store(
    q: fx.Tensor, q_out: fx.Tensor, kv: fx.Tensor, weight: fx.Tensor,
    freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor,
    eps: fx.Float32, page_size: Constexpr[int], page_bytes: Constexpr[int],
    copy_query: Constexpr[bool],
):
    tid = fx.thread_idx.x
    col = tid * 2
    block = fx.block_idx.x
    pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)))
    freq_row = pos * ROPE
    lds = fx.SharedAllocator()
    if block != 0:
        offset = (block - 1) * HEAD_DIM + col
        if col >= NOPE:
            cosine = fx.Float32(freqs[freq_row + col - NOPE])
            sine = fx.Float32(freqs[freq_row + col - NOPE + 1])
            real = fx.Float32(q[offset])
            imag = fx.Float32(q[offset + 1])
            q_out[offset] = fx.BFloat16(fmath.fma(real, cosine, -imag * sine))
            q_out[offset + 1] = fx.BFloat16(fmath.fma(imag, cosine, real * sine))
        elif const_expr(copy_query):
            q_out[offset] = q[offset]
            q_out[offset + 1] = q[offset + 1]
    else:
        _store_swa(lds, fx.get_iter(kv), weight, freqs, loc, cache, eps, page_size, page_bytes, tid, col, freq_row, 0)


@flyc.jit
def _store_swa(lds, kv, weight, freqs, loc, cache, eps, page_size, page_bytes, tid, col, freq_row, token):
    slot = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(loc)) + token)
    sums = lds.allocate(fx.Array[fx.Float32, KV_THREADS // SCALE_LANES]).peek().ptr
    if slot >= 0:
        even = fx.Float32(fx.ptr_load(kv + col))
        odd = fx.Float32(fx.ptr_load(kv + col + 1))
        square = fmath.fma(odd, odd, even * even)
        for mask in (16, 8, 4, 2, 1):
            square = square + square.shuffle_xor(mask, WAVE)
        if tid % SCALE_LANES == 0:
            fx.ptr_store(square, sums + tid // SCALE_LANES)
        gpu.barrier()
        total = fx.ptr_load(sums + tid % (KV_THREADS // SCALE_LANES))
        for mask in (4, 2, 1):
            total = total + total.shuffle_xor(mask, WAVE)
        rstd = fmath.rsqrt(total * fx.Float32(1.0 / HEAD_DIM) + eps)
        even = even * rstd * fx.Float32(weight[col])
        odd = odd * rstd * fx.Float32(weight[col + 1])

        base = slot // page_size * page_bytes
        row = slot % page_size
        data = base + row * DATA_BYTES
        cache_words = fx.recast_iter(fx.Int16, fx.get_iter(cache))
        if col >= NOPE:
            cosine = fx.Float32(freqs[freq_row + col - NOPE])
            sine = fx.Float32(freqs[freq_row + col - NOPE + 1])
            rope = fx.recast_iter(fx.BFloat16, cache_words) + (data + NOPE) // 2
            fx.ptr_store(fx.BFloat16(fmath.fma(even, cosine, -odd * sine)), rope + col - NOPE)
            fx.ptr_store(fx.BFloat16(fmath.fma(even, sine, odd * cosine)), rope + col - NOPE + 1)
        else:
            maximum = fmath.absf(even).maximumf(fmath.absf(odd))
            for mask in (16, 8, 4, 2, 1):
                maximum = maximum.maximumf(maximum.shuffle_xor(mask, WAVE))
            scale = maximum.maximumf(fx.Float32(1e-4)) * fx.Float32(1.0 / FP8_MAX)
            scale_bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(scale)))
            exponent = (scale_bits >> 23) + fx.Int32((scale_bits & 0x7fffff) != 0)
            inv = fx.Float32(arith.bitcast(T.f32, as_ir_value((254 - exponent) << 23)))
            packed = _fp8_byte(even * inv) | (_fp8_byte(odd * inv) << 8)
            fx.ptr_store(fx.Int16(packed), cache_words + data // 2 + tid)
            if tid % SCALE_LANES == 0:
                scale_offset = base + page_size * DATA_BYTES + row * SCALE_BYTES
                cache_bytes = fx.recast_iter(fx.Uint8, cache_words)
                fx.ptr_store(fx.Uint8(exponent), cache_bytes + scale_offset + tid // SCALE_LANES)


@flyc.jit
def _launch(
    q: fx.Tensor, q_out: fx.Tensor, kv: fx.Tensor, weight: fx.Tensor,
    freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor,
    eps: fx.Float32, heads: Constexpr[int], page_size: Constexpr[int],
    page_bytes: Constexpr[int], copy_query: Constexpr[bool], stream: fx.Stream,
):
    _rope_and_store(
        q, q_out, kv, weight, freqs, positions, loc, cache, eps, page_size, page_bytes, copy_query,
    ).launch(grid=(heads + 1, 1, 1), block=(KV_THREADS, 1, 1), stream=stream)


def rope_and_store(q, q_out, kv, weight, freqs_cis, positions, loc, cache, page_size, eps):
    """Rotate the local query heads and write the token into its SWA slot."""
    copy_query = q_out is not None
    if q_out is None:
        q_out = q
    _launch(
        q.view(-1), q_out.view(-1), kv.view(-1), weight,
        torch.view_as_real(freqs_cis).view(-1), positions.view(torch.int32), loc,
        cache.view(torch.int16).view(-1),
        eps, q.shape[1], page_size, cache.stride(0), copy_query, torch.cuda.current_stream(q.device),
    )
    return q_out


@flyc.kernel(known_block_size=[KV_THREADS, 1, 1])
def _query_and_store(
    qkv: fx.Tensor, q_norm: fx.Tensor, q_normed: fx.Tensor, wq: fx.Tensor, sq: fx.Tensor,
    out: fx.Tensor, kv_norm: fx.Tensor, freqs: fx.Tensor,
    positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor, q_eps: fx.Float32, kv_eps: fx.Float32,
    channels: Constexpr[int], blocks: Constexpr[int], page_size: Constexpr[int], page_bytes: Constexpr[int],
    pos_stride: Constexpr[int],
):
    lds = fx.SharedAllocator()
    if fx.block_idx.x < blocks:
        _project_rows(
            lds, qkv, wq, sq, out, q_norm, q_normed, q_eps, Q_RANK, channels, blocks, True,
            freqs, positions, True, QKV_ROWS, pos_stride,
        )
    else:
        tid = fx.thread_idx.x
        token = fx.block_idx.z
        pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + token * pos_stride)
        _store_swa(
            lds, fx.get_iter(qkv) + token * QKV_ROWS + Q_RANK, kv_norm, freqs, loc, cache, kv_eps,
            page_size, page_bytes, tid, tid * 2, pos * ROPE, token,
        )


@flyc.jit
def _launch_query_and_store(
    qkv: fx.Tensor, q_norm: fx.Tensor, q_normed: fx.Tensor, wq: fx.Tensor, sq: fx.Tensor,
    out: fx.Tensor, kv_norm: fx.Tensor, freqs: fx.Tensor,
    positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor, q_eps: fx.Float32, kv_eps: fx.Float32,
    channels: Constexpr[int], blocks: Constexpr[int], page_size: Constexpr[int], page_bytes: Constexpr[int],
    rows: Constexpr[int], pos_stride: Constexpr[int], stream: fx.Stream,
):
    _query_and_store(
        qkv, q_norm, q_normed, wq, sq, out, kv_norm, freqs, positions, loc, cache,
        q_eps, kv_eps, channels, blocks, page_size, page_bytes, pos_stride,
    ).launch(grid=(blocks + 1, 1, rows), block=(KV_THREADS, 1, 1), stream=stream)


@flyc.kernel(known_block_size=[KV_THREADS, 1, 1])
def _prepare_verify_query(
    qkv: fx.Tensor, q_norm: fx.Tensor, q_normed: fx.Tensor, packed: fx.Tensor, scale: fx.Tensor,
    kv_norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor,
    q_eps: fx.Float32, kv_eps: fx.Float32, page_size: Constexpr[int], page_bytes: Constexpr[int],
    pos_stride: Constexpr[int],
):
    lds = fx.SharedAllocator()
    token = fx.block_idx.z
    tid = fx.thread_idx.x
    if fx.block_idx.x == 0:
        x = fx.get_iter(qkv) + token * QKV_ROWS
        normed = _normalize(lds, x, q_norm, q_normed, q_eps, Q_RANK, tid, token * Q_RANK)
        q_words = fx.get_iter(packed) + token * (Q_RANK // 4)
        q_scale = _quantize_row(lds, normed, q_words, Q_RANK)
        if tid == 0:
            scale[token] = q_scale
    else:
        pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + token * pos_stride)
        _store_swa(
            lds, fx.get_iter(qkv) + token * QKV_ROWS + Q_RANK, kv_norm, freqs, loc, cache, kv_eps,
            page_size, page_bytes, tid, tid * 2, pos * ROPE, token,
        )


@flyc.kernel(known_block_size=[KV_THREADS, 1, 1])
def _expand_verify_query(
    packed: fx.Tensor, scale: fx.Tensor, wq: fx.Tensor, sq: fx.Tensor, out: fx.Tensor,
    freqs: fx.Tensor, positions: fx.Tensor, channels: Constexpr[int], rows: Constexpr[int],
    pos_stride: Constexpr[int],
):
    _expand_query_tile(
        packed, scale, wq, sq, out, freqs, positions, channels, rows, pos_stride, fx.block_idx.x,
    )


@flyc.jit
def _expand_query_tile(packed, scale, wq, sq, out, freqs, positions, channels, rows, pos_stride, tile):
    acc, col, k_lane = _int8_dot_tile(packed, wq, rows, channels, Q_RANK, tile, 0, Q_RANK // 32)
    for element in range_constexpr(4):
        token = k_lane + element * 4
        if token < rows:
            value = fx.BFloat16(fx.Float32(acc[element]) * fx.Float32(scale[token]) * fx.Float32(sq[col]))
            dim = col % HEAD_DIM
            if dim >= NOPE:
                pair = (dim - NOPE) & -2
                pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + token * pos_stride)
                cosine = fx.Float32(freqs[pos * ROPE + pair])
                sine = fx.Float32(freqs[pos * ROPE + pair + 1])
                sine = (dim % 2 == 0).select(-sine, sine)
                twin = fx.Float32(value).shuffle_xor(1, WAVE)
                value = fx.BFloat16(fmath.fma(fx.Float32(value), cosine, twin * sine))
            out[token * channels + col] = value


@flyc.jit
def _launch_verify_query(
    qkv: fx.Tensor, q_norm: fx.Tensor, q_normed: fx.Tensor, wq: fx.Tensor, sq: fx.Tensor,
    out: fx.Tensor, kv_norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor,
    cache: fx.Tensor, packed: fx.Tensor, scale: fx.Tensor, q_eps: fx.Float32, kv_eps: fx.Float32,
    channels: Constexpr[int], page_size: Constexpr[int], page_bytes: Constexpr[int],
    rows: Constexpr[int], pos_stride: Constexpr[int], stream: fx.Stream,
):
    _prepare_verify_query(
        qkv, q_norm, q_normed, packed, scale, kv_norm, freqs, positions, loc, cache,
        q_eps, kv_eps, page_size, page_bytes, pos_stride,
    ).launch(grid=(2, 1, rows), block=(KV_THREADS, 1, 1), stream=stream)
    _expand_verify_query(
        packed, scale, wq, sq, out, freqs, positions, channels, rows, pos_stride,
    ).launch(grid=(channels // MMAC_COLUMNS, 1, 1), block=(KV_THREADS, 1, 1), stream=stream)


def query_and_store(qkv, q_norm, wq, sq, kv_norm, out, freqs, positions, loc, cache, page_size, q_eps, kv_eps, *, batch_mmac=False):
    channels = wq.shape[0]
    rows = qkv.shape[0]
    q_normed = torch.empty((rows, Q_RANK), dtype=qkv.dtype, device=qkv.device)
    if out is None:
        out = torch.empty((rows, channels // HEAD_DIM, HEAD_DIM), dtype=qkv.dtype, device=qkv.device)
    args = (
        qkv.view(-1), q_norm, q_normed.view(-1), wq.view(torch.int32).view(-1), sq.view(-1),
        out.view(-1), kv_norm, torch.view_as_real(freqs).view(-1),
        positions.view(torch.int32), loc, cache.view(torch.int16).view(-1),
    )
    layout = (page_size, cache.stride(0), rows, positions.element_size() // 4, torch.cuda.current_stream(qkv.device))
    if batch_mmac:
        packed = torch.empty((rows * (Q_RANK // 4),), dtype=torch.int32, device=qkv.device)
        scale = torch.empty((rows,), dtype=torch.float32, device=qkv.device)
        _launch_verify_query(*args, packed, scale, q_eps, kv_eps, channels, *layout)
    else:
        _launch_query_and_store(*args, q_eps, kv_eps, channels, QUERY_BLOCKS[channels] // 2, *layout)
    return q_normed, out


@flyc.kernel(known_block_size=[KV_THREADS, 1, 1])
def _draft_store(
    kv: fx.Tensor, norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor,
    eps: fx.Float32, page_size: Constexpr[int], page_bytes: Constexpr[int], pos_words: Constexpr[int],
):
    token = fx.block_idx.x
    tid = fx.thread_idx.x
    position = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + token * pos_words)
    _store_swa(fx.SharedAllocator(), fx.get_iter(kv) + token * HEAD_DIM, norm, freqs, loc, cache, eps,
               page_size, page_bytes, tid, tid * 2, position * ROPE, token)


@flyc.jit
def _launch_draft_store(
    kv: fx.Tensor, norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor, cache: fx.Tensor,
    eps: fx.Float32, rows: fx.Int32, page_size: Constexpr[int], page_bytes: Constexpr[int],
    pos_words: Constexpr[int], stream: fx.Stream,
):
    _draft_store(kv, norm, freqs, positions, loc, cache, eps, page_size, page_bytes, pos_words).launch(
        grid=(rows, 1, 1), block=(KV_THREADS, 1, 1), stream=stream,
    )


def store_draft(kv, norm, freqs, positions, loc, cache, page_size, eps):
    _launch_draft_store(
        kv.view(-1), norm, torch.view_as_real(freqs).view(-1), positions.view(torch.int32), loc,
        cache.view(torch.int16).view(-1), eps, kv.shape[0], page_size, cache.stride(0), positions.element_size() // 4,
        torch.cuda.current_stream(kv.device),
    )


@flyc.kernel(known_block_size=[KV_THREADS, 1, 1])
def _draft_rotate(
    q: fx.Tensor, out: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor,
    eps: fx.Float32, heads: Constexpr[int], pos_words: Constexpr[int], normalize: Constexpr[bool],
):
    row = fx.block_idx.y
    tid = fx.thread_idx.x
    col = tid * 2
    head = (row * heads + fx.block_idx.x) * HEAD_DIM
    base = head + col
    re = fx.Float32(q[base])
    im = fx.Float32(q[base + 1])
    if const_expr(normalize):
        normalized = fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, HEAD_DIM]).peek().ptr
        if tid < 32:
            values = [fx.Float32(q[head + tid * 8 + i // 8 * 256 + i % 8]) for i in range_constexpr(16)]
            square = fx.Float32(0.0)
            for i in range_constexpr(16):
                square = fmath.fma(values[i], values[i], square)
            for mask in (16, 8, 4, 2, 1):
                square = square + square.shuffle_xor(mask, WAVE)
            rstd = fmath.rsqrt(square * fx.Float32(1.0 / HEAD_DIM) + eps)
            for i in range_constexpr(16):
                fx.ptr_store(fx.BFloat16(values[i] * rstd), normalized + tid * 8 + i // 8 * 256 + i % 8)
        gpu.barrier()
        re = fx.Float32(fx.ptr_load(normalized + col))
        im = fx.Float32(fx.ptr_load(normalized + col + 1))
    if col >= NOPE:
        pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + row * pos_words)
        offset = pos * ROPE + col - NOPE
        cosine = fx.Float32(freqs[offset])
        sine = fx.Float32(freqs[offset + 1])
        cross = re * sine
        re = fmath.fma(re, cosine, -im * sine)
        im = fmath.fma(im, cosine, cross)
    out[base] = fx.BFloat16(re)
    out[base + 1] = fx.BFloat16(im)


@flyc.jit
def _launch_draft_rotate(
    q: fx.Tensor, out: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor,
    eps: fx.Float32, rows: fx.Int32, heads: Constexpr[int], pos_words: Constexpr[int],
    normalize: Constexpr[bool], stream: fx.Stream,
):
    _draft_rotate(q, out, freqs, positions, eps, heads, pos_words, normalize).launch(
        grid=(heads, rows, 1), block=(KV_THREADS, 1, 1), stream=stream,
    )


def rotate_draft(q, out, freqs, positions, eps=None):
    if out is None:
        out = q
    _launch_draft_rotate(
        q.view(-1), out.view(-1), torch.view_as_real(freqs).view(-1), positions.view(torch.int32),
        eps or 0.0, q.shape[0], q.shape[1], positions.element_size() // 4, eps is not None,
        torch.cuda.current_stream(q.device),
    )
    return out
