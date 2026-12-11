# SPDX-License-Identifier: Apache-2.0
"""DeepSeek decode mHC boundary from one sublayer's output to the next RMSNorm."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

HIDDEN = 5120
STREAMS = 4
THREADS = 256
WAVE = 64


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _embed(
    ids: fx.Tensor, weight: fx.Tensor, out: fx.Tensor, begin: fx.Int32, end: fx.Int32,
    id_words: Constexpr[int], width: Constexpr[int],
):
    row = fx.block_idx.x
    tile = fx.block_idx.y
    id_ptr = fx.recast_iter(fx.Int32, fx.get_iter(ids)) + row * id_words
    token = fx.ptr_load(id_ptr)
    valid = (token >= begin) & (token < end)
    if const_expr(id_words == 2):
        valid = valid & (fx.ptr_load(id_ptr + 1) == 0)
    col = tile * THREADS + fx.thread_idx.x
    value = fx.BFloat16(0.0)
    if valid:
        index = (token - begin) * width + col
        value = fx.BFloat16(weight[index])
    out[row * width + col] = value


@flyc.jit
def _launch_embed(
    ids: fx.Tensor, weight: fx.Tensor, out: fx.Tensor, begin: fx.Int32, end: fx.Int32,
    rows: fx.Int32, id_words: Constexpr[int], width: Constexpr[int], stream: fx.Stream,
):
    _embed(ids, weight, out, begin, end, id_words, width).launch(
        grid=(rows, width // THREADS, 1), block=(THREADS, 1, 1), stream=stream,
    )


def embed(ids, weight, begin, end):
    width = weight.shape[1]
    out = torch.empty((ids.shape[0], width), dtype=weight.dtype, device=weight.device)
    if ids.numel() == 1:
        # Strided anchor columns are contiguous at batch one, but the dtype
        # reinterpretation also requires a unit stride.
        ids = ids.as_strided((1,), (1,))
    _launch_embed(
        ids.view(torch.int32), weight.view(-1), out.view(-1), begin, end, ids.shape[0],
        ids.element_size() // 4, width, torch.cuda.current_stream(ids.device),
    )
    return out


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _broadcast(x: fx.Tensor, streams: fx.Tensor):
    row = fx.block_idx.x
    for chunk in range(HIDDEN // THREADS):
        col = chunk * THREADS + fx.thread_idx.x
        value = fx.BFloat16(x[row * HIDDEN + col])
        for stream in range_constexpr(STREAMS):
            streams[(row * STREAMS + stream) * HIDDEN + col] = value


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _combine_norm(
    streams: fx.Tensor, pre: fx.Tensor, norm: fx.Tensor, out: fx.Tensor,
    eps: fx.Float32, has_pre: Constexpr[bool], streams_per_row: Constexpr[int],
):
    _combine_norm_row(
        fx.SharedAllocator(), streams, pre, norm, out, eps, fx.block_idx.x, has_pre, streams_per_row,
    )


@flyc.jit
def _combine_norm_row(lds, streams, pre, norm, out, eps, row, has_pre, streams_per_row, keep_lds=False):
    tid = fx.thread_idx.x
    wave = tid // WAVE
    lane = tid % WAVE
    combined = lds.allocate(fx.Array[fx.BFloat16, HIDDEN]).peek().ptr
    sums = lds.allocate(fx.Array[fx.Float32, THREADS // WAVE]).peek().ptr
    square = fx.Float32(0.0)
    for chunk in range(HIDDEN // THREADS):
        col = chunk * THREADS + tid
        if const_expr(has_pre):
            value = fx.Float32(0.0)
            for stream in range_constexpr(STREAMS):
                x = fx.Float32(streams[(row * STREAMS + stream) * HIDDEN + col])
                value = fmath.fma(fx.Float32(pre[row * STREAMS + stream]), x, value)
        else:
            value = fx.Float32(streams[row * streams_per_row * HIDDEN + col])
        rounded = fx.BFloat16(value)
        fx.ptr_store(rounded, combined + col)
        rounded_f32 = fx.Float32(rounded)
        square = fmath.fma(rounded_f32, rounded_f32, square)
    for offset in (32, 16, 8, 4, 2, 1):
        square = square + square.shuffle_xor(offset, WAVE)
    if lane == 0:
        fx.ptr_store(square, sums + wave)
    gpu.barrier()
    total = fx.Float32(0.0)
    for index in range_constexpr(THREADS // WAVE):
        total = total + fx.ptr_load(sums + index)
    inv = fmath.rsqrt(total * fx.Float32(1.0 / HIDDEN) + eps)
    for chunk in range(HIDDEN // THREADS):
        col = chunk * THREADS + tid
        result = fx.BFloat16(fx.Float32(fx.ptr_load(combined + col)) * inv * fx.Float32(norm[col]))
        out[row * HIDDEN + col] = result
        if const_expr(keep_lds):
            fx.ptr_store(result, combined + col)
    if const_expr(keep_lds):
        gpu.barrier()
    return combined


@flyc.jit
def _launch_broadcast(x: fx.Tensor, out: fx.Tensor, rows: fx.Int32, stream: fx.Stream):
    _broadcast(x, out).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream)


@flyc.jit
def _launch_combine(
    streams: fx.Tensor, pre: fx.Tensor, norm: fx.Tensor, out: fx.Tensor,
    eps: fx.Float32, rows: fx.Int32, has_pre: Constexpr[bool], streams_per_row: Constexpr[int], stream: fx.Stream,
):
    _combine_norm(streams, pre, norm, out, eps, has_pre, streams_per_row).launch(
        grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


def broadcast(x):
    out = torch.empty((x.shape[0], STREAMS, HIDDEN), dtype=x.dtype, device=x.device)
    _launch_broadcast(x.view(-1), out.view(-1), x.shape[0], torch.cuda.current_stream(x.device))
    return out


def combine_norm(streams, pre, norm, eps, *, out=None):
    rows = streams.shape[0]
    if out is None:
        out = torch.empty((rows, HIDDEN), dtype=streams.dtype, device=streams.device)
    _launch_combine(
        streams.view(-1), norm if pre is None else pre.view(-1), norm, out.view(-1),
        eps, rows, pre is not None, streams.shape[1], torch.cuda.current_stream(streams.device),
    )
    return out


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _combine(streams: fx.Tensor, pre: fx.Tensor, out: fx.Tensor):
    row = fx.block_idx.x
    col = fx.block_idx.y * THREADS + fx.thread_idx.x
    value = fx.Float32(0.0)
    for stream in range_constexpr(STREAMS):
        x = fx.Float32(streams[(row * STREAMS + stream) * HIDDEN + col])
        value = fmath.fma(fx.Float32(pre[row * STREAMS + stream]), x, value)
    out[row * HIDDEN + col] = fx.BFloat16(value)


@flyc.jit
def _launch_combine_only(streams: fx.Tensor, pre: fx.Tensor, out: fx.Tensor, rows: fx.Int32, stream: fx.Stream):
    _combine(streams, pre, out).launch(grid=(rows, HIDDEN // THREADS, 1), block=(THREADS, 1, 1), stream=stream)


def combine(streams, pre):
    out = torch.empty((streams.shape[0], HIDDEN), device=streams.device, dtype=torch.bfloat16)
    _launch_combine_only(streams.view(-1), pre.view(-1), out.view(-1), streams.shape[0], torch.cuda.current_stream(streams.device))
    return out


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _post_combine_norm(
    output: fx.Tensor,
    residual: fx.Tensor,
    pre: fx.Tensor,
    post: fx.Tensor,
    comb: fx.Tensor,
    norm: fx.Tensor,
    updated: fx.Tensor,
    normalized: fx.Tensor,
    eps: fx.Float32,
    combine: Constexpr[bool],
):
    _post_combine_norm_row(
        fx.SharedAllocator(), output, residual, pre, post, comb, norm, updated, normalized, eps,
        fx.block_idx.x, combine,
    )


@flyc.jit
def _post_value(y, streams, post, comb, mix_start, comb_start, dst):
    value = y * fx.Float32(post[mix_start + dst])
    for src in range_constexpr(STREAMS):
        coefficient = fx.Float32(comb[comb_start + src * STREAMS + dst])
        value = fmath.fma(coefficient, streams[src], value)
    # The HCU mHC post truncates to BF16 when it stores the residual.
    bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(value)))
    return fx.BFloat16(arith.bitcast(T.bf16, as_ir_value(fx.Int16(bits >> 16))))


@flyc.jit
def post_residual_column(y, residual, post, comb, row, col):
    stream_start = row * STREAMS * HIDDEN + col
    # Each thread owns one column in all streams. Read the old values
    # before replacing the column with the materialized residual.
    streams = [fx.Float32(residual[stream_start + src * HIDDEN]) for src in range_constexpr(STREAMS)]
    for dst in range_constexpr(STREAMS):
        residual[stream_start + dst * HIDDEN] = _post_value(
            y, streams, post, comb, row * STREAMS, row * STREAMS * STREAMS, dst,
        )


@flyc.jit
def _post_combine_norm_row(
    lds, output, residual, pre, post, comb, norm, updated, normalized, eps, row, combine, keep_lds=False,
):
    tid = fx.thread_idx.x
    row_start = row * HIDDEN
    stream_start = row * STREAMS * HIDDEN
    mix_start = row * STREAMS
    comb_start = row * STREAMS * STREAMS
    mixed = lds.allocate(fx.Array[fx.BFloat16, HIDDEN]).peek().ptr
    wave_sums = lds.allocate(fx.Array[fx.Float32, THREADS // WAVE]).peek().ptr
    square = fx.Float32(0.0)
    for chunk in range(HIDDEN // THREADS):
        col = tid + chunk * THREADS
        y = fx.Float32(output[row_start + col])
        streams = [
            fx.Float32(residual[stream_start + src * HIDDEN + col])
            for src in range_constexpr(STREAMS)
        ]
        combined = fx.Float32(0.0)
        for dst in range_constexpr(STREAMS):
            rounded = _post_value(y, streams, post, comb, mix_start, comb_start, dst)
            updated[stream_start + dst * HIDDEN + col] = rounded
            if const_expr(combine):
                combined = fmath.fma(fx.Float32(pre[mix_start + dst]), fx.Float32(rounded), combined)
        if const_expr(combine):
            rounded_mix = fx.BFloat16(combined)
            fx.ptr_store(rounded_mix, mixed + col)
            combined_f32 = fx.Float32(rounded_mix)
            square = fmath.fma(combined_f32, combined_f32, square)

    if const_expr(combine):
        for offset in (32, 16, 8, 4, 2, 1):
            square = square + square.shuffle_xor(offset, WAVE)
        if tid % WAVE == 0:
            fx.ptr_store(square, wave_sums + tid // WAVE)
        gpu.barrier()
        total = fx.Float32(0.0)
        for wave in range_constexpr(THREADS // WAVE):
            total = total + fx.ptr_load(wave_sums + wave)
        rstd = fmath.rsqrt(total * fx.Float32(1.0 / HIDDEN) + eps)
        for chunk in range(HIDDEN // THREADS):
            col = tid + chunk * THREADS
            value = fx.BFloat16(fx.Float32(fx.ptr_load(mixed + col)) * rstd * fx.Float32(norm[col]))
            normalized[row_start + col] = value
            if const_expr(keep_lds):
                fx.ptr_store(value, mixed + col)
    if const_expr(keep_lds):
        gpu.barrier()
    return mixed


@flyc.jit
def _launch(
    output: fx.Tensor,
    residual: fx.Tensor,
    pre: fx.Tensor,
    post: fx.Tensor,
    comb: fx.Tensor,
    norm: fx.Tensor,
    updated: fx.Tensor,
    normalized: fx.Tensor,
    eps: fx.Float32,
    rows: fx.Int32,
    combine: Constexpr[bool],
    stream: fx.Stream,
):
    _post_combine_norm(output, residual, pre, post, comb, norm, updated, normalized, eps, combine).launch(
        grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )


def post_combine_norm(output, residual, pre, post, comb, norm, eps, *, updated=None, normalized=None):
    if updated is None:
        updated = torch.empty_like(residual)
    combine = norm is not None
    if normalized is None:
        normalized = torch.empty_like(output) if combine else output
    _launch(
        output.view(-1), residual.view(-1), pre.view(-1), post.view(-1), comb.view(-1),
        norm if combine else output.view(-1), updated.view(-1), normalized.view(-1), eps, output.shape[0], combine,
        torch.cuda.current_stream(output.device),
    )
    return updated, normalized if combine else None
