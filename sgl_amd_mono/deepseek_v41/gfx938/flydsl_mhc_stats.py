# SPDX-License-Identifier: Apache-2.0
"""Decode mHC projection, RMS statistics and Sinkhorn coefficients."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, gpu, range_constexpr
from flydsl.expr import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from .flydsl_output import _unpack_bf16_pair
from .flydsl_seam import HIDDEN, STREAMS, THREADS, WAVE

WIDTH = HIDDEN * STREAMS
MIXES = (2 + STREAMS) * STREAMS
PARTS = 8
WAVES = THREADS // WAVE
PART_WORDS = WIDTH // (2 * PARTS)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _mix_partials(x: fx.Tensor, fn: fx.Tensor, partial: fx.Tensor, rows: Constexpr[int]):
    _mix_partials_task(x, fn, partial, rows, fx.block_idx.z, fx.block_idx.x, fx.block_idx.y)


@flyc.jit
def _mix_partials_task(x, fn, partial, rows, row, part, tile):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    output = tile * WAVES + tid // WAVE
    rx = bo.create_buffer_resource(x, num_records_bytes=rows * WIDTH * 2)
    rw = bo.create_buffer_resource(fn, num_records_bytes=MIXES * WIDTH * 4)
    first = part * PART_WORDS
    even = fx.Float32(0.0)
    odd = fx.Float32(0.0)
    if output <= MIXES:
        for step in range(PART_WORDS // (2 * WAVE)):
            i = first + (step * WAVE + lane) * 2
            packed = fx.Vector(bo.buffer_load(rx, row * (WIDTH // 2) + i, vec_width=2, dtype=T.i32))
            if output < MIXES:
                w = fx.Vector(bo.buffer_load(rw, output * WIDTH + 2 * i, vec_width=4, dtype=T.f32))
                for pair in range_constexpr(2):
                    a, b = _unpack_bf16_pair(fx.Int32(packed[pair]))
                    even = fmath.fma(a, w[2 * pair], even)
                    odd = fmath.fma(b, w[2 * pair + 1], odd)
            else:
                for pair in range_constexpr(2):
                    a, b = _unpack_bf16_pair(fx.Int32(packed[pair]))
                    even = fmath.fma(a, a, even)
                    odd = fmath.fma(b, b, odd)
        total = even + odd
        for offset in (32, 16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(offset, WAVE)
        if lane == 0:
            partial[(row * (MIXES + 1) + output) * PARTS + part] = total


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _mix_sinkhorn(
    partial: fx.Tensor, scale: fx.Tensor, base: fx.Tensor, pre: fx.Tensor,
    post: fx.Tensor, comb: fx.Tensor, rms_eps: fx.Float32, eps: fx.Float32,
    iterations: Constexpr[int],
):
    _mix_sinkhorn_row(partial, scale, base, pre, post, comb, rms_eps, eps, iterations, fx.block_idx.x)


@flyc.jit
def _mix_sinkhorn_row(partial, scale, base, pre, post, comb, rms_eps, eps, iterations, row):
    lane = fx.thread_idx.x
    offset = row * (MIXES + 1) * PARTS
    square = fx.Float32(0.0)
    for part in range_constexpr(PARTS):
        square = square + fx.Float32(partial[offset + MIXES * PARTS + part])
    inv_rms = fmath.rsqrt(square * fx.Float32(1.0 / WIDTH) + rms_eps)
    # All lanes participate in the lane shuffles below. Only lanes 0..15
    # own a matrix entry, arranged as four consecutive lanes per row.
    matrix = fx.Float32(0.0)
    if lane < MIXES:
        channel = (lane + 2 * STREAMS) % MIXES
        mix = fx.Float32(0.0)
        for part in range_constexpr(PARTS):
            mix = mix + fx.Float32(partial[offset + channel * PARTS + part])
        group = (channel < 2 * STREAMS).select(channel // STREAMS, fx.Int32(2))
        score = fmath.fma(mix * inv_rms, fx.Float32(scale[group]), fx.Float32(base[channel]))
        if channel < 2 * STREAMS:
            gate = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-score))
            if channel < STREAMS:
                pre[row * STREAMS + channel] = gate + eps
            else:
                post[row * STREAMS + channel - STREAMS] = fx.Float32(2.0) * gate
        else:
            matrix = score
    peak = matrix.maximumf(matrix.shuffle_xor(1, WAVE))
    peak = peak.maximumf(peak.shuffle_xor(2, WAVE))
    matrix = fmath.exp(matrix - peak)
    total = matrix + matrix.shuffle_xor(1, WAVE)
    total = total + total.shuffle_xor(2, WAVE)
    matrix = matrix / total + eps
    total = matrix + matrix.shuffle_xor(4, WAVE)
    total = total + total.shuffle_xor(8, WAVE)
    matrix = matrix / (total + eps)
    for _ in range(iterations - 1):
        total = matrix + matrix.shuffle_xor(1, WAVE)
        total = total + total.shuffle_xor(2, WAVE)
        matrix = matrix / (total + eps)
        total = matrix + matrix.shuffle_xor(4, WAVE)
        total = total + total.shuffle_xor(8, WAVE)
        matrix = matrix / (total + eps)
    if lane < STREAMS * STREAMS:
        comb[row * STREAMS * STREAMS + lane] = matrix


@flyc.jit
def _launch(
    x: fx.Tensor, fn: fx.Tensor, scale: fx.Tensor, base: fx.Tensor, partial: fx.Tensor,
    pre: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, rms_eps: fx.Float32, eps: fx.Float32,
    rows: Constexpr[int], iterations: Constexpr[int], stream: fx.Stream,
):
    _mix_partials(x, fn, partial, rows).launch(
        grid=(PARTS, (MIXES + WAVES) // WAVES, rows), block=(THREADS, 1, 1), stream=stream,
    )
    _mix_sinkhorn(partial, scale, base, pre, post, comb, rms_eps, eps, iterations).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def mix_stats(residual, fn, scale, base, rms_eps, eps, iterations):
    rows = residual.shape[0]
    options = dict(dtype=torch.float32, device=residual.device)
    partial = torch.empty((rows * (MIXES + 1) * PARTS,), **options)
    pre = torch.empty((rows, STREAMS), **options)
    post = torch.empty_like(pre)
    comb = torch.empty((rows, STREAMS, STREAMS), **options)
    _launch(
        residual.view(torch.int32).view(-1), fn.view(-1), scale, base, partial,
        pre.view(-1), post.view(-1), comb.view(-1), rms_eps, eps, rows, iterations,
        torch.cuda.current_stream(residual.device),
    )
    return pre, post, comb
