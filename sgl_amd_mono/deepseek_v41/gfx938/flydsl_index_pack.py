# SPDX-License-Identifier: Apache-2.0
"""RoPE, two-stage FP4 quantization and paged stores for the V4.1 indexer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_compress import _amax, _fake_fp4, _metadata, _min

WAVE = 64
DIM = 128
ROPE = 64
PAYLOAD_BYTES = DIM // 2
SCALE_BYTES = 4
SLOT_BYTES = PAYLOAD_BYTES + SCALE_BYTES


@flyc.jit
def _scale_bits(scale):
    bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(scale)))
    return (bits >> 23) + fx.Int32((bits & 0x7fffff) != 0)


@flyc.jit
def _pow2(exponent):
    return fx.Float32(arith.bitcast(T.f32, as_ir_value(exponent << 23)))


@flyc.jit
def _nibble(value):
    magnitude = _min(fmath.absf(value), fx.Float32(6.0))
    idx = fx.Int32(0)
    tie = fx.Boolean(False)
    for boundary in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        edge = fx.Float32(boundary)
        idx = idx + fx.Int32(magnitude >= edge)
        tie = tie | (magnitude == edge)
    idx = idx - fx.Int32(tie & ((idx & 1) != 0))
    return idx | (((value < fx.Float32(0.0)) & (idx != 0)).select(fx.Int32(8), fx.Int32(0)))


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _pack(
    x: fx.Tensor, norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor,
    projected_weights: fx.Tensor, out_weights: fx.Tensor, payload: fx.Tensor, scales: fx.Tensor,
    eps_or_weight_scale: fx.Float32, ratio: Constexpr[int], heads: Constexpr[int],
    page_size: Constexpr[int], pos_words: Constexpr[int], loc_words: Constexpr[int],
):
    pack_row(
        x, norm, freqs, positions, loc, projected_weights, out_weights, payload, scales,
        eps_or_weight_scale, ratio, heads, page_size, pos_words, loc_words,
        fx.block_idx.x, fx.thread_idx.x,
    )


@flyc.jit
def pack_row(x, norm, freqs, positions, loc, projected_weights, out_weights, payload, scales,
             eps_or_weight_scale, ratio, heads, page_size, pos_words, loc_words, row, lane):
    token = row // heads
    col = lane * 2
    pos = _metadata(positions, token, pos_words)
    active = fx.Boolean(True)
    slot = fx.Int32(0)
    if const_expr(ratio != 0):
        slot = _metadata(loc, token, loc_words)
        active = slot > 0
        pos = pos & fx.Int32(-ratio)
    if active:
        real = fx.Float32(x[row * DIM + col])
        imag = fx.Float32(x[row * DIM + col + 1])
        if const_expr(ratio != 0):
            other_col = (col + ROPE) % DIM
            other_real = fx.Float32(x[row * DIM + other_col])
            other_imag = fx.Float32(x[row * DIM + other_col + 1])
            hr = (col < ROPE).select(real, other_real)
            hi = (col < ROPE).select(imag, other_imag)
            tr = (col < ROPE).select(other_real, real)
            ti = (col < ROPE).select(other_imag, imag)
            square = fmath.fma(ti, ti, fmath.fma(tr, tr, fmath.fma(hi, hi, hr * hr)))
            for distance in (16, 8, 4, 2, 1):
                square = square + square.shuffle_xor(distance, WAVE)
            inv = fmath.rsqrt(square * fx.Float32(1.0 / DIM) + eps_or_weight_scale)
            real = fx.Float32(fx.BFloat16(real * inv * fx.Float32(norm[col])))
            imag = fx.Float32(fx.BFloat16(imag * inv * fx.Float32(norm[col + 1])))
        if col >= ROPE:
            index = pos * ROPE + col - ROPE
            cs = fx.Float32(freqs[index])
            sn = fx.Float32(freqs[index + 1])
            rotated = fx.Float32(fx.BFloat16(fmath.fma(real, cs, -imag * sn)))
            imag = fx.Float32(fx.BFloat16(fmath.fma(real, sn, imag * cs)))
            real = rotated

        maximum = _amax([real, imag], 16)
        exponent = _scale_bits(maximum.maximumf(fx.Float32(6.0 * 2.0 ** -126)) * fx.Float32(1.0 / 6.0))
        fake_scale = _pow2(exponent)
        real = fx.Float32(fx.BFloat16(_fake_fp4(real, fake_scale)))
        imag = fx.Float32(fx.BFloat16(_fake_fp4(imag, fake_scale)))
        maximum = _amax([real, imag], 16)
        exponent = _scale_bits((maximum / fx.Float32(6.0)).maximumf(fx.Float32(1.0e-4)))
        exponent = (exponent > 254).select(fx.Int32(254), exponent)
        inverse = _pow2(254 - exponent)
        byte = _nibble(real * inverse) | (_nibble(imag * inverse) << 4)

        if const_expr(ratio == 0):
            data_at = row * PAYLOAD_BYTES + lane
            scale_at = row * SCALE_BYTES + lane // 16
        else:
            page_base = slot // page_size * page_size * SLOT_BYTES
            page_row = slot % page_size
            data_at = page_base + page_row * PAYLOAD_BYTES + lane
            scale_at = page_base + page_size * PAYLOAD_BYTES + page_row * SCALE_BYTES + lane // 16
        data_ptr = fx.recast_iter(fx.Uint8, fx.get_iter(payload))
        scale_ptr = fx.recast_iter(fx.Uint8, fx.get_iter(scales))
        fx.ptr_store(fx.Uint8(byte), data_ptr + data_at)
        if lane % 16 == 0:
            fx.ptr_store(fx.Uint8(exponent), scale_ptr + scale_at)
        if const_expr(ratio == 0):
            if lane == 0:
                weight = fx.Float32(projected_weights[row]) * eps_or_weight_scale
                out_weights[row] = fx.Float32(fx.BFloat16(weight))


@flyc.jit
def _launch(
    x: fx.Tensor, norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor,
    projected_weights: fx.Tensor, out_weights: fx.Tensor, payload: fx.Tensor, scales: fx.Tensor,
    rows: fx.Int32, eps_or_weight_scale: fx.Float32, ratio: Constexpr[int], heads: Constexpr[int],
    page_size: Constexpr[int], pos_words: Constexpr[int], loc_words: Constexpr[int], stream: fx.Stream,
):
    _pack(
        x, norm, freqs, positions, loc, projected_weights, out_weights, payload, scales,
        eps_or_weight_scale, ratio, heads, page_size, pos_words, loc_words,
    ).launch(grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream)


def queries(x, freqs, positions, raw_weights, weight_scale):
    rows, heads, _ = x.shape
    payload = torch.empty((rows * heads, PAYLOAD_BYTES), dtype=torch.int8, device=x.device)
    scale = torch.empty((rows * heads,), dtype=torch.int32, device=x.device)
    weights = torch.empty((rows, heads), dtype=torch.float32, device=x.device)
    _launch(
        x.view(-1), x.view(-1), freqs.view(-1), positions.view(torch.int32), positions.view(torch.int32),
        raw_weights.view(-1), weights.view(-1), payload.view(torch.uint8).view(-1), scale.view(torch.uint8),
        rows * heads, weight_scale, 0, heads, 0, positions.element_size() // 4, 1,
        torch.cuda.current_stream(x.device),
    )
    return payload, scale, weights


def store_keys(x, norm, eps, freqs, positions, locations, cache, ratio):
    raw = cache.view(torch.uint8).view(-1)
    _launch(
        x.view(-1), norm, freqs.view(-1), positions.view(torch.int32), locations.view(torch.int32),
        norm, norm, raw, raw, x.shape[0], eps, ratio, 1, cache.shape[1] // SLOT_BYTES,
        positions.element_size() // 4, locations.element_size() // 4, torch.cuda.current_stream(x.device),
    )
