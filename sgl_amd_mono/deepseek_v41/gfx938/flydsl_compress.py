# SPDX-License-Identifier: Apache-2.0
"""Decode C1/C2 pooling and the gfx938 paged compressed-KV store."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_kv import DATA_BYTES, FP8_MAX, HEAD_DIM, NOPE, ROPE, SCALE_BYTES, WAVE, _fp8_byte

NORM_LANES = 32


@flyc.jit
def _metadata(tensor, row, words):
    return fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(tensor)) + row * words)


@flyc.jit
def _fake_fp4(value, scale):
    bounded = _min((value / scale).maximumf(fx.Float32(-6.0)), fx.Float32(6.0))
    magnitude = fmath.absf(bounded)
    step = (magnitude < fx.Float32(4.0)).select(fx.Float32(1.0), fx.Float32(2.0))
    step = (magnitude < fx.Float32(2.0)).select(fx.Float32(0.5), step)
    return fmath.copysign(fmath.roundeven(magnitude / step) * step, bounded) * scale


@flyc.jit
def _min(left, right):
    return fx.Float32(arith.minimumf(as_ir_value(left), as_ir_value(right)))


@flyc.jit
def _amax(values, lanes):
    maximum = fx.Float32(0.0)
    for i in range_constexpr(len(values)):
        maximum = maximum.maximumf(fmath.absf(values[i]))
    for distance in (16, 8, 4, 2, 1):
        if const_expr(distance < lanes):
            maximum = maximum.maximumf(maximum.shuffle_xor(distance, WAVE))
    return maximum


@flyc.jit
def _store_row(values, freqs, cache, slot, pos, page_size, page_bytes, elements):
    lane = fx.thread_idx.x
    col = lane * elements
    rotated = []
    for pair in range_constexpr(elements // 2):
        real, imag = values[pair * 2], values[pair * 2 + 1]
        if col >= NOPE:
            freq = pos * ROPE + col - NOPE
            cosine = fx.Float32(freqs[freq + pair * 2])
            sine = fx.Float32(freqs[freq + pair * 2 + 1])
            rr = fx.Float32(fx.BFloat16(fmath.fma(real, cosine, -imag * sine)))
            imag = fx.Float32(fx.BFloat16(fmath.fma(real, sine, imag * cosine)))
            real = rr
        rotated.append(real)
        rotated.append(imag)
    maximum = _amax(rotated, 16 // elements)
    scale = _min((maximum * fx.Float32(1.0 / 6.0)).maximumf(fx.Float32(2.0 ** -9)), fx.Float32(448.0))
    bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(scale)))
    rounded = (bits + 0x7ffff + ((bits >> 20) & 1)) & fx.Int32(-1048576)
    scale = fx.Float32(arith.bitcast(T.f32, as_ir_value(rounded)))
    quantized = [_fake_fp4(rotated[i], scale) for i in range_constexpr(elements)]

    base = slot // page_size * page_bytes
    page_row = slot % page_size
    offset = base + page_row * DATA_BYTES
    if col >= NOPE:
        ptr = fx.recast_iter(fx.BFloat16, fx.get_iter(cache)) + (offset + NOPE) // 2 + col - NOPE
        for i in range_constexpr(elements):
            fx.ptr_store(fx.BFloat16(quantized[i]), ptr + i)
    else:
        maximum = _amax(quantized, 64 // elements)
        scale = maximum.maximumf(fx.Float32(1e-4)) * fx.Float32(1.0 / FP8_MAX)
        bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(scale)))
        exponent = (bits >> 23) + fx.Int32((bits & 0x7fffff) != 0)
        inv = fx.Float32(arith.bitcast(T.f32, as_ir_value((254 - exponent) << 23)))
        ptr = fx.recast_iter(fx.Int16, fx.get_iter(cache)) + (offset + col) // 2
        for i in range_constexpr(elements // 2):
            packed = _fp8_byte(quantized[i * 2] * inv) | (_fp8_byte(quantized[i * 2 + 1] * inv) << 8)
            fx.ptr_store(fx.Int16(packed), ptr + i)
        if col % 64 == 0:
            scales = fx.recast_iter(fx.Uint8, fx.get_iter(cache)) + base + page_size * DATA_BYTES
            fx.ptr_store(fx.Uint8(exponent), scales + page_row * SCALE_BYTES + col // 64)


@flyc.kernel
def _pool_norm_store(
    projected: fx.Tensor, state: fx.Tensor, weight: fx.Tensor, positions: fx.Tensor,
    requests: fx.Tensor, locations: fx.Tensor, freqs: fx.Tensor, cache: fx.Tensor, latent: fx.Tensor,
    eps: fx.Float32, ratio: Constexpr[int], ring_size: Constexpr[int],
    page_size: Constexpr[int], page_bytes: Constexpr[int], elements: Constexpr[int],
    pos_words: Constexpr[int], req_words: Constexpr[int], loc_words: Constexpr[int], draft_len: Constexpr[int],
):
    token = fx.block_idx.x
    lane = fx.thread_idx.x
    col = lane * elements
    pos = _metadata(positions, token, pos_words)
    loc = _metadata(locations, token, loc_words)
    lds = fx.SharedAllocator()
    sums = lds.allocate(fx.Array[fx.Float32, HEAD_DIM // elements // NORM_LANES]).peek().ptr

    commit = fx.Boolean(True)
    src = token * HEAD_DIM * ratio + col
    if const_expr(ratio == 2):
        commit = (loc > 0) & ((pos & 1) != 0)
    if commit:
        if const_expr(ratio == 1):
            values = [fx.Float32(projected[src + i]) for i in range_constexpr(elements)]
        else:
            req = _metadata(requests, token, req_words)
            old = (req * ring_size + (pos - 1) % ring_size) * (HEAD_DIM * 2) + col
            values = []
            for i in range_constexpr(elements):
                prior_value = fx.Float32(0.0)
                prior_score = fx.Float32(0.0)
                if const_expr(draft_len > 1):
                    # The ring may still be getting the preceding row's write.
                    if token % draft_len == 0:
                        prior_value = fx.Float32(state[old + i])
                        prior_score = fx.Float32(state[old + HEAD_DIM + i])
                    else:
                        prior_value = fx.Float32(projected[src - 2 * HEAD_DIM + i])
                        prior_score = fx.Float32(projected[src - HEAD_DIM + i])
                else:
                    prior_value = fx.Float32(state[old + i])
                    prior_score = fx.Float32(state[old + HEAD_DIM + i])
                delta = prior_score - fx.Float32(projected[src + HEAD_DIM + i])
                decay = fmath.exp(-fmath.absf(delta))
                old_weight = (delta > fx.Float32(0.0)).select(fx.Float32(1.0), decay)
                new_weight = (delta > fx.Float32(0.0)).select(decay, fx.Float32(1.0))
                pooled = fmath.fma(
                    prior_value, old_weight, fx.Float32(projected[src + i]) * new_weight,
                ) / (fx.Float32(1.0) + decay)
                values.append(fx.Float32(fx.BFloat16(pooled)))

        squares = fx.Float32(0.0)
        for i in range_constexpr(elements):
            squares = fmath.fma(values[i], values[i], squares)
        for distance in (16, 8, 4, 2, 1):
            squares = squares + squares.shuffle_xor(distance, WAVE)
        if lane % NORM_LANES == 0:
            fx.ptr_store(squares, sums + lane // NORM_LANES)
        gpu.barrier()
        total = fx.Float32(0.0)
        for i in range_constexpr(HEAD_DIM // elements // NORM_LANES):
            total = total + fx.ptr_load(sums + i)
        inv = fmath.rsqrt(total * fx.Float32(1.0 / HEAD_DIM) + eps)
        normalized = []
        for i in range_constexpr(elements):
            normed = fx.BFloat16(values[i] * inv * fx.Float32(weight[col + i]))
            normalized.append(fx.Float32(normed))
            latent[token * HEAD_DIM + col + i] = normed
        if loc > 0:
            _store_row(normalized, freqs, cache, loc // ratio, pos - (ratio - 1), page_size, page_bytes, elements)
    else:
        for i in range_constexpr(elements):
            latent[token * HEAD_DIM + col + i] = fx.BFloat16(0.0)
        if const_expr(ratio == 2):
            if loc > 0:
                req = _metadata(requests, token, req_words)
                dst = (req * ring_size + pos % ring_size) * (HEAD_DIM * 2) + col
                for i in range_constexpr(elements):
                    state[dst + i] = projected[src + i]
                    state[dst + HEAD_DIM + i] = projected[src + HEAD_DIM + i]


@flyc.jit
def _launch(
    projected: fx.Tensor, state: fx.Tensor, weight: fx.Tensor, positions: fx.Tensor,
    requests: fx.Tensor, locations: fx.Tensor, freqs: fx.Tensor, cache: fx.Tensor, latent: fx.Tensor,
    rows: fx.Int32, eps: fx.Float32, ratio: Constexpr[int], ring_size: Constexpr[int],
    page_size: Constexpr[int], page_bytes: Constexpr[int],
    pos_words: Constexpr[int], req_words: Constexpr[int], loc_words: Constexpr[int], draft_len: Constexpr[int],
    stream: fx.Stream,
):
    _pool_norm_store(
        projected, state, weight, positions, requests, locations, freqs, cache, latent, eps,
        ratio, ring_size, page_size, page_bytes, ratio * 2, pos_words, req_words, loc_words, draft_len,
    ).launch(grid=(rows, 1, 1), block=(HEAD_DIM // (ratio * 2), 1, 1), stream=stream)


def pool_norm_store(
    projected, state, weight, positions, requests, locations, freqs, cache, eps, page_size, ring_size, *, draft_len=1,
):
    rows = projected.shape[0]
    ratio = projected.shape[1] // HEAD_DIM
    latent = torch.empty((rows, HEAD_DIM), device=projected.device, dtype=torch.bfloat16)
    _launch(
        projected.view(-1), weight if state is None else state.view(-1), weight,
        positions.view(torch.int32), requests.view(torch.int32), locations.view(torch.int32),
        freqs.view(-1), cache.view(torch.int16).view(-1), latent.view(-1), rows, eps,
        ratio, ring_size, page_size, cache.shape[-1],
        positions.element_size() // 4, requests.element_size() // 4, locations.element_size() // 4, draft_len,
        torch.cuda.current_stream(projected.device),
    )
    return latent
