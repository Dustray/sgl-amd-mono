# SPDX-License-Identifier: Apache-2.0
"""FP4 paged indexer scores over the installed V4.1 index-K layout."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, gpu, range_constexpr

from .flydsl_attention import MMA, _mma_bf16
from .flydsl_seam import THREADS, WAVE

HEADS = 32
DIM = 128
PAGE = 64
PAYLOAD = DIM // 2
SCALES = DIM // 32


@flyc.jit
def _decode(code, scale):
    exponent = (code >> 1) & 3
    mantissa = code & 1
    power = (exponent == 0).select(fx.Int32(-1), exponent - 1)
    bits = ((scale + power) << 7) | ((exponent != 0).select(mantissa, fx.Int32(0)) << 6)
    bits = ((code & 7) == 0).select(fx.Int32(0), bits)
    return fx.Int16(bits | ((code & 8) << 12))


@flyc.jit
def _decode_quad(data, column, scale):
    first = fx.Int32(fx.ptr_load(data + column // 2)) & 255
    second = fx.Int32(fx.ptr_load(data + column // 2 + 1)) & 255
    return fx.Vector.from_elements([
        _decode(first & 15, scale), _decode(first >> 4, scale),
        _decode(second & 15, scale), _decode(second >> 4, scale),
    ], fx.Int16)


@flyc.jit
def _score_tile(q, qs, kv, weights, table, out, partials, token, start, length, pages, table_stride, width):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    col = lane % MMA
    sub_k = (lane // MMA) * 4
    split = wave // 2
    head = (wave % 2) * MMA + col
    key = start + col
    page = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(table)) + token * table_stride + key // PAGE)
    valid = (key < length) & (page >= 0) & (page < pages)
    safe_page = valid.select(page, fx.Int32(0))
    offset = safe_page * PAGE * (PAYLOAD + SCALES)
    data = fx.recast_iter(fx.Int8, fx.get_iter(kv)) + offset + key % PAGE * PAYLOAD
    scales = fx.recast_iter(fx.Int8, fx.get_iter(kv)) + offset + PAGE * PAYLOAD + key % PAGE * SCALES
    q_data = fx.recast_iter(fx.Int8, fx.get_iter(q)) + (token * HEADS + head) * PAYLOAD
    q_scale = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(qs)) + token * HEADS + head)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for tile in range_constexpr(DIM // (2 * MMA)):
        column = split * (DIM // 2) + tile * MMA + sub_k
        k_exp = fx.Int32(fx.ptr_load(scales + column // 32)) & 255
        q_exp = (q_scale >> (column // 32 * 8)) & 255
        acc = _mma_bf16(_decode_quad(data, column, k_exp), _decode_quad(q_data, column, q_exp), acc)

    base = (split * HEADS + head) * MMA + sub_k
    for i in range_constexpr(4):
        fx.ptr_store(acc[i], partials + base + i)
    gpu.barrier()
    if tid < WAVE:
        score = fx.Float32(0.0)
        for i in range_constexpr(HEADS // 4):
            h = tid // MMA * (HEADS // 4) + i
            first = fx.ptr_load(partials + h * MMA + col)
            second = fx.ptr_load(partials + (HEADS + h) * MMA + col)
            dot = (first + second).maximumf(fx.Float32(0.0))
            score = score + dot * fx.Float32(weights[token * HEADS + h])
        for step in (32, 16):
            score = score + score.shuffle_xor(step, WAVE)
        if tid < MMA:
            out[token * width + key] = valid.select(score, fx.Float32(float('-inf')))

@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _paged_index_scores(
    q: fx.Tensor, qs: fx.Tensor, kv: fx.Tensor, weights: fx.Tensor,
    lens: fx.Tensor, table: fx.Tensor, out: fx.Tensor,
    pages: Constexpr[int], table_stride: Constexpr[int], width: Constexpr[int],
):
    token = fx.block_idx.y
    length = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(lens)) + token)
    length = (length < width).select(length, fx.Int32(width))
    lds = fx.SharedAllocator()
    partials = lds.allocate(fx.Array[fx.Float32, 2 * HEADS * MMA]).peek().ptr
    start = fx.block_idx.x * MMA
    if start < length:
        _score_tile(q, qs, kv, weights, table, out, partials, token, start, length, pages, table_stride, width)
    elif fx.thread_idx.x < MMA:
        out[token * width + start + fx.thread_idx.x] = fx.Float32(float('-inf'))

@flyc.jit
def _launch(
    q: fx.Tensor, qs: fx.Tensor, kv: fx.Tensor, weights: fx.Tensor,
    lens: fx.Tensor, table: fx.Tensor, out: fx.Tensor,
    rows: Constexpr[int], pages: Constexpr[int], table_stride: Constexpr[int], width: Constexpr[int],
    stream: fx.Stream,
):
    _paged_index_scores(q, qs, kv, weights, lens, table, out, pages, table_stride, width).launch(
        grid=(width // MMA, rows, 1), block=(THREADS, 1, 1), stream=stream,
    )


def paged_scores(q, q_scales, kv, weights, lens, table, width):
    rows = q.shape[0]
    out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    _launch(
        q.view(-1), q_scales.view(-1), kv.view(-1), weights.view(-1), lens.view(-1),
        table.view(-1), out.view(-1), rows, kv.shape[0], table.shape[1], width,
        torch.cuda.current_stream(q.device),
    )
    return out
