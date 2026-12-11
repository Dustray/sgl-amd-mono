# SPDX-License-Identifier: Apache-2.0
"""Decode Engram history, table lookup and gating on gfx938."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_seam import HIDDEN, STREAMS, THREADS, WAVE

WAVES = THREADS // WAVE
TABLE_DIM = 256
SCALE_DIM = 32
NGRAM = 4
HASH_TABLES = 2
HASH_HEADS = 8
HASH_COLS = (NGRAM - 1) * HASH_HEADS


@flyc.kernel(known_block_size=[TABLE_DIM, 1, 1])
def _gather(
    ids: fx.Tensor, weight: fx.Tensor, scales: fx.Tensor, out: fx.Tensor, start: fx.Int32, count: fx.Int32,
):
    slot = fx.block_idx.x
    col = fx.thread_idx.x
    idx = fx.ptr_load(fx.recast_iter(fx.Int64, fx.get_iter(ids)) + slot) - fx.Int64(start)
    result = fx.BFloat16(0.0)
    if (idx >= fx.Int64(0)) & (idx < fx.Int64(count)):
        payload_base = fx.recast_iter(fx.Uint8, fx.get_iter(weight))
        exponent_base = fx.recast_iter(fx.Uint8, fx.get_iter(scales))
        payload_addr = fx.Int64(fx.ptrtoint(payload_base)) + idx * TABLE_DIM
        scale_addr = fx.Int64(fx.ptrtoint(exponent_base)) + idx * (TABLE_DIM // SCALE_DIM)
        payload = fx.inttoptr(payload_base.type, payload_addr)
        exponents = fx.inttoptr(exponent_base.type, scale_addr)
        byte = fx.Int32(fx.ptr_load(payload + col))
        # Mask the widened E8M0 byte before constructing the FP32 exponent.
        exponent = fx.Int32(fx.ptr_load(exponents + col // SCALE_DIM)) & 0xFF
        mantissa = byte & 7
        binary_exp = (byte >> 3) & 15
        bits = ((binary_exp + (127 - 7)) << 23) | (mantissa << 20)
        normal = fx.Float32(arith.bitcast(T.f32, as_ir_value(bits)))
        number = (binary_exp == 0).select(fx.Float32(mantissa) * fx.Float32(2.0 ** -9), normal)
        number = ((byte & 127) == 127).select(fx.Float32(float("nan")), number)
        number = ((byte & 128) != 0).select(-number, number)
        normal_scale = fx.Float32(arith.bitcast(T.f32, as_ir_value(exponent << 23)))
        scale = (exponent == 0).select(fx.Float32(2.0 ** -127), normal_scale)
        scale = (exponent == 255).select(fx.Float32(float("nan")), scale)
        result = fx.BFloat16(number * scale)
    out[slot * TABLE_DIM + col] = result


@flyc.jit
def _launch_gather(
    ids: fx.Tensor, weight: fx.Tensor, scales: fx.Tensor, out: fx.Tensor,
    rows: fx.Int32, start: fx.Int32, count: fx.Int32, stream: fx.Stream,
):
    _gather(ids, weight, scales, out, start, count).launch(grid=(rows, 1, 1), block=(TABLE_DIM, 1, 1), stream=stream)


def gather(ids, weight, scales, start):
    out = torch.empty((*ids.shape, TABLE_DIM), dtype=torch.bfloat16, device=ids.device)
    _launch_gather(
        ids.view(-1), weight.view(torch.uint8).view(-1), scales.view(torch.uint8).view(-1), out.view(-1),
        ids.numel(), start, weight.shape[0], torch.cuda.current_stream(ids.device),
    )
    return out


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _hash(
    ids: fx.Tensor, positions: fx.Tensor, slots: fx.Tensor, locations: fx.Tensor,
    history: fx.Tensor, token_map: fx.Tensor, multipliers: fx.Tensor, primes: fx.Tensor,
    offsets: fx.Tensor, out: fx.Tensor, pad: fx.Int64, pos_words: Constexpr[int], draft_width: Constexpr[int],
):
    row = fx.block_idx.x
    lane = fx.thread_idx.x
    slot_i64 = fx.recast_iter(fx.Int64, fx.get_iter(slots))
    slot = fx.Int32(fx.ptr_load(slot_i64 + row // draft_width))
    pos_i32 = fx.recast_iter(fx.Int32, fx.get_iter(positions))
    pos = fx.ptr_load(pos_i32 + row * pos_words)
    item = fx.recast_iter(fx.Int64, fx.get_iter(ids))
    current = fx.Int32(fx.ptr_load(item + row))
    saved = fx.recast_iter(fx.Int32, fx.get_iter(history)) + slot * (NGRAM - 1)
    tokens = [current]
    for i in range_constexpr(1, NGRAM):
        if const_expr(draft_width == 1):
            tokens.append(fx.ptr_load(saved + NGRAM - 1 - i))
        else:
            offset = row % draft_width
            in_request = offset >= i
            from_batch = fx.Int32(fx.ptr_load(item + in_request.select(row - i, row)))
            hist_col = in_request.select(fx.Int32(0), NGRAM - 1 - i + offset)
            tokens.append(in_request.select(from_batch, fx.ptr_load(saved + hist_col)))
    remap = fx.recast_iter(fx.Int64, fx.get_iter(token_map))
    mult = fx.recast_iter(fx.Int64, fx.get_iter(multipliers))
    bins = fx.recast_iter(fx.Int64, fx.get_iter(primes))
    ranges = fx.recast_iter(fx.Int64, fx.get_iter(offsets))
    hashes = fx.recast_iter(fx.Int64, fx.get_iter(out))
    if lane < HASH_TABLES * HASH_COLS:
        table = lane // HASH_COLS
        shift = lane % HASH_COLS // HASH_HEADS + 1
        rolling = fx.Int64(0)
        for i in range_constexpr(NGRAM):
            mapped = (pos < i).select(pad, fx.ptr_load(remap + tokens[i]))
            prod = mapped * fx.ptr_load(mult + table * NGRAM + i)
            rolling = rolling ^ (shift >= i).select(prod, fx.Int64(0))
        prime = fx.ptr_load(bins + lane)
        remainder = rolling % prime
        value = (remainder < fx.Int64(0)).select(remainder + prime, remainder) + fx.ptr_load(ranges + lane)
        fx.ptr_store(value, hashes + row * HASH_TABLES * HASH_COLS + lane)
    if const_expr(draft_width == 1):
        gpu.barrier()
        loc_i64 = fx.recast_iter(fx.Int64, fx.get_iter(locations))
        if (lane == 0) & (fx.ptr_load(loc_i64 + row) != fx.Int64(0)):
            for i in range_constexpr(NGRAM - 1):
                fx.ptr_store(tokens[NGRAM - 2 - i], saved + i)


@flyc.jit
def _launch_hash(
    ids: fx.Tensor, positions: fx.Tensor, slots: fx.Tensor, locations: fx.Tensor,
    history: fx.Tensor, token_map: fx.Tensor, multipliers: fx.Tensor, primes: fx.Tensor,
    offsets: fx.Tensor, out: fx.Tensor, pad: fx.Int64, rows: fx.Int32, pos_words: Constexpr[int],
    draft_width: Constexpr[int], stream: fx.Stream,
):
    _hash(
        ids, positions, slots, locations, history, token_map, multipliers, primes, offsets, out, pad, pos_words, draft_width,
    ).launch(grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream)


def hash_ids(ids, positions, slots, locations, history, token_map, multipliers, primes, offsets, pad, *, draft_width=1):
    rows = ids.numel()
    out = torch.empty((rows, HASH_TABLES, HASH_COLS), device=ids.device, dtype=torch.int64)
    _launch_hash(
        ids, positions.view(torch.int32), slots, locations, history.view(-1),
        token_map, multipliers.view(-1), primes.view(-1), offsets.view(-1), out.view(-1),
        pad, rows, positions.element_size() // 4, draft_width, torch.cuda.current_stream(ids.device),
    )
    return out


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _commit_drafts(history: fx.Tensor, ids: fx.Tensor, slots: fx.Tensor, lengths: fx.Tensor,
                   width: Constexpr[int], id_words: Constexpr[int], slot_words: Constexpr[int]):
    row = fx.block_idx.x
    if fx.thread_idx.x == 0:
        slot = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(slots)) + row * slot_words)
        commit = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(lengths)) + row)
        saved = fx.recast_iter(fx.Int32, fx.get_iter(history)) + slot * (NGRAM - 1)
        tokens = fx.recast_iter(fx.Int32, fx.get_iter(ids)) + row * width * id_words
        values = []
        for i in range_constexpr(NGRAM - 1):
            col = commit + i
            old = col < NGRAM - 1
            history_col = old.select(col, fx.Int32(0))
            token_col = old.select(fx.Int32(0), col - (NGRAM - 1))
            values.append(old.select(fx.ptr_load(saved + history_col), fx.ptr_load(tokens + token_col * id_words)))
        for i in range_constexpr(NGRAM - 1):
            fx.ptr_store(values[i], saved + i)


@flyc.jit
def _launch_commit_drafts(history: fx.Tensor, ids: fx.Tensor, slots: fx.Tensor, lengths: fx.Tensor,
                          rows: fx.Int32, width: Constexpr[int], id_words: Constexpr[int],
                          slot_words: Constexpr[int], stream: fx.Stream):
    _commit_drafts(history, ids, slots, lengths, width, id_words, slot_words).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def commit_drafts(history, ids, slots, lengths):
    _launch_commit_drafts(
        history.view(-1), ids.view(torch.int32).view(-1), slots.view(torch.int32), lengths,
        ids.shape[0], ids.shape[1], ids.element_size() // 4, slots.element_size() // 4,
        torch.cuda.current_stream(ids.device),
    )


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _gate(
    x: fx.Tensor, kv: fx.Tensor, q_weight: fx.Tensor, k_weight: fx.Tensor, out: fx.Tensor,
    eps: fx.Float32, clamp: fx.Float32,
):
    token = fx.block_idx.x
    stream = fx.block_idx.y
    tid = fx.thread_idx.x
    lane = tid % WAVE
    x_base = (token * STREAMS + stream) * HIDDEN
    kv_base = token * (STREAMS + 1) * HIDDEN
    weight_base = stream * HIDDEN
    norms_x = fx.Float32(0.0)
    norms_k = fx.Float32(0.0)
    dot = fx.Float32(0.0)
    for chunk in range(HIDDEN // THREADS):
        col = chunk * THREADS + tid
        a = fx.Float32(x[x_base + col])
        b = fx.Float32(kv[kv_base + stream * HIDDEN + col])
        w = fx.Float32(q_weight[weight_base + col]) * fx.Float32(k_weight[weight_base + col])
        norms_x = norms_x + a * a
        norms_k = norms_k + b * b
        dot = dot + (a * w) * b
    for step in (32, 16, 8, 4, 2, 1):
        norms_x = norms_x + norms_x.shuffle_xor(step, WAVE)
        norms_k = norms_k + norms_k.shuffle_xor(step, WAVE)
        dot = dot + dot.shuffle_xor(step, WAVE)
    lds = fx.SharedAllocator()
    partial = lds.allocate(fx.Array[fx.Float32, 3 * WAVES]).peek().ptr
    if lane == 0:
        fx.ptr_store(norms_x, partial + tid // WAVE)
        fx.ptr_store(norms_k, partial + WAVES + tid // WAVE)
        fx.ptr_store(dot, partial + 2 * WAVES + tid // WAVE)
    gpu.barrier()
    norm_x = fx.Float32(0.0)
    norm_k = fx.Float32(0.0)
    similarity = fx.Float32(0.0)
    for wave in range_constexpr(WAVES):
        norm_x = norm_x + fx.ptr_load(partial + wave)
        norm_k = norm_k + fx.ptr_load(partial + WAVES + wave)
        similarity = similarity + fx.ptr_load(partial + 2 * WAVES + wave)
    inv_size = fx.Float32(1.0 / HIDDEN)
    normalization = fmath.rsqrt(norm_x * inv_size + eps) * fmath.rsqrt(norm_k * inv_size + eps)
    score = similarity * normalization * fx.Float32(HIDDEN ** -0.5)
    absolute = fmath.sqrt(fmath.absf(score).maximumf(clamp))
    magnitude = fx.Int32(arith.bitcast(T.i32, as_ir_value(absolute)))
    sign = fx.Int32(arith.bitcast(T.i32, as_ir_value(score))) & fx.Int32(-(2**31))
    signed_root = fx.Float32(arith.bitcast(T.f32, as_ir_value(magnitude | sign)))
    gate = fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(-signed_root))
    for chunk in range(HIDDEN // THREADS):
        col = chunk * THREADS + tid
        a = fx.Float32(x[x_base + col])
        value = fx.Float32(kv[kv_base + STREAMS * HIDDEN + col])
        out[x_base + col] = fx.BFloat16(a + gate * value)


@flyc.jit
def _launch(
    x: fx.Tensor, kv: fx.Tensor, qw: fx.Tensor, kw: fx.Tensor, out: fx.Tensor,
    eps: fx.Float32, clamp: fx.Float32, rows: fx.Int32, stream: fx.Stream,
):
    _gate(x, kv, qw, kw, out, eps, clamp).launch(grid=(rows, STREAMS, 1), block=(THREADS, 1, 1), stream=stream)


def gate(x, kv, q_weight, k_weight, eps, clamp):
    out = torch.empty_like(x)
    _launch(
        x.view(-1), kv.view(-1), q_weight.view(-1), k_weight.view(-1), out.view(-1),
        eps, clamp, x.shape[0], torch.cuda.current_stream(x.device),
    )
    return out
