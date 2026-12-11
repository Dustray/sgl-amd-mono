# SPDX-License-Identifier: Apache-2.0
"""Split-K sparse MLA over the DTK packed V4 sliding and compressed caches."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from .flydsl_front import HEAD_DIM
from .flydsl_kv import DATA_BYTES, NOPE, ROPE, SCALE_BYTES
from .flydsl_seam import THREADS, WAVE

CHUNK = 16
WAVES = THREADS // WAVE
MMA = 16
LDS_ROW = HEAD_DIM + 4
LOG2E = math.log2(math.e)
NEG = -1e30


@flyc.jit
def _e4m3(byte, exponent):
    """Unpack E4M3FN at one shared UE8M0 scale, returning a BF16 operand."""
    mantissa = byte & 7
    exp = (byte >> 3) & 15
    scale_code = (exponent == 0).select(fx.Int32(127), exponent)
    # Subnormals are mantissa * 2**-9; normal numbers have bias 7.
    denorm_scale = fx.Float32(arith.bitcast(T.f32, as_ir_value((scale_code - 9) << 23)))
    normal = fx.Float32(arith.bitcast(T.f32, as_ir_value(((exp + scale_code - 7) << 23) | (mantissa << 20))))
    magnitude = (exp == 0).select(fx.Float32(mantissa) * denorm_scale, normal)
    value = ((byte & 128) == 0).select(magnitude, -magnitude)
    return fx.BFloat16((exponent == 0).select(fx.Float32(0.0), value))


@flyc.jit
def _read_row(raw, rope, slot, lane, page_size, page_bytes):
    page = slot // page_size * page_bytes
    row = slot % page_size
    data = page + row * DATA_BYTES
    scales = page + page_size * DATA_BYTES + row * SCALE_BYTES
    values = []
    for tile_d in range_constexpr(NOPE // WAVE):
        col = tile_d * WAVE + lane
        byte = fx.Int32(fx.ptr_load(raw + data + col)) & 255
        exp = fx.Int32(fx.ptr_load(raw + scales + tile_d)) & 255
        values.append(_e4m3(byte, exp))
    values.append(fx.ptr_load(rope + (data + NOPE) // 2 + lane))
    return values


@flyc.jit
def _load_chunk(
    q_values, cache, ids, length, values, scores, start, tid, lane, scale,
    page_size, page_bytes, slots,
):
    raw = fx.recast_iter(fx.Int8, fx.get_iter(cache))
    rope = fx.recast_iter(fx.BFloat16, fx.get_iter(cache))
    for tile in range_constexpr(CHUNK // WAVES):
        key = tid // WAVE + tile * WAVES
        slot = fx.ptr_load(ids + start + key)
        valid = (start + key < length) & (slot >= 0) & (slot < slots)
        acc = fx.Float32(0.0)
        if valid:
            decoded = _read_row(raw, rope, slot, lane, page_size, page_bytes)
            for tile_d in range_constexpr(HEAD_DIM // WAVE):
                col = tile_d * WAVE + lane
                value = decoded[tile_d]
                fx.ptr_store(value, values + key * HEAD_DIM + col)
                acc = fmath.fma(q_values[tile_d], fx.Float32(value), acc)
        else:
            for tile_d in range_constexpr(HEAD_DIM // WAVE):
                fx.ptr_store(fx.BFloat16(0.0), values + key * HEAD_DIM + tile_d * WAVE + lane)
        for mask in (32, 16, 8, 4, 2, 1):
            acc = acc + acc.shuffle_xor(mask, WAVE)
        if lane == 0:
            fx.ptr_store(valid.select(acc * scale, fx.Float32(NEG)), scores + key)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _split_swa(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, scale: fx.Float32,
    heads: Constexpr[int], q_heads: Constexpr[int], swa_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    chunk = fx.block_idx.x
    head = fx.block_idx.y
    row = fx.block_idx.z
    tag = (row * heads + head) * swa_chunks + chunk
    start = chunk * CHUNK
    length = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(swa_len)) + row)
    ids = fx.recast_iter(fx.Int32, fx.get_iter(swa_ids)) + row * swa_chunks * CHUNK

    if start < length:
        smem = fx.SharedAllocator()
        values = smem.allocate(fx.Array[fx.BFloat16, CHUNK * HEAD_DIM]).peek().ptr
        scores = smem.allocate(fx.Array[fx.Float32, CHUNK]).peek().ptr
        probabilities = smem.allocate(fx.Array[fx.Float32, CHUNK]).peek().ptr
        q_values = [fx.Float32(q[(row * q_heads + head) * HEAD_DIM + d * WAVE + lane]) for d in range(HEAD_DIM // WAVE)]
        _load_chunk(q_values, swa, ids, length, values, scores, start, tid, lane, scale,
                    swa_page, swa_stride, swa_slots)
        gpu.barrier()

        # Each 16-lane group can do the same short reduction in a full wave.
        if tid < WAVE:
            score = fx.ptr_load(scores + tid % CHUNK)
            maximum = score
            for mask in (8, 4, 2, 1):
                maximum = maximum.maximumf(maximum.shuffle_xor(mask, WAVE))
            p = (score != fx.Float32(NEG)).select(fmath.exp2(score - maximum), fx.Float32(0.0))
            denom = p
            for mask in (8, 4, 2, 1):
                denom = denom + denom.shuffle_xor(mask, WAVE)
            if tid < CHUNK:
                fx.ptr_store(p, probabilities + tid)
            if tid == 0:
                stats[2 * tag] = maximum
                stats[2 * tag + 1] = denom
        gpu.barrier()

        for d in range_constexpr(HEAD_DIM // THREADS):
            col = tid + d * THREADS
            acc = fx.Float32(0.0)
            for key in range_constexpr(CHUNK):
                p = fx.ptr_load(probabilities + key)
                acc = fmath.fma(p, fx.Float32(fx.ptr_load(values + key * HEAD_DIM + col)), acc)
            parts[tag * HEAD_DIM + col] = acc
    elif tid == 0:
        stats[2 * tag] = fx.Float32(NEG)
        stats[2 * tag + 1] = fx.Float32(0.0)


@flyc.jit
def _gather(cache, ids, length, values, live, start, tid, lane, page_size, page_bytes, slots):
    raw = fx.recast_iter(fx.Int8, fx.get_iter(cache))
    rope = fx.recast_iter(fx.BFloat16, fx.get_iter(cache))
    for tile in range_constexpr(CHUNK // WAVES):
        key = tid // WAVE + tile * WAVES
        slot = fx.ptr_load(ids + start + key)
        valid = (start + key < length) & (slot >= 0) & (slot < slots)
        placeholder = valid.select(slot, fx.Int32(0))
        decoded = _read_row(raw, rope, placeholder, lane, page_size, page_bytes)
        for dim in range_constexpr(HEAD_DIM // WAVE):
            value = valid.select(decoded[dim], fx.BFloat16(0.0))
            fx.ptr_store(value, values + key * LDS_ROW + dim * WAVE + lane)
        if lane == 0:
            fx.ptr_store(fx.Int32(valid), live + key)


@flyc.jit
def _mma_bf16(a, b, c):
    return fx.Vector(rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [a, b, c]))


@flyc.jit
def _load_bf16x4(ptr):
    return fx.Vector.from_elements([fx.ptr_load(ptr + i) for i in range(4)], fx.BFloat16).bitcast(fx.Int16)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _split_tiled(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    extra: fx.Tensor, extra_ids: fx.Tensor, extra_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, scale: fx.Float32,
    heads: Constexpr[int], q_heads: Constexpr[int], swa_chunks: Constexpr[int], extra_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
    extra_page: Constexpr[int], extra_stride: Constexpr[int], extra_slots: Constexpr[int],
):
    smem = fx.SharedAllocator()
    _split_tiled_task(
        q, swa, swa_ids, swa_len, extra, extra_ids, extra_len, parts, stats, scale,
        heads, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
        extra_page, extra_stride, extra_slots, fx.block_idx.z, fx.block_idx.x, fx.block_idx.y * MMA,
        *_split_scratch(smem),
    )


def _split_scratch(smem):
    values = smem.allocate(fx.Array[fx.BFloat16, CHUNK * LDS_ROW]).peek().ptr
    live = smem.allocate(fx.Array[fx.Int32, CHUNK]).peek().ptr
    scores = smem.allocate(fx.Array[fx.Float32, MMA * CHUNK]).peek().ptr
    prob = smem.allocate(fx.Array[fx.BFloat16, MMA * CHUNK]).peek().ptr
    low = smem.allocate(fx.Array[fx.BFloat16, MMA * CHUNK]).peek().ptr
    return values, live, scores, prob, low


@flyc.jit
def _split_tiled_task(
    q, swa, swa_ids, swa_len, extra, extra_ids, extra_len, parts, stats, scale,
    heads, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
    extra_page, extra_stride, extra_slots, token, chunk, first_head, values, live, scores, prob, low,
):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    row = lane % MMA
    group = lane // MMA * 4
    head = first_head + row
    tag = (token * heads + head) * (swa_chunks + extra_chunks) + chunk

    swa_length = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(swa_len)) + token)
    extra_length = fx.Int32(0)
    if const_expr(extra_chunks != 0):
        extra_length = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(extra_len)) + token)
    is_swa = chunk < swa_chunks
    start = is_swa.select(chunk, chunk - swa_chunks) * CHUNK
    length = is_swa.select(swa_length, extra_length)

    if start < length:
        if is_swa:
            ids = fx.recast_iter(fx.Int32, fx.get_iter(swa_ids)) + token * swa_chunks * CHUNK
            _gather(swa, ids, length, values, live, start, tid, lane, swa_page, swa_stride, swa_slots)
        elif const_expr(extra_chunks != 0):
            ids = fx.recast_iter(fx.Int32, fx.get_iter(extra_ids)) + token * extra_chunks * CHUNK
            _gather(extra, ids, length, values, live, start, tid, lane, extra_page, extra_stride, extra_slots)
        gpu.barrier()

        if wave == 0:
            # One wave produces a tile of 16 keys by 16 heads. Each lane
            # holds four consecutive key scores for its head.
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            # The unused columns of the last head tile read a real head and
            # are discarded, so the input can also have exactly eight heads.
            q_head = (head < heads).select(head, fx.Int32(0))
            q_ptr = fx.get_iter(q) + (token * q_heads + q_head) * HEAD_DIM
            for d in range(HEAD_DIM // MMA):
                offset = d * MMA + group
                k_vec = _load_bf16x4(values + row * LDS_ROW + offset)
                q_vec = _load_bf16x4(q_ptr + offset)
                acc = _mma_bf16(k_vec, q_vec, acc)
            for i in range_constexpr(4):
                fx.ptr_store(acc[i] * scale, scores + row * CHUNK + group + i)
        gpu.barrier()

        key = tid % CHUNK
        score = fx.ptr_load(scores + tid)
        valid = fx.ptr_load(live + key) != 0
        score = valid.select(score, fx.Float32(NEG))
        maximum = score
        for mask in (8, 4, 2, 1):
            maximum = maximum.maximumf(maximum.shuffle_xor(mask, WAVE))
        p = valid.select(fmath.exp2(score - maximum), fx.Float32(0.0))
        p_hi = fx.BFloat16(p)
        fx.ptr_store(p_hi, prob + tid)
        fx.ptr_store(fx.BFloat16(p - fx.Float32(p_hi)), low + tid)
        denom = p
        for mask in (8, 4, 2, 1):
            denom = denom + denom.shuffle_xor(mask, WAVE)
        score_head = first_head + tid // CHUNK
        if key == 0 and score_head < heads:
            h_tag = (token * heads + score_head) * (swa_chunks + extra_chunks) + chunk
            stats[2 * h_tag] = maximum
            stats[2 * h_tag + 1] = denom
        gpu.barrier()

        p_offset = row * CHUNK + group
        p_vec = _load_bf16x4(prob + p_offset)
        p_low = _load_bf16x4(low + p_offset)
        for tile in range(HEAD_DIM // (MMA * WAVES)):
            dim_base = (tile * WAVES + wave) * MMA
            v = fx.Vector.from_elements([
                fx.ptr_load(values + (group + i) * LDS_ROW + dim_base + row) for i in range(4)
            ], fx.BFloat16).bitcast(fx.Int16)
            acc = _mma_bf16(v, p_vec, fx.Vector.filled(4, 0.0, fx.Float32))
            acc = _mma_bf16(v, p_low, acc)
            if head < heads:
                for i in range_constexpr(4):
                    parts[tag * HEAD_DIM + dim_base + group + i] = acc[i]
    elif tid < MMA and head < heads:
        stats[2 * tag] = fx.Float32(NEG)
        stats[2 * tag + 1] = fx.Float32(0.0)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _combine(
    parts: fx.Tensor, stats: fx.Tensor, sinks: fx.Tensor, out: fx.Tensor,
    freqs: fx.Tensor, positions: fx.Tensor, heads: Constexpr[int], chunks: Constexpr[int],
    inverse_rope: Constexpr[bool], pos_stride: Constexpr[int],
):
    smem = fx.SharedAllocator()
    weights = smem.allocate(fx.Array[fx.Float32, chunks]).peek().ptr
    result_scale = smem.allocate(fx.Array[fx.Float32, 1]).peek().ptr
    _combine_head(
        parts, stats, sinks, out, freqs, positions, heads, chunks, inverse_rope, pos_stride,
        fx.block_idx.x, fx.block_idx.z, weights, result_scale,
    )


@flyc.jit
def _combine_head(
    parts, stats, sinks, out, freqs, positions, heads, chunks, inverse_rope, pos_stride,
    head, token, weights, result_scale,
):
    out_head = token * heads + head
    tid = fx.thread_idx.x
    if tid < WAVE:
        tag = out_head * chunks + tid
        sink = fx.Float32(sinks[head]) * fx.Float32(LOG2E)
        maximum = fx.Float32(NEG)
        denom = fx.Float32(0.0)
        if tid < chunks:
            maximum = fx.Float32(stats[2 * tag])
            denom = fx.Float32(stats[2 * tag + 1])
        global_max = maximum.maximumf(sink)
        for mask in (32, 16, 8, 4, 2, 1):
            global_max = global_max.maximumf(global_max.shuffle_xor(mask, WAVE))
        weight = (denom > fx.Float32(0.0)).select(fmath.exp2(maximum - global_max), fx.Float32(0.0))
        if tid < chunks:
            fx.ptr_store(weight, weights + tid)
        total = denom * weight
        for mask in (32, 16, 8, 4, 2, 1):
            total = total + total.shuffle_xor(mask, WAVE)
        if tid == 0:
            normalizer = total + fmath.exp2(sink - global_max)
            recip = (normalizer > fx.Float32(0.0)).select(fx.Float32(1.0) / normalizer, fx.Float32(0.0))
            fx.ptr_store(recip, result_scale)
    gpu.barrier()
    inv = fx.ptr_load(result_scale)
    first = fx.Float32(0.0)
    second = fx.Float32(0.0)
    for chunk in range(chunks):
        weight = fx.ptr_load(weights + chunk)
        if weight != fx.Float32(0.0):
            base = (out_head * chunks + chunk) * HEAD_DIM + tid
            first = fmath.fma(fx.Float32(parts[base]), weight, first)
            second = fmath.fma(fx.Float32(parts[base + THREADS]), weight, second)
    out[out_head * HEAD_DIM + tid] = fx.BFloat16(first * inv)
    value = fx.BFloat16(second * inv)
    col = tid + THREADS
    if const_expr(inverse_rope):
        neighbor = fx.Float32(value).shuffle_xor(1, WAVE)
        if col >= NOPE:
            pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + token * pos_stride)
            pair = (col - NOPE) & -2
            cosine = fx.Float32(freqs[pos * ROPE + pair])
            sine = fx.Float32(freqs[pos * ROPE + pair + 1])
            sine = (col % 2 == 0).select(sine, -sine)
            value = fx.BFloat16(fmath.fma(fx.Float32(value), cosine, neighbor * sine))
    out[out_head * HEAD_DIM + col] = value


@flyc.jit
def _launch(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    extra: fx.Tensor, extra_ids: fx.Tensor, extra_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, sinks: fx.Tensor, out: fx.Tensor,
    freqs: fx.Tensor, positions: fx.Tensor, scale: fx.Float32,
    rows: Constexpr[int], heads: Constexpr[int], q_heads: Constexpr[int],
    swa_chunks: Constexpr[int], extra_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
    extra_page: Constexpr[int], extra_stride: Constexpr[int], extra_slots: Constexpr[int],
    inverse_rope: Constexpr[bool], pos_stride: Constexpr[int], stream: fx.Stream,
):
    chunks = swa_chunks + extra_chunks
    if const_expr(heads == 64 or extra_chunks != 0):
        _split_tiled(
            q, swa, swa_ids, swa_len, extra, extra_ids, extra_len, parts, stats, scale,
            heads, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
            extra_page, extra_stride, extra_slots,
        ).launch(grid=(chunks, (heads + MMA - 1) // MMA, rows), block=(THREADS, 1, 1), stream=stream)
    else:
        _split_swa(
            q, swa, swa_ids, swa_len, parts, stats, scale, heads, q_heads, swa_chunks, swa_page, swa_stride, swa_slots,
        ).launch(grid=(chunks, heads, rows), block=(THREADS, 1, 1), stream=stream)
    _combine(parts, stats, sinks, out, freqs, positions, heads, chunks, inverse_rope, pos_stride).launch(
        grid=(heads, 1, rows), block=(THREADS, 1, 1), stream=stream,
    )


def _cache_bytes(cache):
    pages, page_size = cache.shape[:2]
    stride = cache.stride(0)
    span = (pages - 1) * stride + page_size * (DATA_BYTES + SCALE_BYTES)
    return cache.view(torch.uint8).as_strided((span,), (1,)), (page_size, stride, pages * page_size)


def sparse_attention(
    q, heads, swa, swa_ids, swa_len, sink, scale, extra=None, extra_ids=None, extra_len=None, *, rope=None,
):
    """BF16 decode queries, with metadata and V4 caches owned by SGLang."""
    rows = q.shape[0]
    swa_chunks = swa_ids.numel() // (rows * CHUNK)
    extra_chunks = extra_ids.numel() // (rows * CHUNK) if extra is not None else 0
    chunks = swa_chunks + extra_chunks
    parts = torch.empty((rows * heads * chunks * HEAD_DIM,), device=q.device, dtype=torch.float32)
    stats = torch.empty((rows * heads * chunks * 2,), device=q.device, dtype=torch.float32)
    out = torch.empty((rows, heads, HEAD_DIM), device=q.device, dtype=q.dtype)
    swa, swa_geometry = _cache_bytes(swa)
    if extra is None:
        extra, extra_geometry = swa, swa_geometry
        extra_ids, extra_len = swa_ids, swa_len
    else:
        extra, extra_geometry = _cache_bytes(extra)
    freqs, positions = (sink, swa_len) if rope is None else rope
    _launch(
        q.view(-1), swa.view(torch.int16), swa_ids.view(-1), swa_len.view(-1),
        extra.view(torch.int16), extra_ids.view(-1), extra_len.view(-1),
        parts, stats, sink.view(-1), out.view(-1), freqs, positions.view(torch.int32), scale * LOG2E,
        rows, heads, q.shape[-2], swa_chunks, extra_chunks, *swa_geometry, *extra_geometry, rope is not None,
        positions.element_size() // 4,
        torch.cuda.current_stream(q.device),
    )
    return out
