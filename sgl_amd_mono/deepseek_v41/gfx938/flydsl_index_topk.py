# SPDX-License-Identifier: Apache-2.0
"""Top-512 selection and logical-to-physical page translation for decode."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr.typing import T, as_ir_value

THREADS = 256
WAVE = 64
TOP_K = 512


@flyc.jit
def _ordered_key(score):
    bits = fx.Int32(arith.bitcast(T.i32, as_ir_value(score)))
    # Keep both signed zeroes together at the selection cutoff.
    bits = (score == fx.Float32(0.0)).select(fx.Int32(0), bits)
    return fx.Uint32((bits < 0).select(bits ^ fx.Int32(-1), bits ^ fx.Int32(-2147483648)))


@flyc.jit
def _store_indices(table, pages, raw, col, out, page_size, has_raw):
    slot = fx.Int32(-1)
    if col >= 0:
        slot = fx.ptr_load(table + col // page_size) * page_size + col % page_size
    fx.ptr_store(slot, pages + out)
    if const_expr(has_raw):
        fx.ptr_store(col, raw + out)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _select(
    scores: fx.Tensor, lenses: fx.Tensor, table: fx.Tensor, pages: fx.Tensor, raw: fx.Tensor,
    width: Constexpr[int], score_stride: Constexpr[int], table_stride: Constexpr[int],
    page_stride: Constexpr[int], raw_stride: Constexpr[int], page_size: Constexpr[int],
    per_lane: Constexpr[int], has_raw: Constexpr[bool],
):
    row = fx.block_idx.x
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    length = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(lenses)) + row)
    table_ptr = fx.recast_iter(fx.Int32, fx.get_iter(table)) + row * table_stride
    page_ptr = fx.recast_iter(fx.Int32, fx.get_iter(pages)) + row * page_stride
    raw_ptr = fx.recast_iter(fx.Int32, fx.get_iter(raw)) + row * raw_stride
    lds = fx.SharedAllocator()
    totals = lds.allocate(fx.Array[fx.Int32, THREADS // WAVE]).peek().ptr
    if length <= TOP_K:
        for i in range_constexpr(TOP_K // THREADS):
            out = tid + i * THREADS
            col = (out < length).select(out, fx.Int32(-1))
            _store_indices(table_ptr, page_ptr, raw_ptr, col, out, page_size, has_raw)
    else:
        keys = []
        base = tid * per_lane
        for i in range_constexpr(per_lane):
            col = base + i
            key = fx.Uint32(0)
            if (col < length) & (col < width):
                key = _ordered_key(fx.Float32(scores[row * score_stride + col]))
            keys.append(key)

        low = fx.Uint32(0)
        for step in range(32):
            probe = low | (fx.Uint32(1) << fx.Uint32(31 - step))
            count = fx.Int32(0)
            for i in range_constexpr(per_lane):
                count = count + fx.Int32(keys[i] >= probe)
            for distance in (32, 16, 8, 4, 2, 1):
                count = count + count.shuffle_xor(distance, WAVE)
            if lane == 0:
                fx.ptr_store(count, totals + wave)
            gpu.barrier()
            grid_count = fx.Int32(0)
            for group in range_constexpr(THREADS // WAVE):
                grid_count = grid_count + fx.ptr_load(totals + group)
            low = (grid_count >= TOP_K).select(probe, low)
            gpu.barrier()

        # Prefix sums of the counts above and equal to the cutoff. Both counts
        # fit in their own 16-bit field, including across all four waves.
        counts = fx.Int32(0)
        for i in range_constexpr(per_lane):
            counts = counts + (fx.Int32(keys[i] > low) << 16) + fx.Int32(keys[i] == low)
        preceding = fx.Int32(0)
        for distance in (1, 2, 4, 8, 16, 32):
            other = counts.shuffle_xor(distance, WAVE)
            preceding = preceding + ((lane & distance) != 0).select(other, fx.Int32(0))
            counts = counts + other
        if lane == 0:
            fx.ptr_store(counts, totals + wave)
        gpu.barrier()
        all_counts = fx.Int32(0)
        for group in range_constexpr(THREADS // WAVE):
            part = fx.ptr_load(totals + group)
            preceding = preceding + (wave > group).select(part, fx.Int32(0))
            all_counts = all_counts + part
        next_high = preceding >> 16
        next_tied = (all_counts >> 16) + (preceding & 0xffff)
        for i in range_constexpr(per_lane):
            col = base + i
            if keys[i] > low:
                _store_indices(table_ptr, page_ptr, raw_ptr, col, next_high, page_size, has_raw)
                next_high = next_high + 1
            if (keys[i] == low) & (next_tied < TOP_K):
                _store_indices(table_ptr, page_ptr, raw_ptr, col, next_tied, page_size, has_raw)
                next_tied = next_tied + 1


@flyc.jit
def _launch(
    scores: fx.Tensor, lenses: fx.Tensor, table: fx.Tensor, pages: fx.Tensor, raw: fx.Tensor,
    rows: fx.Int32, width: Constexpr[int], score_stride: Constexpr[int], table_stride: Constexpr[int],
    page_stride: Constexpr[int], raw_stride: Constexpr[int], page_size: Constexpr[int],
    per_lane: Constexpr[int], has_raw: Constexpr[bool], stream: fx.Stream,
):
    _select(
        scores, lenses, table, pages, raw, width, score_stride, table_stride, page_stride,
        raw_stride, page_size, per_lane, has_raw,
    ).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream)


def _flat(tensor):
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[1]
    return tensor.as_strided((span,), (1,))


def select_paged(scores, lengths, page_table, pages, raw, page_size):
    rows, width = scores.shape
    _launch(
        _flat(scores), lengths.view(-1), _flat(page_table), _flat(pages), _flat(raw if raw is not None else pages),
        rows, width, scores.stride(0), page_table.stride(0), pages.stride(0),
        raw.stride(0) if raw is not None else pages.stride(0), page_size,
        (width + THREADS - 1) // THREADS, raw is not None, torch.cuda.current_stream(scores.device),
    )
