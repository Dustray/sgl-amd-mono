# SPDX-License-Identifier: Apache-2.0
"""Single-launch DP attention front for channel W8A8 DeepSeek V4.1."""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr

from .flydsl_front import (
    HEAD_DIM, HIDDEN, MMAC_COLUMNS, Q_RANK, QKV_ROWS, THREADS,
    _int8_dot_tile, _normalize, _quantize_row,
)
from .flydsl_index_pack import DIM as INDEX_DIM, PAYLOAD_BYTES, pack_row
from .flydsl_kv import ROPE, _expand_query_tile, _store_swa
from .flydsl_layer_sync import K1_FAILURE, phase_barrier
from .flydsl_output import bf16_dot_tile
from .flydsl_seam import STREAMS, _combine_norm_row, _post_combine_norm_row, combine_norm, post_combine_norm


HEADS = 64
CHANNELS = HEADS * HEAD_DIM
QKV_TILES = QKV_ROWS // MMAC_COLUMNS
QKV_SPLITS = 2
QKV_STEPS = HIDDEN // (32 * QKV_SPLITS)
MAX_ROWS = 12
INDEX_HEADS = 32
INDEX_WIDTH = INDEX_HEADS * INDEX_DIM
WAVE = 64
WAVES = THREADS // WAVE
PHASES = 4


@flyc.jit
def _project_qkv(x8, weight, partials, rows, bid):
    split = bid // QKV_TILES
    tile = bid % QKV_TILES
    acc, col, row_group = _int8_dot_tile(
        x8, weight, rows, QKV_ROWS, HIDDEN, tile, split * QKV_STEPS, QKV_STEPS,
    )
    for part in range_constexpr(4):
        row = row_group + part * 4
        if row < rows:
            partials[(split * rows + row) * QKV_ROWS + col] = acc[part]


@flyc.jit
def _prepare(lds, partials, x_scale, qkv_scale, q_norm, q_normed, packed, scale, kv_norm,
             freqs, positions, loc, cache, q_eps, kv_eps, rows, page_size, page_bytes, pos_stride, row):
    tid = fx.thread_idx.x
    qkv = lds.allocate(fx.Array[fx.BFloat16, QKV_ROWS]).peek().ptr
    partial_ptr = fx.recast_iter(fx.Int32, fx.get_iter(partials))
    for col in range(tid, QKV_ROWS, THREADS):
        total = fx.ptr_load(partial_ptr + row * QKV_ROWS + col)
        for split in range_constexpr(1, QKV_SPLITS):
            total = total + fx.ptr_load(partial_ptr + (split * rows + row) * QKV_ROWS + col)
        value = fx.Float32(fx.Int32(total)) * fx.Float32(x_scale[row]) * fx.Float32(qkv_scale[col])
        fx.ptr_store(fx.BFloat16(value), qkv + col)
    gpu.barrier()
    normed = _normalize(lds, qkv, q_norm, q_normed, q_eps, Q_RANK, tid, row * Q_RANK, True)
    q_scale = _quantize_row(lds, normed, fx.get_iter(packed) + row * (Q_RANK // 4), Q_RANK)
    if tid == 0:
        scale[row] = q_scale
    pos = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(positions)) + row * pos_stride)
    _store_swa(
        lds, qkv + Q_RANK, kv_norm, freqs, loc, cache, kv_eps,
        page_size, page_bytes, tid, tid * 2, pos * ROPE, row,
    )


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _k1(
    x: fx.Tensor, wqkv: fx.Tensor, qkv_scale: fx.Tensor, wq: fx.Tensor, sq: fx.Tensor,
    q_norm: fx.Tensor, kv_norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor,
    cache: fx.Tensor, q_normed: fx.Tensor, out: fx.Tensor, x8: fx.Tensor, x_scale: fx.Tensor,
    partials: fx.Tensor, packed: fx.Tensor, scale: fx.Tensor, state: fx.Tensor, peer_failure: fx.Tensor,
    streams: fx.Tensor, pre: fx.Tensor, mhc_norm: fx.Tensor, updated: fx.Tensor,
    y: fx.Tensor, post: fx.Tensor, comb: fx.Tensor,
    index_w: fx.Tensor, index_w_scale: fx.Tensor, x_words_for_index: fx.Tensor,
    index_head_w: fx.Tensor, index_pos: fx.Tensor,
    index_q: fx.Tensor, index_heads: fx.Tensor, index_fp4: fx.Tensor, index_sf: fx.Tensor, index_weights: fx.Tensor,
    q_eps: fx.Float32, kv_eps: fx.Float32, mhc_eps: fx.Float32, deadline: fx.Int64, index_scale: fx.Float32,
    rows: Constexpr[int], page_size: Constexpr[int], page_bytes: Constexpr[int],
    pos_stride: Constexpr[int], blocks: Constexpr[int], mhc_mode: Constexpr[int], has_pre: Constexpr[bool],
    has_index: Constexpr[bool], index_pos_stride: Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    lds = fx.SharedAllocator()
    status = lds.allocate(fx.Array[fx.Int32, 1]).peek().ptr

    if bid < rows:
        if const_expr(mhc_mode == 2):
            x_ptr = _post_combine_norm_row(
                lds, y, streams, pre, post, comb, mhc_norm, updated, x, mhc_eps, bid, True, True,
            )
        elif const_expr(mhc_mode == 1):
            x_ptr = _combine_norm_row(lds, streams, pre, mhc_norm, x, mhc_eps, bid, has_pre, STREAMS, True)
        else:
            x_ptr = fx.get_iter(x) + bid * HIDDEN
        x_words = fx.get_iter(x8) + bid * (HIDDEN // 4)
        x_quant_scale = _quantize_row(lds, x_ptr, x_words, HIDDEN)
        if tid == 0:
            x_scale[bid] = x_quant_scale
    ready = phase_barrier(state, status, 0, blocks, deadline, peer_failure, K1_FAILURE, PHASES)

    if ready:
        if bid < QKV_TILES * QKV_SPLITS:
            _project_qkv(x8, wqkv, partials, rows, bid)
    ready = phase_barrier(state, status, 1, blocks, deadline, peer_failure, K1_FAILURE, PHASES)

    if bid < rows:
        if ready:
            _prepare(lds, partials, x_scale, qkv_scale, q_norm, q_normed, packed, scale, kv_norm,
                     freqs, positions, loc, cache, q_eps, kv_eps, rows, page_size, page_bytes, pos_stride, bid)
        else:
            for col in range(tid, Q_RANK, THREADS):
                q_normed[bid * Q_RANK + col] = fx.BFloat16(0.0)
    ready = phase_barrier(state, status, 2, blocks, deadline, peer_failure, K1_FAILURE, PHASES)

    if ready:
        for tile in range(bid, CHANNELS // MMAC_COLUMNS, blocks):
            _expand_query_tile(packed, scale, wq, sq, out, freqs, positions, CHANNELS, rows, pos_stride, tile)
    else:
        # The serving runner raises after replay. The intervening graph
        # operators still need finite inputs and untouched cache slots.
        for index in range(bid * THREADS + tid, rows * CHANNELS, blocks * THREADS):
            out[index] = fx.BFloat16(0.0)
    if const_expr(has_index):
        if ready:
            for tile in range(bid, INDEX_WIDTH // MMAC_COLUMNS, blocks):
                _project_index_query(packed, scale, index_w, index_w_scale, index_q, rows, tile)
            for tile in range(bid, INDEX_HEADS // WAVES, blocks):
                bf16_dot_tile(x_words_for_index, index_head_w, index_heads, rows, 1, HIDDEN, INDEX_HEADS, tile)
        ready = phase_barrier(state, status, 3, blocks, deadline, peer_failure, K1_FAILURE, PHASES)
        if ready:
            for tile in range(bid, rows * INDEX_HEADS // WAVES, blocks):
                pack_row(
                    index_q, index_heads, freqs, index_pos, index_pos, index_heads, index_weights,
                    index_fp4, index_sf, index_scale, 0, INDEX_HEADS, 0, index_pos_stride, 1,
                    tile * WAVES + tid // WAVE, tid % WAVE,
                )
        else:
            for index in range(bid * THREADS + tid, rows * INDEX_HEADS * PAYLOAD_BYTES, blocks * THREADS):
                index_fp4[index] = fx.Uint8(0)
            for index in range(bid * THREADS + tid, rows * INDEX_HEADS, blocks * THREADS):
                index_weights[index] = fx.Float32(0.0)
                for scale_byte in range_constexpr(4):
                    index_sf[index * 4 + scale_byte] = fx.Uint8(127)


@flyc.jit
def _project_index_query(packed, token_scale, weight, weight_scale, out, rows, tile):
    accum, col, group = _int8_dot_tile(
        packed, weight, rows, INDEX_WIDTH, Q_RANK, tile, 0, Q_RANK // 32,
    )
    for element in range_constexpr(4):
        row = group + element * 4
        if row < rows:
            value = fx.Float32(accum[element]) * fx.Float32(token_scale[row]) * fx.Float32(weight_scale[col])
            out[row * INDEX_WIDTH + col] = fx.BFloat16(value)


@flyc.jit
def _launch(
    x: fx.Tensor, wqkv: fx.Tensor, qkv_scale: fx.Tensor, wq: fx.Tensor, sq: fx.Tensor,
    q_norm: fx.Tensor, kv_norm: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor, loc: fx.Tensor,
    cache: fx.Tensor, q_normed: fx.Tensor, out: fx.Tensor, x8: fx.Tensor, x_scale: fx.Tensor,
    partials: fx.Tensor, packed: fx.Tensor, scale: fx.Tensor, state: fx.Tensor, peer_failure: fx.Tensor,
    streams: fx.Tensor, pre: fx.Tensor, mhc_norm: fx.Tensor, updated: fx.Tensor,
    y: fx.Tensor, post: fx.Tensor, comb: fx.Tensor,
    index_w: fx.Tensor, index_w_scale: fx.Tensor, x_words_for_index: fx.Tensor,
    index_head_w: fx.Tensor, index_pos: fx.Tensor,
    index_q: fx.Tensor, index_heads: fx.Tensor, index_fp4: fx.Tensor, index_sf: fx.Tensor, index_weights: fx.Tensor,
    q_eps: fx.Float32, kv_eps: fx.Float32, mhc_eps: fx.Float32, deadline: fx.Int64, index_scale: fx.Float32,
    rows: Constexpr[int], page_size: Constexpr[int], page_bytes: Constexpr[int],
    pos_stride: Constexpr[int], blocks: Constexpr[int], mhc_mode: Constexpr[int], has_pre: Constexpr[bool],
    has_index: Constexpr[bool], index_pos_stride: Constexpr[int],
    stream: fx.Stream,
):
    _k1(
        x, wqkv, qkv_scale, wq, sq, q_norm, kv_norm, freqs, positions, loc, cache, q_normed, out,
        x8, x_scale, partials, packed, scale, state, peer_failure, streams, pre, mhc_norm, updated, y, post, comb,
        index_w, index_w_scale, x_words_for_index, index_head_w, index_pos,
        index_q, index_heads, index_fp4, index_sf, index_weights,
        q_eps, kv_eps, mhc_eps, deadline, index_scale,
        rows, page_size, page_bytes, pos_stride, blocks, mhc_mode, has_pre, has_index, index_pos_stride,
    ).launch(grid=(blocks, 1, 1), block=(THREADS, 1, 1), stream=stream)


class K1Seam(NamedTuple):
    residual: torch.Tensor
    pre: torch.Tensor | None
    norm: torch.Tensor
    eps: float
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    updated: torch.Tensor | None = None

    def materialize(self, x):
        if self.pending is None:
            combine_norm(self.residual, self.pre, self.norm, self.eps, out=x)
        else:
            y, post, comb = self.pending
            post_combine_norm(
                y, self.residual, self.pre, post, comb, self.norm, self.eps, updated=self.updated, normalized=x,
            )


class IndexWeights(NamedTuple):
    query: torch.Tensor
    query_scale: torch.Tensor
    heads: torch.Tensor
    scale: float


class IndexQuery(NamedTuple):
    hidden: torch.Tensor
    q_lora: torch.Tensor
    positions: torch.Tensor
    query: torch.Tensor
    heads: torch.Tensor
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class K1Workspace:
    """One ordered stream's scratch and sticky error for the captured layer launches."""

    def __init__(self, device, *, blocks=128, timeout=0.25, peer_failure=None):
        if blocks not in (64, 128, 256):
            raise ValueError("gfx938 K1 requires 64, 128 or 256 workgroups")
        self.blocks = blocks
        self.deadline = int(100_000_000 * timeout)
        self.state = torch.zeros(PHASES + 1, dtype=torch.int32, device=device)
        self.error = self.state[-1]
        self.peer_failure = torch.zeros(1, dtype=torch.int32, device=device) if peer_failure is None else peer_failure
        self.x8 = torch.empty(MAX_ROWS * (HIDDEN // 4), dtype=torch.int32, device=device)
        self.x_scale = torch.empty(MAX_ROWS, dtype=torch.float32, device=device)
        self.partials = torch.empty(QKV_SPLITS * MAX_ROWS * QKV_ROWS, dtype=torch.int32, device=device)
        self.packed = torch.empty(MAX_ROWS * (Q_RANK // 4), dtype=torch.int32, device=device)
        self.scale = torch.empty(MAX_ROWS, dtype=torch.float32, device=device)

    def forward(self, x, wqkv, qkv_scale, q_norm, wq, sq, kv_norm, out,
                freqs, positions, loc, cache, page_size, q_eps, kv_eps, *, seam=None, index=None):
        rows = x.shape[0]
        if x.shape != (rows, HIDDEN) or not 0 < rows <= MAX_ROWS:
            raise ValueError("gfx938 K1 input exceeds the decode workspace")
        q_normed = torch.empty((rows, Q_RANK), dtype=x.dtype, device=x.device)
        if out is None:
            out = torch.empty((rows, HEADS, HEAD_DIM), dtype=x.dtype, device=x.device)
        unused = x.view(-1)
        mode = 0
        mhc_eps = 0.0
        has_pre = False
        streams, pre, mhc_norm, updated, y, post, comb = (unused,) * 7
        if seam is not None:
            mode = 1
            streams, mhc_norm, mhc_eps = seam.residual.view(-1), seam.norm, seam.eps
            has_pre = seam.pre is not None
            if has_pre:
                pre = seam.pre.view(-1)
            if seam.pending is not None:
                mode = 2
                updated = seam.updated.view(-1)
                y, post, comb = (t.view(-1) for t in seam.pending)
        index_query = None
        index_args = (unused,) * 10
        index_scale, index_pos_stride = 0.0, 1
        if index is not None:
            trained, index_pos = index
            query = x.new_empty((rows, INDEX_WIDTH))
            heads = x.new_empty((rows, INDEX_HEADS))
            payload = x.new_empty((rows * INDEX_HEADS, PAYLOAD_BYTES), dtype=torch.int8)
            scales = x.new_empty((rows * INDEX_HEADS,), dtype=torch.int32)
            weights = x.new_empty((rows, INDEX_HEADS), dtype=torch.float32)
            index_query = IndexQuery(x, q_normed, index_pos, query, heads, (payload, scales, weights))
            index_args = (
                trained.query.view(torch.int32).view(-1), trained.query_scale.view(-1),
                x.view(torch.int32).view(-1),
                trained.heads.view(torch.int32).view(-1), index_pos.view(-1).view(torch.int32),
                query.view(-1), heads.view(-1), payload.view(torch.uint8).view(-1), scales.view(torch.uint8), weights.view(-1),
            )
            index_scale, index_pos_stride = trained.scale, index_pos.element_size() // 4
        _launch(
            unused, wqkv.view(torch.int32).view(-1), qkv_scale.view(-1),
            wq.view(torch.int32).view(-1), sq.view(-1), q_norm, kv_norm,
            torch.view_as_real(freqs).view(-1), positions.view(torch.int32), loc, cache.view(torch.int16).view(-1),
            q_normed.view(-1), out.view(-1), self.x8, self.x_scale, self.partials, self.packed, self.scale,
            self.state, self.peer_failure, streams, pre, mhc_norm, updated, y, post, comb, *index_args,
            q_eps, kv_eps, mhc_eps, self.deadline, index_scale, rows, page_size, cache.stride(0),
            positions.element_size() // 4, self.blocks, mode, has_pre, index_query is not None,
            index_pos_stride, torch.cuda.current_stream(x.device),
        )
        if index_query is not None:
            return q_normed, out, index_query
        return q_normed, out

    def check(self):
        status = self.error.item()
        if status:
            raise RuntimeError(f"DeepSeek gfx938 FlyDSL K1 phase wait failed (mask {status:#x})")
