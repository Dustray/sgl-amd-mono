# SPDX-License-Identifier: Apache-2.0
"""K2 attention and output projections for DeepSeek V4.1 DP attention."""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr

from .flydsl_attention import CHUNK, LOG2E, MMA, _cache_bytes, _combine_head, _split_scratch, _split_tiled_task
from .flydsl_front import HEAD_DIM, HIDDEN, MMAC_COLUMNS, _int8_dot_tile, _quantize_row
from .flydsl_layer_sync import ATTENTION_BACK_FAILURE, phase_barrier
from .flydsl_mhc_stats import MIXES, PARTS, WAVES, _mix_partials_task, _mix_sinkhorn_row
from .flydsl_output import GROUP_WIDTH, OUTPUT_RANK, _grouped_dot_tile
from .flydsl_seam import STREAMS, THREADS, WAVE, _post_combine_norm_row


HEADS = 64
GROUPS = HEADS * HEAD_DIM // GROUP_WIDTH
ABSORBED_WIDTH = GROUPS * OUTPUT_RANK
PROJECT_LANES = 16
BLOCKS = 128
PHASES = 5
MAX_ROWS = 12
MAX_CHUNKS = 64


@flyc.jit
def _zero(out, count, blocks):
    for index in range(fx.block_idx.x * THREADS + fx.thread_idx.x, count, blocks * THREADS):
        out[index] = fx.BFloat16(0.0)


@flyc.jit
def _wo_b_tile(packed, token_scale, weight, weight_scale, out, rows, tile):
    acc, col, token_group = _int8_dot_tile(
        packed, weight, rows, HIDDEN, ABSORBED_WIDTH, tile, 0, ABSORBED_WIDTH // 32,
    )
    for element in range_constexpr(4):
        token = token_group + element * 4
        if token < rows:
            value = fx.Float32(acc[element]) * fx.Float32(token_scale[token]) * fx.Float32(weight_scale[col])
            out[token * HIDDEN + col] = fx.BFloat16(value)


@flyc.jit
def run_back(
    lds, status, q, swa, swa_ids, swa_len, extra, extra_ids, extra_len,
    parts, stats, sink, freqs, positions, wo_a, wo_b, wo_b_scale,
    attn, attn_words, grouped, out, packed, token_scale, state, peer_failure,
    residual, residual_words, mix_fn, mix_scale, mix_base, mix_partials,
    pre, post, comb, norm, updated, ffn_input, scale, deadline, rms_eps, mix_eps, norm_eps,
    rows, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
    extra_page, extra_stride, extra_slots, pos_stride, fuse_mhc, sinkhorn_iters,
    blocks, phases,
):
    bid = fx.block_idx.x
    chunks = swa_chunks + extra_chunks
    head_tiles = HEADS // MMA
    split_scratch = _split_scratch(lds)
    weights = lds.allocate(fx.Array[fx.Float32, chunks]).peek().ptr
    result_scale = lds.allocate(fx.Array[fx.Float32, 1]).peek().ptr

    if const_expr(fuse_mhc):
        mix_tiles = (MIXES + WAVES) // WAVES
        tasks_per_row = mix_tiles * PARTS
        for task in range(bid, rows * tasks_per_row, blocks):
            _mix_partials_task(
                residual_words, mix_fn, mix_partials, rows, task // tasks_per_row, task % PARTS, task // PARTS % mix_tiles,
            )
    for task in range(bid, rows * head_tiles * chunks, blocks):
        token = task // (head_tiles * chunks)
        first_head = task // chunks % head_tiles * MMA
        _split_tiled_task(
            q, swa, swa_ids, swa_len, extra, extra_ids, extra_len, parts, stats, scale,
            HEADS, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
            extra_page, extra_stride, extra_slots, token, task % chunks, first_head, *split_scratch,
        )
        gpu.barrier()
    ready = phase_barrier(state, status, 0, blocks, deadline, peer_failure, ATTENTION_BACK_FAILURE, phases)

    if ready:
        if const_expr(fuse_mhc):
            if bid < rows and fx.thread_idx.x < WAVE:
                _mix_sinkhorn_row(mix_partials, mix_scale, mix_base, pre, post, comb, rms_eps, mix_eps, sinkhorn_iters, bid)
        for task in range(bid, rows * HEADS, blocks):
            _combine_head(
                parts, stats, sink, attn, freqs, positions, HEADS, chunks, True, pos_stride,
                task % HEADS, task // HEADS, weights, result_scale,
            )
            gpu.barrier()
    else:
        _zero(attn, rows * HEADS * HEAD_DIM, blocks)
    ready = phase_barrier(state, status, 1, blocks, deadline, peer_failure, ATTENTION_BACK_FAILURE, phases)

    if ready:
        for tile in range(bid, ABSORBED_WIDTH // (THREADS // PROJECT_LANES), blocks):
            _grouped_dot_tile(
                attn_words, wo_a, grouped, rows, GROUPS, PROJECT_LANES, GROUP_WIDTH, OUTPUT_RANK,
                False, False, tile,
            )
    else:
        _zero(grouped, rows * ABSORBED_WIDTH, blocks)
    ready = phase_barrier(state, status, 2, blocks, deadline, peer_failure, ATTENTION_BACK_FAILURE, phases)

    if ready and bid < rows:
        x = fx.get_iter(grouped) + bid * ABSORBED_WIDTH
        packed_row = fx.get_iter(packed) + bid * (ABSORBED_WIDTH // 4)
        row_scale = _quantize_row(lds, x, packed_row, ABSORBED_WIDTH)
        if fx.thread_idx.x == 0:
            token_scale[bid] = row_scale
    ready = phase_barrier(state, status, 3, blocks, deadline, peer_failure, ATTENTION_BACK_FAILURE, phases)

    if ready:
        for tile in range(bid, HIDDEN // MMAC_COLUMNS, blocks):
            _wo_b_tile(packed, token_scale, wo_b, wo_b_scale, out, rows, tile)
    else:
        _zero(out, rows * HIDDEN, blocks)
    if const_expr(fuse_mhc):
        ready = phase_barrier(state, status, 4, blocks, deadline, peer_failure, ATTENTION_BACK_FAILURE, phases)
        if ready:
            if bid < rows:
                _post_combine_norm_row(
                    lds, out, residual, pre, post, comb, norm, updated, ffn_input, norm_eps, bid, True,
                )
        else:
            _zero(updated, rows * STREAMS * HIDDEN, blocks)
            _zero(ffn_input, rows * HIDDEN, blocks)
            tid = fx.thread_idx.x
            if bid < rows:
                if tid < STREAMS:
                    pre[bid * STREAMS + tid] = fx.Float32(0.0)
                    post[bid * STREAMS + tid] = fx.Float32(0.0)
                if tid < STREAMS * STREAMS:
                    comb[bid * STREAMS * STREAMS + tid] = fx.Float32(0.0)
    return ready


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _k2_attention(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    extra: fx.Tensor, extra_ids: fx.Tensor, extra_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, sink: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor,
    wo_a: fx.Tensor, wo_b: fx.Tensor, wo_b_scale: fx.Tensor,
    attn: fx.Tensor, attn_words: fx.Tensor, grouped: fx.Tensor, out: fx.Tensor,
    packed: fx.Tensor, token_scale: fx.Tensor, state: fx.Tensor, peer_failure: fx.Tensor,
    residual: fx.Tensor, residual_words: fx.Tensor, mix_fn: fx.Tensor, mix_scale: fx.Tensor, mix_base: fx.Tensor,
    mix_partials: fx.Tensor,
    pre: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, norm: fx.Tensor, updated: fx.Tensor, ffn_input: fx.Tensor,
    scale: fx.Float32, deadline: fx.Int64, rms_eps: fx.Float32, mix_eps: fx.Float32, norm_eps: fx.Float32,
    rows: Constexpr[int], q_heads: Constexpr[int], swa_chunks: Constexpr[int], extra_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
    extra_page: Constexpr[int], extra_stride: Constexpr[int], extra_slots: Constexpr[int],
    pos_stride: Constexpr[int], fuse_mhc: Constexpr[bool], sinkhorn_iters: Constexpr[int],
):
    lds = fx.SharedAllocator()
    status = lds.allocate(fx.Array[fx.Int32, 1]).peek().ptr
    run_back(
        lds, status, q, swa, swa_ids, swa_len, extra, extra_ids, extra_len,
        parts, stats, sink, freqs, positions, wo_a, wo_b, wo_b_scale,
        attn, attn_words, grouped, out, packed, token_scale, state, peer_failure,
        residual, residual_words, mix_fn, mix_scale, mix_base, mix_partials,
        pre, post, comb, norm, updated, ffn_input, scale, deadline, rms_eps, mix_eps, norm_eps,
        rows, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
        extra_page, extra_stride, extra_slots, pos_stride, fuse_mhc, sinkhorn_iters,
        BLOCKS, PHASES,
    )


@flyc.jit
def _launch_attention(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    extra: fx.Tensor, extra_ids: fx.Tensor, extra_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, sink: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor,
    wo_a: fx.Tensor, wo_b: fx.Tensor, wo_b_scale: fx.Tensor,
    attn: fx.Tensor, attn_words: fx.Tensor, grouped: fx.Tensor, out: fx.Tensor,
    packed: fx.Tensor, token_scale: fx.Tensor, state: fx.Tensor, peer_failure: fx.Tensor,
    residual: fx.Tensor, residual_words: fx.Tensor, mix_fn: fx.Tensor, mix_scale: fx.Tensor, mix_base: fx.Tensor,
    mix_partials: fx.Tensor,
    pre: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, norm: fx.Tensor, updated: fx.Tensor, ffn_input: fx.Tensor,
    scale: fx.Float32, deadline: fx.Int64, rms_eps: fx.Float32, mix_eps: fx.Float32, norm_eps: fx.Float32,
    rows: Constexpr[int], q_heads: Constexpr[int], swa_chunks: Constexpr[int], extra_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
    extra_page: Constexpr[int], extra_stride: Constexpr[int], extra_slots: Constexpr[int],
    pos_stride: Constexpr[int], fuse_mhc: Constexpr[bool], sinkhorn_iters: Constexpr[int], stream: fx.Stream,
):
    _k2_attention(
        q, swa, swa_ids, swa_len, extra, extra_ids, extra_len, parts, stats, sink, freqs, positions,
        wo_a, wo_b, wo_b_scale, attn, attn_words, grouped, out, packed, token_scale, state,
        peer_failure, residual, residual_words, mix_fn, mix_scale, mix_base, mix_partials,
        pre, post, comb, norm, updated, ffn_input,
        scale, deadline, rms_eps, mix_eps, norm_eps, rows, q_heads, swa_chunks, extra_chunks, swa_page, swa_stride,
        swa_slots, extra_page, extra_stride, extra_slots, pos_stride, fuse_mhc, sinkhorn_iters,
    ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)


class AttentionMhc(NamedTuple):
    residual: torch.Tensor
    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    norm: torch.Tensor
    rms_eps: float
    mix_eps: float
    norm_eps: float
    sinkhorn_iters: int


class AttentionMhcOutput(NamedTuple):
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    updated: torch.Tensor
    ffn_input: torch.Tensor


class AttentionBackWorkspace:
    """One decode stream's scratch for K2's attention stages."""

    def __init__(self, device, *, timeout=0.25, peer_failure=None):
        self.deadline = int(timeout * 100_000_000)
        self.state = torch.zeros(PHASES + 1, dtype=torch.int32, device=device)
        self.error = self.state[-1]
        self.peer_failure = torch.zeros(1, dtype=torch.int32, device=device) if peer_failure is None else peer_failure
        partials = MAX_ROWS * HEADS * MAX_CHUNKS
        self.parts = torch.empty(partials * HEAD_DIM, dtype=torch.float32, device=device)
        self.stats = torch.empty(partials * 2, dtype=torch.float32, device=device)
        self.packed = torch.empty(MAX_ROWS * (ABSORBED_WIDTH // 4), dtype=torch.int32, device=device)
        self.token_scale = torch.empty(MAX_ROWS, dtype=torch.float32, device=device)
        self.mix_partials = torch.empty(MAX_ROWS * (MIXES + 1) * PARTS, dtype=torch.float32, device=device)

    def forward(self, q, swa, swa_ids, swa_len, sink, scale, wo_a, wo_b, wo_b_scale,
                extra=None, extra_ids=None, extra_len=None, *, rope, mhc=None):
        rows = q.shape[0]
        if not 0 < rows <= MAX_ROWS or q.shape[-2] != HEADS:
            raise ValueError("gfx938 K2 attention inputs exceed the decode workspace")
        swa_chunks = swa_ids.numel() // (rows * CHUNK)
        extra_chunks = extra_ids.numel() // (rows * CHUNK) if extra is not None else 0
        if not 0 < swa_chunks + extra_chunks <= MAX_CHUNKS:
            raise ValueError("gfx938 K2 page tables exceed the decode workspace")
        swa, swa_geometry = _cache_bytes(swa)
        if extra is None:
            extra, extra_geometry = swa, swa_geometry
            extra_ids, extra_len = swa_ids, swa_len
        else:
            extra, extra_geometry = _cache_bytes(extra)
        freqs, positions = rope
        attn = q.new_empty((rows, HEADS, HEAD_DIM))
        grouped = q.new_empty((rows, GROUPS, OUTPUT_RANK))
        out = q.new_empty((rows, HIDDEN))
        mhc_output = None
        mix_eps = norm_eps = rms_eps = 0.0
        sinkhorn_iters = 1
        mhc_args = (freqs,) * 12
        if mhc is not None:
            pre = q.new_empty((rows, STREAMS), dtype=torch.float32)
            post = torch.empty_like(pre)
            comb = q.new_empty((rows, STREAMS, STREAMS), dtype=torch.float32)
            updated = torch.empty_like(mhc.residual)
            ffn_input = torch.empty_like(out)
            mhc_output = AttentionMhcOutput((pre, post, comb), updated, ffn_input)
            mhc_args = (
                mhc.residual.view(-1), mhc.residual.view(torch.int32).view(-1),
                mhc.fn.view(-1), mhc.scale, mhc.base, self.mix_partials,
                pre.view(-1), post.view(-1), comb.view(-1), mhc.norm, updated.view(-1), ffn_input.view(-1),
            )
            rms_eps, mix_eps, norm_eps, sinkhorn_iters = mhc.rms_eps, mhc.mix_eps, mhc.norm_eps, mhc.sinkhorn_iters
        _launch_attention(
            q.view(-1), swa.view(torch.int16), swa_ids.view(-1), swa_len.view(-1),
            extra.view(torch.int16), extra_ids.view(-1), extra_len.view(-1), self.parts, self.stats,
            sink.view(-1), freqs, positions.view(torch.int32), wo_a.view(torch.int32).view(-1),
            wo_b.view(torch.int32).view(-1), wo_b_scale.view(-1),
            attn.view(-1), attn.view(torch.int32).view(-1), grouped.view(-1), out.view(-1),
            self.packed, self.token_scale, self.state, self.peer_failure, *mhc_args,
            scale * LOG2E, self.deadline, rms_eps, mix_eps, norm_eps,
            rows, HEADS, swa_chunks, extra_chunks, *swa_geometry, *extra_geometry,
            positions.element_size() // 4, mhc is not None, sinkhorn_iters, torch.cuda.current_stream(q.device),
        )
        if mhc_output is not None:
            return attn, grouped, out, mhc_output
        return attn, grouped, out

    def check(self):
        status = self.error.item()
        if status:
            raise RuntimeError(f"DeepSeek gfx938 FlyDSL K2 attention phase wait failed (mask {status:#x})")
