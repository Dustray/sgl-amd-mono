# SPDX-License-Identifier: Apache-2.0
"""gfx938 K2 using the attention-back then FFN order of gfx950/layer.py."""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, const_expr, range_constexpr
from flydsl.expr import math as fmath

from .ep8 import HIDDEN, INTERMEDIATE
from .flydsl_attention import CHUNK, LOG2E, _cache_bytes
from .flydsl_front import HEAD_DIM, MMAC_COLUMNS, _int8_dot_tile, _quantize_row, clamped_swiglu
from .flydsl_k2 import ABSORBED_WIDTH, GROUPS, HEADS, MAX_CHUNKS, AttentionBackWorkspace, run_back
from .flydsl_layer_sync import phase_barrier
from .flydsl_mhc_stats import MIXES, PARTS, WAVES, _mix_partials_task, _mix_sinkhorn_row
from .flydsl_output import OUTPUT_RANK, _grouped_dot_tile
from .flydsl_router import hash_route_row, route_row
from .flydsl_seam import STREAMS, THREADS, WAVE, post_residual_column
from .layer import BLOCKS, FFN_PHASES, LAYER_FAILURE, ExpertScratch, run_ffn

FFN_FIRST_PHASE = 10
K2_PHASES = FFN_FIRST_PHASE + FFN_PHASES + 1


@flyc.jit
def shared_activation_tile(packed, token_scale, weight, scales, activation, rows, tile):
    gate, col, token_group = _int8_dot_tile(
        packed, weight, rows, 2 * INTERMEDIATE, HIDDEN, tile, 0, HIDDEN // 32,
    )
    up, _, _ = _int8_dot_tile(
        packed, weight, rows, 2 * INTERMEDIATE, HIDDEN, tile + INTERMEDIATE // MMAC_COLUMNS, 0, HIDDEN // 32,
    )
    for element in range_constexpr(4):
        t = token_group + element * 4
        if t < rows:
            sx = fx.Float32(token_scale[t])
            a = fx.BFloat16(fx.Float32(gate[element]) * sx * fx.Float32(scales[col]))
            b = fx.BFloat16(fx.Float32(up[element]) * sx * fx.Float32(scales[col + INTERMEDIATE]))
            activation[t * INTERMEDIATE + col] = clamped_swiglu(
                fx.Float32(a), fx.Float32(b), fx.Float32(10.0),
            )


@flyc.jit
def shared_down_tile(packed, token_scale, weight, scales, out, rows, tile):
    values, col, token_group = _int8_dot_tile(
        packed, weight, rows, HIDDEN, INTERMEDIATE, tile, 0, INTERMEDIATE // 32,
    )
    for element in range_constexpr(4):
        t = token_group + element * 4
        if t < rows:
            value = fx.Float32(values[element]) * fx.Float32(token_scale[t]) * fx.Float32(scales[col])
            out[t * HIDDEN + col] = fx.BFloat16(value)


@flyc.jit
def prepare_ffn(lds, status, state, peer_failure, deadline, ready, x, x_words, updated_words,
                ids, weights, logits, token_ids, valid_count, router_w, correction, route_scale,
                ffn_fn, ffn_scale, ffn_base, mix_partials, pre, post, comb, rms_eps, mix_eps,
                shared_gu, shared_gu_s, shared_w2, shared_w2_s, packed, token_scale,
                shared_act, shared_pack, shared_scale, shared_out,
                rows, experts, topk, hash_route, token_stride, renormalize, has_count, sinkhorn_iters):
    bid = fx.block_idx.x
    ready = phase_barrier(state, status, 5, BLOCKS, deadline, peer_failure, LAYER_FAILURE, K2_PHASES)
    if ready:
        if bid < rows:
            x_ptr = fx.get_iter(x) + bid * HIDDEN
            x_pack = fx.get_iter(packed) + bid * (HIDDEN // 4)
            sx = _quantize_row(lds, x_ptr, x_pack, HIDDEN)
            if fx.thread_idx.x == 0:
                token_scale[bid] = sx
        for tile in range(bid, experts // (THREADS // 16), BLOCKS):
            _grouped_dot_tile(x_words, router_w, logits, rows, 1, 16, HIDDEN, experts, True, True, tile)
        mix_tiles = (MIXES + WAVES) // WAVES
        tasks_per_row = mix_tiles * PARTS
        for task in range(bid, rows * tasks_per_row, BLOCKS):
            _mix_partials_task(
                updated_words, ffn_fn, mix_partials, rows,
                task // tasks_per_row, task % PARTS, task // PARTS % mix_tiles,
            )

    ready = phase_barrier(state, status, 6, BLOCKS, deadline, peer_failure, LAYER_FAILURE, K2_PHASES)
    if ready:
        if bid < rows and fx.thread_idx.x < WAVE:
            live = fx.Int32(rows)
            if const_expr(has_count):
                live = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(valid_count)))
            if bid < live:
                if const_expr(hash_route):
                    hash_route_row(logits, correction, token_ids, weights, ids, route_scale, experts, topk,
                                   bid, token_stride)
                else:
                    route_row(logits, correction, weights, ids, route_scale, renormalize, experts, topk, bid)
            else:
                if fx.thread_idx.x < topk:
                    i = bid * topk + fx.thread_idx.x
                    ids[i] = fx.Int32(-1)
                    weights[i] = fx.Float32(0.0)
            _mix_sinkhorn_row(mix_partials, ffn_scale, ffn_base, pre, post, comb, rms_eps, mix_eps, sinkhorn_iters, bid)
        for tile in range(bid, INTERMEDIATE // MMAC_COLUMNS, BLOCKS):
            shared_activation_tile(packed, token_scale, shared_gu, shared_gu_s, shared_act, rows, tile)

    ready = phase_barrier(state, status, 7, BLOCKS, deadline, peer_failure, LAYER_FAILURE, K2_PHASES)
    if ready and bid < rows:
        values = fx.get_iter(shared_act) + bid * INTERMEDIATE
        packed_up = fx.get_iter(shared_pack) + bid * (INTERMEDIATE // 4)
        sx = _quantize_row(lds, values, packed_up, INTERMEDIATE)
        if fx.thread_idx.x == 0:
            shared_scale[bid] = sx
    ready = phase_barrier(state, status, 8, BLOCKS, deadline, peer_failure, LAYER_FAILURE, K2_PHASES)
    if ready:
        for tile in range(bid, HIDDEN // MMAC_COLUMNS, BLOCKS):
            shared_down_tile(shared_pack, shared_scale, shared_w2, shared_w2_s, shared_out, rows, tile)
    return phase_barrier(state, status, 9, BLOCKS, deadline, peer_failure, LAYER_FAILURE, K2_PHASES)


class RouterWeights(NamedTuple):
    gate: torch.Tensor
    correction: torch.Tensor
    hash_route: bool
    scale: float
    renormalize: bool


class FFNWeights(NamedTuple):
    router: RouterWeights
    routed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    routed_gain: float


class K2Output(NamedTuple):
    hidden: torch.Tensor
    residual: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _k2(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    extra: fx.Tensor, extra_ids: fx.Tensor, extra_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, sink: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor,
    wo_a: fx.Tensor, wo_b: fx.Tensor, wo_b_scale: fx.Tensor,
    attn: fx.Tensor, attn_words: fx.Tensor, grouped: fx.Tensor, out: fx.Tensor,
    packed: fx.Tensor, token_scale: fx.Tensor, state: fx.Tensor, peer_failure: fx.Tensor,
    residual: fx.Tensor, residual_words: fx.Tensor, mix_fn: fx.Tensor, mix_scale: fx.Tensor, mix_base: fx.Tensor,
    mix_partials: fx.Tensor, pre: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, norm: fx.Tensor, updated: fx.Tensor,
    updated_words: fx.Tensor, ffn_input: fx.Tensor, ffn_input_words: fx.Tensor,
    router_w: fx.Tensor, correction: fx.Tensor, logits: fx.Tensor, token_ids: fx.Tensor, valid_count: fx.Tensor,
    route_ids: fx.Tensor, route_weights: fx.Tensor, shared_gu: fx.Tensor, shared_gu_s: fx.Tensor,
    shared_w2: fx.Tensor, shared_w2_s: fx.Tensor, shared_act: fx.Tensor, shared_pack: fx.Tensor,
    shared_scale: fx.Tensor, shared_out: fx.Tensor,
    ffn_fn: fx.Tensor, ffn_scale: fx.Tensor, ffn_base: fx.Tensor, ffn_pre: fx.Tensor, ffn_post: fx.Tensor, ffn_comb: fx.Tensor,
    w13: fx.Tensor, s13: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor, addresses: fx.Tensor,
    expert_tokens: fx.Tensor, expert_words: fx.Tensor, expert_scales: fx.Tensor, counts: fx.Tensor, placement: fx.Tensor,
    gate_up: fx.Tensor, act: fx.Tensor, act_scale: fx.Tensor, projected: fx.Tensor, projected_words: fx.Tensor,
    routed: fx.Tensor, output: fx.Tensor, deadline: fx.Int64, peer_deadline: fx.Int64,
    scale: fx.Float32, rms_eps: fx.Float32, mix_eps: fx.Float32, norm_eps: fx.Float32,
    route_scale: fx.Float32, routed_gain: fx.Float32,
    rows: Constexpr[int], swa_chunks: Constexpr[int], extra_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
    extra_page: Constexpr[int], extra_stride: Constexpr[int], extra_slots: Constexpr[int],
    pos_stride: Constexpr[int], sinkhorn_iters: Constexpr[int],
    rank: Constexpr[int], ranks: Constexpr[int], experts: Constexpr[int], topk: Constexpr[int],
    hash_route: Constexpr[bool], token_stride: Constexpr[int], renormalize: Constexpr[bool], has_count: Constexpr[bool],
    materialize_post: Constexpr[bool],
):
    lds = fx.SharedAllocator()
    status = lds.allocate(fx.Array[fx.Int32, 1]).peek().ptr
    ready = run_back(
        lds, status, q, swa, swa_ids, swa_len, extra, extra_ids, extra_len,
        parts, stats, sink, freqs, positions, wo_a, wo_b, wo_b_scale,
        attn, attn_words, grouped, out, packed, token_scale, state, peer_failure,
        residual, residual_words, mix_fn, mix_scale, mix_base, mix_partials,
        pre, post, comb, norm, updated, ffn_input, scale, deadline, rms_eps, mix_eps, norm_eps,
        rows, HEADS, swa_chunks, extra_chunks, swa_page, swa_stride, swa_slots,
        extra_page, extra_stride, extra_slots, pos_stride, True, sinkhorn_iters, BLOCKS, K2_PHASES,
    )
    ready = prepare_ffn(
        lds, status, state, peer_failure, deadline, ready, ffn_input, ffn_input_words, updated_words,
        route_ids, route_weights, logits, token_ids, valid_count, router_w, correction, route_scale,
        ffn_fn, ffn_scale, ffn_base, mix_partials, ffn_pre, ffn_post, ffn_comb, rms_eps, mix_eps,
        shared_gu, shared_gu_s, shared_w2, shared_w2_s, packed, token_scale,
        shared_act, shared_pack, shared_scale, shared_out,
        rows, experts * ranks, topk, hash_route, token_stride, renormalize, has_count, sinkhorn_iters,
    )
    run_ffn(
        lds, ffn_input, route_ids, route_weights, w13, s13, w2, s2, addresses, peer_failure, peer_deadline,
        expert_tokens, expert_words, expert_scales, counts, placement, gate_up, act, act_scale,
        projected, projected_words, routed, state, status, deadline, ready,
        rank, ranks, rows, experts, topk, 32, FFN_FIRST_PHASE, K2_PHASES,
    )
    ready = phase_barrier(state, status, K2_PHASES - 1, BLOCKS, deadline, peer_failure, LAYER_FAILURE, K2_PHASES)
    if ready:
        for i in range(fx.block_idx.x * THREADS + fx.thread_idx.x, rows * HIDDEN, BLOCKS * THREADS):
            value = fx.BFloat16(fmath.fma(fx.Float32(routed[i]), routed_gain, fx.Float32(shared_out[i])))
            output[i] = value
            if const_expr(materialize_post):
                post_residual_column(fx.Float32(value), updated, ffn_post, ffn_comb, i // HIDDEN, i % HIDDEN)


@flyc.jit
def _launch_k2(
    q: fx.Tensor, swa: fx.Tensor, swa_ids: fx.Tensor, swa_len: fx.Tensor,
    extra: fx.Tensor, extra_ids: fx.Tensor, extra_len: fx.Tensor,
    parts: fx.Tensor, stats: fx.Tensor, sink: fx.Tensor, freqs: fx.Tensor, positions: fx.Tensor,
    wo_a: fx.Tensor, wo_b: fx.Tensor, wo_b_scale: fx.Tensor,
    attn: fx.Tensor, attn_words: fx.Tensor, grouped: fx.Tensor, out: fx.Tensor,
    packed: fx.Tensor, token_scale: fx.Tensor, state: fx.Tensor, peer_failure: fx.Tensor,
    residual: fx.Tensor, residual_words: fx.Tensor, mix_fn: fx.Tensor, mix_scale: fx.Tensor, mix_base: fx.Tensor,
    mix_partials: fx.Tensor, pre: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, norm: fx.Tensor, updated: fx.Tensor,
    updated_words: fx.Tensor, ffn_input: fx.Tensor, ffn_input_words: fx.Tensor,
    router_w: fx.Tensor, correction: fx.Tensor, logits: fx.Tensor, token_ids: fx.Tensor, valid_count: fx.Tensor,
    route_ids: fx.Tensor, route_weights: fx.Tensor, shared_gu: fx.Tensor, shared_gu_s: fx.Tensor,
    shared_w2: fx.Tensor, shared_w2_s: fx.Tensor, shared_act: fx.Tensor, shared_pack: fx.Tensor,
    shared_scale: fx.Tensor, shared_out: fx.Tensor,
    ffn_fn: fx.Tensor, ffn_scale: fx.Tensor, ffn_base: fx.Tensor, ffn_pre: fx.Tensor, ffn_post: fx.Tensor, ffn_comb: fx.Tensor,
    w13: fx.Tensor, s13: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor, addresses: fx.Tensor,
    expert_tokens: fx.Tensor, expert_words: fx.Tensor, expert_scales: fx.Tensor, counts: fx.Tensor, placement: fx.Tensor,
    gate_up: fx.Tensor, act: fx.Tensor, act_scale: fx.Tensor, projected: fx.Tensor, projected_words: fx.Tensor,
    routed: fx.Tensor, output: fx.Tensor, deadline: fx.Int64, peer_deadline: fx.Int64,
    scale: fx.Float32, rms_eps: fx.Float32, mix_eps: fx.Float32, norm_eps: fx.Float32,
    route_scale: fx.Float32, routed_gain: fx.Float32,
    rows: Constexpr[int], swa_chunks: Constexpr[int], extra_chunks: Constexpr[int],
    swa_page: Constexpr[int], swa_stride: Constexpr[int], swa_slots: Constexpr[int],
    extra_page: Constexpr[int], extra_stride: Constexpr[int], extra_slots: Constexpr[int],
    pos_stride: Constexpr[int], sinkhorn_iters: Constexpr[int],
    rank: Constexpr[int], ranks: Constexpr[int], experts: Constexpr[int], topk: Constexpr[int],
    hash_route: Constexpr[bool], token_stride: Constexpr[int], renormalize: Constexpr[bool], has_count: Constexpr[bool],
    materialize_post: Constexpr[bool],
    stream: fx.Stream,
):
    _k2(
        q, swa, swa_ids, swa_len,
        extra, extra_ids, extra_len,
        parts, stats, sink, freqs, positions,
        wo_a, wo_b, wo_b_scale,
        attn, attn_words, grouped, out,
        packed, token_scale, state, peer_failure,
        residual, residual_words, mix_fn, mix_scale, mix_base,
        mix_partials, pre, post, comb, norm, updated,
        updated_words, ffn_input, ffn_input_words,
        router_w, correction, logits, token_ids, valid_count,
        route_ids, route_weights, shared_gu, shared_gu_s,
        shared_w2, shared_w2_s, shared_act, shared_pack,
        shared_scale, shared_out,
        ffn_fn, ffn_scale, ffn_base, ffn_pre, ffn_post, ffn_comb,
        w13, s13, w2, s2, addresses,
        expert_tokens, expert_words, expert_scales, counts, placement,
        gate_up, act, act_scale, projected, projected_words,
        routed, output, deadline, peer_deadline,
        scale, rms_eps, mix_eps, norm_eps,
        route_scale, routed_gain,
        rows, swa_chunks, extra_chunks,
        swa_page, swa_stride, swa_slots,
        extra_page, extra_stride, extra_slots,
        pos_stride, sinkhorn_iters,
        rank, ranks, experts, topk,
        hash_route, token_stride, renormalize, has_count,
        materialize_post,
    ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)


class K2Workspace(AttentionBackWorkspace):
    """Attention and expert scratch shared by all layers on one decode stream."""

    def __init__(self, transport):
        device = transport.device
        if (transport.ranks, transport.experts, transport.topk) != (8, 48, 6):
            raise ValueError("gfx938 K2 expects the DeepSeek target DP8/EP8 geometry")
        super().__init__(device, peer_failure=transport.status)
        self.ep = transport
        self.state = torch.zeros(K2_PHASES + 1, dtype=torch.int32, device=device)
        self.error = self.state[-1]
        self.experts = ExpertScratch(transport)
        rows = max(transport.capture_rows)
        self.logits = torch.empty(rows * transport.experts * transport.ranks, device=device, dtype=torch.float32)
        self.ids = torch.empty(rows * transport.topk, device=device, dtype=torch.int32)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32)
        self.shared_act = torch.empty(rows * INTERMEDIATE, device=device, dtype=torch.bfloat16)
        self.shared_pack = torch.empty(rows * (INTERMEDIATE // 4), device=device, dtype=torch.int32)
        self.shared_scale = torch.empty(rows, device=device, dtype=torch.float32)
        self.shared_out = torch.empty(rows * HIDDEN, device=device, dtype=torch.bfloat16)
        self.routed = torch.empty_like(self.shared_out)

    def forward(
        self, q, swa, swa_ids, swa_len, sink, scale, wo_a, wo_b, wo_b_scale, extra, extra_ids, extra_len,
        *, rope, mhc, ffn, token_ids, valid_count=None, materialize_post=False,
    ):
        ep = self.ep
        rows = q.shape[0]
        if rows not in ep.capture_rows or q.shape[-2:] != (HEADS, HEAD_DIM):
            raise ValueError("gfx938 K2 query geometry does not match the capture")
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
        attention_out = q.new_empty((rows, HIDDEN))
        ffn_input = torch.empty_like(attention_out)
        output = torch.empty_like(attention_out)
        updated = torch.empty_like(mhc.residual)
        pre = q.new_empty((rows, STREAMS), dtype=torch.float32)
        post = torch.empty_like(pre)
        comb = q.new_empty((rows, STREAMS, STREAMS), dtype=torch.float32)
        ffn_pre, ffn_post, ffn_comb = torch.empty_like(pre), torch.empty_like(post), torch.empty_like(comb)
        token_stride = token_ids.element_size() // 4
        router = ffn.router
        gu, sg, down, sd = ffn.shared
        w13, s13, w2, s2 = ffn.routed
        count = positions.view(torch.int32) if valid_count is None else valid_count.view(-1).view(torch.int32)
        _launch_k2(
            q.view(-1), swa.view(torch.int16), swa_ids.view(-1), swa_len.view(-1),
            extra.view(torch.int16), extra_ids.view(-1), extra_len.view(-1), self.parts, self.stats,
            sink.view(-1), freqs, positions.view(torch.int32), wo_a.view(torch.int32).view(-1),
            wo_b.view(torch.int32).view(-1), wo_b_scale.view(-1),
            attn.view(-1), attn.view(torch.int32).view(-1), grouped.view(-1), attention_out.view(-1),
            self.packed, self.token_scale, self.state, ep.status, mhc.residual.view(-1),
            mhc.residual.view(torch.int32).view(-1), mhc.fn.view(-1), mhc.scale, mhc.base, self.mix_partials,
            pre.view(-1), post.view(-1), comb.view(-1), mhc.norm, updated.view(-1), updated.view(torch.int32).view(-1),
            ffn_input.view(-1), ffn_input.view(torch.int32).view(-1), router.gate.view(torch.int32).view(-1),
            router.correction.view(-1), self.logits, token_ids.view(torch.int32), count, self.ids, self.weights,
            gu.view(torch.int32).view(-1), sg.view(-1), down.view(torch.int32).view(-1), sd.view(-1),
            self.shared_act, self.shared_pack, self.shared_scale, self.shared_out,
            ffn.fn.view(-1), ffn.scale, ffn.base, ffn_pre.view(-1), ffn_post.view(-1), ffn_comb.view(-1),
            w13.view(torch.int32).view(-1), s13.view(-1), w2.view(torch.int32).view(-1), s2.view(-1),
            ep.peer.addresses, *self.experts.arguments(), self.routed, output.view(-1), self.deadline, ep.deadline,
            scale * LOG2E, mhc.rms_eps, mhc.mix_eps, mhc.norm_eps, router.scale, ffn.routed_gain,
            rows, swa_chunks, extra_chunks, *swa_geometry, *extra_geometry, positions.element_size() // 4,
            mhc.sinkhorn_iters, ep.rank, ep.ranks, ep.experts, ep.topk, router.hash_route, token_stride,
            router.renormalize, valid_count is not None, materialize_post, torch.cuda.current_stream(q.device),
        )
        return K2Output(output, updated, ffn_pre, ffn_post, ffn_comb)

    def check(self):
        status = self.error.item()
        if status:
            raise RuntimeError(f"gfx938 monokernel K2 timed out (phase mask {status:#x})")
        self.ep.check()
