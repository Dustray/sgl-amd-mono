# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 biased sqrt-softplus routing for target and draft experts."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, const_expr, range_constexpr
from flydsl.expr import math as fmath

EXPERTS = 384
TOP_K = 6
WAVE = 64
RENORMALIZE_EPS = 1e-20


@flyc.jit
def _score(logit):
    return fmath.sqrt(logit.maximumf(fx.Float32(0.0)) + fmath.log1p(fmath.exp(-fmath.absf(logit))))


@flyc.jit
def _higher(left, left_id, right, right_id):
    return (left > right) | ((left == right) & (left_id < right_id))


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _biased_topk(
    logits: fx.Tensor, bias: fx.Tensor, weights: fx.Tensor, ids: fx.Tensor,
    scale: fx.Float32, renormalize: Constexpr[bool], experts: Constexpr[int], choices: Constexpr[int],
):
    route_row(logits, bias, weights, ids, scale, renormalize, experts, choices, fx.block_idx.x)


@flyc.jit
def route_row(logits, bias, weights, ids, scale, renormalize, experts, choices, token):
    lane = fx.thread_idx.x
    expert_ids = [lane + group * WAVE for group in range_constexpr(experts // WAVE)]
    scores = []
    for group in range_constexpr(experts // WAVE):
        expert = expert_ids[group]
        rank = _score(fx.Float32(logits[token * experts + expert])) + fx.Float32(bias[expert])
        # The v4.1 gate ranks NaNs first, then uses the expert ID for ties.
        scores.append((rank == rank).select(rank, fx.Float32(float("inf"))))
    invalid = fx.Float32(float("-inf"))
    selected = []
    chosen = []
    total = fx.Float32(0.0)
    for slot in range_constexpr(choices):
        best, winner = scores[0], expert_ids[0]
        for group in range_constexpr(1, experts // WAVE):
            better = _higher(scores[group], expert_ids[group], best, winner)
            best = better.select(scores[group], best)
            winner = better.select(expert_ids[group], winner)
        for mask in (32, 16, 8, 4, 2, 1):
            other = best.shuffle_xor(mask, WAVE)
            other_id = winner.shuffle_xor(mask, WAVE)
            better = _higher(other, other_id, best, winner)
            best = better.select(other, best)
            winner = better.select(other_id, winner)
        value = _score(fx.Float32(logits[token * experts + winner]))
        selected.append(winner)
        chosen.append(value)
        total = total + value
        scores = [
            (winner == expert_ids[i]).select(invalid, scores[i])
            for i in range_constexpr(experts // WAVE)
        ]
        expert_ids = [
            (winner == expert_ids[i]).select(fx.Int32(experts), expert_ids[i])
            for i in range_constexpr(experts // WAVE)
        ]
    if const_expr(renormalize):
        gain = scale / (total + fx.Float32(RENORMALIZE_EPS))
    else:
        gain = scale
    if lane == 0:
        for slot in range_constexpr(choices):
            ids[token * choices + slot] = selected[slot]
            weights[token * choices + slot] = chosen[slot] * gain


@flyc.jit
def hash_route_row(logits, table, input_ids, weights, ids, scale, experts, choices, token, input_stride):
    if fx.thread_idx.x == 0:
        token_id = fx.Int32(input_ids[token * input_stride])
        selected = [fx.Int32(table[token_id * choices + slot]) for slot in range_constexpr(choices)]
        scores = [_score(fx.Float32(logits[token * experts + expert])) for expert in selected]
        total = fx.Float32(0.0)
        for slot in range_constexpr(choices):
            total = total + scores[slot]
        for slot in range_constexpr(choices):
            ids[token * choices + slot] = selected[slot]
            weights[token * choices + slot] = (scores[slot] / (total + fx.Float32(RENORMALIZE_EPS))) * scale


@flyc.jit
def _launch(
    logits: fx.Tensor, bias: fx.Tensor, weights: fx.Tensor, ids: fx.Tensor,
    rows: fx.Int32, scale: fx.Float32, renormalize: Constexpr[bool], experts: Constexpr[int], choices: Constexpr[int], stream: fx.Stream,
):
    _biased_topk(logits, bias, weights, ids, scale, renormalize, experts, choices).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def topk(logits, bias, *, renormalize, scale, choices=TOP_K):
    rows = logits.shape[0]
    weights = torch.empty((rows, choices), device=logits.device, dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    _launch(
        logits.view(-1), bias, weights.view(-1), ids.view(-1), rows, scale, renormalize, logits.shape[1], choices,
        torch.cuda.current_stream(logits.device),
    )
    return weights, ids


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _route_padding(
    topk: fx.Tensor, count: fx.Tensor, out: fx.Tensor, rows: fx.Int32,
    has_count: Constexpr[bool], ids: Constexpr[bool], wide: Constexpr[bool], choices: Constexpr[int],
):
    t = fx.block_idx.x * WAVE + fx.thread_idx.x
    if t < rows * choices:
        live = rows
        if const_expr(has_count):
            live = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(count)))
        if const_expr(ids):
            source = fx.recast_iter(fx.Int32, fx.get_iter(topk)) + t
            value = (t // choices < live).select(fx.ptr_load(source), fx.Int32(-1))
            fx.ptr_store(value, source)
            if const_expr(wide):
                target = fx.recast_iter(fx.Int64, fx.get_iter(out)) + t
                fx.ptr_store(fx.Int64(value), target)
        else:
            if t // choices >= live:
                topk[t] = fx.Float32(0.0)


@flyc.jit
def _launch_route_padding(
    topk: fx.Tensor, count: fx.Tensor, out: fx.Tensor, rows: fx.Int32,
    has_count: Constexpr[bool], ids: Constexpr[bool], wide: Constexpr[bool], choices: Constexpr[int], stream: fx.Stream,
):
    _route_padding(topk, count, out, rows, has_count, ids, wide, choices).launch(
        grid=((rows * choices + WAVE - 1) // WAVE, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def pad_routes(topk_ids_or_weights, count, *, ids, wide=False):
    topk = topk_ids_or_weights
    out = torch.empty_like(topk, dtype=torch.int64) if wide else topk
    count_words = topk.view(-1) if count is None else count.view(-1).view(torch.int32)
    _launch_route_padding(
        topk.view(-1), count_words, out.view(-1), topk.shape[0], count is not None, ids, wide, topk.shape[1],
        torch.cuda.current_stream(topk.device),
    )
    return out
