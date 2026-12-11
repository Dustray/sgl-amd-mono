# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 layer stages for the gfx938 DP/EP build.

The K2 ordering follows gfx950/layer.py: attention back, FFN seam,
expert work, and peer reduction in the same device program. On DP/EP,
each rank owns different input rows and a disjoint set of W4A8 experts.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, gpu

from .ep8 import HIDDEN, INTERMEDIATE
from .flydsl_ep8 import _masked_projection, activate_experts
from .flydsl_ep8_transport import (
    RESULT_WORDS,
    exchange,
    publish_routes,
    publish_token,
    receive_expert_tokens,
    receive_result_tile,
)
from .flydsl_layer_sync import phase_barrier
from .flydsl_seam import THREADS, WAVE


BLOCKS = 64
FFN_PHASES = 8
LAYER_FAILURE = 6


@flyc.jit
def run_ffn(lds, x, ids, weights, w13, s13, w2, s2, addresses, peer_failure, peer_deadline,
            packed, packed_words, scales, counts, placement, gate_up, act, act_scale,
            projected, projected_words, out, state, status, deadline, ready,
            rank, ranks, rows, experts, topk, id_bits, phase, phases):
    """The DP/EP counterpart of gfx950 run_ffn after its router.

    Publish only local tokens and compute only local experts. As with
    gfx950's peer reduction, the same grid receives the weighted sum.
    """
    bid = fx.block_idx.x
    capacity = ranks * rows
    routes_per_tile = 2 if rows > 2 else 1
    result_tiles = RESULT_WORDS // THREADS
    peaks = lds.allocate(fx.Array[fx.Float32, THREADS // WAVE]).peek().ptr
    tokens = lds.allocate(fx.Array[fx.Int32, capacity]).peek().ptr
    wave_counts = lds.allocate(fx.Array[fx.Int32, 2]).peek().ptr
    tiles = lds.allocate(fx.Array[fx.Int32, THREADS * 4]).peek().ptr
    values = lds.allocate(fx.Array[fx.BFloat16, INTERMEDIATE]).peek().ptr

    if ready and bid < rows:
        publish_token(x, ids, addresses, rank, ranks, id_bits, topk, bid, THREADS, peaks)
    ready = phase_barrier(state, status, phase, BLOCKS, deadline, peer_failure, LAYER_FAILURE, phases)
    if ready and bid == 0:
        exchange(addresses, peer_deadline, rank, ranks, 1)
    ready = phase_barrier(state, status, phase + 1, BLOCKS, peer_deadline, peer_failure, LAYER_FAILURE, phases)

    if ready and bid < experts:
        receive_expert_tokens(
            addresses, packed_words, scales, counts, placement, rank, ranks, rows, experts, topk,
            bid, THREADS, tokens, wave_counts,
        )
    ready = phase_barrier(state, status, phase + 2, BLOCKS, deadline, peer_failure, LAYER_FAILURE, phases)
    if ready:
        _masked_projection(packed, scales, w13, s13, counts, gate_up, tiles, experts, capacity,
                           2 * INTERMEDIATE, HIDDEN, BLOCKS)
    ready = phase_barrier(state, status, phase + 3, BLOCKS, deadline, peer_failure, LAYER_FAILURE, phases)
    if ready:
        activate_experts(gate_up, counts, act, act_scale, experts, capacity, BLOCKS, values, peaks)
    ready = phase_barrier(state, status, phase + 4, BLOCKS, deadline, peer_failure, LAYER_FAILURE, phases)
    if ready:
        _masked_projection(act, act_scale, w2, s2, counts, projected, tiles, experts, capacity,
                           HIDDEN, INTERMEDIATE, BLOCKS)
    ready = phase_barrier(state, status, phase + 5, BLOCKS, deadline, peer_failure, LAYER_FAILURE, phases)

    if ready:
        for tile in range(bid, capacity * topk // routes_per_tile, BLOCKS):
            publish_routes(addresses, projected_words, placement, rank, ranks, rows, routes_per_tile,
                           experts, topk, tile, THREADS)
    ready = phase_barrier(state, status, phase + 6, BLOCKS, deadline, peer_failure, LAYER_FAILURE, phases)
    if ready and bid == 0:
        exchange(addresses, peer_deadline, rank, ranks, 2)
    phase_barrier(state, status, phase + 7, BLOCKS, peer_deadline, peer_failure, LAYER_FAILURE, phases)
    for task in range(bid, rows * result_tiles, BLOCKS):
        column = task % result_tiles * THREADS + fx.thread_idx.x
        receive_result_tile(addresses, weights, out, rank, ranks, rows, experts, topk, task // result_tiles, column)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _ffn(
    x: fx.Tensor, ids: fx.Tensor, weights: fx.Tensor, w13: fx.Tensor, s13: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor,
    addresses: fx.Tensor, peer_failure: fx.Tensor, peer_deadline: fx.Int64,
    packed: fx.Tensor, packed_words: fx.Tensor, scales: fx.Tensor, counts: fx.Tensor, placement: fx.Tensor,
    gate_up: fx.Tensor, act: fx.Tensor, act_scale: fx.Tensor, projected: fx.Tensor, projected_words: fx.Tensor,
    out: fx.Tensor, state: fx.Tensor, deadline: fx.Int64, rank: Constexpr[int], ranks: Constexpr[int],
    rows: Constexpr[int], experts: Constexpr[int], topk: Constexpr[int], id_bits: Constexpr[int],
):
    lds = fx.SharedAllocator()
    status = lds.allocate(fx.Array[fx.Int32, 1]).peek().ptr
    run_ffn(lds, x, ids, weights, w13, s13, w2, s2, addresses, peer_failure, peer_deadline,
            packed, packed_words, scales, counts, placement, gate_up, act, act_scale,
            projected, projected_words, out, state, status, deadline, fx.Int32(1) == 1,
            rank, ranks, rows, experts, topk, id_bits, 0, FFN_PHASES)


@flyc.jit
def _launch_ffn(
    x: fx.Tensor, ids: fx.Tensor, weights: fx.Tensor, w13: fx.Tensor, s13: fx.Tensor, w2: fx.Tensor, s2: fx.Tensor,
    addresses: fx.Tensor, peer_failure: fx.Tensor, peer_deadline: fx.Int64,
    packed: fx.Tensor, packed_words: fx.Tensor, scales: fx.Tensor, counts: fx.Tensor, placement: fx.Tensor,
    gate_up: fx.Tensor, act: fx.Tensor, act_scale: fx.Tensor, projected: fx.Tensor, projected_words: fx.Tensor,
    out: fx.Tensor, state: fx.Tensor, deadline: fx.Int64, rank: Constexpr[int], ranks: Constexpr[int],
    rows: Constexpr[int], experts: Constexpr[int], topk: Constexpr[int], id_bits: Constexpr[int], stream: fx.Stream,
):
    _ffn(
        x, ids, weights, w13, s13, w2, s2, addresses, peer_failure, peer_deadline,
        packed, packed_words, scales, counts, placement, gate_up, act, act_scale, projected, projected_words,
        out, state, deadline, rank, ranks, rows, experts, topk, id_bits,
    ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)


class ExpertScratch:
    def __init__(self, transport):
        self.transport = transport
        device = transport.device
        capacity = transport.ranks * max(transport.capture_rows)
        slots = transport.experts * capacity
        self.packed = torch.empty(slots * HIDDEN, dtype=torch.int8, device=device)
        self.scales = torch.empty(slots, dtype=torch.float32, device=device)
        self.counts = torch.empty(transport.experts, dtype=torch.int32, device=device)
        self.placement = torch.empty(capacity * transport.topk, dtype=torch.int32, device=device)
        self.gate_up = torch.empty(slots * 2 * INTERMEDIATE, dtype=torch.bfloat16, device=device)
        self.act = torch.empty(slots * (INTERMEDIATE // 4), dtype=torch.int32, device=device)
        self.act_scale = torch.empty(slots, dtype=torch.float32, device=device)
        self.projected = torch.empty(slots * HIDDEN, dtype=torch.bfloat16, device=device)

    def arguments(self):
        return (
            self.packed.view(torch.int64), self.packed.view(torch.int32), self.scales, self.counts, self.placement,
            self.gate_up, self.act, self.act_scale, self.projected, self.projected.view(torch.int32),
        )


class FFNWorkspace:
    """Standalone entry for validating the K2 expert stages against EP dispatch/compute/combine."""

    def __init__(self, transport):
        self.scratch = ExpertScratch(transport)
        self.state = torch.zeros(FFN_PHASES + 1, dtype=torch.int32, device=transport.device)

    def forward(self, x, ids, weights, w13, s13, w2, s2):
        scratch = self.scratch
        ep = scratch.transport
        rows = x.shape[0]
        if rows not in ep.capture_rows:
            raise ValueError(f"gfx938 K2 expert stage expects rows in {ep.capture_rows}")
        out = torch.empty_like(x)
        _launch_ffn(
            x.view(-1), ids.view(-1), weights.view(-1), w13.view(torch.int32).view(-1), s13.view(-1),
            w2.view(torch.int32).view(-1), s2.view(-1), ep.peer.addresses, ep.status, ep.deadline,
            *scratch.arguments(), out.view(-1), self.state, 25_000_000,
            ep.rank, ep.ranks, rows, ep.experts, ep.topk, ids.element_size() * 8, torch.cuda.current_stream(x.device),
        )
        return out

    def check(self):
        status = self.state[-1].item()
        if status:
            raise RuntimeError(f"gfx938 K2 expert stage timed out (phase mask {status:#x})")
        self.scratch.transport.check()
