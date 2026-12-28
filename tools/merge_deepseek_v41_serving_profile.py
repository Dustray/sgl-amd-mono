# SPDX-License-Identifier: Apache-2.0
"""Offline merger for historical DeepSeek V4.1 rank-*.pt captures."""

import argparse
import csv
import gzip
import json
import re
import statistics
import subprocess
from collections import Counter
from itertools import chain
from pathlib import Path
from tempfile import TemporaryFile


# Frozen layout for historical captures. Online registration lives in galaxyprof.
BLOCKS = 80
LAYERS = 40
STAGES = {
    "k1": (
        "Engram INT8 quantization", "Engram WKV", "Engram gate",
        "FFN post and attention mHC partials", "Attention RMSNorm, INT8 and mHC logits",
        "wq_a + wkv projections and Sinkhorn", "Q latent, SWA store and compressor projections",
        "wq_b, RoPE, compressed KV and index queries", "Index key projection and query packing",
        "Index key store and direct pages", "Index logits",
        "Index radix bits 31-24", "Index radix bits 23-16",
        "Index radix bits 15-8", "Index radix bits 7-0", "Index top-512",
    ),
    "k1_peer": (
        "wq_a + wkv weight prefetch and wq_b first half", "Read normalized input", "wq_a + wkv TP8 shard",
        "wq_b weight prefetch, second half", "Read Q latent", "wq_b, RoPE and return",
    ),
    "k2": (
        "Sparse MLA split / EP epoch", "Sparse MLA combine and inverse RoPE", "WO_A input ready",
        "wo_a BF16 projection", "WO_A results ready", "wo_b INT8 quantization", "WO_B input ready",
        "WO_B input transfer", "wo_b INT8 projection", "WO_B split-K reduction", "WO_B results ready",
        "Attention mHC post and FFN partials",
        "FFN RMSNorm and Engram IDs", "Sinkhorn, router and dispatch quantization",
        "Top-k routing / shared gate+up", "EP dispatch publish / shared activation",
        "Receive expert inputs and gather Engram", "Build HIPC work list / shared down", "Routed gate+up",
        "Routed activation quantization", "Routed down", "EP combine publish and wait", "EP combine and FFN mHC post",
    ),
}

PROFILED = r"(?:\s*<\s*(?:\(bool\)\s*)?(?:true|1)\s*[,>]|ILb1E)"
KERNEL = re.compile("dsv41_k1(?:_peer)?(?:_graph)?" + PROFILED)
FULL_K2 = re.compile("dsv41_k2(?:_graph)?" + PROFILED)
DEVICE_STREAM = re.compile(r"Device(\d+)/(?:Stream(\d+)|(H2D|D2H|D2D))")
GPU_QUERY = """
SELECT s.ts, s.dur, s.name, s.category, t.name AS track
FROM slice s JOIN track t ON s.track_id = t.id
WHERE s.category IN ('HIPOPS', 'HIPCOPY') AND t.name GLOB '*Device*/*' AND s.dur > 0
ORDER BY s.ts, s.id
"""


class Trace:
    def __init__(self, origin):
        from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import TrackEvent
        from perfetto.trace_builder.proto_builder import TraceProtoBuilder

        self.origin = origin
        self.types = TrackEvent
        self.builder = TraceProtoBuilder()
        self.tracks = 0
        self.counts = Counter()

    def _descriptor(self):
        self.tracks += 1
        desc = self.builder.add_packet().track_descriptor
        desc.uuid = self.tracks
        return desc

    def process(self, name, pid):
        desc = self._descriptor()
        desc.process.pid = pid
        desc.process.process_name = name

    def track(self, name, pid):
        desc = self._descriptor()
        desc.thread.pid = pid
        desc.thread.tid = 1000 + desc.uuid
        desc.thread.thread_name = name
        return desc.uuid

    def event(self, track, ts, kind):
        packet = self.builder.add_packet()
        packet.trusted_packet_sequence_id = 1
        packet.timestamp = ts - self.origin
        event = packet.track_event
        event.track_uuid = track
        event.type = kind
        return event

    def span(self, track, start, end, title, category, **details):
        if end <= start:
            return
        event = self.event(track, start, self.types.TYPE_SLICE_BEGIN)
        event.name = title
        event.categories.append(category)
        for key, value in details.items():
            event.debug_annotations.add(name=key, int_value=value)
        self.event(track, end, self.types.TYPE_SLICE_END)
        self.counts[category] += 1


def clock_mapping(record):
    first, last = record["clock_before"], record["clock_after"]
    duration = (last[0] + last[1] - first[0] - first[1]) / 2
    ticks = last[2] - first[2]
    if ticks <= 0 or duration <= 0:
        raise ValueError(f"Invalid device clock anchors for rank {record['rank']}")
    scale = duration / ticks
    nominal = 1_000_000 / record["clock_khz"]
    if abs(scale / nominal - 1) > 0.01:
        raise ValueError(f"Device clock rate for rank {record['rank']} differs from {nominal:.3f} ns/tick")
    midpoint = (first[0] + first[1]) // 2
    return (
        lambda tick: midpoint + round((tick - first[2]) * scale),
        {"ns_per_tick": scale, "max_anchor_half_width_ns": max(first[1] - first[0], last[1] - last[0]) // 2},
    )


def _cu_task(kind, index, block, name, flags, local_rows=6, split_query=False, shared_layout=1,
             qkv_tp8=False, qkv_early=False, local_heads=False, striped_query=False, rank=0, mtp=False):
    # Several stages in the six-row schedule run different operators on
    # disjoint CTAs. Only label blocks with the device's activity bit set.
    if kind == "k1_peer":
        if shared_layout == 7 and name.startswith("wq_b,"):
            return "wq_b, local RoPE and index query TP8 shard" if block >= 48 else "wq_b and local RoPE"
        return name
    if kind == "k2":
        if local_heads and index < 4:
            return None if index == 0 and not local_rows and not flags[0] & 1 else name
        if local_heads and index in (5, 6, 7):
            return None if index == 7 else name
        if split_query and index < 8:
            if index == 0:
                return name if qkv_tp8 and not local_rows else None
            if index in (1, 2, 6):
                return name
            index -= 1
        if shared_layout in (5, 13):
            if index == 3 and block >= 64:
                return "Scatter attention residual"
            if index == 10:
                return name
            if index == 11:
                if block == len(flags) - 1:
                    return "Publish FFN shards"
                return "Gather FFN partials and mixed input" if local_rows else "Gather FFN mixed input"
            if shared_layout == 5:
                rows = 6 if mtp else 1
                if index == 12 and local_rows:
                    if block == len(flags) - 1:
                        return "Publish router mask and hash IDs"
                    if 6 <= block < 6 + rows:
                        task = "FFN mHC logits"
                    elif block < rows:
                        task = "FFN RMSNorm and shared INT8"
                    else:
                        return "Engram buffer initialization"
                    return task + (" + Engram setup" if flags[0] & (1 << 17) and block < 6 * rows else "")
                if index == 13:
                    return "Shared gate+up" if block < 72 else "Router scores and broadcast"
                if index == 14:
                    if 6 <= block < 6 + local_rows:
                        return "Local dispatch INT8, shared SwiGLU and FFN Sinkhorn"
                    if block < 72:
                        return "Local dispatch INT8 and shared SwiGLU"
                    if block == len(flags) - 1:
                        return "Local dispatch INT8 and publish router scores"
                    return "Local dispatch INT8"
                if index == 15:
                    return None
                if index == 16:
                    return "Collect attention residual" if block < 72 else "Local Top-k"
                if index == 17:
                    return name
                if index == 18:
                    if block >= len(flags) - rows:
                        return "Routed gate+up and shared activation quantization"
                    return "Routed gate+up"
            if index == 12:
                return "FFN RMSNorm and shared INT8" if block < (6 if mtp else 1) else "Engram buffer initialization"
            if index == 14 and 12 <= block < 48:
                return "Collect attention residual" if block < 42 else "FFN Sinkhorn"
        if shared_layout in (11, 13):
            if index == 12:
                if block == len(flags) - 1:
                    return None
                if block >= 48:
                    return "FFN Sinkhorn"
                if block < 8 * local_rows:
                    return "FFN RMSNorm, shared INT8 and scatter"
                return "Engram buffer initialization"
            if index == 13:
                return "Shared gate+up" if block < 72 else "Router scores"
            if index == 14:
                if block == len(flags) - 1:
                    return "Publish router scores"
                if block < 6:
                    return "Shared gate+up reduction and SwiGLU"
                if block < 12:
                    return "Dispatch quantization"
                return "Top-k routing" if block < 72 + local_rows else "Clear dispatch routes"
            if index == 15:
                return "Shared activation quantization" if local_rows else "Publish shared activation"
        if shared_layout in (5, 9, 11, 13):
            if index == 16:
                return None
            if index == 17:
                rows = 6 if mtp else 1
                if block < 2 * rows:
                    task = "Copy routed input" if block < rows else "Copy shared activation"
                    return task + (" and gather Engram" if flags[-1] & (1 << 17) else "")
                return "Gather Engram"
            if index == 19:
                return "Routed activation quantization" if block < 36 else "Shared down"
            if index == 21:
                return name
        if shared_layout in (3, 7, 15):
            shared_rows = 6 if mtp and shared_layout == 15 else 1
            if index == 14:
                if block >= len(flags) - shared_rows:
                    if block < 72 + local_rows:
                        return "Top-k routing and shared expert input copy"
                    return "Shared expert input copy"
                return "Top-k routing" if block < 72 + local_rows else "Clear dispatch routes"
            if index == 15:
                return None if block == len(flags) - 1 else "Shared gate+up"
            if index == 16:
                if block < 48:
                    return "Receive expert inputs"
                if shared_layout in (7, 15):
                    return "Publish shared activation and gather Engram" if block == len(flags) - 1 else "Gather Engram"
                return "Shared activation gather and quantization" if block == len(flags) - 1 else "Gather Engram"
            if index == 17:
                return "Build HIPC work list"
            if index == 18 and shared_layout in (7, 15):
                if block < len(flags) - shared_rows:
                    return "Routed gate+up"
                if shared_layout == 15:
                    return "Shared activation quantization and publish" if local_rows else "Shared INT8 activation wait and copy"
                return "Shared activation gather and quantization"
            if index == 19:
                return "Shared down" if block >= 6 * shared_rows else "Routed activation quantization"
        # The signal CTA publishes and polls peers while other CTAs
        # run the shared expert. Count the handshake as synchronization.
        if index in (15, 21) and block == len(flags) - 1:
            return None
        if index in (2, 6):
            projection = "WO_A" if index == 2 else "WO_B"
            return f"Publish {projection} input" if local_rows else None
        if index in (4, 10):
            projection = "WO_A" if index == 4 else "WO_B"
            return None if local_rows else f"Publish {projection} results"
        if index == 1 and flags[-1] & (1 << 2):
            return "Sparse MLA combine, inverse RoPE and WO_A scatter"
        if index == 5 and local_rows and flags[local_rows] & (1 << 5):
            return "WO_B INT8 quantization and scatter"
    if local_rows == 0:
        if index == 0:
            return "EP epoch"
        if index == 12:
            return "Clear Engram IDs"
        if index == 14:
            return "Clear dispatch routes"
        if index == 17:
            return "Build HIPC work list"
    if kind == "k1":
        if index == 4:
            if shared_layout == 5 and local_rows <= block < local_rows + 64:
                return "SWA history check"
            if qkv_tp8 and block < local_rows:
                return "Attention RMSNorm, INT8 and QKV input publish"
            if qkv_early:
                return "Attention mHC partials"
            return "Attention RMSNorm and INT8" if block < 74 else "Attention mHC logits"
        if index == 5:
            if qkv_tp8 and flags[-1] & (1 << 5):
                if striped_query and flags[3] & (1 << 6):
                    first = 12 if mtp else 3
                    if first <= block < first + local_rows:
                        return "wq_a + wkv TP8 shard and attention mHC logits"
                    return "wq_a + wkv TP8 shard"
                if block != 74:
                    return "wq_a + wkv TP8 shard"
                if qkv_early:
                    return "wq_a + wkv TP8 shard and Attention mHC logits + Sinkhorn"
                return "wq_a + wkv TP8 shard and Attention Sinkhorn"
            if qkv_tp8 and block < 74:
                return "wq_a + wkv TP8 shard"
            return "wq_a + wkv projections" if block < 74 else "Attention Sinkhorn"
        if index == 6:
            if shared_layout == 31 and block < 2 * local_rows and block % 2 == 0:
                return "Q latent RMSNorm + INT8 and publish"
            if striped_query and mtp and 12 <= block < 18:
                return "Attention Sinkhorn and compressor projection" if flags[18] & (1 << 6) else "Attention Sinkhorn"
            if striped_query and not mtp and block == 3:
                return "Attention Sinkhorn"
            if qkv_tp8 and not mtp and block == 2:
                return "Copy raw QKV / compressor projection"
            if block < 12:
                return "Q latent RMSNorm + INT8" if block % 2 == 0 else "KV norm, RoPE + SWA store"
            return "Compressor projection" if block < 76 else "Index head weights"
        if index == 7:
            if striped_query:
                if 16 <= block < 24:
                    if shared_layout == 31:
                        return "wq_b, RoPE + SWA send" if block != 16 + rank else "wq_b, RoPE + local SWA"
                    return "wq_b, RoPE + Q latent send" if block != 16 + rank else "wq_b and RoPE"
                if block >= 48 and flags[76] & (1 << 6):
                    return "wq_b, RoPE + index queries"
                if block < local_rows and flags[18] & (1 << 6):
                    return "wq_b, RoPE + compressed KV store"
                return "wq_b and RoPE"
            if split_query and block >= 64:
                if shared_layout == 5 and block < 72:
                    return "Local SWA" if block == 64 + rank else "Send Q latent and SWA"
                return "Send Q latent" if block < 72 else "Index queries"
            # Stage 6 records the first compressor and index-weight tiles.
            # Wave 3 in blocks 48..79 handles index queries when scoring.
            if block < local_rows and flags[12] & (1 << 6):
                return "wq_b, RoPE + compressed KV store"
            if not split_query and block >= 48 and flags[76] & (1 << 6):
                return "wq_b, RoPE + index queries"
            return "wq_b and RoPE"
        if index == 8:
            return "Index key projection" if block < 8 else "Index query packing"
        if index == 9:
            if not flags[0] & (1 << 8):
                return "Direct pages"
            # The final stage before the activity sentinel is top-512.
            if flags[block] & (1 << (flags[0].bit_length() - 2)):
                return "Index key store"
    elif index == 12:
        if block >= local_rows:
            return "Engram buffer initialization"
        if not flags[6] & (1 << 12):
            return "FFN RMSNorm"
    elif index == 13:
        if block < 48:
            return "Router scores"
        return ("FFN Sinkhorn", "Dispatch quantization", "Shared input quantization")[(block - 48) // 6]
    elif index == 14:
        if block < 72:
            return "Shared gate+up"
        return "Top-k routing" if block < 72 + local_rows else "Clear dispatch routes"
    elif index == 15:
        return "Shared gate+up" if flags[6] & (1 << 15) else "Shared activation quantization"
    elif index == 16:
        if flags[6] & (1 << 15):
            # CTAs 48..53 quantize rows during receive. CTA 54 is
            # assigned only when the whole grid also gathers Engram.
            gather = flags[54] & (1 << 16)
            if 48 <= block < 48 + local_rows:
                return "Shared activation quantization" + (" and gather Engram" if gather else "")
            if block < 48:
                return "Receive expert inputs" + (" and gather Engram" if gather else "")
        if block >= 48:
            return "Gather Engram"
        if not flags[48] & (1 << 16):
            return "Receive expert inputs"
    elif index == 17 and block != 0:
        return "Shared down"
    return name


def _work_intervals(spans):
    """Union of CU work spans, leaving gaps wherever the whole grid is idle."""
    intervals = []
    for begin, end in sorted(spans):
        if intervals and begin <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((begin, end))
    return intervals


def _render_rank(trace, record, decode_steps, *, cu, writer):
    from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import cu_key, cu_label

    rank = record["rank"]
    convert, clocks = clock_mapping(record)
    raw = record["verifies"]
    mtp = raw[0].get("mtp", True)
    target = trace.track("Target Verify" if mtp else "Target Decode", rank)
    host_tracks = {kind: trace.track(f"CPU {kind}", rank) for kind in (("target", "draft") if mtp else ("target",))}
    for phase in record["host_phases"]:
        kind = phase["model"]
        label = "Draft" if kind == "draft" else phase["mode"]
        trace.span(host_tracks[kind], phase["start_ns"], phase["end_ns"], label,
                   f"{kind}_dispatch", rows=phase["rows"])
    local_rows = (6 if mtp else 1) if raw[0]["global_rows"][rank] else 0
    kinds = ("k1", "k2") if local_rows else ("k1_peer", "k2") if "k1_peer" in raw[0]["marks"] else ("k2",)
    kernels = {kind: trace.track(f"{kind.upper().replace('_', ' ')} launches by layer", rank) for kind in kinds}
    grids = trace.track("grid (all CUs): active work", rank)
    overlap = trace.track("grid (all CUs): overlapping stages", rank)
    tracks = {}
    anchors = []
    statistics_rows = []
    if [item["step"] for item in raw] != decode_steps:
        raise RuntimeError(f"Rank {rank}: capture steps {[item['step'] for item in raw]} != {decode_steps}")
    last_launch = None

    def render_kernel(rows, kind, step, layer, names):
        nonlocal last_launch
        flags = [row[0] >> 32 for row in rows]
        raw_layout = flags[0] >> len(names)
        qkv_tp8 = bool(raw_layout & (16 if kind == "k2" else 2))
        qkv_early = kind == "k1" and raw_layout in (7, 15, 31)
        striped_query = kind == "k1" and raw_layout in (15, 31)
        local_heads = kind == "k2" and bool(raw_layout & 32)
        layout = raw_layout & ~(16 | 32) if kind == "k2" else raw_layout
        layouts = {"k1": (1, 3, 5, 7, 15, 31), "k1_peer": (1, 3, 7), "k2": (1, 3, 5, 7, 9, 11, 13, 15)}
        if layout not in layouts[kind] or any(
            bits >> len(names) != raw_layout for bits in flags
        ):
            raise RuntimeError(f"Rank {rank}, decode step {step}, layer {layer}: missing {kind} CTA activity mask")
        # The split query schedule sends the latent to seven peers in K1.
        # In K2 it reuses the old WO_B transfer slot for query synchronization.
        # Older captures used at most 48 CTAs for that transfer.
        split_query = False
        if kind == "k1":
            split_query = striped_query or layout == 5 or sum(bool(bits & (1 << 7)) for bits in flags[64:72]) == 7
            if qkv_tp8:
                names = (*names[:5], "wq_a + wkv TP8 shard, Sinkhorn and QKV gather", *names[6:])
            if qkv_early and not mtp:
                names = (*names[:3], "FFN post and mixed input", "QKV input publish and attention mHC partials",
                         "wq_a + wkv TP8 shard, attention mHC logits, Sinkhorn and QKV gather", *names[6:])
            if striped_query and mtp:
                names = (*names[:4], "Attention RMSNorm, INT8 and QKV input publish", *names[5:])
            if layout == 5:
                names = (*names[:4], "Attention RMSNorm, INT8, mHC logits and SWA history check", *names[5:7],
                         "wq_b, RoPE, Q latent and SWA delta, compressed KV and index queries", *names[8:])
            if layout == 31:
                boundary = "FFN post, attention mHC partials" if mtp else "FFN post, mixed input"
                names = (*names[:3], f"{boundary} and SWA history check", *names[4:7],
                         "wq_b, RoPE, SWA delta, compressed KV and index queries", *names[8:])
            if striped_query and flags[3] & (1 << 6):
                names = (*names[:5], "wq_a + wkv TP8 shard, attention mHC logits and QKV gather",
                         "Q latent, SWA store, attention Sinkhorn and compressor projections", *names[7:])
        elif kind == "k1_peer" and layout in (3, 7):
            tail = "wq_b and local RoPE" if layout == 3 else "wq_b, local RoPE and index query TP8 shard"
            names = (*names[:-1], tail)
        elif kind == "k2":
            split_query = bool(flags[-1] & (1 << 7))
            if layout in (5, 9, 11, 13):
                if layout in (5, 13):
                    names = (*names[:9], "WO_B split-K reduction and attention mHC post",
                             "FFN partials and residual staging", "Gather FFN partials and mixed input", *names[12:])
                if layout == 13:
                    names = (*names[:12], "FFN RMSNorm, shared INT8 and Engram IDs", "TP8 router scores and shared gate+up",
                             "Top-k, dispatch, shared reduction, residual gather and Sinkhorn", *names[15:])
                elif layout == 11:
                    names = (*names[:12], "FFN RMSNorm, shared INT8 scatter, Sinkhorn and Engram IDs",
                             "TP8 router scores and shared gate+up", "Top-k, dispatch quantization and shared reduction",
                             *names[15:])
                if layout == 5:
                    names = (*names[:12], "FFN RMSNorm, shared INT8, mHC logits and Engram IDs",
                             "Router scores and broadcast with shared gate+up",
                             "Local dispatch INT8, shared reduction and Sinkhorn", "Wait for router scores",
                             "Local Top-k and residual gather", "Gather Engram",
                             "Routed gate+up and shared activation quantization", *names[19:])
                else:
                    names = (*names[:15], "Shared activation quantization", "EP dispatch publish and wait",
                             "Copy routed and shared inputs and gather Engram", *names[18:])
                names = (*names[:19], "Routed activation quantization / shared down", "Routed down by output column",
                         "TP8 weighted combine, shared add and return", "FFN output and mHC post")
            elif layout in (3, 7, 15):
                receive = ("Receive expert inputs and gather Engram" if layout in (7, 15)
                           else "Receive expert inputs, shared activation and gather Engram")
                gate = "Routed gate+up / shared activation exchange" if layout == 15 else (
                    "Routed gate+up / shared activation gather and quantization" if layout == 7 else names[18])
                names = (*names[:14], "Top-k routing / shared input copy", "EP dispatch publish / shared gate+up",
                         receive, "Build HIPC work list", gate, "Routed activation quantization / shared down",
                         *names[20:])
            elif flags[6] & (1 << 15):
                names = (*names[:14], "Top-k routing", "EP dispatch publish / shared gate+up",
                         "Receive expert inputs, shared activation and gather Engram", *names[17:])
            if split_query:
                names = (
                    "Query exchange", "Sparse MLA split" if local_rows else "wq_b, RoPE and return",
                    "Sparse MLA combine, inverse RoPE and WO_A scatter", *names[2:5],
                    "WO_B INT8 quantization and scatter", names[6], *names[8:],
                )
            if qkv_tp8 and not local_rows:
                names = ("wq_a + wkv input wait and copy", "wq_a + wkv TP8 shard",
                         "wq_b, RoPE and return", *names[3:])
            if local_heads:
                peer_input = "Local query projection and KV wait" if flags[0] & 1 else "Wait for selected KV"
                split = "Local-head sparse MLA split" if mtp else "Local-head MLA QK and KV decode"
                if mtp and any(f & (1 << 2) for f in flags):
                    split = "Local-head sparse MLA split, QK and KV decode"
                names = (
                    "Selected KV delta publish" if local_rows else peer_input,
                    split,
                    "Local-head MLA softmax and PV",
                    "Local-head MLA combine and inverse RoPE", names[4], "WO_A local max and scale exchange",
                    "WO_B INT8 shard and multicast", "Wait for WO_B shards", *names[8:],
                )
            if not local_rows and flags[0] & (1 << (len(names) - 1)):
                names = (*names[:-1], "Engram WKV")
        if any(values[0] < 0 or values[1] <= 0 or values[1:] != sorted(values[1:]) for values in rows):
            raise RuntimeError(f"Rank {rank}, decode step {step}, layer {layer}: malformed {kind} device marks")
        placements = [cu_key(row[0] & 0xffffffff) for row in rows]
        if len(set(placements)) != BLOCKS:
            raise RuntimeError(f"Rank {rank}, decode step {step}, layer {layer}: expected {BLOCKS} distinct CUs")
        if not tracks:
            tracks.update((unit, trace.track(cu_label(unit), cu)) for unit in sorted(placements))
        if set(placements) != tracks.keys():
            raise RuntimeError(f"Rank {rank}, decode step {step}, layer {layer}: CU set changed")
        timing = [[convert(tick) for tick in row[1:]] for row in rows]
        start = min(row[0] for row in timing)
        end = max(row[-1] for row in timing)
        if last_launch is not None and start < last_launch:
            raise RuntimeError(f"Rank {rank}: overlapping cooperative launch marks")
        last_launch = end
        kernel = "K1 peer" if kind == "k1_peer" else kind.upper()
        split_peer_wait = kind == "k1_peer" and len(names) >= 5
        trace.span(kernels[kind], start, end, f"Layer {layer:02d} {kernel}",
                   "k1" if kind == "k1_peer" else kind, step=step, layer=layer, rows=local_rows)
        grid_end = start
        for index, name in enumerate(names):
            # WO_B synchronizes locally unless its projection is split across ranks.
            local_wo_b = kind == "k2" and index == 8 and not split_query and not flags[-1] & (1 << 2)
            scope = "block" if local_wo_b else "grid"
            if kind == "k2" and layout in (5, 9, 11, 13):
                if index == 20 or (layout in (5, 11, 13) and index == 14) or (layout == 5 and index == 15):
                    scope = "block"
                elif index in (18, 21):
                    scope = "grid+peer"
            offset = 2 * index
            spans, waits = [], []
            idle_total = mixed_total = 0
            # On the BS1 source, signal CTA 79 shares its first timestamp
            # pair between the epoch handshake and a possible MLA tile.
            mixed_epoch = kind == "k2" and index == 0 and not split_query and local_rows and flags[-1] & (1 << 2)
            for block, (unit, row) in enumerate(zip(placements, timing)):
                begin, finish = row[offset:offset + 2]
                release = row[offset + 2] if index + 1 < len(names) else finish
                task = ""
                if flags[block] & (1 << index):
                    task = _cu_task(kind, index, block, name, flags, local_rows, split_query, layout,
                                    qkv_tp8, qkv_early, local_heads, striped_query, rank, mtp)
                # None denotes peer polling. An empty task denotes an unassigned CTA.
                mixed = finish - begin if mixed_epoch and block == BLOCKS - 1 else 0
                work = finish - begin if task and not mixed else 0
                peer_wait = finish - begin if task is None else 0
                wait = release - finish + peer_wait
                idle = release - begin - work - mixed
                waits.append(wait)
                idle_total += idle
                mixed_total += mixed
                if peer_wait and local_heads and index in (0, 7):
                    trace.span(tracks[unit], begin, finish, f"{kernel} {name}", "cu_peer",
                               step=step, layer=layer, block=block)
                if work:
                    spans.append((begin, finish))
                    if local_heads:
                        peer = index in (0, 5, 6, 7, 10)
                    elif kind == "k1_peer":
                        peer = index in (1, len(names) - 2) if split_peer_wait else index == 0
                    elif striped_query:
                        peer = index == 7 and 16 <= block < 24 and block != 16 + rank
                    elif split_query:
                        peer = index in (3, 5, 7, 10) if kind == "k2" else (
                            task == "SWA history check" or (index == 7 and 64 <= block < 72 and block != 64 + rank)
                        )
                    else:
                        peer = kind == "k2" and (index in (2, 4, 6, 7, 10) or (index == 0 and not local_rows))
                    if kind == "k2" and layout in (5, 13) and index in (10, 11):
                        peer = index == 11
                    if kind == "k2" and layout == 5 and 12 <= index <= 17:
                        peer = ((index in (12, 14) and block == BLOCKS - 1)
                                or (index == 13 and block >= 72) or index == 17)
                    if kind == "k2" and layout in (5, 13) and task in ("Scatter attention residual", "Collect attention residual"):
                        peer = True
                    if kind == "k2" and layout in (11, 13) and not local_rows:
                        peer |= (index == 14 and block == BLOCKS - 1) or index == 15
                    details = dict(step=step, layer=layer, block=block)
                    if split_peer_wait and index:
                        # Keep the gap blank and explain it on the following operation.
                        field = "idle_before_ns" if peer else "grid_wait_before_ns"
                        details[field] = begin - row[offset - 1]
                    trace.span(tracks[unit], begin, finish, f"{kernel} {task}", "cu_peer" if peer else "cu_compute",
                               **details)
                if split_peer_wait and index in (0, len(names) - 3):
                    # Older captures include the local shard barrier in the latent wait.
                    scope = "grid+peer" if index == 2 else "peer"
                    peer_wait = wait
                writer.writerow((rank, step, layer, kernel, cu_label(unit), block, name, task, int(work > 0),
                                 begin - trace.origin, work, finish - trace.origin, wait,
                                 scope if release > finish else "", peer_wait, idle, mixed))

            compute = 0
            for begin, finish in _work_intervals(spans):
                # A CTA can start mHC before another CTA finishes WO_B.
                lane = overlap if begin < grid_end else grids
                trace.span(lane, begin, finish, f"{kernel} {name}", "grid_stage",
                           step=step, layer=layer, active_cus=len(spans), rows=local_rows)
                grid_end = max(grid_end, finish)
                compute += finish - begin
            statistics_rows.append({
                "rank": rank, "step": step, "layer": layer, "kernel": kernel, "stage": name, "rows": local_rows,
                "active_cus": len(spans), "compute_us": compute / 1000,
                "median_wait_us": statistics.median(waits) / 1000, "max_wait_us": max(waits) / 1000,
                "mean_work_us": sum(end - start for start, end in spans) / (1000 * BLOCKS),
                "mean_idle_us": idle_total / (1000 * BLOCKS), "mixed_us": mixed_total / 1000,
            })
        return start, end

    windows = []
    for verify in raw:
        step, marks = verify["step"], verify["marks"]
        if (verify.get("mtp", True) != mtp or set(marks) != set(kinds)
                or bool(verify["global_rows"][rank]) != bool(local_rows)):
            raise RuntimeError(f"Rank {rank}, decode step {step}: expected {kinds}, got {tuple(marks)}")
        stages = STAGES.copy()
        # Captures made before the parallel radix passes have 12 K1 stages.
        if "k1" in marks and marks["k1"].shape == (LAYERS, BLOCKS, 25):
            stages["k1"] = (*stages["k1"][:11], stages["k1"][-1])
        # Older peer kernels timed input waiting and reading together.
        if "k1_peer" in marks and marks["k1_peer"].shape == (LAYERS, BLOCKS, 7):
            stages["k1_peer"] = ("wq_a + wkv input wait and copy", "wq_a + wkv TP8 shard", "wq_b, RoPE and return")
        if "k1_peer" in marks and marks["k1_peer"].shape == (LAYERS, BLOCKS, 11):
            stages["k1_peer"] = ("wq_a + wkv weight prefetch", *stages["k1_peer"][1:3], *stages["k1_peer"][-2:])
        for kind in kinds:
            if marks[kind].shape != (LAYERS, BLOCKS, 1 + 2 * len(stages[kind])):
                raise RuntimeError(f"Rank {rank}, decode step {step}: expected {LAYERS} full {kind} launches")
        for layer in range(LAYERS):
            for kind in kinds:
                span = render_kernel(marks[kind][layer].tolist(), kind, step, layer, stages[kind])
                if layer == 0 and kind == kinds[0]:
                    first = span[0]
                if kind != "k2":
                    anchors.append(span)
        label = "Verify" if mtp else "Decode"
        trace.span(target, first, last_launch, f"{label} {step}", "verify" if mtp else "decode", step=step)
        windows.append((step, first, last_launch))
    return anchors, statistics_rows, clocks, windows


def _render_steps(trace, rank, windows, mtp, rows, step_starts, gpu_windows):
    # CPU dispatch can be a full step ahead of the device. Prefer the HIP
    # boundaries when present, otherwise keep the host estimate around K1/K2.
    steps = trace.track("Decode Step", rank)
    previous = 0
    for i, (step, first, last) in enumerate(windows):
        if step in gpu_windows:
            begin, end = gpu_windows[step]
        else:
            begin = min(first, step_starts[step - 1]) if step <= len(step_starts) else first
            end = max(last, step_starts[step]) if step < len(step_starts) else last
        if i + 1 < len(windows):
            end = min(end, windows[i + 1][1])
        trace.span(steps, max(previous, begin), end, f"Decode Step {step}", "decode_step",
                   step=step, mtp=int(mtp), rows=rows)
        previous = end


def _gpu_slices(trace_processor, path):
    if Path(path).suffix == ".db":
        import sqlite3
        from contextlib import closing

        # hipprof writes a table per process. Keep the order across streams
        # and resolve kernel names in the originating process's string table.
        with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            names = {(pid, i): name for pid, i, name in db.execute(
                "SELECT PID, STR_ID, STR_NAME FROM STR_TABLE WHERE TYPE=6")}
            queries = []
            for table, in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                match = re.fullmatch(r"(HIPOPS|HIPCOPY)_[0-9_]+", table)
                if not match:
                    continue
                category = match[1]
                field = "Name" if category == "HIPOPS" else "Kind"
                queries.append(
                    f"SELECT dev_id,queue_id,BeginNs,DurationNs,pid,{field},'{category}' "
                    f'FROM "{table}" WHERE DurationNs > 0'
                )
            if not queries:
                raise RuntimeError(f"No HIP operation tables in {path}")
            for dev, stream, start, dur, pid, key, cat in db.execute(" UNION ALL ".join(queries) + " ORDER BY 3"):
                name = names[pid, int(key)] if cat == "HIPOPS" else f"HIP copy kind {key}"
                yield dev, int(stream), start, dur, name, cat
        return
    with TemporaryFile(mode="w+") as output:
        subprocess.run([str(trace_processor), "query", "--no-progress", "--format", "csv",
                        str(path), GPU_QUERY], stdout=output, check=True)
        output.seek(0)
        for row in csv.DictReader(output):
            match = DEVICE_STREAM.search(row["track"])
            if match:
                rank, stream, direction = match.groups()
                queue = int(stream) if stream else direction
                yield int(rank), queue, int(row["ts"]), int(row["dur"]), row["name"], row["category"]


def _launch_counts(kernels):
    """Count raw HIP operations, including work on other streams of the same rank."""

    starts = [i for i, name in enumerate(kernels) if KERNEL.search(name)]
    ends = [i for i, name in enumerate(kernels) if FULL_K2.search(name)]
    if not starts and not ends:
        return None
    k1_count = len(starts)
    if not starts:
        starts = ends
    if len(starts) % LAYERS or len(ends) != len(starts):
        raise RuntimeError(f"Incomplete target trace with {len(starts)} K1 and {len(ends)} K2 launches")
    layers = Counter()
    targets, steps = [], []
    for i, (first, last) in enumerate(zip(starts, ends)):
        if (k1_count and last <= first) or (i + 1 < len(starts) and last >= starts[i + 1]):
            raise RuntimeError(f"Unexpected K1/K2 launch order at layer {i % LAYERS}")
        # Charge kernels between two consecutive layers to the earlier
        # layer. The target ends at layer 39's K2, before the model head.
        final = (i + 1) % LAYERS == 0
        layers[(last + 1 if final else starts[i + 1]) - first] += 1
        if final:
            begin = starts[i + 1 - LAYERS]
            targets.append(last + 1 - begin)
            if i + 1 < len(starts):
                steps.append(starts[i + 1] - begin)
    step_key = "first_k1_to_next_first_k1" if k1_count else "first_k2_to_next_first_k2"
    return {"k1": k1_count, "k2": len(ends), "kernels_per_layer_histogram": dict(layers),
            "target_layer_kernels": targets, step_key: steps}


def _graph_window(operations, steps):
    """Select saved graph replays, including the draft and head outside the target graph."""

    # GraphCapture always records into the same buffers. Only the requested
    # replays are copied out. Eager launches already use <true> selectively.
    ends = [i for i, (_, _, _, _, name, cat) in enumerate(operations)
            if cat == "HIPOPS" and "dsv41_k2_graph" in name and FULL_K2.search(name)]
    if not ends:
        return operations, {}
    if (len(ends) % LAYERS or not steps or steps != sorted(set(steps))
            or not 1 <= steps[0] <= steps[-1] <= len(ends) // LAYERS):
        raise RuntimeError(f"Incomplete graph trace for steps {steps}: {len(ends)} K2 launches")

    # On the owner, slot preparation precedes the three draft stages.
    # Peers can already be waiting in their first FFN at that point.
    boundaries = []
    for layer in range(0, len(ends), LAYERS):
        begin = ends[layer - 1] + 1 if layer else 0
        for i in range(begin, ends[layer] + 1):
            name = operations[i][4]
            if (name in ("_verify_slots", "_verify_meta_kernel") or "dsv41_dspark_ffn" in name
                    or KERNEL.search(name) or i == ends[layer]):
                boundaries.append(i)
                break
    # The post-request clock probes and copies are outside the last replay.
    stop = next((i for i in range(ends[-1] + 1, len(operations))
                 if "sample_wall_clock_kernel" in operations[i][4]), len(operations))
    times = [operations[i][2] for i in boundaries]
    times.append(max(start + duration for _, _, start, duration, _, _ in operations[ends[-1]:stop]))
    boundaries.append(stop)
    selected = [op for step in steps for op in operations[boundaries[step - 1]:boundaries[step]]]
    return selected, {step: (times[step - 1], times[step]) for step in steps}


def _render_hip_gaps(trace, rank, windows, operations, offset):
    """Mark intervals between layer stacks with no recorded HIP operation on this rank."""
    busy = _work_intervals((start + offset, start + offset + duration)
                           for _, _, start, duration, _, _ in operations)
    track = trace.track("Between target steps (HIP)", rank)
    for (step, _, last), (next_step, first, _) in zip(windows, windows[1:]):
        if next_step != step + 1 or last >= first:
            continue
        cursor = last
        for start, end in busy:
            if end <= cursor:
                continue
            if start >= first:
                break
            trace.span(track, cursor, start, "No recorded HIP kernel or copy", "hip_gap", step=step)
            cursor = end
        trace.span(track, cursor, first, "No recorded HIP kernel or copy", "hip_gap", step=step)


def _render_hip(trace, anchors, path, processor, until, decode_steps, *, target_windows=None, graph=True):

    by_rank = {rank: [] for rank in anchors}
    for op in _gpu_slices(processor, path):
        if op[0] in by_rank:
            by_rank[op[0]].append(op)
    pairs = []
    counts = {}
    windows = {}
    selected = {}
    for rank, marks in anchors.items():
        # Direct launches can use the same local-grid kernels as HIP graph nodes.
        # Their profiled variants are already limited to the selected steps.
        operations, windows[rank] = _graph_window(by_rank[rank], decode_steps) if graph else (by_rank[rank], {})
        selected[rank] = operations
        launches = _launch_counts([name for _, _, _, _, name, cat in operations if cat == "HIPOPS"])
        if not launches or launches["k2"] != LAYERS * len(decode_steps):
            raise RuntimeError(f"GPU {rank}: incomplete HIP K2 trace for steps {decode_steps}")
        counts[rank] = launches
        matched = [(start, duration) for _, _, start, duration, name, cat in operations
                   if cat == "HIPOPS" and KERNEL.search(name)]
        if len(matched) != len(marks):
            raise RuntimeError(f"HIP trace has {len(matched)} profiled K1 launches on GPU {rank}, expected {len(marks)}")
        for (host_start, host_end), (hip_start, duration) in zip(marks, matched):
            pairs.append((rank, host_start, host_end, hip_start, hip_start + duration))
    if not pairs:
        raise RuntimeError("HIP clock alignment requires a rank with profiled K1 launches")
    deltas = [(begin + end - hip_begin - hip_end) // 2 for _, begin, end, hip_begin, hip_end in pairs]
    # The database uses absolute nanoseconds, which lose precision in
    # the float midpoint of two samples. Center before taking the median.
    offset = deltas[0] + round(statistics.median(delta - deltas[0] for delta in deltas))
    residual = max(abs(delta - offset) for delta in deltas)
    long_intervals = 0
    tolerance = 500_000
    for (rank, begin, end, hip_begin, hip_end), delta in zip(pairs, deltas):
        if abs(delta - offset) <= tolerance:
            continue
        # HIP can include a stall beyond the device marks. Require a matching
        # edge and keep the raw interval when it contains the instrumented work.
        start_gap = begin - (hip_begin + offset)
        end_gap = hip_end + offset - end
        if min(start_gap, end_gap) < -tolerance or min(abs(start_gap), abs(end_gap)) > tolerance:
            raise RuntimeError(f"GPU {rank}: HIP/K1 alignment differs by {abs(delta - offset) / 1000:.1f} us")
        long_intervals += 1
    streams = {}
    count = 0
    for rank, stream, start, duration, name, category in chain.from_iterable(selected.values()):
        start += offset
        # A queued final graph replay can finish after the last client token.
        if start < trace.origin or (not windows[rank] and start >= until):
            continue
        key = (rank, stream)
        lanes = streams.setdefault(key, [])
        lane = next((i for i, (_, end) in enumerate(lanes) if end <= start), len(lanes))
        if lane == len(lanes):
            title = f"HIP stream {stream}" + (f" ({lane + 1})" if lane else "")
            lanes.append((trace.track(title, rank), 0))
        track, _ = lanes[lane]
        lanes[lane] = (track, start + duration)
        trace.span(track, start, start + duration, name, "hip_copy" if category == "HIPCOPY" else "hip_kernel")
        count += 1
    if target_windows is not None:
        for rank, spans in target_windows.items():
            _render_hip_gaps(trace, rank, spans, by_rank[rank], offset)
    report = {"raw_trace": Path(path).name, "operations": count, "offset_ns": offset,
              "matched_k1_launches": len(deltas), "max_alignment_residual_ns": residual,
              "k1_extended_hip_intervals": long_intervals, "launches_by_rank": counts}
    return report, {rank: {step: (begin + offset, end + offset) for step, (begin, end) in spans.items()}
                    for rank, spans in windows.items()}


def export_serving_profile(directory, ranks, steps, *, hip_trace=None, trace_processor=None):
    import torch

    from bench_flash_next import save
    from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import PID_OFFSET

    ranks = sorted(ranks)
    requests = json.loads((directory / "requests.json").read_text())
    begin = min(req["start_monotonic_ns"] for req in requests)
    end = max(req["start_monotonic_ns"] + round(req["e2e_s"] * 1e9) for req in requests)
    trace = Trace(begin - 1_000_000)
    # Use the same process groups and PID ranges as the Qwen per-CU exporter.
    for rank in ranks:
        trace.process(f"rank {rank} (device stages)", rank)
    for rank in ranks:
        trace.process(f"rank {rank} (per-CU occupancy)", PID_OFFSET + rank)

    anchors = {}
    windows = {}
    launches_by_rank = {}
    local_rows_by_rank = {}
    csv_rows = []
    clocks = []
    decode_steps = None
    cu_path = directory / "cu-stages.csv.gz"
    cu_tmp = cu_path.with_suffix(".tmp")
    with gzip.open(cu_tmp, "wt", newline="", compresslevel=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank", "step", "layer", "kernel", "cu", "block", "stage", "task", "assigned",
                         "start_ns", "work_ns", "arrival_ns", "wait_ns", "barrier", "peer_wait_ns", "idle_ns", "mixed_ns"))
        for rank in ranks:
            record = torch.load(directory / "runtime" / f"rank-{rank}.pt", weights_only=True, map_location="cpu")
            observed = [verify["step"] for verify in record["verifies"]]
            if record["rank"] != rank or len(observed) != steps:
                raise RuntimeError(f"Rank {rank}: expected {steps} complete decode steps, got {observed}. "
                                   f"See runtime/rank-{rank}.pt for token counts.")
            if decode_steps is None:
                decode_steps = observed
                mtp = record["verifies"][0].get("mtp", True)
                graph = record.get("graph", True)
                # The serving profiler pins its first request to rank zero.
                phase = ("draft", "TARGET_VERIFY") if mtp else ("target", "DECODE")
                step_starts = [h["start_ns"] for h in record["host_phases"]
                               if (h["model"], h["mode"]) == phase]
            elif record["verifies"][0].get("mtp", True) != mtp or record.get("graph", True) != graph:
                raise RuntimeError(f"Rank {rank}: inconsistent decode mode")
            previous_k2 = trace.counts["k2"]
            local_rows_by_rank[rank] = record["verifies"][0]["global_rows"][rank]
            anchors[rank], rows, clock, windows[rank] = _render_rank(
                trace, record, decode_steps, cu=PID_OFFSET + rank, writer=writer,
            )
            launches_by_rank[rank] = {"k1": len(anchors[rank]), "k2": trace.counts["k2"] - previous_k2}
            clocks.append({"rank": rank, **clock})
            csv_rows.extend(rows)
    hip, gpu_windows = None, {}
    if hip_trace:
        if not trace_processor and Path(hip_trace).suffix != ".db":
            raise ValueError("A HIP Perfetto trace requires --trace-processor")
        hip, gpu_windows = _render_hip(trace, anchors, hip_trace, trace_processor, end + 1_000_000, decode_steps,
                                       target_windows=windows, graph=graph)
    for rank in ranks:
        sampled = gpu_windows.get(rank, {})
        if hip is None:
            coverage = trace.track("HIP capture", rank)
            trace.span(coverage, begin, max(end, windows[rank][-1][2]),
                       "No HIP trace supplied (K1/K2 device stages only)", "hip_not_collected")
        elif sampled:
            # Graph captures retain only the steps selected by the CU sampler.
            coverage = trace.track("HIP capture", rank)
            cursor = begin
            for first, last in sampled.values():
                trace.span(coverage, cursor, first, "Outside selected HIP decode steps", "hip_not_selected")
                cursor = last
            trace.span(coverage, cursor, end, "Outside selected HIP decode steps", "hip_not_selected")
        local_rows = (6 if mtp else 1) if local_rows_by_rank[rank] else 0
        _render_steps(trace, rank, windows[rank], mtp, local_rows, step_starts, sampled)
    output = directory / "deepseek_v41_serving_per_cu.pftrace"
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(trace.builder.serialize())
    temporary.replace(output)
    cu_tmp.replace(cu_path)
    with (directory / "grid-stages.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    save(directory / "trace-summary.json", {
        "trace": output.name, "decode_steps": decode_steps, "mtp": mtp, "ranks": list(ranks),
        "cu_tracks": BLOCKS * len(ranks), "tracks": trace.tracks, "k1_launches": sum(map(len, anchors.values())),
        "k2_full_launches": trace.counts["k2"], "launches_by_rank": launches_by_rank, "cu_stages": cu_path.name,
        "clock_alignment": clocks, "hip": hip,
        "hip_capture": "captured" if hip is not None else "not_collected", "events": trace.counts,
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--hip-trace", type=Path, help="raw HIP trace (default: serving.db in the run directory, if present)")
    parser.add_argument("--trace-processor", type=Path)
    args = parser.parse_args()
    hip_trace = args.hip_trace
    if hip_trace is None:
        default_trace = args.run_dir / ("serving.pftrace" if args.trace_processor else "serving.db")
        if default_trace.is_file():
            hip_trace = default_trace
    if (hip_trace and hip_trace.suffix != ".db" and not args.trace_processor
            or not hip_trace and args.trace_processor):
        parser.error("Supply a hipprof .db or a .pftrace with --trace-processor to merge native GPU streams")
    settings = json.loads((args.run_dir / "runtime" / "arm.json").read_text())
    print(export_serving_profile(args.run_dir, settings["ranks"], settings["steps"],
                                 hip_trace=hip_trace, trace_processor=args.trace_processor))


if __name__ == "__main__":
    main()
