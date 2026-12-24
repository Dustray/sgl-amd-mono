# SPDX-License-Identifier: Apache-2.0
"""Bounded device timestamps for eager and captured decode requests."""

import json
import os
from pathlib import Path
from time import monotonic_ns

import torch

from . import GRAPH_ENV
from .k1 import ops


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
PROFILE_STATE = "amd_deepseek_v41_profile"
_recorder = None


def _sample_clock():
    probe = torch.empty((1,), device="cuda", dtype=torch.int64)
    host = torch.empty((1,), pin_memory=True, dtype=torch.int64)
    op = ops()
    op.sample_wall_clock(probe, host)
    samples = [op.sample_wall_clock(probe, host) for _ in range(11)]
    return min(samples, key=lambda item: item[1] - item[0])


class DecodeCapture:
    def __init__(self, recorder, step, global_rows, rank, *, mtp):
        self.recorder = recorder
        self.step = step
        self.mtp = mtp
        self.global_rows = global_rows
        self.kinds = ("k1", "k2") if global_rows[rank] else ("k2",)
        self.marks = {}
        self.launches = 0

    def timeline(self, kind, layer, x):
        if not self.launches and self.kinds == ("k2",) and kind == "k1_peer":
            self.kinds = ("k1_peer", "k2")
        index, slot = divmod(self.launches, len(self.kinds))
        rows = (6 if self.mtp else 1) if "k1" in self.kinds else 0
        if kind != self.kinds[slot] or layer != index or layer >= LAYERS or x.shape[0] != rows:
            raise RuntimeError(f"Unexpected {kind} layer {layer} with {x.shape[0]} rows at launch {self.launches}")
        if kind not in self.marks:
            self.marks[kind] = torch.empty(
                (LAYERS, BLOCKS, 1 + 2 * len(STAGES[kind])), device=x.device, dtype=torch.int64,
            )
        self.launches += 1
        return self.marks[kind][layer]

    def adopt(self, marks):
        """Snapshot persistent HIP-graph timeline buffers for this decode step."""
        if self.launches or self.marks:
            raise RuntimeError(f"Decode Step {self.step} already recorded target launches")
        if self.kinds == ("k2",) and set(marks) == {"k1_peer", "k2"}:
            self.kinds = ("k1_peer", "k2")
        if set(marks) != set(self.kinds):
            raise RuntimeError(f"Decode Step {self.step} graph marks {tuple(marks)} do not match {self.kinds}")
        for kind, source in marks.items():
            expected = (LAYERS, BLOCKS, 1 + 2 * len(STAGES[kind]))
            if tuple(source.shape) != expected:
                raise RuntimeError(f"Decode Step {self.step} graph {kind} marks have shape {tuple(source.shape)}")
            self.marks[kind] = source.clone()
        self.launches = len(self.kinds) * LAYERS

    def finish(self):
        expected = len(self.kinds) * LAYERS
        if self.launches != expected:
            raise RuntimeError(f"Decode Step {self.step} recorded {self.launches} of {expected} target launches")
        self.recorder.verifies.append(self)

    def export(self):
        return {"step": self.step, "mtp": self.mtp, "global_rows": self.global_rows,
                "marks": {kind: marks.cpu() for kind, marks in self.marks.items()}}


class GraphCapture:
    """Persistent timeline buffers captured into a BS1 target HIP graph."""

    def __init__(self, device, *, mtp, local_rows, peer_k1=False):
        self.local_rows = local_rows
        if peer_k1 and local_rows:
            raise ValueError("Peer K1 is only supported on a zero-row rank")
        self.kinds = ("k1_peer", "k2") if peer_k1 else ("k1", "k2") if local_rows else ("k2",)
        self.marks = {
            kind: torch.empty((LAYERS, BLOCKS, 1 + 2 * len(STAGES[kind])), device=device, dtype=torch.int64)
            for kind in self.kinds
        }
        self.launches = 0

    def timeline(self, kind, layer, x):
        index, slot = divmod(self.launches, len(self.kinds))
        if kind != self.kinds[slot] or layer != index or layer >= LAYERS or x.shape[0] != self.local_rows:
            raise RuntimeError(f"Unexpected graph {kind} layer {layer} with {x.shape[0]} rows at launch {self.launches}")
        self.launches += 1
        return self.marks[kind][layer]

    def finish(self):
        expected = len(self.kinds) * LAYERS
        if self.launches != expected:
            raise RuntimeError(f"Graph recorded {self.launches} of {expected} target launches")


class Recorder:
    def __init__(self):
        self.directory = Path(os.environ["SGLANG_AMD_DSV41_PROFILE_DIR"])
        self.arm = None
        self.before = None
        self.step = 0
        self.considered = []
        self.verifies = []
        self.host = []
        self.saved = False
        self.completed = []

    def begin(self, rank, batch):
        if len(self.verifies) >= self.arm["steps"]:
            return None
        # DTK reports IDLE on EP peers even during a target verify. All
        # ranks share the same unpadded DP counts, including zero-row peers.
        mtp = self.arm["mtp"]
        mode = batch.forward_mode
        if not (mode.is_idle() or (mode.is_target_verify() if mtp else mode.is_decode())):
            return None
        self.step += 1
        rows = batch.original_global_num_tokens_cpu
        if rows is None:
            rows = batch.global_num_tokens_cpu
        self.considered.append({"step": self.step, "global_rows": rows})
        if rows is None or [i for i, count in enumerate(rows) if count] != self.arm["request_ranks"]:
            return None
        if self.step <= self.arm.get("skip", 0):
            return None
        return DecodeCapture(self, self.step, rows, rank, mtp=mtp)

    def status(self, rank):
        path = self.directory / "arm.json"
        if path.is_file():
            arm = json.loads(path.read_text())
            if arm != self.arm:
                self.arm = arm
                self.step = 0
                self.considered.clear()
                self.verifies.clear()
                self.host.clear()
                self.completed.clear()
                self.saved = False
                self.before = _sample_clock()
        if self.before is not None and not self.saved and (self.directory / "stop").exists():
            after = _sample_clock()
            record = {
                "rank": rank, "clock_khz": ops().wall_clock_khz(), "graph": os.environ.get(GRAPH_ENV) == "1",
                "clock_before": self.before, "clock_after": after,
                "host_phases": self.host, "considered": self.considered,
                "verifies": [verify.export() for verify in self.verifies],
            }
            path = self.directory / f"rank-{rank}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(record, temporary)
            temporary.replace(path)
            self.completed = [[verify.step, verify.launches // len(verify.kinds)] for verify in self.verifies]
            self.verifies.clear()
            self.saved = True
        return {"rank": rank, "armed": self.before is not None, "saved": self.saved, "verifies": self.completed}


def _get_recorder():
    global _recorder
    if _recorder is None:
        _recorder = Recorder()
    return _recorder


def profile_status():
    from sglang.srt.runtime_context import get_parallel

    return _get_recorder().status(get_parallel().tp_rank)


def begin_step(rank, batch):
    recorder = _get_recorder()
    return recorder.begin(rank, batch) if recorder.before is not None and not recorder.saved else None


def model_forward(kind, call, *args, **kwargs):
    recorder = _get_recorder()
    if recorder.before is None or recorder.saved:
        return call(*args, **kwargs)
    # The target wrapper receives the original method in front of the model arguments.
    batch = args[4 if kind == "target" else 3]
    mode = batch.forward_mode
    if mode.is_idle() and kind == "draft":
        return call(*args, **kwargs)
    started = monotonic_ns()
    result = call(*args, **kwargs)
    recorder.host.append({
        "model": kind, "mode": mode.name, "rows": 0 if mode.is_idle() or batch.input_ids is None else batch.input_ids.shape[0],
        "start_ns": started, "end_ns": monotonic_ns(),
    })
    return result
