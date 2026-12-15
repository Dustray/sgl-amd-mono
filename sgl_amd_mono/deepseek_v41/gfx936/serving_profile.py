# SPDX-License-Identifier: Apache-2.0
"""Bounded, opt-in device timestamps for real eager DSpark requests."""

import json
import os
from pathlib import Path
from time import monotonic_ns

import torch

from .k1 import ops


BLOCKS = 80
LAYERS = 40
STAGES = {
    "k1": (
        "Engram INT8 quantization", "Engram WKV", "Engram gate",
        "FFN post and attention mHC partials", "Attention RMSNorm and INT8",
        "wq_a + wkv projections and Sinkhorn", "Q latent, SWA store and compressor projections",
        "wq_b, RoPE, compressed KV and index queries", "Index key projection and query packing",
        "Index key store and direct pages", "Index logits", "Index top-512",
    ),
    "k2": (
        "Sparse MLA split / EP epoch", "Sparse MLA combine and inverse RoPE", "wo_a BF16 projection",
        "wo_b INT8 quantization", "wo_b INT8 projection", "Attention mHC post and FFN partials",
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


class VerifyCapture:
    def __init__(self, recorder, step, global_rows):
        self.recorder = recorder
        self.step = step
        self.global_rows = global_rows
        self.marks = {}
        self.launches = 0

    def timeline(self, kind, layer, x):
        expected = ("k1", "k2")[self.launches % 2]
        if kind != expected or layer != self.launches // 2 or layer >= LAYERS or x.shape[0] != 6:
            raise RuntimeError(f"Unexpected {kind} layer {layer} with {x.shape[0]} rows at launch {self.launches}")
        if kind not in self.marks:
            self.marks[kind] = torch.empty(
                (LAYERS, BLOCKS, 1 + 2 * len(STAGES[kind])), device=x.device, dtype=torch.int64,
            )
        self.launches += 1
        return self.marks[kind][layer]

    def finish(self):
        if self.launches != 2 * LAYERS:
            raise RuntimeError(f"Verify {self.step} recorded {self.launches} of {2 * LAYERS} target launches")
        self.recorder.verifies.append(self)

    def export(self):
        return {"step": self.step, "global_rows": self.global_rows,
                "marks": {kind: marks.cpu() for kind, marks in self.marks.items()}}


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
        self.step += 1
        if len(self.verifies) >= self.arm["steps"]:
            return None
        # DTK publishes the same unpadded token counts on all attention-DP ranks.
        # Select rounds where all requested ranks have work in the same forward.
        rows = batch.original_global_num_tokens_cpu
        if rows is None:
            rows = batch.global_num_tokens_cpu
        self.considered.append({"step": self.step, "global_rows": rows})
        if (
            rank not in self.arm["ranks"] or not batch.forward_mode.is_target_verify()
            or (rows is not None and len(rows) == 8 and any(rows[index] == 0 for index in self.arm["ranks"]))
        ):
            return None
        return VerifyCapture(self, self.step, rows)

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
                "rank": rank, "clock_khz": ops().wall_clock_khz(),
                "clock_before": self.before, "clock_after": after,
                "host_phases": self.host, "considered": self.considered,
                "verifies": [verify.export() for verify in self.verifies],
            }
            path = self.directory / f"rank-{rank}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(record, temporary)
            temporary.replace(path)
            self.completed = [[verify.step, verify.launches // 2] for verify in self.verifies]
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


def begin_verify(rank, batch):
    recorder = _get_recorder()
    return recorder.begin(rank, batch) if recorder.before is not None and not recorder.saved else None


def model_forward(kind, call, *args, **kwargs):
    recorder = _get_recorder()
    if recorder.before is None or recorder.saved:
        return call(*args, **kwargs)
    # The target wrapper receives the original method in front of the model arguments.
    batch = args[4 if kind == "target" else 3]
    mode = batch.forward_mode
    if mode.is_idle():
        return call(*args, **kwargs)
    started = monotonic_ns()
    result = call(*args, **kwargs)
    recorder.host.append({
        "model": kind, "mode": mode.name, "rows": 0 if batch.input_ids is None else batch.input_ids.shape[0],
        "start_ns": started, "end_ns": monotonic_ns(),
    })
    return result
