# SPDX-License-Identifier: Apache-2.0
"""Bounded, opt-in device timestamps for real eager DSpark requests."""

import json
import os
from pathlib import Path
from time import monotonic_ns

import torch

from .attention_front import _ops


BLOCKS = 80
LAYERS = 40
STAGES = (
    "Input INT8 quantization",
    "wq_a + wkv projections",
    "Q latent RMSNorm + INT8 quantization",
    "wq_b projection",
)
EXPERT_STAGES = (
    "Build expert work list",
    "Expert gate/up + SwiGLU",
    "Expert activation INT8 quantization",
    "Expert down projection",
)
DENSE_STAGES = {
    "full": (
        "Sparse MLA split / EP epoch", "Sparse MLA combine", "Inverse RoPE", "wo_a BF16 projection",
        "wo_b INT8 quantization", "wo_b INT8 projection", "Attention mHC post",
        "FFN mHC partials and RMSNorm", "Sinkhorn, router and dispatch quantization",
        "Top-k routing", "EP dispatch publish / shared gate+up", "Receive expert inputs",
        "Build HIPC work list / shared activation", "Routed gate+up / shared down",
        "Routed activation and down / EP combine / FFN mHC post",
    ),
    "output": ("Inverse RoPE", "wo_a BF16 projection", "wo_b INT8 quantization", "wo_b INT8 projection"),
    "shared": ("Shared input INT8 quantization", "Shared gate/up + SwiGLU", "Shared activation INT8 quantization",
               "Shared down projection"),
}
PROFILE_STATE = "amd_deepseek_v41_profile"
_recorder = None


def _sample_clock():
    probe = torch.empty((1,), device="cuda", dtype=torch.int64)
    host = torch.empty((1,), pin_memory=True, dtype=torch.int64)
    ops = _ops()
    ops.sample_wall_clock(probe, host)
    samples = [ops.sample_wall_clock(probe, host) for _ in range(11)]
    return min(samples, key=lambda item: item[1] - item[0])


class VerifyCapture:
    def __init__(self, recorder, step, global_rows):
        self.recorder = recorder
        self.step = step
        self.global_rows = global_rows
        self.marks = None
        self.layers = []
        self.expert_marks = None
        self.expert_layers = []
        self.expert_with_shared = []
        self.dense = {}

    def timeline(self, layer, x, operand, *, fused_swa=False):
        if self.marks is None:
            self.marks = torch.empty(
                (LAYERS, BLOCKS, 1 + 2 * len(STAGES)), device=x.device, dtype=torch.int64,
            )
        if len(self.layers) >= LAYERS:
            raise RuntimeError("DeepSeek K1 profile exceeded its layer buffer")
        timeline = self.marks[len(self.layers)]
        rows = x.shape[0]
        # The weights and quantization scratch are aligned. An externally quantized
        # input may have a 4-byte alignment and select the scalar projection.
        matrix = rows == 6 and (operand is None or operand[0].data_ptr() % 8 == 0)
        self.layers.append({"layer": layer, "rows": rows, "prequantized": operand is not None,
                            "matrix": matrix, "fused_swa": fused_swa})
        return timeline

    def expert_timeline(self, layer, x, *, shared=False):
        if self.expert_marks is None:
            self.expert_marks = torch.empty(
                (LAYERS, BLOCKS * (2 + 2 * len(EXPERT_STAGES))), device=x.device, dtype=torch.int64,
            )
        if len(self.expert_layers) >= LAYERS:
            raise RuntimeError("DeepSeek K2 profile exceeded its layer buffer")
        timeline = self.expert_marks[len(self.expert_layers)]
        self.expert_layers.append(layer)
        if shared:
            self.expert_with_shared.append(layer)
        return timeline

    def dense_timeline(self, name, layer, x, options):
        if name not in self.dense:
            marks = torch.empty((LAYERS, BLOCKS, 1 + 2 * len(DENSE_STAGES[name])),
                                device=x.device, dtype=torch.int64)
            self.dense[name] = marks, []
        marks, layers = self.dense[name]
        if len(layers) >= LAYERS:
            raise RuntimeError(f"DeepSeek {name} profile exceeded its layer buffer")
        timeline = marks[len(layers)]
        layers.append({"layer": layer, "rows": x.shape[0], **options})
        return timeline

    def finish(self):
        if self.layers:
            self.recorder.verifies.append(self)

    def export(self):
        record = {"step": self.step, "global_rows": self.global_rows, "layers": self.layers,
                  "marks": self.marks[:len(self.layers)].cpu()}
        if self.expert_marks is not None:
            record.update(expert_layers=self.expert_layers,
                          expert_marks=self.expert_marks[:len(self.expert_layers)].cpu(),
                          expert_with_shared=self.expert_with_shared)
        if self.dense:
            record["dense"] = {name: {"layers": layers, "marks": marks[:len(layers)].cpu()}
                               for name, (marks, layers) in self.dense.items()}
        return record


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
                "rank": rank, "clock_khz": _ops().wall_clock_khz(),
                "clock_before": self.before, "clock_after": after,
                "host_phases": self.host, "considered": self.considered,
                "verifies": [verify.export() for verify in self.verifies],
            }
            path = self.directory / f"rank-{rank}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(record, temporary)
            temporary.replace(path)
            self.completed = [[verify.step, len(verify.layers)] for verify in self.verifies]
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
