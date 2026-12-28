# SPDX-License-Identifier: Apache-2.0
"""DeepSeek serving hooks for galaxyprof."""

import json
import os
from pathlib import Path

from sgl_amd_mono.common.galaxyprof import Frame, Session

from . import GRAPH_ENV


BLOCKS = 80
LAYERS = 40
PROFILE_STATE = "amd_deepseek_v41_profile"
_recorder = None


class DecodeStep:
    def __init__(self, recorder, step):
        self.recorder = recorder
        self.step = step
        self.frame = None

    def timeline(self, kind, layer, x):
        if self.frame is None:
            self.frame = Frame(self.recorder.session.lib, x.shape[0], kind == "k1_peer")
        return self.frame.timeline(kind, layer, x)

    def adopt(self, frame):
        if self.frame is not None:
            raise RuntimeError("Duplicate galaxyprof step")
        self.frame = frame

    def finish(self):
        if self.frame is None:
            raise RuntimeError("No target launches")
        self.recorder.session.snapshot(self.frame)
        self.recorder.completed.append([self.step, LAYERS])


class Recorder:
    def __init__(self):
        self.directory = Path(os.environ["SGLANG_AMD_DSV41_PROFILE_DIR"])
        self.arm = None
        self.session = None
        self.completed = []

    def begin(self, batch):
        if self.session is None:
            return None
        # Zero-row EP peers report IDLE and still participate in the target step.
        mode = batch.forward_mode
        if not (mode.is_idle() or (mode.is_target_verify() if self.arm["mtp"] else mode.is_decode())):
            return None
        rows = batch.original_global_num_tokens_cpu
        if rows is None:
            rows = batch.global_num_tokens_cpu
        step = self.session.begin(rows)
        return DecodeStep(self, step) if step else None

    def status(self, rank):
        path = self.directory / "arm.json"
        if path.is_file():
            arm = json.loads(path.read_text())
            if arm != self.arm:
                self.session = Session("deepseek", arm, rank, os.environ.get(GRAPH_ENV) == "1")
                self.arm = arm
                self.completed.clear()
        if self.session is not None and (self.directory / "stop").exists():
            self.session.finish(self.directory / f"rank-{rank}.gprof")
            self.session = None
        return {
            "rank": rank, "armed": self.arm is not None,
            "saved": self.arm is not None and self.session is None, "verifies": self.completed,
        }


def _get_recorder():
    global _recorder
    if _recorder is None:
        _recorder = Recorder()
    return _recorder


def profile_status():
    from sglang.srt.runtime_context import get_parallel

    return _get_recorder().status(get_parallel().tp_rank)


def begin_step(batch):
    return _get_recorder().begin(batch)


def model_forward(kind, batch, call, *args, **kwargs):
    session = _get_recorder().session
    if session is None:
        return call(*args, **kwargs)
    mode = batch.forward_mode
    if mode.is_idle() and kind == "draft":
        return call(*args, **kwargs)
    rows = 0 if mode.is_idle() or batch.input_ids is None else batch.input_ids.shape[0]
    return session.forward(kind, mode.name, rows, call, *args, **kwargs)
