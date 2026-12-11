# SPDX-License-Identifier: Apache-2.0
"""Opt-in device-side decode timing for Qwen4 gfx936."""

import os
from pathlib import Path

import torch

from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import CUTiming
from sgl_amd_mono.qwen38_flash_next.gfx936.gdn import GDNProgram
from sgl_amd_mono.qwen38_flash_next.gfx936.qsa import QSAProgram
from sgl_amd_mono.qwen38_flash_next.gfx936.stage_timing import StageTiming


class DecodeCapture:
    def __init__(self, runtime, directory):
        self.runtime = runtime
        self.directory = Path(directory)
        self.first = int(os.environ["SGLANG_AMD_QWEN4_PROFILE_FIRST_STEP"])
        self.count = int(os.environ["SGLANG_AMD_QWEN4_PROFILE_STEPS"])
        if self.first < 1 or self.count < 1:
            raise ValueError("Qwen4 profile first step and step count must be positive")
        self.last = self.first + self.count - 1
        self.timing = None
        self.graph_steps = []

    def begin(self, step):
        if step != self.first:
            return
        runtime = self.runtime
        device = runtime.peers.device
        self.programs = {
            "post_hc": runtime.peers.program,
            "gdn": GDNProgram.get(device, qwen4=True),
            "qsa": QSAProgram.get(device, qwen4=True),
            "ple": runtime.ple.program,
            "io": runtime.io.program,
        }
        # A Qwen4 step uses about 2,475 marks per block.
        records = max(8192, self.count * 3400 + 1024)
        self.timing = CUTiming(device, runtime.rank, records=records), StageTiming(device, runtime.rank, records=records)
        cu, stage = self.timing
        for program in self.programs.values():
            cu.attach(program)
            stage.attach(program)

    def finish(self, step, graph_replay):
        if self.timing is None:
            return
        if graph_replay:
            self.graph_steps.append(step)
        if step != self.last:
            return
        cu, stage = self.timing
        self.detach()
        blocks, cu_dropped = cu.read()
        stages, stage_dropped = stage.read()
        rank = self.runtime.rank
        if cu_dropped or stage_dropped or any(not block.numel() for block in blocks):
            raise RuntimeError(f"Qwen4 rank {rank} has incomplete device timing records")
        path = self.directory / f"rank-{rank}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({
            "rank": rank,
            "steps": list(range(self.first, self.last + 1)),
            "graph_steps": self.graph_steps,
            "blocks": [block.clone() for block in blocks],
            "stages": stages.clone(),
            "clock_khz": self.runtime.peers.program.information["clock_khz"],
            "programs": {name: program.manifest for name, program in self.programs.items()},
        }, temporary)
        temporary.replace(path)

    def detach(self):
        if self.timing is None:
            return
        torch.cuda.synchronize(self.runtime.peers.device)
        for timing in self.timing:
            timing.detach()
        self.timing = None
