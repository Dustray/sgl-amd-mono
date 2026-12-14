# SPDX-License-Identifier: Apache-2.0
"""DTK W8A8 output projection and shared expert launches."""

from functools import cache
from pathlib import Path


@cache
def _ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    return load("sgl_amd_mono_dsv41_dense_gfx936",
                {name: (root / name).read_text() for name in ("dense.hip", "attention_output.h", "dense_tiles.h", "device.h")}, "gfx936")


def output_projection(x, down, *, weight_a=None, positions=None, frequencies=None, timeline=None):
    return _ops().output_projection(x, down.weight, down.scale, weight_a, positions, frequencies, timeline)


def shared_expert(x, gate_up, down, *, quantized=(None, None), timeline=None):
    return _ops().shared_expert(x, gate_up.weight, gate_up.scale, down.weight, down.scale,
                                *quantized, timeline)
