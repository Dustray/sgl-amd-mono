# SPDX-License-Identifier: Apache-2.0
"""The rank-local W4A8 experts between DeepEP dispatch and combine."""

from functools import cache
from pathlib import Path


@cache
def _ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    return load(
        "sgl_amd_mono_dsv41_ep_gfx936",
        {name: (root / name).read_text() for name in ("expert_parallel.hip", "expert_tiles.h", "dense_tiles.h", "device.h")},
        "gfx936",
    )


def masked_experts(x, x_scale, counts, gate_up, gate_up_scale, down, down_scale, *, timeline=None):
    """Compute live expert rows and leave padding to the DeepEP combine mask."""
    return _ops().masked_experts(x, x_scale, counts, gate_up, gate_up_scale, down, down_scale, timeline)


def masked_and_shared(x, x_scale, counts, gate_up, gate_up_scale, down, down_scale,
                      shared_input, shared_gate_up, shared_down, shared_out, quantized, *, timeline=None):
    return _ops().masked_and_shared(
        x, x_scale, counts, gate_up, gate_up_scale, down, down_scale, shared_input,
        shared_gate_up.weight, shared_gate_up.scale, shared_down.weight, shared_down.scale, shared_out,
        *quantized, timeline,
    )
