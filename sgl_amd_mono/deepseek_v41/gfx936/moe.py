# SPDX-License-Identifier: Apache-2.0
"""Rank-local expert path of K2, using the checkpoint's channelwise weights."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from ..gfx950.attention.plan import HIDDEN as HIDDEN
from ..gfx950.stages.dims import Dims

TP_SIZE = 8
EXPERTS = 384
TOPK = 6
INTER = Dims(TP_SIZE).inter_real


@cache
def _ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    return load(
        "sgl_amd_mono_dsv41_gfx936",
        {name: (root / name).read_text() for name in ("moe.hip", "device.h")},
        "gfx936",
    )


@dataclass(frozen=True)
class Projection:
    weight: torch.Tensor
    scale: torch.Tensor


@dataclass(frozen=True)
class MoeWeights:
    router: torch.Tensor
    bias: torch.Tensor
    routed: tuple[Projection, Projection, Projection]  # w1, w3, w2
    shared: tuple[Projection, Projection, Projection]

    def __call__(self, x: torch.Tensor, *, timeline: torch.Tensor | None = None):
        """One BF16 token to (rank partial, expert IDs, normalized router weights).

        The caller owns the TP sum and the HC residual on either side of this stage.
        """
        weights = [p.weight for p in (*self.routed, *self.shared)]
        scales = [p.scale for p in (*self.routed, *self.shared)]
        return _ops().moe(x, self.router, self.bias, weights, scales, timeline)
