# SPDX-License-Identifier: Apache-2.0
"""K1's W8A8 projections, latent norms and optional fused RoPE and SWA store."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from .moe import Projection


@cache
def _ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    return load(
        "sgl_amd_mono_dsv41_attn_gfx936",
        {
            name: (root / name).read_text()
            for name in ("attention_front.hip", "front_tiles.h", "attention_cache.h", "device.h")
        },
        "gfx936",
    )


@dataclass(frozen=True)
class SwaCache:
    positions: torch.Tensor
    frequencies: torch.Tensor
    buffer: torch.Tensor
    slots: torch.Tensor
    page_size: int


@dataclass(frozen=True)
class AttentionFrontWeights:
    wqa: Projection
    wkv: Projection
    wqb: Projection
    q_norm: torch.Tensor
    kv_norm: torch.Tensor

    def __call__(self, normalized: torch.Tensor, *, timeline: torch.Tensor | None = None,
                 raw_qkv: bool = False, quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
                 ties_to_even: bool = False, scale_product_first: bool = False,
                 lightop_rms_quant: bool = False, swa: SwaCache | None = None,
                 q_output: torch.Tensor | None = None):
        """Post-HC BF16 rows to Q, KV (or raw QKV for cache write), and Q latent."""
        return _ops().attention_front(
            normalized,
            [p.weight for p in (self.wqa, self.wkv, self.wqb)],
            [p.scale for p in (self.wqa, self.wkv, self.wqb)],
            self.q_norm,
            self.kv_norm,
            timeline,
            raw_qkv or swa is not None,
            *(quantized or (None, None)),
            ties_to_even,
            scale_product_first,
            lightop_rms_quant,
            *((swa.positions, swa.frequencies, swa.buffer, swa.slots, swa.page_size)
              if swa is not None else (None, None, None, None, 0)),
            q_output,
        )
