# SPDX-License-Identifier: Apache-2.0
"""Full target K1 for single-row decode and six-row verification on gfx936."""

from functools import cache
from pathlib import Path


@cache
def ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    names = (
        "k1.hip", "front_tiles.h", "attention_cache.h", "hc_boundary.h", "engram.h",
        "low_ratio.h", "ep_exchange.h", "tp_cache.h", "tp_post.h", "attention_output.h", "expert_tiles.h",
        "dense_tiles.h", "device.h",
    )
    return load("sgl_amd_mono_dsv41_k1_gfx936", {n: (root / n).read_text() for n in names}, "gfx936")
