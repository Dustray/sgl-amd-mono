# SPDX-License-Identifier: Apache-2.0
"""gfx936 K2 HIP build."""

from functools import cache
from pathlib import Path


@cache
def ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    names = (
        "k2.hip", "front_tiles.h", "sparse_attention.h", "tp_cache.h", "tp_post.h", "tp_attention.h",
        "attention_cache.h", "attention_output.h", "k3_profile.h",
        "hc_boundary.h", "engram.h", "ep_exchange.h", "expert_tiles.h", "routed_tp8.h", "prefill_tp8.h",
        "dense_tiles.h", "draft_sampling.h", "device.h",
    )
    return load("sgl_amd_mono_dsv41_k2_gfx936", {n: (root / n).read_text() for n in names}, "gfx936")
