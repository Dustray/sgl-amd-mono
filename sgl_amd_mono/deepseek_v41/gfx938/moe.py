# SPDX-License-Identifier: Apache-2.0
"""Single-request TP8 routed MoE over SGLang's loaded channel INT4 weights."""

from functools import cache
from pathlib import Path

import torch

from sgl_amd_mono.common import hip_ext

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 5120, 288, 384, 6


@cache
def on_gfx938(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx938"


@cache
def load_moe():
    source = Path(__file__).with_name("moe.hip")
    return hip_ext.load("dsv41_gfx938_int4", {source.name: source.read_text()}, "gfx938")


def routed_moe(x, ids, weights, w13, w2, s13, s2, *, out, scale):
    load_moe().routed_moe(x, ids, weights, w13, w2, s13, s2, out, scale)
    return out
