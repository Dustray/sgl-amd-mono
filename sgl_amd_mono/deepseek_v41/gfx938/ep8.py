# SPDX-License-Identifier: Apache-2.0
"""DeepEP low-latency projections over the installed DTK HIPC N32 weights."""

from functools import cache
from pathlib import Path

import torch

from sgl_amd_mono.common import hip_ext

HIDDEN, INTERMEDIATE = 5120, 2304


@cache
def load_ep8():
    source = Path(__file__).with_suffix(".hip")
    return hip_ext.load("dsv41_gfx938_ep8_int4", {source.name: source.read_text()}, "gfx938")


def project(x, sx, weights, sw, mask):
    out = torch.empty((*x.shape[:2], sw.shape[1]), dtype=torch.bfloat16, device=x.device)
    load_ep8().project(x, sx, weights, sw, mask, out)
    return out
