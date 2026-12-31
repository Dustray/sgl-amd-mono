# SPDX-License-Identifier: Apache-2.0
"""BF16 vocabulary projection for ordinary decode and DSpark verify with a device-side top-1 reduction."""

from functools import cache
from pathlib import Path


@cache
def ops():
    from sgl_amd_mono.common.hip_ext import load

    root = Path(__file__).parent
    sources = {name: (root / name).read_text() for name in ("greedy_head.hip", "device.h")}
    return load("sgl_amd_mono_dsv41_greedy_head_gfx936", sources, "gfx936")


def pack_weight(weight):
    rows, hidden = weight.shape
    # Group all lanes' operands for a 16x16 MMAC tile in a contiguous span.
    tiles = weight.view(rows // 16, 16, hidden // 16, 16)
    return tiles.transpose(1, 2).contiguous().flatten(2)


def sharded_top1(hidden, packed_shard, first_id, *, source, group=None, return_score=False):
    """Project packed vocabulary shards. Broadcast overwrites the peers' hidden buffer."""
    import torch.distributed as dist

    rows = hidden.shape[0]
    if source is None:
        # A fixed slot for every DP rank lets all active sets share one graph.
        gathered = hidden.new_empty((dist.get_world_size(group) * rows, hidden.shape[1]))
        dist.all_gather_into_tensor(gathered, hidden, group=group)
        hidden = gathered
    else:
        dist.broadcast(hidden, src=source, group=group)
    key = ops().project_top1_key(hidden, packed_shard, first_id)
    dist.all_reduce(key, op=dist.ReduceOp.MAX, group=group)
    if source is None:
        key = key.narrow(0, dist.get_rank(group) * rows, rows)
    if return_score:
        return ops().top1_from_key(key)
    return key.bitwise_not_().bitwise_and_(0xFFFFFFFF)
