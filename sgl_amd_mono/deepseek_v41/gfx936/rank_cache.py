# SPDX-License-Identifier: Apache-2.0
"""Feed local EP experts, Engram rows and replicated tensors to DTK's loader."""

import json
import logging
import os
from pathlib import Path


MODEL = Path("/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8")
CACHE_ENV = "SGLANG_AMD_DSV41_RANK_CACHE"
MARKER = "cache-manifest.json"
RANKS = 8


def _rank_weights(self, model_config, model):
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if (p.tp_size, p.moe_ep_size, p.attn_dp_size, p.pp_size) != (RANKS, RANKS, RANKS, 1):
        raise ValueError("DeepSeek rank cache requires TP8/EP8/DP8 on one node")
    role = {"DeepseekV4ForCausalLM": "target", "DeepseekV4ForCausalLMDSpark": "draft"}[type(model).__name__]
    root = Path(os.environ[CACHE_ENV])
    manifest = json.loads((root / MARKER).read_text())
    if manifest["source"]["model_path"] != str(Path(model_config.model_path).resolve()):
        raise ValueError("DeepSeek rank cache belongs to a different model")
    paths = []
    for owner in ("common", str(p.tp_rank)):
        names = [name for name in manifest["files"] if name.startswith(f"{role}/{owner}/")]
        if not names:
            raise ValueError(f"Missing {role}/{owner} in {root}")
        paths.extend(str(root / name) for name in names)
    logging.getLogger(__name__).info("DeepSeek rank cache: %s rank=%d files=%d at %s",
                                     role, p.tp_rank, len(paths), root)
    source = self.Source.init_new(model_config, model)
    resolved = self.ResolvedSource(source, str(root / role), tuple(paths), True)
    return self._get_weights_iterator(source, resolved_source=resolved)


def _load_engram_rows(self, param, loaded_weight):
    # The original loader slices global rows. The cache already stores exactly
    # this rank's range. Keep the native host allocation and finish_load().
    if (self._shared or self.host_table is None or param.shape != loaded_weight.shape
            or param.dtype != loaded_weight.dtype):
        raise ValueError("Expected rank-local DeepSeek Engram host rows")
    param.data.copy_(loaded_weight)
    self.host_table.dirty = True


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.model_loader.loader.DefaultModelLoader._get_all_weights",
                          _rank_weights, HookType.REPLACE)
    HookRegistry.register("sglang.srt.layers.engram.EngramEmbedding._load_rows",
                          _load_engram_rows, HookType.REPLACE)
