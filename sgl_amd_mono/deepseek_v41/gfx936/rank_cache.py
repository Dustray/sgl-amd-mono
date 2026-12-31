# SPDX-License-Identifier: Apache-2.0
"""Load the target's K2 shards and feed native weights to DTK's loader."""

import json
import logging
import os
from pathlib import Path


MODEL = Path("/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8")
CACHE_ENV = "SGLANG_AMD_DSV41_RANK_CACHE"
ROUTED_ENV = "SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8"
MARKER = "cache-manifest.json"
RANKS = 8
TP8_VERSION = 2
ROUTED_KEYS = ("w1", "s1", "w3", "s3", "w2", "s2")


def _load_routed(experts, path):
    from safetensors import safe_open

    if not experts.use_hcu_w4a8_reference or experts.intermediate_size_per_partition != 2304:
        raise ValueError("DeepSeek TP8 cache requires gfx936 channel W4A8 experts")
    # DTK has already allocated exactly the required number of packed words
    # and BF16 scales. Write K2's six tensors straight into those allocations.
    w1, w3 = experts.w13_weight_packed.detach().view(2, 384, 288, 640)
    s1, s3 = experts.w13_weight_scale.detach().view(2, 384, 288)
    w2 = experts.w2_weight_packed.detach().view(384, 640, 288)
    s2 = experts.w2_weight_scale.detach().view(384, 640)
    buffers = (w1, s1, w3, s3, w2, s2)
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != set(ROUTED_KEYS):
            raise ValueError(f"Invalid DeepSeek TP8 projections in {path}")
        for name, dst in zip(ROUTED_KEYS, buffers):
            src = f.get_tensor(name)
            if src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError(f"Invalid DeepSeek TP8 tensor {name} in {path}")
            dst.copy_(src, non_blocking=True)
    # Neither the native weight mapper nor its HIPC postprocessor should
    # interpret the final K2 layout as checkpoint-format EP parameters.
    experts.quant_method = None
    for prefix in ("w13", "w2"):
        for suffix in ("packed", "scale", "shape"):
            delattr(experts, f"{prefix}_weight_{suffix}")
    experts._mono_tp8_weights = buffers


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
    tp8 = os.environ.get(ROUTED_ENV) == "1"
    if manifest["version"] != (TP8_VERSION if tp8 else 1):
        raise ValueError(f"DeepSeek cache layout does not match the requested expert mode: {root}")
    if tp8 and role == "target":
        for layer in model.model.layers:
            path = root / "routed" / str(p.tp_rank) / f"{layer.self_attn.layer_id}.safetensors"
            _load_routed(layer.mlp.experts, path)
        logging.getLogger(__name__).info("DeepSeek direct TP8: rank=%d layers=%d", p.tp_rank, len(model.model.layers))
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
