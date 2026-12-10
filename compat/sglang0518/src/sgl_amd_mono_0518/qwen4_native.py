# SPDX-License-Identifier: Apache-2.0
"""Process-local native Qwen4 compatibility for the SGLang 0.5.18 DTK runtime."""

from copy import deepcopy
from functools import wraps
import os
import sys

import torch


_installed = False


def fake_quant_compressed_kv(value: torch.Tensor) -> torch.Tensor:
    """Match SGLang's Qwen4 FP4 round-trip for BF16 KV storage."""
    # SGLang #55182: one E4M3FN scale per 16 values, with E2M1 ties to even.
    blocks = value.float().unflatten(-1, (-1, 16))
    scale = (blocks.abs().amax(dim=-1, keepdim=True) * (1.0 / 6.0)).clamp(2**-9, 448.0)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-6.0, 6.0)
    magnitude = scaled.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    dequantized = torch.round(magnitude / step) * step * torch.sign(scaled) * scale
    return dequantized.flatten(-2).to(value.dtype)


def install() -> None:
    global _installed
    if _installed:
        return

    from transformers import AutoConfig

    from sglang.srt.configs.qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )
    from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer
    from sglang.srt.runtime_context import get_model

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"

    original_from_dict = Qwen4ExpConfig.from_dict.__func__

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        if config_dict.get("model_type") != Qwen4MoeConfig.model_type:
            return original_from_dict(cls, config_dict, **kwargs)
        normalized = deepcopy(config_dict)
        normalized["model_type"] = Qwen4ExpConfig.model_type
        normalized["architectures"] = [
            "Qwen4ExpForConditionalGeneration" if name == "Qwen4MoeForConditionalGeneration" else name
            for name in normalized.get("architectures") or []
        ]
        text = normalized["text_config"]
        text["model_type"] = Qwen4ExpTextConfig.model_type
        text["source_model_type"] = Qwen4MoeConfig.model_type
        if isinstance(normalized.get("vision_config"), dict):
            normalized["vision_config"]["model_type"] = Qwen4ExpVisionConfig.model_type
        return original_from_dict(Qwen4ExpConfig, normalized, **kwargs)

    original_prepare = Qwen4ExpAttentionDecoderLayer._prepare_qkv_gate

    @wraps(original_prepare)
    def prepare_qkv_gate(self, positions, hidden_states, forward_batch):
        query, key, value, gate = original_prepare(self, positions, hidden_states, forward_batch)
        if (
            getattr(self.config, "source_model_type", None) == Qwen4MoeConfig.model_type
            and get_model().kv_cache_dtype != "fp4_e4m3_block16"
        ):
            key = fake_quant_compressed_kv(key)
            value = fake_quant_compressed_kv(value)
        return query, key, value, gate

    # The DTK HF parser reloads known configs through Qwen4ExpConfig.from_pretrained.
    # Normalize on both that path and the initial AutoConfig lookup.
    AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)
    Qwen4ExpConfig.from_dict = from_dict
    Qwen4ExpAttentionDecoderLayer._prepare_qkv_gate = prepare_qkv_gate
    _installed = True


def main() -> None:
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


# SGLang uses multiprocessing spawn for the TP workers. Each interpreter
# applies the compatibility hooks before it loads the model or tokenizer.
if __name__ in {"__main__", "__mp_main__"}:
    install()
    if os.environ.get("SGLANG_AMD_QWEN4_MONO") == "1":
        from .qwen4_mono import register

        register()
if __name__ == "__main__":
    main()
