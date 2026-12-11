"""CPU-only GLM config parsing and checkpoint defaults; no serving registration."""

import json
import os
import subprocess
import sys

from sgl_amd_mono.glm53_flash import HF_CONFIG, LINEAR_ATTN_CONFIG
from sgl_amd_mono.glm53_flash.gfx936.sglang_config import (
    Glm5NextConfig,
    Glm5NextTextConfig,
)


def test_missing_moe_frequency_and_kda_pattern_use_checkpoint_defaults():
    text = Glm5NextTextConfig()
    assert text.moe_layer_freq == 1
    assert text.linear_layer_ids == [i for i in range(45) if i % 4 != 3]
    assert text.full_attention_layer_ids == list(range(3, 45, 4))


def test_nested_text_config_overrides_outer_keys_and_preserves_geometry():
    config = Glm5NextConfig(
        hidden_size=8192,
        text_config={**HF_CONFIG, "linear_attn_config": LINEAR_ATTN_CONFIG},
    )
    assert config.hidden_size == config.text_config.hidden_size == 4096
    assert config.n_routed_experts == 288
    assert config.text_config.linear_attn_config["gate_lower_bound"] == -5


def test_auto_config_roundtrip_is_cpu_only_and_process_local(tmp_path):
    payload = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {**HF_CONFIG, "num_hidden_layers": 45, "head_dim": 0},
    }
    (tmp_path / "config.json").write_text(json.dumps(payload))
    code = """
import sys, torch
from transformers import AutoConfig
from sgl_amd_mono.glm53_flash.gfx936.sglang_config import register_transformers_config
register_transformers_config()
register_transformers_config()
c = AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)
assert c.architectures == ["Glm5NextForConditionalGeneration"]
assert c.get_text_config().head_dim == 0
assert c.text_config.moe_layer_freq == 1
assert c.num_attention_heads == 64 and c.kv_lora_rank == 512
assert not torch.cuda.is_initialized()
assert not any(name.startswith("sglang.") for name in sys.modules)
c.save_pretrained(sys.argv[2])
again = AutoConfig.from_pretrained(sys.argv[2], local_files_only=True)
assert again.text_config.to_dict() == c.text_config.to_dict()
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "saved")],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
