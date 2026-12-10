# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys

import pytest
import torch

from sgl_amd_mono_0518.qwen4_native import fake_quant_compressed_kv


def test_fp4_kv_round_trip_uses_e2m1_ties_to_even():
    # A block maximum of 6 makes its FP8 scale exactly 1.
    data = torch.tensor(
        [6, 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, -5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0],
        dtype=torch.bfloat16,
    )
    expected = torch.tensor(
        [6, 4, 4, 2, 2, 1, 1, 0, -4, -4, -2, -2, -1, -1, 0, 0],
        dtype=torch.bfloat16,
    )
    values = torch.stack((data, torch.zeros_like(data)), dim=-1)
    actual = fake_quant_compressed_kv(values.T)
    torch.testing.assert_close(actual, torch.stack((expected, torch.zeros_like(data))), rtol=0, atol=0)


def test_dtk_parser_keeps_the_qwen4_source_type_after_reload(tmp_path):
    pytest.importorskip("sglang.srt.utils.hf_transformers.config")
    config_path = tmp_path / "config.json"
    original = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "ple_layer_ids": [2],
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    config_path.write_text(json.dumps(original))
    # The config alias and class hook are process-local, just as in the launcher.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from sgl_amd_mono_0518.qwen4_native import install
from sglang.srt.utils.hf_transformers import get_config

install()
install()
config = get_config(sys.argv[1], trust_remote_code=False)
assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
assert config.text_config.source_model_type == "qwen4_moe"
assert config.text_config.hidden_size == 2048
assert config.text_config.short_conv_state_shape == (8192, 9)
""",
            str(tmp_path),
        ],
        check=True,
    )
    assert json.loads(config_path.read_text()) == original
