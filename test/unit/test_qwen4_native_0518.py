# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono_0518.qwen4_native import fake_quant_compressed_kv
from sgl_amd_mono.qwen4_35b_a3b.gfx936.runner import Qwen4Decode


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


def test_qwen4_graph_capture_restores_inference_tensor_counters(monkeypatch):
    runtime = Qwen4Decode.__new__(Qwen4Decode)
    runtime.rank = runtime.steps = 0
    runtime.enabled = runtime.capturing_graph = False
    runtime.tail_pending = None
    runtime.peers = SimpleNamespace(device="cuda:0", check=lambda: None)
    with torch.inference_mode():
        launches = torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(runtime, "_execution_counters", lambda: (("kernels", launches, 83),))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    recording = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: recording)

    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True), batch_size=1, input_ids=torch.zeros(1),
    )

    def forward(input_ids, positions, forward_batch):
        assert runtime.enabled and not runtime.check_shadow
        if not recording:
            with torch.inference_mode():
                launches.add_(83)

    model = SimpleNamespace(forward=forward)
    runtime.runner = SimpleNamespace(model=model)

    def capture(graph_runner):
        nonlocal recording
        model.forward(batch.input_ids, None, batch)
        recording = True
        model.forward(batch.input_ids, None, batch)

    runtime.capture_graph(capture, SimpleNamespace(capture_bs=[1], disable_padding=True))
    assert model.forward is forward and not runtime.enabled and not runtime.capturing_graph
    assert runtime.check_shadow and runtime.captured_batch_sizes == [1] and launches.item() == 0
