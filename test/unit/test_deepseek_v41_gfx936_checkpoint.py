# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file

from sgl_amd_mono.deepseek_v41.gfx936 import checkpoint


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    # Keep the real TP8 partition axes, with small tensors for CPU-only checks.
    for name, value in {"EXPERTS": 2, "HIDDEN": 16, "INTER": 8, "TOPK": 1}.items():
        monkeypatch.setattr(checkpoint, name, value)
    groups = {}
    for name, layout, bits in (
        ("routed_experts", "pack-quantized", 4),
        ("shared_experts", "int-quantized", 8),
    ):
        groups[f"group_int{bits}_{name}"] = {
            "format": layout,
            "weights": {
                "type": "int",
                "strategy": "channel",
                "num_bits": bits,
                "symmetric": True,
            },
            "input_activations": {
                "type": "int",
                "strategy": "token",
                "num_bits": 8,
                "symmetric": True,
                "dynamic": True,
            },
        }
    config = {
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": 1,
            "hidden_size": 16,
            "moe_intermediate_size": 64,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "n_shared_experts": 1,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": groups,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    prefix = "layers.0.ffn"
    tensors = {
        f"{prefix}.gate.weight": torch.ones(2, 16, dtype=torch.bfloat16),
        f"{prefix}.gate.bias": torch.arange(2, dtype=torch.float32),
    }
    for expert in ("experts.0", "experts.1", "shared_experts"):
        packed = expert.startswith("experts")
        dtype = torch.int32 if packed else torch.int8
        for proj in ("w1", "w3", "w2"):
            n, k = (16, 64) if proj == "w2" else (64, 16)
            k //= 8 if packed else 1
            name = f"{prefix}.{expert}.{proj}"
            weight_name = name + (".weight_packed" if packed else ".weight")
            offset = 15 if expert == "experts.1" else 0
            tensors[weight_name] = (torch.arange(n * k).reshape(n, k) + offset).to(
                dtype
            )
            tensors[name + ".weight_scale"] = (
                torch.arange(n)
                .view(n, 1)
                .to(torch.bfloat16 if packed else torch.float32)
            )
    filename = "model.safetensors"
    save_file(tensors, tmp_path / filename)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, filename)})
    )
    return tmp_path, config, tensors


@pytest.mark.parametrize("rank", [0, 7])
def test_packed_and_shared_tp_shards(snapshot, rank):
    root, _, stored = snapshot
    weights = checkpoint.Checkpoint(root).load_moe(0, rank, torch.device("cpu"))
    width = 8
    lo, hi = rank * width, (rank + 1) * width
    for projections, expert, index in (
        (weights.routed, "experts.0", 0),
        (weights.routed, "experts.1", 1),
        (weights.shared, "shared_experts", None),
    ):
        suffix = ".weight" if index is None else ".weight_packed"
        factor = 1 if index is None else 8
        for proj, projection in zip(("w1", "w3", "w2"), projections):
            key = f"layers.0.ffn.{expert}.{proj}"
            weight, scale = projection.weight, projection.scale
            if index is not None:
                weight, scale = weight[index], scale[index]
            original, original_scale = (
                stored[key + suffix],
                stored[key + ".weight_scale"].view(-1),
            )
            if proj == "w2":
                assert torch.equal(weight, original[:, lo // factor : hi // factor])
                assert torch.equal(scale, original_scale)
            else:
                assert torch.equal(weight, original[lo:hi])
                assert torch.equal(scale, original_scale[lo:hi])
            assert weight.is_contiguous() and scale.is_contiguous()


def test_refuses_group_int4(snapshot):
    root, config, _ = snapshot
    config["quantization_config"]["config_groups"]["group_int4_routed_experts"][
        "weights"
    ]["group_size"] = 32
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="group_int4_routed_experts"):
        checkpoint.Checkpoint(root)


def test_attention_front_shards_only_wqb(snapshot, monkeypatch):
    root, config, _ = snapshot
    for key, value in {"N_HEADS": 16, "KV_DIM": 4, "Q_RANK": 8}.items():
        monkeypatch.setattr(checkpoint, key, value)
    config["text_config"].update(
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=4,
        q_lora_rank=8,
        rms_norm_eps=1e-20,
    )
    groups = config["quantization_config"]["config_groups"]
    groups["group_int8_attn_input"] = groups["group_int8_shared_experts"]
    (root / "config.json").write_text(json.dumps(config))
    prefix = "layers.0.attn"
    tensors = {
        f"{prefix}.q_norm.weight": torch.ones(8, dtype=torch.bfloat16),
        f"{prefix}.kv_norm.weight": torch.ones(4, dtype=torch.bfloat16),
    }
    for name, rows, cols in (("wq_a", 8, 16), ("wkv", 4, 16), ("wq_b", 64, 8)):
        tensors[f"{prefix}.{name}.weight"] = (
            torch.arange(rows * cols).view(rows, cols).to(torch.int8)
        )
        tensors[f"{prefix}.{name}.weight_scale"] = torch.arange(
            rows, dtype=torch.float32
        ).view(rows, 1)
    save_file(tensors, root / "attention.safetensors")
    index = root / "model.safetensors.index.json"
    weights = json.loads(index.read_text())
    weights["weight_map"].update(dict.fromkeys(tensors, "attention.safetensors"))
    index.write_text(json.dumps(weights))

    ckpt = checkpoint.Checkpoint(root)
    local = ckpt.load_attention_front(0, 7, torch.device("cpu"))
    assert torch.equal(local.wqa.weight, tensors[f"{prefix}.wq_a.weight"])
    assert torch.equal(local.wkv.weight, tensors[f"{prefix}.wkv.weight"])
    assert torch.equal(local.wqb.weight, tensors[f"{prefix}.wq_b.weight"][56:64])
    assert torch.equal(
        local.wqb.scale, tensors[f"{prefix}.wq_b.weight_scale"][56:64, 0]
    )


def test_process_local_config_preserves_model_type(snapshot):
    from transformers import AutoConfig

    from sgl_amd_mono.deepseek_v41.gfx936.sglang_config import register_config

    root, raw, _ = snapshot
    raw["architectures"] = ["DeepseekV41ForCausalLM"]
    raw["text_config"].update(
        model_type="deepseek_v41_text",
        compress_ratios=[2],
        max_position_embeddings=1048576,
        rope_theta=10000,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 65536,
        },
    )
    (root / "config.json").write_text(json.dumps(raw))
    register_config()
    register_config()
    config = AutoConfig.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    assert config.model_type == "deepseek_v41"
    assert config.architectures == ["DeepseekV41ForCausalLM"]
    assert config.text_config.compress_ratios == [2]
    assert config.text_config.max_position_embeddings == 1048576
    assert config.text_config.rope_parameters["rope_theta"] == 10000
    assert config.text_config.rope_parameters["factor"] == 16
    assert config.quantization_config == raw["quantization_config"]
