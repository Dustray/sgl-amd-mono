"""CPU coverage of the original FP8 checkpoint's gfx936 bring-up contracts."""

import json

import pytest
import torch
from safetensors.torch import save_file

from sgl_amd_mono.glm53_flash import HF_CONFIG, LINEAR_ATTN_CONFIG
from sgl_amd_mono.glm53_flash.gfx936 import reference
from sgl_amd_mono.glm53_flash.gfx936.contract import (
    ContractError,
    inspect_model,
    native_support,
)
from sgl_amd_mono.glm53_flash.gfx936.weights import Checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    text = {
        **HF_CONFIG,
        "num_hidden_layers": 45,
        "first_k_dense_replace": 3,
        "hidden_act": "silu",
        "mla_use_nope": True,
        "linear_attn_config": {
            **LINEAR_ATTN_CONFIG,
            "kda_layers": [i for i in range(45) if i % 4 != 3],
            "full_attn_layers": [i for i in range(45) if i % 4 == 3],
        },
    }
    # The provided checkpoint omits this field; the config class defaults it to 1.
    text.pop("moe_layer_freq")
    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    weight = ((torch.arange(1024 * 1024).reshape(1024, 1024) % 29 - 14) / 8).to(
        torch.float8_e4m3fn
    )
    scales = torch.arange(1, 65, dtype=torch.float32).reshape(8, 8) / 64
    tensors = {
        "projection.weight": weight,
        "projection.weight_scale_inv": scales,
        "small.weight": torch.ones(512, 1024, dtype=torch.float8_e4m3fn),
        "small.weight_scale_inv": torch.ones(4, 8),
    }
    save_file(tensors, tmp_path / "part.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": {k: "part.safetensors" for k in tensors}}
        )
    )
    return tmp_path, config, tensors


def test_checkpoint_geometry_is_distinct_from_quark(checkpoint):
    path, _, _ = checkpoint
    report = inspect_model(path)
    assert report["geometry"]["tp"] == 8
    assert len(report["kda_layers"]) == 34 and len(report["dsa_layers"]) == 11
    assert report["quantization"]["weight_block_size"] == [128, 128]
    assert report["serving_ready"] is False


@pytest.mark.parametrize(
    "value,expected", [(1.0625, 1.0), (1.1875, 1.25), (-1.0625, -1.0), (-1.1875, -1.25)]
)
def test_dynamic_fp8_activation_ties_and_bf16_exclusion(value, expected):
    from sgl_amd_mono.glm53_flash.gfx936.weights import LinearWeight

    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    x[0, 0], x[0, -1] = value, 448
    w = torch.zeros(1, 128)
    w[0, 0] = 1
    fp8 = LinearWeight(w.to(torch.float8_e4m3fn), torch.ones(1, 1))
    assert reference.linear(x, fp8, "fp8").item() == expected
    assert reference.linear(x, fp8, "bf16").item() == value
    assert reference.linear(x, LinearWeight(w.bfloat16()), "fp8").item() == value


def test_dynamic_fp8_quantization_uses_independent_groups_and_finite_zero_scale():
    x = torch.ones(2, 384, dtype=torch.bfloat16)
    x[:, 128:256] *= 16
    x[:, 256:] = 0
    x[1] *= 2
    quantized, scales = reference.quantize_activation(x)
    assert quantized.dtype == torch.float8_e4m3fn
    assert torch.equal(quantized[:, :128].float(), torch.full((2, 128), 448.0))
    assert torch.equal(quantized[:, 256:].float(), torch.zeros(2, 128))
    assert scales[0, 1] == 16 * scales[0, 0]
    assert torch.equal(scales[1, :2], 2 * scales[0, :2])
    assert bool(torch.isfinite(scales).all() and (scales > 0).all())


@pytest.mark.parametrize(
    "field,value",
    [
        ("quant_method", "quark"),
        ("fmt", "e5m2"),
        ("weight_block_size", [64, 128]),
        ("activation_scheme", "static"),
    ],
)
def test_other_quantization_contracts_are_rejected(checkpoint, field, value):
    path, config, _ = checkpoint
    config["quantization_config"][field] = value
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ContractError, match=field):
        inspect_model(path)


def test_layer_pattern_and_parallelism_are_checked(checkpoint):
    path, config, _ = checkpoint
    with pytest.raises(ContractError, match="TP8"):
        inspect_model(path, 4)
    config["text_config"]["linear_attn_config"]["kda_layers"].remove(0)
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ContractError, match="kda_layers"):
        inspect_model(path)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_fp8_slices_include_the_matching_block_scale_grid(checkpoint, axis, rank):
    path, _, tensors = checkpoint
    loaded = Checkpoint(path, rank).linear("projection", axis)
    weight, scales = (
        tensors["projection.weight"],
        tensors["projection.weight_scale_inv"],
    )
    expected = weight.float() * scales.repeat_interleave(128, 0).repeat_interleave(
        128, 1
    )
    slices = [slice(None), slice(None)]
    slices[axis] = slice(rank * 128, (rank + 1) * 128)
    torch.testing.assert_close(
        loaded.dequantize(), expected[tuple(slices)], rtol=0, atol=0
    )
    assert loaded.weight.dtype == torch.float8_e4m3fn and loaded.weight.is_contiguous()


def test_misaligned_fp8_shard_is_rejected(checkpoint):
    with pytest.raises(ContractError, match="align"):
        Checkpoint(checkpoint[0]).linear("small", 0)


def test_cached_safetensors_reader_is_reused_and_closes_without_invalidating_values(
    checkpoint, monkeypatch
):
    import sgl_amd_mono.glm53_flash.gfx936.weights as weights

    original, opened = weights.safe_open, []

    def counted(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(weights, "safe_open", counted)
    with Checkpoint(checkpoint[0], cache_readers=True) as loader:
        first = loader.linear("projection", 0)
        second = loader.linear("projection", 1)
        assert len(opened) == 1
    assert not loader._readers
    expected = checkpoint[2]["projection.weight"].float()
    torch.testing.assert_close(first.weight.float(), expected[:128], rtol=0, atol=0)
    torch.testing.assert_close(second.weight.float(), expected[:, :128], rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["torch", "numpy"])
def test_fp8_shards_preserve_every_byte_pattern_including_nan_and_negative_zero(
    checkpoint, backend
):
    path, _, _ = checkpoint
    raw = torch.arange(1024 * 1024).remainder(256).to(torch.uint8).reshape(1024, 1024)
    save_file({"raw.weight": raw.view(torch.float8_e4m3fn)}, path / "raw.safetensors")
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["raw.weight"] = "raw.safetensors"
    index_path.write_text(json.dumps(index))
    for rank in (0, 7):
        with Checkpoint(path, rank, read_backend=backend) as loader:
            value = loader.tensor("raw.weight", 1)
        assert value.dtype == torch.float8_e4m3fn and value.is_contiguous()
        assert torch.equal(
            value.view(torch.uint8), raw[:, rank * 128 : (rank + 1) * 128]
        )


@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_numpy_reader_preserves_shards_and_owned_values_after_close(
    checkpoint, axis, dtype
):
    path, _, _ = checkpoint
    source = torch.randn(32, 64).to(dtype)
    save_file({"raw.weight": source}, path / "raw.safetensors")
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["raw.weight"] = "raw.safetensors"
    index_path.write_text(json.dumps(index))
    with Checkpoint(path, 7, read_backend="numpy") as loader:
        value = loader.tensor("raw.weight", axis)
        assert len(loader._maps) == 1
    assert not loader._maps
    slices = [slice(None), slice(None)]
    if axis is not None:
        width = source.shape[axis] // 8
        slices[axis] = slice(7 * width, 8 * width)
    assert value.dtype == dtype and value.is_contiguous()
    torch.testing.assert_close(value, source[tuple(slices)], atol=0, rtol=0)


def test_missing_tensor_and_mtp_layer_fail_explicitly(checkpoint):
    c = Checkpoint(checkpoint[0])
    with pytest.raises(ContractError, match="Missing checkpoint tensor"):
        c.tensor("absent")
    with pytest.raises(ContractError, match="MTP"):
        c.layer(45)
    with pytest.raises(ContractError, match="Dense"):
        c.dense(3)
    with pytest.raises(ContractError, match="DSA"):
        c.kda(3)


def test_serving_probe_reports_missing_dependencies_without_imports(tmp_path):
    report = native_support(tmp_path)
    assert not report["ready"] and len(report["missing"]) == 3
    for name in report["missing"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert native_support(tmp_path)["ready"]


def test_mhc_zero_logits_and_asymmetric_post_orientation():
    x = torch.arange(2 * 4 * 7, dtype=torch.float32).reshape(2, 4, 7).to(torch.bfloat16)
    mixed, post, comb = reference.hc_pre(
        x, torch.zeros(24, 28), torch.ones(3), torch.zeros(24)
    )
    torch.testing.assert_close(mixed, (x.float().sum(1) * (0.5 + 1e-6)).to(x.dtype))
    torch.testing.assert_close(post, torch.ones(2, 4))
    assert torch.allclose(comb.sum(-1), torch.ones(2, 4), atol=2e-6)
    assert torch.allclose(comb.sum(-2), torch.ones(2, 4), atol=2e-6)
    # A cyclic permutation is not symmetric: this catches a transposed residual mix.
    comb = torch.eye(4).roll(1, 1).expand(2, -1, -1)
    output = reference.hc_post(torch.zeros(2, 7), x, torch.zeros(2, 4), comb)
    torch.testing.assert_close(output, x.roll(1, 1), rtol=0, atol=0)


def test_swiglu_uses_the_glm_asymmetric_clamp():
    gate = torch.tensor([-20.0, 20.0])
    up = torch.tensor([-20.0, 20.0])
    expected = torch.nn.functional.silu(torch.tensor([-20.0, 10.0])) * torch.tensor(
        [-10.0, 10.0]
    )
    torch.testing.assert_close(reference.swiglu(gate, up), expected)


def test_kda_state_uses_value_key_orientation_and_advances_conv_once():
    qkv = torch.zeros(2, 3, 1, 128, dtype=torch.bfloat16)
    qkv[:, :2, :, 3] = 1
    qkv[:, 2, :, 7] = 1
    conv = torch.zeros(2, 3, 1, 128, 3, dtype=torch.bfloat16)
    state = torch.zeros(2, 1, 128, 128)
    conv_weight = torch.zeros(3, 1, 128, 4, dtype=torch.bfloat16)
    conv_weight[..., -1] = 1
    args = (
        qkv,
        torch.zeros(2, 1),
        torch.zeros(2, 1, 128),
        torch.zeros(2, 1, 128),
        conv_weight,
        torch.zeros(1),
        torch.zeros(1, 128),
        torch.ones(128),
        conv,
        state,
    )
    result = reference.kda_step(*args)
    assert state[:, :, 7, 3].min() > 0 and state[:, :, 3, 7].abs().max() == 0
    assert torch.count_nonzero(state) == 2
    torch.testing.assert_close(conv[..., -1], qkv, rtol=0, atol=0)
    assert torch.count_nonzero(conv[..., :-1]) == 0
    first = state.clone()
    reference.kda_step(*args)
    assert not torch.equal(state, first)
    torch.testing.assert_close(conv[..., -2], qkv, rtol=0, atol=0)
    assert torch.isfinite(result).all()


def test_kda_safe_gate_is_bounded_sigmoid():
    qkv = torch.zeros(1, 3, 1, 128, dtype=torch.bfloat16)
    conv = torch.zeros(1, 3, 1, 128, 3, dtype=torch.bfloat16)
    state = torch.ones(1, 1, 128, 128)
    reference.kda_step(
        qkv,
        torch.zeros(1, 1),
        torch.full((1, 1, 128), 100.0),
        torch.zeros(1, 1, 128),
        torch.zeros(3, 1, 128, 4),
        torch.zeros(1),
        torch.zeros(1, 128),
        torch.ones(128),
        conv,
        state,
    )
    # At a huge positive forget input, decay saturates at exp(-5), not zero.
    torch.testing.assert_close(
        state, torch.full_like(state, torch.exp(torch.tensor(-5.0)))
    )


def test_glm_router_bias_changes_selection_but_not_normalized_weights():
    from sgl_amd_mono.glm53_flash.gfx936.runtime import route

    hidden = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    weight = torch.zeros(288, 4)
    weight[:, 0] = torch.arange(288) / 30
    bias = torch.zeros(288)
    bias[:8] = 100
    indices, weights = route(hidden, weight, bias)
    assert indices.tolist() == [list(range(7, -1, -1))]
    raw = torch.sigmoid(weight[indices[0], 0])
    torch.testing.assert_close(weights[0], raw / raw.sum() * 2.5)
    indices, weights = route(hidden, torch.zeros_like(weight), torch.zeros_like(bias))
    assert indices.tolist() == [list(range(8))]
    torch.testing.assert_close(weights, torch.full((1, 8), 2.5 / 8))


def test_projection_packing_preserves_fp8_block_scales_and_shares_storage():
    from sgl_amd_mono.glm53_flash.gfx936.weights import (
        LinearWeight,
        pack_output_projections,
    )

    weights = []
    for rows, base in ((128, 1), (256, 3)):
        codes = (torch.arange(rows * 256) % 127).to(torch.uint8).reshape(rows, 256)
        scales = torch.arange(
            base, base + rows // 128 * 2, dtype=torch.float32
        ).reshape(rows // 128, 2)
        weights.append(LinearWeight(codes.view(torch.float8_e4m3fn), scales))
    packed, views = pack_output_projections(weights)
    assert torch.equal(
        packed.dequantize(), torch.cat([w.dequantize() for w in weights])
    )
    for original, view in zip(weights, views):
        assert torch.equal(
            view.weight.view(torch.uint8), original.weight.view(torch.uint8)
        )
        assert (
            view.weight.untyped_storage().data_ptr()
            == packed.weight.untyped_storage().data_ptr()
        )
        assert (
            view.scale.untyped_storage().data_ptr()
            == packed.scale.untyped_storage().data_ptr()
        )


def test_projection_packing_rejects_misaligned_fp8_scale_boundary():
    from sgl_amd_mono.glm53_flash.gfx936.weights import (
        LinearWeight,
        pack_output_projections,
    )

    from sgl_amd_mono.glm53_flash.gfx936.contract import ContractError

    bad = LinearWeight(
        torch.zeros((64, 128), dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.ones((1, 1)),
    )
    with pytest.raises(ContractError, match="aligned 128x128"):
        pack_output_projections([bad, bad])
