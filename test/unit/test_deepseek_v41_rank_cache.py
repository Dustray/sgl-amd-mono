# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

import bench_deepseek_v41 as bench
from sgl_amd_mono.deepseek_v41.gfx936 import rank_cache
from tools import deepseek_v41_cache as cache


@pytest.fixture
def snapshot(tmp_path):
    config = {"model_type": "deepseek_v41_text", "n_routed_experts": 384,
              "dspark_n_routed_experts": 128, "num_hidden_layers": 40}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    values = {
        "embed.weight": torch.tensor([1]),
        "mtp.0.norm.weight": torch.tensor([2]),
        "layers.1.engram.embed.weight": torch.arange(34, dtype=torch.uint8).reshape(17, 2),
        "layers.1.engram.embed.scale": torch.arange(17, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    }
    for prefix, count in (("layers", 384), ("mtp", 128)):
        for expert in range(count):
            values[f"{prefix}.0.ffn.experts.{expert}.w1.weight_packed"] = torch.tensor([expert])
    name = "model.safetensors"
    save_file(values, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(values, name)}))
    return tmp_path


def test_cache_preserves_expert_ids_engram_rows_and_draft(snapshot, monkeypatch):
    from sglang.srt import runtime_context

    root = snapshot / "cache"
    cache.build(snapshot, root, 1, tp8=False)
    args = SimpleNamespace(model_path=snapshot, weight_cache=None, no_weight_cache=False)
    monkeypatch.setenv(rank_cache.ROUTED_ENV, "0")
    monkeypatch.setattr(cache, "MODEL", snapshot)
    monkeypatch.setattr(cache, "EP8_ROOT", root)
    env = bench.weight_cache_environment(args)
    assert env[rank_cache.CACHE_ENV] == str(root)
    monkeypatch.setenv(rank_cache.CACHE_ENV, str(root))
    loader = SimpleNamespace(Source=SimpleNamespace(init_new=lambda *_: None),
                             ResolvedSource=lambda _, path, files, safe: files,
                             _get_weights_iterator=lambda source, resolved_source: resolved_source)
    parallel = SimpleNamespace(tp_size=8, moe_ep_size=8, attn_dp_size=8, pp_size=1)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    source = load_file(snapshot / "model.safetensors")
    for rank in range(8):
        parallel.tp_rank = rank
        for draft in (False, True):
            model = type("DeepseekV4ForCausalLM" + ("DSpark" if draft else ""), (), {})()
            files = rank_cache._rank_weights(loader, args, model)
            weights = {k: v for file in files for k, v in load_file(file).items()}
            assert all(k.startswith("mtp.") == draft for k in weights)
            experts = sorted(int(v) for k, v in weights.items() if ".experts." in k)
            width = 16 if draft else 48
            assert experts == list(range(rank * width, (rank + 1) * width))
            assert int(weights["mtp.0.norm.weight" if draft else "embed.weight"]) == (2 if draft else 1)
            if draft:
                continue
            for key in ("layers.1.engram.embed.weight", "layers.1.engram.embed.scale"):
                expected = source[key][17 * rank // 8:17 * (rank + 1) // 8]
                table = SimpleNamespace(_shared=False, host_table=SimpleNamespace(dirty=False))
                param = torch.empty_like(expected)
                rank_cache._load_engram_rows(table, param, weights[key])
                assert table.host_table.dirty
                assert torch.equal(param.view(torch.uint8), expected.view(torch.uint8))
    (root / "draft/2/model.safetensors").unlink()
    with pytest.raises(ValueError, match="Missing draft/2"):
        bench.weight_cache_environment(args)
    args.no_weight_cache = True
    assert not bench.weight_cache_environment(args)[rank_cache.CACHE_ENV]


def test_cache_rejects_changed_source(snapshot):
    root = snapshot / "cache"
    cache.build(snapshot, root, 1, tp8=False)
    (snapshot / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        cache.check_cache(snapshot, root)


def test_bad_index_does_not_publish(snapshot):
    (snapshot / "model.safetensors.index.json").write_text('{"weight_map":{"wrong":"model.safetensors"}}')
    root = snapshot / "cache"
    with pytest.raises(ValueError, match="Index disagrees"):
        cache.build(snapshot, root, 1)
    assert not root.exists()


def test_pack_k2_converts_offset_int4_to_signed_lane_order():
    values = torch.arange(-8, 8, dtype=torch.int32).view(2, 8)
    words = ((values + 8) << torch.arange(0, 32, 4)).sum(1).int()
    packed = cache._pack_k2(words)
    nibbles = (packed[:, None] >> torch.tensor([4, 12, 20, 28, 0, 8, 16, 24])) & 15
    assert torch.equal((nibbles ^ 8) - 8, values)


def test_tp8_cache_loads_only_rank_local_target_shards(snapshot, monkeypatch):
    from sglang.srt import runtime_context

    def write_routed(directory, layer, tensors):
        assert layer == 0 and len(tensors) == 384
        for rank in range(8):
            for i in range(40):
                save_file({"rank": torch.tensor(rank)}, directory / f"routed/{rank}/{i}.safetensors")

    monkeypatch.setattr(cache, "_write_routed", write_routed)
    root = snapshot / "tp8"
    cache.build(snapshot, root, 1)
    args = SimpleNamespace(model_path=snapshot, weight_cache=None, no_weight_cache=False)
    monkeypatch.setattr(cache, "MODEL", snapshot)
    monkeypatch.setattr(cache, "DEFAULT_ROOT", root)
    monkeypatch.setenv(rank_cache.ROUTED_ENV, "1")
    monkeypatch.setenv(rank_cache.CACHE_ENV, bench.weight_cache_environment(args)[rank_cache.CACHE_ENV])
    parallel = SimpleNamespace(tp_size=8, moe_ep_size=8, attn_dp_size=8, pp_size=1, tp_rank=6)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    loaded = []
    monkeypatch.setattr(rank_cache, "_load_routed", lambda experts, path: loaded.append((experts, path)))
    loader = SimpleNamespace(Source=SimpleNamespace(init_new=lambda *_: None),
                             ResolvedSource=lambda _, path, files, safe: files,
                             _get_weights_iterator=lambda source, resolved_source: resolved_source)
    model = type("DeepseekV4ForCausalLM", (), {})()
    model.model = SimpleNamespace(layers=[
        SimpleNamespace(self_attn=SimpleNamespace(layer_id=i), mlp=SimpleNamespace(experts=i)) for i in range(40)
    ])
    paths = rank_cache._rank_weights(loader, args, model)
    assert all(".experts." not in name for path in paths for name in load_file(path))
    assert loaded == [(i, root / f"routed/6/{i}.safetensors") for i in range(40)]
    draft = type("DeepseekV4ForCausalLMDSpark", (), {})()
    paths = rank_cache._rank_weights(loader, args, draft)
    assert len(loaded) == 40
    assert any("mtp.0.ffn.experts.96.w1.weight_packed" in load_file(path) for path in paths)
    with pytest.raises(ValueError, match="layout"):
        cache.check_cache(snapshot, root, tp8=False)
    monkeypatch.setenv(rank_cache.ROUTED_ENV, "0")
    with pytest.raises(ValueError, match="layout"):
        rank_cache._rank_weights(loader, args, model)
    monkeypatch.setenv(rank_cache.ROUTED_ENV, "1")
    (root / "routed/6/39.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        bench.weight_cache_environment(args)
