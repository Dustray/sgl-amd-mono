# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sgl_amd_mono.deepseek_v41.gfx936 import serving, serving_full_k1, serving_full_k2


def test_counters_follow_dp_rank_across_out_of_order_replies(monkeypatch):
    from tools import verify_deepseek_v41_serving as verify

    replies = [{verify.STATE: {"rank": rank, "K1.candidate.target_verify": rank * 40}}
               for rank in (2, 7, 1, 4, 6, 3, 5, 0)]
    monkeypatch.setattr(verify, "server_info", lambda _: {"internal_states": replies})
    assert [x["K1.candidate.target_verify"] for x in verify.counters("local")] == [40 * i for i in range(8)]
    replies[0] = replies[1]
    with pytest.raises(RuntimeError, match="distinct"):
        verify.counters("local")


def test_full_shadow_keeps_nonfinite_errors_and_checks_cached_pages(monkeypatch):
    from sgl_amd_mono.deepseek_v41.gfx936.serving import _compare
    from tools.verify_deepseek_v41_serving import shadow_summary

    state = {"K1.shadow.layer.0": 1, "K1.shadow.target_verify": 1}
    state.update({f"K1.shadow.nrmse.{name}": 0 for name in ("qkv", "q_latent", "q")})
    monkeypatch.setattr(serving, "_counts", state)
    assert not shadow_summary([state], 1)[0]["passed"]
    state.update({f"K1.full.shadow.{name}.nrmse": 0 for name in ("residual", "pre", "post", "comb", "norm", "aux")})
    state.update({f"K1.shadow.{name}_byte_mismatches": 0
                  for name in ("swa", "compressed_kv", "index_k", "ring", "selection")})
    assert shadow_summary([state], 1)[0]["passed"]
    state["K1.shadow.compressed_kv_byte_mismatches"] = 1
    assert not shadow_summary([state], 1)[0]["passed"]
    state["K1.shadow.compressed_kv_byte_mismatches"] = 0
    x = torch.ones(1)
    _compare("K1.full.shadow.norm", x, torch.full_like(x, float("nan")))
    _compare("K1.full.shadow.norm", x, x)
    assert not shadow_summary([state], 1)[0]["passed"]


def test_shadow_distinguishes_topk_order_and_membership(monkeypatch):
    state = {}
    monkeypatch.setattr(serving, "_counts", state)
    x = torch.ones(1, 4)
    attn = SimpleNamespace(wqkv_a=lambda x: (x, None), _normalize_q_lora=lambda x: (x, None))
    coefficients = SimpleNamespace(tensors=lambda: (x, x, x))
    pages = torch.tensor([[1, 2, -1], [4, 5, 6]], dtype=torch.int32)
    selected = pages.clone()
    selected[0] = torch.tensor([2, 1, -1])
    compare = (attn, (x,) * 8, [("selection", selected, pages)], x, x, coefficients, x, None)
    serving_full_k1.compare_front(*compare)
    assert state["K1.shadow.selection_order_differences"] == 1
    assert state["K1.shadow.selection_byte_mismatches"] == 0
    selected[1, 0] = 5
    serving_full_k1.compare_front(*compare)
    assert state["K1.shadow.selection_byte_mismatches"] > 0


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_non_source_layer_reuses_index_selection(ratio):
    attn = SimpleNamespace(compress_ratio=ratio, indexer=None, compressor=None)
    weights = serving_full_k1._index_weights(attn)
    assert weights == ()
    assert serving_full_k1._index_inputs(None, attn, None, weights, True) == ((), 0, ())


@pytest.mark.parametrize("rows", [0, 6])
def test_dspark_writes_capture_views_in_layer_order(rows):
    packer = SimpleNamespace(_num_captures=3, _idx=0, _buffer=None, _feature_size=None)
    x = torch.empty(rows, 4, 5120, dtype=torch.bfloat16)
    views = serving_full_k2._auxiliary_views(packer, x, [38, 37, 39])
    for layer, view in views.items():
        view.fill_(layer)
    assert (packer._idx, packer._feature_size) == (3, 5120)
    assert packer._buffer.shape == (rows, 15360)
    assert torch.equal(packer._buffer[:, ::5120], torch.tensor([37, 38, 39]).expand(rows, -1))


@pytest.mark.parametrize("counts", [[0] * 8, [1, 6] + [0] * 6, [6, 12] + [0] * 6])
def test_full_front_uses_shared_dp_counts_for_admission(counts):
    original = Mock()
    model = SimpleNamespace(_mono_full_k2=Mock())
    batch = SimpleNamespace(global_num_tokens_cpu=counts)
    token = serving._step.set(("candidate", "target_verify", None))
    try:
        result = serving_full_k2.run_layers(original, model, None, None, batch, None, None, False, None, None)
    finally:
        serving._step.reset(token)
    assert result is original.return_value
    original.assert_called_once()


def test_padded_idle_peer_keeps_only_ep_work_and_preserves_head_shape(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_mhc", SimpleNamespace(HcState=Mock()))
    batch = SimpleNamespace(global_num_tokens_cpu=[6] * 8, forward_mode=SimpleNamespace(is_idle=lambda: True))
    x = torch.zeros(6, 4, 5120, dtype=torch.bfloat16)
    ids = torch.zeros(6, dtype=torch.long)
    packer = SimpleNamespace(_num_captures=1, _idx=0, _buffer=None)
    hasher = Mock(return_value=torch.empty(0, 2, 24, dtype=torch.long))
    model = SimpleNamespace(_mono_full_k2=Mock(), engram_skips_image_tokens=False, engram_hasher=hasher,
                            start_layer=0, end_layer=40)
    layer = Mock(return_value=SimpleNamespace(pre=torch.empty(0, 4)))
    monkeypatch.setattr(serving_full_k2, "_decode_layer", layer)
    token = serving._step.set(("candidate", "decode", None))
    try:
        out, pre, _ = serving_full_k2.run_layers(Mock(), model, ids, x, batch, ids, ids, True, packer, [38])
    finally:
        serving._step.reset(token)
    assert hasher.call_args.args[0].numel() == 0
    assert [call.args[3] for call in layer.call_args_list] == list(range(40))
    assert all(call.args[j].numel() == 0 for call in layer.call_args_list for j in (5, 6, 8))
    assert out is x and pre.shape == (6, 4) and not pre.any()
    assert packer._buffer.shape == (6, 5120) and not packer._buffer.any()


def test_precompile_leaves_dspark_draft_on_native_path(monkeypatch):
    draft = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    native = Mock()
    full_k2 = Mock()
    monkeypatch.setattr(serving_full_k2, "FullK2", full_k2)

    assert serving_full_k2.precompile(native, draft) is native.return_value

    native.assert_called_once_with(draft)
    full_k2.assert_not_called()


def test_precompile_attaches_full_k2_to_target_backbone(monkeypatch):
    from sglang.srt import runtime_context

    backbone = SimpleNamespace()
    target = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"), model=backbone)
    parallel = SimpleNamespace(
        tp_size=8, moe_ep_size=8, attn_dp_size=8, attn_tp_size=1, moe_tp_size=1, pp_size=1,
    )
    native = Mock()
    full_k2 = Mock()
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(serving_full_k2, "FullK2", full_k2)

    assert serving_full_k2.precompile(native, target) is native.return_value

    native.assert_called_once_with(target)
    full_k2.assert_called_once_with(backbone, parallel)
    assert backbone._mono_full_k2 is full_k2.return_value


def test_target_verify_defaults_to_full_k2_without_validation_or_profiling(monkeypatch):
    from sglang.srt import runtime_context

    monkeypatch.delenv("SGLANG_AMD_DSV41_VALIDATION_DIR", raising=False)
    monkeypatch.delenv("SGLANG_AMD_DSV41_PROFILE_DIR", raising=False)
    parallel = SimpleNamespace(
        tp_size=8, moe_ep_size=8, attn_dp_size=8, attn_tp_size=1, moe_tp_size=1, pp_size=1,
    )
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(runtime_context, "get_spec", lambda: SimpleNamespace(speculative_algorithm="DSPARK"))
    target = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    batch = SimpleNamespace(
        is_extend_in_batch=False, dp_spec_prefill_coordination_applied=False,
        forward_mode=SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: True),
    )
    step = serving._target_forward(lambda *_: serving._step.get(), target, None, None, batch)
    assert step == ("candidate", "target_verify", None)
    assert serving._step.get() is None


@pytest.mark.parametrize("prefill,coordinated", [(True, False), (False, True)])
def test_full_k2_keeps_idle_dp_peers_on_prefill_path(prefill, coordinated):
    batch = SimpleNamespace(
        is_extend_in_batch=prefill, dp_spec_prefill_coordination_applied=coordinated,
        global_forward_mode=None,
    )
    native = Mock()
    target, input_ids, positions = object(), object(), object()

    assert serving._run_target_forward(native, target, input_ids, positions, batch) is native.return_value

    native.assert_called_once_with(target, input_ids, positions, batch)
