# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sgl_amd_mono.deepseek_v41.gfx936 import serving, serving_full_k2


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


@pytest.mark.parametrize("prefill,coordinated", [(True, False), (False, True)])
def test_full_k2_keeps_idle_dp_peers_on_prefill_path(monkeypatch, prefill, coordinated):
    monkeypatch.setenv("SGLANG_AMD_DSV41_FULL_K2", "1")
    batch = SimpleNamespace(
        is_extend_in_batch=prefill, dp_spec_prefill_coordination_applied=coordinated,
        global_forward_mode=None,
    )
    native = Mock()
    target, input_ids, positions = object(), object(), object()

    assert serving._run_target_forward(native, target, input_ids, positions, batch) is native.return_value

    native.assert_called_once_with(target, input_ids, positions, batch)
