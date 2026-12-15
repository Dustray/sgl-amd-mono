# SPDX-License-Identifier: Apache-2.0
import argparse
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sgl_amd_mono.deepseek_v41.gfx936 import serving, serving_full_k1, serving_full_k2


def test_accuracy_defaults_to_one_request_and_covers_each_dp_rank(monkeypatch):
    from tools import verify_deepseek_v41_serving as verify

    active = peak = 0

    async def request(session, url, case):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return case["rank"]

    monkeypatch.setattr(verify, "accuracy_request", request)
    cases = [{"rank": i} for i in range(8)]
    assert asyncio.run(verify.accuracy_wave("local", cases)) == list(range(8))
    assert peak == 1
    assert asyncio.run(verify.accuracy_wave("local", cases, 3)) == list(range(8))
    assert peak == 3


@pytest.mark.parametrize("no_mtp", [False, True])
def test_bs1_benchmark_pins_the_same_rank_as_profiling(monkeypatch, no_mtp):
    import bench_deepseek_v41 as bench

    parser = argparse.ArgumentParser()
    bench.server_arguments(parser)
    args = parser.parse_args(["--no-mtp"] if no_mtp else [])
    command = bench.server_command(args, 12345)
    assert "--disable-cuda-graph" in command
    assert any(flag.startswith("--speculative-") for flag in command) == (not no_mtp)

    async def generate(session, url, ids, output_len, *, routed_dp_rank):
        assert routed_dp_rank == 0
        return {"dp_rank": routed_dp_rank, "spec_verify_ct": int(not no_mtp), "ttft_s": 1, "arrivals_s": [1, 2]}

    monkeypatch.setattr(bench, "generate", generate)
    assert bench._benchmark_wave("local", [[1]], 2, no_mtp=no_mtp)["batch_size"] == 1
    wave = Mock()
    monkeypatch.setattr(bench, "wave", wave)
    bench._benchmark_wave("local", [[1], [2]], 2)
    wave.assert_called_once_with("local", [[1], [2]], 2, flush=False)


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
    decode = {**state, "K1.shadow.decode": 1}
    del decode["K1.full.shadow.aux.nrmse"]
    assert shadow_summary([decode], 1, "decode")[0]["passed"]
    assert not shadow_summary([decode], 1, "target_verify")[0]["passed"]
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


@pytest.mark.parametrize("phase,counts", [
    ("target_verify", [0] * 8), ("target_verify", [1, 6] + [0] * 6),
    ("target_verify", [6, 12] + [0] * 6), ("target_verify", [1] + [0] * 7),
    ("decode", [6] + [0] * 7), ("idle", [2] + [0] * 7),
])
def test_full_front_uses_shared_dp_counts_for_admission(phase, counts):
    original = Mock()
    model = SimpleNamespace(_mono_full_k2=Mock())
    batch = SimpleNamespace(global_num_tokens_cpu=counts)
    token = serving._step.set(("candidate", phase, None))
    try:
        result = serving_full_k2.run_layers(original, model, None, None, batch, None, None, False, None, None)
    finally:
        serving._step.reset(token)
    assert result is original.return_value
    original.assert_called_once()


@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("source", [-1, 0, 7])
def test_padded_idle_peer_uses_shared_projection_source_and_preserves_head_shape(monkeypatch, rows, source):
    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_mhc", SimpleNamespace(HcState=Mock()))
    mtp = rows == 6
    counts = [rows if source in (-1, rank) else 0 for rank in range(8)]
    batch = SimpleNamespace(global_num_tokens_cpu=counts, forward_mode=SimpleNamespace(is_idle=lambda: True))
    x = torch.zeros(rows, 4, 5120, dtype=torch.bfloat16)
    ids = torch.zeros(rows, dtype=torch.long)
    packer = SimpleNamespace(_num_captures=1, _idx=0, _buffer=None)
    hasher = Mock(return_value=torch.empty(0, 2, 24, dtype=torch.long))
    model = SimpleNamespace(_mono_full_k2=Mock(), engram_skips_image_tokens=False, engram_hasher=hasher,
                            start_layer=0, end_layer=40)
    layer = Mock(return_value=SimpleNamespace(pre=torch.empty(0, 4)))
    monkeypatch.setattr(serving_full_k2, "_decode_layer", layer)
    token = serving._step.set(("candidate", "idle_verify" if mtp else "idle", None))
    try:
        out, pre, _ = serving_full_k2.run_layers(Mock(), model, ids, x, batch, ids, ids, mtp, packer, [38])
    finally:
        serving._step.reset(token)
    assert hasher.call_args.args[0].numel() == 0
    model._mono_full_k2.check_exchange.assert_called_once_with()
    assert [call.args[3] for call in layer.call_args_list] == list(range(40))
    assert all(call.args[-1] == (source, rows if source >= 0 else 0) for call in layer.call_args_list)
    assert all(call.args[j].numel() == 0 for call in layer.call_args_list for j in (5, 6, 8))
    assert out is x and pre.shape == (rows, 4) and not pre.any()
    if mtp:
        assert packer._buffer.shape == (6, 5120) and not packer._buffer.any()
    else:
        assert packer._buffer is None


def test_k2_exchange_timeout_reports_the_waiting_rank_peer_and_stage():
    runner = object.__new__(serving_full_k2.FullK2)
    runner.fault = torch.zeros(1, dtype=torch.int32)
    runner.check_exchange()
    runner.fault.fill_(((7 + 1) << 8) | (3 << 5) | 21)
    with pytest.raises(RuntimeError, match="rank 7 waiting for rank 3 at stage 21"):
        runner.check_exchange()


def test_overlap_checks_each_k2_exchange_before_processing_its_result(monkeypatch):
    runner = object.__new__(serving_full_k2.FullK2)
    runner.device, runner.fault = "cuda", Mock()
    runner.fault.to.side_effect = [torch.tensor(0), torch.tensor(1 << 8)]
    events = [Mock(), Mock()]
    stream = Mock()
    stream.record_event.side_effect = events
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)

    def submit(_):
        runner.check_exchange()
        return SimpleNamespace()

    first, second = (serving._run_batch(submit, None) for _ in range(2))
    assert serving._exchanges.get() is None
    assert not any(event.synchronize.called for event in events)
    consume = Mock()
    serving._process_batch_result(consume, None, 1, first)
    events[0].synchronize.assert_called_once()
    events[1].synchronize.assert_not_called()
    with pytest.raises(RuntimeError, match="K2 timeout"):
        serving._process_batch_result(consume, None, 2, second)
    events[1].synchronize.assert_called_once()
    consume.assert_called_once_with(None, 1, first)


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


@pytest.mark.parametrize("mtp", [False, True])
def test_target_defaults_to_full_k2_without_validation_or_profiling(monkeypatch, mtp):
    from sglang.srt import runtime_context

    monkeypatch.delenv("SGLANG_AMD_DSV41_VALIDATION_DIR", raising=False)
    monkeypatch.delenv("SGLANG_AMD_DSV41_PROFILE_DIR", raising=False)
    parallel = SimpleNamespace(
        tp_size=8, moe_ep_size=8, attn_dp_size=8, attn_tp_size=1, moe_tp_size=1, pp_size=1,
    )
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    algorithm = "DSPARK" if mtp else None
    monkeypatch.setattr(runtime_context, "get_spec", lambda: SimpleNamespace(speculative_algorithm=algorithm))
    target = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    batch = SimpleNamespace(
        is_extend_in_batch=False, dp_spec_prefill_coordination_applied=False,
        forward_mode=SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: mtp, is_decode_or_idle=lambda: not mtp),
    )
    step = serving._target_forward(lambda *_: serving._step.get(), target, None, None, batch)
    assert step == ("candidate", "target_verify" if mtp else "decode", None)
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
