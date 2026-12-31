# SPDX-License-Identifier: Apache-2.0
import argparse
import asyncio
from contextlib import nullcontext
import socket
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sgl_amd_mono.deepseek_v41.gfx936 import (
    GRAPH_ENV, serving, serving_decode, serving_draft, serving_full_k1, serving_full_k2, serving_graph,
)


@pytest.mark.parametrize("chunk,up_to,expected", [(1024, 5126, 4096), (512, 5126, 4608),
                                                (1024, 3500, 3072), (1024, 900, 0), (-1, 5126, 5126)])
def test_radix_checkpoint_limits_generated_and_partial_chunks(monkeypatch, chunk, up_to, expected):
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace(
        get_server_args=lambda: SimpleNamespace(chunked_prefill_size=8192),
        get_schedule=lambda: SimpleNamespace(chunked_prefill_size=chunk),
    ))
    req = SimpleNamespace(origin_input_ids=range(5062))
    original = Mock()
    serving_decode.checkpoint(original, None, req, up_to=up_to)
    original.assert_called_once_with(None, req, up_to=expected)


def test_radix_match_keeps_the_node_for_the_complete_chunk(monkeypatch):
    from dataclasses import dataclass

    @dataclass
    class Params:
        key: range
        req: object
        return_full_match: bool = False

    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace(
        get_server_args=lambda: SimpleNamespace(chunked_prefill_size=8192),
        get_schedule=lambda: SimpleNamespace(chunked_prefill_size=1024),
    ))
    params = Params(range(5119), object())
    partial = SimpleNamespace(device_prefix_len=4864)
    complete = SimpleNamespace(device_prefix_len=4096)
    original = Mock(side_effect=[partial, complete])
    assert serving_decode.match_prefix(original, None, params) is complete
    assert original.call_args.args[1] == Params(range(4096), params.req)
    assert len(params.key) == 5119
    params.return_full_match = True
    assert serving_decode.match_prefix(Mock(return_value=partial), None, params) is partial


def test_graph_switch_never_enables_sglang_capture(monkeypatch, tmp_path):
    import bench_deepseek_v41 as bench

    server = Mock(return_value=nullcontext("local"))
    monkeypatch.setattr(bench, "check_gpus_idle", Mock())
    monkeypatch.setattr(bench, "running_server", server)
    monkeypatch.setattr(bench, "run_benchmark", Mock())
    for name in ("PEER_K1", "GREEDY_HEAD", "SHARED_EXPERT_TP8", "QKV_TP8", "ENGRAM_WKV_TP8"):
        monkeypatch.delenv("SGLANG_AMD_DSV41_" + name, raising=False)
    for enabled in (False, True):
        monkeypatch.setattr(sys, "argv", ["bench", "--output-dir", str(tmp_path / str(enabled))]
                            + (["--graph"] if enabled else []))
        bench.main()
        args = server.call_args.args[0]
        env = server.call_args.kwargs["environment_overrides"]
        assert env[GRAPH_ENV] == str(int(enabled))
        assert env["SGLANG_AMD_DSV41_PEER_K1"] == env["SGLANG_AMD_DSV41_GREEDY_HEAD"] == "1"
        assert env.get("HIP_GRAPH_ACCUMULATE_DISPATCH") == ("0" if enabled else None)
        assert "--disable-cuda-graph" in bench.server_command(args, 12345)
    monkeypatch.setattr(sys, "argv", ["bench", "--graph", "--batch-size", "8", "--output-dir", str(tmp_path / "bs8")])
    monkeypatch.setenv(bench.ROUTED_ENV, "0")
    with pytest.raises(SystemExit):
        bench.main()
    monkeypatch.setenv(bench.ROUTED_ENV, "1")
    bench.main()
    assert server.call_count == 3
    assert server.call_args.kwargs["environment_overrides"][bench.ROUTED_ENV] == "1"
    monkeypatch.setenv("SGLANG_AMD_DSV41_GREEDY_HEAD", "0")
    assert bench.decode_environment(True)["SGLANG_AMD_DSV41_GREEDY_HEAD"] == "0"


def test_graph_requires_individual_hip_nodes_and_allows_cu_profiling(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    monkeypatch.setenv(GRAPH_ENV, "1")
    monkeypatch.delenv("HIP_GRAPH_ACCUMULATE_DISPATCH", raising=False)
    with pytest.raises(ValueError, match="HIP_GRAPH_ACCUMULATE_DISPATCH=0"):
        serving.register()
    monkeypatch.setenv("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")
    monkeypatch.setenv("SGLANG_AMD_DSV41_PROFILE_DIR", "unused")
    monkeypatch.delenv("SGLANG_AMD_DSV41_RANK_CACHE", raising=False)
    monkeypatch.setattr(HookRegistry, "register", lambda *args, **kwargs: None)
    serving.register()


def test_graph_benchmark_rejects_missing_peer_even_with_matching_sum(monkeypatch, tmp_path):
    import bench_deepseek_v41 as bench

    states = [{"amd_deepseek_v41_gfx936": {"rank": i, "graph.enabled": True, "graph.idle.replays": 1}}
              for i in range(8)]
    states[0]["amd_deepseek_v41_gfx936"].update({"graph.decode.replays": 1, "graph.idle.replays": 0})
    states[1]["amd_deepseek_v41_gfx936"]["graph.idle.replays"] = 2
    states[2]["amd_deepseek_v41_gfx936"]["graph.idle.replays"] = 0
    monkeypatch.setattr(bench, "server_info", lambda url: {"internal_states": states})
    monkeypatch.setattr(bench, "check_server", Mock())
    monkeypatch.setattr(bench, "case_inputs", lambda *args: [[1]])
    args = SimpleNamespace(graph=True, model_path=tmp_path, batch_size=[1], input_len=[1], output_len=[2],
                           no_mtp=True, seed=42, warmups=0)
    with pytest.raises(RuntimeError, match="Inconsistent monokernel"):
        bench.run_benchmark(args, tmp_path, "local")


@pytest.mark.parametrize("rank,width", [(0, 1), (7, 1), (0, 6), (7, 6), (3, 6)])
@pytest.mark.parametrize("multi", [False, True])
def test_layer_graph_refreshes_inputs_and_counts_only_replays(monkeypatch, rank, width, multi):
    from sglang.srt import runtime_context

    owner = rank == 0 or (multi and rank == 7)
    source = (-1 if multi else 0, width)
    phase = ("decode" if width == 1 else "target_verify") if owner else ("idle" if width == 1 else "idle_verify")
    parallel = SimpleNamespace(tp_rank=rank, tp_size=8, tp_group=SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(serving, "_counts", {})
    graph = Mock()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock(return_value=graph))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(serving_graph, "_node_count", lambda g: 80 if owner else 40)

    def gather(states, local, group):
        assert group is parallel.tp_group.cpu_group
        states[:] = [local] * 8

    monkeypatch.setattr(serving_graph.dist, "all_gather_object", gather)
    n = width if owner else 0
    batch = SimpleNamespace(req_pool_indices=torch.tensor([17]),
                            global_num_tokens_cpu=[width] + [0] * 6 + [width if multi else 0])
    slots = torch.arange(n, dtype=torch.int32)
    meta = SimpleNamespace(core_attn_metadata=SimpleNamespace(swa_out_cache_loc=slots))
    backend = SimpleNamespace(_mono_pages=SimpleNamespace(metadata=meta), forward_metadata=meta,
                              get_swa_out_cache_loc=lambda b: slots, token_to_kv_pool=SimpleNamespace(request_window=None))
    inputs = (torch.zeros(n, 4), torch.arange(n), torch.ones(n), torch.zeros(n, 2, 24),
              batch.req_pool_indices, torch.tensor(n))
    layers = (2, 18, 38) if width == 6 else ()
    aux = (layers, torch.empty(n, 5120 * len(layers)) if layers else None)

    def body(run_step, hidden, pos, ids, hashes, static, valid, destinations):
        assert static is not batch and static.req_pool_indices is not batch.req_pool_indices
        if owner:
            serving._count(f"K1.candidate.{phase}", 40)
        serving._count(f"K2.full.candidate.{phase}", 40)
        views = serving_full_k2._auxiliary_views(*destinations)
        assert tuple(views) == layers
        graph.replay.side_effect = lambda: [t.copy_(hidden[:, :1] + i) for i, t in views.items()]
        return hidden, pos, ids, hashes, static.req_pool_indices, valid

    step = ("candidate", phase, None)
    target = serving_graph.LayerGraph(body, source, phase, batch, backend, inputs, aux, 40, step)
    graph.replay.assert_not_called()
    assert serving._capture_counts.get() is None
    assert f"K2.full.candidate.{phase}" not in serving._counts
    outputs = []
    for step in (1, 2):
        fresh = tuple(t + step for t in inputs)
        if layers:
            aux = (layers, torch.empty_like(aux[1]))
            outputs.append(aux[1])
        actual = target.replay(phase, backend, fresh, aux)
        assert all(torch.equal(x, y) for x, y in zip(actual, fresh))
    for step, out in enumerate(outputs, 1):
        expected = (torch.tensor(layers) + step).repeat_interleave(5120)
        assert torch.equal(out, expected.expand(n, -1))
    with pytest.raises(RuntimeError, match="capture layers changed"):
        target.replay(phase, backend, inputs, (layers + (39,), aux[1]))
    assert serving._counts[f"K2.full.candidate.{phase}"] == 80
    assert serving._counts.get(f"K1.candidate.{phase}", 0) == (80 if owner else 0)
    if owner:
        backend.forward_metadata = object()
        with pytest.raises(RuntimeError, match="metadata changed"):
            target.replay(phase, backend, inputs, aux)
        backend.forward_metadata = meta
    with pytest.raises(RuntimeError, match="layout changed"):
        target.replay(phase, backend, (*inputs[:-1], torch.zeros(2)), aux)
    assert graph.replay.call_count == 2

    def reject_peer(states, local, group):
        gather(states, local, group)
        states[3] = (local[0], "rank 3: capture failed")

    monkeypatch.setattr(serving_graph.dist, "all_gather_object", reject_peer)
    with pytest.raises(RuntimeError, match="rank 3: capture failed"):
        serving_graph.LayerGraph(body, source, phase, batch, backend, inputs, aux, 40, step)
    monkeypatch.setattr(serving_graph.dist, "all_gather_object", gather)
    monkeypatch.setattr(serving_graph, "_node_count", lambda g: 39)
    with pytest.raises(RuntimeError, match="39 nodes"):
        serving_graph.LayerGraph(body, source, phase, batch, backend, inputs, aux, 40, step)
    assert graph.replay.call_count == 2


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


@pytest.mark.parametrize("context,capacity", [(1024, 2048), (4096, 4608), (4097, 4864), (262144, 262656)])
def test_benchmark_reserves_kv_pages_without_changing_context(context, capacity):
    import bench_deepseek_v41 as bench

    parser = argparse.ArgumentParser()
    bench.server_arguments(parser)
    args = parser.parse_args(["--context-length", str(context)])
    command = bench.server_command(args, 12345)
    assert command[command.index("--context-length") + 1] == str(context)
    assert command[command.index("--max-total-tokens") + 1] == str(capacity)


@pytest.mark.parametrize("offset", [2, 6])
def test_benchmark_skips_busy_derived_ports(monkeypatch, offset):
    import bench_deepseek_v41 as bench
    from sglang.srt.utils import network

    blocked = bench.available_dist_port(None)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", blocked + offset))
        listener.listen()
        free = bench.available_dist_port(None)
        allocator = Mock(side_effect=[blocked, free])
        monkeypatch.setattr(network, "get_free_port_below_ephemeral", allocator)
        assert bench.available_dist_port(None) == free
        assert allocator.call_count == 2
        with pytest.raises(ValueError, match=f"Busy ports: \\[{blocked + offset}\\]"):
            bench.available_dist_port(blocked)


def test_benchmark_rejects_truncated_output_and_an_undersized_attached_pool(tmp_path):
    import bench_deepseek_v41 as bench

    info = bench.TOPOLOGY | dict(
        model_path=str(tmp_path), context_length=4096, max_total_tokens=4608, max_running_requests=8,
        speculative_algorithm=None, speculative_dspark_block_size=None, enable_dp_attention=True,
        enable_dp_lm_head=True, moe_a2a_backend="deepep", moe_runner_backend="deep_gemm",
        disable_radix_cache=True, disable_cuda_graph=True, stream_interval=1,
    )
    bench.check_server(info, tmp_path, 4078, 16, 1, no_mtp=True)
    bench.check_server(info, tmp_path, 4089, 2, 1, no_mtp=True)
    with pytest.raises(ValueError, match="context-length >= 4097"):
        bench.check_server(info, tmp_path, 4079, 16, 1, no_mtp=True)
    with pytest.raises(ValueError, match="context-length >= 4097"):
        bench.check_server(info, tmp_path, 4090, 2, 1, no_mtp=True)
    with pytest.raises(ValueError, match="KV pool"):
        bench.check_server(info | {"max_total_tokens": 4096}, tmp_path, 3840, 16, 1, no_mtp=True)


@pytest.mark.parametrize("no_mtp", [False, True])
def test_benchmark_pins_one_request_per_dp_rank(monkeypatch, no_mtp):
    import bench_deepseek_v41 as bench

    parser = argparse.ArgumentParser()
    bench.server_arguments(parser)
    args = parser.parse_args(["--no-mtp"] if no_mtp else [])
    command = bench.server_command(args, 12345)
    assert "--disable-cuda-graph" in command
    assert any(flag.startswith("--speculative-") for flag in command) == (not no_mtp)

    async def generate(session, url, ids, output_len, *, routed_dp_rank):
        assert ids == [routed_dp_rank + 1]
        return {"dp_rank": routed_dp_rank, "spec_verify_ct": int(not no_mtp), "ttft_s": 1, "arrivals_s": [1, 2]}

    monkeypatch.setattr(bench, "generate", generate)
    assert bench._benchmark_wave("local", [[1]], 2, no_mtp=no_mtp)["batch_size"] == 1
    result = bench._benchmark_wave("local", [[r + 1] for r in range(8)], 2, no_mtp=no_mtp)
    assert [r["dp_rank"] for r in result["requests"]] == list(range(8))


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


def test_draft_verification_counts_idle_experts_and_rejects_cache_differences():
    from tools.verify_deepseek_v41_serving import check_draft

    state = {
        "K1.shadow.target_verify": 40, "K2.full.shadow.idle_verify": 80,
        "draft.attention.shadow": 3, "draft.ffn.shadow": 9,
        "draft.attention.shadow.swa_byte_mismatches": 0,
        "draft.attention.shadow.bit_mismatches": 0, "draft.ffn.shadow.bit_mismatches": 0,
        "draft.attention.shadow.nrmse": 0, "draft.ffn.shadow.nrmse": 0,
    }
    check_draft([{}], [state], "shadow")
    previous = {"K1.shadow.target_verify": 80}
    check_draft([previous], [{**state, "K1.shadow.target_verify": 120}], "shadow")
    with pytest.raises(RuntimeError, match="coverage"):
        check_draft([{}], [{**state, "draft.ffn.shadow": 3}], "shadow")
    with pytest.raises(RuntimeError, match="mismatch"):
        check_draft([{}], [{**state, "draft.attention.shadow.swa_byte_mismatches": 1}], "shadow")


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
    aux = serving_full_k2._auxiliary_buffer(packer, x, [38, 37, 39])
    views = serving_full_k2._auxiliary_views(*aux)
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


@pytest.mark.parametrize("phase,counts", [
    (None, [256] + [0] * 7), ("decode", [1, 0, 2] + [0] * 5),
    ("target_verify", [6] * 7 + [12]), ("idle_verify", [0, 6, 12] + [0] * 5),
])
def test_routed_tp8_prefill_and_unsupported_batches_reuse_resident_experts(phase, counts):
    runner = Mock(routed_expert_tp8=True)
    model = SimpleNamespace(_mono_full_k2=runner, engram_skips_image_tokens=False)
    batch = SimpleNamespace(global_num_tokens_cpu=counts)
    original = Mock()
    token = serving._step.set(("candidate", phase, None) if phase else None)
    try:
        result = serving_full_k2.run_layers(original, model, None, None, batch, None, None, False, None, None)
    finally:
        serving._step.reset(token)
    assert result is original.return_value
    runner.run.assert_not_called()
    runner.prepare_routed_layers.assert_not_called()
    runner.check_exchange.assert_called_once_with()


@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("source,graph,multi", [
    (-1, False, False), (0, False, False), (7, False, False), (7, True, False),
    (-1, False, True), (-1, True, True),
])
def test_padded_idle_peer_uses_shared_projection_source_and_preserves_head_shape(monkeypatch, rows, source, graph, multi):
    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_mhc", SimpleNamespace(HcState=Mock()))
    mtp = rows == 6
    counts = [rows if source in (-1, rank) else 0 for rank in range(8)]
    if multi:
        counts[3] = 0
    batch = SimpleNamespace(global_num_tokens_cpu=counts, forward_mode=SimpleNamespace(is_idle=lambda: True),
                            moe_num_token_non_padded=lambda: None)
    if multi:
        monkeypatch.setattr(serving, "_dp_counts", Mock(get=lambda: counts))
        batch.global_num_tokens_cpu = [rows] * 8
    x = torch.zeros(rows, 4, 5120, dtype=torch.bfloat16)
    ids = torch.zeros(rows, dtype=torch.long)
    packer = SimpleNamespace(_num_captures=1, _idx=0, _buffer=None)
    hasher = Mock(return_value=torch.empty(0, 2, 24, dtype=torch.long))
    model = SimpleNamespace(_mono_full_k2=Mock(graphs=None, routed_expert_tp8=multi, rank=3),
                            engram_skips_image_tokens=False, engram_hasher=hasher, start_layer=0, end_layer=40)
    layer = Mock(return_value=SimpleNamespace(pre=torch.empty(0, 4)))
    monkeypatch.setattr(serving_full_k2, "_decode_layer", layer)
    context = SimpleNamespace(get_attn_backend=Mock())
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_context", context)
    if graph:
        batch.req_pool_indices = torch.empty(0, dtype=torch.long)
        replay = Mock(return_value=layer.return_value)
        key = tuple(counts) if multi else (source, rows)
        model._mono_full_k2.graphs = {key: SimpleNamespace(replay=replay)}
    token = serving._step.set(("candidate", "idle_verify" if mtp else "idle", None))
    try:
        out, pre, _ = serving_full_k2.run_layers(Mock(), model, ids, x, batch, ids, ids, mtp, packer, [38])
    finally:
        serving._step.reset(token)
    context.get_attn_backend.assert_called_once_with()
    context.get_attn_backend.return_value.get_swa_out_cache_loc.assert_not_called()
    assert hasher.call_args.args[0].numel() == 0
    model._mono_full_k2.check_exchange.assert_called_once_with()
    if graph:
        layer.assert_not_called()
        replay.assert_called_once()
        inputs, aux = replay.call_args.args[2:]
        assert all(t is None or t.numel() == 0 for t in inputs)
        if mtp:
            assert aux[0] == (38,) and aux[1].shape == (0, 5120)
        else:
            assert aux == ((), None)
        if multi:
            # A different active set must agree on capture, even when this
            # rank can reuse the graph it already has for an idle peer.
            key = tuple(counts)
            runner = model._mono_full_k2
            runner.graphs[((-1, rows), "idle_verify" if mtp else "idle")] = runner.graphs[key]
            counts[0] = 0
            agree = Mock()
            monkeypatch.setattr(serving_graph.LayerGraph, "agree", agree)
            packer._idx = 0
            token = serving._step.set(("candidate", "idle_verify" if mtp else "idle", None))
            try:
                serving_full_k2.run_layers(Mock(), model, ids, x, batch, ids, ids, mtp, packer, [38])
            finally:
                serving._step.reset(token)
            agree.assert_called_once_with(runner.parallel, tuple(counts))
            assert runner.graphs[tuple(counts)] is runner.graphs[key]
            assert replay.call_count == 2
    else:
        assert [call.args[3] for call in layer.call_args_list] == list(range(40))
        assert all(call.args[12] == (source, rows if source >= 0 or multi else 0) for call in layer.call_args_list)
        assert all(call.args[j].numel() == 0 for call in layer.call_args_list for j in (5, 6, 8))
    assert out is x and pre.shape == (rows, 4) and not pre.any()
    if mtp:
        assert packer._buffer.shape == (6, 5120) and not packer._buffer.any()
    else:
        assert packer._buffer is None


def test_only_full_dp_verify_exchanges_query_shards(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_mhc", SimpleNamespace(HcState=Mock()))
    backend = Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_context",
                        SimpleNamespace(get_attn_backend=lambda: backend))
    monkeypatch.setattr(serving_full_k2, "_window_views", Mock())
    layer = Mock()
    monkeypatch.setattr(serving_full_k2, "_decode_layer", layer)
    runner = Mock(routed_expert_tp8=True, rank=0, graphs={})
    model = SimpleNamespace(_mono_full_k2=runner, engram_skips_image_tokens=False, engram_hasher=Mock(),
                            start_layer=0, end_layer=1)
    batch = SimpleNamespace(global_num_tokens_cpu=[6] * 8, forward_mode=SimpleNamespace(is_idle=lambda: False),
                            req_pool_indices=torch.tensor([0]))
    ids = torch.arange(6)

    def capture(body, source, phase, batch, backend, inputs, aux, layers, step, **kwargs):
        hidden, pos, tokens, hashes, _, valid = inputs
        return Mock(replay=Mock(return_value=body(step, hidden, pos, tokens, hashes, batch, valid, aux)))

    graphs = Mock(side_effect=capture)
    monkeypatch.setattr(serving_graph, "LayerGraph", graphs)
    token = serving._step.set(("candidate", "target_verify", None))
    try:
        for active in (7, 8, 6, 8):
            mask = serving._dp_counts.set((1,) * active + (0,) * (8 - active))
            try:
                serving_full_k2.run_layers(None, model, ids, None, batch, ids, ids, False, None, None)
            finally:
                serving._dp_counts.reset(mask)
    finally:
        serving._step.reset(token)
    assert [call.kwargs["batch_query"] for call in layer.call_args_list] == [False, True]
    assert runner.graphs[(6,) * 8] is not runner.graphs[(6,) * 7 + (0,)]
    assert runner.graphs[(6,) * 6 + (0, 0)] is runner.graphs[(6,) * 7 + (0,)]
    graphs.agree.assert_called_once_with(runner.parallel, (6,) * 6 + (0, 0))


@pytest.mark.parametrize("phase,rows,history", [("decode", 1, True), ("decode", 1, False), ("target_verify", 6, True)])
def test_engram_commits_only_ordinary_decode_with_slot_history(monkeypatch, phase, rows, history):
    fused = Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.engram",
                        SimpleNamespace(engram_hash_ids_and_commit=fused, MM_PAD_SHIFT_VALUE=1_000_000))
    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_mhc", SimpleNamespace(HcState=Mock()))
    backend = Mock()
    backend.token_to_kv_pool.get_swa_key_bytes_per_token.return_value = 584
    backend.token_to_kv_pool.is_bf16_attention_kv_cache = False
    backend.forward_metadata.core_attn_metadata = SimpleNamespace(
        swa_page_indices=torch.zeros((rows, 128)), swa_topk_lengths=torch.ones(rows))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_context",
                        SimpleNamespace(get_attn_backend=lambda: backend))
    hasher = Mock(history=torch.zeros(3, 3, dtype=torch.int32) if history else None)
    model = SimpleNamespace(_mono_full_k2=Mock(graphs=None), engram_skips_image_tokens=False, engram_hasher=hasher,
                            start_layer=0, end_layer=2)
    batch = SimpleNamespace(global_num_tokens_cpu=[rows] + [0] * 7, forward_mode=SimpleNamespace(is_idle=lambda: False),
                            moe_num_token_non_padded=lambda: None,
                            req_pool_indices=torch.tensor([1]), out_cache_loc=torch.arange(1, rows + 1))
    ids, positions = torch.arange(rows), torch.arange(10, 10 + rows)
    layer = Mock()
    monkeypatch.setattr(serving_full_k2, "_decode_layer", layer)
    token = serving._step.set(("candidate", phase, None))
    try:
        serving_full_k2.run_layers(None, model, positions, None, batch, ids, ids, False, None, None)
    finally:
        serving._step.reset(token)
    backend.get_swa_out_cache_loc.assert_called_once_with(batch)
    assert len(layer.call_args_list) == 2
    first, second = layer.call_args_list
    assert first.args[14] is second.args[14]
    assert first.args[15] is second.args[15] is backend.get_swa_out_cache_loc.return_value
    if phase == "decode" and history:
        hasher.assert_not_called()
        fused.assert_called_once_with(
            ids, positions, history=hasher.history, req_slots=batch.req_pool_indices, out_cache_loc=batch.out_cache_loc,
            token_map=hasher.token_map, multipliers=hasher.multipliers, primes=hasher.primes, offsets=hasher.offsets,
            pad_id=hasher.pad_id, image_token_id=hasher.image_token_id, mm_pad_shift=1_000_000,
        )
        assert layer.call_args.args[10] is fused.return_value
    else:
        fused.assert_not_called()
        hasher.assert_called_once_with(ids, batch)
        assert layer.call_args.args[10] is hasher.return_value


def test_decode_wo_a_packs_two_successive_mmac_operands_per_lane():
    group = torch.arange(1024 * 4096, dtype=torch.int32).view(1024, 4096)
    packed = serving_full_k2._pack_decode_wo_a(group)
    assert packed.is_contiguous() and packed.shape == (64, 128, 4, 16, 2, 4)
    for tile in (0, 31, 63):
        for k in (0, 127):
            offset = (tile // 2 * 4 + k) % 128
            cols = torch.arange(4)[:, None, None] * 4 + torch.arange(2)[:, None] * 16 + torch.arange(4)
            expected = group[tile * 16:tile * 16 + 16, 32 * offset + cols]
            assert torch.equal(packed[tile, offset], expected.transpose(0, 1))


def test_routed_tp8_router_preserves_four_mmac_stripes_for_each_rank():
    weight = (torch.arange(384 * 5120).view(384, 5120) % 251).bfloat16()
    for rank in range(8):
        shard = serving_full_k2._pack_router_shard(weight, rank)
        assert shard.shape == (8, 160, 4, 6, 8) and shard.is_contiguous()
        for split in range(4):
            stripe = shard[:, split::4].permute(0, 3, 1, 2, 4).reshape(48, 40, 32)
            expected = weight[rank * 48:(rank + 1) * 48].view(48, 40, 4, 32)[:, :, split]
            assert torch.equal(stripe, expected)
    fp32 = weight.float()
    assert serving_full_k2._pack_router_shard(fp32, 3).data_ptr() == fp32[144].data_ptr()


@pytest.mark.parametrize("halves", [1, 2])
def test_shared_tp8_packs_matching_gate_and_up_channels(halves):
    rows, width, rank = 256, 128, 5
    weight = torch.arange(halves * rows * width).view(halves * rows, width)
    scale = torch.arange(halves * rows)
    packed, scales = serving_full_k2._pack_shared_shard(weight, scale, rank, halves)
    unpacked = packed.view(halves, 2, 2, 16, 64).transpose(2, 3).reshape(halves, 32, width)
    assert packed.is_contiguous() and scales.is_contiguous()
    assert torch.equal(unpacked, weight.view(halves, rows, width)[:, 160:192])
    assert torch.equal(scales.view(halves, 32), scale.view(halves, rows)[:, 160:192])


def test_routed_tp8_partitions_hipc_rows_by_destination(monkeypatch):
    def projection(n, k):
        # Follow expert::hipc_base independently of the loader permutation.
        row = torch.arange(n)[:, None]
        depth = torch.arange(k // 16)[None, :]
        channel = (row & ~31) * 4 + (row & 6) * 4 + (row & 24) // 4 + (row & 1)
        indices = channel + (depth % 4) * 32 + (depth // 4) * n * 4
        packed = torch.arange(n * k // 8, dtype=torch.int32)
        reference = packed.view(-1, 2)[indices].view(n, k // 8)
        return packed.view(torch.int8).view(1, n, k // 2), reference

    w13, gate_up = projection(4608, 256)
    w2, down = projection(256, 2304)
    s13 = torch.arange(4608).bfloat16()
    s2 = torch.arange(256).bfloat16()
    experts = SimpleNamespace(w13_weight=w13, w2_weight=w2, w13_weight_scale=s13.float().view(1, -1, 1) / 16,
                              w2_weight_scale=s2.float().view(1, -1, 1) / 16)
    tp = Mock()

    def exchange(dst, src, *, group):
        assert group is tp.device_group
        # Inspect all eight outgoing slices of this owner in rank order.
        dst.copy_(src)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    gate, gs, up, us, result, ds = serving_full_k2._reshard_routed(experts, SimpleNamespace(tp_group=tp))
    assert torch.equal(gate, gate_up[:2304].view(8, 288, 32))
    assert torch.equal(up, gate_up[2304:].view(8, 288, 32))
    assert torch.equal(result, down.view(8, 32, 288))
    assert torch.equal(gs, s13[:2304].view(8, 288))
    assert torch.equal(us, s13[2304:].view(8, 288))
    assert torch.equal(ds, s2.view(8, 32))


@pytest.mark.parametrize("prefill", [True, False])
@pytest.mark.parametrize("direct", [True, False])
def test_routed_tp8_prepares_weights_and_synchronizes_only_once(monkeypatch, prefill, direct):
    runner = object.__new__(serving_full_k2.FullK2)
    runner.routed_expert_tp8 = False
    runner.routed_tp8_weights = {}
    runner.layers = {0: None, 1: None}
    if direct:
        weights = [SimpleNamespace(_mono_tp8_weights=f"layer{i}") for i in runner.layers]
    else:
        weights = [SimpleNamespace(w13_weight=object(), w2_weight_low_latency=object()) for _ in runner.layers]
    runner.model = SimpleNamespace(layers=[
        SimpleNamespace(self_attn=SimpleNamespace(layer_id=i), mlp=SimpleNamespace(experts=weights[i]))
        for i in runner.layers
    ])
    runner.parallel = Mock()
    runner.device = torch.device("cuda:0")
    device_barrier = Mock()
    monkeypatch.setattr(torch.distributed, "barrier", device_barrier)
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    reshard = Mock(side_effect=["layer0", "layer1"])
    monkeypatch.setattr(serving_full_k2, "_reshard_routed", reshard)

    original = [vars(w).copy() for w in weights]
    runner.prepare_routed_layers()
    assert [vars(w) for w in weights] == original
    reshard.assert_not_called()
    device_barrier.assert_not_called()

    runner.routed_expert_tp8 = True
    runner.prepare_routed_layers()
    runner.prepare_routed_layers()

    assert runner.routed_tp8_weights == {0: "layer0", 1: "layer1"}
    assert all(set(vars(w)) == {"forward"} for w in weights)
    runner.op = Mock()
    runner.mailbox = Mock()
    runner.scratch, runner.rank, runner.timeout = object(), 3, 1234
    counts = [0, 128, 0, 7, 0, 0, 0, 0] if prefill else [0, 6, 0, 6, 0, 0, 0, 0]
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.dp_attention",
                        SimpleNamespace(get_dp_global_num_tokens=lambda: counts, get_is_extend_in_batch=lambda: prefill))
    x, topk = object(), Mock()
    assert weights[1].forward(hidden_states=x, topk_output=topk) is runner.op.routed_prefill.return_value
    runner.op.routed_prefill.assert_called_once_with(
        x, topk.topk_ids, topk.topk_weights, runner.routed_tp8_weights[1], counts, prefill,
        runner.mailbox.addresses, runner.mailbox.bytes, runner.scratch, 3, 1234,
    )
    if direct:
        device_barrier.assert_called_once_with(group=runner.parallel.tp_group.device_group, device_ids=[0])
        runner.parallel.tp_group.barrier.assert_not_called()
        reshard.assert_not_called()
        empty_cache.assert_not_called()
    else:
        device_barrier.assert_not_called()
        runner.parallel.tp_group.barrier.assert_called_once_with()
        assert reshard.call_count == len(runner.layers)
        empty_cache.assert_called_once_with()


def test_decode_output_views_reuse_the_initialized_six_row_storage():
    runner = object.__new__(serving_full_k2.FullK2)
    runner.device = "cpu"
    outputs = runner._outputs()
    assert set(outputs) == {0, 1, 6}
    for empty, single, full in zip(outputs[0], outputs[1], outputs[6]):
        assert empty.shape == (0, *full.shape[1:])
        assert single.shape == (1, *full.shape[1:])
        assert full.shape[0] == 6 and not full.any()
        single.fill_(1)
        assert full[0].all() and not full[1:].any()


def test_c1_indexers_share_candidate_blocks_only_after_the_source(monkeypatch):
    monkeypatch.setattr(serving_full_k1, "ops", Mock())
    monkeypatch.setattr(serving_full_k1, "_projection", lambda *_: (torch.empty(0), torch.empty(0)))
    monkeypatch.setattr(serving_full_k1, "_index_weights", lambda *_: ())

    def layer(i, source=False):
        ix = SimpleNamespace(is_candidate_source=source, uses_candidates=not source,
                             candidate_block_size=8, candidate_topk_blocks=2048)
        attn = Mock(layer_id=i, indexer=ix, compress_ratio=1, compressor=object() if source else None)
        return Mock(self_attn=attn, engram=None, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-20)

    def build(*layers):
        return serving_full_k1.FullK1(SimpleNamespace(layers=layers), torch.empty(0), torch.empty(0))

    with pytest.raises(ValueError, match="Missing candidate source"):
        build(layer(24))
    front = build(layer(20, source=True), layer(24), layer(28))
    blocks = front.layers[20][-1]
    assert blocks.shape == (6, 2048) and blocks.dtype == torch.int32
    assert blocks is front.layers[24][-1] is front.layers[28][-1]


@pytest.mark.parametrize("rows,source,qkv_tp8", [(1, 0, False), (1, 7, True), (6, 7, False),
                                                   (1, -1, False), (0, 7, True)])
def test_query_sharing_uses_mailbox_and_only_publishes_on_single_source(monkeypatch, rows, source, qkv_tp8):
    op = Mock()
    op.scratch_bytes.return_value = 16
    monkeypatch.setattr(serving_full_k1, "ops", lambda: op)
    monkeypatch.setattr(serving_full_k1, "_count", Mock())
    monkeypatch.setattr(serving_full_k1, "_index_inputs", lambda *_: ((), 0, ()))
    queries = torch.empty((6, 64, 512), dtype=torch.bfloat16)
    front = serving_full_k1.FullK1(SimpleNamespace(layers=[]), torch.empty(0), queries)
    front.layers[0] = (), (), (), None
    attn, batch, peers = SimpleNamespace(layer_id=0), Mock(), object()
    backend = Mock(req_to_token=torch.empty((1, 262144 + 1), device="meta"))
    batch.forward_mode.is_idle.return_value = not rows
    out_slots = torch.arange(rows)
    outputs, _ = front.run(
        attn, Mock(), (None,) * 4, torch.arange(rows), batch, backend, out_slots, None, None,
        ("candidate", "decode" if rows == 1 else "target_verify", None), peers, source, qkv_tp8=qkv_tp8,
    )
    assert outputs[0].shape == (rows, 64, 512)
    if not rows:
        op.launch.assert_not_called()
        op.scratch_bytes.assert_not_called()
    else:
        op.scratch_bytes.assert_called_once_with(262144 + 256)
        assert outputs[0].data_ptr() == queries.data_ptr()
        assert op.launch.call_args.args[6] is out_slots
        assert op.launch.call_args.args[-5:] == (peers if source >= 0 else None, source, None, False, qkv_tp8)
        if source >= 0:
            local = torch.empty_like(queries)
            actual, _ = front.run(
                attn, Mock(), (None,) * 4, torch.arange(rows), batch, backend, out_slots, None, None,
                ("candidate", "decode" if rows == 1 else "target_verify", None), peers, source, local_query=local,
            )
            assert actual[0].data_ptr() == local.data_ptr()
            assert actual[0].shape == (rows, 64, 512)
            assert op.launch.call_args.args[-5:] == (None, None, None, -1, True)
            assert front.outputs[rows][0].data_ptr() == queries.data_ptr()
            if rows == 6:
                full, _ = front.run(
                    attn, Mock(), (None,) * 4, torch.arange(rows), batch, backend, out_slots, None, None,
                    ("candidate", "target_verify", None), peers, source, batch_query=True,
                )
                assert full[0].data_ptr() == queries.data_ptr()
                assert op.launch.call_args.args[-6:] == (None, None, None, -1, False, True)
            kv_peers = torch.arange(8)
            meta = SimpleNamespace(swa_page_indices=torch.arange(128 * rows).view(rows, 128),
                                   swa_topk_lengths=torch.full((rows,), 128))
            backend.forward_metadata.core_attn_metadata = meta
            backend.token_to_kv_pool.get_swa_key_bytes_per_token.return_value = 584
            backend.token_to_kv_pool.is_bf16_attention_kv_cache = False
            window = (kv_peers, *serving_full_k2._window_views(backend, rows))
            front.run(attn, Mock(), (None,) * 4, torch.arange(rows), batch, backend, out_slots, None, None,
                      ("candidate", "decode", None), peers, source, qkv_tp8=qkv_tp8, window=window)
            addresses, slots, lengths, layer = op.launch.call_args.args[-4:]
            assert addresses is kv_peers and layer == 0
            assert slots.data_ptr() == meta.swa_page_indices.data_ptr()
            assert lengths.data_ptr() == meta.swa_topk_lengths.data_ptr()


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("qkv,peer_k1,routed", [
    (True, True, False), (True, False, True), (False, False, True), (True, False, False),
])
def test_tp8_peer_binds_index_and_attention_weights(refresh, rows, qkv, peer_k1, routed):
    layer, runner = Mock(), Mock()
    layer.self_attn.layer_id = 2
    layer.self_attn.indexer = object() if refresh else None
    q = torch.empty(0, 64, 512)
    routing = (None, object())
    params = (2.0, True, 1e-6, 1e-20, 1e-6, 20)
    runner.layers = {2: (tuple(range(18)), {0: ()}, None, routing, params)}
    runner.decode_weights = {2: tuple(range(18))}
    runner.verify_wo_a = {2: "packed verify WO_A"}
    runner.front.shards = {}
    runner.front.layers = {2: ((0, "attn_fn", 2, 3, 4, 5, 6, 7), (), ("wq", "scale", "head"), None)}
    runner.routed_tp8_weights = {2: tuple(range(6))}
    if not (peer_k1 or routed):
        runner.tp_cache = None
    serving_full_k2.FullK2.run(
        runner, layer.self_attn, q, None, None, None, Mock(), {}, None, (), False, None, None, (0, rows),
        qkv_tp8=qkv, peer_k1=peer_k1, routed_expert_tp8=routed,
    )
    args = runner.op.launch.call_args.args
    assert args[13:15] == routing
    assert args[22:28] == params
    expected = runner.decode_weights[2] if rows == 1 else runner.layers[2][0]
    if rows == 6 and routed:
        expected = (runner.verify_wo_a[2], *expected[1:])
    if qkv:
        expected += (4, 5, 6, 7)
        if runner.tp_cache and refresh:
            expected += ("wq", "scale")
        if runner.tp_cache and rows == 6:
            expected += ("attn_fn",)
    assert args[10] == expected
    if routed:
        assert args[-7:] == (True, *runner.routed_tp8_weights[2])
        args = args[:-7]
    assert args[-3:] == (runner.tp_cache.addresses if runner.tp_cache else None, 2, refresh)


@pytest.mark.parametrize("width,local", [(1, 1), (6, 6), (6, 0)])
def test_multi_tp8_uses_local_attention_and_existing_routed_shards(monkeypatch, width, local):
    runner = Mock(rank=3)
    runner.front.shards = {}
    runner.verify_wo_a = {2: object()}
    runner.local_weights = {2: tuple(object() for _ in range(16))}
    runner.layers = {2: (object(), {local: ()}, None, (None, None), (0,) * 6)}
    runner.routed_tp8_weights = {2: tuple(object() for _ in range(6))}
    attn = SimpleNamespace(layer_id=2, indexer=None, attn_sink=None)
    monkeypatch.setattr(serving_full_k2, "_cache_inputs", lambda *a: ((), (), (0, 0, 0)))
    q = torch.empty((local, 64, 512))
    serving_full_k2.FullK2.run(runner, attn, q, None, None, None, Mock(), {}, None, (), False, None,
                               None, (-1, width), routed_expert_tp8=True)
    args = runner.op.launch.call_args.args
    expected = runner.local_weights[2]
    if width == 6:
        expected = (runner.verify_wo_a[2], *expected[1:])
    assert args[10] == expected
    assert args[32:35] == (-1, width, runner.grid_counter)
    assert args[-10:-7] == (None, 2, False)
    assert args[-7:] == (True, *runner.routed_tp8_weights[2])


def test_k2_reuses_page_views_per_forward_and_ratio_only():
    backend = Mock()
    pool, meta = backend.token_to_kv_pool, backend.forward_metadata.core_attn_metadata
    pool.is_bf16_attention_kv_cache = False
    pool.get_swa_key_bytes_per_token.return_value = 584
    pool.get_swa_raw_buffer.side_effect = lambda i: ("swa", i)
    pool.get_extra_key_buffer.side_effect = lambda i: ("extra", i)
    meta.swa_page_indices = torch.zeros((6, 128))
    meta.swa_topk_lengths = torch.ones(6)
    meta.sparse_page_indices.side_effect = lambda ratio: torch.full((6, 512), ratio)
    meta.sparse_topk_lengths.side_effect = lambda ratio: torch.full((6,), ratio)
    views = {0: serving_full_k2._window_views(backend, 1)}
    for i, ratio in enumerate((1, 2, 1)):
        attn = SimpleNamespace(layer_id=i, compress_ratio=ratio)
        swa, extra, _ = serving_full_k2._cache_inputs(backend, attn, 1, views)
        assert swa[0] == ("swa", i) and extra[0] == ("extra", i)
        assert swa[1] is views[0][0] and swa[2] is views[0][1]
        assert extra[1].shape == (1, 512) and extra[2].item() == ratio
        if i == 0:
            extra[1][0, 0] = 99
        if i == 2:
            assert extra[1][0, 0] == 99
    assert meta.sparse_page_indices.call_count == meta.sparse_topk_lengths.call_count == 2
    swa, extra, _ = serving_full_k2._cache_inputs(backend, attn, 6)
    assert swa[1].shape == (6, 128) and extra[1][0, 0] == 1


def test_k2_exchange_timeout_reports_the_waiting_rank_peer_and_stage():
    runner = object.__new__(serving_full_k2.FullK2)
    runner.fault = torch.zeros(1, dtype=torch.int32)
    runner.check_exchange()
    runner.fault.fill_(((7 + 1) << 8) | (3 << 5) | 21)
    with pytest.raises(RuntimeError, match="rank 7 waiting for rank 3 at stage 21"):
        runner.check_exchange()


@pytest.mark.parametrize("stage,part", [(17, "input"), (19, "output")])
def test_k1_post_timeout_identifies_the_exchange(stage, part):
    with pytest.raises(RuntimeError, match=f"K1 FFN post {part} timeout on rank 7 waiting for rank 3"):
        serving._check_exchange(torch.tensor(((7 + 1) << 8) | (3 << 5) | stage))


@pytest.mark.parametrize("stage, kernel", [(28, "K2 Engram WKV"), (30, "K1"), (31, "K2")])
def test_graph_grid_timeout_reports_the_kernel_and_local_rank(stage, kernel):
    with pytest.raises(RuntimeError, match=f"{kernel} graph grid timeout on rank 6"):
        serving._check_exchange(torch.tensor(((6 + 1) << 8) | (6 << 5) | stage))


def test_overlap_checks_each_k2_exchange_before_processing_its_result(monkeypatch):
    runner = object.__new__(serving_full_k2.FullK2)
    runner.device, runner.fault = "cuda", Mock()
    runner.fault.to.side_effect = [torch.tensor(0), torch.tensor(1 << 8)]
    events = [Mock(), Mock()]
    stream = Mock()
    stream.record_event.side_effect = events
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)

    def submit(_, batch):
        assert serving._decode_policy.get() == "candidate"
        runner.check_exchange()
        return SimpleNamespace()

    batch = Mock()
    batch.forward_mode.is_decode.return_value = True
    first, second = (serving._run_batch(submit, None, batch) for _ in range(2))
    assert serving._exchanges.get() is None
    assert serving._decode_policy.get() is None
    assert not any(event.synchronize.called for event in events)
    consume = Mock()
    serving._process_batch_result(consume, None, 1, first)
    events[0].synchronize.assert_called_once()
    events[1].synchronize.assert_not_called()
    with pytest.raises(RuntimeError, match="K2 timeout"):
        serving._process_batch_result(consume, None, 2, second)
    events[1].synchronize.assert_called_once()
    consume.assert_called_once_with(None, 1, first)


def test_target_precompile_skips_dspark_draft(monkeypatch):
    draft = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    native = Mock()
    full_k2 = Mock()
    monkeypatch.setattr(serving_full_k2, "FullK2", full_k2)

    assert serving_full_k2.precompile(native, draft) is native.return_value

    native.assert_called_once_with(draft)
    full_k2.assert_not_called()


@pytest.mark.parametrize("change", ["same", "request", "iteration", "sampling", "owner"])
def test_k3_only_reuses_the_next_proposal_of_the_same_request(monkeypatch, change):
    monkeypatch.setattr(serving_draft, "_policy", lambda: "candidate")
    monkeypatch.setattr(serving_draft, "_supports_draft_tp8", lambda worker: True)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(torch.distributed, "broadcast", Mock())
    req, proposal = object(), object()
    runner = Mock(rank=1 if change == "owner" else 0, pending=(lambda: req, 8, proposal))
    worker = SimpleNamespace(draft_model=SimpleNamespace(_mono_draft=runner))
    batch = SimpleNamespace(
        global_num_tokens=[1] + [0] * 7, reqs=[object() if change == "request" else req],
        forward_iter=10 if change == "iteration" else 9, has_grammar=False, is_extend_in_batch=False,
        dp_spec_prefill_coordination_applied=False, sampling_info=SimpleNamespace(is_all_greedy=change != "sampling"),
    )
    native = Mock()

    def decode(worker, batch):
        step = serving_draft._k3_step.get()
        assert step.sampled == (change == "sampling")
        if step.sampled:
            assert not step.skip_idle and step.proposal is None
        return serving_draft.propose(native, worker, verify_window=object())

    result = serving_draft.decode(decode, worker, batch)
    assert result is (proposal if change == "same" else native.return_value)
    assert runner.pending is None and serving_draft._k3_step.get() is None
    assert serving_draft.decode(decode, worker, batch) is native.return_value


@pytest.mark.parametrize("active,all_ready", [(True, True), (True, False), (False, True), (False, False)])
def test_multi_source_k3_reuses_only_when_all_active_ranks_are_ready(monkeypatch, active, all_ready):
    monkeypatch.setenv(serving_draft.ROUTED_ENV, "1")
    monkeypatch.setattr(serving_draft, "_policy", lambda: "candidate")
    req, proposal = object(), object()
    runner = Mock(rank=2, pending=(lambda: req, 8, proposal) if active else None)
    worker = SimpleNamespace(draft_model=SimpleNamespace(_mono_draft=runner))
    batch = SimpleNamespace(global_num_tokens=[1, 1, int(active)] + [0] * 5, reqs=[req] if active else [],
                            forward_iter=9, has_grammar=False, is_extend_in_batch=False,
                            dp_spec_prefill_coordination_applied=False, sampling_info=SimpleNamespace(is_all_greedy=True))

    def agree(ready, op, group):
        assert group is runner.parallel.tp_group.cpu_group and op == torch.distributed.ReduceOp.MIN
        assert ready.item() == 1
        ready.fill_(int(all_ready))

    monkeypatch.setattr(torch.distributed, "all_reduce", agree)
    native = Mock()

    def decode(worker, batch):
        step = serving_draft._k3_step.get()
        assert step.source == -1 and not step.sampled and step.skip_idle == all_ready
        if active:
            return serving_draft.propose(native, worker, verify_window=object())
        return serving_draft.idle(native, worker, batch)

    result = serving_draft.decode(decode, worker, batch)
    assert result is ((proposal if active else None) if all_ready else native.return_value)
    assert native.call_count == int(not all_ready)
    assert runner.pending is None and serving_draft._k3_step.get() is None


@pytest.mark.parametrize("owner", [False, True])
def test_sampled_draft_sends_only_hidden_states_to_sampler(monkeypatch, owner):
    from contextlib import nullcontext

    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_dspark", SimpleNamespace(
        LogitsProcessorOutput=SimpleNamespace,
        get_global_expert_distribution_recorder=lambda: SimpleNamespace(disable_this_region=nullcontext),
    ))
    backend = Mock()
    meta = backend.forward_metadata.core_attn_metadata
    meta.swa_page_indices = torch.arange(5 * 192).view(5, 192)
    meta.swa_topk_lengths = torch.full((5,), 133)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_context",
                        SimpleNamespace(get_attn_backend=lambda: backend))
    runner = object.__new__(serving_draft.Draft)
    runner.rank, runner.idle = (2 if owner else 7), torch.empty((0, 5120))
    runner.op, runner.mailbox, runner.scratch, runner.activation = Mock(), Mock(), Mock(), Mock()
    runner.k3, runner.attention, runner.timeout = ([], [], [], [], []), (0, 1, 2), 100
    model = Mock(stages=[Mock() for _ in range(3)])
    model.forward_embed.return_value = torch.empty(5, 4, 5120)
    model.stages[0].attn_hc.norm.return_value = torch.empty(5, 5120)
    token = serving_draft._k3_step.set(SimpleNamespace(sampled=True))
    try:
        out = runner.run(model, object(), torch.arange(5), object(), 2)
    finally:
        serving_draft._k3_step.reset(token)
    x, state, caches, *_ = runner.op.draft_tp8.call_args.args
    assert out.next_token_logits is None and out.hidden_states is x
    assert x.shape == (5 if owner else 0, 5120)
    assert len(caches) == (3 if owner else 0)
    if owner:
        assert torch.equal(state[4], meta.swa_page_indices[0])
        assert state[5].tolist() == [133]
    else:
        assert not state
        model.forward_embed.assert_not_called()
    runner.op.k3.assert_not_called()


@pytest.mark.parametrize("supported", [True, False])
def test_sampled_draft_head_coordinates_native_fallback(monkeypatch, supported):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_head

    monkeypatch.setitem(sys.modules, "sglang.srt.models.dspark",
                        SimpleNamespace(should_apply_lm_head_quant_method=lambda *_: not supported))
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda group, rank: rank)
    broadcast = Mock()
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    shard = Mock()
    monkeypatch.setattr(serving_head, "sharded_logits", shard)
    weight = torch.empty((129280, 5120), dtype=torch.bfloat16, device="meta")
    lm = SimpleNamespace(weight=weight, quant_method=None)
    model = SimpleNamespace(lm_head=lm, _use_fp32_lm_head=False, draft_lm_head_vp=None)
    step = serving_draft.K3Step(SimpleNamespace(draft_model=model), None, Mock(), 2, None, False, sampled=True)
    full_group = step.runner.parallel.tp_group
    step.runner.parallel.tp_group = Mock(world_size=1)
    hidden = torch.empty((5, 5120), dtype=torch.bfloat16)
    native = Mock()

    def proposal(self, **kwargs):
        return serving_draft.project_draft_head(native, hidden, lm)

    token = serving_draft._k3_step.set(step)
    try:
        result = serving_draft.propose(proposal, object(), verify_window=object())
        assert step.head_group is None
        broadcast.assert_called_once()
        assert broadcast.call_args.kwargs["group"] is full_group.cpu_group
        assert broadcast.call_args.args[0].item() == supported
        if supported:
            native.assert_not_called()
            shard.assert_called_once_with(hidden, weight, full_group, 2, 5)
            assert result is shard.return_value
        else:
            shard.assert_not_called()
            native.assert_called_once_with(hidden, lm)
            assert result is native.return_value
    finally:
        serving_draft._k3_step.reset(token)


@pytest.mark.parametrize("selected", [False, True])
def test_k3_peer_profiles_only_the_selected_replay(selected):
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import DecodeStep

    runner = Mock(rank=1, idle=torch.empty((0, 5120)), k3=())
    k3 = serving_draft.K3Step(Mock(), None, runner, 0, None, False)
    frame = Mock()
    step = DecodeStep(Mock(), 10)
    step.adopt(frame)
    k3.run(None, None, None, None, None, step if selected else None)
    timeline = runner.op.k3.call_args.args[-1]
    if selected:
        frame.timeline.assert_called_once_with("k3", -1, runner.idle)
        assert timeline is frame.timeline.return_value
    else:
        frame.timeline.assert_not_called()
        assert timeline is None


def test_k3_skips_only_the_commit_already_done_by_this_step():
    history, lengths, other = object(), object(), object()
    step = SimpleNamespace(accept=SimpleNamespace(commit_lens=lengths), history=history)
    native = Mock()
    marker = serving_draft._k3_step.set(step)
    try:
        serving_draft.commit_hidden(native, None, commit_lens=lengths)
        serving_decode.commit_after_verify(native, SimpleNamespace(history=history), None, None, lengths)
        native.assert_not_called()
        serving_draft.commit_hidden(native, None, commit_lens=other)
        serving_decode.commit_after_verify(native, SimpleNamespace(history=None), None, None, lengths)
        assert native.call_count == 2
    finally:
        serving_draft._k3_step.reset(marker)


def test_draft_precompile_only_attaches_for_five_row_dspark(monkeypatch):
    from sglang.srt import runtime_context

    draft = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"), is_lifecycle_only=False,
        block_size=4, gamma=4, sample_from_anchor=True, num_stages=3, hc_pre_from_prev_sublayer=True,
    )
    native, runner, parallel = Mock(), Mock(), object()
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(serving_draft, "Draft", runner)
    assert serving_draft.precompile(native, draft) is native.return_value
    runner.assert_not_called()
    draft.block_size = draft.gamma = 5
    assert serving_draft.precompile(native, draft) is native.return_value
    runner.assert_called_once_with(draft, parallel)
    assert draft._mono_draft is runner.return_value


@pytest.mark.parametrize("counts,extend,coordinated,policy,source", [
    ([0] * 7 + [5], False, False, "candidate", 7),
    ([5] + [0] * 7, False, False, "shadow", 0),
    ([5] + [0] * 7, False, False, "native", None),
    ([5] + [0] * 7, True, False, "candidate", None),
    ([5] + [0] * 7, False, True, "candidate", None),
    ([5, 5] + [0] * 6, False, False, "candidate", None),
    ([6] + [0] * 7, False, False, "candidate", None),
    ([0] * 8, False, False, "candidate", None),
])
def test_draft_dispatch_uses_global_counts_even_on_idle_peers(monkeypatch, counts, extend, coordinated, policy, source):
    monkeypatch.delenv(serving_draft.ROUTED_ENV, raising=False)
    monkeypatch.delenv("SGLANG_AMD_DSV41_PROFILE_DIR", raising=False)
    monkeypatch.setattr(serving_draft, "_policy", lambda: policy)
    batch = SimpleNamespace(global_num_tokens_cpu=counts, is_extend_in_batch=extend,
                            dp_spec_prefill_coordination_applied=coordinated)
    runner = Mock(rank=1)
    model = SimpleNamespace(_mono_draft=runner)
    step = serving_draft.forward(lambda *_: serving_draft._step.get(), model, None, None, batch)
    assert step == (None if source is None else (runner, source, policy))
    assert runner.check_exchange.call_count == int(source is not None)
    assert serving_draft._step.get() is None
    if counts.count(5) > 1:
        monkeypatch.setenv(serving_draft.ROUTED_ENV, "1")
        step = serving_draft.forward(lambda *_: serving_draft._step.get(), model, None, None, batch)
        assert step == (runner, -1, policy)


@pytest.mark.parametrize("rank", [0, 7])
def test_draft_ffn_routes_inside_the_expert_launch(monkeypatch, rank):
    monkeypatch.setattr(serving, "_counts", {})
    stage = SimpleNamespace(stage_id=0, mlp=Mock())
    runner = Mock(rank=rank, experts=[object()])
    x = torch.empty((5 if rank == 7 else 0, 5120), dtype=torch.bfloat16)
    token = serving_draft._step.set((runner, 7, "candidate"))
    native = Mock()
    batch = Mock(global_num_token_non_padded_cpu=5 if rank == 7 else 0)
    try:
        result = serving_draft.ffn(native, stage, x, batch)
    finally:
        serving_draft._step.reset(token)
    native.assert_not_called()
    batch.moe_num_token_non_padded.assert_not_called()
    stage.mlp.gate.assert_not_called()
    stage.mlp.topk.assert_not_called()
    args = runner.op.draft_ffn.call_args.args
    assert args[1:4] == (stage.mlp.gate.weight, stage.mlp.gate.e_score_correction_bias, runner.activation)
    assert args[8:10] == (rank, 7)
    assert args[-1] is result and result.shape == x.shape


@pytest.mark.parametrize("rank", [0, 7])
@pytest.mark.parametrize("source", [-1, 7])
def test_draft_source_fuses_boundaries_and_peers_only_join_exchanges(monkeypatch, rank, source):
    from contextlib import nullcontext

    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v4_dspark", SimpleNamespace(
        LogitsProcessorOutput=SimpleNamespace,
        get_global_expert_distribution_recorder=lambda: SimpleNamespace(disable_this_region=nullcontext),
    ))
    runner = object.__new__(serving_draft.Draft)
    runner.rank, runner.idle, runner.op = rank, torch.empty((0, 5120)), Mock()
    runner.scratch = object()
    model = Mock(stages=[Mock() for _ in range(3)])
    for stage in model.stages:
        stage.self_attn.maybe_use_decode_attn_tp.side_effect = lambda _: nullcontext()
    model.forward_embed.return_value = torch.empty((5, 4, 5120))
    runner.op.draft_mix.return_value = object(), object()
    batch = SimpleNamespace(global_num_tokens_cpu=[5] * 8)
    monkeypatch.setattr(serving, "_dp_counts", Mock(get=lambda: (0,) + (1,) * 7))
    out = runner.run(model, object(), object(), batch, source)
    for stage in model.stages:
        stage._run_ffn.assert_called_once()
        assert stage.self_attn.call_count == int(rank == 7)
    if rank == 7:
        calls = runner.op.draft_mix.call_args_list
        assert len(calls) == 6
        assert all(c.args[-3] is runner.scratch for c in calls)
        assert calls[0].args[-2] is model.stages[0].ffn_hc.norm.weight
        assert calls[1].args[-2] is model.stages[1].attn_hc.norm.weight
        assert calls[-1].args[-2] is None
        assert out.hidden_states is runner.op.draft_mix.return_value[1]
    else:
        model.forward_embed.assert_not_called()
        runner.op.draft_mix.assert_not_called()
        assert out.hidden_states is runner.idle


@pytest.mark.parametrize("decode,policy", [(True, "candidate"), (False, "candidate"), (True, "shadow")])
def test_draft_kv_commit_excludes_six_token_prefill_and_shadow(monkeypatch, decode, policy):
    monkeypatch.setattr(serving, "_policy", lambda: policy)
    runner = Mock(attention={40: (), 41: (), 42: ()})
    model = SimpleNamespace(_mono_draft=runner)
    pool = Mock(unified_kv_pool=None, is_bf16_attention_kv_cache=False)
    pool.get_swa_key_page_size.return_value = 256
    pool.get_swa_key_bytes_per_token.return_value = 584
    pool.get_swa_raw_buffer.side_effect = lambda i: i
    x = torch.empty((6, 5120), dtype=torch.bfloat16)
    positions = torch.arange(6)
    slots = torch.tensor([11, 12, -1, -1, -1, -1], dtype=torch.int32)
    native, batch = Mock(), Mock()
    batch.forward_mode.is_decode.return_value = decode

    def submit(_, batch):
        serving_draft.commit_kv(native, model, main_x=x, positions=positions, swa_loc=slots, pool=pool)
        raise RuntimeError("after commit")

    with pytest.raises(RuntimeError, match="after commit"):
        serving._run_batch(submit, None, batch)
    assert serving._decode_policy.get() is None and serving._exchanges.get() is None
    if decode and policy == "candidate":
        native.assert_not_called()
        runner.op.draft_commit.assert_called_once_with(x, slots, positions, runner.commit_weights,
                                                       [40, 41, 42], runner.scratch)
    else:
        runner.op.draft_commit.assert_not_called()
        native.assert_called_once_with(model, main_x=x, positions=positions, swa_loc=slots, pool=pool)


@pytest.mark.parametrize("greedy,sync,tp,policy", [
    (True, False, 1, "candidate"), (False, False, 1, "candidate"), (True, True, 1, "candidate"),
    (True, False, 2, "candidate"), (True, False, 1, "shadow"),
])
def test_draft_sampling_only_fuses_local_greedy_blocks(monkeypatch, greedy, sync, tp, policy):
    from sgl_amd_mono.deepseek_v41.gfx936 import k2

    mask = torch.tensor([True])
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.dspark_components.dspark_draft", SimpleNamespace(
        SpecTpSyncSite=SimpleNamespace(DSPARK_DRAFT_GREEDY=object()), DraftBlockResult=SimpleNamespace,
    ))
    ops, native = Mock(), Mock()
    tokens, logits = object(), object()
    temperatures = torch.tensor([1e-5])
    ops.draft_sample.return_value = tokens, logits, mask, temperatures
    monkeypatch.setattr(k2, "ops", lambda: ops)
    monkeypatch.setattr(serving_draft, "_policy", lambda: policy)
    weight = torch.empty((129280, 256), device="meta", dtype=torch.bfloat16)
    head = SimpleNamespace(
        _tp_shard=SimpleNamespace(tp_size=tp), _is_dsv41=True, _opt_markov_w2_bf16=True, _opt_markov_w2_tp_shard=True,
        markov_rank=256, vocab_size=129280, markov_w1=SimpleNamespace(weight=weight), markov_w2=SimpleNamespace(weight=weight),
    )
    kwargs = dict(
        base_logits=torch.empty((1, 5, 129280), device="meta", dtype=torch.bfloat16), anchor_tokens=torch.tensor([1]),
        draft_hidden=object(), sampling_info=SimpleNamespace(
            is_all_greedy=greedy, temperatures=torch.zeros(1, 1, device="meta"),
            top_ks=torch.ones(1, dtype=torch.int32, device="meta"),
        ),
        markov_head=head, device="meta", tp_sync=SimpleNamespace(enabled=lambda _: sync),
    )
    out = serving_draft.sample_draft_block(native, **kwargs)
    if greedy and not sync and tp == 1 and policy == "candidate":
        native.assert_not_called()
        assert out.draft_tokens is tokens and out.corrected_logits is logits and out.greedy_mask is mask
        assert out.temperatures is temperatures
        sampling = kwargs["sampling_info"]
        ops.draft_sample.assert_called_once_with(kwargs["base_logits"], kwargs["anchor_tokens"], weight, weight,
                                                 sampling.top_ks, sampling.temperatures)
        sampling.temperatures = torch.zeros(1, 1, device="meta", dtype=torch.float16)
        assert serving_draft.sample_draft_block(native, **kwargs) is native.return_value
    else:
        native.assert_called_once_with(**kwargs)
        ops.draft_sample.assert_not_called()


@pytest.mark.parametrize("case", [
    "greedy", "compact", "compact_sim", "sample", "sync", "simulated", "folded", "ragged", "block", "short", "shadow",
])
def test_greedy_verify_only_fuses_static_local_six_row_acceptance(monkeypatch, case):
    from sgl_amd_mono.deepseek_v41.gfx936 import k2

    site = SimpleNamespace(DSPARK_ACCEPT_GREEDY=object())
    result, native, ops = Mock(), Mock(), Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.dspark_components.dspark_verify",
                        SimpleNamespace(AcceptOuts=result, SpecTpSyncSite=site))
    monkeypatch.setattr(k2, "ops", lambda: ops)
    monkeypatch.setattr(serving_draft, "_policy", lambda: "shadow" if case == "shadow" else "candidate")
    ops.verify_greedy.return_value = tuple(object() for _ in range(6))
    executor = SimpleNamespace(
        _target_is_dsv41=True, gamma=5, verify_num_draft_tokens=6, _block_verification=case == "block",
        _simulate_acc_len=3 if case in ("simulated", "compact_sim") else -1,
        _simulated_correct_len=Mock(return_value=torch.tensor([2], dtype=torch.int32)),
        _tp_sync=SimpleNamespace(enabled=lambda _: case == "sync"),
    )
    scores = torch.empty((5 if case == "short" else 6, 129280), device="meta", dtype=torch.float32)
    if case.startswith("compact"):
        scores = torch.arange(6).view(6, 1)
    ids, prefix = torch.arange(6).view(1, 6), torch.tensor([127])
    kwargs = dict(
        folded_accept=case == "folded", bs=1, verify_ids_2d=ids, target_logits=scores, draft_block=object(),
        sampling_info=SimpleNamespace(is_all_greedy=case != "sample"), draft_input=object(),
        layout=object() if case == "ragged" else None, prefix_lens=prefix, draft_tokens=ids[:, 1:],
        simulate_bonus_sampling_info=None,
    )
    output = serving_draft.accept_and_finalize(native, executor, **kwargs)
    if case in ("greedy", "compact", "compact_sim"):
        native.assert_not_called()
        simulated = (executor._simulated_correct_len.return_value,) if case == "compact_sim" else ()
        ops.verify_greedy.assert_called_once_with(scores, ids, kwargs["draft_tokens"], prefix, *simulated)
        result.assert_called_once_with(*ops.verify_greedy.return_value)
        assert output is result.return_value
    else:
        ops.verify_greedy.assert_not_called()
        native.assert_called_once_with(executor, **kwargs)
        assert output is native.return_value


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
    backbone._mono_full_k2.prepare_routed_layers.assert_called_once_with()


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


def test_dp_schedule_exchanges_rank_ordered_records_and_reuses_alternate_buffers(monkeypatch):
    from itertools import cycle
    from sglang.srt import runtime_context

    group = SimpleNamespace(rank=lambda: 5, size=lambda: 8, name=lambda: "gloo")
    tp = SimpleNamespace(cpu_group=group)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: SimpleNamespace(tp_group=tp, attn_dp_size=8))
    pages = torch.arange(176).view(2, 8, 11)
    sync = Mock()
    init = Mock(return_value=(cycle(pages.unbind()), sync))
    monkeypatch.setattr(serving_decode, "_schedule_buffers", init)
    native, out = Mock(), torch.empty(88, dtype=torch.long)
    for step in range(3):
        row = torch.full((11,), -step, dtype=torch.long)
        serving_decode.gather_schedule(native, out, row, group)
        torch.testing.assert_close(out.view(8, 11)[5], row)
        torch.testing.assert_close(out, pages[step % 2].flatten())
    init.assert_called_once_with(group)
    assert sync.call_count == 3
    native.assert_not_called()

    for width, async_op, peer in [(10, False, group), (11, True, group), (11, False, object())]:
        x = torch.empty(width, dtype=torch.long)
        assert serving_decode.gather_schedule(native, out, x, peer, async_op) is native.return_value
        native.assert_called_with(out, x, group=peer, async_op=async_op)
    assert sync.call_count == 3


def test_in_page_decode_only_appends_to_owned_pages(monkeypatch):
    paged = type("Paged", (), {"page_size": 256, "debug_mode": False})
    swa = type("SWA", (), {"page_size": 256, "_swa_req_ring": False})
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.allocator.paged",
                        SimpleNamespace(PagedTokenToKVPoolAllocator=paged))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.allocator.swa",
                        SimpleNamespace(SWATokenToKVPoolAllocator=swa))
    allocator = swa()
    allocator.full_attn_allocator, allocator.swa_attn_allocator = paged(), paged()
    allocator.full_to_swa_index_mapping = torch.empty(768, dtype=torch.long)
    kv = SimpleNamespace(kv_committed_len=255, kv_allocated_len=255)
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(kv=kv)], spec_algorithm=SimpleNamespace(is_none=lambda: True),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41"), is_encoder_decoder=False),
        token_to_kv_pool_allocator=allocator, maybe_evict_swa=Mock(),
        tree_cache=SimpleNamespace(token_to_kv_pool_allocator=allocator, supports_prefix_sharing=lambda: False),
        req_to_token_pool=SimpleNamespace(_aux_cache=None, req_to_token=torch.empty((2, 512), dtype=torch.int32)),
        req_pool_indices=torch.tensor([1]), seq_lens=torch.tensor([255]), seq_lens_cpu=torch.tensor([255]),
    )
    append, native = Mock(), Mock()
    monkeypatch.setattr(serving_decode, "_append_decode_slot", {(1,): append})
    monkeypatch.setattr(serving_decode, "_policy", lambda: "candidate")
    slot = serving_decode.alloc_for_decode(native, batch, 1)
    batch.maybe_evict_swa.assert_called_once()
    assert append.call_args.args[4] is slot and kv.kv_allocated_len == kv.kv_committed_len == 256
    native.assert_not_called()
    batch.seq_lens_cpu.fill_(256)
    assert serving_decode.alloc_for_decode(native, batch, 1) is native.return_value
    append.assert_called_once()
    native.assert_called_once_with(batch, 1)


@pytest.mark.parametrize("slot,count", [(7, 1), (0, 0)])
def test_decode_sync_skips_padding_only_for_one_active_request(monkeypatch, slot, count):
    padding = SimpleNamespace(get_dp_padding_mode=Mock(return_value="sum"), SUM_LEN="sum")
    meta = SimpleNamespace(DpPaddingMode=padding, dp_slot_in=lambda rows: slot,
                           set_dp_buffer_len_from_batch=Mock(), set_is_extend_in_batch=Mock())
    parallel = SimpleNamespace(attn_tp_size=1, attn_cp_size=1)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace(get_parallel=lambda: parallel))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_batch_info", meta)
    monkeypatch.setattr(serving_decode, "_policy", lambda: "candidate")
    counts = [0] * 7 + [1]
    batch = SimpleNamespace(
        batch_size=count, forward_mode=SimpleNamespace(is_target_verify=lambda: False, is_decode_or_idle=lambda: True),
        global_num_tokens_cpu=counts, global_num_tokens_for_logprob_cpu=counts.copy(), input_ids=torch.empty(count),
        can_run_decode_cuda_graph=False, tbo_split_seq_index=None,
        is_extend_in_batch=False, dp_spec_prefill_coordination_applied=False,
    )
    native = Mock()
    serving_decode.prepare_sync(native, batch, None)
    native.assert_not_called()
    assert batch._original_num_tokens == batch._original_batch_size == count
    assert batch.global_dp_buffer_len == 1 and batch.global_num_tokens_padded_cpu == counts
    assert batch.dp_padding_mode == padding.SUM_LEN and batch.attn_tp_sequence_sharded
    counts[0] = 1
    assert serving_decode.prepare_sync(native, batch, None) is native.return_value
    counts[0] = 0
    batch.is_extend_in_batch = True
    assert serving_decode.prepare_sync(native, batch, None) is native.return_value


@pytest.mark.parametrize("width", [1, 5, 6])
def test_scheduler_preserves_idle_rank_mask_before_dp_padding(width):
    batch = SimpleNamespace(global_num_tokens=[0, 1, 0, 1, 1, 1, 1, 1],
                            forward_mode=SimpleNamespace(is_decode=lambda: False))
    padded = SimpleNamespace(global_num_tokens_cpu=[width] * 8)

    def submit(_, batch):
        batch.global_num_tokens[:] = [width] * 8
        return serving._decode_rows(padded)

    assert serving._run_batch(submit, None, batch) == (0, width, 0, width, width, width, width, width)
    assert serving._decode_rows(padded) == [width] * 8


@pytest.mark.parametrize("slot,count", [(0, 0), (7, 6)])
def test_local_rows_match_request_owner_or_idle_peer(monkeypatch, slot, count):
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_batch_info",
                        SimpleNamespace(dp_slot_in=lambda _: slot))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context",
                        SimpleNamespace(get_parallel=lambda: SimpleNamespace(attn_tp_size=1)))
    monkeypatch.setattr(serving_decode, "_policy", lambda: "candidate")
    batch = SimpleNamespace(
        batch_size=int(count > 0), forward_mode=SimpleNamespace(is_decode_or_idle=lambda: True),
        global_num_tokens_cpu=[0] * 7 + [6], global_num_token_non_padded_cpu=count,
        global_num_token_non_padded=torch.tensor(count), input_ids=torch.empty(count),
        is_extend_in_batch=False, dp_spec_prefill_coordination_applied=False,
    )
    original = Mock()
    serving_decode.set_local_count(original, batch, sharded=True)
    assert batch.num_token_non_padded is batch.global_num_token_non_padded
    original.assert_not_called()
    batch.global_num_tokens_cpu.reverse()
    serving_decode.set_local_count(original, batch, sharded=True)
    original.assert_called_once_with(batch, sharded=True)


@pytest.mark.parametrize("width,owner", [(5, 0), (6, 7)])
def test_verify_sync_reuses_device_counts_only_for_unchanged_single_owner_rows(monkeypatch, width, owner):
    group = SimpleNamespace()
    parallel = SimpleNamespace(tp_group=group, attn_tp_size=1, attn_cp_size=1, attn_dp_rank=owner)
    padding = SimpleNamespace(get_dp_padding_mode=Mock(return_value="sum"), SUM_LEN="sum")
    meta = SimpleNamespace(DpPaddingMode=padding, dp_slot_in=lambda rows: owner,
                           set_dp_buffer_len_from_batch=Mock(), set_is_extend_in_batch=Mock())
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace(get_parallel=lambda: parallel))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_batch_info", meta)
    monkeypatch.setattr(serving_decode, "_policy", lambda: "candidate")
    counts = [int(i == owner) for i in range(8)]
    batch = SimpleNamespace(
        global_num_tokens=counts, global_num_tokens_for_logprob=counts.copy(), is_extend_in_batch=False,
        can_run_decode_cuda_graph=False, can_run_dp_draft_cuda_graph=True, dp_spec_prefill_coordination_applied=False,
    )
    proposer = SimpleNamespace(_dp_moe_sync=True, gamma=5)
    native = Mock()

    def prepare():
        b = SimpleNamespace(
            batch_size=1, forward_mode=SimpleNamespace(is_target_verify=lambda: True), input_ids=torch.arange(width),
            is_extend_in_batch=False, dp_spec_prefill_coordination_applied=False, can_run_decode_cuda_graph=False,
            tbo_split_seq_index=None, spec_info=SimpleNamespace(num_tokens_per_req=width),
            global_num_token_non_padded_cpu=width, global_num_token_non_padded=torch.tensor(width, dtype=torch.int32),
        )
        if width == 5:
            serving_decode.draft_count(native, proposer, b)
            assert b.num_token_non_padded is b.global_num_token_non_padded
            serving_decode.draft_sync(native, proposer, b, batch)
        else:
            serving_decode.target_sync(native, b, batch, "cpu")
            assert b.can_run_dp_draft_cuda_graph
        serving_decode.prepare_sync(native, b, object())
        return b

    first, second = prepare(), prepare()
    native.assert_not_called()
    assert second.global_num_tokens_gpu is first.global_num_tokens_gpu
    assert second.global_num_tokens_gpu.data_ptr() != second.global_num_tokens_for_logprob_gpu.data_ptr()
    assert second.original_global_num_tokens_cpu == counts
    assert second.global_num_tokens_gpu.tolist() == second.global_num_tokens_for_logprob_gpu.tolist() == [
        n * width for n in counts
    ]
    assert second.global_num_tokens_padded_cpu == second.global_num_tokens_cpu
    assert second._original_num_tokens == second.global_dp_buffer_len == width and second._original_batch_size == 1
    meta.set_dp_buffer_len_from_batch.assert_called_with(second)
    meta.set_is_extend_in_batch.assert_called_with(False)

    padding.get_dp_padding_mode.return_value = "max"
    assert not serving_decode._verify_counts(second, batch, width)
    serving_decode.prepare_sync(native, second, group)
    native.assert_called_once_with(second, group)
    padding.get_dp_padding_mode.return_value = "sum"
    batch.global_num_tokens_for_logprob.reverse()
    assert not serving_decode._verify_counts(second, batch, width)
    counts.reverse()
    assert not serving_decode._verify_counts(second, batch, width)


def test_verify_window_uses_the_translator_for_all_six_reserved_slots(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.dspark_components.dspark_planner",
                        SimpleNamespace(VerifyWindow=SimpleNamespace))
    monkeypatch.setattr(serving_decode, "_policy", lambda: "candidate")
    launch = Mock()
    monkeypatch.setattr(serving_decode, "_verify_slots", {(1,): launch})
    batch = SimpleNamespace(seq_lens=torch.tensor([253]), req_pool_indices=torch.tensor([2]))
    runner, native = Mock(), Mock()
    table = runner.req_to_token_pool.req_to_token = torch.empty((4, 512), dtype=torch.int32)
    args = dict(batch=batch, bs=1, device="cpu", verify_num_draft_tokens=6, block_pos_offsets=torch.arange(6),
                model_runner=runner, seq_lens_cpu=batch.seq_lens)
    window = serving_decode.alloc_verify_window(native, **args)
    assert launch.call_args.args[2] is table
    assert window.positions_2d.shape == window.verify_cache_loc_2d.shape == (1, 6)
    assert window.verify_cache_loc_2d.data_ptr() == window.verify_cache_loc.data_ptr()
    runner.kv_index_translator.plan.assert_called_once_with(
        req_pool_indices=batch.req_pool_indices, seq_lens=batch.seq_lens, seq_lens_cpu=batch.seq_lens,
        write_virtual=window.verify_cache_loc, read_extent=6,
    )
    assert window.kv_loc_plan is runner.kv_index_translator.plan.return_value
    args["bs"] = 2
    assert serving_decode.alloc_verify_window(native, **args) is native.return_value
    native.assert_called_once_with(**args)
    launch.assert_called_once()


@pytest.mark.parametrize("rows", [1, 6])
@pytest.mark.parametrize("length,cols,width,blocks", [
    (1024, 4, 64, 1),
    (8193, 33, 128, 1),
    (262144, 1024, 2048, 1),
    (262145, 1025, 2112, 2),
])
def test_target_page_buffers_cover_full_and_partial_kv_pages(monkeypatch, rows, length, cols, width, blocks):
    module = SimpleNamespace(DSV4AttnMetadata=SimpleNamespace,
                             DSV4Metadata=lambda core, _, **kw: SimpleNamespace(core_attn_metadata=core, **kw))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.deepseek_v4_backend", module)
    launch = Mock()
    monkeypatch.setattr(serving_decode, "_verify_meta_kernel", {(rows, blocks): launch})
    backend = SimpleNamespace(req_to_token=torch.empty((1, length), dtype=torch.int32), present_ratios=(1, 2),
                              low_ratios=(1, 2), token_to_kv_pool=Mock(full_to_swa_index_mapping=torch.empty(128)))
    pages = serving_decode._TargetPages(backend, rows)
    metadata = pages.prepare(backend, Mock(forward_metadata_ready=False))
    assert metadata.c1_indexer_metadata.page_table.shape == (rows, 4 * cols)
    assert metadata.c2_indexer_metadata.page_table.shape == (rows, 2 * cols)
    assert pages.buffers[-1].shape == (rows, width)
    assert launch.call_args.kwargs["W128"] == width
    block = launch.call_args.kwargs["BLOCK"]
    assert (blocks - 1) * block < cols <= blocks * block


@pytest.mark.parametrize("changed", [None, "seq_lens", "req_pool_indices", "out_cache_loc"])
def test_dspark_page_plan_reused_once_only_for_identical_inputs(monkeypatch, changed):
    launch = Mock()
    monkeypatch.setattr(serving_decode, "_verify_meta_kernel", {(6, 1): launch})
    pages = serving_decode._TargetPages.__new__(serving_decode._TargetPages)
    pages.planned, pages.buffers = None, (torch.empty((6, 64)),)
    pages.metadata = SimpleNamespace(core_attn_metadata=SimpleNamespace(page_table=torch.empty((6, 5))))
    backend = SimpleNamespace(req_to_token=torch.empty((2, 1280)), forward_metadata=None,
                              token_to_kv_pool=SimpleNamespace(full_to_swa_index_mapping=torch.empty(2048)))
    batch = SimpleNamespace(seq_lens=torch.tensor([250]), req_pool_indices=torch.tensor([1]),
                            out_cache_loc=torch.arange(6), forward_metadata_ready=False)
    backend.forward_metadata = pages.prepare(backend, batch)
    batch.forward_metadata_ready = True
    if changed:
        setattr(batch, changed, getattr(batch, changed).clone())
    assert pages.prepare(backend, batch) is pages.metadata
    assert launch.call_count == (2 if changed else 1)
    pages.prepare(backend, batch)
    assert launch.call_count == (3 if changed else 2)
