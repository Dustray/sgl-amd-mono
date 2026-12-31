# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from sgl_amd_mono.deepseek_v41.gfx936 import serving_head as head


@pytest.fixture
def request_parts(monkeypatch):
    null = object()
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_batch_info",
                        NS(CaptureHiddenMode=NS(NULL=null, FULL=object())))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.sampler", NS(SYNC_TOKEN_IDS_ACROSS_TP=False))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.logits_processor",
                        NS(should_apply_lm_head_quant_method=lambda *_: False, LogitsProcessorOutput=NS))
    sampling = NS(is_all_greedy=True, grammars=None, grammar_mask=None, has_custom_logit_processor=False,
                  logit_bias=None, acc_additive_penalties=None, acc_scaling_penalties=None,
                  penalizer_orchestrator=NS(is_required=False), return_sampling_masks=[False],
                  return_sampling_support_logprobs=[False])
    batch = NS(sampling_info=sampling, return_logprob=False, is_prefill_only=False,
               return_hidden_states_before_norm=False, capture_hidden_mode=null, mm_input_embeds=None,
               multi_item_delimiter_indices=None, token_indices_to_pool=None)
    weight = NS(is_cuda=True, is_contiguous=lambda: True, dtype=torch.bfloat16, ndim=2,
                shape=(129280, 5120))
    processor = NS(vocab_size=129280, use_fp32_lm_head=False, logit_scale=None, final_logit_softcapping=None,
                   return_full_logits=False, do_tensor_parallel_all_gather=False,
                   do_tensor_parallel_all_gather_dp_attn=False, target_lm_head_vp=None, draft_lm_head_vp=None)
    return NS(lm_head=NS(weight=weight, quant_method=None), logits_processor=processor), batch, NS(sampling_observer=None)


def test_greedy_head_keeps_native_sampling_transforms(request_parts):
    model, batch, runner = request_parts
    parallel = NS(tp_size=8)
    assert head._ineligible(model, batch, runner, parallel) is None
    cases = (
        (batch, "return_logprob", True),
        (batch, "capture_hidden_mode", object()),
        (batch.sampling_info, "is_all_greedy", False),
        (batch.sampling_info, "logit_bias", object()),
        (batch.sampling_info, "grammars", [object()]),
        (batch.sampling_info, "return_sampling_masks", [True]),
        (batch.sampling_info.penalizer_orchestrator, "is_required", True),
        (model.logits_processor, "do_tensor_parallel_all_gather", True),
        (runner, "sampling_observer", NS(is_active=lambda _: True)),
    )
    for obj, attr, value in cases:
        prior = getattr(obj, attr)
        setattr(obj, attr, value)
        assert head._ineligible(model, batch, runner, parallel), attr
        setattr(obj, attr, prior)


def test_full_logits_eligibility_is_limited_to_plain_sampled_verify(request_parts):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    model, batch, runner = request_parts
    parallel = NS(tp_size=8)
    batch.sampling_info.is_all_greedy = False
    batch.capture_hidden_mode = CaptureHiddenMode.FULL
    marker = head._verifying.set(True)
    try:
        assert head._ineligible(model, batch, runner, parallel, 6) == "sampling_mode"
        assert head._ineligible(model, batch, runner, parallel, 6, sampled=True) is None
        batch.return_logprob = True
        assert head._ineligible(model, batch, runner, parallel, 6, sampled=True) == "output_capture"
    finally:
        head._verifying.reset(marker)


def test_logits_and_sampling_hooks_are_scoped_to_deferred_result(request_parts):
    model, batch, _ = request_parts
    native = Mock()
    hidden = torch.empty((1, 5120), dtype=torch.bfloat16)
    deferred = []
    marker = head._deferred.set((model.logits_processor, batch, deferred))
    try:
        other_batch = object()
        assert head.logits_forward(native, model.logits_processor, None, hidden, model.lm_head,
                                  other_batch) is native.return_value
        output = head.logits_forward(native, model.logits_processor, None, hidden, model.lm_head, batch)
        assert output.next_token_logits is None
        assert len(deferred) == 1 and deferred[0] is hidden
        output._mono_greedy_token = torch.tensor([17])
        sampler = Mock()
        assert head.sample(sampler, None, output) is output._mono_greedy_token
        sampler.assert_not_called()
        assert head.sample(sampler, None, NS()) is sampler.return_value
    finally:
        head._deferred.reset(marker)


@pytest.mark.parametrize("tokens, sampled, multi", [
    (1, False, False), (6, False, False), (6, True, False), (1, False, True), (6, False, True),
])
def test_forward_restores_logits_before_dp_row_trimming(monkeypatch, request_parts, tokens, sampled, multi):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving, serving_draft
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    model, batch, runner = request_parts
    batch.global_num_tokens_cpu = [tokens] + [0] * 7
    if multi:
        batch.global_num_tokens_cpu[3] = tokens
        model.model = NS(_mono_full_k2=NS(routed_expert_tp8=True))
    if sampled:
        batch.sampling_info.is_all_greedy = False
        model.lm_head.weight = torch.empty((129280, 5120), device="meta", dtype=torch.bfloat16)
        monkeypatch.setattr(head, "_ineligible", lambda *a: None)
        full = torch.arange(tokens * 16).reshape(tokens, 16).bfloat16()
        monkeypatch.setattr(head, "sharded_logits", Mock(return_value=full))
    if tokens == 6:
        batch.capture_hidden_mode = CaptureHiddenMode.FULL
    parallel = NS(tp_rank=0, tp_size=8, tp_group=NS(cpu_group=object()))
    monkeypatch.setattr(head.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(head.dist, "broadcast", Mock())
    monkeypatch.setattr(head.dist, "all_reduce", Mock())
    hidden = torch.empty((tokens, 5120), dtype=torch.bfloat16)
    aux = torch.empty((6, 15360), dtype=torch.bfloat16) if tokens == 6 else None
    score, token = torch.full((tokens, 1), 5.), torch.arange(tokens)
    tail = model._mono_head_graph = NS(graphs={}, weight=object(), run=Mock(return_value=(token, score)))

    def original(model, input_ids, positions, batch):
        return head.logits_forward(Mock(), model.logits_processor, input_ids, hidden, model.lm_head, batch, aux)

    marker = serving._step.set(("candidate", "target_verify" if tokens == 6 else "decode", None))
    verifying = head._verifying.set(tokens == 6)
    ctx = head._worker.set((runner, False))
    k3 = Mock(sampled=sampled, eligible=Mock(return_value=True)) if tokens == 6 and (multi or sampled) else None
    draft = serving_draft._k3_step.set(k3)
    try:
        out = head.forward(original, model, None, None, batch, parallel)
        if multi:
            head.dist.broadcast.assert_not_called()
            assert head.dist.all_reduce.call_args.kwargs["op"] == torch.distributed.ReduceOp.MIN
        if sampled:
            tail.run.assert_not_called()
            k3.run.assert_not_called()
            head.sharded_logits.assert_called_once()
            assert torch.equal(out.next_token_logits, full.float())
            assert out.next_token_logits.dtype == torch.float32 and out.hidden_states is aux
            assert not hasattr(out, "_mono_greedy_token")
            return
        tail.run.assert_called_once_with(hidden, None if multi else 0)
        if k3 is not None:
            k3.project.assert_called_once_with(aux)
            k3.run.assert_called_once_with(tail.weight, token, None, None, k3.project.return_value, None)
        if tokens == 1:
            assert out.next_token_logits is score
            assert out._mono_greedy_token is token
        else:
            assert torch.equal(out.next_token_logits, token[:, None])
            assert out.hidden_states is aux
            assert not hasattr(out, "_mono_greedy_token")
    finally:
        serving_draft._k3_step.reset(draft)
        head._worker.reset(ctx)
        head._verifying.reset(verifying)
        serving._step.reset(marker)


@pytest.mark.parametrize("rank", [2, 7])
def test_sharded_logits_restores_vocabulary_order_only_on_owner(monkeypatch, rank):
    tp = NS(cpu_group=object(), device_group=object(), rank_in_group=rank, world_size=8)
    hidden = torch.arange(20).view(5, 4).bfloat16()
    weight = (torch.arange(32 * 4).view(32, 4) % 5).bfloat16()
    expected = hidden @ weight.T

    def broadcast(x, src, group):
        assert src == 2 and group is tp.device_group
        x.copy_(hidden)

    def gather(out, shard, group):
        chunks = expected.chunk(8, dim=1)
        assert torch.equal(shard, chunks[rank])
        out.copy_(torch.cat(chunks))

    monkeypatch.setattr(head.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(head.dist, "broadcast", broadcast)
    monkeypatch.setattr(head.dist, "all_gather_into_tensor", gather)
    logits = head.sharded_logits(hidden if rank == 2 else None, weight, tp, 2, 5)
    assert torch.equal(logits, expected) if rank == 2 else logits is None


@pytest.mark.parametrize("enabled", [0, 1, 2])
def test_multi_head_idle_peer_follows_active_ranks_after_padding(monkeypatch, request_parts, enabled):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving, serving_draft

    model, batch, _ = request_parts
    model.model = NS(_mono_full_k2=NS(routed_expert_tp8=True))
    tail = model._mono_head_graph = Mock()
    batch.global_num_tokens_cpu = [6] * 8
    parallel = NS(tp_rank=0, tp_group=NS(cpu_group=object()))
    k3, native = Mock(sampled=False), Mock()

    def agree(flag, *, op, group):
        assert flag.item() == 2 and op == torch.distributed.ReduceOp.MIN and group is parallel.tp_group.cpu_group
        flag.fill_(enabled)

    monkeypatch.setattr(head.dist, "all_reduce", agree)
    monkeypatch.setattr(serving, "_dp_counts", Mock(get=lambda: (0,) + (1,) * 7))
    monkeypatch.setattr(serving, "_step", Mock(get=lambda: ("candidate", "idle_verify", None)))
    monkeypatch.setattr(serving_draft, "_k3_step", Mock(get=lambda: k3))
    assert head.forward(native, model, None, None, batch, parallel) is native.return_value
    k3.project.assert_not_called()
    if enabled:
        tail.run.assert_called_once_with(None, None)
    else:
        tail.run.assert_not_called()
    assert k3.run.call_count == int(enabled == 2)
    if enabled == 2:
        k3.run.assert_called_once_with(tail.weight, None, None, None, None, None)


@pytest.mark.parametrize("rows", [1, 6])
def test_multi_head_reduces_all_slots_and_returns_only_local_top1(monkeypatch, rows):
    from sgl_amd_mono.deepseek_v41.gfx936 import greedy_head

    group = object()
    ops = Mock()
    monkeypatch.setattr(greedy_head, "ops", lambda: ops)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g: 8)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda g: 3)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", Mock())
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())
    keys = torch.arange(rows * 8)
    ops.project_top1_key.return_value = keys
    hidden = torch.zeros(rows, 5120, dtype=torch.bfloat16)
    result = greedy_head.sharded_top1(hidden, object(), 3, source=None, group=group, return_score=True)
    assert ops.project_top1_key.call_args.args[0].shape == (8 * rows, 5120)
    torch.distributed.all_reduce.assert_called_once_with(keys, op=torch.distributed.ReduceOp.MAX, group=group)
    assert torch.equal(ops.top1_from_key.call_args.args[0], keys[3 * rows:4 * rows])
    assert result is ops.top1_from_key.return_value


def test_eager_head_does_not_capture_graph(monkeypatch):
    monkeypatch.setenv(head.GRAPH_ENV, "0")
    project = Mock(return_value=(torch.arange(6), torch.zeros(6, 1)))
    monkeypatch.setattr(head, "sharded_top1", project)
    monkeypatch.setattr(head, "pack_weight", lambda weight: weight)
    tail = head.HeadGraph(NS(world_size=8, device_group=object()), torch.empty(128, 64), 0, 6)
    for _ in range(2):
        assert tail.run(torch.empty(6, 64), 0) is project.return_value
    assert project.call_count == 2
    assert not tail.graphs
