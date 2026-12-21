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
                        NS(CaptureHiddenMode=NS(NULL=null)))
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


def test_forward_restores_compact_logits_before_dp_row_trimming(monkeypatch, request_parts):
    model, batch, runner = request_parts
    batch.global_num_tokens_cpu = [1] + [0] * 7
    parallel = NS(tp_rank=0, tp_size=8, tp_group=NS(cpu_group=object()))
    monkeypatch.setattr(head.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(head.dist, "broadcast", Mock())
    monkeypatch.setattr(head.dist, "all_reduce", Mock())
    hidden, score, token = torch.empty((1, 5120), dtype=torch.bfloat16), torch.tensor([[5.0]]), torch.tensor([19])
    tail = model._mono_head_graph = NS(graphs={}, run=Mock(return_value=(token, score)))

    def original(model, input_ids, positions, batch):
        return head.logits_forward(Mock(), model.logits_processor, input_ids, hidden, model.lm_head, batch)

    ctx = head._worker.set((runner, False))
    try:
        out = head.forward(original, model, None, None, batch, parallel)
        tail.run.assert_called_once_with(hidden, 0)
        assert out.next_token_logits is score
        assert out._mono_greedy_token is token
    finally:
        head._worker.reset(ctx)
