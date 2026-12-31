# SPDX-License-Identifier: Apache-2.0
"""Vocabulary-parallel heads for DP decode and DSpark verify."""

import os
from contextvars import ContextVar
from weakref import WeakSet

import torch
import torch.distributed as dist

from . import GRAPH_ENV
from .greedy_head import pack_weight, sharded_top1


HEAD_ENV = "SGLANG_AMD_DSV41_GREEDY_HEAD"
_verifying = ContextVar("dsv41_gfx936_greedy_verify", default=False)
_worker = ContextVar("dsv41_gfx936_head_worker", default=None)
_deferred = ContextVar("dsv41_gfx936_deferred_head", default=None)
_tails = WeakSet()


class HeadGraph:
    def __init__(self, group, weight, rank, tokens):
        self.group = group
        self.hidden = weight.new_zeros((tokens, weight.shape[1]))
        self.capture = os.environ.get(GRAPH_ENV) == "1"
        rows = weight.shape[0] // group.world_size
        self.first_id = rows * rank
        self.weight = pack_weight(weight.narrow(0, self.first_id, rows))
        self.graphs = {}
        _tails.add(self)

    def run(self, hidden, source):
        if hidden is not None:
            self.hidden.copy_(hidden)
        if source not in self.graphs:
            # Initialize RCCL and load the HIP extension before capture.
            args = self.hidden, self.weight, self.first_id
            kwargs = dict(source=source, group=self.group.device_group, return_score=True)
            eager = sharded_top1(*args, **kwargs)
            if not self.capture:
                return eager
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                token, score = sharded_top1(*args, **kwargs)
            self.graphs[source] = graph, token, score
            return eager
        graph, token, score = self.graphs[source]
        graph.replay()
        # The overlap scheduler can retain the previous token after replay.
        return (token.clone(), score.clone()) if hidden is not None else None

    def reset(self):
        if self.graphs:
            torch.cuda.synchronize(self.hidden.device)
            for graph, _, _ in self.graphs.values():
                graph.reset()
            self.graphs.clear()


def destroy_group(original, self):
    for tail in list(_tails):
        if tail.group is self:
            tail.reset()
    return original(self)


def worker_forward(original, self, batch, *args, **kwargs):
    token = _worker.set((self.model_runner, batch is not None and batch.beam_tail is not None))
    try:
        return original(self, batch, *args, **kwargs)
    finally:
        _worker.reset(token)


def verify_forward(original, self, *args, **kwargs):
    from sglang.srt.speculative.dspark_components.dspark_verify import SpecTpSyncSite

    enabled = (self._target_is_dsv41 and self.gamma == 5 and self.verify_num_draft_tokens == 6
               and not self._block_verification and self.verify_epilogue is None
               and not self._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_GREEDY))
    token = _verifying.set(enabled)
    try:
        return original(self, *args, **kwargs)
    finally:
        _verifying.reset(token)


def sharded_logits(hidden, weight, group, owner, tokens):
    """Keep the native BF16 GEMM and return the whole vocabulary to the sampler."""
    local = group.rank_in_group == owner
    source = dist.get_global_rank(group.cpu_group, owner)
    if not local:
        hidden = weight.new_empty((tokens, weight.shape[1]))
    dist.broadcast(hidden, src=source, group=group.device_group)
    width = weight.shape[0] // group.world_size
    shard = weight.narrow(0, group.rank_in_group * width, width)
    logits = torch.mm(hidden, shard.t())
    gathered = logits.new_empty((group.world_size, tokens, width))
    dist.all_gather_into_tensor(gathered.view(-1, width), logits, group=group.device_group)
    if local:
        return gathered.transpose(0, 1).reshape(tokens, -1)


def _ineligible(model, batch, runner, parallel, tokens=1, sampled=False):
    from sglang.srt.environ import envs
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.layers.sampler import SYNC_TOKEN_IDS_ACROSS_TP
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    sampling = batch.sampling_info
    observer = runner.sampling_observer
    if tokens == 6 and not _verifying.get():
        return "verify_mode"
    allowed = (CaptureHiddenMode.FULL,) if tokens == 6 else (None, CaptureHiddenMode.NULL)
    if (SYNC_TOKEN_IDS_ACROSS_TP or sampling is None
            or (not sampling.is_all_greedy and not (sampled and tokens == 6))):
        return "sampling_mode"
    if (batch.return_logprob or batch.is_prefill_only or batch.return_hidden_states_before_norm
            or batch.capture_hidden_mode not in allowed
            or batch.multi_item_delimiter_indices or batch.token_indices_to_pool
            or (observer is not None and observer.is_active(sampling))
            or any(sampling.return_sampling_masks or ()) or any(sampling.return_sampling_support_logprobs or ())):
        return "output_capture"
    if batch.mm_input_embeds is not None:
        return "multimodal"
    if (envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get() or envs.SGLANG_SANITIZE_NAN_LOGITS.get()
            or sampling.grammars or sampling.grammar_mask is not None
            or sampling.has_custom_logit_processor or sampling.logit_bias is not None
            or sampling.acc_additive_penalties is not None or sampling.acc_scaling_penalties is not None
            or (sampling.penalizer_orchestrator and sampling.penalizer_orchestrator.is_required)):
        return "logit_transforms"
    head = model.lm_head
    processor = model.logits_processor
    w = getattr(head, "weight", None)
    if (w is None or not w.is_cuda or not w.is_contiguous() or w.dtype != torch.bfloat16
            or w.ndim != 2 or w.shape[1] != 5120 or processor.vocab_size > w.shape[0]
            or processor.vocab_size % (parallel.tp_size * 16)
            or hasattr(head, "apply_lora") or should_apply_lm_head_quant_method(head, head.quant_method)):
        return "weight"
    if (processor.use_fp32_lm_head or processor.logit_scale not in (None, 1.0)
            or processor.final_logit_softcapping or processor.return_full_logits
            or processor.do_tensor_parallel_all_gather or processor.do_tensor_parallel_all_gather_dp_attn
            or processor.target_lm_head_vp is not None or processor.draft_lm_head_vp is not None):
        return "projection_mode"
    return None


def forward(original, model, input_ids, positions, batch, parallel, *args, **kwargs):
    from .serving import _count, _decode_rows, _step
    from .serving_draft import _k3_step

    worker = _worker.get()
    rows = _decode_rows(batch)
    step = _step.get()
    tokens = 6 if step and step[1] in ("target_verify", "idle_verify") else 1
    if not rows or len(rows) != 8 or tokens not in rows or any(n not in (0, tokens) for n in rows):
        _count("head.fallback.batch")
        return original(model, input_ids, positions, batch, *args, **kwargs)

    group = parallel.tp_group
    multi = rows.count(tokens) > 1
    if multi and not getattr(getattr(model.model, "_mono_full_k2", None), "routed_expert_tp8", False):
        _count("head.fallback.batch")
        return original(model, input_ids, positions, batch, *args, **kwargs)
    owner = -1 if multi else rows.index(tokens)
    source = None if multi else dist.get_global_rank(group.cpu_group, owner)
    local = bool(rows[parallel.tp_rank])
    k3 = _k3_step.get() if tokens == 6 else None
    sampled = k3 is not None and k3.sampled
    reason = None
    if local:
        if worker is None:
            reason = "worker"
        else:
            runner, beam = worker
            reason = "beam" if beam else _ineligible(model, batch, runner, parallel, tokens, sampled)
    use_k3 = local and reason is None and k3 is not None and not sampled and k3.eligible(model)
    enabled = torch.tensor(2 if use_k3 or not local else int(reason is None), dtype=torch.uint8, device="cpu")
    if multi:
        # Idle ranks participate in the projection, but have no sampling restrictions.
        dist.all_reduce(enabled, op=dist.ReduceOp.MIN, group=group.cpu_group)
    else:
        dist.broadcast(enabled, src=source, group=group.cpu_group)
    if not enabled.item():
        if local:
            _count(f"head.fallback.{reason or 'peer'}")
        return original(model, input_ids, positions, batch, *args, **kwargs)

    tail = getattr(model, "_mono_head_graph", None)
    first = not sampled and tail is None
    if first:
        weight = model.lm_head.weight[:model.logits_processor.vocab_size]
        tail = model._mono_head_graph = HeadGraph(group, weight, parallel.tp_rank, tokens)
    saved = []
    ctx = _deferred.set((model.logits_processor, batch, saved) if local else None)
    try:
        result = original(model, input_ids, positions, batch, *args, **kwargs)
    finally:
        _deferred.reset(ctx)
    if sampled:
        weight = model.lm_head.weight[:model.logits_processor.vocab_size]
        logits = sharded_logits(saved[0] if local else None, weight, group, owner, tokens)
        if local:
            result.next_token_logits = logits.float()
            _count("head.tp8.target_verify")
        return result
    if first:
        # Check the native head boundary before any rank enters the new collective.
        ready = torch.tensor(not local or len(saved) == 1, device="cpu")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group.cpu_group)
        if not ready.item():
            raise RuntimeError("Native logits processor did not supply the gfx936 greedy head input")
    projected = k3.project(result.hidden_states) if enabled.item() == 2 and local else None
    top1 = tail.run(saved[0] if local else None, source)
    if enabled.item() == 2:
        k3.run(tail.weight, top1[0] if local else None, input_ids, positions, projected, step[2])
    if local:
        token, score = top1
        # DP trims the first dimension before sampling or DSpark verification.
        if tokens == 6:
            result.next_token_logits = token.view(6, 1)
        else:
            result.next_token_logits = score
            result._mono_greedy_token = token
        mode = "graph" if os.environ.get(GRAPH_ENV) == "1" else "eager"
        phase = "target_verify" if tokens == 6 else "decode"
        _count(f"head.{mode}.{phase}")
    return result


def logits_forward(original, self, input_ids, hidden_states, lm_head, logits_metadata,
                   aux_hidden_states=None, hidden_states_before_norm=None):
    deferred = _deferred.get()
    if deferred is not None and deferred[0] is self and deferred[1] is logits_metadata:
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        verify = _verifying.get()
        if (hidden_states.shape != (6 if verify else 1, 5120) or hidden_states.dtype != torch.bfloat16
                or (verify and (aux_hidden_states is None or aux_hidden_states.shape != (6, 15360)))
                or (not verify and aux_hidden_states is not None)):
            raise RuntimeError("Unexpected hidden state for gfx936 greedy head")
        deferred[2].append(hidden_states)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=aux_hidden_states)
    return original(self, input_ids, hidden_states, lm_head, logits_metadata,
                    aux_hidden_states, hidden_states_before_norm)


def sample(original, self, logits_output, *args, **kwargs):
    token = getattr(logits_output, "_mono_greedy_token", None)
    return token if token is not None else original(self, logits_output, *args, **kwargs)
