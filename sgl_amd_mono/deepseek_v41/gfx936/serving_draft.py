# SPDX-License-Identifier: Apache-2.0
"""DSpark draft stages for the V4.1 TP8/DP8/EP8 recipe."""

import os
from contextvars import ContextVar
from functools import partial
from weakref import ref

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .serving import _compare, _count, _decode_policy, _decode_rows, _policy
from .rank_cache import ROUTED_ENV
from .serving_full_k1 import _projection
from .serving_full_k2 import Exchange, _cache_inputs, _expert_weights, _pack_shared_shard


_step = ContextVar("dsv41_gfx936_draft", default=None)
K3_ENV = "SGLANG_AMD_DSV41_K3"


@triton.jit
def _router_activation_table(OUT):
    # The gate rounds to BF16. Evaluate all bit patterns once with the
    # same libdevice operations as SGLang's sqrtsoftplus_log1p router.
    bits = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = (bits << 16).to(tl.float32, bitcast=True)
    v = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    tl.store(OUT + bits, libdevice.sqrt(v))


class Draft(Exchange):
    def __init__(self, model, parallel):
        super().__init__(model.stages[0].self_attn.wq_a.weight.device, parallel)
        self.idle = torch.empty((0, 5120), dtype=torch.bfloat16, device=self.device)
        self.activation = torch.empty(65536, dtype=torch.float32, device=self.device)
        _router_activation_table[(256,)](self.activation)
        self.attention = {}
        self.experts = {}
        for stage in model.stages:
            a, mlp = stage.self_attn, stage.mlp
            router = mlp.topk.topk_config
            if ((a.attn_tp_size, a.n_local_heads, a.n_local_groups, a.o_lora_rank, a.compress_ratio)
                    != (1, 64, 8, 1024, 0) or a.fuse_wqa_wkv or mlp.is_hash or mlp.top_k != 3
                    or router.scoring_func != "sqrtsoftplus" or not router.renormalize or router.use_grouped_topk
                    or router.correction_bias is not mlp.gate.e_score_correction_bias
                    or router.apply_routed_scaling_factor_on_output
                    or mlp.num_fused_shared_experts or mlp.experts.should_fuse_routed_scaling_factor_in_topk
                    or mlp.config.swiglu_limit != 10 or mlp.shared_experts.swiglu_limit != 10):
                raise ValueError(f"Unsupported gfx936 DSpark geometry in stage {stage.stage_id}")
            self.attention[a.layer_id] = (
                *_projection(a.wq_a, 1280, 5120), *_projection(a.wkv, 512, 5120),
                *_projection(a.wq_b, 32768, 1280), a.q_norm.weight, a.kv_norm.weight,
                torch.view_as_real(a.freqs_cis).flatten(-2), a.attn_sink,
                a.wo_a.weight.view(8, 1024, 4096), *_projection(a.wo_b, 5120, 8192),
            )
            self.experts[stage.stage_id] = _expert_weights(mlp)
        self.commit_weights = tuple(t for w in self.attention.values() for t in (w[2], w[3], w[7], w[8]))
        self.k3 = self.pending = self.projection_stream = None
        if os.environ.get(K3_ENV) == "1":
            attention, experts, local_experts, mixes, params, iters = [], [], [], [], [], []
            for stage in model.stages:
                a, mlp = stage.self_attn, stage.mlp
                first, last = stage.attn_hc, stage.ffn_hc
                attention.extend(self.attention[a.layer_id])
                # The initial proposal and multi-source K3 use the same local shared expert.
                weights = self.experts[stage.stage_id]
                local_experts.extend((mlp.gate.weight, mlp.gate.e_score_correction_bias, *weights))
                experts.extend((
                    mlp.gate.weight, mlp.gate.e_score_correction_bias, *weights[:4],
                    *_pack_shared_shard(weights[4], weights[5], self.rank, 2),
                    *_pack_shared_shard(weights[6], weights[7], self.rank, 1),
                ))
                mixes.extend((first.fn, first.scale, first.base, last.norm.weight,
                              last.fn, last.scale, last.base, first.norm.weight))
                params.extend((a.softmax_scale, mlp.routed_scaling_factor, first.cfg.rms_eps, first.cfg.eps,
                               last.norm.variance_epsilon, last.cfg.rms_eps, last.cfg.eps,
                               first.norm.variance_epsilon))
                iters.extend((first.cfg.sinkhorn_iters, last.cfg.sinkhorn_iters))
            params.extend((model.stages[0].main_norm.variance_epsilon, model.stages[-1].norm.variance_epsilon))
            self.k3 = attention, experts, mixes, params, iters
            self.k3_local = attention, local_experts, mixes, params, iters

    def _mix(self, hc, residual, branch, norm):
        cfg = hc.cfg
        return self.op.draft_mix(
            residual, branch, hc.fn, hc.scale, hc.base, cfg.rms_eps, cfg.eps, cfg.sinkhorn_iters,
            self.scratch, norm.weight if norm is not None else None, norm.variance_epsilon if norm is not None else 0.,
        )

    def run(self, model, input_ids, positions, batch, source):
        from sglang.srt.models.deepseek_v4_dspark import LogitsProcessorOutput, get_global_expert_distribution_recorder

        with get_global_expert_distribution_recorder().disable_this_region():
            step = _k3_step.get()
            if step is not None and step.sampled:
                x = self.run_tp8(model, input_ids, positions, batch, source)
                return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)
            if self.rank != source and (source >= 0 or not _decode_rows(batch)[self.rank]):
                # Idle ranks must still join all three routed exchanges.
                for stage in model.stages:
                    stage._run_ffn(self.idle, batch)
                return LogitsProcessorOutput(next_token_logits=None, hidden_states=self.idle)
            h = model.forward_embed(input_ids)
            x = model.stages[0].attn_hc.norm(h[:, 0])
            for i, stage in enumerate(model.stages):
                with stage.self_attn.maybe_use_decode_attn_tp(batch):
                    y = stage.self_attn(positions, x, batch)
                h, x = self._mix(stage.attn_hc, h, y, stage.ffn_hc.norm)
                y = stage._run_ffn(x, batch)
                norm = model.stages[i + 1].attn_hc.norm if i + 1 < len(model.stages) else None
                h, x = self._mix(stage.ffn_hc, h, y, norm)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)

    def run_tp8(self, model, input_ids, positions, batch, source):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        state, caches = [], []
        x = self.idle
        if self.rank == source:
            backend = get_attn_backend()
            pool = backend.token_to_kv_pool
            meta = backend.forward_metadata.core_attn_metadata
            h = model.forward_embed(input_ids)
            norm = model.stages[0].attn_hc.norm(h[:, 0])
            # All five draft queries attend to the same prefix and block.
            state = [h, norm, positions, backend.get_swa_out_cache_loc(batch),
                     meta.swa_page_indices[0], meta.swa_topk_lengths[:1]]
            caches = [pool.get_swa_raw_buffer(i) for i in self.attention]
            x = torch.empty_like(norm)
        self.op.draft_tp8(x, state, caches, *self.k3, self.activation, self.mailbox.addresses,
                          self.mailbox.bytes, self.scratch, self.rank, source, self.timeout)
        _count("draft.tp8")
        return x


def _supports_draft_tp8(worker):
    pool = worker.draft_model_runner.token_to_kv_pool
    return (worker._verify_planner.mode_value == "static" and pool.get_swa_key_page_size() == 256
            and pool.get_swa_key_bytes_per_token() == 584 and pool.sliding_window == 128
            and pool.request_window is None and pool.unified_kv_pool is None
            and not pool.is_bf16_attention_kv_cache and pool.full_to_swa_index_mapping is not None)


_k3_step = ContextVar("dsv41_gfx936_k3", default=None)


class K3Step:
    def __init__(self, worker, batch, runner, source, proposal, skip_idle, sampled=False):
        self.worker = worker
        self.batch = batch
        self.runner = runner
        self.source = source
        self.proposal = proposal
        self.skip_idle = skip_idle
        self.sampled = sampled
        # compute_base_logits switches the active TP group to the local DP rank.
        self.head_group = runner.parallel.tp_group if sampled else None
        self.window = None
        self.accept = None
        self.history = None

    def draft_head(self, hidden=None):
        import torch.distributed as dist
        from .serving_head import sharded_logits

        # Only the owner calls the native LM projection. Release the peers
        # without a GPU collective if the proposer skipped that projection.
        group, self.head_group = self.head_group, None
        ready = torch.tensor(hidden is not None, device="cpu")
        dist.broadcast(ready, src=dist.get_global_rank(group.cpu_group, self.source), group=group.cpu_group)
        if ready.item():
            _count("draft.head.tp8")
            return sharded_logits(hidden, self.worker.draft_model.lm_head.weight, group, self.source, 5)

    def eligible(self, target):
        from sglang.srt.speculative.dspark_components.dspark_draft import SpecTpSyncSite

        w = self.worker
        model = w.draft_model
        head = model.markov_head
        shard = getattr(head, "_tp_shard", None)
        sampling = self.batch.sampling_info
        if (self.window is None or self.batch.has_grammar
                or w._verify_epilogue is not None or w._need_mamba_verify_commit
                or sampling is None or not sampling.is_all_greedy or sampling.top_ks is None
                or sampling.temperatures is None or sampling.top_ks.shape != (1,)
                or sampling.temperatures.shape != (1, 1) or sampling.top_ks.dtype != torch.int32
                or sampling.temperatures.dtype != torch.float32
                or w._tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT_GREEDY)
                or shard is None or shard.tp_size != 1 or not head._is_dsv41 or not head._opt_markov_w2_bf16
                or not head._opt_markov_w2_tp_shard or head.markov_rank != 256 or head.vocab_size != 129280
                or model._use_fp32_lm_head or model.draft_lm_head_vp is not None
                or model.lm_head.weight is not target.lm_head.weight
                or model.embed_tokens.weight.dtype != torch.bfloat16 or model.embed_tokens.weight.shape[0] < 129280
                or model.stages[0].main_proj.weight.dtype != torch.bfloat16
                or model.stages[0].main_proj.weight.shape != (5120, 15360)
                or not _supports_draft_tp8(w)):
            return False
        self.history = target.model.engram_hasher.history
        return self.history is not None

    def project(self, hidden):
        # The auxiliary rows are already available before the top-1
        # collective. Retain DTK's BF16 accumulation order for committed KV.
        if self.runner.projection_stream is None:
            self.runner.projection_stream = torch.cuda.Stream(device=hidden.device)
        stream = self.runner.projection_stream
        stream.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(stream):
            hidden.record_stream(stream)
            return self.worker.draft_model.stages[0].main_proj(hidden)[0]

    def run(self, head_weight, top, ids, positions, projected, capture):
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult, DraftProposal
        from sglang.srt.speculative.dspark_components.dspark_verify import AcceptOuts

        w, runner = self.worker, self.runner
        model = w.draft_model
        head = model.markov_head
        state, outputs, caches = [], [], []
        x = runner.idle
        local = top is not None
        if local:
            stream = torch.cuda.current_stream(projected.device)
            stream.wait_stream(runner.projection_stream)
            projected.record_stream(stream)
            pool = w.draft_model_runner.token_to_kv_pool
            sampling = self.batch.sampling_info
            valid = getattr(pool, "swa_valid_from", None)
            executor = w._verify_executor
            loc = executor.kv_injector.ids_for(self.window.kv_loc_plan)
            state = [
                top.view(6, 1), ids.view(6), positions.view(6), loc.view(6), projected,
                model.stages[0].main_norm.weight, model.embed_tokens.weight[:129280],
                model.stages[-1].norm.weight, w.draft_model_runner.req_to_token_pool.req_to_token,
                pool.full_to_swa_index_mapping, self.batch.req_pool_indices, runner.idle if valid is None else valid,
                self.history, sampling.top_ks, sampling.temperatures,
            ]
            if executor._simulate_acc_len > 0:
                state.append(executor._simulated_correct_len(bs=1, dtype=torch.int32, device=top.device))
            caches = [pool.get_swa_raw_buffer(i) for i in runner.attention]
            x = runner.idle.new_empty((5, 5120))
            scalar = torch.empty((3, 1), device=top.device, dtype=torch.int32)
            correct, trim, count = scalar.unbind()
            bonus, lengths = top.new_empty((2, 1)).unbind()
            out = top.new_empty((1, 6))
            block, tokens = top.new_empty((2, 1, 5)).unbind()
            greedy = top.new_empty((1,), dtype=torch.bool)
            temperatures = top.new_empty((1,), dtype=torch.float32)
            outputs = [correct, bonus, trim, count, lengths, out, block, tokens, greedy, temperatures]
        layers = runner.k3_local if self.source < 0 else runner.k3
        runner.op.k3(x, state, outputs, caches, *layers, runner.activation, head_weight,
                     head.markov_w1.weight, head.markov_w2.weight, runner.mailbox.addresses, runner.mailbox.bytes,
                     runner.scratch, runner.rank, self.source, runner.timeout, w._mask_token_id,
                     capture.timeline("k3", -1, x) if capture is not None else None)
        runner.check_exchange()
        _count("K3.launch")
        if local:
            self.accept = AcceptOuts(*outputs[:6])
            draft = DraftBlockResult(draft_tokens=tokens, corrected_logits=None, greedy_mask=greedy,
                                     temperatures=temperatures)
            proposal = DraftProposal(draft_block_ids=block, draft_block=draft, draft_hidden=x.view(1, 5, 5120),
                                     confidence_tap=x)
            runner.pending = (ref(self.batch.reqs[0]), self.batch.forward_iter, proposal)


def decode(original, self, batch, *args, **kwargs):
    import torch.distributed as dist

    runner = getattr(self.draft_model, "_mono_draft", None)
    if runner is None or runner.k3 is None:
        return original(self, batch, *args, **kwargs)
    previous, runner.pending = runner.pending, None
    rows = batch.global_num_tokens
    if (not rows or len(rows) != 8 or 1 not in rows or any(n not in (0, 1) for n in rows)
            or batch.is_extend_in_batch or batch.dp_spec_prefill_coordination_applied or _policy() != "candidate"):
        return original(self, batch, *args, **kwargs)
    multi = rows.count(1) > 1
    if multi and os.environ.get(ROUTED_ENV) != "1":
        return original(self, batch, *args, **kwargs)
    source = -1 if multi else rows.index(1)
    local = bool(rows[runner.rank])
    reuse = (local and previous is not None and len(batch.reqs) == 1
             and batch.reqs[0] is previous[0]() and batch.forward_iter == previous[1] + 1
             and batch.sampling_info is not None and batch.sampling_info.is_all_greedy and not batch.has_grammar)
    # Native sampling needs the full logits. Only distribute the draft
    # layers, leaving the proposal, rejection sampling and KV commit intact.
    sampled = (runner.rank == source and len(batch.reqs) == 1 and batch.sampling_info is not None
               and not batch.sampling_info.is_all_greedy and _supports_draft_tp8(self))
    group = runner.parallel.tp_group.cpu_group
    if multi:
        # A newly admitted request needs the initial draft FFN on every rank.
        ready = torch.tensor(not local or reuse, dtype=torch.int32, device="cpu")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        skip = bool(ready.item())
    else:
        ready = torch.tensor([reuse, sampled], device="cpu")
        dist.broadcast(ready, src=dist.get_global_rank(group, source), group=group)
        skip, sampled = ready.tolist()
    proposal = previous[2] if skip and reuse else None
    step = K3Step(self, batch, runner, source, proposal, skip, sampled)
    token = _k3_step.set(step)
    try:
        return original(self, batch, *args, **kwargs)
    finally:
        _k3_step.reset(token)


def propose(original, self, **kwargs):
    step = _k3_step.get()
    if step is not None:
        step.window = kwargs["verify_window"]
        if step.proposal is not None:
            _count("K3.reuse")
            return step.proposal
    result = original(self, **kwargs)
    if step is not None and step.head_group is not None:
        step.draft_head()
    return result


def idle(original, self, batch):
    step = _k3_step.get()
    if step is None or not step.skip_idle:
        result = original(self, batch)
        if step is not None and step.head_group is not None:
            step.draft_head()
        return result


def project_draft_head(original, hidden, lm_head):
    step = _k3_step.get()
    if step is not None and step.head_group is not None and lm_head is step.worker.draft_model.lm_head:
        from sglang.srt.models.dspark import should_apply_lm_head_quant_method

        weight = getattr(lm_head, "weight", None)
        if (weight is not None and weight.dtype == hidden.dtype == torch.bfloat16
                and weight.shape == (129280, 5120) and hidden.shape == (5, 5120)
                and weight.is_contiguous() and hidden.is_contiguous()
                and not step.worker.draft_model._use_fp32_lm_head
                and step.worker.draft_model.draft_lm_head_vp is None
                and not should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)):
            return step.draft_head(hidden)
    return original(hidden, lm_head)


def commit_hidden(original, self, **kwargs):
    step = _k3_step.get()
    if step is None or step.accept is None or kwargs["commit_lens"] is not step.accept.commit_lens:
        return original(self, **kwargs)


def precompile(original, self):
    result = original(self)
    if (self.config.model_type == "deepseek_v41" and not self.is_lifecycle_only
            and self.block_size == self.gamma == 5 and self.sample_from_anchor
            and self.num_stages == 3 and self.hc_pre_from_prev_sublayer):
        from sglang.srt.runtime_context import get_parallel

        self._mono_draft = Draft(self, get_parallel())
    return result


def commit_kv(original, self, *, main_x, swa_loc, positions, pool):
    runner = getattr(self, "_mono_draft", None)
    if (_decode_policy.get() != "candidate" or runner is None or main_x.shape != (6, 5120)
            or main_x.dtype != torch.bfloat16 or swa_loc.shape != (6,) or swa_loc.dtype != torch.int32
            or positions.shape != (6,) or positions.dtype != torch.long
            or not (main_x.is_contiguous() and swa_loc.is_contiguous() and positions.is_contiguous())
            or pool.get_swa_key_page_size() != 256 or pool.get_swa_key_bytes_per_token() != 584
            or pool.unified_kv_pool is not None or pool.is_bf16_attention_kv_cache):
        return original(self, main_x=main_x, swa_loc=swa_loc, positions=positions, pool=pool)
    caches = [pool.get_swa_raw_buffer(i) for i in runner.attention]
    runner.op.draft_commit(main_x, swa_loc, positions, runner.commit_weights, caches, runner.scratch)


def sample_draft_block(original, *, base_logits, anchor_tokens, draft_hidden, sampling_info, markov_head,
                       device, tp_sync):
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult, SpecTpSyncSite

    head = markov_head
    shard = getattr(head, "_tp_shard", None)
    if (shard is None or shard.tp_size != 1 or not head._is_dsv41 or not head._opt_markov_w2_bf16
            or not head._opt_markov_w2_tp_shard or head.markov_rank != 256 or head.vocab_size != 129280
            or sampling_info is None or not sampling_info.is_all_greedy
            or sampling_info.top_ks is None or sampling_info.temperatures is None
            or sampling_info.top_ks.shape != (1,) or sampling_info.top_ks.dtype != torch.int32
            or sampling_info.top_ks.device != base_logits.device or sampling_info.temperatures.device != base_logits.device
            or sampling_info.temperatures.shape != (1, 1) or sampling_info.temperatures.dtype != torch.float32
            or tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT_GREEDY)
            or base_logits.shape != (1, 5, 129280) or base_logits.dtype != torch.bfloat16
            or not base_logits.is_contiguous() or anchor_tokens.shape != (1,) or anchor_tokens.dtype != torch.long
            or head.markov_w1.weight.dtype != torch.bfloat16 or head.markov_w2.weight.dtype != torch.bfloat16
            or _policy() != "candidate"):
        return original(base_logits=base_logits, anchor_tokens=anchor_tokens, draft_hidden=draft_hidden,
                        sampling_info=sampling_info, markov_head=head, device=device, tp_sync=tp_sync)
    from .k2 import ops

    tokens, logits, mask, temperatures = ops().draft_sample(
        base_logits, anchor_tokens, head.markov_w1.weight, head.markov_w2.weight,
        sampling_info.top_ks, sampling_info.temperatures,
    )
    return DraftBlockResult(draft_tokens=tokens, corrected_logits=logits, greedy_mask=mask, temperatures=temperatures)


def accept_and_finalize(original, self, *, folded_accept, bs, verify_ids_2d, target_logits, draft_block,
                        sampling_info, draft_input, layout, prefix_lens, draft_tokens, simulate_bonus_sampling_info=None):
    from sglang.srt.speculative.dspark_components.dspark_verify import AcceptOuts, SpecTpSyncSite

    # A compact result is produced only by the guarded greedy verify head.
    compact = (target_logits is not None and target_logits.dtype == torch.long
               and target_logits.shape == (6, 1))
    if (folded_accept or bs != 1 or layout is not None or not self._target_is_dsv41
            or self.gamma != 5 or self.verify_num_draft_tokens != 6 or self._block_verification
            or (self._simulate_acc_len >= 0 and not compact) or simulate_bonus_sampling_info is not None
            or sampling_info is None or not sampling_info.is_all_greedy
            or self._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_GREEDY)
            or target_logits is None or not target_logits.is_contiguous()
            or not (compact or (target_logits.shape == (6, 129280) and target_logits.dtype == torch.float32))
            or verify_ids_2d.shape != (1, 6) or draft_tokens.shape != (1, 5) or prefix_lens.shape != (1,)
            or any(x.dtype != torch.long or not x.is_contiguous() for x in (verify_ids_2d, draft_tokens, prefix_lens))
            or _policy() != "candidate"):
        if compact:
            raise RuntimeError("DSpark verify mode changed after the gfx936 greedy head")
        return original(self, folded_accept=folded_accept, bs=bs, verify_ids_2d=verify_ids_2d,
                        target_logits=target_logits, draft_block=draft_block, sampling_info=sampling_info,
                        draft_input=draft_input, layout=layout, prefix_lens=prefix_lens, draft_tokens=draft_tokens,
                        simulate_bonus_sampling_info=simulate_bonus_sampling_info)
    from .k2 import ops

    step = _k3_step.get()
    if step is not None and step.accept is not None:
        return step.accept
    if compact and self._simulate_acc_len > 0:
        simulated = self._simulated_correct_len(bs=bs, dtype=torch.int32, device=target_logits.device)
        return AcceptOuts(*ops().verify_greedy(target_logits, verify_ids_2d, draft_tokens, prefix_lens, simulated))
    return AcceptOuts(*ops().verify_greedy(target_logits, verify_ids_2d, draft_tokens, prefix_lens))


def forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
        from .serving_profile import model_forward

        return model_forward("draft", forward_batch, partial(_forward, original), self, input_ids, positions, forward_batch,
                             *args, **kwargs)
    return _forward(original, self, input_ids, positions, forward_batch, *args, **kwargs)


def _forward(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    runner = getattr(self, "_mono_draft", None)
    rows = _decode_rows(forward_batch)
    # Idle EP peers must enter the same FFN exchange as the request owner.
    # Use the scheduler's shared counts, never the local tensor length.
    if (runner is None or forward_batch.is_extend_in_batch or forward_batch.dp_spec_prefill_coordination_applied
            or not rows or len(rows) != 8 or 5 not in rows or any(n not in (0, 5) for n in rows)):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    policy = _policy()
    multi = rows.count(5) > 1
    if policy == "native" or (multi and (policy != "candidate" or os.environ.get(ROUTED_ENV) != "1")):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    if policy not in ("shadow", "candidate"):
        raise RuntimeError(f"Unsupported DSpark validation policy: {policy}")
    source = -1 if multi else rows.index(5)
    token = _step.set((runner, source, policy))
    try:
        if (policy == "candidate" and not args and input_ids is not None
                and (not rows[runner.rank] or input_ids.shape == (5,)) and kwargs.get("input_embeds") is None
                and not kwargs.get("get_embedding") and kwargs.get("pp_proxy_tensors") is None):
            result = runner.run(self, input_ids, positions, forward_batch, source)
        else:
            result = original(self, input_ids, positions, forward_batch, *args, **kwargs)
        runner.check_exchange()
        return result
    finally:
        _step.reset(token)


def attention(original, self, positions, hidden_states, forward_batch):
    step = _step.get()
    if step is None or (step[1] >= 0 and step[0].rank != step[1]) or not hidden_states.shape[0]:
        return original(self, positions, hidden_states, forward_batch)
    from sglang.srt.model_executor.forward_context import get_attn_backend

    runner, _, policy = step
    backend = get_attn_backend()
    swa, _, (page, _, _) = _cache_inputs(backend, self, 5)
    if policy == "shadow":
        cache = swa[0]
        swa = (cache.clone(), *swa[1:])
        reference = original(self, positions, hidden_states, forward_batch)
    y = torch.empty_like(hidden_states)
    runner.op.draft_attention(
        hidden_states, positions, runner.attention[self.layer_id], backend.get_swa_out_cache_loc(forward_batch),
        swa, page, self.softmax_scale, y, runner.scratch,
    )
    _count(f"draft.attention.{policy}")
    if policy == "shadow":
        _compare("draft.attention.shadow", y, reference)
        _count("draft.attention.shadow.swa_byte_mismatches", int((swa[0] != cache).sum()))
        return reference
    return y


def ffn(original, self, x, forward_batch):
    step = _step.get()
    if step is None:
        return original(self, x, forward_batch)
    runner, source, policy = step
    if policy == "shadow":
        reference = original(self, x, forward_batch)
    mlp = self.mlp
    y = torch.empty_like(x)
    runner.op.draft_ffn(
        x, mlp.gate.weight, mlp.gate.e_score_correction_bias, runner.activation, runner.experts[self.stage_id],
        runner.mailbox.addresses, runner.mailbox.bytes, runner.scratch, runner.rank, source, runner.timeout,
        mlp.routed_scaling_factor, y,
    )
    _count(f"draft.ffn.{policy}")
    if policy == "shadow":
        if runner.rank == source:
            _compare("draft.ffn.shadow", y, reference)
        return reference
    return y
