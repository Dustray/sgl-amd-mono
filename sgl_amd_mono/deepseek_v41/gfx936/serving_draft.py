# SPDX-License-Identifier: Apache-2.0
"""Single-request DSpark draft stages for the V4.1 TP8/DP8/EP8 recipe."""

import os
from contextvars import ContextVar
from functools import partial

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .serving import _compare, _count, _decode_policy, _policy
from .serving_full_k1 import _projection
from .serving_full_k2 import Exchange, _cache_inputs, _expert_weights


_step = ContextVar("dsv41_gfx936_draft", default=None)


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

    def _mix(self, hc, residual, branch, norm):
        cfg = hc.cfg
        return self.op.draft_mix(
            residual, branch, hc.fn, hc.scale, hc.base, cfg.rms_eps, cfg.eps, cfg.sinkhorn_iters,
            self.scratch, norm.weight if norm is not None else None, norm.variance_epsilon if norm is not None else 0.,
        )

    def run(self, model, input_ids, positions, batch, source):
        from sglang.srt.models.deepseek_v4_dspark import LogitsProcessorOutput, get_global_expert_distribution_recorder

        with get_global_expert_distribution_recorder().disable_this_region():
            if self.rank != source:
                # The seven peers only have routed expert work. Joining all
                # three exchanges early keeps the source off the epoch wait.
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
    rows = forward_batch.global_num_tokens_cpu
    # Idle EP peers must enter the same FFN exchange as the request owner.
    # Use the scheduler's shared counts, never the local tensor length.
    if (runner is None or forward_batch.is_extend_in_batch or forward_batch.dp_spec_prefill_coordination_applied
            or not rows or rows.count(5) != 1 or rows.count(0) != 7 or len(rows) != 8):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    policy = _policy()
    if policy == "native":
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    if policy not in ("shadow", "candidate"):
        raise RuntimeError(f"Unsupported DSpark validation policy: {policy}")
    source = rows.index(5)
    token = _step.set((runner, source, policy))
    try:
        if (policy == "candidate" and not args and input_ids is not None
                and input_ids.shape == (rows[runner.rank],) and kwargs.get("input_embeds") is None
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
    if step is None or step[0].rank != step[1]:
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
