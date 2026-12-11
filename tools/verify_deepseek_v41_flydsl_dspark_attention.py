# SPDX-License-Identifier: Apache-2.0
"""Check static DSPARK target stages with real weights on gfx938."""

import argparse
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

from tools.verify_deepseek_v41_flydsl import (
    Projection,
    _around_test_layer,
    graph_time,
    verify_compressor,
    verify_deepep_epilogue,
    verify_engram,
    verify_engram_hash,
    verify_indexer,
    verify_k1,
    verify_mhc_seam,
    verify_mix_stats,
    verify_model_io,
    verify_output,
    verify_router,
    verify_shared,
)

MODEL = Path('/dsv41flash/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8')
VERIFY_WIDTH = 6
CAPTURE_ROWS = (VERIFY_WIDTH, 2 * VERIFY_WIDTH)


def verify_draft(model, index, config, scheme, norm_factory):
    import torch
    from safetensors import safe_open
    from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models.deepseek_v4_dspark import DSparkAttention, DSparkV4MarkovHead, DeepseekV4ForCausalLMDSpark
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sglang.srt.speculative.dspark_components.dspark_kv_inject import TargetHiddenKvInjector
    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_body, _verify_ep_transport

    def tensor(key):
        with safe_open(model / index[key], framework='pt', device='cpu') as shard:
            return shard.get_tensor(key).cuda()

    def norm(key, width):
        module = norm_factory(width, eps=config['rms_norm_eps']).to(device='cuda', dtype=torch.bfloat16)
        module.weight.copy_(tensor(key))
        return module

    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    eps = config['rms_norm_eps']
    freqs = precompute_freqs_cis(dim=64, seqlen=512, original_seq_len=0, base=config['rope_theta'],
                               factor=1.0, beta_fast=32, beta_slow=1).cuda()
    page_size = 256
    cache_width = KVLayout.V4.page_bytes(page_size)
    cases = {'draft_qkv': [], 'draft_router': [], 'draft_head': [], 'draft_commit': [], 'draft_mla': []}
    stages = []
    for stage in range(config['num_nextn_predict_layers']):
        prefix = f'mtp.{stage}.'

        def projection(name):
            return Projection(scheme=scheme, weight=tensor(prefix + name + '.weight').t(),
                              weight_scale=tensor(prefix + name + '.weight_scale'))

        attn = SimpleNamespace(
            layer_id=stage, eps=eps, n_local_heads=64, head_dim=512, rope_head_dim=64, q_lora_rank=1280,
            compress_ratio=0, qk_rope_head_dim=64,
            _use_fast_kernel=True, freqs_cis=freqs,
            wq_a=projection('attn.wq_a'), wq_b=projection('attn.wq_b'), wkv=projection('attn.wkv'),
            q_norm=norm(prefix + 'attn.q_norm.weight', 1280), kv_norm=norm(prefix + 'attn.kv_norm.weight', 512),
        )
        attn.wkv.quant_method = None
        layer = SimpleNamespace(layer_id=stage, config=SimpleNamespace(model_type='deepseek_v41'), self_attn=attn)
        stages.append(layer)
        with safe_open(model / index[prefix + 'ffn.gate.weight'], framework='pt', device='cpu') as shard:
            cases['draft_router'].extend(verify_router(layer, shard, config, True, target_verify=True, draft=True))
        for rows in (5, 10):
            x = torch.empty((rows, 5120), device='cuda', dtype=torch.bfloat16)
            state = HcState(torch.empty((rows, 4, 5120), device=x.device, dtype=x.dtype))
            positions = torch.arange(rows, device=x.device)
            loc = torch.arange(rows, device=x.device, dtype=torch.int32) + 253
            native_cache = torch.empty((2, cache_width), device=x.device, dtype=torch.uint8)
            eager_cache, graph_cache = torch.empty_like(native_cache), torch.empty_like(native_cache)
            backend = SimpleNamespace(get_swa_out_cache_loc=lambda _: loc)
            pool = SimpleNamespace(kv_layout=KVLayout.V4, uniform_fp8=False, is_bf16_attention_kv_cache=False,
                                   swa_page_size=page_size)
            pool.get_swa_raw_buffer = lambda _: pool.cache

            def native_store(**kw):
                from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla

                fused_k_norm_rope_flashmla(kw['kv'], kw['kv_weight'], kw['eps'], kw['freqs_cis'],
                                           kw['positions'], kw['swa_loc'], pool.cache, page_size)

            pool.set_swa_key_buffer_radix_fused_norm_rope = native_store

            def call(cache):
                pool.cache = cache
                kv, _ = attn.wkv(x)
                DSparkAttention._store_block_kv(attn, kv=kv, positions=positions, forward_batch=batch,
                                               attn_backend=backend, pool=pool)
                return DSparkAttention._compute_q(attn, x, positions)

            def candidate(cache):
                return _around_test_layer(layer, state, batch, lambda *_: call(cache), target_verify=True, draft=True,
                                          positions=positions)

            for head_norm in (False, True):
                attn.q_head_norm = head_norm
                graph = torch.cuda.CUDAGraph()
                for sample, amplitude in enumerate((0.0, 0.1, 1.0, 3.0)):
                    x.normal_(std=amplitude)
                    positions.copy_(torch.arange(rows, device=x.device) + sample * 31)
                    for cache in (native_cache, eager_cache, graph_cache):
                        cache.fill_(17)
                    native_q = call(native_cache)
                    eager_q = candidate(eager_cache)
                    if sample == 0:
                        with torch.cuda.graph(graph):
                            captured = candidate(graph_cache)
                        for name in ('query expansion and RoPE', 'SWA KV write', 'W8A8 Q projection', 'W8A8 KV projection'):
                            assert ('DSPARK draft ' + name, stage, True) in _logged
                    graph.replay()
                    assert torch.equal(eager_q, captured) and torch.equal(eager_cache, graph_cache)
                    torch.testing.assert_close(eager_q, native_q, rtol=0.008, atol=0.002)
                    diff = (eager_q.float() - native_q.float()).norm() / native_q.float().norm().clamp_min(1e-10)
                    other_bytes = (native_cache != eager_cache).sum().item()
                    assert other_bytes <= rows, (stage, rows, head_norm, sample, other_bytes)
                    cases['draft_qkv'].append(dict(stage=stage, rows=rows, head_norm=head_norm, sample=sample,
                                                   q_nrmse=diff.item(), kv_changed_bytes=other_bytes, graph_bitwise=True))
            with safe_open(model / index[prefix + 'attn.attn_sink'], framework='pt', device='cpu') as shard:
                cases['draft_mla'].extend(verify_mla(layer, shard, rows, config, draft=True))

    stage = config['num_nextn_predict_layers'] - 1
    prefix = f'mtp.{stage}.'
    embedding, projection = (tensor(prefix + f'markov_head.{name}.weight') for name in ('embed', 'head'))
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=embedding), markov_w2=SimpleNamespace(weight=projection),
        _tp_shard=SimpleNamespace(tp_size=1, org_vocab_start=0, org_vocab_end=129280), supports_sharded_greedy=True,
    )
    head.get_prev_embeddings = lambda ids: embedding[ids]
    # The local group has one member with DP LM head. Use the same BF16
    # bias rounding and FP32 vocabulary reduction as the native function.
    target = SimpleNamespace(
        markov_head=head, lm_head=SimpleNamespace(weight=tensor('head.weight'), quant_method=None),
        stages=[SimpleNamespace(norm=norm(prefix + 'norm.weight', 5120))], _opt_markov_w2_tp_shard=True,
        _use_fp32_lm_head=True,
    )
    transport = SimpleNamespace(capture_rows=(5, 10), verify_width=5, experts=16)
    for requests in (1, 2):
        hidden = torch.empty((requests * 5, 5120), device=embedding.device, dtype=torch.bfloat16)
        anchors = torch.empty((requests, 5), device=embedding.device, dtype=torch.long)[:, 0]

        def markov_reference(logits):
            prev = anchors
            out = []
            for step in range(logits.shape[1]):
                bias = torch.nn.functional.linear(embedding[prev], projection)
                prev = (logits[:, step].float() + bias.float()).argmax(-1)
                out.append(prev)
            return torch.stack(out, dim=1)

        def run():
            scope = _verify_body.set(target)
            token = _verify_ep_transport.set(transport)
            try:
                base = DeepseekV4ForCausalLMDSpark._logits_from_x_post_hc(target, hidden)
                sampled = DSparkV4MarkovHead.sample_block_greedy_fused(head, base.view(requests, 5, -1), first_prev_tokens=anchors)
                return base, sampled
            finally:
                _verify_ep_transport.reset(token)
                _verify_body.reset(scope)

        graph = torch.cuda.CUDAGraph()
        for sample, amp in enumerate((0.0, 0.1, 1.0, 5.0)):
            hidden.normal_(std=amp)
            anchors.random_(129280)
            expected = DeepseekV4ForCausalLMDSpark._logits_from_x_post_hc(target, hidden)
            candidate, proposals = run()
            if not sample:
                with torch.cuda.graph(graph):
                    captured, captured_proposals = run()
            graph.replay()
            assert torch.equal(candidate, captured) and torch.equal(proposals, captured_proposals)
            assert torch.equal(proposals, markov_reference(candidate.view(requests, 5, -1)))
            assert torch.equal(proposals, markov_reference(expected.view(requests, 5, -1)))
            error = (candidate - expected).norm() / expected.norm().clamp_min(1e-10)
            assert error < 0.001
            cases['draft_head'].append(dict(requests=requests, sample=sample, nrmse=error.item(), graph_bitwise=True))
    for stage in ('final RMSNorm and LM head', 'Markov greedy proposals'):
        assert ('DSPARK draft ' + stage, 0, True) in _logged
    weight = tensor('mtp.0.main_proj.weight')
    stages[0].main_proj = SimpleNamespace(weight=weight)
    stages[0].main_norm = norm('mtp.0.main_norm.weight', 5120)
    writer = SimpleNamespace(stages=stages, sample_from_anchor=True, _dsv41_flydsl_ep_transport=transport)
    writer.project_target_hidden = lambda x: stages[0].main_norm(torch.nn.functional.linear(x, weight))
    writer._write_context_hidden_kv = MethodType(DeepseekV4ForCausalLMDSpark._write_context_hidden_kv, writer)
    writer.write_target_hidden_kv = MethodType(DeepseekV4ForCausalLMDSpark.write_target_hidden_kv, writer)
    for rows in CAPTURE_ROWS:
        features = torch.empty((rows, 15360), device=embedding.device, dtype=torch.bfloat16)
        positions = torch.arange(rows, device=embedding.device)
        loc = torch.arange(rows, device=embedding.device, dtype=torch.int32) + 253
        native_caches = [torch.empty((2, cache_width), device=loc.device, dtype=torch.uint8) for _ in stages]
        candidate_caches = [torch.empty_like(view) for view in native_caches]
        eager_caches = [torch.empty_like(view) for view in native_caches]
        all_locs = loc.long()
        commit_lens = torch.empty(rows // VERIFY_WIDTH, device=loc.device, dtype=torch.int32)
        pool = SimpleNamespace(kv_layout=KVLayout.V4, uniform_fp8=False, is_bf16_attention_kv_cache=False,
                               swa_page_size=page_size)
        pool.full_to_swa_index_mapping = torch.arange(512, device=loc.device, dtype=torch.int64)
        pool.get_swa_raw_buffer = lambda layer: pool.caches[layer]
        injector = SimpleNamespace(draft_model=writer)

        def native_store(**kw):
            from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla

            cache = pool.caches[kw['layer_id']]
            fused_k_norm_rope_flashmla(kw['kv'], kw['kv_weight'], kw['eps'], kw['freqs_cis'],
                                       kw['positions'], kw['swa_loc'], cache, page_size)

        pool.set_swa_key_buffer_radix_fused_norm_rope = native_store

        def write(caches, native):
            pool.caches = caches
            if native:
                DeepseekV4ForCausalLMDSpark.write_target_hidden_kv(
                    writer, main_hidden=features, swa_loc=loc, positions=positions, pool=pool,
                )
            else:
                TargetHiddenKvInjector._inject_mla(
                    injector, pool=pool, target_hidden=features, cache_loc=all_locs, positions=positions,
                    cache_loc_2d=all_locs.view(-1, VERIFY_WIDTH), commit_lens=commit_lens,
                )

        graph = torch.cuda.CUDAGraph()
        for accepted in (0, 1, 3, 6):
            features.normal_(std=0.2)
            commit_lens.fill_(accepted)
            loc.copy_(torch.arange(rows, device=loc.device, dtype=loc.dtype) + 253)
            loc[torch.arange(rows, device=loc.device) % VERIFY_WIDTH >= accepted] = -1
            for cache in (*native_caches, *candidate_caches, *eager_caches):
                cache.fill_(29)
            write(native_caches, True)
            write(eager_caches, False)
            if accepted == 0:
                with torch.cuda.graph(graph):
                    write(candidate_caches, False)
            graph.replay()
            for i, (native, candidate) in enumerate(zip(native_caches, candidate_caches)):
                assert ('DSPARK committed target KV for draft', i, True) in _logged
                assert ('DSPARK accepted SWA locations', 0, True) in _logged
                assert torch.equal(candidate, eager_caches[i])
                # Projection uses the same BF16 rounding, with a different
                # reduction order. The masked suffix must never be written.
                different = (candidate != native).sum().item()
                assert different < max(1, accepted * rows // VERIFY_WIDTH * 5), (rows, accepted, i, different)
                unwritten = torch.arange(rows, device=loc.device)[loc == -1] + 253
                offsets = unwritten[:, None] % page_size * 576 + torch.arange(576, device=loc.device)
                assert (candidate[unwritten[:, None] // page_size, offsets] == 29).all()
                cases['draft_commit'].append(dict(stage=i, rows=rows, accepted=accepted, kv_changed_bytes=different))
    return cases


def verify_mla(layer, shard, rows, config, *, draft=False):
    import torch
    from flash_mla.flash_mla_interface import get_mla_metadata
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
    from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla, fused_rope_inplace
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport, around_layer

    attn = layer.self_attn
    ratio = attn.compress_ratio
    freqs = attn.freqs_cis
    stack = 'mtp' if draft else 'layers'
    width, local_experts = (5, 16) if draft else (VERIFY_WIDTH, 48)
    sink = shard.get_tensor(f'{stack}.{layer.layer_id}.attn.attn_sink').cuda()
    state = HcState(torch.empty((rows, 4, 5120), device='cuda', dtype=torch.bfloat16))
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    scale = 512 ** -0.5
    slot_stride = 768
    slots = slot_stride * (rows // width)
    request = torch.arange(rows, device='cuda') // width
    offset = request * slot_stride
    query_index = torch.arange(rows, device='cuda') % width
    positions = torch.empty(rows, device='cuda', dtype=torch.int64)
    q = torch.empty((rows, 64, 512), device='cuda', dtype=torch.bfloat16)
    mix = lambda n: torch.randn((n, 512), dtype=torch.bfloat16, device=q.device)

    def make_cache(page_size):
        raw = torch.zeros((slots // page_size, KVLayout.V4.page_bytes(page_size)), device=q.device, dtype=torch.uint8)
        loc = torch.arange(slots, device=q.device, dtype=torch.int32)
        pos = loc % slot_stride
        fused_k_norm_rope_flashmla(mix(slots), attn.kv_norm.weight, config['rms_norm_eps'], freqs, pos, loc, raw, page_size)
        view = raw[:, :page_size * KVLayout.V4.bytes_per_token].view(raw.shape[0], page_size, 1, -1)
        return raw, view.view(torch.float8_e4m3fn), loc

    raw, swa, all_swa_slots = make_cache(256)
    extra_raw, extra, all_extra_slots = make_cache(128) if ratio else (None, None, None)
    swa_ids = torch.empty((rows, 128), dtype=torch.int32, device=q.device)
    swa_len = torch.empty((rows,), dtype=torch.int32, device=q.device)
    extra_ids = torch.empty((rows, 512), dtype=torch.int32, device=q.device) if ratio else None
    extra_len = torch.empty_like(swa_len) if ratio else None
    backend = SimpleNamespace(_dsv4_bf16_flashmla_decode=False, head_dim_v=512, softmax_scale=scale)
    for name in ('_build_flash_mla_input_dict', '_call_flash_mla_with_kvcache'):
        setattr(backend, name, MethodType(getattr(DeepseekV4AttnBackend, name), backend))

    def run(candidate):
        def call(*_):
            out = DeepseekV4AttnBackend._forward_flash_mla_decode(
                backend, q=q, swa_k_cache=swa, swa_page_indices=swa_ids, swa_topk_lengths=swa_len,
                flashmla_metadata=get_mla_metadata()[0], attn_sink=sink, extra_k_cache=extra, extra_indices=extra_ids,
                extra_topk_lengths=extra_len, compress_ratio=ratio, layer_id=layer.layer_id, forward_batch=batch,
            )
            deepseek_v4.fused_rope_inplace(out[..., -64:], None, freqs, positions, inverse=True)
            return out

        if not candidate:
            return call()
        token = _verify_ep_transport.set(SimpleNamespace(capture_rows=(width, 2 * width), verify_width=width,
                                                         experts=local_experts))
        try:
            return around_layer(call, layer, positions, state, None, batch)
        finally:
            _verify_ep_transport.reset(token)

    def dense_reference():
        def read(cache, loc, page, ids, length):
            table = dequantize_k_cache_paged(cache, loc, page).squeeze(1).float()
            return table[ids.clamp_min(0).long()], (ids >= 0) & (torch.arange(ids.shape[1], device=q.device) < length[:, None])

        values, valid = read(raw, all_swa_slots, 256, swa_ids, swa_len)
        if ratio:
            more, mask = read(extra_raw, all_extra_slots, 128, extra_ids, extra_len)
            values = torch.cat((values, more), dim=1)
            valid = torch.cat((valid, mask), dim=1)
        logits = (torch.bmm(q.float(), values.transpose(1, 2)) * scale).masked_fill(~valid[:, None, :], float('-inf'))
        probs = torch.cat((logits, sink.expand(rows, -1)[..., None]), dim=-1).softmax(-1)[..., :-1].nan_to_num()
        out = torch.bmm(probs, values).bfloat16()
        fused_rope_inplace(out[..., -64:], None, freqs, positions, inverse=True)
        return out

    def nrmse(actual, expected):
        return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)).item()

    checks = []
    graph = torch.cuda.CUDAGraph()
    for index, prefix in enumerate((1, 126, 254, 510)):
        # Put causal windows across an SWA page boundary and use distinct
        # request slots. Short and padded rows exercise metadata lengths.
        positions.copy_(prefix + 9 * request + query_index)
        q.normal_(std=0.25 + index / 8)
        fused_rope_inplace(q[..., -64:], None, freqs, positions)
        start = (positions - 127).clamp_min(0)
        swa_len.copy_(positions - start + 1)
        columns = torch.arange(128, device=q.device)
        swa_ids.copy_(torch.where(columns < swa_len[:, None], offset[:, None] + start[:, None] + columns, -1))
        if ratio:
            columns = torch.arange(512, device=q.device)
            extra_len.copy_(((positions + 1) // ratio).clamp_max(512))
            extra_ids.copy_(torch.where(columns < extra_len[:, None], offset[:, None] + columns, -1))
        if index == 2 and rows == 2 * width:
            swa_ids[width:].fill_(-1)
            if ratio:
                extra_ids[width:].fill_(-1)
        native = run(False)
        eager = run(True)
        if index == 0:
            with torch.cuda.graph(graph):
                captured = run(True)
            stage = 'DSPARK draft paged sparse MLA' if draft else 'DSPARK target paged sparse MLA'
            assert (stage, layer.layer_id, True) in _logged
        graph.replay()
        assert torch.equal(eager.view(torch.int16), captured.view(torch.int16)), (layer.layer_id, rows, index)
        result = dict(layer=layer.layer_id, ratio=ratio, rows=rows, prefix=prefix, graph_bitwise=True,
                      native_nrmse=nrmse(eager, native), dense_nrmse=nrmse(eager, dense_reference()))
        assert result['native_nrmse'] < 0.01 and result['dense_nrmse'] < 0.005, result
        checks.append(result)

    # Updating a later draft's KV changes that draft's query but leaves all
    # earlier rows and the other request's rows bitwise unchanged.
    prior = captured.clone()
    future = positions[width - 1:width]
    fused_k_norm_rope_flashmla(mix(1), attn.kv_norm.weight, config['rms_norm_eps'], freqs,
                                future.to(torch.int32), future.to(torch.int32), raw, 256)
    graph.replay()
    assert torch.equal(prior[:width - 1].view(torch.int16), captured[:width - 1].view(torch.int16))
    assert not torch.equal(prior[width - 1], captured[width - 1])
    assert torch.equal(prior[width:].view(torch.int16), captured[width:].view(torch.int16))
    checks[-1]['native_us'] = graph_time(lambda: run(False))
    checks[-1]['flydsl_us'] = graph_time(lambda: run(True))
    return checks


def verify(model):
    os.environ.update(
        SGLANG_PLUGINS='sgl_amd_mono_dsv41_flydsl_0518', SGLANG_AMD_DSV41_FLYDSL_0518='1',
        SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP='1', SGLANG_USE_AITER='0', SGLANG_USE_LIGHTOP='1',
        W8A8_SUPPORT_METHODS='1', HIP_GRAPH_ACCUMULATE_DISPATCH='0',
    )
    import torch
    from compressed_tensors.quantization import QuantizationStrategy
    from safetensors import safe_open
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import prepare_server_args

    args = prepare_server_args([
        '--model-path', str(model), '--tp-size', '8', '--attn-dp-size', '8', '--ep-size', '8', '--enable-dp-lm-head',
        '--context-length', '4096', '--quantization', 'compressed-tensors', '--trust-remote-code',
        '--json-model-override-args', '{"vision_n_layers":0,"max_position_embeddings":4096}',
    ])
    args.resolve_once()
    publish(args, role='scheduler')
    load_plugins()
    torch.manual_seed(612)
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    config = json.loads((model / 'config.json').read_text())['text_config']
    scheme = CompressedTensorsW8A8Int8(QuantizationStrategy.CHANNEL, False, True)
    report = {key: [] for key in ('qkv', 'sparse_mla', 'output', 'indexer', 'mix_stats', 'mhc_seam', 'router', 'shared')}
    hc_config = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)
    with torch.inference_mode():
        for layer_id in (0, 2, 20):
            prefix = f'layers.{layer_id}.attn.'
            with safe_open(model / index[prefix + 'attn_sink'], framework='pt', device='cpu') as shard:
                qkv = Projection(
                    scheme=scheme,
                    weight=torch.cat([shard.get_tensor(prefix + part + '.weight') for part in ('wq_a', 'wkv')]).cuda().t(),
                    weight_scale=torch.cat([shard.get_tensor(prefix + part + '.weight_scale') for part in ('wq_a', 'wkv')]).cuda(),
                )
                layer = SimpleNamespace(layer_id=layer_id, config=SimpleNamespace(model_type='deepseek_v41'),
                                        self_attn=SimpleNamespace(wqkv_a=qkv, wo_a_fp8=False, use_fused_wo_a=False))
                for rows in CAPTURE_ROWS:
                    x = torch.empty((rows, 5120), device='cuda', dtype=torch.bfloat16)
                    state = HcState(torch.empty((rows, 4, 5120), device='cuda', dtype=torch.bfloat16))
                    report['qkv'].extend(verify_k1(layer, shard, config, scheme, RMSNorm, x, state, target_verify=True))
                    report['sparse_mla'].extend(verify_mla(layer, shard, rows, config))
            index_key = prefix + 'indexer.wq_b.weight'
            if index_key in index:
                with safe_open(model / index[index_key], framework='pt', device='cpu') as shard:
                    report['indexer'].extend(verify_indexer(layer, shard, scheme, state, target_verify=True))
            with safe_open(model / index[prefix + 'wo_a.weight'], framework='pt', device='cpu') as shard:
                for rows in CAPTURE_ROWS:
                    state = HcState(torch.empty((rows, 4, 5120), device='cuda', dtype=torch.bfloat16))
                    report['output'].extend(verify_output(layer, shard, scheme, state, True, target_verify=True))
            prefix = f'layers.{layer_id}.'
            with safe_open(model / index[prefix + 'hc_attn_fn'], framework='pt', device='cpu') as shard:
                weights = [shard.get_tensor(prefix + 'hc_attn_' + name).cuda() for name in ('fn', 'scale', 'base')]
                norm = RMSNorm(5120, eps=hc_config.rms_eps).to(device='cuda', dtype=torch.bfloat16)
                norm.weight.copy_(shard.get_tensor(prefix + 'ffn_norm.weight'))
                hc = mhc.HcSubLayer(hc_config, *weights, norm)
                boundary = mhc.make_boundary(norm, accepts_mxfp8=False)
                report['mix_stats'].extend(verify_mix_stats(layer, hc, True, target_verify=True))
                report['mhc_seam'].extend(verify_mhc_seam(layer, hc, boundary, target_verify=True))
            with safe_open(model / index[prefix + 'ffn.gate.weight'], framework='pt', device='cpu') as shard:
                report['router'].extend(verify_router(layer, shard, config, True, target_verify=True))
            with safe_open(model / index[prefix + 'ffn.shared_experts.w1.weight'], framework='pt', device='cpu') as shard:
                report['shared'].extend(verify_shared(layer, shard, scheme, state, target_verify=True))
        report['compressor'] = verify_compressor(model, index, config, target_verify=True)
        report['engram_hash'] = verify_engram_hash(config, target_verify=True)
        report['engram'] = []
        for table, layer_id in enumerate(config['engram_layer_ids']):
            with safe_open(model / index[f'layers.{layer_id}.engram.embed.weight'], framework='pt', device='cpu') as shard:
                report['engram'].extend(verify_engram(table, layer_id, shard, config, scheme, True, target_verify=True))
        report['model_io'] = verify_model_io(model, index, config, RMSNorm, True, target_verify=True)
        report.update(verify_draft(model, index, config, scheme, RMSNorm))
        report['draft_shared_add'] = verify_deepep_epilogue(draft=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', default=MODEL, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify(args.model_path), indent=2) + '\n')
