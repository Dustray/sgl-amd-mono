# SPDX-License-Identifier: Apache-2.0
"""Check the gfx938 FlyDSL decode stages through SGLang using checkpoint weights."""

import argparse
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace


class Projection(SimpleNamespace):
    def __call__(self, x):
        return self.scheme.apply_weights(self, x, None), None


def verify_k1(layer, shard, config, scheme, norm_factory, x, state, *, target_verify=False):
    import torch
    from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.models.deepseek_v4 import MQALayer

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport, around_layer

    rows = x.shape[0]
    transport = SimpleNamespace(capture_rows=(6, 12)) if target_verify else None
    k1 = None
    if target_verify and os.environ.get("SGLANG_AMD_DSV41_FLYDSL_FUSED_K1") == "1":
        from sgl_amd_mono.deepseek_v41.gfx938.flydsl_k1 import K1Workspace

        k1 = transport.k1_front = K1Workspace(x.device)
    prefix = f"layers.{layer.layer_id}.attn."
    ratio = config["compress_ratios"][layer.layer_id]
    scaling = config["rope_scaling"]
    freqs = precompute_freqs_cis(
        dim=64, seqlen=4096,
        original_seq_len=scaling["original_max_position_embeddings"] if ratio else 0,
        base=config["compress_rope_theta"] if ratio else config["rope_theta"],
        factor=scaling["factor"], beta_fast=scaling["beta_fast"], beta_slow=scaling["beta_slow"],
    ).cuda()
    eps = config["rms_norm_eps"]
    norms = {}
    for name, width in (("q_norm", 1280), ("kv_norm", 512)):
        norm = norm_factory(width, eps=eps).to(device="cuda", dtype=torch.bfloat16)
        norm.weight.copy_(shard.get_tensor(prefix + name + ".weight"))
        norms[name] = norm

    page_size = 256
    page_bytes = KVLayout.V4.page_bytes(page_size)
    cache = [torch.empty((3, page_bytes), dtype=torch.uint8, device="cuda") for _ in range(3)]
    positions = torch.zeros((rows,), dtype=torch.int64, device="cuda")
    loc = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    pool = SimpleNamespace(kv_layout=KVLayout.V4, uniform_fp8=False, is_bf16_attention_kv_cache=False, swa_page_size=page_size)
    pool.get_swa_raw_buffer = lambda _: pool.cache
    pool.set_swa_key_buffer_radix_fused_norm_rope = MethodType(
        DeepSeekV4TokenToKVPool.set_swa_key_buffer_radix_fused_norm_rope, pool,
    )
    source_rows = []
    backend = SimpleNamespace(
        token_to_kv_pool=pool, get_swa_out_cache_loc=lambda _: loc,
        forward_low_ratio_sources=lambda **kwargs: source_rows.append(kwargs["q_lora"]),
    )
    results = []
    head_shapes = ((64, 0),) if target_verify else ((8, 0), (8, 7), (64, 0))
    for heads, rank in head_shapes:
        channels = heads * 512
        shard_rows = slice(rank * channels, (rank + 1) * channels)
        attn = layer.self_attn
        attn.__dict__.update(
            fuse_wqa_wkv=True, q_head_norm=False, use_fused_qk_norm_rope=False,
            fused_rmsnorm_fake_quant=False, compress_ratio=ratio, n_local_heads=heads,
            layer_id=layer.layer_id, is_dsv41=True, q_lora_rank=1280, head_dim=512,
            qk_rope_head_dim=64, eps=eps, freqs_cis=freqs,
            compressor=layer.layer_id in config["kv_source_layer_ids"] or None,
            indexer=layer.layer_id in config["index_source_layer_ids"] or None,
            wq_b=Projection(
                scheme=scheme,
                weight=shard.get_slice(prefix + "wq_b.weight")[shard_rows].cuda().t(),
                weight_scale=shard.get_slice(prefix + "wq_b.weight_scale")[shard_rows].cuda(),
            ),
            **norms,
        )
        for name in ("_compute_kv_to_cache", "_normalize_q_lora", "_compute_q_b"):
            setattr(attn, name, MethodType(getattr(MQALayer, name), attn))
        mode = ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE
        batch = SimpleNamespace(forward_mode=mode, attn_cp_metadata=None)

        def run(target, q_out, mono):
            pool.cache = target
            args = (attn, x, positions, batch, backend, q_out)
            with forward_context(ForwardContext(backend)):
                if mono:
                    token = _verify_ep_transport.set(transport)
                    try:
                        return around_layer(
                            lambda *_: MQALayer._forward_prepare(*args), layer, positions, state, None, batch,
                        )
                    finally:
                        _verify_ep_transport.reset(token)
                return MQALayer._forward_prepare(*args)

        for padded in ((False, True) if rows == 1 else (False,)):
            pad = [torch.empty((rows, heads + 2, 512), dtype=x.dtype, device=x.device) for _ in cache]
            query = [buf[:, :heads] if padded else None for buf in pad]
            graph = torch.cuda.CUDAGraph()
            for sample, slot in enumerate((0, 255, 256, 510, -1)):
                x.normal_(std=0.2 * sample)
                positions.fill_((sample * 1023) % 4096)
                loc.fill_(slot)
                if target_verify:
                    offset = torch.arange(rows, device=x.device, dtype=positions.dtype)
                    positions.copy_((positions + offset) % 4096)
                    if slot >= 0:
                        loc.copy_((loc + offset) % (3 * page_size))
                elif rows == 2:
                    positions[1] = 4095 - positions[0]
                    loc[1] = (slot + 83) % (3 * page_size)
                for buf in (*cache, *pad):
                    buf.fill_(77)
                source_rows.clear()
                native, native_kv = run(cache[0], query[0], False)
                eager, eager_kv = run(cache[1], query[1], True)
                assert native_kv is None and eager_kv is None
                if attn.compressor or attn.indexer:
                    assert len(source_rows) == 2 and torch.equal(*(row.view(torch.int16) for row in source_rows))
                if sample == 0:
                    with torch.cuda.graph(graph):
                        captured, _ = run(cache[2], query[2], True)
                    stage = "DSPARK target Q RoPE and SWA KV write" if target_verify else "Q RoPE and SWA KV write"
                    assert (stage, layer.layer_id, True) in _logged
                    if k1 is not None:
                        stage = "DSPARK target single-launch K1 attention front"
                    else:
                        stage = "batched MMAC query expansion" if target_verify else "fused query expansion, Q RoPE and SWA KV write"
                    assert (stage, layer.layer_id, True) in _logged
                graph.replay()
                if k1 is not None:
                    k1.check()
                assert torch.equal(captured.view(torch.int16), eager.view(torch.int16))
                assert torch.equal(cache[2], cache[1])
                assert torch.equal(native.view(torch.int16), eager.view(torch.int16)), (
                    layer.layer_id, heads, padded, slot, "query",
                )
                kv_bitwise = torch.equal(cache[0], cache[1])
                rope_max_ulp = 0
                if not kv_bitwise:
                    assert target_verify, (layer.layer_id, heads, padded, slot, "KV")
                    # The FP8 payload, scale bytes and untouched slots must match.
                    # The HIP and FlyDSL RoPE arithmetic may round a BF16 tie differently.
                    live = loc[loc >= 0].long()
                    pages, page_rows = live // page_size, live % page_size
                    columns = page_rows[:, None] * 576 + torch.arange(448, 576, device=x.device)
                    expected_rope = cache[0][pages[:, None], columns].view(torch.int16)
                    actual_rope = cache[1][pages[:, None], columns].view(torch.int16)
                    rope_max_ulp = (expected_rope.int() - actual_rope.int()).abs().max().item()
                    repaired = cache[1].clone()
                    repaired[pages[:, None], columns] = cache[0][pages[:, None], columns]
                    assert rope_max_ulp <= 1 and torch.equal(cache[0], repaired), (
                        layer.layer_id, rows, slot, rope_max_ulp,
                    )
                if padded:
                    assert all(torch.all(buf[:, heads:] == 77) for buf in pad)
                results.append({
                    "layer": layer.layer_id, "heads": heads, "rank": rank, "padded_query": padded, "slot": slot,
                    "rows": rows, "query_native_bitwise": True, "kv_native_bitwise": kv_bitwise,
                    "kv_rope_max_ulp": rope_max_ulp, "graph_bitwise": True,
                })
    return results


def verify_output(layer, shard, scheme, state, timing, *, target_verify=False):
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport, around_layer

    attn = layer.self_attn
    prefix = f"layers.{layer.layer_id}.attn."
    mode = ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE
    batch = SimpleNamespace(forward_mode=mode)
    rows = state.streams.shape[0]
    results = []
    group_shapes = ((8, 0),) if target_verify else ((1, 0), (1, 7), (8, 0))
    for groups, rank in group_shapes:
        lo, hi = rank * 1024, (rank + groups) * 1024
        wo_a = shard.get_slice(prefix + "wo_a.weight")[lo:hi].cuda().view(groups, 1024, 4096)
        attn.n_local_groups, attn.o_lora_rank = groups, 1024
        attn.wo_b = Projection(
            scheme=scheme,
            weight=shard.get_slice(prefix + "wo_b.weight")[:, lo:hi].contiguous().cuda().t(),
            weight_scale=shard.get_tensor(prefix + "wo_b.weight_scale").cuda(),
        )
        o = torch.empty((rows, groups, 4096), device="cuda", dtype=torch.bfloat16)

        def project_a():
            return deepseek_v4._apply_wo_a_bf16_matmul(
                o, wo_a, is_decode=not target_verify, is_target_verify=target_verify, fast_path=True,
            )

        def pipeline():
            small = project_a()
            return small, attn.wo_b(small.flatten(1))[0]

        def run(fn=pipeline):
            token = _verify_ep_transport.set(SimpleNamespace(capture_rows=(6, 12)) if target_verify else None)
            try:
                return around_layer(lambda *_: fn(), layer, None, state, None, batch)
            finally:
                _verify_ep_transport.reset(token)

        graph = torch.cuda.CUDAGraph()
        for sample, amplitude in enumerate((0.0, 0.1, 1.0, 4.0, 10.0)):
            o.normal_(std=amplitude)
            ref_a, ref_b = pipeline()
            small, out = run()
            if sample == 0:
                with torch.cuda.graph(graph):
                    graph_a, graph_b = run()
                for stage in ("BF16 grouped output projection", "W8A8 output expansion"):
                    if target_verify:
                        stage = f"DSPARK target {stage}"
                    assert (stage, layer.layer_id, True) in _logged
            graph.replay()
            assert torch.equal(small, graph_a) and torch.equal(out, graph_b)
            torch.testing.assert_close(small, ref_a, rtol=0.008, atol=0.002)
            torch.testing.assert_close(attn.wo_b(small.flatten(1))[0], out, rtol=0.008, atol=0.002)
            error = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()
            results.append({
                "layer": layer.layer_id, "groups": groups, "rank": rank, "amplitude": amplitude, "rows": rows,
                "wo_a_nrmse": error(small, ref_a), "output_nrmse": error(out, ref_b), "graph_bitwise": True,
            })
            assert results[-1]["output_nrmse"] < 0.01, results[-1]
        if timing:
            def project_b():
                return attn.wo_b(small.flatten(1))[0]

            def timings(fn):
                return [graph_time(fn), graph_time(lambda: run(fn))]

            results[-1]["graph_us"] = {"wo_a": timings(project_a), "wo_b": timings(project_b), "pipeline": timings(pipeline)}
    return results


def _around_test_layer(layer, state, batch, call, *, target_verify, positions=None, draft=False):
    from sgl_amd_mono_0518.deepseek_v41_flydsl import _verify_ep_transport, around_layer

    if not target_verify:
        return around_layer(call, layer, positions, state, None, batch)
    width = 5 if draft else 6
    token = _verify_ep_transport.set(SimpleNamespace(capture_rows=(width, 2 * width), verify_width=width,
                                                     experts=16 if draft else 48))
    try:
        return around_layer(call, layer, positions, state, None, batch)
    finally:
        _verify_ep_transport.reset(token)


def verify_mix_stats(layer, hc, timing, *, target_verify=False):
    import torch
    from lightop import split_tf32_hc_weight
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4_mhc as mhc

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    hc = hc._replace(tf32_parts=split_tf32_hc_weight(hc.fn))
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE)
    stage_prefix = "DSPARK target " if target_verify else ""
    cases = []
    for rows in ((6, 12) if target_verify else (1, 2)):
        residual = torch.empty((rows, 4, 5120), dtype=torch.bfloat16, device=hc.fn.device)
        state = mhc.HcState(residual)

        def native():
            return mhc.mix_stats(hc, residual)

        def run():
            return _around_test_layer(layer, state, batch, lambda *_: native(), target_verify=target_verify)

        graph = torch.cuda.CUDAGraph()
        for sample, amplitude in enumerate((0.0, 0.15, 0.8, 2.0, 5.0)):
            residual.normal_(std=amplitude)
            expected = native()
            eager = run()
            if sample == 0:
                with torch.cuda.graph(graph):
                    captured = run()
                assert (stage_prefix + "mHC mix and Sinkhorn", layer.layer_id, True) in _logged
            graph.replay()
            peak = 0.0
            for reference, actual, replay in zip(expected, eager, captured):
                assert torch.equal(actual, replay)
                torch.testing.assert_close(actual, reference, rtol=3e-5, atol=3e-6)
                peak = max(peak, (actual - reference).abs().max().item())
            cases.append({"layer": layer.layer_id, "rows": rows, "amplitude": amplitude, "max_abs": peak})
        if timing:
            cases[-1]["graph_us"] = [graph_time(native), graph_time(run)]
    return cases


def verify_mhc_seam(layer, hc, boundary, *, target_verify=False):
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4_mhc as mhc

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    stage = "DSPARK target mHC" if target_verify else "mHC"
    seam_checks = []
    for rows in ((6, 12) if target_verify else (1, 2, 8)):
        residual = torch.empty((rows, 4, 5120), device="cuda", dtype=torch.bfloat16)
        output = torch.empty_like(residual[:, 0], memory_format=torch.contiguous_format)
        state = mhc.HcState(residual)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        residual.normal_()
        pre, post, comb = mhc.mix_stats(hc, residual)

        def run(next_boundary=boundary):
            return _around_test_layer(
                layer, state, batch, lambda *_: mhc._post_fusion(hc, output, residual, (pre, post, comb), next_boundary),
                target_verify=target_verify,
            )

        graph = torch.cuda.CUDAGraph()
        end_graph = torch.cuda.CUDAGraph()
        for replay in range(3):
            residual.normal_()
            output.normal_(std=0.2)
            for target, value in zip((pre, post, comb), mhc.mix_stats(hc, residual)):
                target.copy_(value)
            batch.forward_mode = ForwardMode.EXTEND
            native = run()
            native_terminal = run(None)
            assert native.input is None
            expected = mhc.combine(hc, native)
            batch.forward_mode = ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE
            eager = run()
            terminal = run(None)
            assert isinstance(eager.input, mhc.HcNormed)
            if replay == 0:
                with torch.cuda.graph(graph):
                    captured = run()
                assert (stage, layer.layer_id, True) in _logged
                with torch.cuda.graph(end_graph):
                    end_capture = run(None)
            graph.replay()
            end_graph.replay()
            assert terminal.input is None
            assert torch.equal(terminal.residual, end_capture.residual)
            assert torch.equal(terminal.residual, eager.residual)
            assert torch.equal(native_terminal.residual, native.residual)
            assert torch.equal(captured.residual, eager.residual)
            assert torch.equal(captured.input.rows, eager.input.rows)
            residual_diff = (eager.residual.view(torch.int16) != native.residual.view(torch.int16)).sum().item()
            assert residual_diff <= rows * 8, (layer.layer_id, rows, replay, residual_diff)
            torch.testing.assert_close(eager.residual, native.residual, rtol=0.008, atol=0.002)
            torch.testing.assert_close(eager.input.rows, expected, rtol=0.016, atol=0.004)
            seam_checks.append({
                "layer": layer.layer_id, "rows": rows, "replay": replay,
                "residual_max_abs": (eager.residual.float() - native.residual.float()).abs().max().item(),
                "residual_nonmatching": residual_diff,
                "normalized_max_abs": (eager.input.rows.float() - expected.float()).abs().max().item(),
                "graph_bitwise": True,
            })
    return seam_checks


def graph_time(fn):
    import torch

    fn()
    graph = torch.cuda.CUDAGraph()
    nodes = 20
    with torch.cuda.graph(graph):
        for _ in range(nodes):
            fn()
    for _ in range(5):
        graph.replay()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(40):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / (nodes * 40)


def verify_model_io(model_path, index, config, norm_factory, timing, *, target_verify=False):
    from contextlib import nullcontext
    from unittest.mock import patch

    import torch
    from safetensors import safe_open
    from sglang.kernels.ops.layernorm.mhc import hc_combine
    from sglang.srt.layers import vocab_parallel_embedding as vocab
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4 as native

    from sgl_amd_mono_0518 import deepseek_v41_flydsl as hooks
    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_output import project_dense_bf16

    class Embedding(SimpleNamespace):
        def __call__(self, ids):
            return vocab.VocabParallelEmbedding._embed_local_shard(self, ids)

    def read_slice(name, begin, end):
        with safe_open(model_path / index[name], framework="pt", device="cpu") as shard:
            return shard.get_slice(name)[begin:end].cuda()

    vocab_size = config["vocab_size"]
    norm = norm_factory(5120, eps=config["rms_norm_eps"]).to(device="cuda", dtype=torch.bfloat16)
    norm.weight.copy_(read_slice("norm.weight", 0, 5120))
    processor = SimpleNamespace(rl_on_policy_target=None, use_fp32_lm_head=False)
    parallel = SimpleNamespace(attn_dp_size=1, tp_group=None)
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE)
    transport = SimpleNamespace(capture_rows=(6, 12), verify_width=6, ranks=8)
    layouts = ((0, 1),) if target_verify else ((0, 8), (7, 8), (0, 1))
    checks = []
    for rank, tp_size in layouts:
        width = vocab_size // tp_size
        begin, end = rank * width, (rank + 1) * width
        embed = Embedding(
            weight=read_slice("embed.weight", begin, end), tp_size=tp_size, output_dtype=None,
            quant_method=vocab.UnquantizedEmbeddingMethod(),
            shard_indices=SimpleNamespace(
                org_vocab_start_index=begin, org_vocab_end_index=end,
                num_org_elements=width, num_added_elements=0,
            ),
        )
        head = SimpleNamespace(weight=read_slice("head.weight", begin, end))
        for rows in ((6, 12) if target_verify else (1, 2)):
            ids = torch.empty(rows, dtype=torch.long, device="cuda")
            positions = torch.arange(rows, device=ids.device)
            pre = torch.empty((rows, 4), dtype=torch.float32, device=ids.device)

            def forward_layers(actual_positions, streams, actual_batch, local_ids, global_ids, capture, aux, layers):
                assert actual_positions is positions and actual_batch is batch
                assert local_ids is ids and global_ids is ids and not capture and aux == [] and layers is None
                if not target_verify:
                    assert hooks._decode_ep_transport.get() is ordinary_transport
                return streams, pre, None

            ordinary_transport = SimpleNamespace(verify_width=0) if not target_verify else None
            model = SimpleNamespace(
                config=SimpleNamespace(model_type="deepseek_v41"),
                embed_tokens=embed, lm_head=head, norm=norm,
                pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1),
                hc_mult=4, hc_pre_from_prev_sublayer=True, dspark_layers_to_capture=None,
                start_layer=0, end_layer=40, _can_run_tbo=lambda _: False,
                _forward_layers_hc_pre_from_prev=forward_layers, capture_aux_hidden_states=False,
                _dsv41_flydsl_ep_transport=ordinary_transport,
                logits_processor=lambda _ids, x, weight, *_args, **_kw: (
                    LogitsProcessor._compute_lm_head(processor, x, weight)
                ),
            )

            model.model = model
            if target_verify:
                model._dsv41_flydsl_ep_transport = transport
                batch.global_num_tokens_cpu = [rows] * transport.ranks
                batch.attn_cp_metadata = None

            def run():
                body = native.DeepseekV4Model.forward(model, ids, positions, batch, None)
                logits = native.DeepseekV4ForCausalLM.logits_from_body_output(model, ids, body, batch)
                return *body, logits

            for fp32 in (False, True):
                processor.use_fp32_lm_head = fp32
                graph = torch.cuda.CUDAGraph()
                for sample in range(3):
                    host_ids = [begin + 13 + sample * 113 + j * 671 for j in range(rows)]
                    if tp_size > 1 and sample == 1:
                        host_ids[-1] = end % vocab_size
                    ids.copy_(torch.tensor(host_ids))
                    pre.uniform_(0.05, 0.75)
                    local = (ids >= begin) & (ids < end)
                    safe_ids = torch.where(local, ids - begin, 0)
                    streams = embed.weight[safe_ids].masked_fill(~local[:, None], 0)
                    streams = streams.unsqueeze(1).expand(-1, 4, -1).contiguous()
                    expected = norm(hc_combine(streams.flatten(1).float(), pre, 4, torch.bfloat16))
                    with (
                        patch.object(native, "get_parallel", return_value=parallel),
                        patch.object(native, "get_attn_backend", return_value=None),
                        patch.object(native, "dsa_use_prefill_cp", return_value=False),
                        patch.object(native, "is_cp_v2_active", return_value=False),
                        patch.object(vocab, "get_parallel", return_value=parallel),
                        patch.object(vocab, "use_symmetric_memory", side_effect=lambda *_a, **_k: nullcontext()),
                        patch.object(vocab, "is_allocation_symmetric", return_value=False),
                    ):
                        with patch.object(hooks, "_target_verify_transport", return_value=transport if target_verify else None):
                            eager = run()
                        if sample == 0:
                            with torch.cuda.graph(graph):
                                captured = run()
                    graph.replay()
                    assert all(torch.equal(a, b) for a, b in zip(captured, eager))
                    assert torch.equal(eager[1], streams.flatten(1))
                    torch.testing.assert_close(eager[0], expected, rtol=0.008, atol=0.002)
                    reference = LogitsProcessor._compute_lm_head(processor, eager[0], head)
                    diff = (eager[2].float() - reference.float()).abs()
                    nrmse = diff.norm().item() / max(reference.float().norm().item(), 1.0)
                    assert nrmse < 0.001, (tp_size, rank, rows, fp32, nrmse)
                    assert torch.equal(eager[2].argmax(-1), reference.argmax(-1))
                    checks.append({
                        "tp": tp_size, "rank": rank, "rows": rows, "fp32": fp32, "sample": sample,
                        "norm_max_abs": (eager[0].float() - expected.float()).abs().max().item(),
                        "logits_nrmse": nrmse, "logits_max_abs": diff.max().item(), "graph_bitwise": True,
                    })
                if timing:
                    checks[-1]["native_head_us"] = graph_time(
                        lambda: LogitsProcessor._compute_lm_head(processor, expected, head)
                    )
                    checks[-1]["flydsl_head_us"] = graph_time(
                        lambda: project_dense_bf16(expected, head.weight, output_fp32=fp32)
                    )
    stages = [("BF16 vocabulary embedding", 0), ("mHC input broadcast", 0), ("BF16 LM head projection", 0)]
    if target_verify:
        stages.extend((("mHC final combine", 39), ("final RMSNorm", 39)))
    else:
        stages.append(("mHC final combine and RMSNorm", 39))
    stage_prefix = "DSPARK target " if target_verify else ""
    for name, layer in stages:
        assert (stage_prefix + name, layer, True) in _logged, name
    return checks


def verify_router(layer, shard, config, timing, *, target_verify=False, draft=False):
    import torch
    from sglang.srt.layers.moe.topk import (
        _topk_ids_postprocess_torch,
        _zero_topk_weights_padded_region,
        biased_topk_jit_kernel_impl,
        biased_topk_lightop_impl,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models.deepseek_v2 import MoEGate
    from sglang.srt.models.deepseek_v4_mhc import HcState

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    stack = "mtp" if draft else "layers"
    prefix = f"{stack}.{layer.layer_id}.ffn.gate."
    experts, choices = (128, 3) if draft else (384, 6)
    gate = SimpleNamespace(
        weight=shard.get_tensor(prefix + "weight").cuda(),
        is_deepseek_v4=True, tiny_router_gemm_max_tokens=-1,
    )
    bias = shard.get_tensor(prefix + "bias").to(device="cuda", dtype=torch.float32)
    layer.mlp = SimpleNamespace(gate=gate)
    scale = config["routed_scaling_factor"]
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE)
    stage_prefix = ("DSPARK draft " if draft else "DSPARK target ") if target_verify else ""
    results = []
    token_counts = (5, 10) if draft else (6, 12) if target_verify else (1, 2)
    for rows in token_counts:
        x = torch.empty((rows, 5120), device=bias.device, dtype=torch.bfloat16)
        logits = torch.empty((rows, experts), device=bias.device)
        state = HcState(torch.empty((rows, 4, 5120), device=bias.device, dtype=x.dtype))

        def choose(scores, correction=bias):
            select = biased_topk_jit_kernel_impl if draft else biased_topk_lightop_impl
            return select(
                x, scores, correction, choices, True, routed_scaling_factor=scale,
                scoring_func="sqrtsoftplus", sqrtsoftplus_log1p=True, apply_routed_scaling_factor_on_output=True,
            )

        def run():
            return _around_test_layer(
                layer, state, batch, lambda *_: (MoEGate.forward(gate, x), choose(logits)),
                target_verify=target_verify, draft=draft,
            )

        graph = torch.cuda.CUDAGraph()
        for sample in range(36):
            x.normal_(std=(0.0, 0.15, 0.8, 2.0)[sample % 4])
            ref_projected = MoEGate.forward(gate, x)
            logits.copy_(ref_projected)
            ref_weights, ref_ids = choose(logits)
            projected, (weights, ids) = run()
            if sample == 0:
                with torch.cuda.graph(graph):
                    captured_projected, (captured_weights, captured_ids) = run()
            graph.replay()
            assert torch.equal(projected, captured_projected)
            assert torch.equal(weights, captured_weights) and torch.equal(ids, captured_ids)
            assert torch.equal(ids, ref_ids), (layer.layer_id, rows, sample, ref_ids.tolist(), ids.tolist())
            torch.testing.assert_close(weights, ref_weights, rtol=5e-6, atol=2e-7)
            torch.testing.assert_close(projected, ref_projected, rtol=0.008, atol=0.002)
            _, projected_ids = choose(projected)
            results.append({
                "layer": layer.layer_id, "rows": rows, "sample": sample, "graph_bitwise": True,
                "weights_max_abs": (weights - ref_weights).abs().max().item(),
                "projection_max_abs": (projected - ref_projected).abs().max().item(),
                "projection_changed_routes": (~(projected_ids.sort().values == ref_ids.sort().values).all(-1)).sum().item(),
            })
        for name in ("BF16 MoE router projection", f"sqrt-softplus top-{choices}"):
            assert (stage_prefix + name, layer.layer_id, True) in _logged, name
        if timing:
            results[-1]["native_router_us"] = graph_time(lambda: (MoEGate.forward(gate, x), choose(logits)))
            results[-1]["flydsl_router_us"] = graph_time(run)
        count = torch.empty((), device=x.device, dtype=torch.long)
        original_ids = torch.arange(choices * rows, device=x.device, dtype=torch.int32).view(rows, choices)
        original_weights = torch.randn((rows, choices), device=x.device)

        def pad():
            ids, weights = original_ids.clone(), original_weights.clone()
            wide = _topk_ids_postprocess_torch(ids, None, count, True)
            _zero_topk_weights_padded_region(weights, count)
            return ids, wide, weights

        def mono_pad():
            return _around_test_layer(layer, state, batch, lambda *_: pad(), target_verify=target_verify, draft=draft)

        graph = torch.cuda.CUDAGraph()
        for live in range(rows + 1):
            count.fill_(live)
            ids, wide, weights = mono_pad()
            if live == 0:
                with torch.cuda.graph(graph):
                    captured = mono_pad()
            graph.replay()
            assert all(torch.equal(a, b) for a, b in zip((ids, wide, weights), captured))
            assert wide.dtype == torch.long and torch.equal(wide, ids.long())
            assert torch.equal(ids[:live], original_ids[:live]) and (ids[live:] == -1).all()
            assert torch.equal(weights[:live], original_weights[:live]) and (weights[live:] == 0).all()
        for stage in ("MoE route ID padding and cast", "MoE route weight padding"):
            assert (stage_prefix + stage, layer.layer_id, True) in _logged
    return results


def verify_compressor(model_path, index, config, *, target_verify=False):
    import torch
    from safetensors import safe_open
    from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models.deepseek_v4_mhc import HcState

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport, around_layer

    scaling = config["rope_scaling"]
    freqs = precompute_freqs_cis(
        dim=64, seqlen=256, original_seq_len=scaling["original_max_position_embeddings"],
        base=config["compress_rope_theta"], factor=scaling["factor"],
        beta_fast=scaling["beta_fast"], beta_slow=scaling["beta_slow"],
    ).cuda().contiguous()
    results = []
    layout = KVLayout.V4
    draft_len = 6 if target_verify else 1
    capture_rows = (6, 12) if target_verify else (1, 2)
    for layer_id in (2, 20):
        ratio = config["compress_ratios"][layer_id]
        path = f"layers.{layer_id}.attn.compressor."
        comp = DeepseekV41Compressor(5120, 512, ratio, config["rms_norm_eps"], fused_compress=True).cuda().bfloat16()
        with safe_open(model_path / index[path + "wkv.weight"], framework="pt", device="cpu") as shard:
            kv = shard.get_tensor(path + "wkv.weight")
            if ratio == 2:
                comp.wkv_gate.weight.copy_(torch.cat((kv, shard.get_tensor(path + "wgate.weight"))))
            else:
                comp.wkv.weight.copy_(kv)
            comp.norm.weight.copy_(shard.get_tensor(path + "norm.weight"))
        attention = SimpleNamespace(
            compressor=comp, compress_ratio=ratio, layer_id=layer_id, freqs_cis=freqs, indexer=None,
        )
        decoder = SimpleNamespace(self_attn=attention, config=SimpleNamespace(model_type="deepseek_v41"), layer_id=layer_id)
        for rows in capture_rows:
            x = torch.empty((rows, 5120), device="cuda", dtype=torch.bfloat16)
            pos = torch.empty(rows, device=x.device, dtype=torch.long)
            req = torch.arange(rows, device=x.device, dtype=torch.long) // draft_len + 1
            raw = torch.empty_like(pos)
            core = SimpleNamespace(raw_out_loc=raw, c1_out_loc=raw, c2_out_loc=raw)
            batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            state = HcState(torch.empty((rows, 4, 5120), device=x.device, dtype=x.dtype))
            page_size = 16
            ring_size = 8 if target_verify else 4
            saved_ring = torch.randn(((rows // draft_len + 1) * ring_size, 1024), device=x.device)

            def run(mono, cache, ring):
                pool = SimpleNamespace(
                    uniform_fp8=False, get_extra_key_layout=lambda _: layout,
                    get_extra_key_buffer_for_write=lambda _: cache, get_extra_key_page_size=lambda _: page_size,
                    get_attention_compress_states=lambda _: SimpleNamespace(
                        kv_score_buffer=SimpleNamespace(kv_score=ring), ring_size=ring_size,
                    ),
                )
                backend = SimpleNamespace(token_to_kv_pool=pool, forward_metadata=SimpleNamespace(core_metadata=core))
                batch.forward_mode = (ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE) if mono else ForwardMode.EXTEND
                transport = SimpleNamespace(capture_rows=capture_rows, verify_width=draft_len) if target_verify and mono else None
                token = _verify_ep_transport.set(transport)
                try:
                    return around_layer(
                        lambda *_: DeepseekV4AttnBackend._low_ratio_compress_fused(
                            backend, attention, x, req, pos, draft_len=draft_len,
                        ),
                        decoder, pos, state, req, batch,
                    )
                finally:
                    _verify_ep_transport.reset(token)

            cache = torch.empty((7, layout.page_bytes(page_size)), dtype=torch.uint8, device=x.device)
            native_cache, graph_cache = torch.empty_like(cache), torch.empty_like(cache)
            ring, native_ring, graph_ring = (torch.empty_like(saved_ring) for _ in range(3))
            graph = torch.cuda.CUDAGraph()
            for sample in range(12):
                x.normal_(std=(0.0, 0.2, 1.0)[sample % 3])
                if target_verify:
                    positions = [sample + j % draft_len + 2 * (j // draft_len) for j in range(rows)]
                    locations = [16 + pos_i + 64 * (j // draft_len) for j, pos_i in enumerate(positions)]
                    if sample in (0, 7) and rows == 12:
                        locations[-draft_len:] = [0] * draft_len
                else:
                    positions = [sample + j * 5 for j in range(rows)]
                    locations = [ratio * ((sample * 7) % 33 + 16 + j * 42) + (positions[j] & 1) for j in range(rows)]
                    if sample == 0:
                        locations[-1] = 0
                pos.copy_(torch.tensor(positions))
                raw.copy_(torch.tensor(locations))
                saved_ring.normal_()
                for dest, target in ((cache, ring), (native_cache, native_ring), (graph_cache, graph_ring)):
                    dest.fill_(37)
                    target.copy_(saved_ring)
                run(False, native_cache, native_ring)
                run(True, cache, ring)
                if sample == 0:
                    with torch.cuda.graph(graph):
                        run(True, graph_cache, graph_ring)
                graph.replay()
                assert torch.equal(cache, graph_cache) and torch.equal(ring, graph_ring)
                changed_bytes = (cache != native_cache).sum().item()
                torch.testing.assert_close(ring, native_ring, rtol=0.008, atol=0.002)
                assert changed_bytes <= 8 * rows, (layer_id, rows, sample, changed_bytes)
                results.append({
                    "layer": layer_id, "ratio": ratio, "rows": rows, "sample": sample, "graph_bitwise": True,
                    "cache_changed_bytes": changed_bytes,
                    "ring_max_abs": (ring - native_ring).abs().max().item(),
                })
        stage = f"C{ratio} projection, pooling and KV store"
        assert (f"DSPARK target {stage}" if target_verify else stage, layer_id, True) in _logged
    return results


def verify_shared(layer, shard, scheme, state, *, target_verify=False):
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, maybe_fuse_routed_scale_and_shared_add, silu_and_mul_clamp

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    prefix = f"layers.{layer.layer_id}.ffn.shared_experts."
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE)
    stage_prefix = "DSPARK target " if target_verify else ""
    token_counts = (6, 12) if target_verify else (1, 2)
    results = []

    def _state_for(x):
        return SimpleNamespace(streams=state.streams[:x.shape[0]]) if target_verify else state
    for inner, rank in (((2304, 0),) if target_verify else ((288, 0), (288, 7), (2304, 0))):
        lo, hi = rank * inner, (rank + 1) * inner
        w13 = torch.cat([shard.get_slice(prefix + f"w{i}.weight")[lo:hi] for i in (1, 3)]).cuda().t()
        s13 = torch.cat([shard.get_slice(prefix + f"w{i}.weight_scale")[lo:hi] for i in (1, 3)]).cuda()
        w2 = shard.get_slice(prefix + "w2.weight")[:, lo:hi].contiguous().cuda().t()
        s2 = shard.get_tensor(prefix + "w2.weight_scale").cuda()
        shared = SimpleNamespace(
            gate_up_proj=Projection(
                scheme=scheme, weight=w13, weight_scale=s13, output_size_per_partition=2 * inner,
                bias=None, gather_output=False,
            ),
            down_proj=Projection(scheme=scheme, weight=w2, weight_scale=s2, input_size_per_partition=inner),
            swiglu_limit=10.0, use_fused_clamp_act_mul=False,
        )
        experts = SimpleNamespace(is_hcu_w4a8_triton_converted=True, quant_method=None)
        layer.mlp = SimpleNamespace(shared_experts=shared, experts=experts)
        x = torch.empty((token_counts[0], 5120), device="cuda", dtype=torch.bfloat16)
        down_in = torch.empty((token_counts[0], inner), device="cuda", dtype=torch.bfloat16)

        def project():
            gate_up = shared.gate_up_proj(x)[0]
            act = torch.empty_like(down_in)
            silu_and_mul_clamp(gate_up, act, 10.0)
            routed = shared.down_proj(down_in)[0]
            merged = maybe_fuse_routed_scale_and_shared_add(experts, routed.clone(), x, 1.5)
            return gate_up, routed, act, merged

        def run():
            return _around_test_layer(layer, _state_for(x), batch, lambda *_: project(), target_verify=target_verify)

        graph = torch.cuda.CUDAGraph()
        for sample, amplitude in enumerate((0.0, 0.1, 1.0, 4.0, 10.0)):
            x.normal_(std=amplitude)
            down_in.normal_(std=amplitude)
            expected = project()
            candidate = run()
            if sample == 0:
                with torch.cuda.graph(graph):
                    captured = run()
                for stage in ("W8A8 shared gate/up", "W8A8 shared down",
                              "shared expert clamped SwiGLU", "routed and shared expert add"):
                    assert (stage_prefix + stage, layer.layer_id, True) in _logged
            graph.replay()
            for field, (reference, eager, result) in enumerate(zip(expected, candidate, captured)):
                if field == 2:
                    torch.testing.assert_close(eager, reference, rtol=0.008, atol=0.002)
                else:
                    assert torch.equal(reference.view(torch.int16), eager.view(torch.int16))
                assert torch.equal(eager.view(torch.int16), result.view(torch.int16))
            results.append({"layer": layer.layer_id, "inner": inner, "rank": rank, "amplitude": amplitude})
        for rows in token_counts:
            rows_x = torch.empty((rows, 5120), device=x.device, dtype=x.dtype)
            activation = torch.empty((rows, inner), device=x.device, dtype=x.dtype)

            def fused():
                return _around_test_layer(
                    layer, _state_for(rows_x), batch, lambda *_: DeepseekV2MLP.forward(shared, rows_x),
                    target_verify=target_verify,
                )

            graph = torch.cuda.CUDAGraph()
            for sample, amp in enumerate((0.0, 0.2, 2.0)):
                rows_x.normal_(std=amp)
                gu = shared.gate_up_proj(rows_x)[0]
                silu_and_mul_clamp(gu, activation, 10.0)
                expected = shared.down_proj(activation)[0]
                eager = fused()
                if sample == 0:
                    with torch.cuda.graph(graph):
                        captured = fused()
                    assert (stage_prefix + "fused shared gate/up and SwiGLU", layer.layer_id, True) in _logged
                graph.replay()
                assert torch.equal(eager, captured)
                difference = (eager.float() - expected.float()).abs()
                nrmse = difference.norm().item() / max(1.0, expected.float().norm().item())
                assert nrmse < 0.003, (layer.layer_id, inner, rank, rows, amp, nrmse)
                results.append({
                    "layer": layer.layer_id, "inner": inner, "rank": rank, "rows": rows, "fused": True,
                    "amplitude": amp, "nrmse": nrmse, "graph_bitwise": True,
                })
    return results


def verify_deepep_epilogue(*, draft=False):
    from unittest.mock import patch

    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v2 as native
    from sglang.srt.models.deepseek_v4_mhc import HcState

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    class Gate(SimpleNamespace):
        def __call__(self, hidden_states, *, forward_batch):
            return hidden_states

    class Experts(SimpleNamespace):
        def __call__(self, *, hidden_states, topk_output):
            assert topk_output is hidden_states
            return hidden_states.clone()

    results = []

    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY if draft else ForwardMode.DECODE, moe_num_token_non_padded=lambda: None,
    )
    gate = Gate(e_score_correction_bias_vl=None)
    device = torch.device("cuda")
    for rows in ((5, 10) if draft else (1, 2)):
        x = torch.empty((rows, 5120), device=device, dtype=torch.bfloat16)
        shared = torch.empty_like(x)
        state = HcState(torch.empty((rows, 4, 5120), device=device, dtype=x.dtype))
        for side_stream in (None, torch.cuda.Stream()):
            for fused in (False, True):
                experts = Experts(use_hcu_w4a8_reference=True, should_fuse_routed_scaling_factor_in_topk=fused)
                moe = SimpleNamespace(
                    gate=gate, experts=experts, num_fused_shared_experts=0, is_nextn=draft, is_hash=False,
                    _fuse_shared_experts_inside_sbo=False, alt_stream=side_stream, routed_scaling_factor=1.5,
                    topk=lambda _x, logits, **_: logits, shared_experts=object(), layer_id=0,
                    _forward_shared_experts=lambda _: shared.clone(),
                )
                layer = SimpleNamespace(mlp=moe, config=SimpleNamespace(model_type="deepseek_v41"), layer_id=0)

                def run():
                    return native.DeepseekV2MoE.forward_deepep(moe, x, batch)

                def candidate():
                    return _around_test_layer(layer, state, batch, lambda *_: run(), target_verify=draft, draft=draft)

                marker = (("DSPARK draft " if draft else "") + "routed and shared expert add", 0, True)
                _logged.discard(marker)
                graph = torch.cuda.CUDAGraph()
                with patch.object(native.ExpertLocationDispatchInfo, "init_new", return_value=None):
                    for sample, amplitude in enumerate((0.1, 1.0, 8.0)):
                        x.normal_(std=amplitude)
                        shared.normal_(std=amplitude)
                        expected = run()
                        eager = candidate()
                        if sample == 0:
                            with torch.cuda.graph(graph):
                                captured = candidate()
                            assert marker in _logged
                        graph.replay()
                        assert torch.equal(captured, eager) and torch.equal(eager, expected)
                        results.append({"rows": rows, "side_stream": side_stream is not None, "scale_in_topk": fused})
    return results


def verify_indexer(layer, shard, scheme, state, *, target_verify=False):
    import torch
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import quantize_fp4_indexer_tensor, store_fp4_index_k_cache
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
        index_k_norm_rope_pack_store,
        index_q_rope_pack_weights,
    )
    from sglang.srt.layers.attention import deepseek_v4_backend
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport, around_layer

    class WeightProjection(SimpleNamespace):
        def __call__(self, x):
            return torch.nn.functional.linear(x, self.weight), None

    prefix = f"layers.{layer.layer_id}.attn.indexer."
    indexer = SimpleNamespace(
        n_local_heads=32, n_heads=32, index_head_dim=128, weights_proj_small_max_m=-1,
        head_weight_scale=1.0 / 64, uses_candidates=False, is_candidate_source=True,
        wq_b=Projection(
            scheme=scheme, weight=shard.get_tensor(prefix + "wq_b.weight").cuda().t(),
            weight_scale=shard.get_tensor(prefix + "wq_b.weight_scale").cuda(),
        ),
        weights_proj=WeightProjection(weight=shard.get_tensor(prefix + "weights_proj.weight").cuda()),
    )
    indexer.head_weights_raw = MethodType(DeepseekV41Indexer.head_weights_raw, indexer)
    layer.self_attn.indexer = indexer
    mode = ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE
    batch = SimpleNamespace(forward_mode=mode)
    row_width = 6 if target_verify else 1
    stage_prefix = "DSPARK target " if target_verify else ""
    token_counts = (6, 12) if target_verify else (1, 2)

    def candidate_call(call, positions=None):
        if not target_verify:
            return around_layer(call, layer, positions, state, None, batch)
        live_state = SimpleNamespace(streams=state.streams[:rows])
        token = _verify_ep_transport.set(SimpleNamespace(capture_rows=token_counts, verify_width=row_width))
        try:
            return around_layer(call, layer, positions, live_state, None, batch)
        finally:
            _verify_ep_transport.reset(token)
    results = []
    width, page_size = 4096, 64
    slots = torch.arange(width, device="cuda", dtype=torch.int64)
    kv = torch.empty((width // page_size, page_size * 68), device="cuda", dtype=torch.uint8)
    latent = torch.randn((width, 512), device="cuda", dtype=torch.bfloat16)
    k_weight = shard.get_tensor(prefix + "wk.weight").cuda()
    k_norm = shard.get_tensor(prefix + "k_norm.weight").cuda()
    indexer.wk = torch.nn.Linear(512, 128, bias=False, device=k_weight.device, dtype=k_weight.dtype)
    indexer.wk.weight.copy_(k_weight)
    keys = torch.nn.functional.linear(latent, k_weight)
    store_fp4_index_k_cache(keys, kv, slots, page_size=page_size, rne=True)
    angle = torch.randn((512, 32), device=keys.device)
    freqs = torch.stack((angle.cos(), angle.sin()), dim=-1).flatten(1)
    for rows in token_counts:
        x = torch.empty((rows, 5120), device="cuda", dtype=torch.bfloat16)
        q = torch.empty((rows, 1280), device="cuda", dtype=torch.bfloat16)

        def run():
            return indexer.wq_b(q)[0], DeepseekV41Indexer.head_weights_raw(indexer, x)

        def mono():
            return candidate_call(lambda *_: run())

        graph = torch.cuda.CUDAGraph()
        for n, amp in enumerate((0.0, 0.1, 0.5, 1.0, 5.0)):
            x.normal_(std=amp)
            q.normal_(std=amp)
            native_q, native_weight = run()
            eager_q, eager_weight = mono()
            if n == 0:
                with torch.cuda.graph(graph):
                    graph_q, graph_weight = mono()
                for stage in ("W8A8 indexer query expansion", "BF16 indexer head weights"):
                    assert (stage_prefix + stage, layer.layer_id, True) in _logged
            graph.replay()
            assert torch.equal(eager_q, graph_q) and torch.equal(eager_weight, graph_weight)
            assert torch.equal(eager_q, native_q)
            torch.testing.assert_close(eager_weight, native_weight, rtol=0.008, atol=0.002)
            results.append({"layer": layer.layer_id, "rows": rows, "amplitude": amp})
        positions = torch.empty(rows, dtype=torch.long, device=q.device)
        locations = torch.empty_like(positions)
        new_latent = torch.empty((rows, 512), device=q.device, dtype=torch.bfloat16)
        query = eager_q.view(rows, 32, 128)
        page = torch.empty((2, page_size * 68), dtype=torch.uint8, device=q.device)
        reference_page, graph_page = torch.empty_like(page), torch.empty_like(page)
        ratio = 2 if layer.layer_id < 20 else 1

        def pack(cache):
            key = DeepseekV41Indexer.forward_wk(indexer, new_latent)
            index_k_norm_rope_pack_store(key, k_norm, 1e-20, freqs, positions, locations, cache, ratio=ratio)
            return index_q_rope_pack_weights(query, freqs, positions, eager_weight, 1.0 / 64)

        def mono_pack(cache):
            return candidate_call(lambda *_: pack(cache))

        graph = torch.cuda.CUDAGraph()
        for sample in range(8):
            positions.copy_(torch.arange(rows) + 3 * sample)
            locations.copy_(torch.arange(rows) + (0 if sample == 0 else 60 + sample))
            new_latent.normal_(std=(0.0, 0.15, 1.0)[sample % 3])
            query.normal_(std=(0.0, 0.1, 3.0)[sample % 3])
            for cache_view in (page, reference_page, graph_page):
                cache_view.fill_(37)
            reference = pack(reference_page)
            candidate = mono_pack(page)
            if sample == 0:
                with torch.cuda.graph(graph):
                    captured = mono_pack(graph_page)
                for stage in ("BF16 indexer key projection", "indexer Q RoPE and FP4 pack",
                              "indexer K norm, RoPE and FP4 store"):
                    assert (stage_prefix + stage, layer.layer_id, True) in _logged
            graph.replay()
            assert all(torch.equal(a, b) for a, b in zip(candidate, captured))
            assert all(torch.equal(a, b) for a, b in zip(reference, candidate)), (layer.layer_id, rows, sample)
            assert torch.equal(page, graph_page)
            changed_bytes = (page != reference_page).sum().item()
            assert changed_bytes <= 4 * rows, (layer.layer_id, rows, sample, changed_bytes)
            results.append({
                "layer": layer.layer_id, "rows": rows, "pack_sample": sample,
                "cache_changed_bytes": changed_bytes, "query_pack_bitwise": True, "graph_bitwise": True,
            })
        q_values, q_scales = quantize_fp4_indexer_tensor(eager_q.view(-1, 128), rne=True)
        packed = q_values.view(rows, 1, 32, 64), q_scales.view(rows, 1, 32)
        weights = eager_weight.float()
        lens = torch.zeros(rows, device="cuda", dtype=torch.int32)
        table = torch.empty((rows, width // page_size), device="cuda", dtype=torch.int32)
        cache = kv.view(-1, page_size, 1, 68)

        def score():
            return deepseek_v4_backend.deep_gemm_fp4_paged_mqa_logits(
                packed, cache, weights, lens, table, None, width, rows_per_request=row_width,
            )

        def candidate_score():
            return candidate_call(lambda *_: score())

        graph = torch.cuda.CUDAGraph()
        for sample, length in enumerate((0, 17, 511, 513, 1037, 4096)):
            live_lengths = [
                max(length // (row // row_width + 1) - (row_width - 1 - row % row_width), 0)
                for row in range(rows)
            ]
            for start in range(0, rows, row_width):
                table[start:start + row_width].copy_(torch.randperm(width // page_size, device=q.device))
            lens.copy_(torch.tensor(live_lengths, dtype=lens.dtype))
            native = score()
            candidate = candidate_score()
            if sample == 0:
                with torch.cuda.graph(graph):
                    captured = candidate_score()
                assert (stage_prefix + "paged FP4 index scores", layer.layer_id, True) in _logged
            graph.replay()
            assert torch.equal(captured, candidate)
            visible = slots[None, :] < lens[:, None]
            expected = native[visible]
            error = (candidate[visible] - expected).norm() / expected.norm().clamp_min(1e-10)
            assert error < 1e-5, (layer.layer_id, rows, length, error)
            for row in range(rows):
                live = live_lengths[row]
                selected = min(live, 512)
                native_ids = native[row, :live].topk(selected).indices.sort().values
                candidate_ids = candidate[row, :live].topk(selected).indices.sort().values
                assert torch.equal(candidate_ids, native_ids), (layer.layer_id, rows, length, row)
            results.append({"layer": layer.layer_id, "rows": rows, "index_length": length, "nrmse": error.item()})
        topk_input = torch.empty((rows, width + 4), device=q.device)[:, :width]
        page_out = torch.empty((rows, 512), device=q.device, dtype=torch.int32)
        raw_out = torch.empty_like(page_out)
        page_ref, raw_ref = torch.empty_like(page_out), torch.empty_like(raw_out)
        page_graph, raw_graph = torch.empty_like(page_out), torch.empty_like(raw_out)
        metadata = SimpleNamespace(
            compressed_seq_lens=lens, page_table=table, compressed_page_size=page_size, use_topk_v2=False,
        )

        def select(paged, raw_ids):
            deepseek_v4_backend.topk_transform_paged_from_metadata(topk_input, metadata, paged, raw_ids)

        def mono_select(paged, raw_ids):
            return candidate_call(lambda *_: select(paged, raw_ids))

        graph = torch.cuda.CUDAGraph()
        for sample, length in enumerate((0, 17, 511, 512, 513, 1023, 4096, 4096)):
            live_lengths = [length // (row + 1) for row in range(rows)]
            for row in range(rows):
                lens[row] = live_lengths[row]
                topk_input[row].copy_(torch.randperm(width, device=q.device) - width // 2)
            if sample == 7:
                topk_input.zero_()
            select(page_ref, raw_ref)
            mono_select(page_out, raw_out)
            if sample == 0:
                with torch.cuda.graph(graph):
                    mono_select(page_graph, raw_graph)
                assert (stage_prefix + "paged indexer top-512", layer.layer_id, True) in _logged
            graph.replay()
            assert torch.equal(page_out, page_graph) and torch.equal(raw_out, raw_graph)
            for row in range(rows):
                live = live_lengths[row]
                picked = min(live, 512)
                logical = raw_out[row, :picked].long()
                if sample == 7:
                    assert torch.equal(logical, torch.arange(picked, device=q.device))
                else:
                    assert torch.equal(raw_out[row].sort().values, raw_ref[row].sort().values)
                assert torch.equal(
                    page_out[row, :picked], table[row, logical // page_size] * page_size + logical % page_size,
                )
                assert (raw_out[row, picked:] == -1).all() and (page_out[row, picked:] == -1).all()
            results.append({
                "layer": layer.layer_id, "rows": rows, "topk_length": length, "tied": sample == 7,
                "graph_bitwise": True,
            })
        layer.config.max_position_embeddings = 4096
        layer.config.candidate_block_size = 8
        layer.config.candidate_topk_blocks = 2048
        attn = layer.self_attn
        attn.layer_id, attn.compress_ratio = layer.layer_id, ratio
        attn.freqs_cis = torch.view_as_complex(freqs.view(-1, 32, 2))
        metadata.deep_gemm_metadata, metadata.max_compressed_seq_len, metadata.rows_per_request = None, width, row_width
        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(get_index_k_with_scale_buffer=lambda _: kv),
            forward_metadata=SimpleNamespace(
                c1_indexer_metadata=metadata, c2_indexer_metadata=metadata,
                core_metadata=SimpleNamespace(
                    sparse_page_indices=lambda _: page_out, sparse_raw_indices=lambda _: raw_out,
                ),
            ),
        )

        request = torch.arange(rows, device=q.device, dtype=torch.int32) // row_width if target_verify else None

        def source_decode():
            return candidate_call(
                lambda *_: deepseek_v4_backend.DeepseekV4AttnBackend._low_ratio_index_topk_decode(
                    backend, attn, x, q, positions, request,
                ),
                positions,
            )

        markers = {(stage_prefix + stage, layer.layer_id, True) for stage in (
            "indexer Q RoPE and FP4 pack", "paged FP4 index scores", "paged indexer top-512",
        )}
        _logged.difference_update(markers)
        lens.fill_(513)
        source_decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            source_decode()
        graph.replay()
        assert markers <= _logged
        assert (raw_out >= 0).all()
        results.append({"layer": layer.layer_id, "rows": rows, "source_decode_capture": True})
    return results


def verify_engram(table, layer_id, shard, config, scheme, timing, *, target_verify=False):
    import torch
    from sglang.srt.layers.engram import Engram, EngramEmbedding, engram_gate
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_engram import gate

    prefix = f"layers.{layer_id}.engram."
    start = config["engram_num_embeddings"][table] // 2
    rows = 96
    stop = start + rows
    lookup_weight = shard.get_slice(prefix + "embed.weight")[start:stop].cuda()
    lookup_scale = shard.get_slice(prefix + "embed.scale")[start:stop].cuda()
    projection = Projection(
        scheme=scheme,
        weight=shard.get_tensor(prefix + "wkv.weight").cuda().t(),
        weight_scale=shard.get_tensor(prefix + "wkv.weight_scale").cuda(),
    )

    class Embedding(SimpleNamespace):
        def _table_ptrs(self):
            return self.weight.data_ptr(), self.scale.data_ptr()

        def _empty(self, ids):
            return EngramEmbedding._empty(self, ids)

        def __call__(self, ids, _batch, *, cp_all_tokens=False):
            return EngramEmbedding._owned_rows(self, ids)

    embed = Embedding(
        weight=lookup_weight, scale=lookup_scale, host_table=None,
        dim=256, rows=rows, row_start=start,
    )

    engram = SimpleNamespace(
        embed=embed, wkv=projection, layer_hash_index=table, eps=config["rms_norm_eps"], clamp_value=1e-6,
        q_weight=shard.get_tensor(prefix + "q_weight").cuda(), k_weight=shard.get_tensor(prefix + "k_weight").cuda(),
    )
    decode = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE)
    transport = SimpleNamespace(capture_rows=(6, 12), verify_width=6)
    stage_prefix = "DSPARK target " if target_verify else ""
    prefill = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    checks = []
    for batch_size in (transport.capture_rows if target_verify else (1, 2)):
        x = torch.empty((batch_size, 4, 5120), dtype=torch.bfloat16, device="cuda")
        ids = torch.empty((batch_size, 24), dtype=torch.int64, device=x.device)

        def run():
            token = _verify_ep_transport.set(transport if target_verify else None)
            try:
                return Engram.forward(engram, x, ids, decode)
            finally:
                _verify_ep_transport.reset(token)

        def native():
            return Engram.forward(engram, x, ids, prefill)

        graph = torch.cuda.CUDAGraph()
        start_case = len(checks)
        for sample, amplitude in enumerate((0.0, 0.1, 1.0, 4.0, 10.0)):
            x.normal_(std=amplitude)
            ids.random_(start, stop)
            expected = native()
            eager = run()
            if sample == 0:
                stages = [(stage_prefix + stage, table, True) for stage in ("FP8 Engram gather", "W8A8 Engram projection", "Engram gate")]
                _logged.difference_update(stages)
                with torch.cuda.graph(graph):
                    captured = run()
                assert all(stage in _logged for stage in stages)
            graph.replay()
            assert torch.equal(eager.view(torch.int16), captured.view(torch.int16))
            torch.testing.assert_close(eager, expected, rtol=0.008, atol=0.002)
            error = eager.float() - expected.float()
            checks.append({
                "layer": layer_id, "batch": batch_size, "amplitude": amplitude,
                "native_bitwise": torch.equal(eager.view(torch.int16), expected.view(torch.int16)),
                "graph_bitwise": True, "max_abs": error.abs().max().item(),
                "nrmse": (error.norm() / expected.float().norm().clamp_min(1e-12)).item(),
            })
        if timing:
            kv = projection(embed(ids, prefill).flatten(-2))[0]
            gate_args = x, kv, engram.q_weight, engram.k_weight, engram.eps, engram.clamp_value
            checks[start_case].update(
                native_graph_us=graph_time(native), flydsl_graph_us=graph_time(run),
                native_gate_us=graph_time(lambda: engram_gate(*gate_args)),
                flydsl_gate_us=graph_time(lambda: gate(*gate_args)),
            )
    return checks


def verify_engram_hash(config, *, target_verify=False):
    import torch
    from sglang.kernels.ops.embeddings.engram_hash import (
        MODE_VERIFY, engram_commit_history, engram_hash_ids, engram_hash_ids_and_commit,
    )
    from sglang.srt.layers.engram import EngramHasher, EngramLayout, compute_hash_multipliers
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, _verify_ep_transport

    layout = EngramLayout.from_config(SimpleNamespace(**config))
    primes = torch.tensor(layout.primes, dtype=torch.int64, device="cuda")
    flat = primes.flatten(1)
    offsets = torch.cat((torch.zeros_like(flat[:, :1]), flat[:, :-1].cumsum(1)), dim=1)
    vocab_size = config["vocab_size"]
    compressed_size = config["engram_compressed_vocab_size"]
    mapping = torch.randint(compressed_size, (vocab_size,), device=primes.device, dtype=torch.long)
    multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, compressed_size).cuda()
    checks = []
    transport = SimpleNamespace(capture_rows=(6, 12), verify_width=6)
    block = transport.verify_width if target_verify else 1
    mode = ForwardMode.TARGET_VERIFY if target_verify else ForwardMode.DECODE
    for rows in (transport.capture_rows if target_verify else (1, 2)):
        ids = torch.empty(rows, device=primes.device, dtype=torch.long)
        pinned_slots = torch.arange(1, rows // block + 1, device=ids.device, dtype=torch.long)
        locations = torch.empty_like(ids)
        positions = torch.empty_like(ids)
        history = torch.empty((5, 3), device=ids.device, dtype=torch.int32)
        native_history, graph_history = torch.empty_like(history), torch.empty_like(history)

        def run(hist):
            hasher = SimpleNamespace(
                image_token_id=None, max_ngram_size=4, history=hist, multipliers=multipliers,
                token_map=mapping, primes=primes, offsets=offsets, pad_id=2,
            )
            batch = SimpleNamespace(
                forward_mode=mode, positions=positions, req_pool_indices=pinned_slots,
                out_cache_loc=locations, spec_info=SimpleNamespace(draft_token_num=block),
            )
            token = _verify_ep_transport.set(transport if target_verify else None)
            try:
                return EngramHasher.forward(hasher, ids, batch)
            finally:
                _verify_ep_transport.reset(token)

        graph = torch.cuda.CUDAGraph()
        if target_verify:
            verify_ids = ids.view(-1, block)
            commit_lengths = torch.empty_like(pinned_slots, dtype=torch.int32)
            hasher = SimpleNamespace(history=graph_history, image_token_id=None, max_ngram_size=4)
            commit_graph = torch.cuda.CUDAGraph()
        for sample in range(12):
            ids.random_(vocab_size)
            positions.copy_(torch.arange(sample, sample + rows))
            locations.fill_(17)
            if sample in (0, 10):
                locations[-1] = 0
            history.random_(vocab_size)
            native_history.copy_(history)
            graph_history.copy_(history)
            if target_verify:
                expected, _ = engram_hash_ids(
                    ids, positions, mode=MODE_VERIFY, history=native_history, req_slots=pinned_slots,
                    token_map=mapping, multipliers=multipliers, primes=primes, offsets=offsets,
                    pad_id=2, num_real=rows, block=block,
                )
            else:
                expected = engram_hash_ids_and_commit(
                    ids, positions, history=native_history, req_slots=pinned_slots, out_cache_loc=locations,
                    token_map=mapping, multipliers=multipliers, primes=primes, offsets=offsets, pad_id=2,
                )
            eager = run(history)
            if sample == 0:
                with torch.cuda.graph(graph):
                    captured = run(graph_history)
            graph.replay()
            assert torch.equal(eager, expected) and torch.equal(eager, captured)
            assert torch.equal(history, native_history) and torch.equal(history, graph_history)
            if target_verify:
                commit_lengths.copy_((torch.arange(pinned_slots.numel()) + sample) % (block + 1))
                engram_commit_history(native_history, verify_ids, pinned_slots, commit_lengths)
                if sample == 0:
                    with torch.cuda.graph(commit_graph):
                        EngramHasher.commit_after_verify(hasher, verify_ids, pinned_slots, commit_lengths)
                commit_graph.replay()
                assert torch.equal(native_history, graph_history)
            checks.append({"rows": rows, "sample": sample, "hash_history_bitwise": True})
    stage = "DSPARK target Engram ngram hash" if target_verify else "Engram ngram hash and history update"
    assert (stage, 0, True) in _logged
    if target_verify:
        assert ("DSPARK target Engram accepted history update", 0, True) in _logged
    return checks


def verify_greedy_sampler():
    import torch
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    class Sample(SimpleNamespace):
        def __call__(self, *args):
            return Sampler.forward(self, *args)

    def compute_logprobs(values, _top, _tokens, _chosen):
        return SimpleNamespace(write_output_to=lambda target: setattr(target, "logprobs", values))

    sampler = Sample(
        enable_deterministic=False, _preprocess_logits=lambda x, _: x,
        output_logprob_processor=SimpleNamespace(compute_logprobs=compute_logprobs),
        _sync_token_ids_across_tp=lambda *_: None,
    )
    model = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="deepseek_v41")),
        sampler=sampler, sampling_observer=None, _preprocess_logits=lambda *_: None,
        ngram_embedding_manager=SimpleNamespace(update_after_decode=lambda **_: None),
    )
    cases = []
    for rows in (1, 2):
        logits = torch.empty((rows, 129280), device="cuda")
        for with_probs in (False, True):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.DECODE, return_logprob=with_probs,
                sampling_info=SimpleNamespace(is_all_greedy=True, return_sampling_masks=None),
                top_logprobs_nums=None, token_ids_logprobs=None, positions=None,
            )

            def run():
                output = SimpleNamespace(next_token_logits=logits, logprobs=None)
                ids = ModelRunner.sample(model, output, batch)
                return ids, output.logprobs

            graph = torch.cuda.CUDAGraph()
            for sample in range(4):
                logits.normal_(std=(0.0, 1.0, 5.0, 15.0)[sample])
                if sample == 2:
                    logits[:, 63] = logits[:, 64000] = 100.0
                eager_ids, eager_probs = run()
                if sample == 0:
                    with torch.cuda.graph(graph):
                        graph_ids, graph_probs = run()
                graph.replay()
                assert torch.equal(graph_ids, eager_ids) and torch.equal(eager_ids, logits.argmax(dim=-1))
                if with_probs:
                    assert torch.equal(eager_probs, graph_probs)
                    expected = torch.log_softmax(logits, dim=-1)
                    torch.testing.assert_close(eager_probs, expected, rtol=0, atol=4e-5)
                cases.append({"rows": rows, "return_logprobs": with_probs, "sample": sample, "graph_bitwise": True})
    assert ("greedy token selection", 0, True) in _logged
    return cases


def verify(model_path, timing=False, engram_only=False):
    os.environ["SGLANG_PLUGINS"] = "sgl_amd_mono_dsv41_flydsl_0518"
    os.environ["SGLANG_AMD_DSV41_FLYDSL_0518"] = "1"
    os.environ["SGLANG_USE_AITER"] = "0"
    os.environ["SGLANG_USE_LIGHTOP"] = "1"
    os.environ["W8A8_SUPPORT_METHODS"] = "1"
    os.environ["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"

    import torch
    from compressed_tensors.quantization import QuantizationStrategy
    from safetensors import safe_open
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import prepare_server_args

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, around_layer

    sargs = prepare_server_args([
        "--model-path", str(model_path), "--tp-size", "8", "--context-length", "4096",
        "--quantization", "compressed-tensors", "--trust-remote-code",
        "--json-model-override-args", '{"vision_n_layers":0,"max_position_embeddings":4096}',
    ])
    sargs.resolve_once()
    publish(sargs, role="scheduler")
    load_plugins()
    from sglang.srt.models.registry import ModelRegistry

    model, architecture = ModelRegistry.resolve_model_cls(["DeepseekV4ForCausalLM"])
    assert model.__name__ == architecture == "DeepseekV4ForCausalLM"
    torch.manual_seed(38)

    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((model_path / "config.json").read_text())["text_config"]
    cfg = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)
    seam_checks = []
    mix_checks = []
    front_checks = []
    k1_checks = []
    output_checks = []
    shared_checks = []
    indexer_checks = []
    engram_checks = []
    router_checks = []
    scheme = CompressedTensorsW8A8Int8(QuantizationStrategy.CHANNEL, False, True)
    with torch.inference_mode():
        engram_hash_checks = verify_engram_hash(config)
        sampling_checks = [] if engram_only else verify_greedy_sampler()
        deepep_epilogue_checks = [] if engram_only else verify_deepep_epilogue()
        compressor_checks = [] if engram_only else verify_compressor(model_path, index, config)
        model_io_checks = [] if engram_only else verify_model_io(model_path, index, config, RMSNorm, timing)
        for table, layer_id in enumerate(config["engram_layer_ids"]):
            filename = index[f"layers.{layer_id}.engram.embed.weight"]
            with safe_open(model_path / filename, framework="pt", device="cpu") as shard:
                engram_checks.extend(verify_engram(table, layer_id, shard, config, scheme, timing))
        for layer_id in (() if engram_only else (0, 20, 39)):
            prefix = f"layers.{layer_id}."
            filename = index[prefix + "hc_attn_fn"]
            with safe_open(model_path / filename, framework="pt", device="cpu") as shard:
                weights = [shard.get_tensor(prefix + f"hc_attn_{name}").cuda() for name in ("fn", "scale", "base")]
                norm = RMSNorm(5120, eps=cfg.rms_eps).to(device="cuda", dtype=torch.bfloat16)
                norm.weight.copy_(shard.get_tensor(prefix + "ffn_norm.weight"))
                attn = prefix + "attn."
                qkv = Projection(
                    scheme=scheme,
                    weight=torch.cat([shard.get_tensor(attn + name + ".weight") for name in ("wq_a", "wkv")]).cuda().t(),
                    weight_scale=torch.cat([
                        shard.get_tensor(attn + name + ".weight_scale") for name in ("wq_a", "wkv")
                    ]).cuda(),
                )
            layer = SimpleNamespace(
                config=SimpleNamespace(model_type="deepseek_v41"), layer_id=layer_id,
                self_attn=SimpleNamespace(wqkv_a=qkv),
            )
            router_name = index[prefix + "ffn.gate.weight"]
            with safe_open(model_path / router_name, framework="pt", device="cpu") as shard:
                router_checks.extend(verify_router(layer, shard, config, timing))
            hc = mhc.HcSubLayer(cfg, *weights, norm)
            boundary = mhc.make_boundary(norm, accepts_mxfp8=False)
            mix_checks.extend(verify_mix_stats(layer, hc, timing))

            seam_checks.extend(verify_mhc_seam(layer, hc, boundary))
            x = torch.empty((1, 5120), device="cuda", dtype=torch.bfloat16)
            state = mhc.HcState(torch.empty((1, 4, 5120), device="cuda", dtype=torch.bfloat16))
            batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

            def project():
                return around_layer(
                    lambda *_: scheme.apply_weights(qkv, x, None), layer, None, state, None, batch,
                )

            graph = torch.cuda.CUDAGraph()
            for sample, amplitude in enumerate((0.0, 0.01, 0.1, 1.0, 10.0)):
                x.normal_(std=amplitude)
                native = scheme.apply_weights(qkv, x, None)
                eager = project()
                if sample == 0:
                    with torch.cuda.graph(graph):
                        captured = project()
                    assert ("W8A8 Q/KV projection", layer_id, True) in _logged
                graph.replay()
                assert torch.equal(captured, eager)
                torch.testing.assert_close(eager, native, rtol=0.008, atol=0.002)
                front_checks.append({
                    "layer": layer_id, "amplitude": amplitude,
                    "native_bitwise": torch.equal(eager, native), "graph_bitwise": True,
                    "max_abs": (eager.float() - native.float()).abs().max().item(),
                })
            with safe_open(model_path / filename, framework="pt", device="cpu") as shard:
                for rows in (1, 2):
                    rows_x = torch.empty((rows, 5120), device=x.device, dtype=x.dtype)
                    rows_state = mhc.HcState(torch.empty((rows, 4, 5120), device=x.device, dtype=x.dtype))
                    k1_checks.extend(verify_k1(layer, shard, config, scheme, RMSNorm, rows_x, rows_state))
                    output_checks.extend(verify_output(layer, shard, scheme, rows_state, timing))
            shared_name = index[prefix + "ffn.shared_experts.w1.weight"]
            with safe_open(model_path / shared_name, framework="pt", device="cpu") as shard:
                shared_checks.extend(verify_shared(layer, shard, scheme, state))
            indexer_name = index.get(prefix + "attn.indexer.wq_b.weight")
            if indexer_name is not None:
                with safe_open(model_path / indexer_name, framework="pt", device="cpu") as shard:
                    indexer_checks.extend(verify_indexer(layer, shard, scheme, state))
    return {
        "mhc": seam_checks, "mhc_mix": mix_checks, "qkv": front_checks, "k1": k1_checks, "output": output_checks,
        "shared": shared_checks, "indexer": indexer_checks, "engram": engram_checks, "model_io": model_io_checks,
        "router": router_checks, "compressor": compressor_checks, "engram_hash": engram_hash_checks,
        "deepep_epilogue": deepep_epilogue_checks,
        "greedy_sampling": sampling_checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--engram-only", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify(args.model_path, args.timing, args.engram_only), indent=2) + "\n")
