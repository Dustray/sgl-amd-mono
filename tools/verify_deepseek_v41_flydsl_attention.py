# SPDX-License-Identifier: Apache-2.0
"""Exercise gfx938 sparse MLA through the SGLang 0.5.18 decode hook."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import MethodType, SimpleNamespace


def verify(model):
    os.environ["SGLANG_PLUGINS"] = "sgl_amd_mono_dsv41_flydsl_0518"
    os.environ["SGLANG_AMD_DSV41_FLYDSL_0518"] = "1"
    os.environ["SGLANG_USE_AITER"] = "0"
    os.environ["SGLANG_USE_LIGHTOP"] = "1"
    os.environ["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"

    import torch
    from flash_mla.flash_mla_interface import get_mla_metadata
    from lightop.quant import per_token_quant_int8
    from lightop.rmsnorm import rms_norm
    from safetensors import safe_open
    from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
    from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla, fused_rope_inplace
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sglang.srt.plugins import load_plugins

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, around_layer

    load_plugins()
    torch.manual_seed(123)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((model / "config.json").read_text())["text_config"]
    options = dict(device="cuda", dtype=torch.bfloat16)
    scale = 512 ** -0.5
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    backend = SimpleNamespace(_dsv4_bf16_flashmla_decode=False, head_dim_v=512, softmax_scale=scale)
    for name in ("_build_flash_mla_input_dict", "_call_flash_mla_with_kvcache"):
        setattr(backend, name, MethodType(getattr(DeepseekV4AttnBackend, name), backend))
    slots = 512

    def project(x, weight, weights_scale):
        values, input_scale = per_token_quant_int8(x)
        return quant_ops.triton_scaled_mm(values, weight.t(), input_scale, weights_scale, x.dtype)

    def pack(rows, norm, page_size, freqs):
        raw = torch.zeros(
            (slots // page_size, KVLayout.V4.page_bytes(page_size)), device="cuda", dtype=torch.uint8,
        )
        loc = torch.arange(slots, device="cuda", dtype=torch.int32)
        fused_k_norm_rope_flashmla(rows, norm, config["rms_norm_eps"], freqs, loc, loc, raw, page_size)
        view = raw[:, :page_size * KVLayout.V4.bytes_per_token].view(raw.shape[0], page_size, 1, -1)
        # The serving pool exposes this byte buffer through a float8 dtype view.
        return view.view(torch.float8_e4m3fn), dequantize_k_cache_paged(raw, loc, page_size).squeeze(1).float()

    def reference(q, groups, sink):
        values = []
        masks = []
        for table, ids, length in groups:
            ids = ids.flatten()
            valid = (ids >= 0) & (torch.arange(ids.numel(), device="cuda") < length)
            values.append(table[ids.clamp_min(0).long()])
            masks.append(valid)
        kv = torch.cat(values)
        valid = torch.cat(masks)
        logits = (q.float() @ kv.t() * scale).masked_fill(~valid, float("-inf"))
        safe_sink = sink.masked_fill(sink == float("inf"), 0.0)
        scores = torch.cat((logits, safe_sink[:, None]), dim=-1)
        weights = scores.softmax(dim=-1)[..., :-1].nan_to_num()
        result = weights @ kv
        return result.masked_fill((sink == float("inf"))[:, None], 0.0).bfloat16()

    def timing(graph):
        times = []
        for _ in range(5):
            for _ in range(10):
                graph.replay()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(100):
                graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 10)
        return times

    results = []
    with torch.inference_mode():
        for layer_id in (0, 2, 20):
            prefix = f"layers.{layer_id}.attn."
            ratio = config["compress_ratios"][layer_id]
            scaling = config["rope_scaling"]
            freqs = precompute_freqs_cis(
                dim=64, seqlen=4096,
                original_seq_len=scaling["original_max_position_embeddings"] if ratio else 0,
                base=config["compress_rope_theta"] if ratio else config["rope_theta"],
                factor=scaling["factor"], beta_fast=scaling["beta_fast"], beta_slow=scaling["beta_slow"],
            ).cuda()
            with safe_open(model / index[prefix + "attn_sink"], framework="pt", device="cpu") as shard:
                weights = {name: shard.get_tensor(prefix + name).cuda() for name in (
                    "wq_a.weight", "wq_a.weight_scale", "wq_b.weight", "wq_b.weight_scale",
                    "wkv.weight", "wkv.weight_scale", "q_norm.weight", "kv_norm.weight", "attn_sink",
                )}
            x = torch.randn((1, 5120), **options)
            q_a = project(x, weights["wq_a.weight"], weights["wq_a.weight_scale"])
            q_r = rms_norm(q_a, weights["q_norm.weight"], config["rms_norm_eps"], out=torch.empty_like(q_a))
            queries = project(q_r, weights["wq_b.weight"], weights["wq_b.weight_scale"]).view(1, 64, 512)
            pos = torch.tensor([257], device="cuda", dtype=torch.int64)
            fused_rope_inplace(queries[..., -64:], None, freqs, pos)
            kv = project(torch.randn((slots, 5120), **options), weights["wkv.weight"], weights["wkv.weight_scale"])
            swa, swa_dense = pack(kv, weights["kv_norm.weight"], 256, freqs)
            extra, extra_dense = pack(kv.roll(193, 0), weights["kv_norm.weight"], 128, freqs) if ratio else (None, None)
            swa_ids = torch.empty((1, 128), dtype=torch.int32, device="cuda")
            extra_ids = torch.empty((1, 512), dtype=torch.int32, device="cuda") if ratio else None
            swa_len = torch.empty((1,), dtype=torch.int32, device="cuda")
            extra_len = torch.empty_like(swa_len) if ratio else None

            for heads, rank in ((8, 0), (8, 7), (64, 0)):
                selected = slice(rank * heads, (rank + 1) * heads)
                q = torch.zeros_like(queries)
                sink = torch.zeros_like(weights["attn_sink"])
                decoder = SimpleNamespace(
                    config=SimpleNamespace(model_type="deepseek_v41"), layer_id=layer_id,
                    self_attn=SimpleNamespace(
                        n_local_heads=heads, wo_a_fp8=False, use_fused_wo_a=False,
                        qk_rope_head_dim=64, freqs_cis=freqs,
                    ),
                )
                state = HcState(torch.empty((1, 4, 5120), **options))
                paired_q = torch.empty((2, 64, 512), **options)
                paired_swa = torch.empty((2, 128), device="cuda", dtype=torch.int32)
                paired_extra = torch.empty((2, 512), device="cuda", dtype=torch.int32) if ratio else None
                paired_swa_len = torch.empty((2,), device="cuda", dtype=torch.int32)
                paired_extra_len = torch.empty_like(paired_swa_len) if ratio else None
                paired_pos = torch.empty((2,), device="cuda", dtype=pos.dtype)
                paired_state = HcState(torch.empty((2, 4, 5120), **options))

                def run(mono, unpadded=False, rotate=False, paired=False):
                    query, swa_table, extra_table = (paired_q, paired_swa, paired_extra) if paired else (q, swa_ids, extra_ids)
                    swa_size, extra_size = (paired_swa_len, paired_extra_len) if paired else (swa_len, extra_len)
                    positions = paired_pos if paired else pos

                    def decode(*_):
                        result = DeepseekV4AttnBackend._forward_flash_mla_decode(
                            backend, q=query[:, :heads].contiguous() if unpadded else query, swa_k_cache=swa,
                            swa_page_indices=swa_table, swa_topk_lengths=swa_size,
                            flashmla_metadata=get_mla_metadata()[0], attn_sink=sink, extra_k_cache=extra,
                            extra_indices=extra_table, extra_topk_lengths=extra_size, compress_ratio=ratio,
                            layer_id=layer_id, forward_batch=batch,
                        )[:, :heads]
                        if rotate:
                            deepseek_v4.fused_rope_inplace(result[..., -64:], None, freqs, positions, inverse=True)
                        return result

                    if mono:
                        return around_layer(
                            decode, decoder, positions if rotate else None, paired_state if paired else state, None, batch,
                        )
                    return decode()

                graph = torch.cuda.CUDAGraph()
                rope_graph = torch.cuda.CUDAGraph()
                paired_graph = torch.cuda.CUDAGraph()
                for sample, (count, extra_count) in enumerate(((128, 512), (7, 15), (121, 339), (1, 1), (127, 509))):
                    q[:, :heads].copy_(queries[:, selected] * (1.0 - 0.125 * sample))
                    sink[:heads].copy_(weights["attn_sink"][selected])
                    swa_ids.random_(slots)
                    swa_len.fill_(count)
                    groups = [(swa_dense, swa_ids, swa_len)]
                    if ratio:
                        extra_ids.random_(slots)
                        extra_len.fill_(extra_count)
                        groups.append((extra_dense, extra_ids, extra_len))
                    if sample == 2:
                        swa_ids[:, 4] = -1
                        if ratio:
                            extra_ids[:, 3] = -1
                    if sample == 3:
                        for _, ids, _ in groups:
                            ids.fill_(-1)
                    if sample == 4:
                        sink[0] = float("inf")
                        sink[1] = float("-inf")

                    expected = run(False)
                    eager = run(True)
                    pos.fill_(sample * 793 + 257)
                    expected_rope = eager.clone()
                    fused_rope_inplace(expected_rope[..., -64:], None, freqs, pos, inverse=True)
                    eager_rope = run(True, rotate=True)
                    torch.testing.assert_close(eager_rope, expected_rope, rtol=0.008, atol=0.001)
                    paired_q[0].copy_(q[0])
                    paired_q[1].copy_(-q[0])
                    paired_swa[0].copy_(swa_ids[0])
                    paired_swa[1].copy_(swa_ids[0].roll(5))
                    paired_swa_len[0] = count
                    paired_swa_len[1] = max(count - 3, 0)
                    paired_pos[0] = pos[0]
                    paired_pos[1] = 4095 - pos[0]
                    if ratio:
                        paired_extra[0].copy_(extra_ids[0])
                        paired_extra[1].copy_(extra_ids[0].roll(7))
                        paired_extra_len[0] = extra_count
                        paired_extra_len[1] = max(extra_count - 5, 0)
                    pair_native = run(False, rotate=True, paired=True)
                    pair_eager = run(True, rotate=True, paired=True)
                    torch.testing.assert_close(pair_eager[0], eager_rope[0], rtol=0.008, atol=0.001)
                    pair_error = ((pair_eager.float() - pair_native.float()).norm() / pair_native.float().norm().clamp_min(1e-10)).item()
                    assert pair_error < 0.01, (layer_id, heads, rank, sample, pair_error)
                    if sample == 0:
                        batch._original_forward_mode = ForwardMode.TARGET_VERIFY
                        fallback = run(True)[:, :heads]
                        del batch._original_forward_mode
                        assert torch.equal(fallback.view(torch.int16), expected.view(torch.int16))
                        with torch.cuda.graph(graph):
                            recorded = run(True)
                        with torch.cuda.graph(rope_graph):
                            recorded_rope = run(True, rotate=True)
                        with torch.cuda.graph(paired_graph):
                            recorded_pair = run(True, rotate=True, paired=True)
                        assert ("paged sparse MLA", layer_id, True) in _logged
                        assert ("sparse MLA inverse RoPE", layer_id, True) in _logged
                    graph.replay()
                    rope_graph.replay()
                    paired_graph.replay()
                    assert torch.equal(recorded.view(torch.int16), eager.view(torch.int16))
                    assert torch.equal(recorded_rope.view(torch.int16), eager_rope.view(torch.int16))
                    assert torch.equal(recorded_pair.view(torch.int16), pair_eager.view(torch.int16))
                    if heads == 8:
                        assert torch.equal(run(True, unpadded=True).view(torch.int16), eager.view(torch.int16))
                    actual = eager[0].float()
                    oracle = reference(q[0, :heads], groups, sink[:heads]).float()
                    native = expected[0].float()
                    native_error = (actual - native).norm() / native.norm().clamp_min(1e-10)
                    reference_error = (actual - oracle).norm() / oracle.norm().clamp_min(1e-10)
                    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), native.flatten(), dim=0)
                    assert torch.isfinite(actual).all() and float(reference_error) < 0.001
                    assert float(native_error) < 0.01 and (sample == 3 or float(cosine) >= 0.9998), (
                        layer_id, heads, rank, sample, float(native_error),
                    )
                    case = {
                        "layer": layer_id, "ratio": ratio, "heads": heads, "rank": rank,
                        "sample": sample, "swa": count, "extra": extra_count if ratio else None,
                        "native_nrmse": float(native_error), "oracle_nrmse": float(reference_error),
                        "batch2_native_nrmse": pair_error,
                        "native_cosine": float(cosine), "graph_bitwise": True,
                    }
                    if sample in (0, 1):
                        run(False)
                        native_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(native_graph):
                            run(False)
                        case["native_us"] = timing(native_graph)
                        case["flydsl_us"] = timing(graph)
                        print(layer_id, heads, rank, sample, round(median(case["native_us"]), 2),
                              round(median(case["flydsl_us"]), 2), flush=True)
                    results.append(case)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify(args.model_path), indent=2) + "\n")
