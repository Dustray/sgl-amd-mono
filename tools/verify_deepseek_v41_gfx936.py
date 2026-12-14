#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare TP8 gfx936 K1 projections or K2 MoE against checkpoint references."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

from sgl_amd_mono.deepseek_v41.gfx936.attention_front import AttentionFrontWeights
from sgl_amd_mono.deepseek_v41.gfx936.attention_front import _ops as _attention_ops
from sgl_amd_mono.deepseek_v41.gfx936.checkpoint import DEFAULT_MODEL, Checkpoint
from sgl_amd_mono.deepseek_v41.gfx936.moe import HIDDEN, TOPK, TP_SIZE, Projection, _ops
from sgl_amd_mono.deepseek_v41.gfx950.attention.plan import EPS, KV_DIM


def _project(x, projection, *, packed):
    w = projection.weight
    if packed:
        shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
        w = ((w.unsqueeze(-1) >> shifts) & 15).flatten(-2).sub_(8)
    q, scale = per_token_quant_int8(x.contiguous())
    return (F.linear(q.float(), w.float()) * scale) * projection.scale.float()


def _reference_moe(x, weights):
    logits = F.linear(x.float(), weights.router.float())
    scores = F.softplus(logits).sqrt()
    ids = (scores + weights.bias).argsort(descending=True, stable=True)[0, :TOPK]
    route = scores[0, ids]
    route = route * (1.5 / route.sum().clamp_min(1e-20))

    def expert(projections, packed):
        gate, up = (_project(x, p, packed=packed) for p in projections[:2])
        mid = (F.silu(gate.clamp_max(10)) * up.clamp(-10, 10)).bfloat16()
        return _project(mid, projections[2], packed=packed)

    routed = torch.zeros_like(x, dtype=torch.float32)
    for index, factor in zip(ids.tolist(), route):
        params = tuple(
            Projection(p.weight[index], p.scale[index]) for p in weights.routed
        )
        routed += expert(params, True) * factor
    return (routed + expert(weights.shared, False)).bfloat16(), ids.int(), route


def _reference_attention(x, weights):
    def rms(projected, weight):
        return F.rms_norm(
            projected.bfloat16().float(), weight.shape, weight.float(), eps=EPS
        ).bfloat16()

    qr = rms(_project(x, weights.wqa, packed=False), weights.q_norm)
    kv = rms(_project(x, weights.wkv, packed=False), weights.kv_norm)
    q = _project(qr, weights.wqb, packed=False).bfloat16().view(1, -1, KV_DIM)
    return q, kv, qr


def _nrmse(actual, expected):
    delta = (actual.float() - expected.float()).norm()
    return float(delta / expected.float().norm().clamp_min(1e-12))


def _check_attention_rounding(device):
    # Ones reach RMSNorm with inverse RMS 1. These weights produce exact
    # half-integer INT8 inputs because absmax 254 gives the quant scale 2.
    q_rank = 1280
    q_norm = torch.zeros(q_rank, device=device, dtype=torch.bfloat16)
    q_norm[:7] = torch.tensor([254, 1, 3, 5, -1, -3, -5], device=device, dtype=torch.bfloat16)
    qkv_weight = torch.zeros((q_rank + KV_DIM, HIDDEN), device=device, dtype=torch.int8)
    qkv_weight[:q_rank, 0] = 1
    qkv_scale = torch.ones(q_rank + KV_DIM, device=device, dtype=torch.float32)
    n = 8 * KV_DIM
    wqb = torch.zeros((n, q_rank), device=device, dtype=torch.int8)
    wqb[:7, :7] = torch.eye(7, device=device, dtype=torch.int8)
    weights = AttentionFrontWeights(
        Projection(qkv_weight[:q_rank], qkv_scale[:q_rank]),
        Projection(qkv_weight[q_rank:], qkv_scale[q_rank:]),
        Projection(wqb, torch.ones(n, device=device, dtype=torch.float32)),
        q_norm,
        torch.ones(KV_DIM, device=device, dtype=torch.bfloat16),
    )
    x = torch.ones((1, HIDDEN), device=device, dtype=torch.bfloat16)
    away = weights(x)[0].flatten()[:7].tolist()
    even = weights(x, ties_to_even=True)[0].flatten()[:7].tolist()
    assert away == [254, 2, 4, 6, -2, -4, -6], away
    assert even == [254, 0, 4, 4, 0, -4, -4], even

    # A 5058 accumulator with these FP32 scales lies on opposite sides of a
    # BF16 rounding boundary depending on the order of multiplication.
    xq = torch.zeros_like(x, dtype=torch.int8)
    xq[0, :2] = torch.tensor([127, 1], device=device, dtype=torch.int8)
    weights.wqa.weight[0, :2] = torch.tensor([39, 105], device=device, dtype=torch.int8)
    weights.wqa.scale[0] = 0.047905586659908295
    xscale = torch.tensor([[0.02121538668870926]], device=device, dtype=torch.float32)
    operand = (xq, xscale)
    raw = weights(x, raw_qkv=True, quantized=operand)[1]
    lightop_raw = weights(x, raw_qkv=True, quantized=operand, scale_product_first=True)[1]
    assert raw[0, 0].item() == 5.125, raw[0, 0]
    assert lightop_raw[0, 0].item() == 5.15625, lightop_raw[0, 0]
    print("K1 INT8 half ties and FP32 scale order match both contracts", flush=True)


def _check_cases(weights, x, trials, *, component, graph_enabled, layer, rank):
    graph = None
    if graph_enabled:
        x.copy_(trials[0])
        weights(x)
        torch.cuda.synchronize(x.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = weights(x)
    for trial, source in enumerate(trials):
        x.copy_(source)
        actual = weights(x)
        result = {"layer": layer, "rank": rank, "trial": trial}
        if component == "k1":
            expected = _reference_attention(x, weights)
            for name, got, want in zip(("q", "kv", "qr"), actual, expected):
                result[name + "_nrmse"] = _nrmse(got, want)
                result[name + "_bit_equal"] = torch.equal(got, want)
            errors = [result[name + "_nrmse"] for name in ("q", "kv", "qr")]
        else:
            expected = _reference_moe(x, weights)
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            torch.testing.assert_close(actual[2], expected[2], rtol=1e-5, atol=1e-6)
            result.update(
                nrmse=_nrmse(actual[0], expected[0]), expert_ids=actual[1].tolist()
            )
            errors = [result["nrmse"]]
        if not all(error <= 0.005 for error in errors):
            raise AssertionError(f"{component} comparison failed: {result}")
        if graph is not None:
            graph.replay()
            for got, want in zip(replay, actual):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        yield result


def _check_serving_fixtures(checkpoint, directory, device, *, graph_enabled):
    cases = []
    for path in sorted(directory.glob("k1-shadow-rank*.pt")):
        fixture = torch.load(path, weights_only=True)
        layer = fixture["layer"]
        weights = checkpoint.load_attention_front(layer, 0, device, full_query_heads=True)
        x = fixture["input"].to(device)
        operand = fixture["input_quant"]
        if operand is not None:
            operand = tuple(tensor.to(device) for tensor in operand)

        kwargs = {
            "raw_qkv": True, "quantized": operand, "ties_to_even": True,
            "scale_product_first": True, "lightop_rms_quant": True,
        }
        eager = weights(x, **kwargs)
        expected = (fixture["native_q"].view_as(eager[0]), fixture["native_qkv"], fixture["native_latent"])
        for name, actual, reference in zip(("Q", "QKV", "Q latent"), eager, expected):
            if not torch.equal(actual.cpu(), reference):
                raise AssertionError(f"{path.name}, layer {layer}: {name} differs from the serving reference")
        if graph_enabled:
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = weights(x, **kwargs)
            graph.replay()
            for name, actual, reference in zip(("Q", "QKV", "Q latent"), replay, eager):
                if not torch.equal(actual, reference):
                    raise AssertionError(f"{path.name}, layer {layer}: Graph {name} differs from eager")
        case = {"file": path.name, "layer": layer, "rows": x.shape[0], "bit_equal": True}
        print(json.dumps(case), flush=True)
        cases.append(case)
    if not cases:
        raise ValueError(f"No K1 serving fixtures found in {directory}")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--component", choices=("k1", "k2"), default="k2")
    parser.add_argument("--layer", type=int, nargs="+", default=[0])
    parser.add_argument("--rank", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--serving-fixtures", type=Path, help="check captured K1 rows with all query heads")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.serving_fixtures is not None and args.component != "k1":
        parser.error("--serving-fixtures requires --component k1")
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    (_attention_ops if args.component == "k1" else _ops)()
    if args.component == "k1":
        _check_attention_rounding(device)
    checkpoint = Checkpoint(args.model)
    if args.serving_fixtures is not None:
        cases = _check_serving_fixtures(checkpoint, args.serving_fixtures, device, graph_enabled=args.graph)
        if args.output:
            args.output.write_text(json.dumps({"graph": args.graph, "cases": cases}, indent=2) + "\n")
        return
    load = (
        checkpoint.load_attention_front
        if args.component == "k1"
        else checkpoint.load_moe
    )
    generator = torch.Generator(device=device).manual_seed(41)
    x = torch.empty((1, HIDDEN), device=device, dtype=torch.bfloat16)
    trials = [torch.zeros_like(x)]
    trials.extend(
        torch.randn(x.shape, device=device, generator=generator).bfloat16() * scale
        for scale in (0.1, 1, 3, 10)
    )
    cases = []
    for layer in args.layer:
        for rank in args.rank:
            weights = load(layer, rank, device)
            for result in _check_cases(
                weights,
                x,
                trials,
                component=args.component,
                graph_enabled=args.graph,
                layer=layer,
                rank=rank,
            ):
                cases.append(result)
                print(json.dumps(result), flush=True)
            del weights
    if args.output:
        report = {
            "model": str(args.model),
            "component": args.component,
            "layers": args.layer,
            "tp_size": TP_SIZE,
            "graph": args.graph,
            "cases": cases,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
