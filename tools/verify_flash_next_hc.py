import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from sgl_amd_mono.qwen38_flash_next.gfx936.program import HCMix
from sgl_amd_mono.qwen38_flash_next.gfx936.runner import error_metrics


def main():
    from sglang.srt.layers.hc_mix_triton import fused_hc_mix
    from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master"))
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("monokernel_reports/flash_next_tp8/hc.json"))
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    mapping = json.loads((args.model_path / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((args.model_path / "config.json").read_text())
    qwen4_hc = config.get("model_type") == "qwen4_moe"
    text_config = config["text_config"]
    hidden_size = text_config["hidden_size"]
    hyper_size = hidden_size * 4
    layer_count = text_config["num_hidden_layers"]
    layers = args.layers or [0, 1, 6, 7, layer_count - 1]
    if any(not 0 <= layer < layer_count for layer in layers):
        parser.error(f"--layers must be between 0 and {layer_count - 1}")
    generator = torch.Generator(device=device).manual_seed(3836)
    report = {"passed": False, "checks": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def weight(name, selection=None):
        with safe_open(args.model_path / mapping[name], framework="pt", device="cpu") as checkpoint:
            value = checkpoint.get_slice(name)
            return (value[:] if selection is None else value[selection]).contiguous().to(device)

    prefixes = [(layer, kind, f"model.language_model.layers.{layer}.{kind}_hyper_connection.") for layer in layers for kind in ("attn", "mlp")]
    prefixes.append((layer_count, "tail", "model.language_model.hyper_connection_mixer."))
    for layer, kind, prefix in prefixes:
        norm_weight = weight(prefix + "hc_norm.weight")
        mixer = HCMix(norm_weight, weight(prefix + "input_mix_weight_down.weight"), weight(prefix + "input_mix_weight_up.weight"), qwen4_hc=qwen4_hc)
        norm = GroupedGemmaRMSNorm(hyper_size, group_size=hidden_size).to(device=device, dtype=torch.bfloat16)
        norm.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
        for rows in (1, 2):
            for sample in ("random", "embedding"):
                if sample == "random":
                    hidden = torch.randn((rows, hyper_size), device=device, dtype=torch.bfloat16, generator=generator)
                else:
                    hidden = torch.stack([weight("model.language_model.embed_tokens.weight", token) for token in (20, 42)[:rows]]).repeat(1, 4)
                for mode in ("eager", "graph"):
                    if mode == "graph":
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            actual, _ = mixer(hidden)
                        graph.replay()
                    else:
                        actual, _ = mixer(hidden)
                    normalized = norm(hidden)
                    expected = fused_hc_mix(normalized, mixer.weights[1], mixer.weights[2], 4, hidden_size)
                    check = {"layer": layer, "kind": kind, "rows": rows, "sample": sample, "mode": mode, "normalized": error_metrics(mixer.normalized[:rows], normalized), "mixed": error_metrics(actual, expected)}
                    bits = (actual.view(torch.int16), mixer.normalized[:rows].view(torch.int16))
                    if mode == "eager":
                        eager_bits = tuple(tensor.clone() for tensor in bits)
                    else:
                        check["graph_eager_bitwise"] = all(torch.equal(value, eager) for value, eager in zip(bits, eager_bits))
                    report["checks"].append(check)
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    assert all(check[name]["finite"] and check[name]["nrmse"] < 0.002 for name in ("normalized", "mixed")), check
                    assert check.get("graph_eager_bitwise", True), check
                    if not qwen4_hc and layer == 0 and kind == "attn" and sample == "embedding" and rows == 1:
                        assert check["mixed"]["max_absolute_error"] == 0, check
        print(json.dumps({"layer": layer, "kind": kind, "passed": True}), flush=True)
    report.update(passed=True, scope="Real HC weights, native grouped norm and persistent split-K HC reference, embedding and random inputs, eager and Graph")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
