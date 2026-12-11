"""CPU-only checkpoint contract; never import SGLang or initialize HIP here."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sgl_amd_mono.glm53_flash import HF_CONFIG, LINEAR_ATTN_CONFIG

DEFAULT_MODEL = (
    "/public/home/panyq/yiny/modelscope/models/ZhipuAI--GLM-5.3-Flash/snapshots/master"
)


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Geometry:
    tp: int = 8
    hidden: int = 4096
    layers: int = 45
    branches: int = 4
    experts: int = 288
    topk: int = 8
    heads: int = 64
    head_dim: int = 128
    block: int = 128
    dense_inter: int = 12288
    moe_inter: int = 2048
    vocab: int = 154880

    @property
    def local_heads(self):
        return self.heads // self.tp

    @property
    def local_projection(self):
        return self.local_heads * self.head_dim


GEOMETRY = Geometry()


def inspect_model(model_path, tp=8):
    path = Path(model_path).resolve()
    config = json.loads((path / "config.json").read_text())
    # moe_layer_freq is omitted by the original checkpoint; GLM5Next defaults to 1.
    text = {"moe_layer_freq": 1, **config.get("text_config", {})}
    reasons = []
    if tp != 8:
        reasons.append("gfx936 bring-up currently requires TP8")
    if config.get("architectures") != ["Glm5NextForConditionalGeneration"]:
        reasons.append("requires Glm5NextForConditionalGeneration")
    for key, expected in {
        **HF_CONFIG,
        "num_hidden_layers": 45,
        "first_k_dense_replace": 3,
        "hidden_act": "silu",
        "mla_use_nope": True,
    }.items():
        if text.get(key) != expected:
            reasons.append(
                f"requires text_config.{key}={expected!r}, got {text.get(key)!r}"
            )
    linear = text.get("linear_attn_config", {})
    for key, expected in LINEAR_ATTN_CONFIG.items():
        if linear.get(key) != expected:
            reasons.append(f"requires linear_attn_config.{key}={expected!r}")
    kda = [i for i in range(45) if i % 4 != 3]
    dsa = [i for i in range(45) if i % 4 == 3]
    for key, expected in (("kda_layers", kda), ("full_attn_layers", dsa)):
        if linear.get(key) != expected:
            reasons.append(f"requires the pinned {key} pattern")
    expected_mlp = ["dense"] * 3 + ["sparse"] * 42
    if text.get("mlp_layer_types", expected_mlp) != expected_mlp:
        reasons.append("requires three dense layers followed by 42 MoE layers")
    quant = config.get("quantization_config", {})
    for key, expected in {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }.items():
        if quant.get(key) != expected:
            reasons.append(f"requires quantization_config.{key}={expected!r}")
    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        reasons.append("requires a sharded safetensors checkpoint index")
    if reasons:
        raise ContractError("; ".join(reasons))
    index = json.loads(index_path.read_text())
    return {
        "model_path": str(path),
        "architecture": config["architectures"][0],
        "geometry": asdict(GEOMETRY),
        "kda_layers": kda,
        "dsa_layers": dsa,
        "checkpoint_bytes": index.get("metadata", {}).get("total_size"),
        "shards": len(set(index["weight_map"].values())),
        "quantization": {
            k: quant[k] for k in ("quant_method", "fmt", "weight_block_size")
        },
        "serving_ready": False,
    }


def native_support(sglang_root=None):
    """Inspect files rather than importing the model registry (which can initialize HIP)."""
    if sglang_root is None:
        from importlib.util import find_spec

        spec = find_spec("sglang")
        if spec is None or spec.origin is None:
            return {"ready": False, "missing": ["sglang"]}
        sglang_root = Path(spec.origin).parent
    root = Path(sglang_root)
    required = (
        "srt/configs/glm5_next.py",
        "srt/models/glm5_next.py",
        "srt/layers/attention/dsa/dsa_indexer_kpool.py",
    )
    missing = [name for name in required if not (root / name).is_file()]
    return {
        "root": str(root),
        "ready": not missing,
        "missing": missing,
        "note": "File presence is a prerequisite, not a serving acceptance check.",
    }
