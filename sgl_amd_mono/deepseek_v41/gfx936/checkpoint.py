# SPDX-License-Identifier: Apache-2.0
"""Read TP8 decode weight shards directly from the channelwise checkpoint."""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from ..gfx950.attention.plan import EPS, KV_DIM, N_HEADS, Q_RANK
from .attention_front import AttentionFrontWeights
from .moe import EXPERTS, HIDDEN, INTER, TOPK, TP_SIZE, MoeWeights, Projection

DEFAULT_MODEL = Path("/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8")
if not (DEFAULT_MODEL / "config.json").is_file():
    DEFAULT_MODEL = Path("/dsv41flash")


class Checkpoint:
    def __init__(self, root: Path = DEFAULT_MODEL):
        self.root = Path(root)
        config = json.loads((self.root / "config.json").read_text())
        text = config.get("text_config", {})
        if config.get("model_type") != "deepseek_v41" or any(
            text.get(k) != v
            for k, v in {
                "hidden_size": HIDDEN,
                "moe_intermediate_size": INTER * TP_SIZE,
                "n_routed_experts": EXPERTS,
                "num_experts_per_tok": TOPK,
                "n_shared_experts": 1,
                "scoring_func": "sqrtsoftplus",
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.5,
                "swiglu_limit": 10.0,
            }.items()
        ):
            raise ValueError("Expected the DeepSeek-V4.1-Flash K2 MoE geometry")
        quant = config.get("quantization_config", {})
        if quant.get("quant_method") != "compressed-tensors":
            raise ValueError("Expected a compressed-tensors W4A8 checkpoint")
        self._text = text
        self._groups = quant.get("config_groups", {})
        self._check_quantization("group_int4_routed_experts", "pack-quantized", 4)
        self._check_quantization("group_int8_shared_experts", "int-quantized", 8)
        self.layers = text["num_hidden_layers"]
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )["weight_map"]

    def _check_quantization(self, name, layout, bits):
        group = self._groups.get(name, {})
        weight = group.get("weights", {})
        act = group.get("input_activations", {})
        if (
            group.get("format") != layout
            or (weight.get("strategy"), weight.get("num_bits")) != ("channel", bits)
            or weight.get("group_size") not in (None, -1)
            or (act.get("strategy"), act.get("num_bits"), act.get("dynamic"))
            != ("token", 8, True)
            or any(
                q.get("type") != "int" or q.get("symmetric") is not True
                for q in (weight, act)
            )
        ):
            raise ValueError(f"Unsupported channelwise quantization in {name}")

    def _check_location(self, layer, rank):
        if not (0 <= layer < self.layers and 0 <= rank < TP_SIZE):
            raise ValueError(f"Invalid layer {layer} or TP{TP_SIZE} rank {rank}")

    @contextmanager
    def _reader(self):
        with ExitStack() as files:
            opened = {}

            def read(name, shape, dtype, rows=slice(None), cols=slice(None)):
                path = self.root / self.index[name]
                if path not in opened:
                    opened[path] = files.enter_context(safe_open(path, framework="pt"))
                view = opened[path].get_slice(name)
                if tuple(view.get_shape()) != shape or view.get_dtype() != dtype:
                    raise ValueError(f"Unexpected shape or dtype for {name}")
                return view[rows] if len(shape) == 1 else view[rows, cols]

            yield read

    def load_attention_front(
        self, layer: int, rank: int, device: torch.device, *, full_query_heads: bool = False
    ) -> AttentionFrontWeights:
        self._check_location(layer, rank)
        self._check_quantization("group_int8_attn_input", "int-quantized", 8)
        if any(
            self._text.get(k) != v
            for k, v in {
                "num_attention_heads": N_HEADS,
                "num_key_value_heads": 1,
                "head_dim": KV_DIM,
                "q_lora_rank": Q_RANK,
                "rms_norm_eps": EPS,
            }.items()
        ):
            raise ValueError("Expected the DeepSeek-V4.1-Flash K1 attention geometry")
        prefix = f"layers.{layer}.attn"
        query_rows = N_HEADS * KV_DIM // TP_SIZE
        local = slice(None) if full_query_heads else slice(rank * query_rows, (rank + 1) * query_rows)

        with self._reader() as read:

            def projection(name, n, k, rows=slice(None)):
                weight = read(f"{prefix}.{name}.weight", (n, k), "I8", rows).to(device)
                scale = (
                    read(f"{prefix}.{name}.weight_scale", (n, 1), "F32", rows)
                    .view(-1)
                    .to(device)
                )
                return Projection(weight, scale)

            return AttentionFrontWeights(
                projection("wq_a", Q_RANK, HIDDEN),
                projection("wkv", KV_DIM, HIDDEN),
                projection("wq_b", N_HEADS * KV_DIM, Q_RANK, local),
                read(f"{prefix}.q_norm.weight", (Q_RANK,), "BF16").to(device),
                read(f"{prefix}.kv_norm.weight", (KV_DIM,), "BF16").to(device),
            )

    def load_moe(self, layer: int, rank: int, device: torch.device) -> MoeWeights:
        self._check_location(layer, rank)
        local = slice(rank * INTER, (rank + 1) * INTER)
        prefix = f"layers.{layer}.ffn"

        with self._reader() as read:

            def shard(name: str, packed: bool, down: bool):
                factor = 8 if packed else 1
                n, k = (HIDDEN, INTER * TP_SIZE) if down else (INTER * TP_SIZE, HIDDEN)
                row_slice = slice(None) if down else local
                col_slice = (
                    slice(local.start // factor, local.stop // factor)
                    if down
                    else slice(None)
                )
                weight = read(
                    name + (".weight_packed" if packed else ".weight"),
                    (n, k // factor),
                    "I32" if packed else "I8",
                    row_slice,
                    col_slice,
                )
                scale = read(
                    name + ".weight_scale",
                    (n, 1),
                    "BF16" if packed else "F32",
                    row_slice,
                )
                return weight, scale.view(-1)

            def routed(proj):
                down = proj == "w2"
                n, k = (HIDDEN, INTER) if down else (INTER, HIDDEN)
                weight = torch.empty(
                    (EXPERTS, n, k // 8), device=device, dtype=torch.int32
                )
                scale = torch.empty((EXPERTS, n), device=device, dtype=torch.bfloat16)
                for expert in range(EXPERTS):
                    w, s = shard(f"{prefix}.experts.{expert}.{proj}", True, down)
                    weight[expert].copy_(w)
                    scale[expert].copy_(s)
                return Projection(weight, scale)

            def shared(proj):
                w, s = shard(f"{prefix}.shared_experts.{proj}", False, proj == "w2")
                return Projection(w.to(device).contiguous(), s.to(device).contiguous())

            projs = ("w1", "w3", "w2")
            return MoeWeights(
                read(f"{prefix}.gate.weight", (EXPERTS, HIDDEN), "BF16").to(device),
                read(f"{prefix}.gate.bias", (EXPERTS,), "F32").to(device),
                tuple(routed(proj) for proj in projs),
                tuple(shared(proj) for proj in projs),
            )
