"""Experimental TP8 text decoder on the original FP8 checkpoint.

This is a standalone bring-up path, not a SGLang plugin. It uses the checked
HIP components and PyTorch/RCCL collectives. Prefill replays token steps
serially. Intermediates round to BF16; the optional fp8 activation policy
quantizes inputs of FP8-weight linears dynamically in 128-channel groups.
Native dense components are checked separately; whole-model native accuracy
acceptance is still pending.
"""

import os

import numpy as np
import torch
import torch.distributed as distributed
import torch.nn.functional as F

from .contract import ContractError, inspect_model
from .dsa import DSAAttention, DSACache
from .dsa_program import DSAProgram
from .profiling import measured, scope
from .weights import PREFIX, Checkpoint, LinearWeight, pack_output_projections


def route(hidden, weight, bias, program=None):
    logits = F.linear(hidden.float(), weight.float())
    # Bias affects expert selection, not the weights of selected experts.
    if program is not None and program.optimized and program.router_fused_sigmoid:
        indices = program.top8_logits_biased(logits, bias)
        return indices, program.routing_weights_logits(logits, indices)
    probabilities = logits.sigmoid()
    if program is not None and program.optimized:
        indices = (
            program.top8_biased(probabilities, bias)
            if program.router_fused_bias
            else program.top8(probabilities + bias)
        )
        return indices, program.routing_weights(probabilities, indices)
    scores = probabilities + bias
    indices = torch.argsort(scores, descending=True, stable=True)[:, :8]
    chosen = probabilities.gather(1, indices)
    weights = chosen / chosen.sum(1, keepdim=True) * 2.5
    return indices, weights


class Experts:
    def __init__(self, checkpoint, layer, device, packed=False):
        self.packed = packed
        host_weights, host_scales = [], []
        for shape in ((289, 256, 4096), (289, 256, 4096), (289, 4096, 256)):
            host_weights.append(torch.empty(shape, dtype=torch.uint8, pin_memory=True))
            host_scales.append(
                torch.empty(
                    (shape[0], shape[1] // 128, shape[2] // 128),
                    dtype=torch.float32,
                    pin_memory=True,
                )
            )
        for expert in range(289):
            for part, weight in enumerate(checkpoint.expert(layer, expert)):
                source = weight.weight.view(torch.uint8).numpy()
                if packed:
                    n, k = source.shape
                    source = source.reshape(n // 4, 4, k).transpose(0, 2, 1)
                    destination = host_weights[part][expert].view(n // 4, k, 4).numpy()
                else:
                    destination = host_weights[part][expert].numpy()
                np.copyto(
                    destination,
                    source,
                )
                np.copyto(host_scales[part][expert].numpy(), weight.scale.numpy())
        # Six bulk copies replace 1734 small synchronous transfers per layer.
        # Only one layer (~0.9 GiB per rank) is staged, never the whole checkpoint.
        self.weights = [
            value.to(device, non_blocking=True).view(torch.float8_e4m3fn)
            for value in host_weights
        ]
        self.scales = [value.to(device, non_blocking=True) for value in host_scales]
        torch.cuda.current_stream(device).synchronize()
        prefix = checkpoint.layer(layer) + "mlp."
        self.router = checkpoint.tensor(prefix + "gate.weight", device=device).float()
        self.bias = checkpoint.tensor(
            prefix + "gate.e_score_correction_bias", device=device
        )

    def expert(self, index):
        if self.packed:
            result = []
            for w, s in zip(self.weights, self.scales):
                n, k = w.shape[1:]
                original = (
                    w[index]
                    .view(torch.uint8)
                    .reshape(n // 4, k, 4)
                    .permute(0, 2, 1)
                    .contiguous()
                    .reshape(n, k)
                    .view(torch.float8_e4m3fn)
                )
                result.append(LinearWeight(original, s[index]))
            return tuple(result)
        return tuple(
            LinearWeight(w[index], s[index]) for w, s in zip(self.weights, self.scales)
        )


class KDAAttention:
    def __init__(self, weights, program):
        self.weights, self.program = weights, program
        names = ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")
        packed = torch.cat([weights[name + ".weight"] for name in names], dim=0)
        self.input_weight = LinearWeight(packed)
        offset = 0
        for name in names:
            rows = weights[name + ".weight"].shape[0]
            weights[name + ".weight"] = packed[offset : offset + rows]
            offset += rows
        self.conv_weight = torch.stack(
            [weights[k + "_conv1d.weight"] for k in ("q", "k", "v")]
        ).reshape(3, 8, 128, 4)
        self.conv = torch.zeros(
            (1, 3, 8, 128, 3), dtype=torch.bfloat16, device=program.device
        )
        self.state = torch.zeros(
            (1, 8, 128, 128), dtype=torch.float32, device=program.device
        )

    def __call__(self, x):
        w, program = self.weights, self.program

        def project(name, value):
            return measured(
                program,
                f"glm/kda/{name}",
                program.linear,
                value,
                LinearWeight(w[name + ".weight"]),
            )

        if program.optimized:
            packed = measured(
                program,
                "glm/kda/input_projections",
                program.linear,
                x,
                self.input_weight,
            )
            qkv = packed[:, :3072].reshape(1, 3, 8, 128)
            beta = packed[:, 3072:3080]
            forget = project("f_b_proj", packed[:, 3080:3208]).reshape(1, 8, 128)
            gate = project("g_b_proj", packed[:, 3208:3336]).reshape(1, 8, 128)
        else:
            qkv = torch.stack(
                [project(k + "_proj", x) for k in ("q", "k", "v")], 1
            ).reshape(1, 3, 8, 128)
            beta = project("b_proj", x)
            forget = project("f_b_proj", project("f_a_proj", x)).reshape(1, 8, 128)
            gate = project("g_b_proj", project("g_a_proj", x)).reshape(1, 8, 128)
        core = program.kda_step(
            qkv,
            beta,
            forget,
            gate,
            self.conv_weight,
            w["A_log"],
            w["dt_bias"].reshape(8, 128),
            w["o_norm.weight"],
            self.conv,
            self.state,
        )
        return project("o_proj", core.flatten(1))

    def reset(self):
        self.conv.zero_()
        self.state.zero_()


class Layer:
    def __init__(self, checkpoint, index, program, capacity, compact_cache=False):
        self.index, self.program = index, program
        prefix = checkpoint.layer(index)
        device = program.device
        self.attn_hc = checkpoint.hc(index, "attn", device)
        self.ffn_hc = checkpoint.hc(index, "ffn", device)
        self.attn_norm = checkpoint.tensor(
            prefix + "input_layernorm.weight", device=device
        )
        self.ffn_norm = checkpoint.tensor(
            prefix + "post_attention_layernorm.weight", device=device
        )
        if index % 4 == 3:
            self.attention = DSAAttention(
                checkpoint.dsa(index, device),
                DSACache(1, capacity, device, compact_padding=compact_cache),
                program,
            )
        else:
            self.attention = KDAAttention(checkpoint.kda(index, device), program)
        self.mlp = (
            checkpoint.dense(index, device)
            if index < 3
            else Experts(checkpoint, index, device, packed=program.moe_packed_weights)
        )
        self.dense_input_weight = None
        if index < 3 and program.optimized:
            self.dense_input_weight, views = pack_output_projections(self.mlp[:2])
            self.mlp = (*views, self.mlp[2])

    def _mlp(self, x, weights):
        gate, up, down = weights
        if self.dense_input_weight is None:
            g = measured(
                self.program, "glm/mlp/gate_proj", self.program.linear, x, gate
            )
            u = measured(self.program, "glm/mlp/up_proj", self.program.linear, x, up)
        else:
            projected = measured(
                self.program,
                "glm/mlp/gate_up_projections",
                self.program.linear,
                x,
                self.dense_input_weight,
            )
            g, u = (
                projected[:, : gate.weight.shape[0]].contiguous(),
                projected[:, gate.weight.shape[0] :].contiguous(),
            )
        activated = measured(self.program, "glm/mlp/swiglu", self.program.swiglu, g, u)
        return measured(
            self.program, "glm/mlp/down_proj", self.program.linear, activated, down
        )

    def __call__(self, hidden, position, group, metadata=None):
        with scope(self.program, f"glm/layer.{self.index:02d}"):
            return self._forward(hidden, position, group, metadata)

    def _forward(self, hidden, position, group, metadata=None):
        program = self.program

        def op(name, function, *args, **kwargs):
            return measured(program, f"glm/{name}", function, *args, **kwargs)

        mixed, post, comb = op("attn/hc_pre", program.hc_pre, hidden, *self.attn_hc)
        normalized = op("attn/rms_norm", program.rms_norm, mixed, self.attn_norm)
        partial = (
            op(
                "attn/dsa",
                self.attention,
                normalized,
                [1],
                [position],
                _device_metadata=metadata,
            )
            if self.index % 4 == 3
            else op("attn/kda", self.attention, normalized)
        )
        op("attn/tp_all_reduce", distributed.all_reduce, partial, group=group)
        hidden = op("attn/hc_post", program.hc_post, partial, hidden, post, comb)
        mixed, post, comb = op("ffn/hc_pre", program.hc_pre, hidden, *self.ffn_hc)
        normalized = op("ffn/rms_norm", program.rms_norm, mixed, self.ffn_norm)
        if isinstance(self.mlp, Experts):
            indices, weights = op(
                "ffn/router", route, normalized, self.mlp.router, self.mlp.bias, program
            )
            if program.optimized and program.activation_quantization == "fp8":
                partial = op(
                    "ffn/grouped_experts",
                    program.grouped_moe,
                    normalized,
                    self.mlp.weights,
                    self.mlp.scales,
                    indices,
                    weights,
                    packed_weights=self.mlp.packed,
                )
            else:
                with scope(program, "glm/ffn/router_to_host"):
                    ids = indices[0].cpu().tolist()
                value = op(
                    "ffn/shared_expert", self._mlp, normalized, self.mlp.expert(288)
                ).float()
                for slot, expert in enumerate(ids):
                    with scope(program, f"glm/ffn/routed_expert/slot={slot}"):
                        contribution = self._mlp(normalized, self.mlp.expert(expert))
                        with scope(program, "glm/ffn/combine"):
                            value.add_(contribution.float() * weights[0, slot])
                partial = value.bfloat16()
        else:
            partial = op("ffn/dense", self._mlp, normalized, self.mlp)
        op("ffn/tp_all_reduce", distributed.all_reduce, partial, group=group)
        return op("ffn/hc_post", program.hc_post, partial, hidden, post, comb)

    def reset(self):
        if self.index % 4 == 3:
            self.attention.cache.reset(1)
        else:
            self.attention.reset()


class Model:
    def __init__(
        self,
        model_path,
        rank,
        device,
        capacity=256,
        group=None,
        cache_dir=None,
        progress=None,
        activation_quantization="bf16",
        compact_cache=False,
    ):
        inspect_model(model_path)
        if not distributed.is_initialized() or distributed.get_world_size(group) != 8:
            raise ContractError(
                "The standalone GLM decoder requires an initialized TP8 process group"
            )
        if distributed.get_rank(group) != rank or not 0 <= rank < 8:
            raise ContractError("GLM model rank differs from the TP8 group")
        if not 1 <= capacity <= 1048576:
            raise ContractError("GLM context capacity is outside the model limit")
        self.rank, self.group, self.capacity = rank, group, capacity
        self.position, self.poisoned = 0, False
        self.program = DSAProgram(
            device, cache_dir, activation_quantization=activation_quantization
        )
        self.device = self.program.device
        with Checkpoint(
            model_path, rank, cache_readers=True, read_backend="numpy"
        ) as checkpoint:
            self.embedding = checkpoint.tensor(
                PREFIX + "embed_tokens.weight", 0, self.device
            )
            self.head = LinearWeight(
                checkpoint.tensor("lm_head.weight", 0, self.device)
            )
            self.norm = checkpoint.tensor(PREFIX + "norm.weight", device=self.device)
            self.layers = []
            for index in range(45):
                self.layers.append(
                    Layer(checkpoint, index, self.program, capacity, compact_cache)
                )
                if progress:
                    progress(index + 1, torch.cuda.memory_allocated(self.device))
        self.graph = None
        if os.environ.get("SGLANG_AMD_GLM53_BODY_GRAPH") == "1":
            from .graph import BodyGraph

            self.graph = BodyGraph(self)

    @torch.inference_mode()
    def step(self, token, logits=True):
        if self.poisoned or self.position >= self.capacity or not 0 <= token < 154880:
            raise ContractError(
                "GLM step requires a valid token, remaining context and unpoisoned states"
            )
        try:
            local = token - self.rank * 19360
            if 0 <= local < 19360:
                hidden = self.embedding[local : local + 1].clone()
            else:
                hidden = torch.zeros(
                    (1, 4096), dtype=torch.bfloat16, device=self.device
                )
            measured(
                self.program,
                "glm/embedding/tp_all_reduce",
                distributed.all_reduce,
                hidden,
                group=self.group,
            )
            hidden = hidden.unsqueeze(1).expand(1, 4, 4096).contiguous()
            if self.graph is not None and self.position < 2048:
                result = self.graph.run(hidden, self.position, logits)
            else:
                self.program.graph_pool_limit = None
                result = self._body(hidden, self.position, logits=logits)
            self.position += 1
            if not logits:
                return None
            if not torch.isfinite(result).all():
                raise ContractError("GLM produced nonfinite logits")
            return result
        except Exception:
            self.poisoned = True
            raise

    def _body(self, hidden, position, metadata=None, logits=True):
        with scope(self.program, "glm/body"):
            for layer in self.layers:
                hidden = layer(hidden, position, self.group, metadata)
            if not logits:
                return None
            with scope(self.program, "glm/tail"):
                final = measured(
                    self.program,
                    "glm/tail/rms_norm",
                    self.program.rms_norm,
                    hidden.mean(1),
                    self.norm,
                )
                local_logits = measured(
                    self.program,
                    "glm/tail/lm_head",
                    self.program.linear,
                    final,
                    self.head,
                )
                gathered = [torch.empty_like(local_logits) for _ in range(8)]
                measured(
                    self.program,
                    "glm/tail/tp_all_gather",
                    distributed.all_gather,
                    gathered,
                    local_logits,
                    group=self.group,
                )
                return torch.cat(gathered, 1).float()

    def close(self):
        if self.graph is not None:
            self.graph.close()
            self.graph = None

    @torch.inference_mode()
    def reset(self):
        if self.poisoned:
            raise ContractError("A failed GLM model cannot be reset or reused")
        for layer in self.layers:
            layer.reset()
        self.position = 0
