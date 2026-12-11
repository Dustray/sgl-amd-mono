"""Plain-decode DSA execution with explicitly owned contiguous request caches.

These buffers are not views of SGLang's paged cache. One row belongs to one
request, request 0 is reserved for padding, and each live request advances by
exactly one token. A failed stateful forward poisons the cache; there is no
fallback after a write. MTP and CUDA graph metadata are not supported here.
"""

import torch
import torch.nn.functional as F

from . import dsa_reference as reference
from .contract import ContractError
from .profiling import measured
from .reference import linear, rms_norm
from .weights import LinearWeight, pack_output_projections


class DSACache:
    def __init__(self, requests, capacity, device="cpu", compact_padding=False):
        if not 1 <= requests <= 8 or not 1 <= capacity <= 1048576:
            raise ContractError(
                "DSA cache requires 1..8 requests and capacity 1..1048576"
            )
        self.requests, self.capacity = requests, capacity
        if compact_padding and requests != 1:
            raise ContractError("Compact DSA padding requires one live request")
        self.compact_padding = compact_padding
        self.slot_base = 1 if compact_padding else 0
        self.pools = (capacity + 3) // 4
        slots = 1 if compact_padding else requests + 1
        self.kv = torch.zeros((slots, capacity, 512), dtype=torch.bfloat16, device=device)
        self.index = torch.zeros((slots, self.pools, 128), dtype=torch.uint8, device=device)
        self.scale = torch.ones((slots, self.pools), dtype=torch.float32, device=device)
        self.tail_key = torch.zeros(
            (slots, 4, 128), dtype=torch.bfloat16, device=device
        )
        self.tail_gate = torch.zeros_like(self.tail_key)
        if compact_padding:
            # The serving decoder always addresses live slot 1. Slot 0 is only
            # a skipped padding row, so both logical slots share one backing.
            for name in self.buffers():
                setattr(self, name, getattr(self, name).expand(2, *getattr(self, name).shape[1:]))
        self.lengths = [0] * (requests + 1)
        self.poisoned = False

    def buffers(self):
        return {
            name: getattr(self, name)
            for name in ("kv", "index", "scale", "tail_key", "tail_gate")
        }

    def clone(self, device=None):
        other = DSACache(
            self.requests, self.capacity, device or self.kv.device, self.compact_padding
        )
        for name, tensor in self.buffers().items():
            if self.compact_padding:
                getattr(other, name)[1].copy_(tensor[1])
            else:
                getattr(other, name).copy_(tensor)
        other.lengths = list(self.lengths)
        other.poisoned = self.poisoned
        return other

    def validate(self, requests, positions):
        if self.poisoned:
            raise ContractError("DSA cache was poisoned by a failed stateful forward")
        if not 1 <= len(requests) <= 8 or len(positions) != len(requests):
            raise ContractError("DSA requires 1..8 rows and one position per row")
        seen = set()
        for request, position in zip(requests, positions):
            if type(request) is not int or type(position) is not int:
                raise ContractError(
                    "DSA request slots and positions must be host integers"
                )
            if request == 0 and position == -1:
                continue
            if not 1 <= request <= self.requests or not 0 <= position < self.capacity:
                raise ContractError(
                    "DSA request or position is outside the owned cache"
                )
            if request in seen:
                raise ContractError(
                    "Plain DSA decode cannot write a request twice in one launch"
                )
            if position != self.lengths[request]:
                raise ContractError(
                    f"DSA request {request} expects position {self.lengths[request]}, got {position}"
                )
            seen.add(request)

    def commit(self, requests, positions):
        for request, position in zip(requests, positions):
            if request:
                self.lengths[request] = position + 1

    def reset(self, request):
        if self.poisoned or not 1 <= request <= self.requests:
            raise ContractError("Cannot reset an invalid or poisoned DSA cache")
        self.lengths[request] = 0
        self.tail_key[request].zero_()
        self.tail_gate[request].zero_()


class DSAAttention:
    def __init__(self, weights, cache, program=None):
        self.weights, self.cache, self.program = weights, cache, program
        self.index_norm_weight = weights["indexer.k_norm.weight"].float()
        self.index_norm_bias = weights["indexer.k_norm.bias"].float()
        self.index_ape = weights["indexer.index_kpool_compress_ape"].float()
        self.absorb_weight = None
        self.input_weight = self.index_input_weight = None
        if program is not None and program.optimized:
            self.input_weight, views = pack_output_projections(
                [weights["q_a_proj"], weights["kv_a_proj_with_mqa"]]
            )
            weights["q_a_proj"], weights["kv_a_proj_with_mqa"] = views
            self.index_input_weight, views = pack_output_projections(
                [
                    weights["indexer.wk"],
                    LinearWeight(weights["indexer.index_kpool_compress_gate"]),
                ]
            )
            weights["indexer.wk"] = views[0]
            weights["indexer.index_kpool_compress_gate"] = views[1].weight
            self.absorb_weight = (
                weights["kv_b_proj"]
                .weight.reshape(8, 512, 512)[:, :256]
                .transpose(1, 2)
                .contiguous()
            )

    def __call__(
        self, x, requests, positions, return_details=False, _device_metadata=None
    ):
        if _device_metadata is None:
            self.cache.validate(requests, positions)
        elif self.program is None or requests != [1]:
            raise ContractError(
                "Device metadata is reserved for the owned single-request GPU graph"
            )
        if (
            tuple(x.shape) != (len(requests), 4096)
            or x.dtype != torch.bfloat16
            or x.device != self.cache.kv.device
            or not x.is_contiguous()
        ):
            raise ContractError(
                "DSA input must be contiguous BF16 [rows,4096] on the cache device"
            )
        w, cache, program = self.weights, self.cache, self.program

        def project(value, weight, name):
            function = program.linear if program is not None else linear
            return measured(program, f"glm/dsa/{name}", function, value, weight)

        if self.input_weight is None:
            qa_input = project(x, w["q_a_proj"], "q_a_proj")
            kv = project(x, w["kv_a_proj_with_mqa"], "kv_a_proj_with_mqa")
        else:
            input_projections = project(x, self.input_weight, "q_a_kv_a_projections")
            qa_input = input_projections[:, :1536].contiguous()
            kv = input_projections[:, 1536:].contiguous()
        qa = measured(
            program,
            "glm/dsa/q_a_norm",
            program.rms_norm if program is not None else rms_norm,
            qa_input,
            w["q_a_layernorm.weight"],
        )
        query = project(qa, w["q_b_proj"], "q_b_proj").reshape(-1, 8, 256)
        iq = project(qa, w["indexer.wq_b"], "indexer.wq_b").reshape(-1, 32, 128)
        if self.index_input_weight is None:
            ik = project(x, w["indexer.wk"], "indexer.wk")
            gate = project(
                x,
                LinearWeight(w["indexer.index_kpool_compress_gate"]),
                "indexer.compress_gate",
            )
        else:
            index_inputs = project(
                x, self.index_input_weight, "indexer.key_gate_projections"
            )
            ik, gate = (
                index_inputs[:, :128].contiguous(),
                index_inputs[:, 128:].contiguous(),
            )
        # Native weights_proj is FP32 even though its checkpoint tensor is BF16.
        head_weights = measured(
            program,
            "glm/dsa/indexer.head_weights",
            F.linear,
            x.float(),
            w["indexer.weights_proj"].weight.float(),
        )
        args = (
            kv,
            ik,
            gate,
            w["kv_a_layernorm.weight"],
            self.index_norm_weight,
            self.index_norm_bias,
            self.index_ape,
        )
        try:
            if program is None:
                reference.write_cache(*args, requests, positions, cache)
                iq8, iq_scale = reference.quantize_index(reference.hadamard(iq))
                scores = reference.index_scores(
                    iq8, iq_scale, head_weights, requests, positions, cache
                )
                selected = reference.select_tokens(scores, positions)
                absorbed = reference.absorb(query, w["kv_b_proj"].weight)
                latent = reference.attend(
                    absorbed, selected, requests, positions, cache
                )
                values = reference.value_project(latent, w["kv_b_proj"].weight)
            else:
                metadata = (
                    program.metadata(requests, positions)
                    if _device_metadata is None
                    else _device_metadata
                )
                program.write_cache(*args, *metadata, cache)
                iq8, iq_scale = program.quantize_query(iq)
                scores = program.index_scores(
                    iq8, iq_scale, head_weights, *metadata, cache
                )
                selected = program.select_tokens(
                    scores,
                    metadata[1],
                    active_pools=program.graph_pool_limit
                    if program.graph_pool_limit is not None
                    else max((position + 1) // 4 for position in positions),
                )
                absorbed = program.absorb(
                    query,
                    self.absorb_weight
                    if self.absorb_weight is not None
                    else w["kv_b_proj"].weight,
                )
                latent = program.attend(absorbed, selected, *metadata, cache)
                values = program.value_project(latent, w["kv_b_proj"].weight)
            result = project(values.flatten(1), w["o_proj"], "o_proj")
            # Reserved graph/padding rows have no cache effect or model output.
            for row, request in enumerate(requests):
                if not request:
                    result[row].zero_()
            if _device_metadata is None:
                cache.commit(requests, positions)
        except Exception:
            cache.poisoned = True
            raise
        if return_details:
            return result, {
                "query": query,
                "index_query": iq8,
                "index_query_scale": iq_scale,
                "scores": scores,
                "selected": selected,
                "absorbed": absorbed,
                "latent": latent,
                "values": values,
                "raw_kv": kv,
                "raw_key": ik,
                "raw_index_query": iq,
                "gate": gate,
                "head_weights": head_weights,
            }
        return result
