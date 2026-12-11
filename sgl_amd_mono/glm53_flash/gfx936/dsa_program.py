"""Checked HIP launches for GLM KPool and NoPE latent attention."""

import ctypes
import os

import torch

from .contract import ContractError
from .program import Program


class CacheArguments(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "kv",
            "key",
            "gate",
            "kv_norm",
            "ln_weight",
            "ln_bias",
            "ape",
            "requests",
            "positions",
            "kv_cache",
            "index_cache",
            "scales",
            "tail_key",
            "tail_gate",
        )
    ]
    _fields_ += [(name, ctypes.c_int) for name in ("slots", "capacity", "pools", "slot_base")]


class DSAProgram(Program):
    def __init__(self, device, cache_dir=None, activation_quantization="bf16"):
        super().__init__(
            device,
            cache_dir,
            unit="dsa.cpp",
            activation_quantization=activation_quantization,
        )
        self.parallel_attention = (
            os.environ.get("SGLANG_AMD_GLM53_PARALLEL_DSA", "1") == "1"
        )
        self.graph_pool_limit = None
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        signatures = {
            "glm_dsa_write": [ctypes.POINTER(CacheArguments), integer, ptr],
            "glm_dsa_quantize": [ptr] * 3 + [integer, ptr],
            "glm_dsa_score": [ptr] * 8 + [integer] * 4 + [ptr],
            "glm_dsa_sort": [ptr] * 5 + [integer] * 4 + [ptr],
            "glm_dsa_select": [ptr] * 3 + [integer, ptr],
            "glm_dsa_project": [ptr] * 3 + [integer] * 2 + [ptr],
            "glm_dsa_project_tiled": [ptr] * 3 + [integer] * 2 + [ptr],
            "glm_dsa_attention": [ptr] * 6 + [integer] * 4 + [ptr],
            "glm_dsa_attention_parallel": [ptr] * 8 + [integer] * 4 + [ptr],
        }
        for name, signature in signatures.items():
            function = getattr(self.library, name)
            function.argtypes, function.restype = signature, integer
        self.library.glm_dsa_cache_abi_bytes.argtypes = []
        self.library.glm_dsa_cache_abi_bytes.restype = integer
        if self.library.glm_dsa_cache_abi_bytes() != ctypes.sizeof(CacheArguments):
            raise ContractError("GLM gfx936 DSA cache argument ABI mismatch")

    def metadata(self, requests, positions):
        self._rows(len(requests))
        if len(positions) != len(requests):
            raise ContractError("DSA request and position counts differ")
        return (
            torch.tensor(requests, dtype=torch.int64, device=self.device),
            torch.tensor(positions, dtype=torch.int64, device=self.device),
        )

    def _metadata(self, requests, positions):
        rows = requests.numel()
        self._rows(rows)
        self._need(requests, (rows,), torch.int64)
        self._need(positions, (rows,), torch.int64)
        return rows

    def _cache(self, cache):
        if cache.poisoned:
            raise ContractError("Cannot use a poisoned DSA cache")
        slots = cache.requests + 1
        for tensor, shape, dtype in (
            (cache.kv, (slots, cache.capacity, 512), torch.bfloat16),
            (cache.index, (slots, cache.pools, 128), torch.uint8),
            (cache.scale, (slots, cache.pools), torch.float32),
            (cache.tail_key, (slots, 4, 128), torch.bfloat16),
            (cache.tail_gate, (slots, 4, 128), torch.bfloat16),
        ):
            if cache.compact_padding:
                if (
                    tensor.device != self.device
                    or tensor.dtype != dtype
                    or tuple(tensor.shape) != shape
                    or tensor.stride(0) != 0
                    or not tensor[1].is_contiguous()
                ):
                    raise ContractError("Invalid compact DSA cache backing")
            else:
                self._need(tensor, shape, dtype)

    def write_cache(
        self, kv, key, gate, norm, ln_weight, ln_bias, ape, requests, positions, cache
    ):
        rows = self._metadata(requests, positions)
        self._cache(cache)
        tensors = (
            kv,
            key,
            gate,
            norm,
            ln_weight,
            ln_bias,
            ape,
            requests,
            positions,
            cache.kv,
            cache.index,
            cache.scale,
            cache.tail_key,
            cache.tail_gate,
        )
        for tensor, shape, dtype in (
            (kv, (rows, 512), torch.bfloat16),
            (key, (rows, 128), torch.bfloat16),
            (gate, (rows, 128), torch.bfloat16),
            (norm, (512,), torch.bfloat16),
            (ln_weight, (128,), torch.float32),
            (ln_bias, (128,), torch.float32),
            (ape, (4, 128), torch.float32),
        ):
            self._need(tensor, shape, dtype)
        args = CacheArguments(
            *(t.data_ptr() for t in tensors),
            cache.requests + 1,
            cache.capacity,
            cache.pools,
            cache.slot_base,
        )
        self._call(self.library.glm_dsa_write, ctypes.byref(args), rows)

    def quantize_query(self, query):
        rows = query.shape[0]
        self._rows(rows)
        self._need(query, (rows, 32, 128))
        output = torch.empty(query.shape, dtype=torch.uint8, device=self.device)
        scales = torch.empty((rows, 32), dtype=torch.float32, device=self.device)
        self._call(
            self.library.glm_dsa_quantize,
            query.data_ptr(),
            output.data_ptr(),
            scales.data_ptr(),
            rows,
        )
        return output, scales

    def index_scores(self, query, query_scale, weights, requests, positions, cache):
        rows = self._metadata(requests, positions)
        self._cache(cache)
        self._need(query, (rows, 32, 128), torch.uint8)
        self._need(query_scale, (rows, 32), torch.float32)
        self._need(weights, (rows, 32), torch.float32)
        scores = torch.empty(
            (rows, cache.pools), dtype=torch.float32, device=self.device
        )
        self._call(
            self.library.glm_dsa_score,
            *(
                t.data_ptr()
                for t in (
                    query,
                    query_scale,
                    weights,
                    requests,
                    positions,
                    cache.index,
                    cache.scale,
                    scores,
                )
            ),
            rows,
            cache.requests + 1,
            cache.pools,
            cache.slot_base,
        )
        return scores

    def select_tokens(self, scores, positions, active_pools=None):
        rows, width = scores.shape
        self._rows(rows)
        if not 1 <= width <= 262144:
            raise ContractError(
                "DSA top-k supports 1..262144 complete-pool score columns"
            )
        self._need(scores, (rows, width), torch.float32)
        self._need(positions, (rows,), torch.int64)
        if active_pools is not None and not 0 <= active_pools <= width:
            raise ContractError("Active DSA pools exceed the score tensor")
        lists = 1
        while lists * 1024 < (width if active_pools is None else active_pools):
            lists *= 2
        values = torch.empty(
            (rows, lists, 512), dtype=torch.float32, device=self.device
        )
        indices = torch.empty((rows, lists, 512), dtype=torch.int32, device=self.device)
        self._call(
            self.library.glm_dsa_sort,
            scores.data_ptr(),
            None,
            values.data_ptr(),
            indices.data_ptr(),
            positions.data_ptr(),
            rows,
            width,
            lists,
            0,
        )
        while lists > 1:
            lists //= 2
            next_values = torch.empty(
                (rows, lists, 512), dtype=torch.float32, device=self.device
            )
            next_indices = torch.empty(
                (rows, lists, 512), dtype=torch.int32, device=self.device
            )
            self._call(
                self.library.glm_dsa_sort,
                values.data_ptr(),
                indices.data_ptr(),
                next_values.data_ptr(),
                next_indices.data_ptr(),
                positions.data_ptr(),
                rows,
                width,
                lists,
                1,
            )
            values, indices = next_values, next_indices
        selected = torch.empty((rows, 2051), dtype=torch.int32, device=self.device)
        self._call(
            self.library.glm_dsa_select,
            indices.data_ptr(),
            positions.data_ptr(),
            selected.data_ptr(),
            rows,
        )
        return selected

    def _project(self, x, weights, value, packed=False):
        rows = x.shape[0]
        self._rows(rows)
        self._need(x, (rows, 8, 512 if value else 256))
        self._need(weights, (8, 512, 256) if packed else (4096, 512))
        output = torch.empty(
            (rows, 8, 256 if value else 512), dtype=x.dtype, device=self.device
        )
        self._call(
            self.library.glm_dsa_project_tiled
            if packed or value and self.optimized
            else self.library.glm_dsa_project,
            x.data_ptr(),
            weights.data_ptr(),
            output.data_ptr(),
            rows,
            int(value),
        )
        return output

    def absorb(self, x, weights):
        return self._project(x, weights, False, packed=weights.ndim == 3)

    def value_project(self, x, weights):
        return self._project(x, weights, True)

    def attend(self, query, selected, requests, positions, cache):
        rows = self._metadata(requests, positions)
        self._cache(cache)
        self._need(query, (rows, 8, 512))
        self._need(selected, (rows, 2051), torch.int32)
        output = torch.empty_like(query)
        if self.optimized and self.parallel_attention:
            scores = torch.empty(
                (rows, 8, 2051), dtype=torch.float32, device=self.device
            )
            denominators = torch.empty(
                (rows, 8), dtype=torch.float32, device=self.device
            )
            self._call(
                self.library.glm_dsa_attention_parallel,
                *(
                    t.data_ptr()
                    for t in (
                        query,
                        selected,
                        requests,
                        positions,
                        cache.kv,
                        output,
                        scores,
                        denominators,
                    )
                ),
                rows,
                cache.requests + 1,
                cache.capacity,
                cache.slot_base,
            )
            return output
        self._call(
            self.library.glm_dsa_attention,
            *(
                t.data_ptr()
                for t in (query, selected, requests, positions, cache.kv, output)
            ),
            rows,
            cache.requests + 1,
            cache.capacity,
            cache.slot_base,
        )
        return output
