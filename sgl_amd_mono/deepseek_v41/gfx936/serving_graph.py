# SPDX-License-Identifier: Apache-2.0
"""HIP graphs for the target layer stack, outside SGLang graph capture."""

from copy import copy
import ctypes
import os

import torch
import torch.distributed as dist

from sgl_amd_mono.common.peer import hip_runtime

from .serving import _capture_counts, _count, _decode_rows


def _node_count(graph):
    count = ctypes.c_size_t()
    status = hip_runtime().hipGraphGetNodes(
        ctypes.c_void_p(graph.raw_cuda_graph()), None, ctypes.byref(count),
    )
    if status:
        raise RuntimeError(f"hipGraphGetNodes failed with status {status}")
    return count.value


class LayerGraph:
    """Each active DP rank owns its paged KV cache."""

    def __init__(self, body, source, phase, batch, backend, inputs, aux, layers, step, *, peer_k1=False):
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        owner = (bool(_decode_rows(batch)[parallel.tp_rank]) if source[0] < 0
                 else parallel.tp_rank == source[0])
        # No peer may enter K2 while the owner is still instantiating the graph
        # or has rejected its capture. Agree over the CPU group once per source.
        error = None
        try:
            if inputs[1].numel() != (source[1] if owner else 0):
                raise ValueError("Local positions disagree with DP ownership")
            self.pages = None
            if owner:
                pages = getattr(backend, "_mono_pages", None)
                if (pages is None or backend.forward_metadata is not pages.metadata
                        or backend.token_to_kv_pool.request_window is not None
                        or backend.get_swa_out_cache_loc(batch).data_ptr()
                        != pages.metadata.core_attn_metadata.swa_out_cache_loc.data_ptr()):
                    raise ValueError("Target graph requires persistent monokernel attention metadata")
                self.pages = pages
            self.inputs = tuple(torch.empty_like(t) if t is not None else None for t in inputs)
            # K1 writes each capture directly into its columns. Keep one
            # contiguous output so replay needs just one D2D transfer.
            self.aux_layers, output = aux
            self.aux = torch.empty_like(output) if output is not None else None
            self.counts = {}
            self.timeline = None
            capture_step = step
            if os.environ.get("SGLANG_AMD_DSV41_PROFILE_DIR"):
                from sgl_amd_mono.common.galaxyprof import Frame, library

                self.timeline = Frame(library("deepseek"), inputs[1].numel(), peer_k1 and not owner)
                capture_step = (step[0], step[1], self.timeline)
            self.graph = torch.cuda.CUDAGraph(keep_graph=True)
            # Only record launches. No warmup forward may mutate the ring,
            # Engram history or peer epochs a second time for this token.
            with torch.cuda.stream(torch.cuda.Stream(device=inputs[0].device)):
                self.graph.capture_begin(capture_error_mode="thread_local")
                token = _capture_counts.set(self.counts)
                try:
                    hidden, pos, ids, hashes, req, valid = self.inputs
                    static = copy(batch)
                    static.req_pool_indices = req
                    self.output = body(capture_step, hidden, pos, ids, hashes, static, valid,
                                       (self.aux_layers, self.aux))
                finally:
                    _capture_counts.reset(token)
                    self.graph.capture_end()
            k1 = self.counts.get(f"K1.candidate.{phase}", 0)
            k2 = self.counts.get(f"K2.full.candidate.{phase}", 0)
            nodes = _node_count(self.graph)
            if k1 != (layers if owner or peer_k1 else 0) or k2 != layers or nodes != k1 + k2:
                raise RuntimeError(f"Unexpected rank {parallel.tp_rank} graph: {nodes} nodes, K1={k1}, K2={k2}")
            self.graph.instantiate()
        except Exception as exc:
            error = f"rank {parallel.tp_rank}: {exc!r}"
        key = tuple(_decode_rows(batch)) if source[0] < 0 else source
        self.agree(parallel, key, error)
        _count(f"graph.{phase}.captures")
        _count(f"graph.{phase}.nodes", nodes)

    @staticmethod
    def agree(parallel, key, error=None):
        states = [None] * parallel.tp_size
        dist.all_gather_object(states, (key, error), group=parallel.tp_group.cpu_group)
        if any(state != (key, None) for state in states):
            raise RuntimeError(f"gfx936 layer graph capture failed: {states}")

    def replay(self, phase, backend, inputs, aux, capture=None):
        if self.pages is not None and backend.forward_metadata is not self.pages.metadata:
            raise RuntimeError("Target graph attention metadata changed")
        layers, output = aux
        if layers != self.aux_layers or (output is None) != (self.aux is None):
            raise RuntimeError("DSpark capture layers changed")
        for index, (dst, src) in enumerate(zip(self.inputs, inputs, strict=True)):
            if dst is None and src is None:
                continue
            if (dst is None or src is None or dst.shape != src.shape or dst.dtype != src.dtype
                    or dst.device != src.device):
                raise RuntimeError(f"Target graph {phase} input {index} layout changed: "
                                   f"{getattr(dst, 'shape', None)} -> {getattr(src, 'shape', None)}")
            if src.numel():
                dst.copy_(src)
        self.graph.replay()
        if capture is not None:
            if self.timeline is None:
                raise RuntimeError("Target graph was captured without monokernel profiling buffers")
            capture.adopt(self.timeline)
        if output is not None and output.numel():
            output.copy_(self.aux)
        for key, count in self.counts.items():
            _count(key, count)
        _count(f"graph.{phase}.replays")
        return self.output
