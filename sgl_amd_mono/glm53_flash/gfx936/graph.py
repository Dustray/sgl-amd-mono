"""Owned GPU-body graphs with dynamic DSA positions and fatal replay validation.

Embedding stays outside; all 45 layers and optional logits/TP collectives are
captured. Eager startup traces supply verified operator plans for replay
profiling, where Python layer scopes do not execute again.
"""

import atexit
import gzip
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as distributed

from .contract import ContractError
from .profiling import install_program_ranges, scope


class BodyGraph:
    def __init__(self, model):
        if os.environ.get("HIP_GRAPH_ACCUMULATE_DISPATCH") != "0":
            raise ContractError(
                "Set HIP_GRAPH_ACCUMULATE_DISPATCH=0 before HIP initialization"
            )
        if (
            not model.program.optimized
            or model.program.activation_quantization != "fp8"
        ):
            raise ContractError(
                "Owned GPU-body graphs require the optimized FP8 kernel policy"
            )
        self.model, self.program = model, model.program
        binary = Path(self.program.manifest["command"][-1])
        self.directory = binary.parents[2] / "body_graph"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.hidden = torch.zeros(
            (1, 4, 4096), dtype=torch.bfloat16, device=model.device
        )
        self.positions = torch.zeros((1,), dtype=torch.int64, device=model.device)
        self.requests = torch.ones_like(self.positions)
        self.metadata = (self.requests, self.positions)
        self.graphs, self.outputs, self.plans = {}, {}, {}
        # One short-context graph avoids capturing a 256-list top-k merger.
        # Longer contexts use the eager path with a live-pool list count.
        self.program.graph_pool_limit = min(512, (self.model.capacity + 3) // 4)
        self.validated = set()
        self.executions = {False: 0, True: 0}
        install_program_ranges(self.program)
        self._closed = False
        self._capture()
        atexit.register(self.close)

    def tensors(self, position):
        for layer in self.model.layers:
            attention = layer.attention
            if layer.index % 4 == 3:
                for name, tensor in attention.cache.buffers().items():
                    if name == "kv":
                        view = tensor[1, position : position + 1]
                    elif name in ("index", "scale"):
                        view = tensor[1, position // 4 : position // 4 + 1]
                    else:
                        view = tensor[1]
                    yield f"layer.{layer.index}.{name}", view
            else:
                yield f"layer.{layer.index}.conv", attention.conv
                yield f"layer.{layer.index}.state", attention.state

    def snapshot(self, position=0):
        return [
            (name, tensor, tensor.clone()) for name, tensor in self.tensors(position)
        ]

    @staticmethod
    def restore(snapshot):
        for _, tensor, saved in snapshot:
            tensor.copy_(saved)

    def _body(self, logits):
        return self.model._body(self.hidden, 0, metadata=self.metadata, logits=logits)

    def _save(self, name, value):
        path = self.directory / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)

    def _template(self, logits):
        from sgl_amd_mono.common.operator_graph_profile import eager_graph_plan
        from sgl_amd_mono.common.profile_trace import read_trace

        self.program.profile_capture_active = True
        try:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
            ) as profile:
                with torch.profiler.record_function("inference/DECODE/step=0/batch=1"):
                    with scope(self.program, "glm/token/position=0"):
                        self._body(logits)
                torch.cuda.synchronize(self.model.device)
            path = (
                self.directory
                / f"template-rank-{self.model.rank}-logits-{int(logits)}.json"
            )
            profile.export_chrome_trace(str(path))
            events = read_trace(path)["traceEvents"]
            plan = eager_graph_plan(events)
            with (
                path.open("rb") as source,
                gzip.open(str(path) + ".gz", "wb", compresslevel=1) as output,
            ):
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
            path.unlink()
            return plan
        finally:
            self.program.profile_capture_active = False

    @torch.inference_mode()
    def _capture(self):
        original = self.snapshot()
        try:
            for logits in (False, True):
                distributed.barrier(
                    group=self.model.group, device_ids=[self.model.device.index]
                )
                for _ in range(2):
                    self._body(logits)
                torch.cuda.synchronize(self.model.device)
                self.restore(original)
                self.plans[str(int(logits))] = self._template(logits)
                self.restore(original)
                torch.cuda.synchronize(self.model.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = self._body(logits)
                self.graphs[logits], self.outputs[logits] = graph, output
                self.restore(original)
                torch.cuda.synchronize(self.model.device)
            self._save(
                f"operator-plan-rank-{self.model.rank}.json",
                {
                    "rank": self.model.rank,
                    "context": self.model.capacity,
                    "variants": self.plans,
                    "kernel_source_sha256": self.program.manifest["source_sha256"],
                    "graph_source_sha256": hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest(),
                },
            )
        finally:
            self.restore(original)
            torch.cuda.synchronize(self.model.device)

    @torch.inference_mode()
    def run(self, hidden, position, logits):
        for layer in self.model.layers:
            if layer.index % 4 == 3:
                cache = layer.attention.cache
                if cache.poisoned or cache.lengths[1] != position:
                    raise ContractError(
                        "Owned graph cache lengths do not match the next token position"
                    )
        self.hidden.copy_(hidden)
        self.positions.fill_(position)
        if logits not in self.validated:
            self._validate(logits)
        else:
            with scope(self.program, f"glm/graph/replay/logits={int(logits)}"):
                self.graphs[logits].replay()
        # Profiling-only synchronization bounds actual replay GPU events inside
        # the token scope. It adds no work to ordinary performance measurement.
        if self.program.profile_capture_active:
            torch.cuda.current_stream(self.model.device).synchronize()
        for layer in self.model.layers:
            if layer.index % 4 == 3:
                layer.attention.cache.lengths[1] = position + 1
        self.executions[logits] += 1
        return self.outputs[logits]

    def _validate(self, logits):
        before = self.snapshot(self.model.position)
        eager = self._body(logits)
        if eager is not None:
            eager = eager.clone()
        expected = self.snapshot(self.model.position)
        self.restore(before)
        with scope(self.program, f"glm/graph/replay/logits={int(logits)}"):
            self.graphs[logits].replay()
        torch.cuda.synchronize(self.model.device)
        failed = [
            name for name, tensor, saved in expected if not torch.equal(tensor, saved)
        ]
        logits_equal = eager is None or torch.equal(self.outputs[logits], eager)
        report = {
            "logits_variant": logits,
            "position": self.model.position,
            "passed": not failed and logits_equal,
            "cache_tensors": len(expected),
            "failed_cache_tensors": failed,
            "logits_bit_equal": logits_equal,
        }
        self._save(
            f"validation-rank-{self.model.rank}-logits-{int(logits)}.json", report
        )
        if not report["passed"]:
            raise ContractError(f"Owned GPU graph differs from eager: {report}")
        self.validated.add(logits)

    def close(self):
        if self._closed:
            return
        torch.cuda.synchronize(self.model.device)
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.outputs.clear()
        self._closed = True

    def status(self):
        return {
            "enabled": True,
            "operator_directory": str(self.directory),
            "validated_variants": sorted(map(int, self.validated)),
            "executions": {
                str(int(key)): value for key, value in self.executions.items()
            },
            "embedding": "eager",
            "layers_and_logits": "gpu_graph",
            "max_graph_position": min(2047, self.model.capacity - 1),
            "later_positions": "eager_dynamic_pool_selection",
            "profile_synchronizes_tokens": True,
        }
