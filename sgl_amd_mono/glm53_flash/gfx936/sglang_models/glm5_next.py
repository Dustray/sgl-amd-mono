"""SGLang scheduler/API adapter around the checked TP8 serial token runtime.

Batch 1, no prefix caching/overlap/graphs/speculation. Attention/RNN caches are
owned by the decoder; SGLang's token pool accounts scheduling capacity only.
This is not native SGLang prefill or a whole-model fused monokernel.
"""

import atexit
import json
import os
from pathlib import Path

import torch
from sglang.srt.distributed import get_tp_group
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from torch import nn

from ..contract import ContractError
from ..reporting import StatusReporter
from ..runtime import Model
from ..serving import sampler_writable_logits, validate_token_batch


class OwnedAttentionBackend(AttentionBackend):
    """Metadata has already been checked by the model; all kernels use owned caches."""

    needs_cpu_seq_lens = False
    extend_dummy_seqs_capped_by_req_pool = True

    def __init__(self, runner):
        self.runner = runner

    def init_forward_metadata(self, forward_batch):
        if forward_batch.batch_size not in (0, 1):
            raise ContractError("GLM owned-cache serving supports batch size 1")

    def forward_extend(self, *args, **kwargs):
        raise ContractError(
            "GLM owned attention must execute through its model adapter"
        )

    def forward_decode(self, *args, **kwargs):
        raise ContractError(
            "GLM owned attention must execute through its model adapter"
        )


class Glm5NextForConditionalGeneration(nn.Module):
    def __init__(self, model_config, device):
        super().__init__()
        group = get_tp_group()
        self.config = model_config.hf_text_config
        self.quant_config = None
        self.start_layer, self.end_layer = 0, 45
        self.owner = None
        self.forward_calls = self.token_steps = self.resets = 0
        self.rank = group.rank_in_group
        self.report_dir = Path(os.environ["SGLANG_AMD_GLM53_FLASH_REPORT_DIR"])
        self.report_dir.mkdir(parents=True, exist_ok=True)

        def progress(layers, allocated):
            self._write(
                {
                    "rank": self.rank,
                    "stage": "loading",
                    "loaded_layers": layers,
                    "allocated_gib": allocated / 2**30,
                }
            )

        self.core = Model(
            model_config.model_path,
            self.rank,
            device,
            capacity=model_config.context_len,
            group=group.device_group,
            cache_dir=self.report_dir,
            progress=progress,
            activation_quantization="fp8",
            compact_cache=True,
        )
        self._write(self.status())
        self.reporter = StatusReporter(self._write)
        atexit.register(self.reporter.close)

    @property
    def layers(self):
        return self.core.layers

    def _write(self, value):
        path = self.report_dir / f"rank-{self.rank}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)

    def status(self):
        return {
            "rank": self.rank,
            "stage": "ready",
            "forward_calls": self.forward_calls,
            "token_steps": self.token_steps,
            "resets": self.resets,
            "position": self.core.position,
            "poisoned": self.core.poisoned,
            "cache_policy": "owned_contiguous_single_request",
            "activation_policy": "dynamic_fp8_128",
            "kernel_policy": "optimized"
            if self.core.program.optimized
            else "reference",
            "expert_output_tile": getattr(self.core.program, "moe_tile", 1),
            "expert_fp8_lookup": getattr(self.core.program, "moe_fp8_lut", False),
            "fp8_output_tile": getattr(self.core.program, "fp8_output_tile", 1),
            "parallel_dsa": getattr(self.core.program, "parallel_attention", False),
            "packed_dsa_absorb": self.core.program.optimized,
            "fused_rms": getattr(self.core.program, "fused_rms", False),
            "fused_swiglu": getattr(self.core.program, "fused_swiglu", False),
            "fused_routing_weights": self.core.program.optimized,
            "hc_prefetch": getattr(self.core.program, "hc_prefetch", 8),
            "moe_weight_layout": "output4_interleaved"
            if getattr(self.core.program, "moe_packed_weights", False)
            else "row_major",
            "packed_shared_input_projections": self.core.program.optimized,
            "packed_kda_input": self.core.program.optimized,
            "kernel_source_sha256": self.core.program.manifest["source_sha256"],
            "moe_execution": "grouped_gpu"
            if self.core.program.optimized
            else "serial_host",
            "native_prefill": False,
            "native_accuracy_accepted": False,
            "decode_graph": getattr(self.core, "graph", None) is not None,
            "body_graph": self.core.graph.status()
            if getattr(self.core, "graph", None) is not None
            else None,
            "status_reporting": "asynchronous_coalesced",
            "status_report_error": getattr(
                getattr(self, "reporter", None), "error", None
            ),
        }

    @torch.inference_mode()
    def forward(self, input_ids, positions, forward_batch):
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return LogitsProcessorOutput(
                next_token_logits=torch.empty(
                    (0, 154880), dtype=torch.float32, device=self.core.device
                )
            )
        if forward_batch.batch_size != 1 or mode.name not in ("EXTEND", "DECODE"):
            raise ContractError(
                "GLM owned-cache adapter requires one plain decode/prefill request"
            )
        if getattr(forward_batch, "return_logprob", False):
            raise ContractError(
                "GLM owned-cache adapter does not expose input logprobs"
            )
        tokens, offsets = input_ids.cpu().tolist(), positions.cpu().tolist()
        slots = forward_batch.req_pool_indices.cpu().tolist()
        if len(slots) != 1:
            raise ContractError(
                "GLM owned-cache adapter received multiple request slots"
            )
        reset = validate_token_batch(
            tokens,
            offsets,
            slots[0],
            self.owner,
            self.core.position,
            self.core.capacity,
            "decode" if mode.is_decode() else "extend",
        )
        if reset:
            self.core.reset()
            self.owner = slots[0]
            self.resets += 1
        logits = None
        for index, token in enumerate(tokens):
            logits = self.core.step(token, logits=index == len(tokens) - 1)
        self.token_steps += len(tokens)
        self.forward_calls += 1
        self.reporter.submit(self.status())
        return LogitsProcessorOutput(
            next_token_logits=sampler_writable_logits(logits)
        )

    def load_weights(self, *args, **kwargs):
        raise ContractError(
            "GLM owned-cache weights are immutable; restart the server to reload"
        )


EntryClass = Glm5NextForConditionalGeneration
