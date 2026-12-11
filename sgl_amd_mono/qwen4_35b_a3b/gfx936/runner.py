# SPDX-License-Identifier: Apache-2.0
"""Qwen4 BF16 TP4 single-token decode on gfx936."""

from functools import wraps
import logging
import os

import torch

from sgl_amd_mono.qwen38_flash_next.gfx936.decode_io import DecodeIO
from sgl_amd_mono.qwen38_flash_next.gfx936.gdn import GDNAttention
from sgl_amd_mono.qwen38_flash_next.gfx936.ple import PLE
from sgl_amd_mono.qwen38_flash_next.gfx936.program import HCMix, PeerGroup, PostAttention
from sgl_amd_mono.qwen38_flash_next.gfx936.qsa import QSAAttention, cache_views
from sgl_amd_mono.qwen38_flash_next.gfx936.runner import FlashRuntime, error_metrics
from sgl_amd_mono.qwen4_35b_a3b import HF_CONFIG, INDEXER_CONFIG, LAYER_PATTERN


logger = logging.getLogger(__name__)
MAX_HC_NRMSE = 0.002
MAX_GDN_NRMSE = 0.006


def validate_server(args):
    expected = {
        "tp_size": 4,
        "dp_size": 1,
        "pp_size": 1,
        "attn_cp_size": 1,
        "ep_size": 1,
        "dtype": "bfloat16",
        "language_model_only": True,
        "quantization": None,
        "cuda_graph_backend_prefill": "disabled",
        "speculative_algorithm": None,
        "disable_overlap_schedule": True,
        "enable_linear_replayssm": False,
        "ple_offload_embedding": False,
        "kv_cache_dtype": "bfloat16",
        "page_size": 64,
        "moe_a2a_backend": "none",
    }
    mismatches = [
        f"{key}={getattr(args, key, None)!r} (requires {value!r})"
        for key, value in expected.items()
        if getattr(args, key, None) != value
    ]
    decode_graph = getattr(args, "cuda_graph_backend_decode", None)
    if decode_graph not in ("disabled", "full"):
        mismatches.append(f"cuda_graph_backend_decode={decode_graph!r} (requires 'disabled' or 'full')")
    if mismatches:
        raise ValueError("Qwen4 gfx936 decode configuration: " + ", ".join(mismatches))


def check_mix(name, actual, expected):
    errors = {}
    for part, value, reference in (
        ("mixed", actual[0], expected[0]),
        ("normalized", actual[1][1], expected[1][1]),
    ):
        metrics = error_metrics(value, reference)
        if not metrics["finite"] or metrics["nrmse"] >= MAX_HC_NRMSE:
            raise RuntimeError(f"Qwen4 HC {name} {part} failed against SGLang: {metrics}")
        errors[part] = metrics["nrmse"]
    return errors


class Qwen4Decode:
    @torch.inference_mode()
    def __init__(self, runner):
        from sglang.srt.distributed import get_tp_group

        self.runner = runner
        self.rank = runner.ps.tp_rank
        config = runner.model_config.hf_config.text_config
        expected_config = {**HF_CONFIG, **INDEXER_CONFIG, "source_model_type": "qwen4_moe", "norm_topk_prob": True}
        mismatches = [
            f"{key}={getattr(config, key, None)!r} (requires {value!r})"
            for key, value in expected_config.items()
            if getattr(config, key, None) != value
        ]
        layer_count = HF_CONFIG["num_hidden_layers"]
        if config.layer_types != list(LAYER_PATTERN) * (layer_count // len(LAYER_PATTERN)):
            mismatches.append("requires 30 GDN and 10 QSA layers, interleaved 3:1")
        if mismatches:
            raise ValueError("Qwen4 gfx936 HC checkpoint configuration: " + ", ".join(mismatches))
        model = runner.model.model
        if model.start_layer != 0 or model.end_layer != layer_count or len(model.layers) != layer_count:
            raise ValueError("Qwen4 gfx936 HC requires all target layers on each rank")
        modules = [
            (f"layer {index} {kind}", getattr(layer, f"{kind}_hyper_connection"))
            for index, layer in enumerate(model.layers)
            for kind in ("attn", "mlp")
        ]
        modules.append(("tail", model.hyper_connection_mixer))
        self.enabled = False
        self.capturing_graph = False
        self.steps = 0
        self.graph_replays = 0
        self.eager_steps = 0
        self.captured_batch_sizes = []
        self.kernel_count = len(modules)
        self.startup_max_nrmse = 0.0
        self.shadow_max_nrmse = 0.0
        device = model.hyper_connection_mixer.hc_norm.weight.device
        generator = torch.Generator(device=device).manual_seed(936)
        hidden = torch.randn((1, config.hc_count * config.hidden_size), generator=generator,
                             dtype=torch.bfloat16, device=device)
        self.executions = torch.zeros(1, dtype=torch.int32, device=device)
        self.gdn_executions = torch.zeros_like(self.executions)
        self.qsa_executions = torch.zeros_like(self.executions)
        self.post_executions = torch.zeros_like(self.executions)
        self.gdn_count = config.layer_types.count("linear_attention")
        self.qsa_count = layer_count - self.gdn_count
        self.layer_count = layer_count
        self.gdn_shadow = []
        self.qsa_shadow = []
        self.post_shadow = []
        self.ple_shadow = None
        self.io_shadow = {}
        self.tail_pending = None
        self.state = torch.zeros(12, dtype=torch.int32, device=device)
        mixers = {}
        for name, module in modules:
            mixer = HCMix(
                module.hc_norm.weight,
                module.input_mix_weight_down.weight,
                module.input_mix_weight_up.weight,
                qwen4_hc=True,
            )
            actual = mixer(hidden)
            errors = check_mix(name, actual, module.mix(hidden))
            if mixer.executions.item() != 1:
                raise RuntimeError(f"Qwen4 HC {name} did not complete its startup launch")
            self.startup_max_nrmse = max(self.startup_max_nrmse, *errors.values())
            mixer.state = self.state
            mixer.executions = self.executions
            mixers[id(module)] = mixer
        ple_layer, = [layer.ple for layer in model.layers if layer.ple is not None]
        self.peers = PeerGroup(device, self.rank, get_tp_group().cpu_group, qwen4=True)
        self.ple = PLE(ple_layer, self.peers)
        self.io = DecodeIO(runner.model, mixers[id(model.hyper_connection_mixer)], self.peers)
        self._wrap_io(runner.model)
        context = runner.server_args.context_length or runner.model_config.context_len
        for index, (kind, layer) in enumerate(zip(config.layer_types, model.layers)):
            mixer = mixers[id(layer.attn_hyper_connection)]
            gdn = kind == "linear_attention"
            kernel = GDNAttention(layer.linear_attn, mixer) if gdn else QSAAttention(layer, mixer, context)
            kernel.executions = self.gdn_executions if gdn else self.qsa_executions
            post = PostAttention(layer, self.peers)
            post.executions = self.post_executions
            self._wrap_layer(index, layer, kernel, post, gdn)
        self._wrap_forward(runner)
        logger.info("Qwen4 gfx936 HC rank %s validated %s real-weight mixers (max nrmse %.6g)",
                    self.rank, self.kernel_count, self.startup_max_nrmse)

    def _wrap_layer(self, index, layer, kernel, post, gdn):
        original = layer.forward
        run_attention = self._run_gdn if gdn else self._run_qsa

        @wraps(original)
        def forward(*args, **kwargs):
            if not self.enabled:
                return original(*args, **kwargs)

            hidden_states, residual = kwargs["hidden_states"], kwargs["residual"]
            batch = kwargs["forward_batch"]
            if hidden_states.shape[-1] == kernel.mixer.hidden:
                hidden_states = hidden_states.repeat(1, layer.hc_count)
            if layer.ple is not None:
                hidden_states = self._run_ple(layer.ple, hidden_states, residual, batch, kwargs["ple_batch"])

            attention, residuals = run_attention(index, layer, kernel, hidden_states, kwargs["positions"], batch)
            output = post(attention, residuals)
            if self.check_shadow:
                errors = check_mix(f"layer {index} attention", (kernel.mixed[:1], residuals), layer.attn_hyper_connection.mix(hidden_states))
                self.shadow_max_nrmse = max(self.shadow_max_nrmse, *errors.values())
                expected, intermediates = FlashRuntime.native_post(layer, attention, residuals, batch)
                matched_moe = layer.mlp(post.mixed[:1], batch)
                checks = {"output": error_metrics(output, expected), "moe_same_input": error_metrics(post.reduced_moe[:1], matched_moe)}
                checks.update({name: error_metrics(getattr(post, name)[:1], value) for name, value in intermediates.items()})
                self.post_shadow.append({"layer": index, **checks})
                for name, metrics in checks.items():
                    limit = 0.02 if name in ("reduced_moe", "moe_same_input") else 0.006
                    if not metrics["finite"] or metrics["nrmse"] >= limit:
                        raise RuntimeError(f"Qwen4 post layer {index} failed against SGLang: {checks}")
            return output, None

        layer.forward = forward

    def _run_gdn(self, index, layer, kernel, hidden, positions, batch):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        attention = layer.linear_attn
        backend = get_attn_backend().linear_attn_backend
        indices = backend.forward_metadata.mamba_cache_indices
        cache = backend.req_to_token_pool.mamba2_layer_cache(attention.layer_id)
        conv, ssm = cache.conv[0], cache.temporal
        if self.check_shadow:
            slot = indices.to(torch.int64)
            before = (conv.index_select(0, slot), ssm.index_select(0, slot))
        output, residuals = kernel(hidden, conv, ssm, indices)
        if self.check_shadow:
            actual = (conv.index_select(0, slot), ssm.index_select(0, slot))
            conv.index_copy_(0, slot, before[0])
            ssm.index_copy_(0, slot, before[1])
            try:
                reference = attention(kernel.mixed[:1], batch)
                checks = {"output": error_metrics(output, reference),
                          "conv": error_metrics(actual[0], conv.index_select(0, slot)),
                          "ssm": error_metrics(actual[1], ssm.index_select(0, slot))}
                if any(not m["finite"] or m["nrmse"] >= MAX_GDN_NRMSE for m in checks.values()):
                    raise RuntimeError(f"Qwen4 GDN layer {index} failed against SGLang: {checks}")
                self.gdn_shadow.append({"layer": index, **checks})
            finally:
                conv.index_copy_(0, slot, actual[0])
                ssm.index_copy_(0, slot, actual[1])
        backend._track_mamba_state_decode(batch, conv, ssm, indices, attention.layer_id)
        return output, residuals

    def _run_qsa(self, index, layer, kernel, hidden, positions, batch):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend().full_attn_backend
        pool = backend.token_to_kv_pool
        key, value = pool.get_key_buffer(index), pool.get_value_buffer(index)
        ring = pool.get_qsa_key_state_buffer(index)
        ring_positions = pool.qsa_rope_position_buffer
        compressed = pool.get_qsa_compressed_k_buffer(index)
        lengths = batch.seq_lens.to(torch.int32)
        requests, locations = batch.req_pool_indices, batch.out_cache_loc
        if self.check_shadow:
            key_view, value_view = cache_views(key, value)
            page, offset = locations // 64, locations % 64
            slot = requests * 4 + (lengths.to(torch.int64) - 1) % 4
            indexed = ((key_view, (page, offset)), (value_view, (page, offset)), (ring, slot),
                       (ring_positions, slot), (compressed, locations // 4))
            before = [tensor[row] for tensor, row in indexed]
        output, residuals = kernel(hidden, positions, lengths, requests, locations,
                                   backend.req_to_token_pool.req_to_token, key, value, ring, ring_positions, compressed)
        if self.check_shadow:
            actual = [tensor[row] for tensor, row in indexed]
            for (tensor, row), saved in zip(indexed, before):
                tensor[row] = saved
            try:
                reference = layer.self_attention(positions, kernel.mixed[:1], batch)
                names = ("key", "value", "ring", "ring_positions", "compressed")
                checks = {name: error_metrics(saved, tensor[row]) for name, saved, (tensor, row) in zip(names, actual, indexed)}
                checks["output"] = error_metrics(output, reference)
                if any(not m["finite"] or m["nrmse"] >= 0.008 for m in checks.values()):
                    raise RuntimeError(f"Qwen4 QSA layer {index} failed against SGLang: {checks}")
                self.qsa_shadow.append({"layer": index, **checks})
            finally:
                for (tensor, row), saved in zip(indexed, actual):
                    tensor[row] = saved
        return output, residuals

    def _run_ple(self, layer, hidden, residual, batch, ple_batch):
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool
        from sglang.srt.models.qwen4_exp import _ple_track_targets

        if not ple_batch.use_decode_fast_path or residual is not None:
            raise RuntimeError("Qwen4 fused PLE requires one decode token and a complete residual stream")
        conv = get_req_to_token_pool().short_conv_layer_cache(layer.layer_id)
        slots = ple_batch.state_indices
        if self.check_shadow:
            before = conv.index_select(0, slots)
        output = self.ple(hidden, ple_batch.ngram_context, slots, conv)
        if self.check_shadow:
            actual = conv.index_select(0, slots)
            conv.index_copy_(0, slots, before)
            try:
                expected = hidden + layer(hidden, batch, ple_batch)
                self.ple_shadow = {"output": error_metrics(output, expected),
                                   "conv": error_metrics(actual, conv.index_select(0, slots))}
                if any(not metrics["finite"] or metrics["nrmse"] >= 0.008 for metrics in self.ple_shadow.values()):
                    raise RuntimeError(f"Qwen4 PLE failed against SGLang: {self.ple_shadow}")
            finally:
                conv.index_copy_(0, slots, actual)
        track = _ple_track_targets(batch, ple_batch)
        if track is not None:
            track_indices, _ = track
            conv[track_indices] = conv.index_select(0, slots)
        return output

    def _wrap_io(self, model):
        embed = model.model.embed_tokens
        mixer = model.model.hyper_connection_mixer
        processor = model.logits_processor
        embed_native = embed.forward
        mix_native = mixer.mix
        head_native = processor._compute_lm_head
        gather_native = processor._logits_gatherer
        gather_attention_native = processor._gather_attn_tp_logits

        @wraps(embed_native)
        def embedding(input_ids, *args, **kwargs):
            if not self.enabled:
                return embed_native(input_ids, *args, **kwargs)
            output = self.io.entry(input_ids)
            if self.check_shadow:
                expected = embed_native(input_ids, *args, **kwargs).repeat(1, 4)
                metrics = error_metrics(output, expected)
                if not metrics["finite"] or metrics["max_absolute_error"] != 0:
                    raise RuntimeError(f"Qwen4 embedding failed against SGLang: {metrics}")
                self.io_shadow["embedding"] = metrics
            return output

        @wraps(mix_native)
        def mix(hidden):
            if not self.enabled:
                return mix_native(hidden)
            self.tail_pending = hidden
            return hidden[:, :self.io.mixer.hidden], (hidden, hidden)

        @wraps(head_native)
        def head(hidden, lm_head, embedding_bias=None):
            if not self.enabled:
                return head_native(hidden, lm_head, embedding_bias)
            pending = self.tail_pending
            if pending is None or lm_head is not model.lm_head or embedding_bias is not None or hidden.shape != (1, self.io.mixer.hidden):
                raise RuntimeError("Qwen4 decode tail requires a single row with the checkpoint LM head")
            logits, mixed = self.io.tail(pending)
            self.tail_pending = None
            if self.check_shadow:
                reference_mixed, _ = mix_native(pending)
                local = head_native(reference_mixed, lm_head, embedding_bias)
                gather = gather_attention_native if processor.use_attn_tp_group else gather_native
                expected = gather(local)
                checks = {"mixed": error_metrics(mixed, reference_mixed), "logits": error_metrics(logits, expected)}
                if any(not m["finite"] or m["nrmse"] >= 0.004 for m in checks.values()):
                    raise RuntimeError(f"Qwen4 logits tail failed against SGLang: {checks}")
                self.io_shadow.update(checks, argmax_equal=bool((logits.argmax(-1) == expected.argmax(-1)).all()))
            return logits

        def wrap_gather(original):
            @wraps(original)
            def gather(logits):
                if not self.enabled:
                    return original(logits)
                if logits.shape != (1, processor.vocab_size):
                    raise RuntimeError("Qwen4 decode tail returned an unexpected vocabulary layout")
                return logits

            return gather

        embed.forward = embedding
        mixer.mix = mix
        processor._compute_lm_head = head
        processor._logits_gatherer = wrap_gather(gather_native)
        processor._gather_attn_tp_logits = wrap_gather(gather_attention_native)

    @property
    def check_shadow(self):
        return self.steps == 0 and not self.capturing_graph

    @staticmethod
    def _supports_decode(batch):
        return (
            batch.forward_mode.is_decode()
            and batch.batch_size == 1
            and batch.input_ids.numel() == 1
            and getattr(batch, "input_embeds", None) is None
        )

    def capture_graph(self, original, graph_runner, *args, **kwargs):
        if list(graph_runner.capture_bs) != [1] or not graph_runner.disable_padding:
            raise ValueError("Qwen4 gfx936 full decode Graph requires capture batch size 1 and disabled graph padding")

        model = self.runner.model
        model_forward = model.forward
        # The graph runner calls the model directly and executes warmup forwards
        # before recording. Keep serving counters independent of those forwards.
        counters = [(counter, counter.clone()) for _, counter, _ in self._execution_counters()]
        captured_mono = False

        @wraps(model_forward)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            nonlocal captured_mono
            if not self._supports_decode(forward_batch):
                return model_forward(input_ids, positions, forward_batch, *args, **kwargs)
            enabled = self.enabled
            self.enabled = True
            try:
                result = model_forward(input_ids, positions, forward_batch, *args, **kwargs)
                if self.tail_pending is not None:
                    raise RuntimeError("Qwen4 decode Graph did not consume the final residual stream")
                captured_mono |= torch.cuda.is_current_stream_capturing()
                return result
            finally:
                self.enabled = enabled
                self.tail_pending = None

        model.forward = forward
        self.capturing_graph = True
        try:
            result = original(graph_runner, *args, **kwargs)
        finally:
            model.forward = model_forward
            self.capturing_graph = False
        if not captured_mono:
            raise RuntimeError("SGLang full decode Graph capture skipped Qwen4 Monokernel")
        torch.cuda.synchronize(self.peers.device)
        self.peers.check()
        with torch.inference_mode():
            for counter, value in counters:
                counter.copy_(value)
        self._check_executions()
        self.captured_batch_sizes = list(graph_runner.capture_bs)
        logger.info("Qwen4 gfx936 rank %s captured full decode Graph for batch sizes %s",
                    self.rank, self.captured_batch_sizes)
        return result

    def _wrap_forward(self, runner):
        original = runner.forward
        capture = None
        if directory := os.environ.get("SGLANG_AMD_QWEN4_PROFILE_DIR"):
            from .profiling import DecodeCapture

            capture = DecodeCapture(self, directory)

        @wraps(original)
        def forward(forward_batch, *args, **kwargs):
            if not self._supports_decode(forward_batch):
                return original(forward_batch, *args, **kwargs)
            self.enabled = True
            try:
                if capture is not None:
                    capture.begin(self.steps + 1)
                result = original(forward_batch, *args, **kwargs)
                if self.tail_pending is not None:
                    raise RuntimeError("Qwen4 decode did not consume the final residual stream")
                self.steps += 1
                if result.can_run_graph:
                    self.graph_replays += 1
                else:
                    self.eager_steps += 1
                if capture is not None:
                    capture.finish(self.steps, result.can_run_graph)
                if self.steps == 1:
                    self._check_executions()
                    if not result.can_run_graph:
                        logger.info("Qwen4 gfx936 rank %s serving shadow passed for %s GDN, %s QSA, %s post-attention layers, PLE and decode IO",
                                    self.rank, len(self.gdn_shadow), len(self.qsa_shadow), len(self.post_shadow))
                return result
            except BaseException:
                if capture is not None:
                    capture.detach()
                raise
            finally:
                self.enabled = False
                self.tail_pending = None

        runner.forward = forward

    def snapshot(self):
        counts = self._check_executions()
        return {
            "rank": self.rank,
            "decode_steps": self.steps,
            "graph_replays": self.graph_replays,
            "eager_steps": self.eager_steps,
            "captured_batch_sizes": self.captured_batch_sizes,
            "mixers_per_step": self.kernel_count,
            "kernel_executions": sum(count for name, count in counts.items() if name != "attention_and_tail"),
            "mix_executions": counts["attention_and_tail"] + counts["post"],
            "gdn_per_step": self.gdn_count,
            "gdn_executions": counts["gdn"],
            "gdn_shadow": self.gdn_shadow,
            "qsa_executions": counts["qsa"],
            "qsa_shadow": self.qsa_shadow,
            "post_executions": counts["post"],
            "post_shadow": self.post_shadow,
            "ple_executions": counts["ple"],
            "ple_shadow": self.ple_shadow,
            "embedding_executions": counts["embedding"],
            "tail_executions": counts["tail"],
            "io_shadow": self.io_shadow,
            "peer_sync": self.peers.check(),
            "startup_max_nrmse": self.startup_max_nrmse,
            "shadow_max_nrmse": self.shadow_max_nrmse if self.gdn_shadow else None,
        }

    def _execution_counters(self):
        return (
            ("attention_and_tail", self.executions, self.layer_count + 1),
            ("gdn", self.gdn_executions, self.gdn_count),
            ("qsa", self.qsa_executions, self.qsa_count),
            ("post", self.post_executions, self.layer_count),
            ("ple", self.ple.executions, 1),
            ("embedding", self.io.entry_executions, 1),
            ("tail", self.io.tail_executions, 1),
        )

    def _check_executions(self):
        counts = {}
        for name, counter, per_step in self._execution_counters():
            count = counter.item()
            if count != self.steps * per_step:
                raise RuntimeError(f"Qwen4 gfx936 rank {self.rank} {name} has {count} launches for {self.steps} decode steps")
            counts[name] = count
        return counts
