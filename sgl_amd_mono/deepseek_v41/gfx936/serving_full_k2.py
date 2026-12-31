# SPDX-License-Identifier: Apache-2.0
"""Target K2 at the native mHC boundary in DTK's TP8/EP8/DP8 serving path."""

import gc
import os
from functools import partial
from math import prod

import torch

from sgl_amd_mono.common.peer import PeerBuffer

from . import GRAPH_ENV, PEER_K1_ENV, greedy_head, serving_head
from .k2 import ops
from .rank_cache import ROUTED_ENV
from .serving import _check_exchange, _compare, _count, _decode_rows, _exchanges, _step
from .serving_full_k1 import FullK1, _output_views, _projection, compare_front


def _down_projection(layer, n, k):
    if layer.bias is not None or layer.use_decode_attn_tp or layer.use_dp_attention_reduce:
        raise ValueError("dense down requires a bias-free local output")
    return _projection(layer, n, k)


def _pack_decode_wo_a(group):
    # Each lane reads two successive BF16 MMAC operands as a single 16-byte vector.
    return group.view(64, 16, 128, 2, 4, 4).permute(0, 2, 4, 1, 3, 5).contiguous()


def _pack_router_shard(weight, rank):
    if weight.dtype == torch.float32:
        return weight.view(8, 48, 5120)[rank]
    # Preserve the two consecutive BF16 operands in each 32-wide MMAC stripe.
    return weight.view(8, 8, 6, 160, 4, 8)[rank].permute(0, 2, 3, 1, 4).contiguous()


def _pack_shared_shard(weight, scale, rank, halves):
    _, width = weight.shape
    rows = scale.numel() // halves
    local = rows // 8
    first = rank * local
    shard = weight.view(halves, rows, width)[:, first:first + local]
    tiles = shard.view(halves, local // 16, 16, width // 64, 64)
    packed = tiles.transpose(2, 3).contiguous().view(halves * local // 16, width // 64, 16 * 64)
    return packed, scale.view(halves, rows)[:, first:first + local].contiguous().flatten()


def _expert_weights(mlp, routed_expert_tp8=False):
    experts = mlp.experts
    if not hasattr(experts, "_mono_tp8_weights") and (
            not experts.use_hcu_w4a8_reference or experts.w4a8_ll_padded_intermediate_size != 2304):
        raise ValueError("gfx936 requires the HIPC W4A8 EP weight layout")
    shared = mlp.shared_experts
    if routed_expert_tp8:
        # K2 receives routed TP8 tensors separately from the shared weights.
        routed = (torch.empty(0, dtype=torch.int8, device=shared.gate_up_proj.weight.device),) * 4
    else:
        routed = (
            getattr(experts, "w13_weight_low_latency", experts.w13_weight), experts.w13_weight_scale,
            getattr(experts, "w2_weight_low_latency", experts.w2_weight), experts.w2_weight_scale,
        )
    return (
        *routed, *_projection(shared.gate_up_proj, 4608, 5120), *_down_projection(shared.down_proj, 5120, 2304),
    )


class Exchange:
    def __init__(self, device, parallel):
        self.device = device
        self.parallel = parallel
        self.rank = parallel.tp_rank
        self.op = ops()
        mailbox_bytes, scratch_bytes, khz = self.op.sizes()
        self.timeout = 10_000 * khz
        self.mailbox = PeerBuffer(mailbox_bytes, parallel.tp_group.cpu_group, self.rank, 8, self.device)
        self.fault = self.mailbox.bytes.narrow(0, self.op.fault_offset(), 4).view(torch.int32)
        self.scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=self.device)

    def check_exchange(self):
        pending = _exchanges.get()
        if pending is None:
            _check_exchange(self.fault)
            return
        # Queue one four-byte read after the entire stack. Do not block
        # submission of the HC head, draft or sampling work.
        status = self.fault.to("cpu", non_blocking=True)
        pending.append((torch.cuda.current_stream(self.device).record_event(), status))


def _reshard_routed(experts, parallel):
    # Send each destination its output rows from all 48 local EP experts.
    # The received chunks are already in global expert order.
    def exchange(local):
        send = local.unflatten(1, (8, -1)).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        torch.distributed.all_to_all_single(recv, send, group=parallel.tp_group.device_group)
        return recv.flatten(0, 1)

    def projections(weight, count):
        # Invert expert::hipc_base's row/depth permutation as a view. The
        # one contiguous copy above packs the HIPC words for the exchange.
        local, rows, width = weight.shape
        tiles = weight.view(torch.int32).view(local, width // 32, rows // 32, 4, 4, 4, 2, 2)
        tiles = tiles.permute(0, 2, 5, 4, 6, 1, 3, 7)
        return tuple(exchange(part).view(-1, rows // (8 * count), width // 4) for part in tiles.chunk(count, 1))

    w1, w3 = projections(getattr(experts, "w13_weight_low_latency", experts.w13_weight), 2)
    (w2,) = projections(getattr(experts, "w2_weight_low_latency", experts.w2_weight), 1)
    # HIPC incorporates 1/16 in the scales. TP8 shifts the dot back first.
    s1, s3 = (experts.w13_weight_scale.squeeze(-1) * 16).bfloat16().chunk(2, 1)
    s2 = (experts.w2_weight_scale.squeeze(-1) * 16).bfloat16()
    return w1, exchange(s1), w3, exchange(s3), w2, exchange(s2)


class FullK2(Exchange):
    def __init__(self, model, parallel):
        from sglang.srt.runtime_context import get_spec

        super().__init__(model.embed_tokens.weight.device, parallel)
        self.model = model
        self.shadow_offsets = self.op.shadow_offsets()
        # Local MLA consumes every Q before the combine overwrites this buffer.
        # This keeps repeated split reads out of the uncached peer mailbox.
        self.local_query = self.shadow_intermediates(6)[0]
        embeddings = self.mailbox.bytes.narrow(0, self.op.engram_offset(), 6 * 6144 * 2)
        # TP attention reads each rank's own group. Other paths
        # gather the disjoint groups in the owner's buffer.
        queries = self.mailbox.bytes.narrow(0, self.op.query_offset(), 6 * 32768 * 2)
        self.front = FullK1(model, embeddings.view(torch.bfloat16).view(6, 6144),
                            queries.view(torch.bfloat16).view(6, 64, 512))
        self.layers = {}
        self.decode_weights = {}
        self.verify_wo_a = {}
        self.sharded_shared_weights = {}
        self.local_weights = {}
        self.routed_tp8_weights = {}
        self.graphs = {} if os.environ.get(GRAPH_ENV) == "1" else None
        self.engram_wkv_tp8 = os.environ.get("SGLANG_AMD_DSV41_ENGRAM_WKV_TP8") == "1"
        self.routed_expert_tp8 = os.environ.get(ROUTED_ENV) == "1"
        # Routed TP8 already partitions both shared projections.
        self.shared_expert_tp8 = (not self.routed_expert_tp8 and
                                  os.environ.get("SGLANG_AMD_DSV41_SHARED_EXPERT_TP8") == "1")
        self.peer_k1 = os.environ.get(PEER_K1_ENV) == "1"
        self.qkv_tp8 = self.peer_k1 or os.environ.get("SGLANG_AMD_DSV41_QKV_TP8") == "1"
        # Local-head attention can use the same device grid barrier with or
        # without graph capture. Keep EP8's cooperative launch when unsharded.
        local_grid = (self.graphs is not None or self.qkv_tp8 or self.shared_expert_tp8 or
                      self.engram_wkv_tp8 or self.routed_expert_tp8)
        self.grid_counter = torch.zeros(1, dtype=torch.int32, device=self.device) if local_grid else None
        ordinary = get_spec().speculative_algorithm is None
        if self.qkv_tp8:
            for rows in (1, 6):
                outputs = self.front.outputs[rows]
                raw = self.mailbox.bytes.narrow(0, self.op.raw_qkv_offset(), outputs[6].nbytes)
                self.front.outputs[rows] = (*outputs[:6], raw.view(torch.bfloat16).view_as(outputs[6]), outputs[7])
        self.tp_cache = None
        if self.peer_k1 or self.routed_expert_tp8:
            self.tp_cache = PeerBuffer(self.op.tp_cache_bytes(), parallel.tp_group.cpu_group,
                                       self.rank, 8, self.device)
        for layer in model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            layout = (attn.attn_tp_size, attn.n_local_heads, attn.n_local_groups, attn.o_lora_rank)
            if layout != (1, 64, 8, 1024) or mlp.num_fused_shared_experts:
                raise ValueError(f"Unsupported gfx936 full K2 geometry in layer {attn.layer_id}")
            wo_b = _down_projection(attn.wo_b, 5120, 8192)
            norm_weight = layer._post_attention_layernorm_weight_bf16
            if norm_weight is None:
                norm_weight = layer.post_attention_layernorm.weight
            expert_weights = _expert_weights(mlp, self.routed_expert_tp8)
            router = _pack_router_shard(mlp.gate.weight, self.rank) if self.routed_expert_tp8 else mlp.gate.weight
            weights = (
                attn.wo_a.weight.view(8, 1024, 4096), *wo_b,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, norm_weight,
                router, *expert_weights, *self.front.layers[attn.layer_id][0][8:10],
            )
            if self.shared_expert_tp8 or self.routed_expert_tp8:
                shared = (
                    *_pack_shared_shard(weights[12], weights[13], self.rank, 2),
                    *_pack_shared_shard(weights[14], weights[15], self.rank, 1),
                )
                if self.routed_expert_tp8:
                    # Keep views of the native router and shared expert for local DP rows.
                    self.local_weights[attn.layer_id] = (*weights[:7], mlp.gate.weight, *weights[8:16])
                    weights = (*weights[:12], *shared, *weights[16:])
                else:
                    self.sharded_shared_weights[attn.layer_id] = shared
            freq = torch.view_as_real(attn.freqs_cis).flatten(-2)
            routing = (None, mlp.topk.tid2eid) if mlp.is_hash else (mlp.gate.e_score_correction_bias, None)
            params = (
                mlp.routed_scaling_factor, mlp.experts.should_fuse_routed_scaling_factor_in_topk,
                layer.hc_eps, layer.rms_norm_eps, layer.post_attention_layernorm.variance_epsilon,
                layer.hc_sinkhorn_iters,
            )
            self.layers[attn.layer_id] = (weights, self._outputs(), freq, routing, params)
            if ordinary:
                self.decode_weights[attn.layer_id] = (_pack_decode_wo_a(weights[0][self.rank]), *weights[1:])
            elif self.routed_expert_tp8:
                # Preserve the verify dot's adjacent 8 BF16 values in each lane.
                group = weights[0][self.rank]
                self.verify_wo_a[attn.layer_id] = group.view(64, 16, 128, 4, 8).permute(0, 2, 3, 1, 4).contiguous()

    def prepare_routed_layers(self):
        if not self.routed_expert_tp8 or len(self.routed_tp8_weights) == len(self.layers):
            return
        direct = hasattr(self.model.layers[0].mlp.experts, "_mono_tp8_weights")
        for layer in self.model.layers:
            experts = layer.mlp.experts
            layer_id = layer.self_attn.layer_id
            experts.forward = partial(self._routed_prefill, layer_id)
            if direct:
                self.routed_tp8_weights[layer_id] = experts._mono_tp8_weights
                del experts._mono_tp8_weights
                continue
            # Without a rank cache DTK loads the original checkpoint as EP8.
            self.routed_tp8_weights[layer_id] = _reshard_routed(experts, self.parallel)
            for prefix in ("w13", "w2"):
                for suffix in ("_weight_low_latency", "_weight", "_weight_scale"):
                    name = prefix + suffix
                    if hasattr(experts, name):
                        delattr(experts, name)
        if direct:
            # The checkpoint reshard also initializes the TP device group.
            # Do this before graph capture even when the weights are ready.
            torch.distributed.barrier(group=self.parallel.tp_group.device_group, device_ids=[self.device.index])
        else:
            gc.collect()
            torch.cuda.empty_cache()
            self.parallel.tp_group.barrier()

    def _routed_prefill(self, layer_id, hidden_states, topk_output):
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch

        return self.op.routed_prefill(
            hidden_states, topk_output.topk_ids, topk_output.topk_weights, self.routed_tp8_weights[layer_id],
            get_dp_global_num_tokens(), get_is_extend_in_batch(), self.mailbox.addresses, self.mailbox.bytes,
            self.scratch, self.rank, self.timeout,
        )

    def _outputs(self):
        # Already queued work must see initialized inputs even on a
        # first-step EP timeout. The scheduler discards the failed result.
        return _output_views(torch.zeros((6, *shape), dtype=dtype, device=self.device) for shape, dtype in (
            ((5120,), torch.bfloat16), ((4, 5120), torch.bfloat16), ((4,), torch.float32),
            ((4,), torch.float32), ((4, 4), torch.float32), ((4, 5120), torch.bfloat16),
        ))

    def run(self, attn, q, positions, ids, valid_count, backend, views, residual, coefficients, defer, timeline,
            hashes, source, engram_wkv_tp8=False, shared_expert_tp8=False, qkv_tp8=False, peer_k1=False,
            peer_timeline=None, routed_expert_tp8=False):
        routed_weights = None
        if routed_expert_tp8:
            routed_weights = self.routed_tp8_weights.get(attn.layer_id)
            if routed_weights is None:
                raise RuntimeError(f"Missing routed TP8 weights for layer {attn.layer_id}")
        weights, buffers, freq, routing, params = self.layers[attn.layer_id]
        kv_peers = (self.tp_cache.addresses if source[0] >= 0 and (qkv_tp8 or routed_expert_tp8)
                    and self.tp_cache is not None else None)
        if routed_expert_tp8 and source[0] < 0:
            weights = self.local_weights[attn.layer_id]
            if source[1] == 6:
                weights = (self.verify_wo_a[attn.layer_id], *weights[1:])
        elif source[0] >= 0 and source[1] == 1:
            weights = self.decode_weights[attn.layer_id]
        elif routed_expert_tp8 and kv_peers is not None:
            weights = (self.verify_wo_a[attn.layer_id], *weights[1:])
        if shared_expert_tp8:
            weights = (*weights[:12], *self.sharded_shared_weights[attn.layer_id], *weights[16:])
        rows = q.shape[0]
        swa, extra, pages = _cache_inputs(backend, attn, rows, views)
        lookup = None, ()
        if attn.layer_id in self.front.shards:
            j, shard = self.front.shards[attn.layer_id]
            lookup = hashes[:, j], shard
            if engram_wkv_tp8:
                weights += self.front.layers[attn.layer_id + 1][1][1:3]
        if qkv_tp8:
            weights += self.front.layers[attn.layer_id][0][4:8]
            if not rows and kv_peers is not None:
                if attn.indexer is not None:
                    weights += self.front.layers[attn.layer_id][2][:2]
                if source[1] == 6:
                    weights += (self.front.layers[attn.layer_id][0][1],)
        outputs = buffers[rows]
        launch_args = (
            q, positions, freq, attn.attn_sink, swa, extra, *pages, backend.softmax_scale,
            weights if source[0] >= 0 else weights[:16], (residual, *coefficients), outputs,
            *routing, ids, valid_count,
            self.mailbox.addresses, self.mailbox.bytes, self.scratch, self.rank, self.timeout,
            *params, not defer, timeline, *lookup, *source, self.grid_counter, shared_expert_tp8, qkv_tp8,
            peer_k1, peer_timeline, kv_peers, attn.layer_id, attn.indexer is not None,
        )
        if routed_expert_tp8:
            launch_args += (True, *routed_weights)
        self.op.launch(*launch_args)
        return outputs

    def shadow_intermediates(self, rows):
        shapes = ((64, 512), (5120,), (5120,), (5120,))
        return tuple(
            self.scratch.narrow(0, offset, 2 * rows * prod(shape))
            .view(torch.bfloat16).view(rows, *shape)
            for offset, shape in zip(self.shadow_offsets[:4], shapes)
        )

    def shadow_routes(self, rows):
        weight_offset, id_offset = self.shadow_offsets[4:]
        weights = self.scratch.narrow(0, weight_offset, rows * 6 * 4).view(torch.float32)
        ids = self.mailbox.bytes.narrow(0, id_offset, rows * 6 * 4).view(torch.int32)
        return ids.view(rows, 6), weights.view(rows, 6)


def _window_views(backend, rows):
    meta = backend.forward_metadata.core_attn_metadata
    pool = backend.token_to_kv_pool
    if pool.get_swa_key_bytes_per_token() != 584 or pool.is_bf16_attention_kv_cache:
        raise ValueError("gfx936 full K2 requires the V4 FP8/BF16 SWA pages")
    return meta.swa_page_indices[:rows], meta.swa_topk_lengths[:rows]


def _cache_inputs(backend, attn, rows, views=None):
    if not rows:
        return (), (), (0, 0, 0)
    if views is None:
        views = {0: _window_views(backend, rows)}
    pool = backend.token_to_kv_pool
    swa = (pool.get_swa_raw_buffer(attn.layer_id), *views[0])
    ratio = attn.compress_ratio
    swa_page = pool.get_swa_key_page_size()
    if not ratio:
        return swa, (), (swa_page, 0, 0)
    if ratio not in views:
        meta = backend.forward_metadata.core_attn_metadata
        views[ratio] = meta.sparse_page_indices(ratio)[:rows], meta.sparse_topk_lengths(ratio)[:rows]
    extra = (pool.get_extra_key_buffer(attn.layer_id), *views[ratio])
    return swa, extra, (swa_page, pool.get_extra_key_page_size(attn.layer_id),
                        pool.get_extra_key_bytes_per_token(attn.layer_id))


def precompile(original, self):
    result = original(self)
    backbone = getattr(self, "model", None)
    if self.config.model_type != "deepseek_v41" or backbone is None:
        return result

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (parallel.tp_size, parallel.moe_ep_size, parallel.attn_dp_size,
            parallel.attn_tp_size, parallel.moe_tp_size, parallel.pp_size) != (8, 8, 8, 1, 1, 1):
        raise ValueError("gfx936 full K2 requires TP8/EP8/DP8 on one node")
    backbone._mono_full_k2 = FullK2(backbone, parallel)
    backbone._mono_full_k2.prepare_routed_layers()
    if os.environ.get(serving_head.HEAD_ENV) == "1":
        # All ranks must reach the first top-1 reduction without a lazy
        # extension load between the hidden-state broadcast and projection.
        greedy_head.ops()
    return result


def _auxiliary_buffer(packer, hidden, layers):
    # DTK finalizes the packed buffer after the layer loop. Give K1 the
    # destination views directly, avoiding a mean and a copy for each capture.
    shape = (hidden.shape[0], 5120 * len(layers))
    if packer._buffer is None:
        packer._buffer = hidden.new_empty(shape)
    if (packer._buffer.shape != shape or packer._buffer.dtype != hidden.dtype
            or packer._idx or packer._num_captures != len(layers)):
        raise ValueError("Unexpected DSpark auxiliary hidden-state buffer")
    packer._feature_size = 5120
    packer._idx = len(layers)
    return tuple(sorted(layers)), packer._buffer


def _auxiliary_views(layers, buffer):
    return dict(zip(layers, buffer.split(5120, -1), strict=True)) if layers else {}


def run_layers(original, model, positions, hidden_states, forward_batch, input_ids, input_ids_global,
               capture_dspark, dspark_aux_hidden_states, dspark_layers_to_capture):
    step = _step.get()
    runner = getattr(model, "_mono_full_k2", None)
    rows = _decode_rows(forward_batch)
    # All peers decide from the same CPU counts, including idle ranks.
    # Each active DP rank contributes one decode row or one verify block.
    width = 6 if step and step[1] in ("target_verify", "idle_verify") else 1
    sources = rows.count(width) if rows else 0
    routed = runner is not None and runner.routed_expert_tp8
    if (step is None or runner is None or not sources or len(rows) != 8 or any(n not in (0, width) for n in rows)
            or model.engram_skips_image_tokens or (routed and sources > 1 and step[0] != "candidate")):
        result = original(model, positions, hidden_states, forward_batch, input_ids, input_ids_global,
                          capture_dspark, dspark_aux_hidden_states, dspark_layers_to_capture)
        if routed:
            runner.check_exchange()
        return result

    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models.deepseek_v4_mhc import HcState

    if positions.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("gfx936 full K2 requires --disable-cuda-graph on the SGLang server")

    # WO_A and WO_B need the same source rank and row count on every peer.
    multi_tp = routed and sources > 1
    batch_query = multi_tp and sources == 8 and width == 6
    source = (rows.index(width), width) if sources == 1 else (-1, width if multi_tp else 0)
    if multi_tp:
        input_ids_global = input_ids
        _count("K2.multi." + step[1])
    # DP padding can give an idle peer dummy positions. It still owns
    # experts and Engram shards, but has no local cache slots or queries.
    padded_idle = step[0] == "candidate" and positions.numel() and forward_batch.forward_mode.is_idle()
    if padded_idle:
        positions, input_ids, input_ids_global = positions[:0], input_ids[:0], input_ids_global[:0]
    # Only ordinary decode can commit this token immediately. DSpark
    # updates history after verification, once the accepted prefix is known.
    hasher = model.engram_hasher
    if step[1] == "decode" and positions.numel() == 1 and hasher.history is not None:
        from sglang.srt.layers.engram import MM_PAD_SHIFT_VALUE, engram_hash_ids_and_commit

        hashes = engram_hash_ids_and_commit(
            input_ids, positions, history=hasher.history, req_slots=forward_batch.req_pool_indices,
            out_cache_loc=forward_batch.out_cache_loc, token_map=hasher.token_map, multipliers=hasher.multipliers,
            primes=hasher.primes, offsets=hasher.offsets, pad_id=hasher.pad_id, image_token_id=hasher.image_token_id,
            mm_pad_shift=MM_PAD_SHIFT_VALUE,
        )
    else:
        hashes = hasher(input_ids, forward_batch)
    aux = (_auxiliary_buffer(dspark_aux_hidden_states, hidden_states, dspark_layers_to_capture)
           if capture_dspark else ((), None))
    backend = get_attn_backend()

    def body(run_step, hidden, pos, ids, hashes, batch, valid, packed):
        # Key 0 is the SWA window. Positive keys are compression ratios.
        # Views share K1's updates within this forward, never across batches.
        rows = 0 if batch.forward_mode.is_idle() else pos.numel()
        views = {0: _window_views(backend, rows)} if rows else {}
        slots = backend.get_swa_out_cache_loc(batch) if rows else None
        captures = _auxiliary_views(*packed)
        state = HcState(hidden)
        for i in range(model.start_layer, model.end_layer):
            state = _decode_layer(
                model, runner, run_step, i, state, pos, input_ids, batch, ids,
                captures, hashes, captures.get(i), source, backend, views, slots,
                valid_count=valid, batch_query=batch_query,
            )
        return state

    # Every local multi-source launch is either a full row block or empty.
    valid = None if multi_tp else forward_batch.moe_num_token_non_padded()
    if runner.graphs is not None and step[0] == "candidate" and (source[0] >= 0 or multi_tp):
        from .serving_graph import LayerGraph

        # Idle ranks can project a head group without a local residual row.
        # Keep padding for the native head outside the replay buffers.
        hidden = hidden_states
        if padded_idle:
            hidden = hidden_states[:0]
            if capture_dspark:
                aux = aux[0], aux[1][:0]
        req = forward_batch.req_pool_indices
        if multi_tp and not positions.numel():
            req = None
        inputs = (hidden, positions, input_ids_global, hashes, req, valid)
        key = tuple(rows) if multi_tp else source
        if key not in runner.graphs:
            # Only the full eight-way Verify graph can exchange query shards.
            # Partial batches reuse the active and idle graphs for this width.
            local = (source, step[1]) if multi_tp and not batch_query else key
            if local in runner.graphs:
                LayerGraph.agree(runner.parallel, key)
            else:
                runner.graphs[local] = LayerGraph(body, source, step[1], forward_batch, backend, inputs, aux,
                                                 model.end_layer - model.start_layer, step,
                                                 peer_k1=runner.peer_k1 and not multi_tp)
            if local != key:
                runner.graphs[key] = runner.graphs[local]
        state = runner.graphs[key].replay(step[1], backend, inputs, aux, capture=step[2])
    else:
        state = body(step, hidden_states, positions, input_ids_global, hashes, forward_batch, valid, aux)
    runner.check_exchange()
    if padded_idle:
        if capture_dspark:
            dspark_aux_hidden_states._buffer.zero_()
        # The native HC head still expects the padded batch dimensions.
        return hidden_states, state.pre.new_zeros((hidden_states.shape[0], 4)), None
    return state.residual, state.pre, None


def _decode_layer(model, runner, step, i, state, positions, input_ids, forward_batch, input_ids_global,
                  captures, hashes, aux, source, backend, views, slots, *, valid_count, batch_query=False):
    from sglang.srt.models.deepseek_v4_mhc import HcPending, HcState

    policy, phase, capture = step
    layer = model.layers[i]
    next_layer = i + 1
    defer = next_layer < model.end_layer and i not in runner.front.shards and next_layer not in captures
    pending = tuple(state.streams) if isinstance(state.streams, HcPending) else (None, state.streams, None, None)
    attn = layer.self_attn
    single_request = policy == "candidate" and source[0] >= 0
    multi_tp = source[0] < 0 and runner.routed_expert_tp8
    engram_wkv_tp8 = single_request and runner.engram_wkv_tp8
    qkv_tp8 = single_request and runner.qkv_tp8
    actual, comparisons = runner.front.run(
        attn, state, pending, positions, forward_batch, backend, slots, runner.layers[i][2], aux, step,
        runner.mailbox.addresses, runner.rank if multi_tp else source[0], runner.grid_counter,
        engram_wkv_tp8 and layer.engram is not None and i > model.start_layer, qkv_tp8,
        (runner.tp_cache.addresses, *views[0]) if single_request and runner.tp_cache is not None and views else (),
        local_query=runner.local_query if multi_tp and not batch_query else None, batch_query=batch_query,
    )
    q, residual, *coeffs = actual[:5]
    if policy == "shadow":
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
            _gfx95_dense_post_attention_norm,
            hc_boundary,
        )

        if layer.engram is not None:
            engram = layer.engram
            value = engram(state.residual, hashes[:, engram.layer_hash_index], forward_batch, cp_all_tokens=False)
            pending = (None, value, None, None)
        if aux is not None:
            native_aux = pending[1].mean(1)
            if actual[0].shape[0]:
                _compare("K1.full.shadow.aux", aux, native_aux)
            aux.copy_(native_aux)
        residual, x, coefficients = hc_boundary(
            layer, *pending, state.pre, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base,
        )
        x, x_quant = layer._input_norm(x, allow_aiter_quant=False, coefficients=coefficients)
        if x.shape[0]:
            q, kv = attn._forward_prepare(x, positions, forward_batch, backend, x_quant=x_quant)
            if kv is not None:
                backend.store_cache(attn.layer_id, kv, forward_batch)
        else:
            q = x.view(0, 64, 512)
        coeffs = coefficients.tensors()
    peer_k1 = qkv_tp8 and runner.peer_k1 and not q.shape[0]
    peer_timeline = capture.timeline("k1_peer", i, q) if capture and peer_k1 else None
    timeline = capture.timeline("k2", i, q) if capture else None
    out, res, pre, post, comb, materialized = runner.run(
        attn, q, positions, input_ids_global, valid_count, backend, views, residual, coeffs, defer, timeline,
        hashes, source, engram_wkv_tp8, single_request and runner.shared_expert_tp8, qkv_tp8, peer_k1,
        peer_timeline, (single_request or multi_tp) and runner.routed_expert_tp8,
    )
    if peer_k1:
        _count(f"K1.{policy}.{phase}")
    _count(f"K2.full.{policy}.{phase}")
    _count(f"K2.full.{policy}.layer.{i}")
    if policy == "shadow":
        # K2 waits for the seven remote Q groups before reading the queries.
        if actual[0].shape[0]:
            compare_front(attn, actual, comparisons, q, residual, coefficients, x, x_quant)
        actual_mla, actual_attn, actual_ffn, actual_shared = runner.shadow_intermediates(q.shape[0])
        native_mla, y = _reference_attention(attn, q, positions, forward_batch, backend)
        native_res, ffn, native_coefficients = hc_boundary(
            layer, y, residual, coefficients.post, coefficients.comb, coefficients.pre,
            layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
        )
        ffn = _gfx95_dense_post_attention_norm(layer, ffn, native_coefficients)
        native = layer._run_moe_ffn_dp_sync(
            ffn, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global,
        )
        # Replay the native experts on K2's own FFN input to separate the EP
        # payload and MoE stages from error propagated through attention/mHC.
        router_output = None

        def capture_routes(_dispatcher, _hidden_states, topk_output):
            nonlocal router_output
            router_output = topk_output

        rows = q.shape[0] if valid_count is None else max(0, min(q.shape[0], int(valid_count)))
        prequant = rows and getattr(ffn, "_hip_mxfp8_operand", None) is not None
        if prequant:
            # The shared expert consumes the INT8 operand from the fused
            # norm. Its half-tie rule differs from the DeepEP dispatcher's.
            from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
            from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput

            actual_ffn._hip_mxfp8_operand = Int8PerTokenInput(actual_ffn, *per_token_quant_int8(actual_ffn))
        handle = layer.mlp.experts.dispatcher.register_pre_dispatch_hook(capture_routes)
        try:
            same_input = layer._run_moe_ffn_dp_sync(
                actual_ffn, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global,
            )
            if rows:
                native_shared = layer.mlp._forward_shared_experts(actual_ffn)
        finally:
            handle.remove()
            if prequant:
                del actual_ffn._hip_mxfp8_operand
        n_pre, n_post, n_comb = native_coefficients.tensors()
        if rows > 0:
            if router_output is not None:
                ids, weights = runner.shadow_routes(rows)
                ids, order = ids.sort(dim=-1)
                native_ids, native_order = router_output.topk_ids[:rows].sort(dim=-1)
                _count("K2.full.shadow.route_id_mismatches", int((ids != native_ids).sum()))
                _compare("K2.full.shadow.route_weights", weights.gather(1, order),
                         router_output.topk_weights[:rows].gather(1, native_order))
            for name, actual, reference in (
                ("mla", actual_mla, native_mla), ("attention", actual_attn, y),
                ("ffn_input", actual_ffn, ffn), ("moe_same_input", out, same_input),
                ("shared_same_input", actual_shared, native_shared),
                ("moe", out, native), ("residual", res, native_res),
                ("pre", pre, n_pre), ("post", post, n_post), ("comb", comb, n_comb),
            ):
                _compare(f"K2.full.shadow.{name}", actual[:rows], reference[:rows])
        if defer:
            return HcState(HcPending(native, native_res, n_post, n_comb), n_pre)
        native_out = layer.hc_post(native, native_res, n_post, n_comb)
        if rows:
            _compare("K2.full.shadow.materialized", materialized[:rows], native_out[:rows])
        return HcState(native_out, n_pre)
    pool = backend.token_to_kv_pool
    if pool.request_window is not None and not forward_batch.forward_mode.is_idle():
        pool.request_window.commit(pool._swa_local_layer_id(attn.layer_id))
    return HcState(HcPending(out, res, post, comb), pre) if defer else HcState(materialized, pre)


def _reference_attention(attn, q, positions, batch, backend):
    from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul, fused_rope_inplace

    if not q.shape[0]:
        return q, q.view(0, 5120)
    out = backend.forward(
        q, q, q, attn.attn_mqa, batch, compress_ratio=attn.compress_ratio,
        attn_sink=attn.attn_sink, save_kv_cache=False,
    )
    mla = out.clone()
    fused_rope_inplace(out[..., -64:], None, attn.freqs_cis, positions=positions, inverse=True)
    latent = _apply_wo_a_bf16_matmul(
        out.view(-1, 8, 4096), attn.wo_a.weight.view(8, 1024, 4096),
        is_decode=batch.forward_mode.is_decode(), is_target_verify=batch.forward_mode.is_target_verify(),
        is_prefill=False, fast_path=True, fuse_mxfp8_quant=False, fp8_grid=False, emit_fp8=False,
    )
    return mla, attn._project_wo_b(latent)
