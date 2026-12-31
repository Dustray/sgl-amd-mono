# SPDX-License-Identifier: Apache-2.0
"""Decode preparation and single-node DP scheduling for the gfx936 full-K2 worker."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from itertools import cycle
from mmap import mmap
from os import posix_fallocate
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ..glue.metadata import _I32, _I64, _NEG, _block_meta_kernel, _verify_meta_kernel
from .serving import _policy, _step


def checkpoint(original, self, req, *, up_to, **kwargs):
    from sglang.srt.runtime_context import get_schedule

    # Only reuse full prefill chunks. The last partial chunk and generated
    # KV can have different rounding from a cold prefill of the next prompt.
    chunk = get_schedule().chunked_prefill_size
    if chunk and chunk > 0:
        up_to = min(up_to, len(req.origin_input_ids)) // chunk * chunk
    return original(self, req, up_to=up_to, **kwargs)


def match_prefix(original, self, params):
    from sglang.srt.runtime_context import get_schedule

    match = original(self, params)
    chunk = get_schedule().chunked_prefill_size
    if params.req is not None and not params.return_full_match and chunk and chunk > 0:
        # A branch can end inside a chunk. Re-match to keep the node and
        # its SWA window consistent with the new prefix length.
        while match.device_prefix_len % chunk:
            limit = match.device_prefix_len // chunk * chunk
            match = original(self, replace(params, key=params.key[:limit]))
            if match.device_prefix_len > limit:
                raise RuntimeError("DeepSeek radix match exceeds the truncated prefix")
    return match


def _schedule_buffers(group):
    from .k2 import ops

    size = 2 * 8 * 11 * 8
    timeout = group._get_backend(torch.device("cpu")).options._timeout
    # Reserve both buffers before sharing the path. Open an existing file
    # on every peer so a separate /dev/shm cannot silently create a copy.
    with (nullcontext() if group.rank() else NamedTemporaryFile(dir="/dev/shm")) as owner:
        if owner:
            posix_fallocate(owner.fileno(), 0, size + 4)
        path = [owner.name if owner else None]
        dist.broadcast_object_list(path, src=dist.get_global_rank(group, 0), group=group)
        with open(path[0], "r+b") as file:
            shared = mmap(file.fileno(), 0)
        records = torch.frombuffer(shared, dtype=torch.long, count=size // 8)
        arrivals = torch.frombuffer(shared, dtype=torch.int32, offset=size)
        dist.barrier(group)
    wait = partial(ops().schedule_barrier, arrivals, int(timeout.total_seconds() * 1000))
    return cycle(records.view(2, 8, 11).unbind()), wait


def gather_schedule(original, output_tensor, input_tensor, group=None, async_op=False):
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp = parallel.tp_group
    if (async_op or group is None or group is not tp.cpu_group or group.name() != "gloo"
            or parallel.attn_dp_size != 8 or group.size() != 8
            or input_tensor.device.type != "cpu" or output_tensor.device.type != "cpu"
            or input_tensor.dtype != torch.long or output_tensor.dtype != torch.long
            or input_tensor.shape != (11,) or output_tensor.shape != (88,)):
        return original(output_tensor, input_tensor, group=group, async_op=async_op)

    # Idle, prefill and decode participants must use the same collective.
    # The next barrier keeps a fast rank from reusing this buffer until
    # the slowest peer has copied out the current result.
    if not hasattr(tp, "_mono_schedule"):
        tp._mono_schedule = _schedule_buffers(group)
    buffers, wait = tp._mono_schedule
    records = next(buffers)
    records[group.rank()].copy_(input_tensor)
    wait()
    output_tensor.copy_(records.view(-1))


@triton.jit
def _append_decode_slot(REQ, LENGTH, TABLE, SWA, SLOT, stride):
    row = tl.load(REQ)
    col = tl.load(LENGTH)
    dest = TABLE + row * stride + col
    prev = tl.load(dest - 1)
    prev_swa = tl.load(SWA + prev)
    tl.store(dest, prev + 1)
    tl.store(SWA + prev + 1, prev_swa + 1)
    tl.store(SLOT, prev + 1)


@triton.jit
def _verify_slots(LENGTH, REQ, TABLE, OFFSETS, POSITIONS, SLOTS, stride):
    col = tl.arange(0, 8)
    valid = col < 6
    start = tl.load(LENGTH)
    row = tl.load(REQ)
    offset = tl.load(OFFSETS + col, valid, 0)
    slot = tl.load(TABLE + row * stride + start + col, valid, 0)
    tl.store(POSITIONS + col, start + offset, valid)
    tl.store(SLOTS + col, slot, valid)


def alloc_verify_window(original, *, batch, bs, device, verify_num_draft_tokens, block_pos_offsets,
                        model_runner, seq_lens_cpu):
    table = model_runner.req_to_token_pool.req_to_token
    if (bs != 1 or verify_num_draft_tokens != 6 or block_pos_offsets.shape != (6,)
            or not block_pos_offsets.is_contiguous() or table.stride(1) != 1
            or batch.seq_lens.shape != (1,) or batch.req_pool_indices.shape != (1,)
            or batch.seq_lens.dtype != torch.long or block_pos_offsets.dtype != torch.long
            or _policy() != "candidate"):
        return original(batch=batch, bs=bs, device=device, verify_num_draft_tokens=verify_num_draft_tokens,
                        block_pos_offsets=block_pos_offsets, model_runner=model_runner, seq_lens_cpu=seq_lens_cpu)
    from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow

    # DSpark already reserved the block. Read through the request table even
    # when the six positions straddle two noncontiguous physical pages.
    buf = torch.empty((2, 6), dtype=torch.long, device=device)
    loc = buf[1]
    _verify_slots[(1,)](batch.seq_lens, batch.req_pool_indices, table, block_pos_offsets, buf, loc,
                        table.stride(0), num_warps=1)
    plan = model_runner.kv_index_translator.plan(
        req_pool_indices=batch.req_pool_indices, seq_lens=batch.seq_lens, seq_lens_cpu=seq_lens_cpu,
        write_virtual=loc, read_extent=6,
    )
    return VerifyWindow(positions_2d=buf[:1], verify_cache_loc=loc, verify_cache_loc_2d=loc.view(1, 6),
                        kv_loc_plan=plan)


def commit_after_verify(original, self, verify_ids_2d, req_pool_indices, commit_lens):
    from .serving_draft import _k3_step

    step = _k3_step.get()
    if (step is not None and step.accept is not None and step.history is self.history
            and step.accept.commit_lens is commit_lens):
        return
    if (self.history is not None and verify_ids_2d.shape == (1, 6)
            and req_pool_indices.shape == commit_lens.shape == (1,)
            and self.history.stride(1) == verify_ids_2d.stride(1) == 1
            and req_pool_indices.stride(0) == commit_lens.stride(0) == 1 and _policy() == "candidate"):
        from sglang.srt.layers.engram import engram_commit_history

        return engram_commit_history(self.history, verify_ids_2d, req_pool_indices, commit_lens)
    return original(self, verify_ids_2d, req_pool_indices, commit_lens)


def _in_page(batch, token_per_req):
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    if (token_per_req != 1 or len(batch.reqs) != 1 or not batch.spec_algorithm.is_none()
            or batch.model_config.hf_config.model_type != "deepseek_v41" or batch.model_config.is_encoder_decoder):
        return False
    allocator = batch.token_to_kv_pool_allocator
    if (type(allocator) is not SWATokenToKVPoolAllocator or allocator._swa_req_ring or allocator.page_size != 256
            or allocator is not batch.tree_cache.token_to_kv_pool_allocator
            or batch.tree_cache.supports_prefix_sharing() or batch.req_to_token_pool._aux_cache is not None
            or batch.req_to_token_pool.req_to_token.stride(1) != 1
            or not allocator.full_to_swa_index_mapping.is_contiguous()
            or batch.seq_lens_cpu is None or batch.seq_lens_cpu.numel() != 1
            or batch.seq_lens.shape != (1,) or batch.req_pool_indices.shape != (1,)):
        return False
    # Both allocators advance within their current page. Leave page ownership,
    # free lists and allocation failures entirely to SGLang at every boundary.
    for pool in (allocator.full_attn_allocator, allocator.swa_attn_allocator):
        if type(pool) is not PagedTokenToKVPoolAllocator or pool.page_size != 256 or pool.debug_mode:
            return False
    kv = batch.reqs[0].kv
    return (0 < kv.kv_allocated_len < batch.req_to_token_pool.req_to_token.shape[1]
            and kv.kv_allocated_len % 256 != 0
            and kv.kv_allocated_len == kv.kv_committed_len
            and kv.kv_allocated_len == int(batch.seq_lens_cpu[0]))


def alloc_for_decode(original, batch, token_per_req):
    if not _in_page(batch, token_per_req) or _policy() != "candidate":
        return original(batch, token_per_req)
    batch.maybe_evict_swa()
    table = batch.req_to_token_pool.req_to_token
    slot = torch.empty_like(batch.seq_lens)
    _append_decode_slot[(1,)](
        batch.req_pool_indices, batch.seq_lens, table, batch.token_to_kv_pool_allocator.full_to_swa_index_mapping,
        slot, table.stride(0), num_warps=1,
    )
    kv = batch.reqs[0].kv
    kv.kv_allocated_len += 1
    kv.kv_committed_len += 1
    return slot


def _one_request(batch):
    counts = batch.global_num_tokens_cpu
    return (batch.batch_size <= 1 and not batch.is_extend_in_batch and not batch.dp_spec_prefill_coordination_applied
            and counts is not None and len(counts) == 8 and counts.count(0) == 7)


def draft_count(original, self, forward_batch):
    # The proposer already supplied this device scalar when building the batch.
    b = forward_batch
    if (self._dp_moe_sync and self.gamma == 5 and b.global_num_token_non_padded_cpu == 5
            and b.global_num_token_non_padded is not None and b.input_ids.numel() == 5 and _policy() == "candidate"):
        b.num_token_non_padded = b.global_num_token_non_padded
        return
    return original(self, b)


def _verify_counts(b, batch, width):
    from sglang.srt.model_executor.forward_batch_info import DpPaddingMode
    from sglang.srt.runtime_context import get_parallel

    rows = batch.global_num_tokens
    if (not rows or len(rows) != 8 or rows.count(1) != 1 or rows.count(0) != 7
            or rows != batch.global_num_tokens_for_logprob or batch.is_extend_in_batch
            or batch.dp_spec_prefill_coordination_applied or batch.can_run_decode_cuda_graph
            or b.batch_size != 1 or not b.forward_mode.is_target_verify() or b.tbo_split_seq_index is not None
            or getattr(b.spec_info, "num_tokens_per_req", None) != width or b.input_ids.numel() != width
            or b.global_num_token_non_padded_cpu != width or b.global_num_token_non_padded is None
            or _policy() != "candidate"):
        return False
    parallel = get_parallel()
    scaled = [n * width for n in rows]
    if (parallel.attn_tp_size != 1 or parallel.attn_cp_size != 1 or rows[parallel.attn_dp_rank] != 1
            or DpPaddingMode.get_dp_padding_mode(False, scaled) != DpPaddingMode.SUM_LEN):
        return False

    # SUM_LEN with a single attention shard leaves both vectors unchanged.
    # Keep separate views for the token and logprob counts on this TP group.
    group = parallel.tp_group
    if not hasattr(group, "_mono_verify_counts"):
        group._mono_verify_counts = {}
    if width not in group._mono_verify_counts:
        group._mono_verify_counts[width] = torch.tensor(
            [scaled, scaled], dtype=torch.long, device=b.input_ids.device,
        ).unbind()
    b.original_global_num_tokens_cpu = rows
    b.global_num_tokens_cpu = scaled
    b.global_num_tokens_for_logprob_cpu = scaled.copy()
    b.global_num_tokens_gpu, b.global_num_tokens_for_logprob_gpu = group._mono_verify_counts[width]
    return True


def draft_sync(original, self, forward_batch, batch):
    if self._dp_moe_sync and self.gamma == 5 and _verify_counts(forward_batch, batch, 5):
        forward_batch.num_token_non_padded = forward_batch.global_num_token_non_padded.view(1)
        return
    return original(self, forward_batch, batch)


def target_sync(original, self, batch, device, *, is_draft_worker=False):
    if not is_draft_worker and _verify_counts(self, batch, 6):
        self.can_run_dp_draft_cuda_graph = batch.can_run_dp_draft_cuda_graph
        return
    return original(self, batch, device, is_draft_worker=is_draft_worker)


def prepare_sync(original, self, model_runner):
    from sglang.srt.model_executor.forward_batch_info import (
        DpPaddingMode, dp_slot_in, set_dp_buffer_len_from_batch, set_is_extend_in_batch,
    )
    from sglang.srt.runtime_context import get_parallel

    mode = self.forward_mode
    if (not (mode.is_target_verify() or mode.is_decode_or_idle()) or not _one_request(self)
            or self.tbo_split_seq_index is not None or self.can_run_decode_cuda_graph or self.input_ids is None
            or self.global_num_tokens_for_logprob_cpu != self.global_num_tokens_cpu or _policy() != "candidate"):
        return original(self, model_runner)
    rows = self.global_num_tokens_cpu
    width, local = max(rows), rows[dp_slot_in(rows)]
    parallel = get_parallel()
    if (width not in (1, 5, 6) or parallel.attn_tp_size != 1 or parallel.attn_cp_size != 1
            or self.input_ids.numel() != local or self.batch_size != int(bool(local))
            or DpPaddingMode.get_dp_padding_mode(False, rows) != DpPaddingMode.SUM_LEN):
        return original(self, model_runner)

    # No DP or sequence padding. Keep the native forward context and restore
    # lengths for post_forward_mlp_sync_batch, without copying the counts again.
    self._original_batch_size = self.batch_size
    self._original_num_tokens = local
    self.attn_tp_sequence_sharded = True
    self.dp_padding_mode = DpPaddingMode.SUM_LEN
    self.global_dp_buffer_len = width
    self.global_num_tokens_padded_cpu = list(rows)
    set_dp_buffer_len_from_batch(self)
    set_is_extend_in_batch(False)


def set_local_count(original, self, *, sharded):
    from sglang.srt.model_executor.forward_batch_info import dp_slot_in
    from sglang.srt.runtime_context import get_parallel

    # The single attention shard owns [0, local width). A count already in
    # those bounds needs neither the rank-offset subtraction nor the clamp.
    count = self.global_num_token_non_padded_cpu
    counts = self.global_num_tokens_cpu
    if (count is not None and (self.forward_mode.is_decode_or_idle() or self.forward_mode.is_target_verify())
            and _one_request(self) and get_parallel().attn_tp_size == 1
            and count == self.input_ids.numel() == counts[dp_slot_in(counts)] and _policy() == "candidate"):
        self.num_token_non_padded = self.global_num_token_non_padded
        return
    return original(self, sharded=sharded)


class _TargetPages:
    """Views of the shared V4.1 page builder consumed by K1 and K2."""

    def __init__(self, backend, rows):
        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata, DSV4Metadata

        cols = triton.cdiv(backend.req_to_token.shape[1], 256)
        dev = backend.req_to_token.device
        i32 = dict(dtype=torch.int32, device=dev)
        lengths = torch.empty((len(_I32), rows), **i32)
        locations = torch.empty((len(_I64), rows), dtype=torch.int64, device=dev)
        selected = torch.empty((len(_NEG), rows, 512), **i32)
        swa = torch.empty((rows, 128), **i32)
        w128 = triton.cdiv(2 * cols, 64) * 64
        table, c1, c2, c128 = (torch.empty((rows, n), **i32) for n in (cols, 4 * cols, 2 * cols, w128))
        self.buffers = (lengths, locations, selected, swa, table, c1, c2, c128)
        t = dict(zip(_I32, lengths)) | dict(zip(_I64, locations)) | dict(zip(_NEG, selected))
        core = DSV4AttnMetadata(
            page_size=256, page_table=table, raw_out_loc=t["c1_out_loc"], cuda_int32_kwargs=i32,
            seq_lens_casual=t["seq_lens_casual"], positions_casual=t["positions_casual"],
            swa_page_indices=swa, swa_topk_lengths=t["swa_topk_lengths"], swa_out_cache_loc=t["swa_slots"],
            index_topk=512, present_ratios=backend.present_ratios, low_ratios=backend.low_ratios,
        )
        # PagedIndexerMetadata also schedules the native FP4 logits kernels.
        # The monokernel indexer only consumes the expanded pages and lengths.
        index = {}
        for ratio, pages in ((1, c1), (2, c2)):
            prefix = f"c{ratio}_"
            for name in ("out_loc", "sparse_page_indices", "sparse_topk_lengths", "topk_lengths_clamp1"):
                setattr(core, prefix + name, t[prefix + name])
            index[prefix + "indexer_metadata"] = SimpleNamespace(
                compressed_page_size=64, page_table=pages, compressed_seq_lens=t[prefix + "topk_lengths_clamp1"],
            )
        self.metadata = DSV4Metadata(core, None, **index)
        self.planned = None

    def prepare(self, backend, batch):
        table = backend.req_to_token
        mapping = backend.token_to_kv_pool.full_to_swa_index_mapping
        rows, cols = self.metadata.core_attn_metadata.page_table.shape
        if rows == 6:
            # DSpark prepares before DP alignment and again in the eager
            # runner. Consume the plan once, only for the same three tensors.
            inputs = (batch.seq_lens, batch.req_pool_indices, batch.out_cache_loc)
            planned = self.planned
            self.planned = None if batch.forward_metadata_ready else inputs
            if (batch.forward_metadata_ready and backend.forward_metadata is self.metadata
                    and planned is not None and all(x is y for x, y in zip(planned, inputs))):
                return self.metadata
        # Verify supplies the prefix length. Decode has already incremented
        # seq_lens, so its zero-based position is the same prefix length.
        prefix = batch.positions if rows == 1 else batch.seq_lens
        block = min(1024, triton.next_power_of_2(cols))
        _verify_meta_kernel[(rows, triton.cdiv(cols, block))](
            prefix, batch.req_pool_indices, batch.out_cache_loc, table, mapping, *self.buffers,
            rows, table.stride(0), mapping.numel(), cols, 512,
            QO=rows, W=128, PAGE=256, C128P=2, W128=self.buffers[-1].shape[1], BPP1=4, BPP2=2, NEG_W=512,
            BLOCK=block, num_warps=4,
        )
        return self.metadata


class _DraftPages:
    """Five queries see the same 128-token prefix window and the draft block."""

    def __init__(self, backend):
        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata, DSV4Metadata

        i32 = dict(dtype=torch.int32, device=backend.req_to_token.device)
        lengths = torch.empty((4, 5), **i32)
        swa = torch.empty((5, 192), **i32)
        table = torch.empty((5, 1), **i32)
        self.buffers = (lengths, swa, table)
        core = DSV4AttnMetadata(
            page_size=256, page_table=table, raw_out_loc=None, cuda_int32_kwargs=i32,
            seq_lens_casual=lengths[0], positions_casual=lengths[1], swa_page_indices=swa,
            swa_topk_lengths=lengths[2], swa_out_cache_loc=lengths[3], index_topk=512, present_ratios=(),
        )
        self.metadata = DSV4Metadata(core, None)

    def prepare(self, backend, batch):
        table = backend.req_to_token
        pool = backend.token_to_kv_pool
        mapping = pool.full_to_swa_index_mapping
        valid = getattr(pool, "swa_valid_from", None)
        _block_meta_kernel[(5, 1)](
            batch.seq_lens, batch.req_pool_indices, table, mapping, batch.out_cache_loc,
            valid if valid is not None else batch.seq_lens, *self.buffers, 5, table.stride(0), 1, mapping.numel(),
            QO=5, W=128, TW=192, TW_BLOCK=256, PAGE=256, HAS_VALID=valid is not None, HAS_SLOTS=True, BLOCK=1,
        )
        self.metadata.core_attn_metadata.raw_out_loc = batch.out_cache_loc
        return self.metadata


def init_metadata(original, self, forward_batch):
    batch = forward_batch
    mode = batch.forward_mode
    if (not (mode.is_decode() or mode.is_target_verify()) or batch.is_extend_in_batch
            or batch.dp_spec_prefill_coordination_applied or not batch.global_num_tokens_cpu):
        return original(self, batch)
    model = self.model_runner.model
    draft = self.is_dspark_draft
    if draft:
        runner = getattr(model, "_mono_draft", None)
        rows = 5
    else:
        backbone = getattr(model, "model", None)
        runner = getattr(backbone, "_mono_full_k2", None)
        rows = 6 if mode.is_target_verify() else 1
    pool = self.token_to_kv_pool
    if (runner is None or (draft and (not mode.is_target_verify() or self.present_ratios))
            or (not draft and (backbone.engram_skips_image_tokens or self.present_ratios != (1, 2)
                               or pool.get_index_k_page_size(1) != 64 or pool.get_index_k_page_size(2) != 64))
            or batch.batch_size != 1 or rows not in batch.global_num_tokens_cpu
            or len(batch.global_num_tokens_cpu) != 8 or any(n not in (0, rows) for n in batch.global_num_tokens_cpu)
            or (not _one_request(batch) and (draft or not runner.routed_expert_tp8))
            or batch.input_ids.shape != (rows,) or batch.positions is None or batch.positions.shape != (rows,)
            or batch.out_cache_loc is None or batch.out_cache_loc.shape != (rows,)
            or not batch.out_cache_loc.is_contiguous() or batch.seq_lens.shape != (1,)
            or batch.req_pool_indices.shape != (1,) or batch.encoder_swa_replay
            or pool.request_window is not None or pool.sliding_window != 128 or self.page_size != 256
            or pool.unified_kv_pool is not None or pool.full_to_swa_index_mapping is None
            or not pool.full_to_swa_index_mapping.is_contiguous()
            or self.index_topk != 512 or self.req_to_token.stride(1) != 1
            or _policy() != "candidate"):
        return original(self, batch)
    pages = getattr(self, "_mono_pages", None)
    if pages is None or pages.metadata.core_attn_metadata.page_table.shape[0] != rows:
        pages = self._mono_pages = _DraftPages(self) if draft else _TargetPages(self, rows)
    self.skip_late_layers = False
    self.encoder_replay = False
    self.forward_metadata = pages.prepare(self, batch)


def prepare_mask(original, self, num_tokens):
    step = _step.get()
    if step is not None and step[0] == "candidate" and num_tokens in (1, 6) and _one_request(self):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        # Full K2 consumes the row count directly and never dispatches through DeepEP.
        backend = get_attn_backend()
        pages = getattr(backend, "_mono_pages", None)
        if pages is not None and backend.forward_metadata is pages.metadata:
            self.hcu_moe_valid_token_mask = None
            return
    return original(self, num_tokens)
