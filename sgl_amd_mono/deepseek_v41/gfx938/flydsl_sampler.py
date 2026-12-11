# SPDX-License-Identifier: Apache-2.0
"""Greedy token selection and log-normalization of gfx938 decode logits."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath

THREADS = 256
WAVE = 64
WAVES = THREADS // WAVE
TILE = 1024
VERIFY_THREADS = 6 * WAVE


@flyc.jit
def _wins(score, index, best, best_index):
    a_nan = ~(score == score)
    b_nan = ~(best == best)
    return (a_nan & ~b_nan) | (~b_nan & (score > best)) | (((score == best) | (a_nan & b_nan)) & (index < best_index))


@flyc.jit
def _reduce_max(score, index, wave_scores, wave_indices):
    tid = fx.thread_idx.x
    lane = tid % WAVE
    for mask in (32, 16, 8, 4, 2, 1):
        other_score = score.shuffle_xor(mask, WAVE)
        other_idx = index.shuffle_xor(mask, WAVE)
        take = _wins(other_score, other_idx, score, index)
        score = take.select(other_score, score)
        index = take.select(other_idx, index)
    if lane == 0:
        fx.ptr_store(score, wave_scores + tid // WAVE)
        fx.ptr_store(index, wave_indices + tid // WAVE)
    gpu.barrier()
    best = fx.ptr_load(wave_scores)
    best_idx = fx.ptr_load(wave_indices)
    for group in range_constexpr(1, WAVES):
        other_score = fx.ptr_load(wave_scores + group)
        other_idx = fx.ptr_load(wave_indices + group)
        take = _wins(other_score, other_idx, best, best_idx)
        best = take.select(other_score, best)
        best_idx = take.select(other_idx, best_idx)
    return best, best_idx


@flyc.jit
def _reduce_sum(total, wave_sums):
    tid = fx.thread_idx.x
    for mask in (32, 16, 8, 4, 2, 1):
        total = total + total.shuffle_xor(mask, WAVE)
    if tid % WAVE == 0:
        fx.ptr_store(total, wave_sums + tid // WAVE)
    gpu.barrier()
    shared = fx.Float32(0.0)
    for group in range_constexpr(WAVES):
        shared = shared + fx.ptr_load(wave_sums + group)
    return shared


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _vocab_partials(
    logits: fx.Tensor, maxima: fx.Tensor, ids: fx.Tensor, sums: fx.Tensor,
    bias: fx.Tensor, offset: fx.Int32, stride: fx.Int32,
    width: Constexpr[int], tiles: Constexpr[int], logprobs: Constexpr[bool], fused_verify: Constexpr[bool],
    markov: Constexpr[bool],
):
    row = fx.block_idx.y
    tile = fx.block_idx.x
    tid = fx.thread_idx.x
    span = (width + tiles - 1) // tiles if fused_verify else TILE
    elements = 2048 if fused_verify else TILE
    start = tile * span + tid
    best = fx.Float32(float("-inf"))
    winner = fx.Int32(width)
    values = []
    for j in range_constexpr(elements // THREADS):
        col = start + j * THREADS
        value = fx.Float32(float("-inf"))
        valid = (col < width) & (col < (tile + 1) * span)
        if valid:
            value = fx.Float32(logits[row * stride + offset + col])
            if const_expr(markov):
                value = value + fx.Float32(bias[row * width + col])
        index = (col < width).select(col, fx.Int32(width))
        take = _wins(value, index, best, winner)
        if const_expr(fused_verify):
            # SGLang's 64-way reduction includes each split's masked -inf
            # lanes in the index tie break, even for a split of all NaNs.
            take = take & (value == value)
        else:
            take = take & valid
        best = take.select(value, best)
        winner = take.select(index, winner)
        values.append(value)
    lds = fx.SharedAllocator()
    max_ptr = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    id_ptr = lds.allocate(fx.Array[fx.Int32, WAVES]).peek().ptr
    sum_ptr = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    best, winner = _reduce_max(best, winner, max_ptr, id_ptr)
    slot = row * tiles + tile
    if tid == 0:
        maxima[slot] = best
        fx.ptr_store(winner, fx.recast_iter(fx.Int32, fx.get_iter(ids)) + slot)
    if const_expr(logprobs):
        total = fx.Float32(0.0)
        if best > fx.Float32(float("-inf")):
            for j in range_constexpr(TILE // THREADS):
                total = total + fmath.exp(values[j] - best)
        total = _reduce_sum(total, sum_ptr)
        if tid == 0:
            sums[slot] = total


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _vocab_reduce(
    maxima: fx.Tensor, ids: fx.Tensor, sums: fx.Tensor, output: fx.Tensor, norm: fx.Tensor,
    tiles: Constexpr[int], logprobs: Constexpr[bool],
):
    row = fx.block_idx.x
    tid = fx.thread_idx.x
    best = fx.Float32(float("-inf"))
    winner = fx.Int32(2147483647)
    total = fx.Float32(0.0)
    at = row * tiles + tid
    if tid < tiles:
        best = fx.Float32(maxima[at])
        winner = fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(ids)) + at)
        if const_expr(logprobs):
            total = fx.Float32(sums[at])
    lds = fx.SharedAllocator()
    max_ptr = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    id_ptr = lds.allocate(fx.Array[fx.Int32, WAVES]).peek().ptr
    sum_ptr = lds.allocate(fx.Array[fx.Float32, WAVES]).peek().ptr
    high, winner = _reduce_max(best, winner, max_ptr, id_ptr)
    if tid == 0:
        fx.ptr_store(fx.Int64(winner), fx.recast_iter(fx.Int64, fx.get_iter(output)) + row)
    if const_expr(logprobs):
        adjusted = total * fmath.exp(best - high)
        scale = _reduce_sum(adjusted, sum_ptr)
        if tid == 0:
            norm[2 * row] = high
            norm[2 * row + 1] = fmath.log(scale)


@flyc.kernel(known_block_size=[THREADS, 1, 1])
def _log_probs(logits: fx.Tensor, norm: fx.Tensor, output: fx.Tensor, width: Constexpr[int]):
    row = fx.block_idx.y
    start = fx.block_idx.x * TILE + fx.thread_idx.x
    high = fx.Float32(norm[2 * row])
    log_sum = fx.Float32(norm[2 * row + 1])
    for j in range_constexpr(TILE // THREADS):
        col = start + j * THREADS
        if col < width:
            at = row * width + col
            output[at] = (fx.Float32(logits[at]) - high) - log_sum


@flyc.jit
def _launch(
    logits: fx.Tensor, maxima: fx.Tensor, ids: fx.Tensor, sums: fx.Tensor, output: fx.Tensor,
    norm: fx.Tensor, probs: fx.Tensor, rows: fx.Int32, width: Constexpr[int], tiles: Constexpr[int],
    logprobs: Constexpr[bool], stream: fx.Stream,
):
    _vocab_partials(logits, maxima, ids, sums, logits, fx.Int32(0), fx.Int32(width), width, tiles,
                    logprobs, False, False).launch(
        grid=(tiles, rows, 1), block=(THREADS, 1, 1), stream=stream,
    )
    _vocab_reduce(maxima, ids, sums, output, norm, tiles, logprobs).launch(
        grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream,
    )
    if const_expr(logprobs):
        _log_probs(logits, norm, probs, width).launch(grid=(tiles, rows, 1), block=(THREADS, 1, 1), stream=stream)


def greedy(logits, return_logprobs):
    rows, width = logits.shape
    tiles = (width + TILE - 1) // TILE
    out = torch.empty(rows, device=logits.device, dtype=torch.long)
    maxima = logits.new_empty(rows * tiles)
    ids = torch.empty(rows * tiles, device=logits.device, dtype=torch.int32)
    sums = logits.new_empty(rows * tiles) if return_logprobs else maxima
    norm = logits.new_empty(rows * 2) if return_logprobs else maxima
    probs = torch.empty_like(logits) if return_logprobs else logits
    _launch(
        logits.view(-1), maxima, ids, sums, out, norm, probs.view(-1), rows, width, tiles, return_logprobs,
        torch.cuda.current_stream(logits.device),
    )
    return out, probs if return_logprobs else None


@flyc.jit
def _launch_markov(logits: fx.Tensor, bias: fx.Tensor, maxima: fx.Tensor, ids: fx.Tensor, out: fx.Tensor,
                   rows: fx.Int32, offset: fx.Int32, stride: fx.Int32, width: Constexpr[int],
                   tiles: Constexpr[int], stream: fx.Stream):
    _vocab_partials(logits, maxima, ids, maxima, bias, offset, stride, width, tiles, False, False, True).launch(
        grid=(tiles, rows, 1), block=(THREADS, 1, 1), stream=stream,
    )
    _vocab_reduce(maxima, ids, maxima, out, maxima, tiles, False).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream)


def greedy_markov(base_logits, bias, step):
    rows, steps, width = base_logits.shape
    tiles = (width + TILE - 1) // TILE
    maxima = torch.empty(rows * tiles, device=bias.device, dtype=torch.float32)
    ids = torch.empty(rows * tiles, device=bias.device, dtype=torch.int32)
    out = torch.empty(rows, device=bias.device, dtype=torch.long)
    _launch_markov(
        base_logits.view(-1), bias.view(-1), maxima, ids, out,
        rows, step * width, steps * width, width, tiles, torch.cuda.current_stream(bias.device),
    )
    return out


@flyc.jit
def _metadata32(tensor, row, words):
    return fx.ptr_load(fx.recast_iter(fx.Int32, fx.get_iter(tensor)) + row * words)


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _finish_accept(correct: fx.Tensor, trim: fx.Tensor, prefix: fx.Tensor, commit: fx.Tensor,
                   new_length: fx.Tensor, trim_out: fx.Tensor, correct_words: Constexpr[int],
                   trim_words: Constexpr[int], prefix_words: Constexpr[int]):
    row = fx.block_idx.x
    if fx.thread_idx.x == 0:
        count = _metadata32(correct, row, correct_words) + 1
        old_length = _metadata32(prefix, row, prefix_words)
        fx.ptr_store(count, fx.recast_iter(fx.Int32, fx.get_iter(commit)) + row)
        fx.ptr_store(_metadata32(trim, row, trim_words), fx.recast_iter(fx.Int32, fx.get_iter(trim_out)) + row)
        if const_expr(prefix_words == 2):
            fx.ptr_store(fx.Int64(old_length + count), fx.recast_iter(fx.Int64, fx.get_iter(new_length)) + row)
        else:
            fx.ptr_store(old_length + count, fx.recast_iter(fx.Int32, fx.get_iter(new_length)) + row)


@flyc.jit
def _launch_finish_accept(correct: fx.Tensor, trim: fx.Tensor, prefix: fx.Tensor, commit: fx.Tensor,
                          new_length: fx.Tensor, trim_out: fx.Tensor, rows: fx.Int32,
                          correct_words: Constexpr[int], trim_words: Constexpr[int], prefix_words: Constexpr[int],
                          stream: fx.Stream):
    _finish_accept(correct, trim, prefix, commit, new_length, trim_out, correct_words, trim_words, prefix_words).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def finalize_accept(correct, trim, prefix):
    commit = torch.empty_like(correct, dtype=torch.int32)
    new_length = torch.empty_like(prefix)
    trim_out = torch.empty_like(trim, dtype=torch.int32)
    _launch_finish_accept(correct, trim, prefix, commit, new_length, trim_out, correct.numel(),
                          correct.element_size() // 4, trim.element_size() // 4, prefix.element_size() // 4,
                          torch.cuda.current_stream(correct.device))
    return commit, new_length, trim_out


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _finish_tokens(draft: fx.Tensor, correct: fx.Tensor, bonus: fx.Tensor, out: fx.Tensor,
                   gamma: Constexpr[int], width: Constexpr[int], correct_words: Constexpr[int]):
    row = fx.block_idx.x
    col = fx.thread_idx.x
    if col < width:
        token = fx.Int64(0)
        if col < gamma:
            token = fx.ptr_load(fx.recast_iter(fx.Int64, fx.get_iter(draft)) + row * gamma + col)
        if col == _metadata32(correct, row, correct_words):
            token = fx.ptr_load(fx.recast_iter(fx.Int64, fx.get_iter(bonus)) + row)
        fx.ptr_store(token, fx.recast_iter(fx.Int64, fx.get_iter(out)) + row * width + col)


@flyc.jit
def _launch_finish_tokens(draft: fx.Tensor, correct: fx.Tensor, bonus: fx.Tensor, out: fx.Tensor, rows: fx.Int32,
                          gamma: Constexpr[int], width: Constexpr[int], correct_words: Constexpr[int], stream: fx.Stream):
    _finish_tokens(draft, correct, bonus, out, gamma, width, correct_words).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def finalize_tokens(draft, correct, bonus, width):
    rows, gamma = draft.shape
    out = torch.empty((rows, width), dtype=torch.int64, device=draft.device)
    _launch_finish_tokens(draft.view(-1), correct, bonus, out.view(-1), rows, gamma, width,
                          correct.element_size() // 4, torch.cuda.current_stream(draft.device))
    return out


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _commit_layout(slots: fx.Tensor, table: fx.Tensor, prefix: fx.Tensor, offsets: fx.Tensor,
                   mapping: fx.Tensor, lengths: fx.Tensor, loc: fx.Tensor, positions: fx.Tensor,
                   table_stride: fx.Int32, width: Constexpr[int], slot_words: Constexpr[int],
                   table_words: Constexpr[int], prefix_words: Constexpr[int], offset_words: Constexpr[int],
                   map_words: Constexpr[int], length_words: Constexpr[int]):
    row = fx.block_idx.x
    col = fx.thread_idx.x
    if col < width:
        pos = _metadata32(prefix, row, prefix_words) + _metadata32(offsets, col, offset_words)
        dest = row * width + col
        swa = fx.Int32(-1)
        if col < _metadata32(lengths, row, length_words):
            slot = _metadata32(slots, row, slot_words)
            full_loc = _metadata32(table, slot * table_stride + pos, table_words)
            swa = _metadata32(mapping, full_loc, map_words)
        fx.ptr_store(swa, fx.recast_iter(fx.Int32, fx.get_iter(loc)) + dest)
        fx.ptr_store(fx.Int64(pos), fx.recast_iter(fx.Int64, fx.get_iter(positions)) + dest)


@flyc.jit
def _launch_commit_layout(slots: fx.Tensor, table: fx.Tensor, prefix: fx.Tensor, offsets: fx.Tensor,
                          mapping: fx.Tensor, lengths: fx.Tensor, loc: fx.Tensor, positions: fx.Tensor,
                          rows: fx.Int32, table_stride: fx.Int32, width: Constexpr[int], slot_words: Constexpr[int],
                          table_words: Constexpr[int], prefix_words: Constexpr[int], offset_words: Constexpr[int],
                          map_words: Constexpr[int], length_words: Constexpr[int], stream: fx.Stream):
    _commit_layout(slots, table, prefix, offsets, mapping, lengths, loc, positions, table_stride, width,
                   slot_words, table_words, prefix_words, offset_words, map_words, length_words).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def commit_layout(slots, table, prefix, offsets, mapping, lengths, width):
    loc = torch.empty(slots.numel() * width, device=slots.device, dtype=torch.int32)
    positions = torch.empty_like(loc, dtype=torch.int64)
    words = [t.element_size() // 4 for t in (slots, table, prefix, offsets, mapping, lengths)]
    _launch_commit_layout(slots, table, prefix, offsets, mapping, lengths, loc, positions, slots.numel(),
                          table.stride(0), width, *words, torch.cuda.current_stream(slots.device))
    return loc, positions


@flyc.kernel(known_block_size=[WAVE, 1, 1])
def _committed_swa(cache_loc: fx.Tensor, mapping: fx.Tensor, lengths: fx.Tensor, out: fx.Tensor,
                   map_size: fx.Int32, width: Constexpr[int], loc_words: Constexpr[int], map_words: Constexpr[int],
                   length_words: Constexpr[int]):
    row = fx.block_idx.x
    col = fx.thread_idx.x
    if col < width:
        index = row * width + col
        swa = fx.Int32(-1)
        if col < _metadata32(lengths, row, length_words):
            loc = _metadata32(cache_loc, index, loc_words)
            loc = (loc < 0).select(loc + map_size, loc)
            swa = _metadata32(mapping, loc, map_words)
        fx.ptr_store(swa, fx.recast_iter(fx.Int32, fx.get_iter(out)) + index)


@flyc.jit
def _launch_committed_swa(cache_loc: fx.Tensor, mapping: fx.Tensor, lengths: fx.Tensor, out: fx.Tensor,
                          map_size: fx.Int32, rows: fx.Int32, width: Constexpr[int], loc_words: Constexpr[int],
                          map_words: Constexpr[int], length_words: Constexpr[int], stream: fx.Stream):
    _committed_swa(cache_loc, mapping, lengths, out, map_size, width, loc_words, map_words, length_words).launch(
        grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream,
    )


def committed_swa(cache_loc, mapping, lengths, width):
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    _launch_committed_swa(cache_loc, mapping, lengths, out, mapping.numel(), lengths.numel(), width,
                          cache_loc.element_size() // 4, mapping.element_size() // 4, lengths.element_size() // 4,
                          torch.cuda.current_stream(cache_loc.device))
    return out


@flyc.kernel(known_block_size=[VERIFY_THREADS, 1, 1])
def _verify_reduce(
    maxima: fx.Tensor, ids: fx.Tensor, candidates: fx.Tensor, correct: fx.Tensor, bonus: fx.Tensor, trim: fx.Tensor,
    width: Constexpr[int], tiles: Constexpr[int], verify_width: Constexpr[int],
):
    request = fx.block_idx.x
    wave, lane = fx.thread_idx.x // WAVE, fx.thread_idx.x % WAVE
    predictions = fx.SharedAllocator().allocate(fx.Array[fx.Int32, verify_width]).peek().ptr
    if wave < verify_width:
        start = (request * verify_width + wave) * tiles
        indices = fx.recast_iter(fx.Int32, fx.get_iter(ids))
        best, winner = fx.Float32(float("-inf")), fx.Int32(width)
        for group in range_constexpr((tiles + WAVE - 1) // WAVE):
            tile = lane + group * WAVE
            if tile < tiles:
                score = fx.Float32(maxima[start + tile])
                index = fx.ptr_load(indices + start + tile)
                take = _wins(score, index, best, winner)
                best, winner = take.select(score, best), take.select(index, winner)
        for mask in (32, 16, 8, 4, 2, 1):
            score = best.shuffle_xor(mask, WAVE)
            index = winner.shuffle_xor(mask, WAVE)
            take = _wins(score, index, best, winner)
            best, winner = take.select(score, best), take.select(index, winner)
        if lane == 0:
            fx.ptr_store(winner, predictions + wave)
    gpu.barrier()
    if fx.thread_idx.x == 0:
        proposed = fx.recast_iter(fx.Int64, fx.get_iter(candidates)) + request * verify_width
        accepted = fx.Int32(0)
        matched = fx.Boolean(True)
        for step in range_constexpr(verify_width - 1):
            matched = matched & (fx.Int64(fx.ptr_load(predictions + step)) == fx.ptr_load(proposed + step + 1))
            accepted = accepted + fx.Int32(matched)
        token = fx.Int64(fx.ptr_load(predictions + accepted))
        fx.ptr_store(token, fx.recast_iter(fx.Int64, fx.get_iter(bonus)) + request)
        correct[request] = accepted
        trim[request] = fx.Int32(0)


@flyc.jit
def _launch_verify(
    logits: fx.Tensor, candidates: fx.Tensor, maxima: fx.Tensor, indices: fx.Tensor,
    correct: fx.Tensor, bonus: fx.Tensor, trim: fx.Tensor, bs: fx.Int32,
    width: Constexpr[int], tiles: Constexpr[int], verify_width: Constexpr[int], fused_argmax: Constexpr[bool],
    stream: fx.Stream,
):
    _vocab_partials(logits, maxima, indices, maxima, logits, fx.Int32(0), fx.Int32(width), width, tiles,
                    False, fused_argmax, False).launch(
        grid=(tiles, bs * verify_width, 1), block=(THREADS, 1, 1), stream=stream,
    )
    _verify_reduce(maxima, indices, candidates, correct, bonus, trim, width, tiles, verify_width).launch(
        grid=(bs, 1, 1), block=(VERIFY_THREADS, 1, 1), stream=stream,
    )


def verify_greedy(candidates, logits, *, fused_argmax):
    rows, width = logits.shape
    bs, verify_width = candidates.shape
    tiles = 64 if fused_argmax else (width + TILE - 1) // TILE
    maxima = logits.new_empty(rows * tiles)
    indices = torch.empty(rows * tiles, device=logits.device, dtype=torch.int32)
    correct = torch.empty(bs, device=logits.device, dtype=torch.int32)
    bonus = torch.empty(bs, device=logits.device, dtype=torch.int64)
    trim = torch.empty_like(correct)
    _launch_verify(
        logits.view(-1), candidates.view(-1), maxima, indices, correct, bonus, trim,
        bs, width, tiles, verify_width, fused_argmax, torch.cuda.current_stream(logits.device),
    )
    return correct, bonus, trim
