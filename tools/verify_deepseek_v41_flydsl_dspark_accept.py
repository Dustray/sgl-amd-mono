# SPDX-License-Identifier: Apache-2.0
"""Compare gfx938 DSPARK greedy acceptance with the installed SGLang path."""

import argparse
import json
import os
from pathlib import Path

import torch

WIDTH = 129280


def graph_time(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            fn()
    for _ in range(4):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(24):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (24 * 8)


def verify_epilogue(width, bs):
    from sglang.kernels.ops.speculative.dspark import dspark_accept
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import BuildCommitInjectLayout, BuildOutTokens
    from sglang.srt.speculative.dspark_components import dspark_verify
    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    rng = torch.Generator(device='cuda').manual_seed(100 + width + bs)
    gamma = width - 1
    draft = torch.empty((bs, gamma), device='cuda', dtype=torch.int64)
    bonus = torch.empty(bs, device='cuda', dtype=torch.int64)
    correct = torch.empty(bs, device='cuda', dtype=torch.int32)
    prefix = torch.empty_like(bonus)
    trim = torch.empty_like(bonus)
    slots = torch.arange(1, bs + 1, device='cuda', dtype=torch.long)
    table = torch.arange(4 * 512, device='cuda', dtype=torch.int32).view(4, 512)
    mapping = torch.randperm(table.numel(), device='cuda', generator=rng)
    offsets = torch.arange(width, device='cuda', dtype=torch.int32)

    def run(native):
        finalize = dspark_accept.finalize_accept_lens_triton if native else dspark_accept.FinalizeAcceptLens.execute
        lengths = finalize(correct_len=correct, cap_trim_lens=trim, prefix_lens=prefix)
        tokens = (BuildOutTokens.triton if native else BuildOutTokens.execute)(
            draft_tokens=draft, correct_len=correct, bonus=bonus, verify_num_draft_tokens=width, gamma=gamma,
        )
        layout = (BuildCommitInjectLayout.triton if native else BuildCommitInjectLayout.execute)(
            req_pool_indices=slots, req_to_token=table, prefix_lens=prefix, block_pos_offsets=offsets,
            full_to_swa_mapping=mapping, commit_lens=lengths.commit_lens, stride=width,
        )
        return lengths.commit_lens, lengths.new_seq_lens, lengths.cap_trim_lens, tokens, layout.swa_loc, layout.positions

    graph = torch.cuda.CUDAGraph()
    for sample in range(2 * width):
        correct.copy_((torch.arange(bs) + sample) % width)
        prefix.copy_(torch.arange(bs) * 17 + sample * 29)
        trim.fill_(sample % 4)
        draft.random_(WIDTH, generator=rng)
        bonus.random_(WIDTH, generator=rng)
        expected, eager = run(True), run(False)
        if sample == 0:
            with torch.cuda.graph(graph):
                captured = run(False)
            for stage in ('DSPARK accepted lengths', 'DSPARK accepted output tokens', 'DSPARK accepted KV locations'):
                assert (stage, 0, True) in _logged
        graph.replay()
        assert all(torch.equal(a, b) and torch.equal(b, c) for a, b, c in zip(expected, eager, captured))
    return 2 * width


def verify():
    os.environ.update(SGLANG_AMD_DSV41_FLYDSL_0518='1', SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP='1',
                      SGLANG_RAGGED_VERIFY_MODE='static', SGLANG_PLUGINS='sgl_amd_mono_dsv41_flydsl_0518')
    from sglang.kernels.ops.speculative.dspark import dspark_accept
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import get_parallel
    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged

    native = dspark_accept.accept_greedy_triton
    load_plugins()
    from sglang.srt.speculative.dspark_components import dspark_verify

    assert dspark_verify.accept_greedy_triton is not native
    rows = []
    rng = torch.Generator(device='cuda').manual_seed(20261210)
    with get_parallel().override(attn_dp_size=8):
        for verify_width, bs in ((5, 1), (5, 2), (6, 1), (6, 2)):
            logits = torch.empty((bs * verify_width, WIDTH), device='cuda', dtype=torch.float32)
            candidates = torch.zeros((bs, verify_width), device=logits.device, dtype=torch.long)
            kwargs = dict(candidates=candidates, target_logits=logits, verify_num_draft_tokens=verify_width,
                          fused_argmax=True)
            graph = torch.cuda.CUDAGraph()
            for sample in range(10):
                logits.normal_(generator=rng)
                if sample == 5:
                    logits[:, 1023:1025] = 8
                if sample == 6:
                    logits[:, 0] = float('nan')
                    logits[:, 1024] = float('inf')
                if sample == 7:
                    logits.fill_(float('-inf'))
                if sample == 8:
                    logits.zero_()
                    logits[:, 0] = -0.0
                if sample == 9:
                    logits.fill_(float('nan'))
                predicted = dspark_accept._row_argmax(logits, fused=True).reshape(bs, verify_width)
                candidates[:, 1:].copy_(predicted[:, :-1])
                if sample < verify_width - 1:
                    candidates[0, sample + 1] = (candidates[0, sample + 1] + 1) % WIDTH
                if bs > 1 and sample % 2:
                    candidates[1, 2] = (candidates[1, 2] + 1) % WIDTH
                expected = native(**kwargs)
                eager = dspark_verify.accept_greedy_triton(**kwargs)
                if sample == 0:
                    with torch.cuda.graph(graph):
                        captured = dspark_verify.accept_greedy_triton(**kwargs)
                    assert ('DSPARK greedy accept and bonus', 0, True) in _logged
                graph.replay()
                for observed, replay, reference in zip(eager, captured, expected):
                    assert observed.dtype == replay.dtype == reference.dtype
                    assert torch.equal(observed, reference) and torch.equal(replay, reference), (
                        verify_width, bs, sample, observed.tolist(), replay.tolist(), reference.tolist(),
                    )
            graph.reset()
            logits.normal_(generator=rng)
            cutoff = torch.full((bs,), 2, dtype=torch.long, device=logits.device)
            capped = dict(kwargs, cutoff_verify_lens=cutoff)
            assert all(torch.equal(a, b) for a, b in zip(dspark_verify.accept_greedy_triton(**capped), native(**capped)))
            rows.append(dict(verify_width=verify_width, batch=bs, cases=10, cap_fallback=True,
                             epilogue_cases=verify_epilogue(verify_width, bs),
                             native_us=graph_time(lambda: native(**kwargs)),
                             flydsl_us=graph_time(lambda: dspark_verify.accept_greedy_triton(**kwargs))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1, 'Expose one idle gfx938 card'
    args.output.write_text(json.dumps(verify(), indent=2) + '\n')
