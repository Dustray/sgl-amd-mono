# SPDX-License-Identifier: Apache-2.0
"""Check single-node gfx938 EP dispatch and combine in eager and Graph."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def inputs(ranks, rows, case, experts, topk):
    rng = torch.Generator().manual_seed(938 + case * 17 + rows)
    x = torch.randn((ranks * rows, 5120), generator=rng).bfloat16()
    x *= torch.arange(1, ranks * rows + 1).unsqueeze(-1) / 13
    if case == 4:
        x *= 1e-9
    if case == 5:
        x.zero_()
    ids = torch.stack([torch.randperm(ranks * experts, generator=rng)[:topk] for _ in x])
    if case % 4 == 0:
        ids[:, 0] = experts - 1
        ids[:, 1:] = torch.where(ids[:, 1:] == experts - 1, -1, ids[:, 1:])
    if case % 4 == 1:
        ids[-rows:] = -1
    if case % 4 == 2:
        ids.fill_(-1)
    if case % 4 == 3 and case != 3:
        ids[:, 1] = ids[:, 0]
    weights = torch.rand(ids.shape, generator=rng) * 0.375
    return x, ids, weights


def projection(packed, rank, experts):
    bias = torch.arange(rank * experts, (rank + 1) * experts, device=packed.device).reshape(-1, 1, 1)
    return (packed.float() / 16 + bias / 64).bfloat16()


def sort_dispatch_rows(packed, scales):
    values = packed.cpu()
    weights = scales.cpu().flatten()
    # Native arrival order can differ for source rows with equal amax values.
    order = sorted(range(len(weights)), key=lambda row: (weights[row].item(), values[row].numpy().tobytes()))
    return values[order], weights[order]


def validate(rank, rows, case, x, ids, weights, dispatch, result, experts):
    maximum = x.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    limit = torch.full_like(maximum, 127)
    scale = maximum * (1.0 / 127.0)
    quant = (x.float() * (limit / maximum)).round().to(torch.int8)
    packed, scales, counts, placement = (item.cpu() for item in dispatch)
    expected_counts = torch.zeros_like(counts)
    for expert in range(experts):
        matches = ids == rank * experts + expert
        selected = matches.any(dim=1)
        count = selected.sum().item()
        expected_counts[expert] = count
        assert torch.equal(scales[expert, :count], scale[selected]), (
            rank, rows, case, expert, 'scale', scales[expert, :count].tolist(), scale[selected].tolist(),
        )
        actual = packed[expert, :count]
        correct = quant[selected]
        if not torch.equal(actual, correct):
            diff = actual != correct
            raise AssertionError((rank, rows, case, expert, 'INT8 payload', diff.sum().item(),
                                  actual[diff][:8].tolist(), correct[diff][:8].tolist()))
        if count:
            expected = expert * packed.shape[1] + torch.arange(count)
            assert torch.equal(placement.view_as(ids)[matches], expected.repeat_interleave(matches[selected].sum(1)))
    assert torch.equal(counts, expected_counts), (rank, expected_counts, counts)

    local = slice(rank * rows, (rank + 1) * rows)
    expected = torch.zeros((rows, x.shape[-1]), dtype=torch.float32)
    for slot in range(ids.shape[1]):
        ids_slot = ids[local, slot]
        weighted = weights[local, slot].masked_fill(ids_slot < 0, 0)
        value = (quant[local].float() / 16 + ids_slot[:, None] / 64).bfloat16()
        expected = torch.addcmul(expected, value.float(), weighted[:, None])
    assert torch.equal(result.cpu(), expected.bfloat16()), (rank, rows, case, 'combine')


def graph_time(graph):
    for _ in range(4):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (32 * 8)


def verify_checkpoint(transport, peer, group, layer_id, experts, topk):
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLDispatchOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.plugins import load_plugins
    from sgl_amd_mono_0518 import deepseek_v41_flydsl as hooks
    from tools.verify_deepseek_v41_flydsl_ep8 import MODEL, checkpoint_weights

    load_plugins()
    rank, ranks, device = transport.rank, transport.ranks, transport.device
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    w13, s13, w2, s2 = checkpoint_weights(MODEL, index, layer_id, device, draft=experts == 16)
    layer = SimpleNamespace(
        layer_id=layer_id, num_experts=experts * ranks, num_local_experts=experts,
        moe_ep_size=8, moe_ep_rank=rank, moe_tp_size=1, deprecate_flag=False, num_fused_shared_experts=0,
        use_hcu_w4a8_reference=True, w13_weight=w13, w13_weight_scale=s13, w2_weight=w2, w2_weight_scale=s2,
        w4a8_padded_intermediate_size=2304, w4a8_ll_padded_intermediate_size=2304,
        moe_runner_config=SimpleNamespace(activation='silu', swiglu_limit=10.0, layer_id=layer_id),
    )
    layer.forward_groupgemm_w4a8_marlin_masked = lambda dispatch: DeepEPMoE.forward_groupgemm_w4a8_marlin_masked(layer, dispatch)
    count = 0
    for rows in transport.capture_rows:
        local = slice(rank * rows, (rank + 1) * rows)
        x = torch.empty((rows, 5120), dtype=torch.bfloat16, device=device)
        route = SimpleNamespace(
            topk_ids=torch.empty((rows, topk), dtype=torch.int64, device=device),
            topk_weights=torch.empty((rows, topk), dtype=torch.float32, device=device),
        )

        def original():
            recv, mask, handle, _, _ = peer.low_latency_dispatch(
                x, route.topk_ids, route.topk_weights, 32, experts * ranks, quant_type=1,
            )
            buf = DeepEPLLDispatchOutput(*recv, route.topk_ids, route.topk_weights, mask, 1)
            projected = layer.forward_groupgemm_w4a8_marlin_masked(buf)
            return peer.low_latency_combine(projected, route.topk_ids, route.topk_weights, handle)[0]

        def candidate():
            if not transport.verify_width:
                return hooks._run_ep_transport(transport, layer, x, route, layer_id)
            if torch.cuda.is_current_stream_capturing():
                owner = SimpleNamespace(_dsv41_flydsl_ep_transport=transport)
                batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, global_num_tokens_cpu=[rows] * ranks)

                def native_body(*_):
                    return DeepEPMoE.forward_impl(layer, x, route)

                entry = hooks.around_draft_body if experts == 16 else hooks.around_body
                return entry(native_body, owner, route.topk_ids[:, 0], None, batch, None)
            token = hooks._verify_ep_transport.set(transport)
            try:
                return DeepEPMoE.forward_impl(layer, x, route)
            finally:
                hooks._verify_ep_transport.reset(token)

        graph = torch.cuda.CUDAGraph()
        for case in (0, 1, 2, 3, 4, 5):
            hidden, ids, weights = inputs(ranks, rows, case, experts, topk)
            x.copy_(hidden[local])
            route.topk_ids.copy_(ids[local])
            route.topk_weights.copy_(weights[local])
            expected = original()
            eager = candidate()
            if case == 0:
                with torch.cuda.graph(graph):
                    captured = candidate()
                expert_stage = 'DSPARK draft W4A8 EP8 masked experts' if experts == 16 else 'W4A8 EP8 masked experts'
                assert (expert_stage, layer_id, True) in hooks._logged
                prefix = hooks._verify_stage_prefix(transport) if transport.verify_width else ''
                stage = prefix + 'EP8 dispatch and combine'
                assert (stage, layer_id, True) in hooks._logged
            graph.replay()
            transport.check()
            assert torch.equal(eager, expected) and torch.equal(captured, expected), (rank, rows, case)
            count += 1
        graph.reset()
    dist.barrier(group=group)
    return count


def run(rank, ranks, rendezvous, output, native, timing, checkpoint_layer, verify_width, draft):
    from sgl_amd_mono.deepseek_v41.gfx938.flydsl_ep8_transport import EXPERTS, HIDDEN, TOPK, ExpertParallelTransport

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    assert torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] == 'gfx938'
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=ranks, timeout=timedelta(seconds=120))
    group = dist.group.WORLD
    experts, topk = (16, 3) if draft else (EXPERTS, TOPK)
    transport = ExpertParallelTransport(group, rank, ranks, device, verify_width=verify_width, experts=experts, topk=topk)
    transport.verify_startup(group)
    peer = None
    if native:
        from deep_ep import Buffer

        capacity = 32
        rdma_bytes = Buffer.get_low_latency_rdma_size_hint(capacity, HIDDEN, ranks, experts * ranks, num_topk=topk)
        peer = Buffer(group, num_rdma_bytes=rdma_bytes, low_latency_mode=True, num_qps_per_rank=experts,
                      explicitly_destroy=True)

    eager_calls = graph_calls = 0
    native_rows = []
    times = []
    for rows in transport.capture_rows:
        x_gpu = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        ids_gpu = torch.empty((rows, topk), dtype=torch.int64 if rows == transport.capture_rows[0] else torch.int32,
                              device=device)
        w_gpu = torch.empty((rows, topk), dtype=torch.float32, device=device)
        local = slice(rank * rows, (rank + 1) * rows)

        def candidate():
            dispatch = transport.dispatch(x_gpu, ids_gpu)
            out = transport.combine(projection(dispatch[0], rank, experts), w_gpu, dispatch[3])
            return dispatch, out

        graph = torch.cuda.CUDAGraph()
        for case in range(12):
            x, ids, weights = inputs(ranks, rows, case, experts, topk)
            x_gpu.copy_(x[local])
            ids_gpu.copy_(ids[local])
            w_gpu.copy_(weights[local])
            if case % 4 == 0 and rank == case % ranks:
                time.sleep(0.02)
            eager = candidate()
            transport.check()
            validate(rank, rows, case, x, ids, weights, *eager, experts)
            eager_calls += 1
            if case == 0:
                with torch.cuda.graph(graph):
                    captured = candidate()
            graph.replay()
            transport.check()
            validate(rank, rows, case, x, ids, weights, *captured, experts)
            graph_calls += 1
            if peer is not None and case not in (7, 11):
                deep_ids = ids_gpu.long()
                recv, counts, handle, _, _ = peer.low_latency_dispatch(
                    x_gpu, deep_ids, w_gpu, capacity, experts * ranks, quant_type=1,
                )
                ref, _, _ = peer.low_latency_combine(projection(recv[0], rank, experts), deep_ids, w_gpu, handle)
                q, scales, expected_counts, _ = eager[0]
                assert torch.equal(counts, expected_counts)
                quant_mismatches = scale_mismatches = 0
                for expert, count in enumerate(counts.tolist()):
                    if count:
                        got_q, got_scales = sort_dispatch_rows(q[expert, :count], scales[expert, :count])
                        ref_q, ref_scales = sort_dispatch_rows(recv[0][expert, :count], recv[1][expert, :count])
                        quant_mismatches += (got_q != ref_q).sum().item()
                        scale_mismatches += (got_scales != ref_scales).sum().item()
                comparison = {
                    'batch': rows, 'case': case, 'quant_mismatches': quant_mismatches, 'scale_mismatches': scale_mismatches,
                    'combine_mismatches': (ref != eager[1]).sum().item(),
                    'combine_max_abs': (ref.float() - eager[1].float()).abs().max().item(),
                    'native_scales': sorted(set(recv[1][
                        torch.arange(recv[1].shape[1], device=device)[None, :] < counts[:, None]
                    ].flatten().tolist())),
                }
                assert quant_mismatches == scale_mismatches == comparison['combine_mismatches'] == 0, (
                    rank, comparison,
                )
                native_rows.append(comparison)
        graph.reset()

        if timing:
            x, ids, weights = inputs(ranks, rows, 3, experts, topk)
            x_gpu.copy_(x[local])
            ids_gpu.copy_(ids[local])
            w_gpu.copy_(weights[local])
            deep_ids = ids_gpu.long()
            reference = torch.full((experts, ranks * capacity, HIDDEN), 0.75, dtype=torch.bfloat16, device=device)
            candidate_values = reference[:, :ranks * rows, :].contiguous()

            def native_step():
                _, _, handle, _, _ = peer.low_latency_dispatch(
                    x_gpu, deep_ids, w_gpu, capacity, experts * ranks, quant_type=1,
                )
                return peer.low_latency_combine(reference, deep_ids, w_gpu, handle)[0]

            def candidate_step():
                placement = transport.dispatch(x_gpu, deep_ids)[3]
                return transport.combine(candidate_values, w_gpu, placement)

            a = torch.cuda.CUDAGraph()
            b = torch.cuda.CUDAGraph()
            assert torch.equal(native_step(), candidate_step())
            with torch.cuda.graph(a):
                for _ in range(8):
                    baseline = native_step()
            with torch.cuda.graph(b):
                for _ in range(8):
                    candidate_result = candidate_step()
            dist.barrier(group=group)
            native_us = graph_time(a)
            dist.barrier(group=group)
            flydsl_us = graph_time(b)
            transport.check()
            assert torch.equal(baseline, candidate_result)
            times.append({'batch': rows, 'native_us': native_us, 'flydsl_us': flydsl_us})
            a.reset()
            b.reset()

    real_cases = 0
    if checkpoint_layer is not None:
        real_cases = verify_checkpoint(transport, peer, group, checkpoint_layer, experts, topk)
    if peer is not None:
        dist.barrier(group=group)
        peer.destroy()
    broken = ExpertParallelTransport(group, rank, ranks, device, verify_width=verify_width, timeout=0.25, experts=experts, topk=topk)
    if rank:
        rows = broken.capture_rows[0]
        x, _, _ = inputs(ranks, rows, 0, experts, topk)
        ids = torch.full((rows, topk), -1, dtype=torch.int64, device=device)
        _, _, counts, _ = broken.dispatch(x[:rows].to(device), ids)
        try:
            broken.check()
        except RuntimeError as error:
            assert 'peer wait failed in phase 1' in str(error)
        else:
            raise AssertionError('missing rank was not reported')
        assert not counts.any().item()
    dist.barrier(group=group)
    report = {'rank': rank, 'ranks': ranks, 'eager': eager_calls, 'graph': graph_calls,
              'missing_rank_reported': True, 'native': native_rows, 'graph_transport_us': times,
              'checkpoint_layer': checkpoint_layer, 'checkpoint_cases': real_cases, 'verify_width': verify_width,
              'experts': experts, 'topk': topk}
    if output:
        Path(output, f'rank{rank}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranks', type=int, choices=(2, 4, 8), default=2)
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--timing', action='store_true')
    parser.add_argument('--checkpoint-layer', type=int)
    parser.add_argument('--verify-width', type=int, choices=(5, 6), default=0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--draft', action='store_true')
    args = parser.parse_args()
    if args.timing and not args.native:
        parser.error('--timing requires --native')
    if args.checkpoint_layer is not None:
        if not args.native:
            parser.error('--checkpoint-layer requires --native')
        os.environ.update(
            SGLANG_AMD_DSV41_FLYDSL_0518='1', SGLANG_AMD_DSV41_HIPC_COMPAT_0518='1',
            SGLANG_AMD_DSV41_INT4_EP8_0518='0', SGLANG_USE_W4A8_MASKED_HIPC='1',
            SGLANG_USE_W4A8_CONTIGUOUS_HIPC='1', SGLANG_USE_AITER='0',
            SGLANG_PLUGINS='sgl_amd_mono_dsv41_int4_ep8_0518,sgl_amd_mono_dsv41_flydsl_0518',
        )
        if args.verify_width:
            os.environ['SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP'] = '1'
    assert torch.cuda.device_count() == args.ranks, 'Expose only the cards assigned to the test'
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dsv41-ep-') as directory:
        rendezvous = (Path(directory) / 'rendezvous').as_uri()
        mp.spawn(run, args=(args.ranks, rendezvous, args.output, args.native, args.timing,
                            args.checkpoint_layer, args.verify_width, args.draft),
                 nprocs=args.ranks)


if __name__ == '__main__':
    main()
