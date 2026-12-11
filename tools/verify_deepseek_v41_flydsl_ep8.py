# SPDX-License-Identifier: Apache-2.0
"""Compare the gfx938 FlyDSL masked MoE with native SGLang 0.5.18 DeepGEMM."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

MODEL = Path('/dsv41flash/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8')
EXPERT_IDS = (0, 18, 71, 383)
EXPERTS, CAPACITY = 48, 256


def checkpoint_weights(model, index, layer, device, *, draft=False):
    import torch
    from deepgemm import pack_w4a8_moe_hipc_weight
    from safetensors import safe_open

    stack = 'mtp' if draft else 'layers'
    selected = (0, 18, 71, 127) if draft else EXPERT_IDS
    experts = 16 if draft else EXPERTS

    def read(expert, projection, suffix):
        key = f'{stack}.{layer}.ffn.experts.{expert}.w{projection}.weight_{suffix}'
        with safe_open(model / index[key], framework='pt', device='cpu') as shard:
            return shard.get_tensor(key)

    def pack(values):
        # DTK HIPC uses signed high-nibble-first values and scales divided by 16.
        raw = torch.stack(values).to(device).view(torch.uint8)
        signed = ((raw << 4) | (raw >> 4)) ^ 0x88
        return pack_w4a8_moe_hipc_weight(signed.view(torch.int8))

    values = []
    for projections in ((1, 3), (2,)):
        packed = pack([torch.cat([read(e, p, 'packed') for p in projections]) for e in selected])
        scales = torch.stack([
            torch.cat([read(e, p, 'scale') for p in projections]) for e in selected
        ]).to(device=device, dtype=torch.float32) / 16
        values.extend(t.repeat(experts // len(selected), 1, 1) for t in (packed, scales))
    return values


def verify(model, device_index, layers, timing, capacity=CAPACITY):
    os.environ.update(
        SGLANG_AMD_DSV41_FLYDSL_0518='1', SGLANG_AMD_DSV41_HIPC_COMPAT_0518='1',
        SGLANG_AMD_DSV41_INT4_EP8_0518='0', SGLANG_USE_W4A8_MASKED_HIPC='1',
        SGLANG_USE_W4A8_CONTIGUOUS_HIPC='1', SGLANG_USE_AITER='0',
        HIP_GRAPH_ACCUMULATE_DISPATCH='0',
        SGLANG_PLUGINS='sgl_amd_mono_dsv41_int4_ep8_0518,sgl_amd_mono_dsv41_flydsl_0518',
    )
    import torch
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLDispatchOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sglang.srt.plugins import load_plugins

    from sgl_amd_mono_0518.deepseek_v41_flydsl import _logged, around_layer
    from tools.verify_deepseek_v41_flydsl import graph_time

    device = torch.device('cuda', device_index)
    torch.cuda.set_device(device)
    load_plugins()
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    rng = torch.Generator(device=device).manual_seed(67)
    x = torch.empty((EXPERTS, capacity, 5120), dtype=torch.int8, device=device)
    sx = torch.empty((EXPERTS, capacity, 1), dtype=torch.float32, device=device)
    mask = torch.zeros(EXPERTS, dtype=torch.int32, device=device)
    state = HcState(torch.empty((0, 4, 5120), dtype=torch.bfloat16, device=device))
    rows = torch.arange(capacity, device=device)
    cases = (
        (), (1,), (1, 1, 1, 1), (5, 0, 7, 12), (17, 0, 2, 32),
        (1,) * 16, (2,) * 32, (4,) * 48, (1, 17, 0, 33, 4, 0, 5, 7),
    )
    results = []
    with torch.inference_mode():
        for layer_id in layers:
            w13, s13, w2, s2 = checkpoint_weights(model, index, layer_id, device)
            layer = SimpleNamespace(
                w13_weight=w13, w13_weight_scale=s13, w2_weight=w2, w2_weight_scale=s2,
                moe_ep_size=8, moe_tp_size=1, use_hcu_w4a8_reference=True,
                w4a8_padded_intermediate_size=2304, w4a8_ll_padded_intermediate_size=2304,
                moe_runner_config=SimpleNamespace(activation='silu', swiglu_limit=10.0, layer_id=layer_id),
            )
            decoder = SimpleNamespace(
                config=SimpleNamespace(model_type='deepseek_v41'), layer_id=layer_id,
                mlp=SimpleNamespace(experts=layer),
            )
            # This attention rank can be idle and still receive expert inputs from peers.
            batch = SimpleNamespace(forward_mode=ForwardMode.IDLE, global_forward_mode=ForwardMode.DECODE)

            def run(candidate, expected):
                dispatch = DeepEPLLDispatchOutput(x, sx, None, None, mask, expected)

                def compute(*_):
                    return DeepEPMoE.forward_groupgemm_w4a8_marlin_masked(layer, dispatch)

                if candidate:
                    return around_layer(compute, decoder, None, state, None, batch)
                return compute()

            graph = torch.cuda.CUDAGraph()
            for idx, counts in enumerate(cases):
                counts = tuple(min(count, capacity) for count in counts)
                mask.zero_()
                selected = torch.randperm(EXPERTS, generator=rng, device=device)[:len(counts)]
                if counts:
                    mask[selected] = torch.tensor(counts, dtype=torch.int32, device=device)
                x.random_(-127, 128, generator=rng)
                sx.uniform_(0.001, 0.01, generator=rng)
                expected = max(1, max(counts, default=0))
                native = run(False, expected)
                eager = run(True, expected)
                if idx == 0:
                    with torch.cuda.graph(graph):
                        captured = run(True, expected)
                    assert ('W4A8 EP8 masked experts', layer_id, True) in _logged
                graph.replay()
                valid = rows[None, :] < mask[:, None]
                assert torch.equal(native[valid].view(torch.int16), eager[valid].view(torch.int16))
                assert torch.equal(eager[valid].view(torch.int16), captured[valid].view(torch.int16))
                report = {'layer': layer_id, 'capacity': capacity, 'counts': counts, 'bitwise': True}
                if timing:
                    report['graph_us'] = [graph_time(lambda: run(mode, expected)) for mode in (False, True)]
                print(json.dumps(report), flush=True)
                results.append(report)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, default=MODEL)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--layers', nargs='+', type=int, default=(0, 20, 39))
    parser.add_argument('--capacity', type=int, choices=(8, 16, CAPACITY), default=CAPACITY)
    parser.add_argument('--timing', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = verify(args.model_path, args.device, args.layers, args.timing, args.capacity)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
