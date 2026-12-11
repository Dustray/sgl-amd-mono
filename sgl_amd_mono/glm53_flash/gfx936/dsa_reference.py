"""GLM NoPE MLA/KPool equations, independent of SGLang's packed cache ABI.

Reference: SGLang e4da960392ebec03a3e2201a77346b7feccaf0d1,
srt/layers/attention/dsa/{dsa_indexer_kpool,kpool_fp8_index}.py.
FP8 index scales use the pinned model's UE8M0 (power-of-two) policy.
"""

import torch
import torch.nn.functional as F

from .reference import rms_norm


def hadamard(x):
    if x.shape[-1] != 128:
        raise ValueError("GLM index rotation requires 128 columns")
    value = x.float()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pairs = value.reshape(*value.shape[:-1], -1, 2, stride)
        a, b = pairs.unbind(-2)
        value = torch.stack((a + b, a - b), -2).flatten(-3)
    return (value * (128**-0.5)).to(x.dtype)


def quantize_index(x):
    scale = x.float().abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0)
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    quantized = (
        (x.float() / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    return quantized.view(torch.uint8), scale


def compress_pool(keys, gates, ape):
    """Pool axis -2 has four keys, independently weighted for each of 128 columns."""
    scores = gates.float() + ape.float()
    probabilities = (scores - scores.amax(-2, keepdim=True)).exp()
    # Ascending token order follows the native kernel, rather than a parallel sum.
    numerator = torch.zeros_like(scores[..., 0, :])
    denominator = torch.zeros_like(numerator)
    for i in range(4):
        numerator = numerator + keys[..., i, :].float() * probabilities[..., i, :]
        denominator = denominator + probabilities[..., i, :]
    pooled = (numerator / denominator).to(torch.bfloat16)
    return quantize_index(hadamard(pooled))


def write_cache(
    raw_kv, raw_key, gate, norm, ln_weight, ln_bias, ape, requests, positions, cache
):
    kv = rms_norm(raw_kv, norm)
    keys = F.layer_norm(
        raw_key.float(), (128,), ln_weight.float(), ln_bias.float(), 1e-6
    ).to(torch.bfloat16)
    for row, (request, position) in enumerate(zip(requests, positions)):
        if request <= 0:
            continue
        cache.kv[request, position].copy_(kv[row])
        phase = position % 4
        if phase == 3:
            history_keys = torch.cat((cache.tail_key[request, :3], keys[row : row + 1]))
            history_gates = torch.cat(
                (cache.tail_gate[request, :3], gate[row : row + 1])
            )
            packed, scale = compress_pool(history_keys, history_gates, ape)
            cache.index[request, position // 4].copy_(packed)
            cache.scale[request, position // 4].copy_(scale)
        cache.tail_key[request, phase].copy_(keys[row])
        cache.tail_gate[request, phase].copy_(gate[row])


def index_scores(queries, query_scales, head_weights, requests, positions, cache):
    rows, width = len(requests), cache.pools
    scores = torch.full(
        (rows, width), -torch.inf, dtype=torch.float32, device=cache.kv.device
    )
    q = queries.view(torch.float8_e4m3fn).float()
    for row, (request, position) in enumerate(zip(requests, positions)):
        groups = (position + 1) // 4
        if request <= 0 or groups == 0:
            continue
        keys = cache.index[request, :groups].view(torch.float8_e4m3fn).float()
        dots = F.linear(q[row], keys).clamp_min(0)
        weights = (
            head_weights[row].float() * query_scales[row] * (128**-0.5) * (32**-0.5)
        )
        value = torch.zeros(groups, dtype=torch.float32, device=scores.device)
        for head in range(32):
            value = value + dots[head] * weights[head]
        scores[row, :groups] = value * cache.scale[request, :groups]
    return scores


def select_tokens(scores, positions):
    selected = torch.full(
        (len(positions), 2051), -1, dtype=torch.int32, device=scores.device
    )
    for row, position in enumerate(positions):
        if position < 0:
            continue
        length, groups = position + 1, (position + 1) // 4
        if groups <= 512:
            tokens = torch.arange(length, dtype=torch.int32, device=scores.device)
        else:
            pools = torch.argsort(scores[row, :groups], descending=True, stable=True)[
                :512
            ]
            tokens = (
                (pools[:, None] * 4 + torch.arange(4, device=scores.device))
                .flatten()
                .int()
            )
            tail = torch.arange(
                groups * 4, length, dtype=torch.int32, device=scores.device
            )
            tokens = torch.cat((tokens, tail))
        selected[row, : tokens.numel()] = tokens
    return selected


def absorb(query, kv_b):
    weights = kv_b.reshape(8, 512, 512)[:, :256]
    return torch.einsum("rhd,hdk->rhk", query.float(), weights.float()).to(
        torch.bfloat16
    )


def attend(query, selected, requests, positions, cache):
    output = torch.zeros_like(query)
    for row, (request, position) in enumerate(zip(requests, positions)):
        if request <= 0:
            continue
        tokens = selected[row]
        tokens = tokens[(tokens >= 0) & (tokens <= position)].long()
        if tokens.numel() == 0:
            continue
        values = cache.kv[request, tokens].float()
        probabilities = (F.linear(query[row].float(), values) * (256**-0.5)).softmax(-1)
        output[row] = (probabilities @ values).to(torch.bfloat16)
    return output


def value_project(latent, kv_b):
    weights = kv_b.reshape(8, 512, 512)[:, 256:]
    return torch.einsum("rhk,hdk->rhd", latent.float(), weights.float()).to(
        torch.bfloat16
    )
