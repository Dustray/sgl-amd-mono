"""Deterministic component oracles; not a SGLang full-model accuracy claim.

Equations checked against SGLang e4da960392ebec03a3e2201a77346b7feccaf0d1:
python/sglang/kernels/ops/layernorm/mhc.py and the installed KDA Triton
fused_sigmoid_gating_recurrent.py. Keep state layout [request, head, value, key].
"""

import torch
import torch.nn.functional as F


def rms_norm(x, weight, eps=1e-5):
    values = x.float()
    return (
        values
        * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
        * weight.float()
    ).to(x.dtype)


def quantize_activation(x):
    if x.ndim != 2 or x.shape[-1] < 128 or x.shape[-1] % 128:
        raise ValueError("FP8 activations require [rows,k] with k divisible by 128")
    grouped = x.float().reshape(x.shape[0], -1, 128)
    scale = grouped.abs().amax(-1).clamp_min(1e-10) / 448.0
    normalized = grouped * scale.reciprocal().unsqueeze(-1)
    quantized = normalized.clamp(-448, 448).to(torch.float8_e4m3fn).reshape_as(x)
    return quantized, scale


def linear(x, weight, activation_quantization="bf16"):
    if activation_quantization not in ("bf16", "fp8"):
        raise ValueError("Activation quantization must be bf16 or fp8")
    values = x.float()
    if activation_quantization == "fp8" and weight.scale is not None:
        quantized, scale = quantize_activation(x)
        values = quantized.float() * scale.repeat_interleave(128, -1)
    return F.linear(values, weight.dequantize()).to(x.dtype)


def swiglu(gate, up, limit=10.0):
    # Clamp only the positive gate, and both signs of up (GLM's swiglu_limit).
    return (F.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)).to(
        gate.dtype
    )


def hc_pre(x, fn, scale, base):
    """Return mixed BF16 input, FP32 post gates and FP32 residual mixing matrix.

    Input RMS is over all four streams. The mixed BF16 row is normalized by
    the attention/FFN norm separately, matching the unfused native boundary.
    """
    flat = x.flatten(1).float()
    mixes = F.linear(flat, fn.float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + 1e-5
    )
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + 1e-6
    post = 2.0 * torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
    comb = (mixes[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    mixed = (x.float() * pre.unsqueeze(-1)).sum(1).to(x.dtype)
    return mixed, post, comb


def hc_post(y, residual, post, comb):
    # comb's first axis is the source stream, its second the output stream.
    value = torch.einsum("rsc,rso->roc", residual.float(), comb.float())
    return (value + y.float().unsqueeze(1) * post.float().unsqueeze(-1)).to(
        residual.dtype
    )


def kda_step(
    qkv, beta, forget, gate, conv_weight, a_log, dt_bias, norm_weight, conv, state
):
    """One decode row per request; mutate convolution and recurrent states in place.

    qkv: [R,3,H,128], conv: [R,3,H,128,3] oldest->newest,
    state: [R,H,128(value),128(key)] FP32. No speculative/state-slot indirection.
    """
    window = torch.cat((conv, qkv.unsqueeze(-1)), -1)
    filtered = F.silu((window.float() * conv_weight.float().unsqueeze(0)).sum(-1)).to(
        qkv.dtype
    )
    conv.copy_(window[..., 1:])
    q, k, v = filtered.unbind(1)
    q, k = q.float(), k.float()
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * (128**-0.5)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    # GLM sets lower_bound=-5: this is the bounded sigmoid gate, not softplus.
    decay_log = -5.0 * torch.sigmoid(
        a_log.float().view(1, -1, 1).exp() * (forget.float() + dt_bias.float())
    )
    state.mul_(decay_log.exp().unsqueeze(-2))
    delta = (v.float() - (state * k.unsqueeze(-2)).sum(-1)) * torch.sigmoid(
        beta.float()
    ).unsqueeze(-1)
    state.add_(delta.unsqueeze(-1) * k.unsqueeze(-2))
    core = (state * q.unsqueeze(-2)).sum(-1).to(qkv.dtype)
    values = core.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-5)
    return (normalized * norm_weight.float() * torch.sigmoid(gate.float())).to(
        qkv.dtype
    )
