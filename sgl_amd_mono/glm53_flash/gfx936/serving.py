"""CPU-only contracts for single-request serving with explicitly owned caches."""

from .contract import ContractError

MAX_CONTEXT_LENGTH = 1_048_576


def sampler_writable_logits(logits):
    """Return normal tensor storage: SGLang's sampler scales logits in place."""
    import torch

    with torch.inference_mode(False):
        return logits.clone()


def validate_server_args(args):
    required = {
        "tp_size": 8,
        "pp_size": 1,
        "dp_size": 1,
        "ep_size": 1,
        "max_running_requests": 1,
        "disable_overlap_schedule": True,
        "disable_radix_cache": True,
        "cuda_graph_backend_decode": "disabled",
        "cuda_graph_backend_prefill": "disabled",
        "attention_backend": "amd_glm53_owned",
        "dtype": "bfloat16",
        "kv_cache_dtype": "bfloat16",
    }
    errors = [
        f"{name} must be {value!r}"
        for name, value in required.items()
        if getattr(args, name, None) != value
    ]
    for name in (
        "speculative_algorithm",
        "enable_lora",
        "enable_dp_attention",
        "enable_dp_lm_head",
        "enable_torch_compile",
        "enable_memory_saver",
        "enable_weights_cpu_backup",
        "enable_draft_weights_cpu_backup",
        "enable_multimodal",
        "enable_hisparse",
        "enable_elastic_ep",
        "enable_deterministic_inference",
    ):
        if getattr(args, name, None):
            errors.append(f"{name} is not supported by the GLM owned-cache adapter")
    if not 1 <= (getattr(args, "context_length", 0) or 0) <= MAX_CONTEXT_LENGTH:
        errors.append("context_length exceeds the GLM checkpoint limit")
    if errors:
        raise ContractError("; ".join(errors))


def validate_request(request):
    unsupported = [
        name
        for name in (
            "input_embeds",
            "image_data",
            "video_data",
            "audio_data",
            "return_logprob",
            "return_hidden_states",
            "return_routed_experts",
            "return_indexer_topk",
            "return_entropy",
            "return_sampling_mask",
            "session_params",
            "lora_path",
            "custom_logit_processor",
            "positional_embed_overrides",
        )
        if getattr(request, name, None)
    ]
    if unsupported:
        raise ValueError(
            f"GLM gfx936 initial serving supports text generation only; unsupported: {unsupported}"
        )
    params = getattr(request, "sampling_params", None) or {}
    if params.get("n", 1) != 1:
        raise ValueError("GLM gfx936 initial serving requires sampling n=1")


def validate_token_batch(
    tokens, positions, slot, owner, current_position, capacity, mode
):
    """Validate all metadata before any reset/cache write; return whether to reset."""
    if mode not in ("extend", "decode") or not tokens or len(tokens) != len(positions):
        raise ContractError("GLM serving requires nonempty EXTEND or DECODE token rows")
    if mode == "decode" and len(tokens) != 1:
        raise ContractError("GLM serving decode supports exactly one token")
    if any(type(x) is not int or not 0 <= x < 154880 for x in tokens):
        raise ContractError("GLM serving token IDs are outside the vocabulary")
    if type(slot) is not int or slot < 0 or any(type(x) is not int for x in positions):
        raise ContractError("GLM serving requires integer request slot and positions")
    first = positions[0]
    if (
        positions != list(range(first, first + len(tokens)))
        or not 0 <= first < capacity
        or positions[-1] >= capacity
    ):
        raise ContractError(
            "GLM serving positions must be contiguous and fit the context"
        )
    reset = first == 0
    if reset:
        # Slot 0 is SGLang's dummy warmup slot. Real requests start with extend.
        if mode != "extend" and slot != 0:
            raise ContractError("A new GLM request must begin with prefill")
    elif first != current_position or slot != owner:
        raise ContractError(
            "GLM serving cache owner or sequence position does not match the request"
        )
    return reset
