"""Opt-in GLM5Next configuration compatibility, not a serving-model plugin.

Called explicitly by preflight and future GLM model integration. No installed
SGLang files are edited and no global model entry point is enabled yet.
"""

from sgl_amd_mono.glm53_flash.gfx936.sglang_config import (
    Glm5NextTextConfig,
    register_transformers_config,
)

_registered = False
_owned_cache = None


def after_model_shapes(result, model_config):
    if not isinstance(model_config.hf_text_config, Glm5NextTextConfig):
        return
    from sglang.srt.configs.model_config import AttentionArch

    text = model_config.hf_text_config
    # The checkpoint's head_dim=0 is a sentinel. MLA stores a 512-wide latent;
    # its query/key heads are 256 wide with no rotary part. Treating it as MHA
    # would allocate zero-width cache rows and choose the wrong attention path.
    model_config.attention_arch = AttentionArch.MLA
    model_config.head_dim = text.qk_nope_head_dim + text.qk_rope_head_dim
    model_config.v_head_dim = text.v_head_dim
    model_config.kv_lora_rank = text.kv_lora_rank
    model_config.qk_nope_head_dim = text.qk_nope_head_dim
    model_config.qk_rope_head_dim = text.qk_rope_head_dim
    model_config.swa_kv_lora_rank = text.kv_lora_rank
    model_config.swa_qk_rope_head_dim = text.qk_rope_head_dim
    model_config.index_head_dim = text.index_head_dim
    model_config._init_mla_scaling(None)


def register(owned_cache=False):
    global _registered, _owned_cache
    if _registered:
        if _owned_cache != owned_cache:
            raise RuntimeError(
                "GLM configuration cache policy cannot change within a process"
            )
        return
    register_transformers_config()
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec,
        get_linear_attn_spec_by_arch,
        register_linear_attn_model,
    )
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    architecture = "Glm5NextForConditionalGeneration"
    if get_linear_attn_spec_by_arch(architecture) is not None:
        raise RuntimeError(
            "Refusing to override an existing GLM5Next linear-attention registration"
        )
    if not owned_cache:
        register_linear_attn_model(
            LinearAttnModelSpec(
                config_class=Glm5NextTextConfig,
                backend_class_name="sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend",
                arch_names=[architecture],
                unwrap_text_config=True,
            )
        )
    HookRegistry.register(
        "sglang.srt.configs.model_config.ModelConfig._derive_model_shapes",
        after_model_shapes,
        HookType.AFTER,
    )
    _registered = True
    _owned_cache = owned_cache
