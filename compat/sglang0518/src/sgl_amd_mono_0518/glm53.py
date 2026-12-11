"""Opt-in gfx936 GLM serving via SGLang and the owned-cache TP8 decoder."""

import os
import time

from sgl_amd_mono.glm53_flash.gfx936.contract import inspect_model
from sgl_amd_mono.glm53_flash.gfx936.serving import (
    validate_request,
    validate_server_args,
)

_registered = False


def _owned_model(config):
    return config.hf_config.architectures == ["Glm5NextForConditionalGeneration"]


def owned_kv_cell_size(original, configurator, kv_configurator, num_layers, **kwargs):
    if _owned_model(kv_configurator.model_config):
        return 0
    return original(configurator, kv_configurator, num_layers, **kwargs)


def owned_mla_kv_pool(original, configurator, *, max_total_num_tokens, **kwargs):
    if not _owned_model(configurator.model_config):
        return original(configurator, max_total_num_tokens=max_total_num_tokens, **kwargs)
    from sgl_amd_mono.glm53_flash.gfx936.owned_kv_pool import OwnedNoOpMLAPool

    return OwnedNoOpMLAPool(
        max_total_num_tokens,
        page_size=configurator.pool_page_size,
        dtype=configurator.kv_cache_dtype,
        kv_lora_rank=configurator.model_config.kv_lora_rank,
        qk_rope_head_dim=configurator.model_config.qk_rope_head_dim,
        layer_num=configurator.layer_info.num_effective_layers,
        device=configurator.device,
        enable_memory_saver=False,
        start_layer=configurator.layer_info.start_layer,
        end_layer=configurator.layer_info.end_layer,
    )


def before_resolve(args):
    inspect_model(args.model_path, args.tp_size)
    validate_server_args(args)
    # This checkpoint also contains vision weights. The owned-cache adapter is
    # text-only; SGLang otherwise infers multimodal from the nested config and
    # tries to instantiate an unavailable GLM5Next processor.
    if args.enable_multimodal is None:
        args.enable_multimodal = False


def around_load_model(original, loader, *, model_config, device_config):
    if model_config.hf_config.architectures != ["Glm5NextForConditionalGeneration"]:
        return original(loader, model_config=model_config, device_config=device_config)
    from sgl_amd_mono.glm53_flash.gfx936.sglang_models.glm5_next import (
        Glm5NextForConditionalGeneration,
    )

    loader.counter_before_loading_weights = time.perf_counter()
    model = Glm5NextForConditionalGeneration(model_config, device_config.device)
    loader.counter_after_loading_weights = time.perf_counter()
    return model.eval()


def before_validate_request(manager, request, input_ids):
    validate_request(request)


def after_initialize(result, runner):
    if os.environ.get("SGLANG_AMD_PROFILE_RANGES") == "1":
        from sgl_amd_mono.glm53_flash.gfx936.profiling import install_model_ranges

        install_model_ranges(runner)


def after_internal_state(result, scheduler, *args, **kwargs):
    model = scheduler.tp_worker.model_runner.model
    if hasattr(model, "status"):
        result.internal_state["amd_glm53_flash_gfx936"] = model.status()
    ranges = getattr(scheduler.tp_worker.model_runner, "_mono_profile_ranges", None)
    if ranges is not None:
        result.internal_state["amd_profile_ranges"] = ranges


def register():
    global _registered
    if _registered or os.environ.get("SGLANG_AMD_GLM53_FLASH_0518") != "1":
        return
    from .glm53_config import register as register_config

    register_config(owned_cache=True)
    from sglang.srt.layers.attention.attention_registry import (
        register_attention_backend,
    )
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.server_args import add_attention_backend_choices

    from sgl_amd_mono.glm53_flash.gfx936.sglang_models.glm5_next import (
        OwnedAttentionBackend,
    )

    if os.environ.get("SGLANG_AMD_PROFILE_RANGES") == "1" and os.environ.get(
        "SGLANG_AMD_PROFILE_EVENT_DIR"
    ):
        from sgl_amd_mono.common.profiling import register_frontend_ranges

        register_frontend_ranges()
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.initialize",
        after_initialize,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator._compute_cell_size",
        owned_kv_cell_size,
        HookType.AROUND,
    )
    for method in ("_build_mla_kv_pool", "_build_oot_mla_kv_pool"):
        HookRegistry.register(
            "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator."
            + method,
            owned_mla_kv_pool,
            HookType.AROUND,
        )
    ModelRegistry.register("sgl_amd_mono.glm53_flash.gfx936.sglang_models")
    register_attention_backend("amd_glm53_owned")(OwnedAttentionBackend)
    add_attention_backend_choices(["amd_glm53_owned"])
    HookRegistry.register(
        "sglang.srt.server_args.ServerArgs.resolve_once",
        before_resolve,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.model_loader.loader.DefaultModelLoader.load_model",
        around_load_model,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.tokenizer_manager.TokenizerManager._validate_one_request",
        before_validate_request,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_internal_state",
        after_internal_state,
        HookType.AFTER,
    )
    _registered = True
