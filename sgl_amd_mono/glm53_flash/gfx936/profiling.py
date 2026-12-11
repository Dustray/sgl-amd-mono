"""Opt-in operator ranges for the owned-cache GLM runtime."""

import functools
import os
from contextlib import nullcontext

_NULL = nullcontext()


def scope(program, name):
    if not getattr(program, "profile_ranges", False) or not getattr(
        program, "profile_capture_active", False
    ):
        return _NULL
    import torch

    return torch.profiler.record_function(name)


def measured(program, name, function, *args, **kwargs):
    with scope(program, name):
        return function(*args, **kwargs)


def _wrap(program, original, name):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        with scope(program, name):
            return original(*args, **kwargs)

    return wrapped


def install_program_ranges(program):
    if getattr(program, "_glm_operator_wrapped", False):
        return
    program.profile_ranges = True
    program.profile_capture_active = False
    for method in (
        "linear",
        "top8",
        "quantize_activation",
        "grouped_moe",
        "hc_pre",
        "hc_post",
        "kda_step",
        "metadata",
        "write_cache",
        "quantize_query",
        "index_scores",
        "select_tokens",
        "absorb",
        "attend",
        "value_project",
    ):
        setattr(
            program,
            method,
            _wrap(program, getattr(program, method), f"glm/op/{method}"),
        )
    program._glm_operator_wrapped = True


def install_model_ranges(runner):
    from sgl_amd_mono.common.profiling import install_model_ranges as install_common

    existing = getattr(runner, "_mono_profile_ranges", None)
    if existing and existing.get("model") == "glm":
        return existing
    model = runner.model
    state = install_common(runner)
    program = model.core.program
    install_program_ranges(program)
    marked_forward = model.forward
    original_forward = marked_forward.__wrapped__

    @functools.wraps(original_forward)
    def forward(*args, **kwargs):
        import torch

        program.profile_capture_active = torch.autograd._profiler_enabled()
        selected = (
            marked_forward if program.profile_capture_active else original_forward
        )
        return selected(*args, **kwargs)

    model.forward = forward
    original_step = model.core.step

    @functools.wraps(original_step)
    def step(*args, **kwargs):
        with scope(program, f"glm/token/position={model.core.position}"):
            return original_step(*args, **kwargs)

    model.core.step = step
    model.core.reset = _wrap(program, model.core.reset, "glm/reset")
    state["event_directory"] = os.environ.get("SGLANG_AMD_PROFILE_EVENT_DIR")
    graph = getattr(model.core, "graph", None)
    if graph is not None:
        state["graph_operator_directory"] = str(graph.directory)
    state.update(
        model="glm",
        layers=45,
        operator_ranges=True,
        ranges_only_during_capture=True,
        fused_ranges=False,
        gpu_time_source="HIP kernel durations and launch correlations",
    )
    return state
