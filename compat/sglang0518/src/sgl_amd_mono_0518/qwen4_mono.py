# SPDX-License-Identifier: Apache-2.0
"""SGLang 0.5.18 hooks for the opt-in Qwen4 gfx936 decode path."""

from sgl_amd_mono.qwen4_35b_a3b.gfx936.runner import Qwen4Decode, validate_server


_runtime = None


def _after_resolve(result, server_args):
    validate_server(server_args)


def _after_initialize(result, runner):
    global _runtime
    _runtime = Qwen4Decode(runner)


def _around_graph_capture(original, graph_runner, *args, **kwargs):
    if _runtime is not None and graph_runner.model_runner is _runtime.runner:
        return _runtime.capture_graph(original, graph_runner, *args, **kwargs)
    return original(graph_runner, *args, **kwargs)


def _after_internal_state(result, scheduler, request):
    if _runtime is not None:
        result.internal_state["amd_qwen4_gfx936"] = _runtime.snapshot()


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, hook in (
        ("sglang.srt.server_args.ServerArgs.resolve_once", _after_resolve),
        ("sglang.srt.model_executor.model_runner.ModelRunner.initialize", _after_initialize),
        ("sglang.srt.managers.scheduler.Scheduler.get_internal_state", _after_internal_state),
    ):
        HookRegistry.register(target, hook, HookType.AFTER)
    HookRegistry.register(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture",
        _around_graph_capture,
        HookType.AROUND,
    )
