"""Model selection and native/mono execution are independent benchmark axes."""

import sys
from types import SimpleNamespace

import pytest

import bench_flash_next as bench
from sgl_amd_mono.common import gpus


def info(model="glm", mono=True):
    state = {"stage": "ready", "poisoned": False, "rank": 0, "token_steps": 0}
    if model == "qwen":
        state = {
            "tp_rank": 0,
            "completed_decode_steps": 0,
            "full_model_shadow_checks": [],
            "acceptance_status": "serving_shadow_passed",
        }
    if model == "qwen4":
        state = {"rank": 0, "decode_steps": 0, "graph_replays": 0, "eager_steps": 0, "kernel_executions": 0}
    return {
        "internal_states": [{bench.MODELS[model].state_key: state}] if mono else [],
        "attention_backend": "amd_glm53_owned" if model == "glm" and mono else "triton",
        "tp_size": bench.MODELS[model].tp_size,
        "stream_interval": 1,
        "context_length": 4096,
        "cuda_graph_backend_decode": "disabled",
        "kv_cache_dtype": "bfloat16",
        "max_running_requests": 1,
        "served_model_name": bench.MODELS[model].name,
    }


def arguments(model="glm", mode="mono"):
    return SimpleNamespace(
        model=model,
        mode=mode,
        graph=False,
        batch_size=[1],
        profile=False,
        input_len=[16],
        output_len=[8],
        turns=1,
        repeats=1,
    )


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["bench_flash_next.py", *argv])
    return bench.parse_arguments()


@pytest.mark.parametrize("model", ["qwen", "qwen4", "glm"])
@pytest.mark.parametrize("mode", ["native", "mono"])
def test_model_and_mode_select_independent_valid_server_paths(model, mode):
    bench.check_server(arguments(model, mode), info(model, mono=mode == "mono"))


@pytest.mark.parametrize("mode", ["native", "mono"])
def test_glm_runtime_cannot_be_labeled_as_qwen(mode):
    with pytest.raises(RuntimeError, match="--model glm"):
        bench.check_server(arguments("qwen", mode), info())


@pytest.mark.parametrize("model,other", [("qwen", "glm"), ("glm", "qwen"), ("qwen", "qwen4"), ("qwen4", "qwen")])
def test_named_native_server_must_match_selected_model(model, other):
    with pytest.raises(RuntimeError, match=f"--model {other}"):
        bench.check_server(arguments(model, "native"), info(other, mono=False))


@pytest.mark.parametrize("model", ["qwen", "qwen4", "glm"])
def test_local_adapter_cannot_be_labeled_native(model):
    with pytest.raises(RuntimeError, match="--mode mono"):
        bench.check_server(arguments(model, "native"), info(model))


def test_adapter_backend_without_runtime_state_is_not_a_native_baseline():
    missing = {**info(), "internal_states": []}
    with pytest.raises(RuntimeError, match="--mode mono"):
        bench.check_server(arguments("glm", "native"), missing)
    with pytest.raises(RuntimeError, match="no GLM-5.3-Flash mono runtime"):
        bench.check_server(arguments(), missing)


def test_actual_server_context_is_checked_for_all_models():
    for model in bench.MODELS:
        with pytest.raises(RuntimeError, match="attached server context"):
            bench.check_server(arguments(model), {**info(model), "context_length": 16})


@pytest.mark.parametrize("mode", ["native", "mono"])
def test_qwen_default_preserves_existing_commands(monkeypatch, mode):
    args = parse(monkeypatch, "--mode", mode)
    assert args.model == "qwen"
    assert args.model_path == bench.MODELS["qwen"].checkpoint


@pytest.mark.parametrize("mode", ["native", "mono"])
def test_glm_accepts_both_mode_names_with_explicit_model(monkeypatch, mode):
    args = parse(
        monkeypatch, "--model", "glm", "--mode", mode, "--url", "http://127.0.0.1:30253"
    )
    assert args.model == "glm" and args.mode == mode
    assert args.model_path == bench.MODELS["glm"].checkpoint


def test_native_capabilities_are_not_limited_by_glm_mono_batch_or_cache_policy(
    monkeypatch,
):
    args = parse(
        monkeypatch,
        "--model",
        "glm",
        "--mode",
        "native",
        "--url",
        "http://example.invalid",
        "--batch-size",
        "2",
        "--keep-cache",
    )
    bench.check_server(args, {**info("glm", mono=False), "max_running_requests": 2})


def test_model_path_override_is_independent_of_model_and_mode(monkeypatch):
    args = parse(
        monkeypatch,
        "--model",
        "glm",
        "--mode",
        "mono",
        "--url",
        "http://example.invalid",
        "--model-path",
        "/tmp/another-glm-snapshot",
    )
    assert args.model_path == "/tmp/another-glm-snapshot"


def test_model_name_is_not_an_execution_mode(monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--mode", "glm", "--url", "http://example.invalid")


@pytest.mark.parametrize(
    "extra",
    [
        ["--batch-size", "2"],
        ["--profile", "--profile-mono-only"],
        ["--keep-cache"],
        ["--strict-accuracy"],
        ["--context-length", "1048577"],
    ],
)
def test_glm_mono_rejects_unsupported_capabilities(monkeypatch, extra):
    with pytest.raises(SystemExit):
        parse(
            monkeypatch,
            "--model",
            "glm",
            "--mode",
            "mono",
            "--url",
            "http://example.invalid",
            *extra,
        )


def test_glm_mono_accepts_official_context_limit(monkeypatch):
    args = parse(
        monkeypatch,
        "--model", "glm", "--mode", "mono",
        "--url", "http://example.invalid",
        "--context-length", "1048576",
    )
    assert args.context_length == 1048576


@pytest.mark.parametrize("mode", ["native", "mono"])
def test_glm_does_not_fall_through_to_qwen_autolaunch(monkeypatch, mode):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--model", "glm", "--mode", mode)
    args = parse(
        monkeypatch, "--model", "glm", "--mode", mode, "--url", "http://example.invalid"
    )
    with pytest.raises(RuntimeError, match="automatic launch"):
        bench.server_command(args)


def test_qwen_mono_graph_batch_and_context_limits_remain_supported(monkeypatch):
    args = parse(
        monkeypatch,
        "--model",
        "qwen",
        "--mode",
        "mono",
        "--batch-size",
        "1",
        "2",
        "--graph",
        "--profile",
        "--context-length",
        "262144",
    )
    command = bench.server_command(args)
    assert "launch_qwen_flash_next.sh" in command[1]
    assert command[command.index("--cuda-graph-backend-decode") + 1] == "full"
    assert args.batch_size == [1, 2]


@pytest.mark.parametrize("mode,enabled", [("native", "0"), ("mono", "1")])
def test_qwen4_launch_uses_four_cards_and_the_selected_serving_path(monkeypatch, tmp_path, mode, enabled):
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("SGLANG_AMD_FLASH_NEXT_0518", "1")
    args = parse(monkeypatch, "--model", "qwen4", "--mode", mode, "--graph", "--numa", "on")
    command = bench.server_command(args)
    assert command[1].endswith("launch_qwen4_native.sh")
    numa = command.index("--numa-node")
    assert command[numa + 1:numa + 6] == ["0", "1", "2", "3", "--cuda-graph-backend-decode"]
    assert command[command.index("--cuda-graph-bs-decode") + 1] == "1"
    environment, _ = bench.server_environment(args, tmp_path)
    assert environment["HIP_VISIBLE_DEVICES"] == "0,1,2,3"
    assert environment["SGLANG_AMD_QWEN4_MONO"] == enabled
    assert environment["SGLANG_AMD_FLASH_NEXT_0518"] == "0"
    assert environment["QWEN4_MODEL_PATH"] == bench.MODELS["qwen4"].checkpoint
    assert "Qwen4-35B-A3B TP4 BF16" in bench.render(args, [])


def test_qwen4_idle_check_only_uses_selected_cards(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,3,4,6,0,2,5,7")
    monkeypatch.setattr(gpus, "gpu_usage", lambda: {0: (60, 0), 1: (0, 0), 3: (0, 0), 4: (0, 0), 6: (0, 0)})
    cards = bench.launch_cards(bench.MODELS["qwen4"])
    assert cards == (1, 3, 4, 6)
    gpus.check_gpus_idle(require=True, cards=cards)
    with pytest.raises(RuntimeError, match="card 0"):
        gpus.check_gpus_idle(require=True)


def test_qwen4_mono_rejects_unsupported_batch_and_tp(monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--model", "qwen4", "--mode", "mono", "--batch-size", "2")
    with pytest.raises(RuntimeError, match="requires a TP4 server"):
        bench.check_server(arguments("qwen4"), {**info("qwen4"), "tp_size": 8})


@pytest.mark.parametrize("graph", [False, True])
def test_qwen4_mono_audit_counts_only_decode_and_checks_executions_and_graph_mode(graph):
    before = {"rank": 0, "decode_steps": 7, "graph_replays": 7 if graph else 0,
              "eager_steps": 0 if graph else 7, "kernel_executions": 581}
    after = dict(before, decode_steps=13, kernel_executions=1079)
    after["graph_replays" if graph else "eager_steps"] = 13
    waves = [{"batch_size": 1, "prompt_len": 16}, {"batch_size": 1, "prompt_len": 20}]
    result = bench.audit_mono("qwen4", [before], [after], waves, 16, 4, graph=graph)
    assert result["observed_ranks"] == [0] and result["mono_decode_steps"] == 6
    assert result["observed_rank_counts"][0]["kernel_executions"] == 498
    with pytest.raises(RuntimeError, match="timed Mono counts"):
        bench.audit_mono("qwen4", [before], [after], waves, 16, 4, graph=not graph)


@pytest.mark.parametrize("mode,enabled", [("native", "0"), ("mono", "1")])
def test_selected_model_launch_disables_other_models_plugins(
    monkeypatch, tmp_path, mode, enabled
):
    monkeypatch.setenv("SGLANG_AMD_GLM53_FLASH_0518", "1")
    args = parse(monkeypatch, "--model", "qwen", "--mode", mode)
    environment, _ = bench.server_environment(args, tmp_path)
    assert environment["SGLANG_AMD_GLM53_FLASH_0518"] == "0"
    assert environment["SGLANG_AMD_FLASH_NEXT_0518"] == enabled
    assert environment["QWEN_FLASH_NEXT_MODEL_PATH"] == args.model_path


def test_runtime_state_extraction_uses_model_registry_and_orders_ranks():
    value = {
        "internal_states": [
            {bench.MODELS["glm"].state_key: {"rank": 7}},
            {bench.MODELS["qwen"].state_key: {"tp_rank": 0}},
            {bench.MODELS["glm"].state_key: {"rank": 0}},
        ]
    }
    assert bench.runtime_states(value, "glm") == [{"rank": 0}, {"rank": 7}]
    assert bench.runtime_states(value, "qwen") == [{"tp_rank": 0}]


def test_glm_audit_counts_all_turns_and_rejects_extra_traffic():
    before = [{"rank": 0, "token_steps": 7}]
    waves = [{"batch_size": 1, "prompt_len": 16}, {"batch_size": 1, "prompt_len": 20}]
    result = bench.audit_mono(
        "glm", before, [{"rank": 0, "token_steps": 49}], waves, 16, 4
    )
    assert result["expected_token_steps"] == 42 and result[
        "observed_rank_token_steps"
    ] == [42]
    assert result["observed_ranks"] == [0] and not result["native_accuracy_accepted"]
    with pytest.raises(RuntimeError, match="concurrent traffic"):
        bench.audit_mono("glm", before, [{"rank": 0, "token_steps": 50}], waves, 16, 4)
    with pytest.raises(RuntimeError, match="observed runtime ranks changed"):
        bench.audit_mono("glm", before, [], waves, 16, 4)


def test_qwen_audit_preserves_shadow_check_enforcement():
    before = [
        {"tp_rank": 0, "completed_decode_steps": 3, "full_model_shadow_checks": []}
    ]
    after = [
        {
            **before[0],
            "completed_decode_steps": 5,
            "acceptance_status": "serving_shadow_passed",
        }
    ]
    result = bench.audit_mono("qwen", before, after, [], 16, 4)
    assert result == {
        "mono_decode_steps": 2,
        "acceptance_status": ["serving_shadow_passed"],
    }
    with pytest.raises(RuntimeError, match="shadow work True"):
        bench.audit_mono(
            "qwen", before, [{**after[0], "full_model_shadow_checks": [{}]}], [], 16, 4
        )


def test_report_names_model_and_mode_without_claiming_native_glm_prefill():
    mono = bench.render(arguments(), [])
    native = bench.render(arguments("glm", "native"), [])
    qwen = bench.render(arguments("qwen", "native"), [])
    assert "model=glm | mode=mono" in mono and "owned-cache" in mono
    assert "serial token prefill" in mono and "whole-model fused" in mono
    assert "model=glm | mode=native" in native and "owned-cache" not in native
    assert "Qwen3.8-Flash-Next TP8 BF16" in qwen and "model=qwen | mode=native" in qwen


def test_glm_operator_profile_requires_enabled_server_ranges(monkeypatch):
    args = parse(
        monkeypatch,
        "--model",
        "glm",
        "--mode",
        "mono",
        "--url",
        "http://example.invalid",
        "--profile",
    )
    with pytest.raises(RuntimeError, match="SGLANG_AMD_PROFILE_RANGES"):
        bench.check_server(args, info())
    enabled = info()
    enabled["internal_states"][0]["amd_profile_ranges"] = {
        "model": "glm",
        "operator_ranges": True,
    }
    bench.check_server(args, enabled)


def test_glm_owned_body_graph_is_identified_by_runtime_not_sglang_graph_backend(
    monkeypatch,
):
    args = parse(
        monkeypatch,
        "--model",
        "glm",
        "--mode",
        "mono",
        "--url",
        "http://example.invalid",
        "--graph",
    )
    graph_info = info()
    graph_info["internal_states"][0][bench.MODELS["glm"].state_key]["decode_graph"] = (
        True
    )
    bench.check_server(args, graph_info)
    with pytest.raises(RuntimeError, match="decode graph enabled"):
        bench.check_server(args, info())
