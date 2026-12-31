"""Check the API launcher's routing and shared-GPU preflight without GPUs."""

import os
import json
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "launch_api.sh"


def dry_run(*args):
    return subprocess.run(
        ["bash", str(SCRIPT), *args, "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )


def argv(result):
    assert result.returncode == 0, result.stderr
    return [line[3:-1] for line in result.stdout.splitlines() if line.startswith("  <")]


def value(arguments, flag):
    return arguments[arguments.index(flag) + 1]


@pytest.mark.parametrize("mode", ["native", "mono"])
@pytest.mark.parametrize("mtp", ["on", "off"])
@pytest.mark.parametrize("graph", ["on", "off"])
def test_qwen_matrix_selects_real_decode_path(mode, mtp, graph):
    result = dry_run("--model", "qwen", "--mode", mode, "--mtp", mtp, "--graph", graph)
    arguments = argv(result)
    assert value(arguments, "--served-model-name") == "Qwen3.8-Flash-Next"
    assert ("--speculative-algorithm" in arguments) == (mtp == "on")
    assert value(arguments, "--cuda-graph-backend-decode") == (
        "full" if graph == "on" else "disabled"
    )
    assert value(arguments, "--max-running-requests") == (
        "2" if mode == "mono" else "3"
    )
    assert ("--disable-radix-cache" in arguments) == (mode == "mono")
    if graph == "on":
        assert value(arguments, "--cuda-graph-max-bs-decode") == (
            "2" if mode == "mono" else "3"
        )
        assert arguments[arguments.index("--cuda-graph-bs-decode") + 1 :][:2] == [
            "1",
            "2",
        ]
    else:
        assert "--cuda-graph-bs-decode" not in arguments
    env = result.stdout.splitlines()[1]
    assert f"SGLANG_AMD_FLASH_NEXT_0518={int(mode == 'mono')}" in env
    assert f"SGLANG_AMD_FLASH_SPEC_VERIFY={int(mode == 'mono' and mtp == 'on')}" in env
    assert (
        f"SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH={int(mode == 'mono' and mtp == 'on' and graph == 'on')}"
        in env
    )


@pytest.mark.parametrize("graph", ["on", "off"])
def test_glm_mono_uses_owned_graph_only_when_requested(graph):
    result = dry_run(
        "--model",
        "glm",
        "--mode",
        "mono",
        "--mtp",
        "off",
        "--graph",
        graph,
        "--staged-model-path",
        "/tmp/staged-glm",
    )
    arguments = argv(result)
    assert arguments[2].endswith("tools/serve_glm53_flash_gfx936.py")
    assert ("--body-graph" in arguments) == (graph == "on")
    assert value(arguments, "--staged-model-path") == "/tmp/staged-glm"
    assert value(arguments, "--context-length") == "1048576"
    assert "--console-log" in arguments
    assert "--speculative-algorithm" not in arguments


def test_default_enables_qwen_mtp_and_graph():
    arguments = argv(dry_run("--model", "qwen"))
    assert value(arguments, "--speculative-algorithm") == "EAGLE"
    assert value(arguments, "--cuda-graph-backend-decode") == "full"
    assert value(arguments, "--port") == "30160"


def test_default_selects_deepseek_mono_with_graph_and_mtp(monkeypatch):
    switches = ("ROUTED_EXPERT_TP8", "PEER_K1", "ENGRAM_WKV_TP8", "GREEDY_HEAD", "K3")
    for switch in switches:
        monkeypatch.delenv(f"SGLANG_AMD_DSV41_{switch}", raising=False)
    result = dry_run("--no-weight-cache", "--dist-port", "28126")
    arguments = argv(result)
    assert "model=deepseek mode=mono mtp=on graph=on" in result.stdout
    assert value(arguments, "--port") == "30353"
    assert value(arguments, "--speculative-algorithm") == "DSPARK"
    assert "SGLANG_AMD_DSV41_FULL_K2=1 SGLANG_AMD_DSV41_GRAPH=1" in result.stdout
    for switch in switches:
        assert f"SGLANG_AMD_DSV41_{switch}=1" in result.stdout
    assert "HIP_GRAPH_ACCUMULATE_DISPATCH=0" in result.stdout


def test_deepseek_mono_decode_overrides_and_k3_dependencies(monkeypatch):
    args = ("--no-weight-cache", "--dist-port", "28126")
    monkeypatch.setenv("SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8", "1")
    monkeypatch.setenv("SGLANG_AMD_DSV41_ENGRAM_WKV_TP8", "0")
    monkeypatch.setenv("SGLANG_AMD_DSV41_GREEDY_HEAD", "1")
    monkeypatch.setenv("SGLANG_AMD_DSV41_K3", "0")
    result = dry_run(*args)
    assert "SGLANG_AMD_DSV41_ENGRAM_WKV_TP8=0" in result.stdout
    assert "SGLANG_AMD_DSV41_GREEDY_HEAD=1 SGLANG_AMD_DSV41_K3=0" in result.stdout
    monkeypatch.setenv("SGLANG_AMD_DSV41_K3", "1")
    assert "SGLANG_AMD_DSV41_K3=0" in dry_run(*args, "--no-mtp").stdout
    monkeypatch.setenv("SGLANG_AMD_DSV41_GREEDY_HEAD", "0")
    assert "SGLANG_AMD_DSV41_GREEDY_HEAD=0 SGLANG_AMD_DSV41_K3=0" in dry_run(*args).stdout


def test_deepseek_mono_honors_expert_and_peer_overrides(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8", "0")
    for switch in ("PEER_K1", "ENGRAM_WKV_TP8", "GREEDY_HEAD", "K3"):
        monkeypatch.delenv(f"SGLANG_AMD_DSV41_{switch}", raising=False)
    result = dry_run("--no-weight-cache", "--dist-port", "28126")
    assert "SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=0 SGLANG_AMD_DSV41_PEER_K1=0" in result.stdout
    assert "SGLANG_AMD_DSV41_ENGRAM_WKV_TP8=0 SGLANG_AMD_DSV41_GREEDY_HEAD=0 SGLANG_AMD_DSV41_K3=0" in result.stdout
    monkeypatch.setenv("SGLANG_AMD_DSV41_PEER_K1", "1")
    result = dry_run("--no-weight-cache", "--dist-port", "28126")
    assert "SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=0 SGLANG_AMD_DSV41_PEER_K1=1" in result.stdout


@pytest.mark.parametrize("mode", ["native", "mono"])
def test_qwen4_defaults_to_flash_next_port_and_single_row_graph(monkeypatch, mode):
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    result = dry_run("--model", "qwen4", "--mode", mode)
    arguments = argv(result)
    assert arguments[1].endswith("launch_qwen4_native.sh")
    assert value(arguments, "--port") == "30160"
    assert value(arguments, "--context-length") == "4096"
    assert value(arguments, "--cuda-graph-backend-decode") == "full"
    assert value(arguments, "--cuda-graph-bs-decode") == "1"
    assert "--disable-cuda-graph-padding" in arguments
    assert f"model=qwen4 mode={mode} mtp=off graph=on" in result.stdout
    assert f"SGLANG_AMD_QWEN4_MONO={int(mode == 'mono')} HIP_VISIBLE_DEVICES=0,1,2,3" in result.stdout


def test_qwen4_rejects_explicit_mtp_on():
    result = dry_run("--model", "qwen4", "--mtp", "on")
    assert result.returncode == 2 and "Qwen4 TP4 launch supports --mtp off" in result.stderr


@pytest.mark.parametrize("port", [None, "30199"])
def test_qwen4_passes_overrides_to_server_and_checks_only_selected_cards(tmp_path, port):
    smi = tmp_path / "hy-smi"
    rows = ["0 0 0 0 0 90% 90%", *(f"{card} 0 0 0 0 0% 0%" for card in (1, 3, 4, 6))]
    smi.write_text("#!/bin/sh\n" + "\n".join(f"echo '{row}'" for row in rows) + "\n")
    smi.chmod(0o755)
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-" ]; then exec /usr/bin/python3 "$@"; fi\n'
        'printf "mono=%s cards=%s\\n" "$SGLANG_AMD_QWEN4_MONO" "$HIP_VISIBLE_DEVICES"\n'
        'printf "%s\\n" "$@"\n'
    )
    python.chmod(0o755)
    port_args = [] if port is None else ["--port", port]
    result = subprocess.run(
        ["bash", str(SCRIPT), "--model", "qwen4", "--mode", "mono", "--graph", "off",
         "--model-path", str(tmp_path), *port_args, "--python", str(python),
         "--", "--skip-server-warmup"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "HIP_VISIBLE_DEVICES": "1,3,4,6,0,2,5,7"},
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    env, *arguments = result.stdout.splitlines()
    assert env == "mono=1 cards=1,3,4,6"
    assert value(arguments, "--tp-size") == "4"
    assert value(arguments, "--model-path") == str(tmp_path)
    assert value(arguments, "--tokenizer-path") == str(tmp_path / "tokenizer-compat")
    assert value(arguments, "--cuda-graph-backend-decode") == "disabled"
    assert [arg for flag, arg in zip(arguments, arguments[1:]) if flag == "--port"][-1] == (port or "30160")
    assert arguments[-1] == "--skip-server-warmup"


def test_unsupported_glm_modes_fail_before_launch():
    native = dry_run("--model", "glm", "--mode", "native")
    assert native.returncode == 2 and "no GLM5Next native model" in native.stderr
    mono_mtp = dry_run("--model", "glm", "--mode", "mono")
    assert mono_mtp.returncode == 2 and "pass --mtp off" in mono_mtp.stderr


def test_deepseek_unsets_hip_visible_devices_for_worker_reindexing(tmp_path, monkeypatch):
    monkeypatch.delenv("SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8", raising=False)
    monkeypatch.delenv("SGLANG_AMD_DSV41_PEER_K1", raising=False)
    smi = tmp_path / "hy-smi"
    rows = [f"{card} 0 0 0 0 0% 0%" for card in range(8)]
    smi.write_text("#!/bin/sh\n" + "\n".join(f"echo '{row}'" for row in rows) + "\n")
    smi.chmod(0o755)
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-" ]; then exec /usr/bin/python3 "$@"; fi\n'
        'printf "HIP_VISIBLE_DEVICES=%s\\n" "${HIP_VISIBLE_DEVICES-unset}"\n'
        'printf "routed=%s peer=%s\\n" "$SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8" "$SGLANG_AMD_DSV41_PEER_K1"\n'
        'printf "%s\\n" "$@"\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(SCRIPT), "--model", "deepseek", "--mode", "mono",
         "--no-weight-cache", "--dist-port", "28128", "--python", str(python)],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
             "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"},
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "HIP_VISIBLE_DEVICES=unset"
    assert lines[1] == "routed=1 peer=1"
    assert value(lines[1:], "--dist-init-addr") == "127.0.0.1:28128"


def test_qwen_extra_server_args_follow_managed_args():
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--mode",
            "mono",
            "--port",
            "30199",
            "--dry-run",
            "--",
            "--watchdog-timeout",
            "900",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    arguments = argv(result)
    assert value(arguments, "--port") == "30199"
    assert arguments[-2:] == ["--watchdog-timeout", "900"]


def test_busy_gpu_fails_before_starting_sglang(tmp_path):
    smi = tmp_path / "hy-smi"
    smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' '0 0 0 0 0 10% 0%' '1 0 0 0 0 0% 0%' "
        "'2 0 0 0 0 0% 0%' '3 0 0 0 0 0% 0%' "
        "'4 0 0 0 0 0% 0%' '5 0 0 0 0 0% 0%' "
        "'6 0 0 0 0 0% 0%' '7 0 0 0 0 0% 0%'\n"
    )
    smi.chmod(0o755)
    result = subprocess.run(
        ["bash", str(SCRIPT), "--model", "qwen", "--mode", "mono"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 2
    assert "card 0: VRAM 10%, compute 0%" in result.stderr
    assert "Wait for those jobs to finish" in result.stderr
    assert "Traceback" not in result.stderr


def test_allow_busy_gpus_starts_qwen_with_tp_balance_check_disabled(tmp_path):
    smi = tmp_path / "hy-smi"
    smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' '0 0 0 0 0 10% 0%' '1 0 0 0 0 0% 0%' "
        "'2 0 0 0 0 0% 0%' '3 0 0 0 0 0% 0%' "
        "'4 0 0 0 0 0% 0%' '5 0 0 0 0 0% 0%' "
        "'6 0 0 0 0 0% 0%' '7 0 0 0 0 0% 0%'\n"
    )
    smi.chmod(0o755)
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-" ]; then exec /usr/bin/python3 "$@"; fi\n'
        'printf "server_stub tp_check=%s\\n" "$SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--model",
            "qwen",
            "--mode",
            "mono",
            "--allow-busy-gpus",
            "--python",
            str(python),
        ],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "forcing TP8 launch with occupied GPUs: card 0: VRAM 10%" in result.stderr
    assert "server_stub tp_check=0" in result.stdout


def test_allow_busy_gpus_rejects_glm_until_its_launcher_supports_it():
    result = dry_run("--model", "glm", "--mtp", "off", "--allow-busy-gpus")
    assert result.returncode == 2
    assert "only supported for Qwen" in result.stderr


def test_glm_reuses_configured_staging_and_no_stage_bypasses_it(tmp_path):
    environment = {**os.environ, "GLM53_STAGED_MODEL_PATH": str(tmp_path / "staged")}
    common = ["bash", str(SCRIPT), "--model", "glm", "--mode", "mono", "--mtp", "off", "--dry-run"]
    staged = subprocess.run(common, env=environment, capture_output=True, text=True, check=False)
    assert value(argv(staged), "--staged-model-path") == str(tmp_path / "staged")

    direct = subprocess.run(
        [*common, "--no-stage"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    arguments = argv(direct)
    assert "--no-stage" in arguments
    assert "--staged-model-path" not in arguments


def test_glm_custom_model_does_not_reuse_default_staging():
    result = dry_run(
        "--model",
        "glm",
        "--mode",
        "mono",
        "--mtp",
        "off",
        "--model-path",
        "/tmp/another-glm-checkpoint",
    )
    assert "--staged-model-path" not in argv(result)


def test_qwen_build_routes_both_target_and_draft_to_shm(tmp_path):
    result = dry_run(
        "--model", "qwen", "--mode", "mono", "--mtp", "on",
        "--build-qwen-cache", "--qwen-cache-root", str(tmp_path),
    )
    arguments = argv(result)
    assert value(arguments, "--load-format") == "presharded"
    config = json.loads(value(arguments, "--model-loader-extra-config"))
    assert config["presharded_path"] == str(tmp_path / "target")
    assert config["draft_presharded_path"] == str(tmp_path / "draft")
    assert "qwen_weight_source=presharded" in result.stdout


def test_qwen_cache_marker_requires_complete_files_and_same_source(tmp_path):
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools"))
    from qwen_tp8_cache import cache_ready, finalize

    model = tmp_path / "source"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen4_exp"}')
    (model / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    cache = tmp_path / "cache"
    for kind in ("target", "draft"):
        directory = cache / kind / "TP-8-sig-test"
        directory.mkdir(parents=True)
        (directory / "READY").write_text('{"world_size":8}')
        (directory / "model-00000-common.safetensor").write_bytes(b"test-data")
        (directory / "checksum.json").write_text(json.dumps({
            "world_size": 8, "shard_config": {"tp": 8},
            "rank_to_reads": {str(rank): ([{"name": "visual.test"}] if kind == "target" else []) for rank in range(8)},
            "files": [{"filename": "model-00000-common.safetensor"}],
        }))
    finalize(model, cache, require_draft=True)
    assert cache_ready(model, cache, require_draft=True)
    assert not cache_ready(model, cache, require_draft=True, text_only=True)
    (cache / "draft" / "TP-8-sig-test" / "model-00000-common.safetensor").unlink()
    assert not cache_ready(model, cache, require_draft=True)
    (cache / "draft" / "TP-8-sig-test" / "model-00000-common.safetensor").write_bytes(b"test-data")
    (model / "config.json").write_text('{"model_type":"different"}')
    assert not cache_ready(model, cache, require_draft=True)


def test_qwen_text_cache_reuses_full_files_without_copying(tmp_path):
    import hashlib
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools"))
    from derive_qwen_tp8_text_cache import derive

    full_dir = tmp_path / "full"
    full_dir.mkdir()
    (full_dir / "READY").write_text('{"world_size":8}')
    (full_dir / "model-0.safetensor").write_bytes(b"one shared tensor file")
    config = {"tp": 8, "structural_signature": "full"}
    text_config = {**config, "structural_signature": "text"}
    reads = {
        str(rank): [
            {"name": "model.weight", "stored_key": "same-hash", "is_extra": False,
             "filename": "model-0.safetensor"},
            {"name": "visual.weight", "stored_key": "vision-hash", "is_extra": False,
             "filename": "model-0.safetensor"},
        ] for rank in range(8)
    }
    full_plan = {"version": 1, "world_size": 8, "shard_config": config,
                 "rank_to_reads": reads, "files": [{"filename": "model-0.safetensor"}]}
    (full_dir / "checksum.json").write_text(json.dumps(full_plan))
    text_plan = {**full_plan, "shard_config": text_config,
                 "rank_to_reads": {rank: [entries[0]] for rank, entries in reads.items()},
                 "rank_checksums": {str(rank): "verified-text-plan" for rank in range(8)}}
    plan_path = tmp_path / "text-plan.json"
    plan_path.write_text(json.dumps(text_plan))
    signature = hashlib.sha1(json.dumps(text_config, sort_keys=True).encode()).hexdigest()[:16]
    destination = tmp_path / f"TP-8-sig-{signature}"
    summary = derive(full_dir, plan_path, destination)
    assert summary["files"] == 1 and summary["visual_tensors_excluded"] == 8
    assert (destination / "model-0.safetensor").stat().st_ino == (full_dir / "model-0.safetensor").stat().st_ino
    derived = json.loads((destination / "checksum.json").read_text())
    assert derived["rank_checksums"] == text_plan["rank_checksums"]
    assert all(len(entries) == 1 and entries[0]["name"] == "model.weight"
               for entries in derived["rank_to_reads"].values())
    text_plan["rank_to_reads"]["0"][0] = {**text_plan["rank_to_reads"]["0"][0], "stored_key": "changed"}
    plan_path.write_text(json.dumps(text_plan))
    with pytest.raises(ValueError, match="tensor content differs"):
        derive(full_dir, plan_path, tmp_path / "another" / destination.name)


@pytest.mark.parametrize("mtp", ["on", "off"])
@pytest.mark.parametrize("graph", ["on", "off"])
def test_deepseek_mono_uses_dsv41_recipe(mtp, graph):
    result = dry_run(
        "--model", "deepseek", "--mode", "mono", "--mtp", mtp, "--graph", graph,
        "--no-weight-cache", "--dist-port", "28123",
    )
    arguments = argv(result)
    assert value(arguments, "--model-path") == (
        "/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8"
    )
    assert value(arguments, "--port") == "30353"
    assert value(arguments, "--dist-init-addr") == "127.0.0.1:28123"
    assert value(arguments, "--tp-size") == "8"
    assert value(arguments, "--ep-size") == "8"
    assert value(arguments, "--dp-size") == "8"
    assert "--enable-dp-attention" in arguments
    assert "--enable-dp-lm-head" in arguments
    assert value(arguments, "--moe-runner-backend") == "deep_gemm"
    assert value(arguments, "--moe-a2a-backend") == "deepep"
    assert value(arguments, "--deepep-mode") == "auto"
    assert value(arguments, "--json-model-override-args") == '{"vision_n_layers":0}'
    assert "--disable-radix-cache" in arguments
    assert "--disable-cuda-graph" in arguments
    assert value(arguments, "--cuda-graph-backend-prefill") == "disabled"
    assert value(arguments, "--mem-fraction-static") == "0.96"
    assert value(arguments, "--context-length") == "262144"
    assert value(arguments, "--max-total-tokens") == "262656"
    assert value(arguments, "--chunked-prefill-size") == "8192"
    assert value(arguments, "--max-running-requests") == "8"
    assert value(arguments, "--dist-timeout") == "900"
    assert value(arguments, "--watchdog-timeout") == "900"
    assert value(arguments, "--random-seed") == "42"
    assert "--enable-cache-report" in arguments
    assert value(arguments, "--stream-interval") == "1"
    assert value(arguments, "--reasoning-parser") == "deepseek-v41"
    assert value(arguments, "--tool-call-parser") == "deepseekv41"
    assert "--skip-server-warmup" in arguments
    assert ("--speculative-algorithm" in arguments) == (mtp == "on")
    if mtp == "on":
        assert value(arguments, "--speculative-algorithm") == "DSPARK"
        assert value(arguments, "--speculative-dspark-block-size") == "5"
        assert value(arguments, "--speculative-moe-a2a-backend") == "deepep"
        assert value(arguments, "--speculative-moe-runner-backend") == "deep_gemm"
    assert f"model=deepseek mode=mono mtp={mtp} graph={graph}" in result.stdout
    assert "SGLANG_AMD_DSV41_FULL_K2=1" in result.stdout
    assert f"SGLANG_AMD_DSV41_GRAPH={int(graph == 'on')}" in result.stdout
    assert "SGLANG_AMD_DSV41_RANK_CACHE=\n" in result.stdout
    if graph == "on":
        assert "HIP_GRAPH_ACCUMULATE_DISPATCH=0" in result.stdout
    else:
        assert "HIP_GRAPH_ACCUMULATE_DISPATCH" not in result.stdout


def test_deepseek_prefix_cache_is_opt_in():
    args = argv(dry_run("--enable-radix-cache", "--no-weight-cache", "--dist-port", "28123"))
    assert "--disable-radix-cache" not in args
    assert value(args, "--load-balance-method") == "total_requests"
    other = dry_run("--model", "qwen", "--enable-radix-cache")
    assert other.returncode and "--enable-radix-cache is only valid for DeepSeek" in other.stderr


def test_deepseek_native_requires_graph_off():
    rejected = dry_run("--model", "deepseek", "--mode", "native")
    assert rejected.returncode == 2 and "pass --graph off" in rejected.stderr
    result = dry_run(
        "--model", "deepseek", "--mode", "native", "--graph", "off", "--no-weight-cache",
        "--mtp", "off",
    )
    arguments = argv(result)
    assert "--speculative-algorithm" not in arguments
    assert value(arguments, "--port") == "30353"
    assert "SGLANG_AMD_DSV41_FULL_K2=0 SGLANG_AMD_DSV41_GRAPH=0" in result.stdout
    assert "SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=" not in result.stdout
    assert "SGLANG_AMD_DSV41_K3=" not in result.stdout
    assert "HIP_GRAPH_ACCUMULATE_DISPATCH" not in result.stdout


def test_deepseek_context_sets_max_total_tokens_and_option_guards():
    small = argv(dry_run(
        "--model", "deepseek", "--mode", "mono", "--no-weight-cache",
        "--context-length", "512", "--dist-port", "28124",
    ))
    assert value(small, "--max-total-tokens") == "2048"
    invalid = dry_run(
        "--model", "deepseek", "--mode", "mono", "--no-weight-cache",
        "--context-length", "1048577", "--dist-port", "28124",
    )
    assert invalid.returncode == 2 and "1..1048576" in invalid.stderr
    bad = dry_run(
        "--model", "deepseek", "--mode", "mono",
        "--weight-cache", "/tmp/does-not-exist-dsv41-cache",
    )
    assert bad.returncode == 2 and "rank cache is missing or invalid" in bad.stderr
    assert "Traceback" not in bad.stderr
    native_cache = dry_run(
        "--model", "deepseek", "--mode", "native", "--graph", "off",
        "--weight-cache", "/tmp/does-not-exist-dsv41-cache",
    )
    assert native_cache.returncode == 2 and "requires --mode mono" in native_cache.stderr
    other = dry_run("--model", "qwen", "--weight-cache", "/tmp/does-not-exist-dsv41-cache")
    assert other.returncode == 2 and "only valid for DeepSeek" in other.stderr
    both = dry_run(
        "--model", "deepseek", "--mode", "mono", "--weight-cache", "/tmp/x",
        "--no-weight-cache",
    )
    assert both.returncode == 2 and "mutually exclusive" in both.stderr
    no_dist = dry_run("--model", "qwen", "--dist-port", "28123")
    assert no_dist.returncode == 2 and "only valid for DeepSeek" in no_dist.stderr
    chunked = argv(dry_run(
        "--model", "deepseek", "--mode", "mono", "--no-weight-cache",
        "--chunked-prefill-size", "16384", "--dist-port", "28124",
    ))
    assert value(chunked, "--chunked-prefill-size") == "16384"
    bad_chunked = dry_run(
        "--model", "deepseek", "--mode", "mono", "--no-weight-cache",
        "--chunked-prefill-size", "0", "--dist-port", "28124",
    )
    assert bad_chunked.returncode == 2 and "must be positive" in bad_chunked.stderr
    other_chunked = dry_run("--model", "qwen", "--chunked-prefill-size", "4096")
    assert other_chunked.returncode == 2 and "only valid for DeepSeek" in other_chunked.stderr


def test_deepseek_uses_verified_rank_cache(tmp_path, monkeypatch):
    import sys

    import torch
    from safetensors.torch import save_file

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from tools import deepseek_v41_cache as cache

    model = tmp_path / "model"
    model.mkdir()
    config = {"model_type": "deepseek_v41_text", "n_routed_experts": 384,
              "dspark_n_routed_experts": 128, "num_hidden_layers": 40}
    (model / "config.json").write_text(json.dumps({"text_config": config}))
    values = {"embed.weight": torch.tensor([1]), "mtp.0.norm.weight": torch.tensor([2])}
    for prefix, count in (("layers", 384), ("mtp", 128)):
        for expert in range(count):
            values[f"{prefix}.0.ffn.experts.{expert}.w1.weight_packed"] = torch.tensor([expert])
    name = "model.safetensors"
    save_file(values, model / name)
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(values, name)})
    )
    cache_root = tmp_path / "rank-cache"
    cache.build(model, cache_root, 1, tp8=False)
    monkeypatch.setenv("SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8", "0")
    result = dry_run(
        "--model", "deepseek", "--mode", "mono", "--model-path", str(model),
        "--weight-cache", str(cache_root), "--dist-port", "28125",
    )
    arguments = argv(result)
    assert value(arguments, "--model-path") == str(model)
    assert f"SGLANG_AMD_DSV41_RANK_CACHE={cache_root.resolve()}" in result.stdout
    assert "SGLANG_AMD_DSV41_FULL_K2=1" in result.stdout
    monkeypatch.setenv("SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8", "1")
    mismatch = dry_run("--model", "deepseek", "--mode", "mono", "--model-path", str(model),
                       "--weight-cache", str(cache_root), "--dist-port", "28125")
    assert mismatch.returncode == 2 and "cache layout" in mismatch.stderr
