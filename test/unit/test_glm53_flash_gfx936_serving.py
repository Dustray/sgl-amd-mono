"""Owned-cache serving guards keep invalid requests out of stateful kernels."""

import json
import sys
from types import SimpleNamespace

import pytest

from sgl_amd_mono.glm53_flash.gfx936.contract import ContractError
from sgl_amd_mono.glm53_flash.gfx936.serving import (
    validate_request,
    validate_server_args,
    validate_token_batch,
)


def test_serial_prefill_chunks_decode_and_new_request_ownership():
    assert validate_token_batch([1, 2], [0, 1], 4, None, 0, 64, "extend")
    assert not validate_token_batch([3, 4], [2, 3], 4, 4, 2, 64, "extend")
    assert not validate_token_batch([5], [4], 4, 4, 4, 64, "decode")
    assert validate_token_batch([8], [0], 7, 4, 5, 64, "extend")


@pytest.mark.parametrize(
    "tokens,positions,slot,owner,current,mode",
    [
        ([1], [4], 4, 7, 4, "decode"),
        ([1], [3], 4, 4, 4, "decode"),
        ([1, 2], [2, 4], 4, 4, 2, "extend"),
        ([1], [64], 4, 4, 64, "decode"),
        ([154880], [0], 4, None, 0, "extend"),
        ([1], [0], 4, None, 0, "decode"),
        ([1, 2], [2, 3], 4, 4, 2, "decode"),
        ([1], [0], 4, None, 0, "verify"),
    ],
)
def test_invalid_batches_are_rejected_before_any_reset_or_cache_write(
    tokens, positions, slot, owner, current, mode
):
    with pytest.raises(ContractError):
        validate_token_batch(tokens, positions, slot, owner, current, 64, mode)


@pytest.mark.parametrize(
    "field",
    [
        "return_logprob",
        "return_hidden_states",
        "image_data",
        "input_embeds",
        "session_params",
    ],
)
def test_unsupported_client_requests_are_validation_errors(field):
    with pytest.raises(ValueError):
        validate_request(SimpleNamespace(**{field: True}))


def test_owned_cache_server_cannot_enable_concurrent_or_replayed_execution():
    values = dict(
        tp_size=8,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        max_running_requests=1,
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        attention_backend="amd_glm53_owned",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        context_length=4096,
    )
    validate_server_args(SimpleNamespace(**values))
    for field, bad in (
        ("max_running_requests", 2),
        ("disable_radix_cache", False),
        ("cuda_graph_backend_decode", "full"),
        ("disable_overlap_schedule", False),
    ):
        with pytest.raises(ContractError):
            validate_server_args(SimpleNamespace(**{**values, field: bad}))


def test_text_serving_disables_automatic_vision_processor_selection(monkeypatch):
    from sgl_amd_mono_0518 import glm53

    monkeypatch.setattr(glm53, "inspect_model", lambda *args: None)
    args = SimpleNamespace(
        model_path="fixture",
        tp_size=8,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        max_running_requests=1,
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        attention_backend="amd_glm53_owned",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        context_length=4096,
        enable_multimodal=None,
    )
    glm53.before_resolve(args)
    assert args.enable_multimodal is False

    # SGLang calls resolve_once repeatedly after publishing a read-only record.
    class ResolvedArgs(SimpleNamespace):
        def __setattr__(self, name, value):
            raise AssertionError(f"Resolved configuration was mutated: {name}")

    glm53.before_resolve(ResolvedArgs(**vars(args)))
    args.enable_multimodal = True
    with pytest.raises(ContractError, match="enable_multimodal"):
        glm53.before_resolve(args)


def test_status_reporting_coalesces_and_flushes_latest_without_blocking_submit():
    import threading
    from sgl_amd_mono.glm53_flash.gfx936.reporting import StatusReporter

    entered, release = threading.Event(), threading.Event()
    written = []

    def write(value):
        if not written:
            entered.set()
            assert release.wait(5)
        written.append(value["step"])

    reporter = StatusReporter(write, interval=10)
    reporter.submit({"step": 0})
    assert entered.wait(5)
    for step in range(1, 101):
        reporter.submit({"step": step})
    release.set()
    reporter.close()
    assert not reporter.thread.is_alive()
    assert written == [0, 100] and reporter.error is None


def test_status_reporting_retains_io_error_without_failing_model_submission():
    from sgl_amd_mono.glm53_flash.gfx936.reporting import StatusReporter

    def fail(value):
        raise OSError("snapshot volume unavailable")

    reporter = StatusReporter(fail, interval=0)
    reporter.submit({"step": 1})
    reporter.close()
    assert "snapshot volume unavailable" in reporter.error


def test_serving_reuses_staged_checkpoint_without_copy(monkeypatch, tmp_path):
    from tools import serve_glm53_flash_gfx936 as serve

    staged = tmp_path / "staged"
    staged.mkdir()
    observed = {}
    monkeypatch.setattr(serve, "inspect_model", lambda path: {"path": str(path)})
    monkeypatch.setattr(serve, "require_idle", lambda: {})
    monkeypatch.setattr(
        serve,
        "validate_staged_weights",
        lambda source, target: {"reused": True, "model_path": str(target)},
    )
    monkeypatch.setattr(
        serve,
        "stage_weights",
        lambda *args: pytest.fail("staged weights were copied again"),
    )

    def launch(args, model_path, staging):
        observed.update(path=model_path, staging=staging)
        return 0

    monkeypatch.setattr(serve, "launch", launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "serve_glm53_flash_gfx936.py",
            "--model-path",
            str(tmp_path / "original"),
            "--staged-model-path",
            str(staged),
            "--port",
            "0",
            "--output-dir",
            str(tmp_path / "report"),
        ],
    )
    assert serve.main() == 0
    assert observed["path"] == str(staged)
    assert observed["staging"]["reused"] is True


def test_staged_checkpoint_requires_matching_index_and_complete_shards(tmp_path):
    from tools.run_glm53_flash_gfx936 import validate_staged_weights

    source, staged = tmp_path / "source", tmp_path / "staged"
    source.mkdir()
    staged.mkdir()
    index = {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}
    for directory in (source, staged):
        (directory / "config.json").write_text("{}")
        (directory / "model.safetensors.index.json").write_text(json.dumps(index))
        (directory / "model-1.safetensors").write_bytes(b"one")
        (directory / "model-2.safetensors").write_bytes(b"two")
    assert validate_staged_weights(source, staged)["shards"] == 2
    (staged / "model-2.safetensors").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="missing or incomplete"):
        validate_staged_weights(source, staged)


def test_sampler_can_scale_logits_returned_from_inference_mode():
    import torch

    from sgl_amd_mono.glm53_flash.gfx936.serving import sampler_writable_logits

    with torch.inference_mode():
        logits = torch.tensor([[2.0, 4.0]])
        writable = sampler_writable_logits(logits)
    assert not writable.is_inference()
    writable.div_(torch.tensor([[2.0]]))
    assert writable.tolist() == [[1.0, 2.0]]
    assert logits.tolist() == [[2.0, 4.0]]


def test_serving_no_stage_loads_original_without_copy(monkeypatch, tmp_path):
    from tools import serve_glm53_flash_gfx936 as serve

    source = tmp_path / "original"
    source.mkdir()
    monkeypatch.setattr(serve, "inspect_model", lambda path: {"path": str(path)})
    monkeypatch.setattr(serve, "require_idle", lambda: {})
    monkeypatch.setattr(
        serve,
        "stage_weights",
        lambda *args: pytest.fail("weights were copied"),
    )
    observed = {}

    def launch(args, model_path, staging):
        observed.update(path=model_path, staging=staging)
        return 0

    monkeypatch.setattr(serve, "launch", launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "serve_glm53_flash_gfx936.py",
            "--model-path",
            str(source),
            "--no-stage",
            "--port",
            "0",
            "--output-dir",
            str(tmp_path / "report"),
        ],
    )
    assert serve.main() == 0
    assert observed["path"] == str(source)
    assert observed["staging"]["direct"] is True
