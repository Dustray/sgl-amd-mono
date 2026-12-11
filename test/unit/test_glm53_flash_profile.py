"""Profile coverage and GPU attribution must remain meaningful with async launches."""

import copy
import csv
import gzip
import json

import pytest

from sgl_amd_mono.common.operator_profile import operator_events, write_gpu_operators
from sgl_amd_mono.common.profile_trace import merge_profiles, read_trace


def fixture_events(layers=45):
    events = []

    def span(name, ts, dur, category="user_annotation", **args):
        return {
            "ph": "X",
            "cat": category,
            "name": name,
            "pid": 7,
            "tid": 11,
            "ts": ts,
            "dur": dur,
            "args": args,
        }

    for step, phase in enumerate(("EXTEND", "DECODE")):
        start = step * 10000
        events += [
            span(f"inference/{phase}/step={step + 1}/batch=1", start, 9000),
            span(f"glm/token/position={step}", start + 1, 8900),
        ]
        for layer in range(layers):
            ts = start + 10 + layer * 100
            correlation = step * 100 + layer
            events += [
                span(f"glm/layer.{layer:02d}", ts, 90),
                span("glm/attn/kda", ts + 1, 80),
                span("glm/op/kda_step", ts + 2, 60),
                span(
                    "hipLaunchKernel",
                    ts + 3,
                    1,
                    "cuda_runtime",
                    correlation=correlation,
                ),
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": "kda_kernel",
                    "pid": 0,
                    "tid": 2,
                    # Deliberately runs AFTER the CPU scope: attribution must use launch time.
                    "ts": ts + 5000,
                    "dur": 5,
                    "args": {"correlation": correlation},
                },
            ]
    return events


def test_operator_gpu_time_uses_launch_correlation_not_cpu_scope_or_gpu_timestamp(
    tmp_path,
):
    events, summary = operator_events(fixture_events(), expected_token_steps=2)
    spans = [event for event in events if event.get("cat") == "gpu_operator"]
    assert len(spans) == 90 and sum(event["dur"] for event in spans) == 450
    assert summary["attributed_gpu_kernels"] == 90
    assert {event["args"]["phase"] for event in spans} == {"EXTEND", "DECODE"}
    assert {event["args"]["position"] for event in spans} == {0, 1}
    assert spans[0]["name"] == "glm/layer.00/attn/kda/op/kda_step"
    path = tmp_path / "gpu.csv"
    write_gpu_operators(path, [(0, events)])
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 90 and float(rows[0]["gpu_total_us"]) == 5


@pytest.mark.parametrize(
    "failure",
    ("missing_layer", "duplicate_token", "wrong_steps", "missing_correlation"),
)
def test_incomplete_or_cpu_only_glm_trace_is_rejected(failure):
    events = fixture_events()
    expected = 2
    if failure == "missing_layer":
        events = [event for event in events if event["name"] != "glm/layer.44"]
    elif failure == "duplicate_token":
        events += [
            copy.deepcopy(
                next(
                    event for event in events if event["name"] == "glm/token/position=0"
                )
            )
        ]
        expected = 3
    elif failure == "wrong_steps":
        expected = 3
    else:
        for event in events:
            event.get("args", {}).pop("correlation", None)
    with pytest.raises(ValueError):
        operator_events(events, expected)


def test_merge_exports_eight_separate_operator_tracks_and_complete_gpu_csv(tmp_path):
    paths = []
    for rank in range(8):
        path = tmp_path / f"full-TP-{rank}.trace.json.gz"
        with gzip.open(path, "wt") as output:
            json.dump(
                {"baseTimeNanoseconds": 1000000000, "traceEvents": fixture_events()},
                output,
            )
        paths.append(path)
    summary = merge_profiles(
        paths,
        tmp_path / "inference.json.gz",
        expected_ranks=8,
        expected_decode_steps=1,
        expected_decode_token_rows=1,
        operator_model="glm",
        expected_token_steps=2,
    )
    events = read_trace(tmp_path / "inference.json.gz")["traceEvents"]
    spans = [event for event in events if event.get("cat") == "gpu_operator"]
    assert len(spans) == 720 and len({event["pid"] for event in spans}) == 8
    assert all(rank["gpu_operators"]["token_steps"] == 2 for rank in summary["ranks"])
    assert len(list(csv.DictReader((tmp_path / "gpu_operators.csv").open()))) == 720
    with pytest.raises(ValueError, match="Qwen-specific"):
        merge_profiles(
            paths, tmp_path / "wrong.json.gz", operator_model="glm", mono_only=True
        )


def test_rccl_worker_launch_uses_external_cpu_operator_for_scope():
    events = fixture_events()
    launch = next(event for event in events if event["name"] == "hipLaunchKernel")
    kernel = next(event for event in events if event["cat"] == "kernel")
    events.append(
        {
            **launch,
            "cat": "cpu_op",
            "name": "c10d::allreduce_",
            "args": {"External id": 9001},
        }
    )
    launch["tid"] = 99  # RCCL background thread has no model/operator ranges.
    kernel["args"]["External id"] = 9001
    spans, _ = operator_events(events, 2)
    assert any(
        event.get("cat") == "gpu_operator"
        and event["args"]["correlation"] == 0
        and event["args"]["layer"] == 0
        and event["args"]["phase"] == "EXTEND"
        for event in spans
    )


def test_saved_glm_remerge_preserves_operator_tracks_and_capture_boundary(
    tmp_path, monkeypatch
):
    import sys
    from tools.summarize_serving_profile import main

    ranks = tmp_path / "ranks"
    ranks.mkdir()
    (tmp_path / "host").mkdir()
    (tmp_path / "host/client.json").write_text("[]")
    (tmp_path / "capture.json").write_text(
        json.dumps(
            {
                "inputs": [{"input_ids": [1000]}],
                "output_tokens": 2,
                "server_info_before": {
                    "internal_states": [{"amd_glm53_flash_gfx936": {}}]
                },
            }
        )
    )
    window = {"start_us": 0, "end_us": 20000}
    (tmp_path / "summary.json").write_text(json.dumps({"capture_window": window}))
    for rank in range(8):
        with gzip.open(ranks / f"full-TP-{rank}.trace.json.gz", "wt") as output:
            json.dump(
                {"baseTimeNanoseconds": 1000000000, "traceEvents": fixture_events()},
                output,
            )
    monkeypatch.setattr(sys, "argv", ["summarize", "--run-dir", str(tmp_path)])
    main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["model"] == "glm" and summary["capture_window"] == window
    assert len(list(csv.DictReader((tmp_path / "gpu_operators.csv").open()))) == 720
    before = (tmp_path / "summary.json").read_bytes()
    monkeypatch.setattr(
        sys, "argv", ["summarize", "--run-dir", str(tmp_path), "--mono-only"]
    )
    with pytest.raises(SystemExit):
        main()
    assert (tmp_path / "summary.json").read_bytes() == before


def test_per_token_layer_coverage_cannot_be_hidden_by_matching_total_counts():
    events = fixture_events()
    scopes = [event for event in events if event["name"] == "glm/layer.44"]
    # Keep aggregate layer counts unchanged, but move the decode layer into prefill.
    scopes[1]["ts"] = scopes[0]["ts"]
    with pytest.raises(ValueError, match="every layer exactly once"):
        operator_events(events, 2)


def test_glm_ranges_activate_only_during_capture_without_changing_outputs():
    import types
    import torch
    from sgl_amd_mono.glm53_flash.gfx936.profiling import install_model_ranges

    methods = (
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
    )
    program = types.SimpleNamespace(**{name: (lambda x: x * 2) for name in methods})

    class Core:
        position = 0

        def step(self, x):
            self.position += 1
            return self.program.linear(x)

        def reset(self):
            self.position = 0

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = Core()
            self.core.program = program

        def forward(self, x, positions, forward_batch):
            return self.core.step(x)

    runner = types.SimpleNamespace(model=Model(), ps=types.SimpleNamespace(tp_rank=0))
    install_model_ranges(runner)
    batch = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(name="DECODE"), batch_size=1
    )
    x = torch.tensor([3.0])
    assert torch.equal(runner.model(x, None, batch), torch.tensor([6.0]))
    assert not program.profile_capture_active
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as capture:
        assert torch.equal(runner.model(x, None, batch), torch.tensor([6.0]))
    names = {event.key for event in capture.key_averages()}
    assert "glm/op/linear" in names and any(
        name.startswith("inference/DECODE/") for name in names
    )
    runner.model(x, None, batch)
    assert not program.profile_capture_active


def graph_fixture():
    events = []
    variants = {
        "1": [
            {
                "kernel": f"layer{layer}_kernel",
                "operator": f"glm/body/layer.{layer:02d}/op",
                "layer": layer,
            }
            for layer in range(45)
        ]
    }
    for position, phase in enumerate(("EXTEND", "DECODE")):
        start = position * 10000
        for name, ts, dur in (
            (f"inference/{phase}/step={position}/batch=1", start, 9000),
            (f"glm/token/position={position}", start + 10, 8800),
            ("glm/graph/replay/logits=1", start + 20, 2),
        ):
            events.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": name,
                    "pid": 1,
                    "tid": 2,
                    "ts": ts,
                    "dur": dur,
                }
            )
        for layer in range(45):
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": f"layer{layer}_kernel",
                    "pid": 0,
                    "tid": 7,
                    "ts": start + 100 + layer * 100,
                    "dur": 5,
                }
            )
    return events, {"variants": variants}


def test_graph_profile_attributes_actual_gpu_time_and_gpu_layer_spans():
    events, plan = graph_fixture()
    plan["variants"]["1"][0].update(grid=[8, 1, 1], block=[128, 1, 1])
    spans, summary = operator_events(events, 2, graph_plan=plan)
    gpu = [event for event in spans if event.get("cat") == "gpu_operator"]
    layers = [event for event in spans if event.get("cat") == "gpu_layer"]
    assert len(gpu) == 90 and sum(event["dur"] for event in gpu) == 450
    assert len(layers) == 90 and summary["graph_replays"] == 2
    assert {event["args"]["position"] for event in layers} == {0, 1}
    assert all(event["dur"] == 5 for event in layers)
    assert gpu[0]["args"]["grid"] == [8, 1, 1]
    assert gpu[0]["args"]["block"] == [128, 1, 1]
    assert gpu[0]["args"]["launch_dimensions_source"] == "matched eager startup kernel"


@pytest.mark.parametrize(
    "failure",
    [
        "no_plan",
        "missing_kernel",
        "wrong_order",
        "missing_layer",
        "eager_contamination",
    ],
)
def test_graph_profile_rejects_incomplete_or_misleading_replay(failure):
    events, plan = graph_fixture()
    if failure == "no_plan":
        plan = None
    elif failure == "missing_kernel":
        events = [event for event in events if event.get("name") != "layer44_kernel"]
    elif failure == "wrong_order":
        events[-1]["name"] = "wrong_kernel"
    elif failure == "missing_layer":
        plan["variants"]["1"][-1]["layer"] = 43
    else:
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": "glm/layer.00",
                "pid": 1,
                "tid": 2,
                "ts": 30,
                "dur": 5,
            }
        )
    with pytest.raises(ValueError):
        operator_events(events, 2, graph_plan=plan)


def test_merge_preserves_graph_operator_plans_and_gpu_layer_tracks(tmp_path):
    events, plan = graph_fixture()
    directory = tmp_path / "plans"
    directory.mkdir()
    paths = []
    for rank in range(8):
        path = tmp_path / f"full-TP-{rank}.trace.json.gz"
        with gzip.open(path, "wt") as output:
            json.dump(
                {"baseTimeNanoseconds": 1000000000, "traceEvents": events}, output
            )
        (directory / f"operator-plan-rank-{rank}.json").write_text(
            json.dumps({**plan, "rank": rank})
        )
        paths.append(path)
    summary = merge_profiles(
        paths,
        tmp_path / "graph.json.gz",
        expected_decode_steps=1,
        expected_decode_token_rows=1,
        operator_model="glm",
        expected_token_steps=2,
        graph_template_directory=directory,
    )
    merged = read_trace(tmp_path / "graph.json.gz")["traceEvents"]
    assert sum(event.get("cat") == "gpu_layer" for event in merged) == 720
    assert sum(event.get("cat") == "gpu_operator" for event in merged) == 720
    assert all(rank["gpu_operators"]["graph_replays"] == 2 for rank in summary["ranks"])
    assert all(
        rank["phases"]["DECODE"]["gpu_kernels"] == 45 for rank in summary["ranks"]
    )


def test_owned_graph_releases_graphs_before_communicator_teardown(monkeypatch):
    from types import SimpleNamespace
    from sgl_amd_mono.glm53_flash.gfx936.graph import BodyGraph

    reset = []
    graph = BodyGraph.__new__(BodyGraph)
    graph._closed = False
    graph.model = SimpleNamespace(device="cpu")
    graph.graphs = {
        False: SimpleNamespace(reset=lambda: reset.append(False)),
        True: SimpleNamespace(reset=lambda: reset.append(True)),
    }
    graph.outputs = {False: None, True: object()}
    monkeypatch.setattr("torch.cuda.synchronize", lambda device: None)
    graph.close()
    graph.close()
    assert reset == [False, True] and not graph.graphs and not graph.outputs


def test_graph_phase_counts_ignore_inherited_capture_correlation_ids():
    from sgl_amd_mono.common.profile_trace import _phase_summary

    events, _ = graph_fixture()
    events.append(
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "hipGraphLaunch",
            "pid": 1,
            "tid": 2,
            "ts": 25,
            "dur": 1,
            "args": {"correlation": 42},
        }
    )
    for event in events:
        if event.get("cat") == "kernel":
            event["args"] = {"correlation": 42}
    phases, missing = _phase_summary(events)
    assert phases["EXTEND"]["gpu_kernels"] == 45
    assert phases["DECODE"]["gpu_kernels"] == 45 and missing == 0


def test_graph_markers_are_not_duplicated_by_device_user_annotations():
    events, plan = graph_fixture()
    for event in list(events):
        if event.get("cat") == "user_annotation" and event["name"].startswith(
            ("glm/graph/replay/", "inference/")
        ):
            events.append({**event, "cat": "gpu_user_annotation", "pid": 0, "tid": 7})
    _, summary = operator_events(events, 2, graph_plan=plan)
    assert summary["graph_replays"] == 2


def test_graph_plan_uses_physical_launch_symbol_and_c10d_type_when_gpu_label_is_aliased():
    from sgl_amd_mono.common.operator_graph_profile import eager_graph_plan

    events = [event for event in fixture_events() if event["ts"] < 10000]
    for event in events:
        if event["name"].startswith("inference/EXTEND/"):
            event["name"] = event["name"].replace("EXTEND", "DECODE")
    launch = next(event for event in events if event["name"] == "hipLaunchKernel")
    kernel = next(event for event in events if event["cat"] == "kernel")
    physical = "ncclDevKernel_Generic_4(ncclDevKernelArgsStorage<1024ul>)"
    launch["args"]["kernel"] = physical
    kernel["name"] = (
        "ncclDevKernel_AllGather_Ring_LL_Sum_i8(ncclDevKernelArgsStorage<1024ul>)"
    )
    kernel["args"]["Collective name"] = "allreduce"
    kernel["args"].update(grid=[4, 1, 1], block=[256, 1, 1])
    plan = eager_graph_plan(events)
    assert plan[0]["kernel"] == physical and plan[0]["collective"] == "allreduce"
    assert "tp_all_reduce" in plan[0]["operator"] and plan[0]["layer"] == 0
    assert "AllGather" in plan[0]["eager_kernel_label"]
    assert plan[0]["grid"] == [4, 1, 1] and plan[0]["block"] == [256, 1, 1]
