import asyncio
import csv
import gzip
import json
from pathlib import Path
import sqlite3
import sys
import subprocess
from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.common.profile_trace import _embed_device_stage_events, merge_profiles, read_trace
from sgl_amd_mono.common.profiling import async_host_range, host_range, install_model_ranges, mark_callable


def test_deepseek_launch_counts_include_layer_39_and_step_overhead():
    from tools.merge_deepseek_v41_serving_profile import _launch_counts

    pair = ["void dsv41_k1<true>()", "void dsv41_k2<true>()"]
    target = pair * 40
    counts = _launch_counts(["prefill", *target, "head", "draft", "sample", *target])
    assert counts["kernels_per_layer_histogram"] == {2: 80}
    assert counts["target_layer_kernels"] == [80, 80]
    assert counts["first_k1_to_next_first_k1"] == [83]
    peer = [pair[1]] * 40
    counts = _launch_counts([*peer, "head", "sample", *peer])
    assert counts["kernels_per_layer_histogram"] == {1: 80}
    assert counts["target_layer_kernels"] == [40, 40]
    assert counts["first_k2_to_next_first_k2"] == [42]
    target.insert(4, "extra")
    target.insert(-1, "extra")
    assert _launch_counts(target)["kernels_per_layer_histogram"] == {2: 38, 3: 2}
    with pytest.raises(RuntimeError, match="Incomplete target"):
        _launch_counts(target[:-1])
    out_of_order = pair * 40
    out_of_order[1], out_of_order[2] = out_of_order[2], out_of_order[1]
    with pytest.raises(RuntimeError, match="launch order"):
        _launch_counts(out_of_order)


def test_deepseek_hipprof_db_orders_streams_and_resolves_process_local_names(tmp_path):
    from tools.merge_deepseek_v41_serving_profile import _gpu_slices

    path = tmp_path / "serving.db"
    db = sqlite3.connect(path)
    try:
        db.executescript("""
            CREATE TABLE STR_TABLE(PID,STR_ID,STR_NAME,TYPE);
            INSERT INTO STR_TABLE VALUES (2,1,'K2',6), (3,1,'K1',6);
            CREATE TABLE HIPOPS_0_2(dev_id, queue_id, BeginNs, DurationNs, pid, Name);
            INSERT INTO HIPOPS_0_2 VALUES (0,'1',60,4,2,'1'), (0,'2',15,0,2,'1');
            CREATE TABLE HIPOPS_0_3 AS SELECT 0 AS dev_id, '3' AS queue_id,
                10 AS BeginNs, 6 AS DurationNs, 3 AS pid, '1' AS Name;
            CREATE TABLE HIPCOPY_0_2(dev_id, queue_id, BeginNs, DurationNs, pid, Kind);
            INSERT INTO HIPCOPY_0_2 VALUES (0,'1',50,8,2,5);
        """)
    finally:
        db.close()
    assert list(_gpu_slices(None, path)) == [
        (0, 3, 10, 6, "K1", "HIPOPS"),
        (0, 1, 50, 8, "HIP copy kind 5", "HIPCOPY"),
        (0, 1, 60, 4, "K2", "HIPOPS"),
    ]


def test_deepseek_perfetto_includes_hipprof_copy_tracks(monkeypatch):
    from tools.merge_deepseek_v41_serving_profile import _gpu_slices

    def query(command, *, stdout, check):
        db = sqlite3.connect(":memory:")
        try:
            db.executescript("""
                CREATE TABLE track(id, name);
                INSERT INTO track VALUES (1,'[3]Device3/Stream102'), (2,'[2]Device3/H2D'),
                    (3,'[2]Device3/D2H'), (4,'[2]Device3/D2D');
                CREATE TABLE slice(id, track_id, ts, dur, name, category);
                INSERT INTO slice VALUES (1,1,10,5,'K1','HIPOPS'), (2,2,1,2,'in','HIPCOPY'),
                    (3,3,22,3,'out','HIPCOPY'), (4,4,16,4,'copy','HIPCOPY');
            """)
            rows = db.execute(command[-1])
            writer = csv.writer(stdout)
            writer.writerow(col[0] for col in rows.description)
            writer.writerows(rows)
        finally:
            db.close()

    monkeypatch.setattr(subprocess, "run", query)
    assert list(_gpu_slices("trace_processor", "serving.pftrace")) == [
        (3, "H2D", 1, 2, "in", "HIPCOPY"),
        (3, 102, 10, 5, "K1", "HIPOPS"),
        (3, "D2D", 16, 4, "copy", "HIPCOPY"),
        (3, "D2H", 22, 3, "out", "HIPCOPY"),
    ]


@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("mtp", [False, True])
def test_deepseek_decode_capture_creates_runtime_directory(tmp_path, monkeypatch, batch, mtp):
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import LAYERS, PROFILE_STATE
    from tools import profile_deepseek_v41_serving as profile

    states = [
        {PROFILE_STATE: {"rank": rank, "armed": True, "saved": True, "verifies": [[1, LAYERS]]},
         "amd_deepseek_v41_gfx936": {"graph.enabled": False}}
        for rank in range(8)
    ]
    args = SimpleNamespace(
        model_path=tmp_path, input_tokens=2, output_tokens=1, batch_size=batch, seed=42,
        warmup=1, cu_steps=1, cu_skip=0, no_mtp=not mtp, graph=False,
    )

    async def pinned_wave(url, inputs, output_tokens):
        assert len(inputs) == batch
        return [{"spec_verify_ct": 1 if mtp else 0}] * batch

    monkeypatch.setattr(profile, "server_info", lambda _: {"internal_states": states})
    monkeypatch.setattr(profile, "check_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(profile, "case_inputs", lambda path, length, size, seed: [[1, 2]] * size)
    monkeypatch.setattr(profile, "_pinned_wave", pinned_wave)

    profile.capture_decode(args, tmp_path, "http://127.0.0.1")

    runtime = tmp_path / "runtime"
    assert json.loads((runtime / "arm.json").read_text())["ranks"] == list(range(8))
    assert json.loads((runtime / "arm.json").read_text())["request_ranks"] == list(range(batch))
    assert json.loads((runtime / "arm.json").read_text())["mtp"] == mtp
    assert json.loads((runtime / "arm.json").read_text())["skip"] == 0
    assert (runtime / "stop").is_file()


def test_deepseek_decode_capture_skips_initial_steps(tmp_path, monkeypatch):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile

    monkeypatch.setenv("SGLANG_AMD_DSV41_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(profile, "LAYERS", 1)
    recorder = profile.Recorder()
    recorder.arm = {"request_ranks": [0], "steps": 1, "skip": 8, "mtp": True}
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: True),
                            original_global_num_tokens_cpu=[1] + [0] * 7)
    for step in range(1, 9):
        assert recorder.begin(0, batch) is None
        assert recorder.step == step
    capture = recorder.begin(0, batch)
    assert capture.step == 9
    x = torch.empty(6)
    for kind in ("k1", "k2"):
        capture.timeline(kind, 0, x)
    capture.finish()
    assert recorder.begin(0, batch) is None


@pytest.mark.parametrize("mtp", [False, True])
def test_deepseek_graph_capture_adopts_persistent_marks(tmp_path, monkeypatch, mtp):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile

    monkeypatch.setenv("SGLANG_AMD_DSV41_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(profile, "LAYERS", 1)
    rows = 6 if mtp else 1
    graph = profile.GraphCapture(torch.device("cpu"), mtp=mtp, local_rows=rows)
    capture = profile.DecodeCapture(SimpleNamespace(verifies=[]), 1, [rows] + [0] * 7, 0, mtp=mtp)
    x = torch.empty(rows)
    with pytest.raises(RuntimeError, match="Unexpected graph k2"):
        graph.timeline("k2", 0, x)
    for i, kind in enumerate(("k1", "k2")):
        buf = graph.timeline(kind, 0, x)
        buf[:, 0] = 10 + i
        buf[:, 1] = 20 + i
    graph.finish()
    capture.adopt(graph.marks)
    capture.finish()
    with pytest.raises(RuntimeError, match="already recorded"):
        capture.adopt(graph.marks)
    graph.marks["k2"].fill_(-1)
    exported = capture.export()
    assert exported["marks"]["k1"][0, 0, 0] == 10
    assert exported["marks"]["k2"][0, 0, 0] == 11
    peer = profile.DecodeCapture(SimpleNamespace(verifies=[]), 2, [0] * 8, 7, mtp=mtp)
    with pytest.raises(RuntimeError, match="do not match"):
        peer.adopt(graph.marks)
    peer_graph = profile.GraphCapture(torch.device("cpu"), mtp=mtp, local_rows=0)
    buf = peer_graph.timeline("k2", 0, torch.empty(0))
    buf[:, 0] = 7
    peer_graph.finish()
    peer.adopt(peer_graph.marks)
    peer.finish()
    assert peer.export()["marks"]["k2"][0, 0, 0] == 7


@pytest.mark.parametrize("mtp", [False, True])
def test_deepseek_peer_k1_graph_capture_records_zero_row_projection(monkeypatch, mtp):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile

    monkeypatch.setattr(profile, "LAYERS", 1)
    graph = profile.GraphCapture(torch.device("cpu"), mtp=mtp, local_rows=0, peer_k1=True)
    with pytest.raises(RuntimeError, match="Unexpected graph k2"):
        graph.timeline("k2", 0, torch.empty(0))
    graph.timeline("k1_peer", 0, torch.empty(0)).fill_(9)
    graph.timeline("k2", 0, torch.empty(0)).fill_(10)
    graph.finish()
    capture = profile.DecodeCapture(SimpleNamespace(verifies=[]), 1, [1] + [0] * 7, 7, mtp=mtp)
    eager = profile.DecodeCapture(SimpleNamespace(verifies=[]), 1, [1] + [0] * 7, 7, mtp=mtp)
    for kind in ("k1_peer", "k2"):
        eager.timeline(kind, 0, torch.empty(0)).copy_(graph.marks[kind][0])
    eager.finish()
    assert torch.equal(eager.marks["k1_peer"], graph.marks["k1_peer"])
    capture.adopt(graph.marks)
    capture.finish()
    assert capture.export()["marks"]["k1_peer"].shape == (1, profile.BLOCKS, 13)
    assert capture.export()["marks"]["k1_peer"][0, 0, 0] == 9


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("visibility", [None, "0", "1"])
def test_deepseek_profile_environment_sets_mono_graph(tmp_path, monkeypatch, graph, visibility):
    from tools import profile_deepseek_v41_serving as profile

    key = "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"
    if visibility is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, visibility)
    args = SimpleNamespace(graph=graph)
    env = profile.profile_environment(args, tmp_path)
    assert env[key] == ("1" if visibility is None else visibility)
    assert env["SGLANG_AMD_DSV41_PROFILE_DIR"] == str(tmp_path)
    assert env["SGLANG_AMD_DSV41_GRAPH"] == str(int(graph))
    assert env.get("HIP_GRAPH_ACCUMULATE_DISPATCH") == ("0" if graph else None)


def test_deepseek_profile_rejects_graph_mode_mismatch(tmp_path, monkeypatch):
    from tools import profile_deepseek_v41_serving as profile

    states = [{"amd_deepseek_v41_gfx936": {"graph.enabled": True}} for _ in range(8)]
    monkeypatch.setattr(profile, "server_info", lambda _: {"internal_states": states})
    monkeypatch.setattr(profile, "check_server", lambda *args, **kwargs: None)
    args = SimpleNamespace(
        model_path=tmp_path, input_tokens=2, output_tokens=2, batch_size=1, seed=42,
        warmup=0, cu_steps=1, cu_skip=0, no_mtp=True, graph=False,
    )
    with pytest.raises(ValueError, match="graph mode differs"):
        profile.capture_decode(args, tmp_path, "http://127.0.0.1")


@pytest.mark.parametrize(("option", "enabled"), [(None, True), ("--hipprof", True), ("--no-hipprof", False)])
def test_deepseek_profile_collects_hip_by_default(tmp_path, monkeypatch, option, enabled):
    import sys

    from tools import profile_deepseek_v41_serving as profile

    output = tmp_path / "profile"
    argv = ["profile", "serving", "--output-dir", str(output)]
    if option:
        argv.append(option)
    monkeypatch.setattr(sys, "argv", argv)

    def run(args, directory):
        assert args.hipprof is enabled
        assert directory == output
        return directory

    monkeypatch.setattr(profile, "profile_serving", run)
    profile.main()


def test_deepseek_launch_counts_match_graph_kernels():
    from tools.merge_deepseek_v41_serving_profile import _launch_counts

    pair = ["void dsv41_k1_graph<true, 1>()", "void dsv41_k2_graph<true>()"]
    counts = _launch_counts(pair * 40)
    assert counts["k1"] == 40 and counts["k2"] == 40
    assert counts["kernels_per_layer_histogram"] == {2: 40}
    peer = ["void dsv41_k2_graph<true>()"] * 40
    assert _launch_counts(peer)["kernels_per_layer_histogram"] == {1: 40}


@pytest.mark.parametrize("rows", [0, 1, 6])
def test_routed_tp8_router_shared_cu_tasks(rows):
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    def task(stage, block):
        return _cu_task("k2", stage, block, "", [0] * 80, rows, shared_layout=11)

    assert task(12, 0) == ("FFN RMSNorm, shared INT8 and scatter" if rows else "Engram buffer initialization")
    assert task(12, 48) == "FFN Sinkhorn"
    assert task(12, 79) is None
    assert [task(13, i) for i in range(80)] == ["Shared gate+up"] * 72 + ["Router scores"] * 8
    assert task(14, 5) == "Shared gate+up reduction and SwiGLU"
    assert task(14, 6) == "Dispatch quantization"
    assert task(14, 72) == ("Top-k routing" if rows else "Clear dispatch routes")
    assert task(14, 79) == "Publish router scores"
    assert task(15, 0) == ("Shared activation quantization" if rows else "Publish shared activation")
    assert task(16, 79) is None
    assert task(19, 36) == "Shared down"


@pytest.mark.parametrize("split", [False, True])
def test_routed_tp8_attention_post_cu_tasks(split):
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    def task(stage, block, rows=6):
        return _cu_task("k2", stage, block, "compute", [0] * 80, rows, split_query=split, shared_layout=13)

    assert task(3 + split, 63) == "compute"
    assert task(3 + split, 64) == "Scatter attention residual"
    assert task(10, 79) == "compute"
    assert task(11, 1) == "Gather FFN partials and mixed input"
    assert task(11, 79, 0) == "Publish FFN shards"
    assert task(11, 0, 0) == "Gather FFN mixed input"
    assert task(12, 0, 0) == "FFN RMSNorm and shared INT8"
    assert task(14, 11) == "Dispatch quantization"
    assert task(14, 12) == task(14, 41) == "Collect attention residual"
    assert task(14, 42) == "FFN Sinkhorn"
    assert task(14, 72) == "Top-k routing"


@pytest.mark.parametrize("rows", [1, 6])
def test_routed_tp8_local_dispatch_splits_tasks_and_excludes_score_wait(rows):
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    flags = [1 << 17] * 80

    def task(stage, block):
        return _cu_task("k2", stage, block, "Gather Engram", flags, rows, shared_layout=5, mtp=rows == 6)

    assert task(12, 0) == "FFN RMSNorm and shared INT8 + Engram setup"
    assert task(12, 6) == ("FFN mHC logits + Engram setup" if rows == 6 else "FFN mHC logits")
    assert task(12, 79) == "Publish router mask and hash IDs"
    assert task(14, 6) == "Local dispatch INT8, shared SwiGLU and FFN Sinkhorn"
    assert task(14, 71) == "Local dispatch INT8 and shared SwiGLU"
    assert task(14, 72) == "Local dispatch INT8"
    assert task(15, 72) is None
    assert task(16, 12) == task(16, 12 + 10 * rows - 1) == "Collect attention residual"
    assert task(16, 72) == "Local Top-k"
    assert task(17, 0) == "Gather Engram"
    assert task(18, 79 - rows) == "Routed gate+up"
    assert task(18, 80 - rows) == "Routed gate+up and shared activation quantization"


@pytest.mark.parametrize("layout,mtp", [(1, True), (9, True), (9, False), (11, True), (11, False),
                                        (13, True), (13, False), (5, True), (5, False)])
def test_deepseek_bs1_records_k2_on_idle_peers(tmp_path, monkeypatch, layout, mtp):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile
    from tools.merge_deepseek_v41_serving_profile import _render_rank

    monkeypatch.setenv("SGLANG_AMD_DSV41_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(profile, "LAYERS", 1)
    recorder = profile.Recorder()
    tokens = 6 if mtp else 1
    recorder.arm = {"ranks": list(range(8)), "request_ranks": [0], "steps": 1, "mtp": mtp}
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: True, is_target_verify=lambda: False),
                            original_global_num_tokens_cpu=[1] + [0] * 7, global_num_tokens_cpu=[tokens] * 8)
    capture = recorder.begin(7, batch)
    with pytest.raises(RuntimeError, match="Unexpected k1"):
        capture.timeline("k1", 0, torch.empty(6))
    buf = capture.timeline("k2", 0, torch.empty(0))
    unit = torch.arange(profile.BLOCKS)
    buf[:, 0] = ((unit // 10) << 12) | ((unit % 10) << 8) | (layout << (32 + len(profile.STAGES["k2"])))
    local_dispatch = layout == 5
    residual_tp8 = layout in (5, 13)
    routed_tp8 = layout in (5, 9, 11, 13)
    if routed_tp8:
        if layout in (5, 11, 13):
            buf[-1, 0] |= 1 << (32 + 14)
            if residual_tp8:
                buf[(unit < tokens * 8) & (unit % 8 != 7), 0] |= 1 << (32 + 11)
                buf[:tokens, 0] |= 1 << (32 + 12)
            else:
                buf[-1, 0] |= 1 << (32 + 12)
            buf[:, 0] |= 1 << (32 + 13)
            if local_dispatch:
                buf[:, 0] |= 1 << (32 + 14)
                buf[72:72 + tokens, 0] |= (1 << (32 + 15)) | (1 << (32 + 16))
            else:
                buf[:tokens, 0] |= (1 << (32 + 14)) | (1 << (32 + 15))
        if not local_dispatch:
            buf[:2 * tokens, 0] |= 1 << (32 + 17)
        buf[:, 0] |= sum(1 << (32 + i) for i in (18, 20, 21))
        buf[:6 * tokens, 0] |= 1 << (32 + 19)
        buf[36:76, 0] |= 1 << (32 + 19)
    signals = (2, 4, 6, 10, 16) if routed_tp8 else (2, 4, 6, 10, 15, 21)
    if residual_tp8:
        signals = (2, 4, 6, 11) if local_dispatch else (2, 4, 6, 11, 16)
        buf[:, 0] |= 1 << (32 + 10)
    buf[-1, 0] |= sum(1 << (32 + i) for i in signals)
    buf[:64, 0] |= 1 << (32 + 3)
    buf[:, 0] |= 1 << (32 + 8)
    buf[:80 if residual_tp8 else 40, 0] |= 1 << (32 + 9)
    buf[:, 1:] = 100 + torch.arange(buf.size(1) - 1)
    capture.finish()
    assert recorder.begin(7, batch) is None
    record = dict(rank=7, clock_khz=25000, host_phases=[], verifies=[capture.export()],
                  clock_before=[0, 0, 0], clock_after=[40000, 40000, 1000])
    spans = []
    trace = SimpleNamespace(origin=0, track=lambda name, pid: name,
                            span=lambda *args, **kwargs: spans.append(args))
    cu_rows = []
    anchors, rows, _, _ = _render_rank(trace, record, [1], cu=107, writer=SimpleNamespace(writerow=cu_rows.append))
    assert not anchors
    assert [(r["kernel"], r["rows"]) for r in rows] == [("K2", 0)] * len(profile.STAGES["k2"])
    assert [rows[i]["active_cus"] for i in (3, 8, 9)] == [64, 80, 80 if residual_tp8 else 40]
    if residual_tp8:
        assert rows[10]["active_cus"] == 80 and rows[10]["stage"] == "FFN partials and residual staging"
    peer_tasks = ["K2 Publish WO_A results"]
    if residual_tp8:
        peer_tasks += ["K2 Gather FFN mixed input"] * (tokens * 7) + ["K2 Publish FFN shards"]
    else:
        peer_tasks.append("K2 Publish WO_B results")
    if local_dispatch:
        peer_tasks += ["K2 Router scores and broadcast"] * 8 + ["K2 Local dispatch INT8 and publish router scores"]
        assert [r["active_cus"] for r in rows[11:18]] == [tokens * 7 + 1, tokens, 80, 80, 0, tokens, 0]
        waits = cu_rows[15 * profile.BLOCKS + 72:15 * profile.BLOCKS + 72 + tokens]
        assert all(row[10] == 0 and row[12:15] == (80, "block", 40) for row in waits)
        selections = [r[7] for r in cu_rows[16 * profile.BLOCKS:17 * profile.BLOCKS]]
        assert selections == [""] * 72 + ["Local Top-k"] * tokens + [""] * (8 - tokens)
    elif layout in (11, 13):
        peer_tasks += ["K2 Publish router scores"] + ["K2 Publish shared activation"] * tokens
        assert [row["active_cus"] for row in rows[11:13]] == ([tokens * 7 + 1, tokens] if residual_tp8 else [0, 0])
        assert [row["active_cus"] for row in rows[13:15]] == [80, tokens + 1]
        assert all(row[13] == "block" for row in cu_rows[14 * profile.BLOCKS:15 * profile.BLOCKS])
    assert [s[3] for s in spans if s[4] == "cu_peer"] == peer_tasks
    if routed_tp8:
        routes = 6 * tokens
        if local_dispatch:
            assert rows[18]["stage"] == "Routed gate+up and shared activation quantization"
        else:
            publish = tokens if layout in (11, 13) else 0
            assert [row["active_cus"] for row in rows[15:18]] == [publish, 0, 2 * tokens]
            assert rows[18]["stage"] == "Routed gate+up"
        assert [row["active_cus"] for row in rows[18:]] == [80, routes + 40, 80, 80, 0]
        assert rows[20]["stage"] == "Routed down by output column"
        assert rows[21]["stage"] == "TP8 weighted combine, shared add and return"
        assert rows[22]["stage"] == "FFN output and mHC post"
        tasks = [row[7] for row in cu_rows[19 * profile.BLOCKS:20 * profile.BLOCKS]]
        assert tasks[:36] == ["Routed activation quantization"] * routes + [""] * (36 - routes)
        assert tasks[36:] == ["Shared down"] * 40 + [""] * 4
        copies = [row[7] for row in cu_rows[17 * profile.BLOCKS:18 * profile.BLOCKS]]
        if local_dispatch:
            assert not any(copies)
        else:
            assert copies[:2 * tokens] == ["Copy routed input"] * tokens + ["Copy shared activation"] * tokens
        for i, scope in ((18, "grid+peer"), (20, "block"), (21, "grid+peer")):
            for row in cu_rows[i * profile.BLOCKS:(i + 1) * profile.BLOCKS]:
                assert row[10] == 40 and row[12:15] == (40, scope, 0)
    poll_stages = (2, 6, 16) if routed_tp8 else (2, 6, 15, 21)
    for i in ((2, 6) if local_dispatch else poll_stages):
        assert rows[i]["active_cus"] == rows[i]["compute_us"] == rows[i]["mean_work_us"] == 0
        assert rows[i]["mean_idle_us"] == 0.08
        signal = cu_rows[(i + 1) * profile.BLOCKS - 1]
        assert signal[10] == 0 and signal[12:] == (80, "grid", 40, 80, 0)
    assert not any("wait" in s[4] for s in spans)
    kinds = [s[4] for s in spans if s[4] in ("k1", "k2", "verify", "decode")]
    assert kinds == ["k2", "verify" if mtp else "decode"]


@pytest.mark.parametrize("mtp", [False, True])
def test_deepseek_cu_tracks_follow_hw_id_and_leave_waits_idle(tmp_path, monkeypatch, mtp):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile
    from tools.merge_deepseek_v41_serving_profile import _render_rank, _render_steps

    monkeypatch.setenv("SGLANG_AMD_DSV41_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(profile, "LAYERS", 1)
    recorder = profile.Recorder()
    recorder.arm = {"request_ranks": [0], "steps": 1, "mtp": mtp}
    mode = SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: mtp, is_decode=lambda: not mtp)
    capture = recorder.begin(0, SimpleNamespace(
        forward_mode=mode, original_global_num_tokens_cpu=[1] + [0] * 7,
    ))
    x = torch.empty(6 if mtp else 1)
    with pytest.raises(RuntimeError, match="Unexpected k2"):
        capture.timeline("k2", 0, x)
    for i, kind in enumerate(("k1", "k2")):
        buf = capture.timeline(kind, 0, x)
        # The same CU receives different CTA numbers in the two launches.
        unit = torch.arange(profile.BLOCKS)
        hw_id = ((unit // 10) << 12) | ((unit % 10) << 8)
        buf[:, 0] = hw_id.flip(0) if i else hw_id
        buf[:, 0] |= 1 << (32 + len(profile.STAGES[kind]))
        buf[0, 0] |= 1 << (32 + (4 if kind == "k1" else 8))
        buf[:, 1:] = 100 + i * 100 + torch.arange(buf.size(1) - 1)
    # K2 block 1 can start mHC before block 0 finishes WO_B.
    buf[1, 0] |= 1 << (32 + 11)
    # Local WO_B skips both the split-K reduction and the peer handoff.
    buf[:, 19:23] = buf[:, 19:20].clone()
    buf[:, 23:] -= 4
    buf[0, 1:] += 3
    capture.finish()
    record = dict(rank=0, clock_khz=25000, host_phases=[], verifies=[capture.export()],
                  clock_before=[0, 0, 0], clock_after=[40000, 40000, 1000])
    spans, rows = [], []
    trace = SimpleNamespace(origin=0, track=lambda name, pid: name,
                            span=lambda *args, **kwargs: spans.append(args))
    writer = SimpleNamespace(writerow=rows.append)
    _, _, _, windows = _render_rank(trace, record, [1], cu=100, writer=writer)
    _render_steps(trace, 0, windows, mtp, x.shape[0], [3000, 12000], {})
    assert [s[:4] for s in spans if s[4] == "decode_step"] == [("Decode Step", 3000, 12000, "Decode Step 1")]
    assert [s[3] for s in spans if s[4] in ("verify", "decode")] == ["Verify 1" if mtp else "Decode 1"]
    assert [event[0] for event in spans if event[4] == "cu_compute"] == [
        "SE0.SH0.CU0", "SE3.SH1.CU9", "SE3.SH1.CU8",
    ]
    _, wo_b, mhc = [event for event in spans if event[4] == "grid_stage"]
    assert mhc[1] < wo_b[2] and mhc[0] != wo_b[0]
    assert len(rows) == profile.BLOCKS * sum(len(profile.STAGES[kind]) for kind in ("k1", "k2"))
    assert {row[13] for row in rows if row[8]} == {"grid", "block"}
    assert all(row[10] == (40 if row[8] else 0) for row in rows)
    assert not any(event[4].endswith("_wait") for event in spans)
    for row in rows:
        assert row[15] == row[12] + (0 if row[8] else row[11] - row[9])
    # Older K1 captures contain no cross-CTA radix synchronization.
    marks = record["verifies"][0]["marks"]
    marks["k1"] = marks["k1"][:, :, :25].clone()
    marks["k1"][:, :, 0] &= 0xffffffff
    marks["k1"][:, :, 0] |= (1 << 12 | 1 << 11) << 32
    spans.clear()
    _render_rank(trace, record, [1], cu=100, writer=writer)
    assert next(event[3] for event in spans if event[4] == "grid_stage") == "K1 Index top-512"
    buf[0, 0] &= 0xffffffff
    with pytest.raises(RuntimeError, match="activity mask"):
        _render_rank(trace, record, [1], cu=100, writer=writer)


def test_deepseek_cu_tasks_follow_compressor_index_and_engram_work():
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    flags = [0] * 80
    assert _cu_task("k1", 4, 0, "", flags) == "Attention RMSNorm and INT8"
    assert _cu_task("k1", 4, 74, "", flags) == "Attention mHC logits"
    assert _cu_task("k1", 5, 74, "", flags) == "Attention Sinkhorn"
    assert _cu_task("k1", 7, 0, "", flags) == "wq_b and RoPE"
    assert _cu_task("k2", 16, 0, "", flags) == "Receive expert inputs"
    flags[0] = 1 << 5
    assert _cu_task("k2", 5, 0, "quantize", flags, 1) == "quantize"
    flags[1] = 1 << 5
    assert _cu_task("k2", 5, 0, "quantize", flags, 1) == "WO_B INT8 quantization and scatter"
    flags[12] = flags[76] = 1 << 6
    flags[48] = 1 << 16
    assert _cu_task("k1", 7, 5, "", flags) == "wq_b, RoPE + compressed KV store"
    assert _cu_task("k1", 7, 47, "", flags) == "wq_b and RoPE"
    assert _cu_task("k1", 7, 48, "", flags) == "wq_b, RoPE + index queries"
    assert _cu_task("k2", 16, 48, "", flags) == "Gather Engram"


@pytest.mark.parametrize("stages", [12, 16])
def test_deepseek_index_store_uses_the_final_selection_stage(stages):
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    flags = [1 << stages] * 80
    flags[0] |= 1 << 8
    flags[1] |= 1 << (stages - 1)
    assert _cu_task("k1", 9, 0, "store + pages", flags) == "store + pages"
    assert _cu_task("k1", 9, 1, "store + pages", flags) == "Index key store"


@pytest.mark.parametrize("rows", [1, 6])
def test_deepseek_early_dispatch_keeps_shared_work_separate_from_peer_wait(rows):
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    flags = [1 << 15] * 72 + [1 << 14] * 6 + [0, 1 << 15]
    for i in range(48 + rows):
        flags[i] |= 1 << 16
    assert _cu_task("k2", 14, 72, "", flags, rows) == "Top-k routing"
    assert _cu_task("k2", 15, 71, "", flags, rows) == "Shared gate+up"
    assert _cu_task("k2", 15, 79, "", flags, rows) is None
    assert _cu_task("k2", 16, 47, "", flags, rows) == "Receive expert inputs"
    assert _cu_task("k2", 16, 47 + rows, "", flags, rows) == "Shared activation quantization"
    for i in range(48 + rows, 80):
        flags[i] |= 1 << 16
    assert _cu_task("k2", 16, 47, "", flags, rows) == "Receive expert inputs and gather Engram"
    assert _cu_task("k2", 16, 48, "", flags, rows) == "Shared activation quantization and gather Engram"
    assert _cu_task("k2", 16, 48 + rows, "", flags, rows) == "Gather Engram"


@pytest.mark.parametrize("local_rows", [0, 1, 6])
def test_deepseek_query_exchange_separates_work_from_polling(local_rows):
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    flags = [0] * 80
    flags[-1] = sum(1 << i for i in (0, 3, 5, 7, 10))
    assert _cu_task("k1", 7, 64, "", flags, 1, True) == "Send Q latent"
    assert _cu_task("k1", 7, 72, "", flags, 1, True) == "Index queries"
    signal = [_cu_task("k2", i, 79, "", flags, local_rows, True) for i in (0, 3, 5, 7, 10)]
    if local_rows:
        assert signal == [None, "Publish WO_A input", None, "Publish WO_B input", None]
    else:
        assert signal == [None, None, "Publish WO_A results", None, "Publish WO_B results"]


def test_deepseek_tp8_local_head_profile_distinguishes_compute_send_and_wait():
    from tools.merge_deepseek_v41_serving_profile import _cu_task

    flags = [1 << 5 | 1 << 7] * 80
    flags[3] |= 1 << 6
    owner = dict(local_rows=1, split_query=True, shared_layout=31, qkv_tp8=True,
                 qkv_early=True, striped_query=True, rank=7)
    assert "logits" in _cu_task("k1", 5, 3, "", flags, **owner)
    assert _cu_task("k1", 6, 3, "", flags, **owner) == "Attention Sinkhorn"
    tasks = [_cu_task("k1", 7, block, "", flags, **owner) for block in range(80)]
    assert all("wq_b" in task for task in tasks)
    assert sum("SWA send" in task for task in tasks) == 7
    assert "local SWA" in tasks[16 + owner["rank"]]
    local = dict(split_query=True, shared_layout=5, rank=3)
    assert _cu_task("k1", 4, 5, "", flags, 6, **local) == "Attention RMSNorm and INT8"
    assert _cu_task("k1", 4, 6, "", flags, 6, **local) == "SWA history check"
    assert _cu_task("k1", 4, 69, "", flags, 6, **local) == "SWA history check"
    assert _cu_task("k1", 4, 74, "", flags, 6, **local) == "Attention mHC logits"
    assert _cu_task("k1", 7, 64, "", flags, **local) == "Send Q latent and SWA"
    assert _cu_task("k1", 7, 67, "", flags, **local) == "Local SWA"
    assert _cu_task("k2", 0, 79, "KV", flags, 0, True, local_heads=True) is None
    assert _cu_task("k2", 0, 79, "query", [1] * 80, 0, True, local_heads=True) == "query"
    for stage in (1, 2, 3, 5, 6):
        assert _cu_task("k2", stage, 79, "MLA", flags, 0, True, local_heads=True) == "MLA"
    assert _cu_task("k2", 7, 79, "wait", flags, 0, True, local_heads=True) is None
    peer = [_cu_task("k1_peer", 5, b, "wq_b, local RoPE", flags, 0, shared_layout=7) for b in range(80)]
    assert all("wq_b" in name for name in peer)
    assert sum("index query" in name for name in peer) == 32


@pytest.mark.parametrize("count", [3, 5, 6])
def test_deepseek_peer_k1_profile_splits_wait_from_reads(monkeypatch, count):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile
    from tools.merge_deepseek_v41_serving_profile import _render_rank

    monkeypatch.setattr(profile, "LAYERS", 1)
    unit = torch.arange(profile.BLOCKS)
    hw_id = ((unit // 10) << 12) | ((unit % 10) << 8)

    def marks(stages, layout, start, active):
        buf = torch.empty((1, profile.BLOCKS, 1 + 2 * stages), dtype=torch.int64)
        buf[0, :, 0] = hw_id | (((layout << stages) | active) << 32)
        buf[0, :, 1:] = start + torch.arange(2 * stages)
        return buf

    legacy = count == 3
    peer = marks(count, 1 if legacy else 3, 100, (1 << count) - 1)
    latent_wait = count - 3
    if not legacy:
        peer[0, :, 3:] += 2
        peer[0, :, 3 + 2 * latent_wait:] += 4
    k2 = marks(len(profile.STAGES["k2"]), 15 if legacy else 47, 200, 1 << 7)
    capture = dict(step=1, mtp=False, global_rows=[1] + [0] * 7, marks=dict(k1_peer=peer, k2=k2))
    record = dict(rank=1, clock_khz=25000, host_phases=[], verifies=[capture],
                  clock_before=[0, 0, 0], clock_after=[40000, 40000, 1000])
    spans = []
    trace = SimpleNamespace(origin=0, track=lambda name, pid: name,
                            span=lambda *args, **kwargs: spans.append((*args, kwargs)))
    rows = []
    _, stages, _, _ = _render_rank(trace, record, [1], cu=101, writer=SimpleNamespace(writerow=rows.append))
    transfers = [s[3] for s in spans if s[4] == "cu_peer" and s[3].startswith("K1 peer")]
    if legacy:
        assert transfers == ["K1 peer wq_a + wkv input wait and copy"] * profile.BLOCKS
    else:
        track = next(s[0] for s in spans if s[4] == "cu_peer")
        intervals = [(s[1], s[2]) for s in spans if s[0] == track]
        assert all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:]))
        assert rows[0][12:16] == (120, "peer", 120, 120)
        scope = "grid+peer" if count == 5 else "peer"
        assert rows[latent_wait * profile.BLOCKS][12:16] == (200, scope, 200, 200)
        assert [stages[i]["mean_idle_us"] for i in (0, latent_wait)] == [0.12, 0.2]
        assert all(stages[i]["mean_work_us"] == 0.04 for i in (0, latent_wait))
        assert not any(s[3].startswith("K1 peer wait for") for s in spans)
        if count == 6:
            assert rows[2 * profile.BLOCKS][12:16] == (40, "grid", 0, 40)
            prefetch = [s for s in spans if s[3].startswith("K1 peer wq_b weight prefetch") and s[4] == "cu_compute"]
            assert len(prefetch) == profile.BLOCKS
            assert all(s[5]["grid_wait_before_ns"] == 40 for s in prefetch)
        for name, idle in (("normalized input", 120), ("Q latent", 200)):
            reads = [s for s in spans if s[3] == f"K1 peer Read {name}" and s[4] == "cu_peer"]
            assert len(reads) == profile.BLOCKS
            assert all(s[2] - s[1] == 40 and s[5]["idle_before_ns"] == idle for s in reads)


def test_deepseek_shared_activation_overlaps_peer_wait(monkeypatch):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile as profile
    from tools.merge_deepseek_v41_serving_profile import _render_rank

    monkeypatch.setattr(profile, "LAYERS", 1)
    capture = profile.DecodeCapture(SimpleNamespace(verifies=[]), 1, [6] + [0] * 7, 0, mtp=True)
    unit = torch.arange(profile.BLOCKS)
    for kind, start in (("k1", 100), ("k2", 200)):
        buf = capture.timeline(kind, 0, torch.empty(6))
        buf[:, 0] = ((unit // 10) << 12) | ((unit % 10) << 8) | (1 << (32 + len(profile.STAGES[kind])))
        buf[:, 1:] = start + 2 * torch.arange(buf.size(1) - 1)
    buf[-1, 0] |= sum(1 << (32 + i) for i in (0, 2, 4, 6, 10, 15, 21))
    buf[:3, 0] |= 1 << (32 + 15)
    # Three activation spans overlap for one tick and leave one tick idle.
    offset = 1 + 2 * 15
    start = int(buf[0, offset])
    buf[:, offset + 2:] += 8
    buf[:3, offset:offset + 2] = start + torch.tensor([[0, 2], [1, 3], [4, 6]])
    buf[-1, offset + 1] = start + 10
    capture.finish()
    record = dict(rank=0, clock_khz=25000, host_phases=[], verifies=[capture.export()],
                  clock_before=[0, 0, 0], clock_after=[40000, 40000, 1000])
    spans, cu_rows = [], []
    trace = SimpleNamespace(origin=0, track=lambda name, pid: name, span=lambda *args, **kwargs: spans.append(args))
    _, grid, _, _ = _render_rank(trace, record, [1], cu=100, writer=SimpleNamespace(writerow=cu_rows.append))
    k2 = [row for row in grid if row["kernel"] == "K2"]
    assert all(k2[i]["compute_us"] == 0 for i in (0, 4, 10, 21))
    assert k2[0]["mixed_us"] == 0.08
    assert all(k2[i]["compute_us"] == 0.08 for i in (2, 6))
    assert k2[15]["active_cus"] == 3
    assert k2[15]["compute_us"] == 0.2
    assert k2[15]["mean_work_us"] == 0.003
    assert [s[2] - s[1] for s in spans if s[4] == "grid_stage" and "dispatch" in s[3]] == [120, 80]
    signal = next(r for r in cu_rows if r[6] == k2[15]["stage"] and r[5] == 79)
    assert signal[10] == 0 and signal[12:] == (480, "grid", 400, 480, 0)


@pytest.mark.parametrize("mtp", [False, True])
def test_deepseek_hip_graph_selects_saved_replays_on_owner_and_peers(monkeypatch, mtp):
    from sgl_amd_mono.deepseek_v41.gfx936 import serving_profile
    from tools import merge_deepseek_v41_serving_profile as merge

    monkeypatch.setattr(serving_profile, "LAYERS", 2)
    ops = []
    marks = {0: [], 1: []}
    for step in range(1, 5):
        start = step * 1_000_000
        if mtp:
            ops.append((1, 3, start - 50, 55, "dsv41_dspark_ffn", "HIPOPS"))
            ops.append((0, 2, start, 1, "_verify_slots", "HIPOPS"))
            ops.append((0, 2, start + 1, 1, "dsv41_dspark_attention", "HIPOPS"))
            ops.append((0, 2, start + 2, 1, "dsv41_dspark_ffn", "HIPOPS"))
            ops.append((0, 2, start + 3, 1, "sample_block", "HIPOPS"))
        ops.append((0, 2, start + 5, 1, "_verify_meta_kernel", "HIPOPS"))
        for layer in range(2):
            t = start + 10 + 100 * layer
            ops.append((0, 2, t, 10, "dsv41_k1_graph<true, 6>", "HIPOPS"))
            ops.append((1, 3, t, 40, "dsv41_k2_graph<true>", "HIPOPS"))
            ops.append((0, 2, t + 10, 30, "dsv41_k2_graph<true>", "HIPOPS"))
            if step in (2, 3):
                marks[0].append((t + 500, t + 510))
        ops.append((0, 9, start + 180, 1, "copy", "HIPCOPY"))
        ops.append((0, 2, start + 200, 20, "lm_head", "HIPOPS"))
    ops.append((0, 2, 6_000_000, 1, "sample_wall_clock_kernel", "HIPOPS"))
    monkeypatch.setattr(merge, "_gpu_slices", lambda *_: iter(ops))
    spans = []
    trace = SimpleNamespace(origin=0, track=lambda _, rank: rank,
                            span=lambda *args, **kw: spans.append(args) if args[1] < args[2] else None)
    targets = [(step, step * 1_000_000 + 510, step * 1_000_000 + 650) for step in (2, 3)]
    # The client can finish before the last queued replay.
    report, windows = merge._render_hip(trace, marks, "serving.db", None, 3_000_000, [2, 3],
                                        target_windows={0: targets})
    assert report["matched_k1_launches"] == 4 and report["offset_ns"] == 500
    assert report["launches_by_rank"][0]["target_layer_kernels"] == [4, 4]
    assert report["launches_by_rank"][1]["target_layer_kernels"] == [2, 2]
    assert [s[1] for s in spans if s[3] == "lm_head"] == [2_000_700, 3_000_700]
    assert sum(s[4] == "hip_copy" for s in spans) == 2
    assert windows[0][2] == ((2_000_500, 3_000_500) if mtp else (2_000_505, 3_000_505))
    idle = [s[1:3] for s in spans if s[4] == "hip_gap"]
    assert idle[:2] == [(2_000_650, 2_000_680), (2_000_681, 2_000_700)]
    assert all(end <= 3_000_510 for _, end in idle)
    merge._render_steps(trace, 0, targets, mtp, 6 if mtp else 1, [0, 1, 2, 3], windows[0])
    assert [s[1:3] for s in spans if s[4] == "decode_step"] == [windows[0][2], windows[0][3]]
    if mtp:
        assert [s[1] for s in spans if s[0] == 1 and s[3] == "dsv41_dspark_ffn"] == [2_000_450, 3_000_450]
        assert sum(s[3] == "sample_block" for s in spans) == 2
    with pytest.raises(RuntimeError, match="Incomplete graph trace"):
        merge._render_hip(trace, marks, "serving.db", None, 5_000_000, [4, 5])
    owner = [op for op in ops if op[0] == 0]
    last, bounds = merge._graph_window(owner, [4])
    assert last[-1][4] == "lm_head"
    assert bounds[4][1] == 4_000_220
    with pytest.raises(RuntimeError, match="Incomplete graph trace"):
        merge._graph_window(owner[:-4], [4])
    monkeypatch.setattr(merge, "_gpu_slices", lambda *_: iter(owner))
    with pytest.raises(RuntimeError, match="GPU 1: incomplete HIP K2"):
        merge._render_hip(trace, marks, "serving.db", None, 5_000_000, [2, 3])


@pytest.mark.parametrize("start_gap", (10_000, 1_000_000))
@pytest.mark.parametrize("grid", ["", "_graph"])
def test_deepseek_hip_alignment_handles_one_extended_interval(monkeypatch, start_gap, grid):
    from tools import merge_deepseek_v41_serving_profile as merge

    ops, marks = [], {0: []}
    for layer in range(40):
        start = 1_000_000 * (layer + 1)
        duration = 15_000_000 if layer == 39 else 100_000
        gap = start_gap if layer == 39 else 0
        ops.append((0, 1, start, duration, f"void dsv41_k1{grid}<true>()", "HIPOPS"))
        ops.append((0, 1, start + duration, 100_000, f"void dsv41_k2{grid}<true>()", "HIPOPS"))
        marks[0].append((start + gap, start + gap + 100_000))
    monkeypatch.setattr(merge, "_gpu_slices", lambda *_: iter(ops))
    spans = []
    trace = SimpleNamespace(origin=0, track=lambda *_: 1, span=lambda *args: spans.append(args))

    if start_gap > 500_000:
        with pytest.raises(RuntimeError, match="HIP/K1 alignment"):
            merge._render_hip(trace, marks, "serving.pftrace", None, 60_000_000, [9], graph=False)
        return

    report, windows = merge._render_hip(trace, marks, "serving.pftrace", None, 60_000_000, [9], graph=False)
    assert windows == {0: {}}
    assert report["k1_extended_hip_intervals"] == 1
    assert report["offset_ns"] == 0
    assert spans[-2][1:3] == (40_000_000, 55_000_000)


def rank_trace(directory, rank, base=1000000000, kernels=True):
    offset = rank * 10
    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "tid": 0, "args": {"name": "GPU"}},
        {"ph": "X", "cat": "user_annotation", "name": "inference/EXTEND/step=1/batch=1", "pid": 2, "tid": 3, "ts": 100 - offset, "dur": 50},
        {"ph": "X", "cat": "user_annotation", "name": "inference/DECODE/step=2/batch=1", "pid": 2, "tid": 3, "ts": 200 - offset, "dur": 50},
        {"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "pid": 2, "tid": 3, "ts": 205 - offset, "dur": 2, "args": {"correlation": 42}},
        {"ph": "s", "cat": "ac2g", "name": "flow", "id": 7, "pid": 2, "tid": 3, "ts": 206 - offset},
        {"ph": "f", "cat": "ac2g", "name": "flow", "id": 7, "pid": 1, "tid": 0, "ts": 210 - offset},
        {"ph": "X", "cat": "python_function", "name": "python_call", "pid": 2, "tid": 3, "ts": 200 - offset, "dur": 50},
    ]
    if kernels:
        events.append({"ph": "X", "cat": "kernel", "name": "actual_gpu_kernel", "pid": 1, "tid": 0, "ts": 210 - offset, "dur": 20 + rank, "args": {"correlation": 42}})
    path = directory / f"full-TP-{rank}.trace.json.gz"
    with gzip.open(path, "wt") as output:
        json.dump({"baseTimeNanoseconds": base + rank * 10000, "traceEvents": events}, output)
    return path


@pytest.mark.parametrize("standard_json", (False, True))
def test_merge_preserves_cross_rank_clock_and_separates_processes_and_flows(tmp_path, monkeypatch, standard_json):
    if standard_json:
        monkeypatch.setattr("sgl_amd_mono.common.profile_trace.orjson", None)
    paths = [rank_trace(tmp_path, rank) for rank in range(2)]
    client = [{"ph": "X", "cat": "client", "name": "HTTP", "pid": 1, "tid": 0, "ts": 1000210, "dur": 20}]
    summary = merge_profiles(paths, tmp_path / "merged.json.gz", client_events=client, expected_ranks=2, expected_decode_steps=1)
    events = read_trace(tmp_path / "merged.json.gz")["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    assert [event["ts"] for event in kernels] == [210, 210]
    assert len({event["pid"] for event in kernels}) == 2
    names = {event["pid"]: event["args"]["name"] for event in events if event.get("name") == "process_name"}
    assert all(names[event["pid"]].startswith("TP") for event in kernels)
    flows = [event for event in events if event.get("cat") == "ac2g"]
    assert flows[0]["id"] == flows[1]["id"]
    assert flows[2]["id"] == flows[3]["id"]
    assert flows[0]["id"] != flows[2]["id"]
    assert sum(event.get("cat") == "client" for event in events) == len(client)
    host = next(event for event in events if event.get("cat") == "client")
    assert host["ts"] == 210 and host["pid"] not in {event["pid"] for event in kernels}
    assert summary["ranks"][1]["phases"]["DECODE"]["gpu_kernel_us"] == 21
    assert summary["ranks"][1]["unattributed_gpu_kernels"] == 0
    assert summary["ranks"][1]["python_function_events_filtered"] == 1
    assert not any(event.get("cat") == "python_function" for event in events)
    assert (tmp_path / "operators.csv").exists()


@pytest.mark.parametrize("failure", ("missing_rank", "cpu_only", "decode_coverage", "decode_token_coverage", "missing_clock", "duplicate_rank"))
def test_merge_rejects_incomplete_capture(tmp_path, failure):
    path = rank_trace(tmp_path, 0, kernels=failure != "cpu_only")
    if failure == "missing_clock":
        trace = read_trace(path)
        del trace["baseTimeNanoseconds"]
        with gzip.open(path, "wt") as output:
            json.dump(trace, output)
    with pytest.raises(ValueError):
        merge_profiles([path, path] if failure == "duplicate_rank" else [path], tmp_path / "merged.json.gz", expected_ranks=2 if failure == "missing_rank" else 1, expected_decode_steps=2 if failure == "decode_coverage" else 1, expected_decode_token_rows=2 if failure == "decode_token_coverage" else 1)
    assert not (tmp_path / "merged.json.gz").exists()


def test_merge_mono_only_keeps_only_monokernel_events(tmp_path):
    from sgl_amd_mono.common.profile_trace import is_mono_event

    # The rank_trace helper has no fused kernels; add mono-style events to rank 0.
    paths = [rank_trace(tmp_path, rank) for rank in range(2)]
    trace = read_trace(paths[0])
    trace["traceEvents"].extend([
        {"ph": "X", "cat": "kernel", "name": "gdn_attention(GDNArguments)", "pid": 1, "tid": 0, "ts": 220, "dur": 12, "args": {"correlation": 43}},
        {"ph": "X", "cat": "kernel", "name": "decode_entry(EntryArguments)", "pid": 1, "tid": 0, "ts": 205, "dur": 5, "args": {"correlation": 44}},
        {"ph": "X", "cat": "user_annotation", "name": "mono/layer.00/gdn", "pid": 2, "tid": 3, "ts": 200, "dur": 50},
        {"ph": "X", "cat": "user_annotation", "name": "module/model.layers.0:GDN", "pid": 2, "tid": 3, "ts": 200, "dur": 50},
        {"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "pid": 2, "tid": 3, "ts": 205, "dur": 2, "args": {"correlation": 43}},
    ])
    with gzip.open(paths[0], "wt") as output:
        json.dump(trace, output)
    host = tmp_path / "host"
    host.mkdir()
    (host / "host-1.jsonl").write_text(json.dumps({"ph": "X", "cat": "frontend", "name": "_tokenize_texts", "pid": 1, "tid": 0, "ts": 1000000, "dur": 5}) + "\n")
    client = [{"ph": "X", "cat": "client", "name": "HTTP", "pid": 1, "tid": 0, "ts": 1000210, "dur": 20}]
    summary = merge_profiles(paths, tmp_path / "mono.json.gz", host, client_events=client, expected_ranks=2, expected_decode_steps=1, mono_only=True)
    events = read_trace(tmp_path / "mono.json.gz")["traceEvents"]
    timed = [event for event in events if event.get("ph") == "X"]
    categories = {event.get("cat") for event in timed}
    # Only mono-related categories survive: fused kernels + inference/ step markers; no host/client/aten events.
    # (ph=="M" process_name metadata events are still emitted for Perfetto.)
    assert categories == {"kernel", "user_annotation"}
    names = {event["name"] for event in timed}
    assert {"gdn_attention(GDNArguments)", "decode_entry(EntryArguments)", "mono/layer.00/gdn",
            "inference/EXTEND/step=1/batch=1", "inference/DECODE/step=2/batch=1"} <= names
    assert not any(name.startswith("module/") or name == "HTTP" or name == "_tokenize_texts" or name == "actual_gpu_kernel"
                   for name in names)
    assert summary["mono_only"] is True
    assert summary["ranks"][0]["events_kept_mono_only"] == 5  # 2 fused kernels + 3 inference/mono annotations
    assert summary["ranks"][1]["events_kept_mono_only"] == 2  # EXTEND + DECODE step markers only
    # Host ranges are still counted (for capture-completeness checks) but not exported.
    assert summary["host_ranges"] == {"_tokenize_texts": 1}
    # Validation still ran on the full traces: phase GPU totals were computed from every kernel event,
    # including the non-mono actual_gpu_kernel (20) and the mono gdn_attention (12).
    assert summary["ranks"][0]["phases"]["DECODE"]["gpu_kernel_us"] == 32
    rows = list(csv.DictReader((tmp_path / "operators.csv").open()))
    assert {row["name"] for row in rows if row["rank"] == "0"} == {"gdn_attention(GDNArguments)", "decode_entry(EntryArguments)",
                                                                   "inference/EXTEND/step=1/batch=1", "inference/DECODE/step=2/batch=1",
                                                                   "mono/layer.00/gdn"}
    assert is_mono_event({"cat": "mono_kernel_stage", "name": "mix.down"})
    assert is_mono_event({"cat": "user_annotation", "name": "inference/DECODE/step=3/batch=2"})
    assert not is_mono_event({"cat": "cpu_op", "name": "aten::mm"})


@pytest.mark.parametrize("symbol", ("void qsa_attention<true>(QSAArguments)", "qsa_attention<false>(QSAArguments)"))
def test_merge_preserves_qsa_kernel_kind_for_templated_entry(tmp_path, symbol):
    path = rank_trace(tmp_path, 0)
    trace = read_trace(path)
    next(event for event in trace["traceEvents"] if event.get("cat") == "kernel")["name"] = symbol
    with gzip.open(path, "wt") as output:
        json.dump(trace, output)
    merged = tmp_path / "mono.json.gz"
    merge_profiles([path], merged, expected_ranks=1, expected_decode_steps=1, mono_only=True)
    kernel = next(event for event in read_trace(merged)["traceEvents"] if event.get("cat") == "kernel")
    assert kernel["name"] == "qsa_attention(QSAArguments)"
    assert kernel["args"]["kernel_symbol"] == symbol


@pytest.mark.parametrize(
    "post_symbol",
    ("post_attention(PostArguments)", "post_attention_verify(PostArguments)", "post_attention_decode_multi(PostArguments)"),
)
def test_device_stages_align_to_fused_torch_kernels(post_symbol):
    kernels = [
        {"ph": "X", "cat": "kernel", "name": "decode_entry(EntryArguments)", "pid": 1, "tid": 10, "ts": 100, "dur": 10, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "gdn_attention(GDNArguments)", "pid": 1, "tid": 10, "ts": 120, "dur": 20, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": post_symbol, "pid": 1, "tid": 10, "ts": 145, "dur": 30, "args": {"correlation": 3}},
        {"ph": "X", "cat": "kernel", "name": "decode_tail(TailArguments)", "pid": 1, "tid": 10, "ts": 180, "dur": 22, "args": {"correlation": 4}},
    ]
    stage_spans = [
        {"ph": "X", "cat": "stage", "name": "step 1", "pid": 0, "tid": 1, "ts": 0, "dur": 100, "args": {"depth": 0}},
        {"ph": "X", "cat": "stage", "name": "entry", "pid": 0, "tid": 1, "ts": 0, "dur": 5, "args": {"depth": 2}},
        {"ph": "X", "cat": "stage", "name": "embed lookup", "pid": 0, "tid": 1, "ts": 0, "dur": 4, "args": {"depth": 3}},
        {"ph": "X", "cat": "stage", "name": "layer 0 gdn", "pid": 0, "tid": 1, "ts": 20, "dur": 30, "args": {"depth": 1}},
        {"ph": "X", "cat": "stage", "name": "gdn", "pid": 0, "tid": 1, "ts": 20, "dur": 20, "args": {"depth": 2}},
        {"ph": "X", "cat": "stage", "name": "mix.down", "pid": 0, "tid": 1, "ts": 21, "dur": 3, "args": {"depth": 3}},
        {"ph": "X", "cat": "stage", "name": "mix.down / block 0 grid wait", "pid": 0, "tid": 1, "ts": 24, "dur": 2, "args": {"depth": 4}},
        {"ph": "X", "cat": "stage", "name": "layer 0 gdn+post", "pid": 0, "tid": 1, "ts": 45, "dur": 30, "args": {"depth": 2}},
        {"ph": "X", "cat": "stage", "name": "tail", "pid": 0, "tid": 1, "ts": 80, "dur": 20, "args": {"depth": 2}},
    ]
    second_step = [
        {**event, "name": "step 2" if event["name"] == "step 1" else event["name"],
         "ts": event["ts"] + 100}
        for event in stage_spans
    ]
    embedded, summary = _embed_device_stage_events(
        kernels + [{**event, "ts": event["ts"] + 100} for event in kernels],
        {"traceEvents": stage_spans + second_step}, rank=0,
    )
    entry = next(event for event in embedded if event["name"] == "entry")
    segment = next(event for event in embedded if event["name"] == "layer 00 gdn / mix.down")
    wait = next(event for event in embedded if event["name"] == "layer 00 gdn / mix.down / block 0 grid wait")
    assert entry["ts"] == 100 and entry["dur"] == 10 and entry["tid"] == 10
    assert segment["ts"] == 121 and segment["dur"] == 5 and segment["args"]["kernel_correlation"] == 2
    assert segment["args"]["block0_compute_us"] == 3 and segment["args"]["block0_wait_us"] == 2
    assert wait["ts"] == 124 and wait["dur"] == 2 and wait["tid"] == 10
    assert wait["cat"] == "mono_kernel_stage" and wait["args"]["depth"] == 4
    assert summary == {"steps": 2, "launches": 8, "spans": len(stage_spans) * 2, "pid": 1, "tid": 10,
                       "max_launch_start_error_us": 0}


def test_merge_embeds_device_stages_on_named_tracks(tmp_path):
    fused = [
        ("decode_entry(EntryArguments)", 210, 10),
        ("gdn_attention(GDNArguments)", 230, 20),
        ("post_attention(PostArguments)", 255, 30),
        ("decode_tail(TailArguments)", 290, 22),
    ]
    stage_spans = [
        {"ph": "X", "cat": "stage", "name": "step 1", "pid": 0, "tid": 1, "ts": 0, "dur": 100, "args": {"depth": 0}},
        {"ph": "X", "cat": "stage", "name": "entry", "pid": 0, "tid": 1, "ts": 0, "dur": 5, "args": {"depth": 2}},
        {"ph": "X", "cat": "stage", "name": "embed lookup", "pid": 0, "tid": 1, "ts": 0, "dur": 4, "args": {"depth": 3}},
        {"ph": "X", "cat": "stage", "name": "layer 0 gdn", "pid": 0, "tid": 1, "ts": 20, "dur": 30, "args": {"depth": 1}},
        {"ph": "X", "cat": "stage", "name": "gdn", "pid": 0, "tid": 1, "ts": 20, "dur": 20, "args": {"depth": 2}},
        {"ph": "X", "cat": "stage", "name": "mix.down", "pid": 0, "tid": 1, "ts": 21, "dur": 3, "args": {"depth": 3}},
        {"ph": "X", "cat": "stage", "name": "mix.down / block 0 grid wait", "pid": 0, "tid": 1, "ts": 24, "dur": 2, "args": {"depth": 4}},
        {"ph": "X", "cat": "stage", "name": "layer 0 gdn+post", "pid": 0, "tid": 1, "ts": 45, "dur": 30, "args": {"depth": 2}},
        {"ph": "X", "cat": "stage", "name": "tail", "pid": 0, "tid": 1, "ts": 80, "dur": 20, "args": {"depth": 2}},
    ]
    second_step = [
        {**event, "name": "step 2" if event["name"] == "step 1" else event["name"],
         "ts": event["ts"] + 100}
        for event in stage_spans
    ]
    paths = []
    for rank in range(2):
        path = rank_trace(tmp_path, rank)
        trace = read_trace(path)
        trace["traceEvents"].extend(
            {"ph": "X", "cat": "kernel", "name": name, "pid": 1, "tid": 10, "ts": ts, "dur": dur, "args": {"correlation": index}}
            for index, (name, ts, dur) in enumerate(fused + [(name, ts + 100, dur) for name, ts, dur in fused])
        )
        with gzip.open(path, "wt") as output:
            json.dump(trace, output)
        with (tmp_path / f"stage-timing-decode-rank-{rank}.json").open("w") as output:
            json.dump({"traceEvents": stage_spans + second_step}, output)
        paths.append(path)

    compute_only = merge_profiles(paths, tmp_path / "compute.json.gz", expected_ranks=2, expected_decode_steps=1,
                                  device_stage_directory=tmp_path)
    compute_events = read_trace(tmp_path / "compute.json.gz")["traceEvents"]
    assert not any(event.get("name", "").endswith("block 0 grid wait") for event in compute_events)
    assert not any("block 0 grid waits" in event.get("args", {}).get("name", "") for event in compute_events
                   if event.get("ph") == "M")
    assert compute_only["device_kernel_stages"]["launches"] == 16
    summary = merge_profiles(paths, tmp_path / "merged.json.gz", expected_ranks=2, expected_decode_steps=1,
                             device_stage_directory=tmp_path, keep_device_waits=True)
    events = read_trace(tmp_path / "merged.json.gz")["traceEvents"]
    entry_kernel = next(event for event in events if event.get("cat") == "kernel" and event.get("name", "").startswith("decode_entry("))
    entry_span = next(event for event in events if event.get("cat") == "mono_kernel" and event.get("name") == "entry")
    assert (entry_span["pid"], entry_span["ts"], entry_span["dur"]) == (
        entry_kernel["pid"], entry_kernel["ts"], entry_kernel["dur"])
    assert entry_span["tid"] != entry_kernel["tid"]
    track = next(event for event in events if event.get("ph") == "M" and event.get("name") == "thread_name"
                 and event.get("pid") == entry_span["pid"] and event.get("tid") == entry_span["tid"])
    assert "Monokernel internal stages / all blocks, release to release" in track["args"]["name"]
    wait_span = next(event for event in events if event.get("cat") == "mono_kernel_stage"
                     and event.get("name") == "layer 00 gdn / mix.down / block 0 grid wait")
    wait_track = next(event for event in events if event.get("ph") == "M" and event.get("name") == "thread_name"
                      and event.get("pid") == wait_span["pid"] and event.get("tid") == wait_span["tid"])
    assert wait_span["tid"] != entry_span["tid"]
    assert "block 0 grid waits" in wait_track["args"]["name"]
    assert summary["device_kernel_stages"]["ranks"] == [0, 1]
    assert summary["device_kernel_stages"]["steps"] == 2
    assert summary["device_kernel_stages"]["launches"] == 16
    assert any(event.get("cat") == "mono_kernel_stage" and event.get("name") == "layer 00 gdn / mix.down" for event in events)


def test_host_ranges_only_record_capture_window_and_preserve_async_exceptions(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_PROFILE_EVENT_DIR", str(tmp_path))
    assert host_range(lambda: 7) == 7
    assert not list(tmp_path.glob("host-*.jsonl"))
    (tmp_path / "capture.active").touch()

    async def fails():
        raise RuntimeError("tokenization failed")

    with pytest.raises(RuntimeError, match="tokenization failed"):
        asyncio.run(async_host_range(fails))
    event = json.loads(next(tmp_path.glob("host-*.jsonl")).read_text())
    assert event["args"]["failed"] and event["dur"] >= 0


def test_named_ranges_preserve_fused_object_and_model_behavior():
    class Kernel:
        def __call__(self, value):
            return value + 2

    first, second = Kernel(), Kernel()
    mark_callable(first, "mono/first")
    mark_callable(second, "mono/second")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        assert first(3) == second(3) == 5
    names = {event.name for event in profile.events()}
    assert {"mono/first", "mono/second"} <= names
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    runner = SimpleNamespace(model=model, ps=SimpleNamespace(tp_rank=0))
    inputs = torch.ones(1, 2)
    before = model(inputs).detach().clone()
    state = install_model_ranges(runner)
    assert state["modules"] == 1
    assert torch.equal(model(inputs), before)
    assert install_model_ranges(runner) is state


def test_resume_refuses_to_overwrite_existing_capture(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    from profile_flash_next_serving import main

    (tmp_path / "native").mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"original": true}')
    monkeypatch.setattr(sys, "argv", ["profile", "--mode", "native", "--resume", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert manifest.read_text() == '{"original": true}'


def test_attach_requires_explicit_frontend_directory_and_single_mode(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    from profile_flash_next_serving import main

    monkeypatch.setattr(sys, "argv", ["profile", "--url", "http://127.0.0.1:30160", "--output-dir", str(tmp_path / "run")])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not (tmp_path / "run").exists()


def test_detokenizer_entry_installs_ranges_inside_a_fresh_process(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_PROFILE_EVENT_DIR", str(tmp_path))
    (tmp_path / "capture.active").touch()
    code = """
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sgl_amd_mono.common.profiling import profiled_detokenizer_process
def decode(self, value):
    return value + 1
DetokenizerManager._decode_batch_token_id_output = decode
assert profiled_detokenizer_process(lambda: DetokenizerManager._decode_batch_token_id_output(None, 41)) == 42
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90, capture_output=True)
    events = [json.loads(line) for path in tmp_path.glob("host-*.jsonl") for line in path.read_text().splitlines()]
    assert len(events) == 1 and events[0]["name"] == "decode"
