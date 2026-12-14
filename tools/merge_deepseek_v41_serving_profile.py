# SPDX-License-Identifier: Apache-2.0
"""Merge live DSpark dispatch, GPU launches and gfx936 K1/K2 stages for Perfetto."""

import argparse
import csv
import json
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryFile


KERNEL = re.compile(r"attention_front_kernel(?:\s*<\s*(?:\(bool\)\s*)?(?:true|1)\s*[,>]|ILb1E)")
DEVICE_STREAM = re.compile(r"Device(\d+)/Stream(\d+)")
GPU_QUERY = """
SELECT s.ts, s.dur, s.name, s.category, t.name AS track
FROM slice s JOIN track t ON s.track_id = t.id
WHERE s.category IN ('HIPOPS', 'HIPCOPY') AND t.name GLOB '*Device*/Stream*' AND s.dur > 0
ORDER BY s.ts, s.id
"""


class Trace:
    def __init__(self, origin):
        from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import TrackEvent
        from perfetto.trace_builder.proto_builder import TraceProtoBuilder

        self.origin = origin
        self.types = TrackEvent
        self.builder = TraceProtoBuilder()
        self.tracks = 0
        self.counts = Counter()

    def _descriptor(self):
        self.tracks += 1
        desc = self.builder.add_packet().track_descriptor
        desc.uuid = self.tracks
        return desc

    def process(self, name, pid):
        desc = self._descriptor()
        desc.process.pid = pid
        desc.process.process_name = name

    def track(self, name, pid):
        desc = self._descriptor()
        desc.thread.pid = pid
        desc.thread.tid = 1000 + desc.uuid
        desc.thread.thread_name = name
        return desc.uuid

    def event(self, track, ts, kind):
        packet = self.builder.add_packet()
        packet.trusted_packet_sequence_id = 1
        packet.timestamp = ts - self.origin
        event = packet.track_event
        event.track_uuid = track
        event.type = kind
        return event

    def span(self, track, start, end, title, category, **details):
        if end <= start:
            return
        event = self.event(track, start, self.types.TYPE_SLICE_BEGIN)
        event.name = title
        event.categories.append(category)
        for key, value in details.items():
            event.debug_annotations.add(name=key, int_value=value)
        self.event(track, end, self.types.TYPE_SLICE_END)
        self.counts[category] += 1


def clock_mapping(record):
    first, last = record["clock_before"], record["clock_after"]
    duration = (last[0] + last[1] - first[0] - first[1]) / 2
    ticks = last[2] - first[2]
    if ticks <= 0 or duration <= 0:
        raise ValueError(f"Invalid device clock anchors for rank {record['rank']}")
    scale = duration / ticks
    nominal = 1_000_000 / record["clock_khz"]
    if abs(scale / nominal - 1) > 0.01:
        raise ValueError(f"Device clock rate for rank {record['rank']} differs from {nominal:.3f} ns/tick")
    midpoint = (first[0] + first[1]) // 2
    return (
        lambda tick: midpoint + round((tick - first[2]) * scale),
        {"ns_per_tick": scale, "max_anchor_half_width_ns": max(first[1] - first[0], last[1] - last[0]) // 2},
    )


def _render_rank(trace, record, verify_steps, *, cu):
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import BLOCKS, DENSE_STAGES, EXPERT_STAGES, LAYERS, STAGES
    from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import cu_key, cu_label

    rank = record["rank"]
    convert, clocks = clock_mapping(record)
    host_tracks = {kind: trace.track(f"CPU {kind}", rank) for kind in ("target", "draft")}
    for phase in record["host_phases"]:
        kind = phase["model"]
        trace.span(host_tracks[kind], phase["start_ns"], phase["end_ns"], phase["mode"],
                   f"{kind}_dispatch", rows=phase["rows"])
    steps = trace.track("DSpark verify rounds", rank)
    kernels = {"k1": trace.track("K1 launches by layer", rank)}
    if any("expert_marks" in verify for verify in record["verifies"]):
        kernels["k2"] = trace.track("K2 expert launches by layer", rank)
    labels = {"k1": "K1", "k2": "K2 experts", "output": "K2 attention output", "shared": "K2 shared expert", "full": "K2"}
    for name in DENSE_STAGES:
        if any(name in verify.get("dense", {}) for verify in record["verifies"]):
            kernels[name] = trace.track(f"{labels[name]} launches by layer", rank)
    grids = trace.track("grid (all CUs): first block start -> last block arrival", rank)
    tracks = {}
    anchors = []
    statistics_rows = []
    raw = record["verifies"]
    if [item["step"] for item in raw] != verify_steps:
        raise RuntimeError(f"Rank {rank}: K1 capture steps {[item['step'] for item in raw]} != {verify_steps}")
    last_launch = None
    joint_stages = ("Build expert work list / shared INT8 quantization", "Routed + shared gate/up and SwiGLU",
                    "Routed + shared activation INT8 quantization", "Routed + shared down projection")

    def render_kernel(rows, active_by_stage, stage_names, kind, step, layer, tokens, **details):
        nonlocal last_launch
        if any(values[0] < 0 or values[1] <= 0 or values[1:] != sorted(values[1:]) for values in rows):
            raise RuntimeError(f"Rank {rank}, verify {step}, layer {layer}: malformed {kind} device marks")
        placements = [cu_key(row[0] & 0xffffffff) for row in rows]
        if len(set(placements)) != BLOCKS:
            raise RuntimeError(f"Rank {rank}, verify {step}, layer {layer}: expected {BLOCKS} distinct CUs")
        if not tracks:
            tracks.update((unit, trace.track(cu_label(unit), cu)) for unit in sorted(placements))
        if set(placements) != tracks.keys():
            raise RuntimeError(f"Rank {rank}, verify {step}, layer {layer}: CU set changed")
        timing = [[convert(tick) for tick in row[1:]] for row in rows]
        start = min(row[0] for row in timing)
        end = max(row[-1] for row in timing)
        if last_launch is not None and start < last_launch:
            raise RuntimeError(f"Rank {rank}: overlapping cooperative launch marks")
        last_launch = end
        title = "K2 routed + shared experts" if details.get("shared") else labels[kind]
        trace.span(kernels[kind], start, end, f"Layer {layer:02d} {title}", kind,
                   verify=step, layer=layer, rows=tokens, **details)
        fused_swa = bool(details.get("fused_swa"))
        for index, (name, active) in enumerate(zip(stage_names, active_by_stage)):
            if fused_swa and index == 2:
                name += " / SWA KV store"
            if fused_swa and index == 3:
                name += " + query RoPE"
            sync = index + 1 < len(stage_names)
            if active:
                stage_start = min(timing[block][2 * index] for block in active)
                arrival = max(timing[block][2 * index + 1] for block in active)
                waits = [row[2 * index + 2] - row[2 * index + 1] for row in timing] if sync else []
                trace.span(grids, stage_start, arrival, name, "grid_stage", verify=step, layer=layer,
                           active_cus=len(active), rows=tokens)
                statistics_rows.append({
                    "rank": rank, "verify": step, "layer": layer, "stage": name, "rows": tokens,
                    "active_cus": len(active), "compute_us": (arrival - stage_start) / 1000,
                    "median_wait_us": statistics.median(waits) / 1000 if waits else 0,
                    "max_wait_us": max(waits, default=0) / 1000,
                })
            for block, (unit, row) in enumerate(zip(placements, timing)):
                begin, finish = row[2 * index:2 * index + 2]
                title = "KV norm, RoPE + SWA store" if fused_swa and index == 2 and block % 2 else name
                if block in active:
                    trace.span(tracks[unit], begin, finish, title, "cu_compute", verify=step, layer=layer, block=block)
                if sync:
                    trace.span(tracks[unit], finish, row[2 * index + 2], f"{name} / grid wait", "cu_grid_wait",
                               verify=step, layer=layer, block=block)
        return start, end

    for verify in raw:
        step, marks, layers = verify["step"], verify["marks"], verify["layers"]
        if sorted(meta["layer"] for meta in layers) != list(range(LAYERS)) or marks.shape != (
            LAYERS, BLOCKS, 1 + 2 * len(STAGES),
        ):
            raise RuntimeError(f"Rank {rank}, verify {step}: capture must contain all {LAYERS} K1 launches")
        expert_by_layer = {}
        expert_with_shared = set(verify.get("expert_with_shared", ()))
        if "expert_marks" in verify:
            expert_marks = verify["expert_marks"]
            expert_layers = verify["expert_layers"]
            width = 1 + 2 * len(EXPERT_STAGES)
            if sorted(expert_layers) != list(range(LAYERS)) or expert_marks.shape != (LAYERS, BLOCKS * (width + 1)):
                raise RuntimeError(f"Rank {rank}, verify {step}: capture must contain all {LAYERS} K2 expert launches")
            for layer, marks_per_layer in zip(expert_layers, expert_marks):
                rows = marks_per_layer[:BLOCKS * width].view(BLOCKS, width).tolist()
                expert_by_layer[layer] = rows, marks_per_layer[BLOCKS * width:].tolist()
        dense_by_layer = {}
        for name, dense in verify.get("dense", {}).items():
            names = DENSE_STAGES[name]
            if sorted(meta["layer"] for meta in dense["layers"]) != list(range(LAYERS)) or dense["marks"].shape != (
                LAYERS, BLOCKS, 1 + 2 * len(names),
            ):
                raise RuntimeError(f"Rank {rank}, verify {step}: incomplete {name} launches")
            dense_by_layer[name] = {meta["layer"]: (meta, rows)
                                    for meta, rows in zip(dense["layers"], dense["marks"].tolist())}
        first = len(anchors)
        for meta, rows in zip(layers, marks.tolist()):
            layer, tokens = meta["layer"], meta["rows"]
            fused_swa = meta.get("fused_swa", False)
            norm_blocks = (2 * token + op for token in range(tokens) for op in range(2 if fused_swa else 1))
            assigned = (
                [] if meta["prequantized"] else range(min(tokens, BLOCKS)),
                range(BLOCKS), sorted({block % BLOCKS for block in norm_blocks}), range(BLOCKS),
            )
            anchors.append(render_kernel(rows, assigned, STAGES, "k1", step, layer, tokens,
                                         matrix=int(meta["matrix"]), fused_swa=int(fused_swa)))
            for name, entries in dense_by_layer.items():
                dense_meta, dense_rows = entries[layer]
                size = dense_meta["rows"]
                if name == "output":
                    active = (range(min(BLOCKS, size * 64)) if dense_meta["rope"] else (),
                              range(BLOCKS) if dense_meta["wo_a"] else (), range(size), range(BLOCKS))
                elif name == "full":
                    stage_count = len(DENSE_STAGES[name])
                    flags = [row[0] >> 32 for row in dense_rows]
                    if all(bits & (1 << stage_count) for bits in flags):
                        active = tuple([block for block, bits in enumerate(flags) if bits & (1 << stage)]
                                       for stage in range(stage_count))
                    else:
                        active = (range(BLOCKS),) * stage_count
                else:
                    active = (() if dense_meta["prequantized"] else range(size),
                              range(72), range(size), range(BLOCKS))
                render_kernel(dense_rows, active, DENSE_STAGES[name], name, step, layer, size)
            if layer in expert_by_layer:
                expert_rows, activity = expert_by_layer[layer]
                assigned = [[block for block, bits in enumerate(activity) if bits & (1 << index)]
                            for index in range(len(EXPERT_STAGES))]
                tokens = activity[0] >> len(EXPERT_STAGES)
                shared = layer in expert_with_shared
                names = joint_stages if shared else EXPERT_STAGES
                render_kernel(expert_rows, assigned, names, "k2", step, layer, tokens, shared=int(shared))
        trace.span(steps, anchors[first][0], last_launch, f"Verify {step}", "verify", verify=step)
    return anchors, statistics_rows, clocks


def _gpu_slices(trace_processor, path):
    with TemporaryFile(mode="w+") as output:
        subprocess.run([str(trace_processor), "query", "--no-progress", "--format", "csv",
                        str(path), GPU_QUERY], stdout=output, check=True)
        output.seek(0)
        for row in csv.DictReader(output):
            match = DEVICE_STREAM.search(row["track"])
            if match:
                rank, stream = map(int, match.groups())
                yield rank, stream, int(row["ts"]), int(row["dur"]), row["name"], row["category"]


def _render_hip(trace, anchors, path, processor, until):
    operations = list(_gpu_slices(processor, path))
    pairs = []
    for rank, marks in anchors.items():
        matched = [(start, duration) for dev, _, start, duration, name, cat in operations
                   if dev == rank and cat == "HIPOPS" and KERNEL.search(name)]
        if len(matched) != len(marks):
            raise RuntimeError(f"HIP trace has {len(matched)} profiled K1 launches on GPU {rank}, expected {len(marks)}")
        for (host_start, host_end), (hip_start, duration) in zip(marks, matched):
            pairs.append((rank, host_start, host_end, hip_start, hip_start + duration))
    deltas = [(begin + end - hip_begin - hip_end) // 2 for _, begin, end, hip_begin, hip_end in pairs]
    offset = round(statistics.median(deltas))
    residual = max(abs(delta - offset) for delta in deltas)
    long_intervals = 0
    tolerance = 500_000
    for (rank, begin, end, hip_begin, hip_end), delta in zip(pairs, deltas):
        if abs(delta - offset) <= tolerance:
            continue
        # HIP can include a stall beyond the device marks. Require a matching
        # edge and keep the raw interval when it contains the instrumented work.
        start_gap = begin - (hip_begin + offset)
        end_gap = hip_end + offset - end
        if min(start_gap, end_gap) < -tolerance or min(abs(start_gap), abs(end_gap)) > tolerance:
            raise RuntimeError(f"GPU {rank}: HIP/K1 alignment differs by {abs(delta - offset) / 1000:.1f} us")
        long_intervals += 1
    streams = {}
    count = 0
    for rank, stream, start, duration, name, category in operations:
        start += offset
        if rank not in anchors or start < trace.origin or start >= until:
            continue
        key = (rank, stream)
        lanes = streams.setdefault(key, [])
        lane = next((i for i, (_, end) in enumerate(lanes) if end <= start), len(lanes))
        if lane == len(lanes):
            title = f"HIP stream {stream}" + (f" ({lane + 1})" if lane else "")
            lanes.append((trace.track(title, rank), 0))
        track, _ = lanes[lane]
        lanes[lane] = (track, start + duration)
        trace.span(track, start, start + duration, name, "hip_copy" if category == "HIPCOPY" else "hip_kernel")
        count += 1
    return {"raw_trace": Path(path).name, "operations": count, "offset_ns": offset,
            "matched_k1_launches": len(deltas), "max_alignment_residual_ns": residual,
            "k1_extended_hip_intervals": long_intervals}


def export_serving_profile(directory, ranks, steps, *, hip_trace=None, trace_processor=None):
    import torch

    from bench_flash_next import save
    from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import PID_OFFSET

    ranks = sorted(ranks)
    requests = json.loads((directory / "requests.json").read_text())
    begin = min(req["start_monotonic_ns"] for req in requests)
    end = max(req["start_monotonic_ns"] + round(req["e2e_s"] * 1e9) for req in requests)
    trace = Trace(begin - 1_000_000)
    # Use the same process groups and PID ranges as the Qwen per-CU exporter.
    for rank in ranks:
        trace.process(f"rank {rank} (device stages)", rank)
    for rank in ranks:
        trace.process(f"rank {rank} (per-CU occupancy)", PID_OFFSET + rank)

    anchors = {}
    csv_rows = []
    clocks = []
    verify_steps = None
    for rank in ranks:
        record = torch.load(directory / "runtime" / f"rank-{rank}.pt", weights_only=True, map_location="cpu")
        observed = [verify["step"] for verify in record["verifies"]]
        if record["rank"] != rank or len(observed) != steps:
            raise RuntimeError(f"Rank {rank}: expected {steps} complete verify rounds, got {observed}. "
                               f"See runtime/rank-{rank}.pt for token counts.")
        if verify_steps is None:
            verify_steps = observed
        anchors[rank], rows, clock = _render_rank(trace, record, verify_steps, cu=PID_OFFSET + rank)
        clocks.append({"rank": rank, **clock})
        csv_rows.extend(rows)
    hip = None
    if hip_trace and trace_processor:
        hip = _render_hip(trace, anchors, hip_trace, trace_processor, end + 1_000_000)
    output = directory / "deepseek_v41_serving_per_cu.pftrace"
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(trace.builder.serialize())
    temporary.replace(output)
    with (directory / "grid-stages.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    save(directory / "trace-summary.json", {
        "trace": output.name, "verify_steps": verify_steps, "ranks": list(ranks),
        "cu_tracks": 80 * len(ranks), "tracks": trace.tracks, "k1_launches": sum(map(len, anchors.values())),
        "k2_expert_launches": trace.counts["k2"],
        "k2_output_launches": trace.counts["output"], "k2_shared_launches": trace.counts["shared"], "k2_full_launches": trace.counts["full"],
        "clock_alignment": clocks, "hip": hip, "events": trace.counts,
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--hip-trace", type=Path)
    parser.add_argument("--trace-processor", type=Path)
    args = parser.parse_args()
    if bool(args.hip_trace) != bool(args.trace_processor):
        parser.error("Supply both --hip-trace and --trace-processor to merge native GPU streams")
    settings = json.loads((args.run_dir / "runtime" / "arm.json").read_text())
    print(export_serving_profile(args.run_dir, settings["ranks"], settings["steps"],
                                 hip_trace=args.hip_trace, trace_processor=args.trace_processor))


if __name__ == "__main__":
    main()
