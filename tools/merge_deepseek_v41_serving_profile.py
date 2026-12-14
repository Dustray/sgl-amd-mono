# SPDX-License-Identifier: Apache-2.0
"""Merge live DSpark dispatch, GPU launches and gfx936 K1 stages for Perfetto."""

import argparse
import csv
import json
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryFile


KERNEL = re.compile(r"attention_front_kernel(?:\s*<\s*(?:\(bool\)\s*)?(?:true|1)\s*>|I[^ ]*Lb1E)")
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
    from sgl_amd_mono.deepseek_v41.gfx936.serving_profile import BLOCKS, LAYERS, STAGES
    from sgl_amd_mono.qwen38_flash_next.gfx936.cu_timing import cu_key, cu_label

    rank = record["rank"]
    convert, clocks = clock_mapping(record)
    host_tracks = {kind: trace.track(f"CPU {kind}", rank) for kind in ("target", "draft")}
    for phase in record["host_phases"]:
        kind = phase["model"]
        trace.span(host_tracks[kind], phase["start_ns"], phase["end_ns"], phase["mode"],
                   f"{kind}_dispatch", rows=phase["rows"])
    steps = trace.track("DSpark verify rounds (K1 range)", rank)
    kernels = trace.track("K1 launches by layer", rank)
    grids = trace.track("grid (all CUs): first block start -> last block arrival", rank)
    tracks = {}
    anchors = []
    statistics_rows = []
    raw = record["verifies"]
    if [item["step"] for item in raw] != verify_steps:
        raise RuntimeError(f"Rank {rank}: K1 capture steps {[item['step'] for item in raw]} != {verify_steps}")
    for verify in raw:
        step, marks, layers = verify["step"], verify["marks"], verify["layers"]
        if sorted(meta["layer"] for meta in layers) != list(range(LAYERS)) or marks.shape != (
            LAYERS, BLOCKS, 1 + 2 * len(STAGES),
        ):
            raise RuntimeError(f"Rank {rank}, verify {step}: capture must contain all {LAYERS} K1 launches")
        first = len(anchors)
        for meta, rows in zip(layers, marks.tolist()):
            layer, tokens = meta["layer"], meta["rows"]
            if any(values[0] < 0 or values[1] <= 0 or values[1:] != sorted(values[1:]) for values in rows):
                raise RuntimeError(f"Rank {rank}, verify {step}, layer {layer}: malformed device marks")
            placements = [cu_key(row[0]) for row in rows]
            if len(set(placements)) != BLOCKS:
                raise RuntimeError(f"Rank {rank}, verify {step}, layer {layer}: expected {BLOCKS} distinct CUs")
            if not tracks:
                tracks = {unit: trace.track(cu_label(unit), cu) for unit in sorted(placements)}
            if set(placements) != tracks.keys():
                raise RuntimeError(f"Rank {rank}, verify {step}, layer {layer}: CU set changed")
            timing = [[convert(tick) for tick in row[1:]] for row in rows]
            start = min(row[0] for row in timing)
            end = max(row[-1] for row in timing)
            if anchors and start < anchors[-1][1]:
                raise RuntimeError(f"Rank {rank}: overlapping K1 launch marks")
            anchors.append((start, end))
            trace.span(kernels, start, end, f"Layer {layer:02d} K1", "k1", verify=step, layer=layer,
                       rows=tokens, matrix=int(meta["matrix"]))
            assigned = (
                [] if meta["prequantized"] else range(min(tokens, BLOCKS)),
                range(BLOCKS), sorted({(2 * token) % BLOCKS for token in range(tokens)}), range(BLOCKS),
            )
            for index, name in enumerate(STAGES):
                block_starts = [row[2 * index] for row in timing]
                block_ends = [row[2 * index + 1] for row in timing]
                active = assigned[index]
                if active:
                    stage_start = min(block_starts[block] for block in active)
                    arrival = max(block_ends[block] for block in active)
                    waits = [row[2 * index + 2] - row[2 * index + 1] for row in timing] if index < 3 else []
                    trace.span(grids, stage_start, arrival, name, "grid_stage", verify=step, layer=layer,
                               active_cus=len(active), rows=tokens)
                    statistics_rows.append({
                        "rank": rank, "verify": step, "layer": layer, "stage": name, "rows": tokens,
                        "active_cus": len(active), "compute_us": (arrival - stage_start) / 1000,
                        "median_wait_us": statistics.median(waits) / 1000 if waits else 0,
                        "max_wait_us": max(waits, default=0) / 1000,
                    })
                for block, (unit, row) in enumerate(zip(placements, timing)):
                    track = tracks[unit]
                    start, end = row[2 * index:2 * index + 2]
                    if block in active:
                        trace.span(track, start, end, name, "cu_compute", verify=step, layer=layer, block=block)
                    if index < len(STAGES) - 1:
                        trace.span(track, end, row[2 * index + 2], f"{name} / grid wait", "cu_grid_wait",
                                   verify=step, layer=layer, block=block)
        trace.span(steps, anchors[first][0], anchors[-1][1], f"Verify {step}", "verify", verify=step)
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
    deltas = []
    for rank, marks in anchors.items():
        matched = [(start, duration) for dev, _, start, duration, name, cat in operations
                   if dev == rank and cat == "HIPOPS" and KERNEL.search(name)]
        if len(matched) != len(marks):
            raise RuntimeError(f"HIP trace has {len(matched)} profiled K1 launches on GPU {rank}, expected {len(marks)}")
        for (host_start, host_end), (hip_start, duration) in zip(marks, matched):
            deltas.append((host_start + host_end - 2 * hip_start - duration) // 2)
    offset = round(statistics.median(deltas))
    residual = max(abs(delta - offset) for delta in deltas)
    if residual > 500_000:
        raise RuntimeError(f"HIP/K1 midpoint alignment differs by up to {residual / 1000:.1f} us")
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
            "matched_k1_launches": len(deltas), "max_alignment_residual_ns": residual}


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
