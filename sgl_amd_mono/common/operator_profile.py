"""Attribute GPU time to nested model ranges using HIP launch correlations."""

import csv
import re
from bisect import bisect_right
from collections import Counter, defaultdict


def operator_events(events, expected_token_steps=None, layers=45, graph_plan=None):
    if any(event.get("name", "").startswith("glm/graph/replay/") for event in events):
        from .operator_graph_profile import graph_operator_events

        return graph_operator_events(events, graph_plan, expected_token_steps, layers)
    annotations = defaultdict(list)
    layer_counts = Counter()
    positions = []
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "user_annotation":
            continue
        name = event.get("name", "")
        if not name.startswith(("glm/", "inference/")):
            continue
        annotations[(event["pid"], event["tid"])].append(event)
        match = re.fullmatch(r"glm/layer\.(\d+)", name)
        if match:
            layer_counts[int(match[1])] += 1
        if name.startswith("glm/token/position="):
            positions.append((event["ts"], int(name.rsplit("=", 1)[1])))
    steps = len(positions)
    if not steps or (
        expected_token_steps is not None and steps != expected_token_steps
    ):
        raise ValueError(
            f"GLM token range coverage mismatch: {steps} != {expected_token_steps}"
        )
    if dict(layer_counts) != {layer: steps for layer in range(layers)}:
        raise ValueError(f"Incomplete GLM per-layer ranges: {dict(layer_counts)}")
    if [position for _, position in sorted(positions)] != list(range(steps)):
        raise ValueError(
            "GLM token positions must cover one contiguous request from zero"
        )

    per_token_layers = Counter()
    for ranges in annotations.values():
        tokens = sorted(
            (
                event
                for event in ranges
                if event["name"].startswith("glm/token/position=")
            ),
            key=lambda event: event["ts"],
        )
        starts = [event["ts"] for event in tokens]
        for event in ranges:
            match = re.fullmatch(r"glm/layer\.(\d+)", event["name"])
            if not match:
                continue
            index = bisect_right(starts, event["ts"]) - 1
            if (
                index < 0
                or event["ts"] + event["dur"]
                > tokens[index]["ts"] + tokens[index]["dur"] + 0.01
            ):
                raise ValueError("GLM layer scope is outside its token step")
            position = int(tokens[index]["name"].rsplit("=", 1)[1])
            per_token_layers[(position, int(match[1]))] += 1
    if dict(per_token_layers) != {
        (position, layer): 1 for position in range(steps) for layer in range(layers)
    }:
        raise ValueError("GLM requires every layer exactly once in each token step")

    attributed, kernels, scope_counts = attribute_kernels(events, annotations)
    if not attributed or not any(
        event["args"]["phase"] == "DECODE" for event in attributed
    ):
        raise ValueError(
            "No correlated GLM decode GPU operators; CPU scopes alone are insufficient"
        )
    for layer in range(layers):
        if not any(event["args"]["layer"] == layer for event in attributed):
            raise ValueError(f"No correlated GPU kernels for GLM layer {layer}")
    tracks = {(event["pid"], event["tid"]) for event in attributed}
    metadata = [
        {
            "ph": "M",
            "name": "thread_name",
            "pid": pid,
            "tid": tid,
            "args": {"name": "GLM operators / GPU kernel time"},
        }
        for pid, tid in tracks
    ]
    return metadata + attributed, {
        "token_steps": steps,
        "layers": layers,
        "gpu_kernels": kernels,
        "attributed_gpu_kernels": len(attributed),
        "operators": len(scope_counts),
        "time_source": "GPU kernel durations; CPU launch correlation selects operator",
    }


def attribute_kernels(events, annotations=None):
    if annotations is None:
        annotations = defaultdict(list)
        for event in events:
            if (
                event.get("ph") == "X"
                and event.get("cat") == "user_annotation"
                and event.get("name", "").startswith(("glm/", "inference/"))
            ):
                annotations[(event["pid"], event["tid"])].append(event)
    runtime = {}
    external = {}
    for event in events:
        if event.get("ph") != "X":
            continue
        args = event.get("args", {})
        if "runtime" in event.get("cat", "") and "correlation" in args:
            runtime[args["correlation"]] = event
        if event.get("cat") in ("cpu_op", "user_annotation") and "External id" in args:
            external[args["External id"]] = event
    launches = defaultdict(list)
    kernels = 0
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        kernels += 1
        args = event.get("args", {})
        anchor = runtime.get(args.get("correlation"))
        cpu_anchor = external.get(args.get("External id"))
        # RCCL may launch on a worker thread without model ranges. Its external
        # CPU operator ID still identifies the initiating TP collective.
        if cpu_anchor is not None and cpu_anchor.get("args", {}).get("Collective name"):
            anchor = cpu_anchor
        elif anchor is None or (anchor["pid"], anchor["tid"]) not in annotations:
            anchor = cpu_anchor or anchor
        if anchor:
            launches[(anchor["pid"], anchor["tid"])].append((anchor, event))
    attributed = []
    scope_counts = Counter()
    for thread, pairs in launches.items():
        ranges = sorted(
            annotations[thread], key=lambda event: (event["ts"], -event["dur"])
        )
        cursor, active = 0, []
        for anchor, kernel in sorted(pairs, key=lambda pair: pair[0]["ts"]):
            now = anchor["ts"]
            while cursor < len(ranges) and ranges[cursor]["ts"] <= now:
                item = ranges[cursor]
                active = [
                    span for span in active if span["ts"] + span["dur"] > item["ts"]
                ]
                active.append(item)
                cursor += 1
            active = [span for span in active if span["ts"] + span["dur"] > now]
            names = [span["name"] for span in active]
            glm = [
                name[4:]
                for name in names
                if name.startswith("glm/") and not name.startswith("glm/token/")
            ]
            if not glm:
                continue
            phase = next(
                (name.split("/")[1] for name in names if name.startswith("inference/")),
                "UNKNOWN",
            )
            position = next(
                (
                    int(name.rsplit("=", 1)[1])
                    for name in names
                    if name.startswith("glm/token/position=")
                ),
                -1,
            )
            layer = next(
                (
                    int(name.split(".")[1])
                    for name in glm
                    if re.fullmatch(r"layer\.\d+", name)
                ),
                -1,
            )
            name = "glm/" + "/".join(glm)
            scope_counts[(phase, layer, name)] += 1
            attributed.append(
                {
                    "ph": "X",
                    "cat": "gpu_operator",
                    "name": name,
                    "pid": kernel["pid"],
                    "tid": f"glm-operators-{kernel['tid']}",
                    "ts": kernel["ts"],
                    "dur": kernel["dur"],
                    "args": {
                        "phase": phase,
                        "layer": layer,
                        "position": position,
                        "kernel": kernel["name"],
                        "correlation": kernel.get("args", {}).get("correlation"),
                    },
                }
            )
    return attributed, kernels, scope_counts


def write_gpu_operators(path, rows):
    """Aggregate GPU spans separately from inclusive CPU operator scopes."""
    groups = defaultdict(list)
    for rank, events in rows:
        for event in events:
            if event.get("cat") == "gpu_operator":
                args = event["args"]
                groups[(rank, args["phase"], args["layer"], event["name"])].append(
                    event["dur"]
                )
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "rank",
                "phase",
                "layer",
                "operator",
                "kernel_count",
                "gpu_total_us",
                "gpu_mean_us",
            )
        )
        for key, durations in sorted(groups.items()):
            writer.writerow(
                (*key, len(durations), sum(durations), sum(durations) / len(durations))
            )
