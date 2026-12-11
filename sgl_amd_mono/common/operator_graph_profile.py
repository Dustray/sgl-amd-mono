"""Strict GPU graph replay-to-operator alignment using recorded eager plans."""

from bisect import bisect_right
from collections import defaultdict
import re


def _matches_graph_kernel(actual, spec):
    return actual == spec["kernel"]


def eager_graph_plan(events):
    """Keep the HIP launch identity and c10d collective type, not aliased ROCTracer labels."""
    from .operator_profile import operator_events

    spans, _ = operator_events(events, expected_token_steps=1)
    mapped = {
        (event["ts"], event["dur"], event["args"]["kernel"]): event
        for event in spans
        if event.get("cat") == "gpu_operator"
    }
    runtime = {
        event.get("args", {}).get("correlation"): event
        for event in events
        if "runtime" in event.get("cat", "") and "correlation" in event.get("args", {})
    }
    result = []
    for kernel in sorted(
        (
            event
            for event in events
            if event.get("cat") == "kernel" and event.get("ph") == "X"
        ),
        key=lambda event: event["ts"],
    ):
        operator = mapped.get((kernel["ts"], kernel["dur"], kernel["name"]))
        if operator is None:
            raise ValueError(
                f"Unmapped kernel in eager graph operator plan: {kernel['name']}"
            )
        spec = {
            "kernel": kernel["name"],
            "operator": operator["name"],
            "layer": operator["args"]["layer"],
        }
        for dimension in ("grid", "block"):
            shape = kernel.get("args", {}).get(dimension)
            if shape is not None:
                if (
                    not isinstance(shape, list)
                    or len(shape) != 3
                    or any(not isinstance(value, int) or value <= 0 for value in shape)
                ):
                    raise ValueError(f"Invalid eager kernel {dimension}: {shape}")
                spec[dimension] = shape
        if kernel["name"].startswith("ncclDevKernel_"):
            launch = runtime.get(kernel.get("args", {}).get("correlation"), {})
            physical = launch.get("args", {}).get("kernel")
            collective = (
                kernel.get("args", {})
                .get("Collective name", "")
                .replace("_", "")
                .lower()
            )
            if (
                not physical
                or not physical.startswith("ncclDevKernel_")
                or collective not in ("allreduce", "allgather")
            ):
                raise ValueError(
                    "NCCL graph plans require the actual HIP launch symbol and recorded collective metadata"
                )
            if (
                collective == "allreduce"
                and spec["layer"] < 0
                or collective == "allgather"
                and spec["layer"] != -1
            ):
                raise ValueError(
                    "NCCL collective metadata conflicts with the model's layer/tail scope"
                )
            role = "tp_all_reduce" if collective == "allreduce" else "tp_all_gather"
            if role not in spec["operator"]:
                spec["operator"] += "/" + role
            spec.update(
                kernel=physical,
                eager_kernel_label=kernel["name"],
                collective=collective,
            )
        result.append(spec)
    return result


def graph_operator_events(events, plan, expected_token_steps=None, layers=45):
    from .operator_profile import attribute_kernels

    if not plan or not plan.get("variants"):
        raise ValueError(
            "GLM graph profiles require the server's per-rank operator plan"
        )
    spans = [event for event in events if event.get("ph") == "X"]
    tokens = sorted(
        (
            event
            for event in spans
            if event.get("cat") == "user_annotation"
            and event.get("name", "").startswith("glm/token/position=")
        ),
        key=lambda event: event["ts"],
    )
    if (
        not tokens
        or expected_token_steps is not None
        and len(tokens) != expected_token_steps
    ):
        raise ValueError(
            f"GLM graph token coverage mismatch: {len(tokens)} != {expected_token_steps}"
        )
    if [int(event["name"].rsplit("=", 1)[1]) for event in tokens] != list(
        range(len(tokens))
    ):
        raise ValueError(
            "GLM graph token positions must cover one contiguous request from zero"
        )
    if any(
        re.fullmatch(r"glm/layer\.\d+", event.get("name", ""))
        for event in spans
        if event.get("cat") == "user_annotation"
    ):
        raise ValueError(
            "Eager layer work contaminated the graph profile; warm both variants before capture"
        )
    forwards = sorted(
        (
            event
            for event in spans
            if event.get("cat") == "user_annotation"
            and event.get("name", "").startswith("inference/")
        ),
        key=lambda event: event["ts"],
    )
    forward_starts = [event["ts"] for event in forwards]
    replay = [
        event
        for event in spans
        if event.get("cat") == "user_annotation"
        and event.get("name", "").startswith("glm/graph/replay/logits=")
    ]
    kernels = sorted(
        (event for event in spans if event.get("cat") == "kernel"),
        key=lambda event: event["ts"],
    )
    kernel_starts = [event["ts"] for event in kernels]
    mapped, _, _ = attribute_kernels(events)
    by_kernel = {
        (event["ts"], event["dur"], event["args"]["kernel"]): event for event in mapped
    }
    layer_spans = []
    covered_kernels = set()
    variants = defaultdict(int)
    generic_collectives = 0
    for position, token in enumerate(tokens):
        begin, end = token["ts"], token["ts"] + token["dur"]
        launches = [
            event
            for event in replay
            if begin <= event["ts"] and event["ts"] + event["dur"] <= end + 0.01
        ]
        if len(launches) != 1:
            raise ValueError(
                f"Expected exactly one GLM graph replay in token {position}, found {len(launches)}"
            )
        kind = launches[0]["name"].rsplit("=", 1)[1]
        expected = plan["variants"].get(kind)
        if not expected:
            raise ValueError(f"Missing operator plan for graph variant logits={kind}")
        index = bisect_right(forward_starts, begin) - 1
        if index < 0 or end > forwards[index]["ts"] + forwards[index]["dur"] + 0.01:
            raise ValueError("GLM graph token is outside its inference forward")
        phase = forwards[index]["name"].split("/")[1]
        first = bisect_right(kernel_starts, begin - 0.001)
        last = bisect_right(kernel_starts, end)
        candidates = kernels[first:last]
        anchor = next(
            (
                i
                for i, kernel in enumerate(candidates)
                if kernel["name"] == expected[0]["kernel"]
            ),
            None,
        )
        actual = [] if anchor is None else candidates[anchor : anchor + len(expected)]
        if len(actual) != len(expected):
            raise ValueError(
                f"Incomplete GPU graph replay at token {position}: {len(actual)} != {len(expected)} kernels"
            )
        by_layer = defaultdict(list)
        for offset, (kernel, spec) in enumerate(zip(actual, expected)):
            if not _matches_graph_kernel(kernel["name"], spec):
                raise ValueError(
                    f"GLM graph kernel sequence mismatch at token {position}, kernel {offset}: {kernel['name']} != {spec['kernel']}"
                )
            if kernel["ts"] + kernel["dur"] > end + 0.01:
                raise ValueError(
                    "GPU graph replay extends beyond its synchronized token scope"
                )
            generic_collectives += int(kernel["name"] != spec["kernel"])
            key = (kernel["ts"], kernel["dur"], kernel["name"])
            if key in covered_kernels:
                raise ValueError("A GPU graph kernel was assigned to two token steps")
            covered_kernels.add(key)
            event = {
                "ph": "X",
                "cat": "gpu_operator",
                "name": spec["operator"],
                "pid": kernel["pid"],
                "tid": f"glm-operators-{kernel['tid']}",
                "ts": kernel["ts"],
                "dur": kernel["dur"],
                "args": {
                    "phase": phase,
                    "position": position,
                    "layer": spec["layer"],
                    "kernel": kernel["name"],
                    "correlation": kernel.get("args", {}).get("correlation"),
                    "source": "verified graph operator plan",
                    "eager_kernel": spec.get("eager_kernel_label", spec["kernel"]),
                    "collective": spec.get("collective"),
                },
            }
            by_kernel[key] = event
            for dimension in ("grid", "block"):
                if dimension in spec:
                    event["args"][dimension] = spec[dimension]
                    event["args"]["launch_dimensions_source"] = (
                        "matched eager startup kernel"
                    )
            if spec["layer"] >= 0:
                by_layer[spec["layer"]].append(event)
        if set(by_layer) != set(range(layers)):
            raise ValueError(f"Incomplete GLM graph layer coverage in token {position}")
        for layer, items in by_layer.items():
            started = min(event["ts"] for event in items)
            finished = max(event["ts"] + event["dur"] for event in items)
            layer_spans.append(
                {
                    "ph": "X",
                    "cat": "gpu_layer",
                    "name": f"glm/layer.{layer:02d}",
                    "pid": items[0]["pid"],
                    "tid": "glm-graph-layers",
                    "ts": started,
                    "dur": finished - started,
                    "args": {
                        "phase": phase,
                        "position": position,
                        "layer": layer,
                        "source": "first-to-last actual GPU kernel span",
                    },
                }
            )
        variants[kind] += 1
    attributed = list(by_kernel.values())
    if not any(event["args"]["phase"] == "DECODE" for event in attributed):
        raise ValueError("No decoded graph GPU operators were captured")
    tracks = {(event["pid"], event["tid"]) for event in attributed + layer_spans}
    metadata = [
        {
            "ph": "M",
            "name": "thread_name",
            "pid": pid,
            "tid": tid,
            "args": {
                "name": "GLM graph layers / GPU span"
                if tid == "glm-graph-layers"
                else "GLM operators / GPU kernel time"
            },
        }
        for pid, tid in tracks
    ]
    return metadata + attributed + layer_spans, {
        "token_steps": len(tokens),
        "layers": layers,
        "gpu_kernels": len(kernels),
        "attributed_gpu_kernels": len(attributed),
        "graph_replays": len(tokens),
        "graph_variants": dict(variants),
        "graph_layer_spans": len(layer_spans),
        "generic_collective_kernels": generic_collectives,
        "operators": len({event["name"] for event in attributed}),
        "time_source": "actual GPU kernel durations; strict per-replay eager operator plan",
    }
