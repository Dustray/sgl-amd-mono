#!/usr/bin/env python3
"""Draw the device-side stages inside Qwen's fused post_attention kernel."""

import argparse
import html
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


LAYER = re.compile(r"layer (\d+) (?:gdn|qsa)\+post$")


def group_of(name):
    if name.endswith((".publish", ".exchange", ".reduce", ".peer wait")) or name == "combine+publish":
        return "TP communication"
    if name.startswith("attn.") or name == "inject.add":
        return "attention and residual"
    if name.startswith("mix."):
        return "mHC"
    if name.startswith(("router", "top10 ")):
        return "routing"
    if name in ("gate+up gemv", "up combine", "silu+down gemv"):
        return "expert projections"
    return "other"


COLORS = {
    "TP communication": "#ef4444",
    "attention and residual": "#0ea5e9",
    "mHC": "#8b5cf6",
    "routing": "#f59e0b",
    "expert projections": "#22c55e",
    "other": "#64748b",
}


def load_schedule(path, occurrence):
    events = json.loads(path.read_text())["traceEvents"]
    launches = defaultdict(list)
    current = None
    for event in events:
        if event.get("ph") != "X":
            continue
        depth = event.get("args", {}).get("depth")
        if depth == 2:
            match = LAYER.fullmatch(event["name"])
            current = None
            if match:
                layer = int(match.group(1))
                current = {"layer": layer, "start_us": event["ts"], "duration_us": event["dur"], "stages": []}
                launches[layer].append(current)
        elif depth == 3 and current is not None:
            current["stages"].append({
                "name": event["name"],
                "start_us": event["ts"] - current["start_us"],
                "duration_us": event["dur"],
            })
    if set(launches) != set(range(48)):
        raise ValueError(f"Expected all 48 Qwen layers; got {sorted(launches)}")
    if any(len(launches[layer]) <= occurrence for layer in range(48)):
        raise ValueError(f"Occurrence {occurrence} is unavailable for at least one layer")
    rows = [launches[layer][occurrence] for layer in range(48)]
    for row in rows:
        stages = row["stages"]
        if len(stages) < 15 or any(item["duration_us"] <= 0 for item in stages):
            raise ValueError(f"Layer {row['layer']} has an incomplete stage capture")
        if any(item["start_us"] < -0.01 or item["start_us"] + item["duration_us"] > row["duration_us"] + 0.1 for item in stages):
            raise ValueError(f"Layer {row['layer']} has a stage outside its launch")
    return rows


def render(rows, source, occurrence):
    max_us = max(row["duration_us"] for row in rows)
    width, margin, row_height = 1400, 95, 30
    plot_width = width - margin - 25
    scale = plot_width / max_us
    lines = []
    for tick in range(0, int(max_us) + 20, 25):
        x = margin + tick * scale
        if x > width:
            break
        lines.append(f'<line x1="{x:.2f}" y1="26" x2="{x:.2f}" y2="{48 * row_height + 41}" stroke="#e3e9f0"/>')
        lines.append(f'<text x="{x:.2f}" y="18" text-anchor="middle" class="tick">{tick} µs</text>')
    by_name = defaultdict(list)
    for row in rows:
        y = 37 + row["layer"] * row_height
        lines.append(f'<text x="8" y="{y + 16}" class="label">layer {row["layer"]:02d}</text>')
        for stage in row["stages"]:
            name = stage["name"]
            by_name[name].append(stage["duration_us"])
            x = margin + stage["start_us"] * scale
            w = max(stage["duration_us"] * scale, 0.5)
            tooltip = f'layer {row["layer"]} · {name} · {stage["duration_us"]:.2f} µs · offset {stage["start_us"]:.2f} µs'
            lines.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="21" rx="1" fill="{COLORS[group_of(name)]}"><title>{html.escape(tooltip)}</title></rect>')
    summary = sorted(
        ((name, statistics.median(values), len(values)) for name, values in by_name.items()),
        key=lambda row: -row[1],
    )
    table = "".join(
        f'<tr><td>{html.escape(name)}</td><td>{duration:.2f}</td><td>{count}</td></tr>'
        for name, duration, count in summary
    )
    legend = "".join(
        f'<span><i style="background:{color}"></i>{html.escape(group)}</span>'
        for group, color in COLORS.items()
    )
    height = 48 * row_height + 49
    page = f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Qwen post_attention 内部调度</title>
<style>body{{font:15px system-ui,sans-serif;color:#183044;background:#f8fafc;margin:32px}}
.card{{background:white;border:1px solid #e2e8f0;border-radius:12px;padding:24px;margin:20px 0;overflow-x:auto}}
svg{{min-width:1400px}}.tick{{font:11px system-ui;fill:#64748b}}.label{{font:12px system-ui;fill:#334155}}
.legend span{{display:inline-flex;align-items:center;margin:4px 16px 4px 0}}.legend i{{width:14px;height:14px;border-radius:3px;margin-right:6px}}
table{{border-collapse:collapse}}th,td{{padding:6px 20px 6px 0;text-align:right;border-bottom:1px solid #e2e8f0}}th:first-child,td:first-child{{text-align:left}}</style>
<h1>Qwen · post_attention 内部算子调度</h1>
<p>TP0 的第 {occurrence + 1} 个 device-stage decode 记录。每行从该层 post_attention 启动对齐到 0 µs；色块是设备记录的全 grid 阶段时长，空白没有填充。悬停查看具体阶段。</p>
<div class="card"><div class="legend">{legend}</div><svg viewBox="0 0 {width} {height}" role="img" aria-label="48 层 post_attention 的设备阶段时间线">{''.join(lines)}</svg></div>
<div class="card"><h2>48 层阶段时长中位数</h2><table><tr><th>阶段</th><th>µs</th><th>记录数</th></tr>{table}</table>
<p>设备阶段仅覆盖标记之间的区间；未标记的尾段和空白保留在图中。</p></div>
<p>来源：<code>{html.escape(str(source))}</code></p></html>'''
    return page, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-trace", type=Path, required=True)
    parser.add_argument("--occurrence", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.occurrence < 0:
        parser.error("--occurrence must be nonnegative")
    rows = load_schedule(args.stage_trace, args.occurrence)
    page, summary = render(rows, args.stage_trace, args.occurrence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page)
    args.output.with_suffix(".json").write_text(json.dumps({
        "source": str(args.stage_trace),
        "occurrence": args.occurrence,
        "layers": len(rows),
        "median_post_us": statistics.median(row["duration_us"] for row in rows),
        "stages": [{"name": name, "median_us": duration, "count": count} for name, duration, count in summary],
    }, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
