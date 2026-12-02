#!/usr/bin/env python3
"""Draw one Qwen decode step from real Perfetto GPU kernel start/end times."""

import argparse
import gzip
import html
import json
from collections import Counter
from pathlib import Path


COLORS = {
    "decode_entry": "#64748b",
    "ple_decode": "#8b5cf6",
    "gdn_attention": "#0ea5e9",
    "qsa_attention": "#f59e0b",
    "post_attention": "#22c55e",
    "decode_tail": "#ef4444",
}


def build_schedule(events, step):
    marker = f"inference/DECODE/step={step}/batch=1"
    scopes = {
        event["args"]["tp_rank"]: event
        for event in events
        if event.get("cat") == "user_annotation"
        and event.get("name") == marker
        and "tp_rank" in event.get("args", {})
    }
    if set(scopes) != set(range(8)):
        raise ValueError(f"Expected one {marker} scope on all eight TP ranks")
    rows = []
    for rank in range(8):
        scope = scopes[rank]
        start, end = scope["ts"], scope["ts"] + scope["dur"]
        kernels = sorted(
            (
                event
                for event in events
                if event.get("cat") == "kernel"
                and event.get("args", {}).get("tp_rank") == rank
                and start <= event.get("ts", -1)
                and event["ts"] + event.get("dur", 0) <= end
            ),
            key=lambda event: event["ts"],
        )
        names = Counter(event["name"].split("(")[0] for event in kernels)
        expected = {
            "decode_entry": 1,
            "ple_decode": 1,
            "gdn_attention": 36,
            "qsa_attention": 12,
            "post_attention": 48,
            "decode_tail": 1,
        }
        if names != expected:
            raise ValueError(f"TP{rank} kernel sequence differs: {names}")
        layer = -1
        spans = []
        for event in kernels:
            kind = event["name"].split("(")[0]
            if kind in ("gdn_attention", "qsa_attention"):
                layer += 1
            spans.append(
                {
                    "name": kind,
                    "layer": layer if kind in ("gdn_attention", "qsa_attention", "post_attention") else None,
                    "start_us": event["ts"],
                    "duration_us": event["dur"],
                }
            )
        if layer != 47:
            raise ValueError(f"TP{rank} has {layer + 1} layers")
        first, last = spans[0]["start_us"], max(
            span["start_us"] + span["duration_us"] for span in spans
        )
        active = sum(span["duration_us"] for span in spans)
        rows.append(
            {
                "rank": rank,
                "cpu_step_us": scope["dur"],
                "gpu_span_us": last - first,
                "kernel_sum_us": active,
                "inter_kernel_gap_us": last - first - active,
                "spans": spans,
            }
        )
    return rows


def render_html(rows, source, step):
    left = min(span["start_us"] for row in rows for span in row["spans"])
    right = max(
        span["start_us"] + span["duration_us"]
        for row in rows
        for span in row["spans"]
    )
    span_us = right - left
    width, margin, row_height = 1400, 80, 42
    plot_width = width - margin - 20
    scale = plot_width / span_us
    lines = []
    for tick_ms in range(0, int(span_us / 1000) + 2, 5):
        x = margin + tick_ms * 1000 * scale
        if x > width:
            break
        lines.append(f'<line x1="{x:.2f}" y1="25" x2="{x:.2f}" y2="360" stroke="#d9e2ed"/>')
        lines.append(f'<text x="{x:.2f}" y="19" text-anchor="middle" class="tick">{tick_ms} ms</text>')
    for row in rows:
        y = 39 + row["rank"] * row_height
        lines.append(f'<text x="5" y="{y + 17}" class="label">TP{row["rank"]}</text>')
        lines.append(f'<line x1="{margin}" y1="{y + 25}" x2="{width - 20}" y2="{y + 25}" stroke="#e7edf4"/>')
        for item in row["spans"]:
            x = margin + (item["start_us"] - left) * scale
            w = max(item["duration_us"] * scale, 0.5)
            kind = item["name"]
            label = f'TP{row["rank"]} {kind}'
            if item["layer"] is not None:
                label += f' layer {item["layer"]}'
            label += f' · start {(item["start_us"] - left) / 1000:.3f} ms · duration {item["duration_us"]:.1f} µs'
            lines.append(
                f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="23" rx="2" '
                f'fill="{COLORS[kind]}"><title>{html.escape(label)}</title></rect>'
            )
    table = "\n".join(
        f'<tr><td>TP{row["rank"]}</td><td>{row["cpu_step_us"]/1000:.2f}</td>'
        f'<td>{row["gpu_span_us"]/1000:.2f}</td><td>{row["kernel_sum_us"]/1000:.2f}</td>'
        f'<td>{row["inter_kernel_gap_us"]/1000:.2f}</td></tr>'
        for row in rows
    )
    legend = " ".join(
        f'<span><i style="background:{color}"></i>{name.replace("_", " ")}</span>'
        for name, color in COLORS.items()
    )
    return f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Qwen TP8 算子调度</title>
<style>body{{font:15px system-ui,sans-serif;color:#183044;background:#f8fafc;margin:32px}}
.card{{background:white;border:1px solid #e2e8f0;border-radius:12px;padding:24px;margin:20px 0;overflow-x:auto}}
svg{{min-width:1400px}}.tick{{font:12px system-ui;fill:#64748b}}.label{{font:14px system-ui;fill:#334155}}
.legend span{{display:inline-flex;align-items:center;margin:5px 17px 5px 0}}.legend i{{width:14px;height:14px;border-radius:3px;margin-right:6px}}
table{{border-collapse:collapse}}th,td{{padding:8px 18px 8px 0;text-align:right;border-bottom:1px solid #e2e8f0}}
th:first-child,td:first-child{{text-align:left}}code{{white-space:normal}}</style>
<h1>Qwen Flash Next · TP8 decode 算子调度</h1>
<p>step {step}，batch 1。每行显示 99 个 Qwen 融合 kernel；色块来自 Perfetto 原始 GPU kernel 的起点与实际持续时间，空白保留融合 kernel 之间的间隙。未绘制其他辅助 kernel。悬停查看算子和层号。</p>
<div class="card"><div class="legend">{legend}</div>
<svg viewBox="0 0 {width} 378" role="img" aria-label="八个 TP rank 的 GPU kernel 时间线">{''.join(lines)}</svg></div>
<div class="card"><h2>时间分解（ms）</h2><table><tr><th>rank</th><th>CPU step</th><th>GPU 首尾跨度</th><th>kernel 时长之和</th><th>kernel 间隙</th></tr>{table}</table>
<p>kernel 时长之和只包含图中的 99 个融合 kernel，与 CPU step 是不同口径；间隙没有填成算子时间。</p></div>
<p>来源：<code>{html.escape(str(source))}</code></p></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.trace, "rt") as source:
        events = json.load(source)["traceEvents"]
    rows = build_schedule(events, args.step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(rows, args.trace, args.step))
    summary = {
        "source": str(args.trace),
        "step": args.step,
        "kernel_timestamps": "actual_perfetto_gpu_events",
        "ranks": [{key: value for key, value in row.items() if key != "spans"} for row in rows],
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
