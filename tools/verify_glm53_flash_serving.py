#!/usr/bin/env python3
"""Exercise a running GLM gfx936 SGLang service; retain failures and responses."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from tools.run_glm53_flash_gfx936 import ROOT, save


def verify(args, report):
    deadline = time.monotonic() + args.wait_timeout
    while True:
        try:
            response = requests.get(args.url + "/health", timeout=3)
            if response.status_code == 200:
                break
        except requests.RequestException:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("GLM service did not become healthy before the deadline")
        time.sleep(2)

    def info():
        response = requests.get(args.url + "/server_info", timeout=30)
        response.raise_for_status()
        value = response.json()
        states = [
            x["amd_glm53_flash_gfx936"]
            for x in value.get("internal_states", [])
            if "amd_glm53_flash_gfx936" in x
        ]
        if not states or any(x["poisoned"] for x in states):
            raise RuntimeError(
                "Healthy service did not report an unpoisoned GLM owned-cache runtime"
            )
        return value, states

    report["server_info_before"], _ = info()
    baseline = json.loads(args.standalone_report.read_text())
    baseline_cases = baseline["cases"][:2]
    report["requests"] = []

    def generate(case):
        payload = {
            "input_ids": case["input_ids"],
            "sampling_params": {"temperature": 0, "max_new_tokens": 64},
        }
        response = requests.post(args.url + "/generate", json=payload, timeout=180)
        response.raise_for_status()
        result = response.json()
        expected = case["output_ids"]
        actual = result["output_ids"]
        if actual != expected:
            raise RuntimeError(
                f"Serving IDs differ from standalone FP8: expected {expected}, got {actual}"
            )
        if result["meta_info"].get("cached_tokens", 0):
            raise RuntimeError(
                "GLM owned-cache serving must not reuse a prefix-cache entry"
            )
        return result

    for case in baseline_cases + baseline_cases[:1]:
        report["requests"].append(generate(case))
    report["standalone_token_ids_equal"] = True
    report["reset_token_ids_equal"] = (
        report["requests"][0]["output_ids"] == report["requests"][2]["output_ids"]
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        report["queued_requests"] = list(pool.map(generate, baseline_cases))

    _, before_chunk = info()
    response = requests.post(
        args.url + "/generate",
        json={
            "input_ids": [785, 6722, 315, 9621, 374] * 20,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
        },
        timeout=180,
    )
    response.raise_for_status()
    report["chunked_prefill"] = response.json()
    _, after_chunk = info()
    if len(report["chunked_prefill"]["output_ids"]) != 8:
        raise RuntimeError(
            "Chunked prefill did not complete all eight requested tokens"
        )
    if after_chunk[0]["forward_calls"] - before_chunk[0]["forward_calls"] <= 8:
        raise RuntimeError(
            "The long-input check did not exercise multiple prefill chunks"
        )

    payload = {
        "input_ids": baseline_cases[0]["input_ids"],
        "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": 64},
    }
    events = []
    with requests.post(
        args.url + "/generate", json=payload, stream=True, timeout=180
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith(b"data: ") and line[6:] != b"[DONE]":
                events.append(json.loads(line[6:]))
    if not events or events[-1]["output_ids"] != report["requests"][0]["output_ids"]:
        raise RuntimeError("Streaming output differs from non-streaming generation")
    report["streaming"] = {"event_count": len(events), "final": events[-1]}

    response = requests.post(
        args.url + "/v1/chat/completions",
        json={
            "model": "GLM-5.3-Flash",
            "messages": [{"role": "user", "content": "只回答结果：1+1等于几？"}],
            "temperature": 0,
            "max_tokens": 64,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "low", "clear_thinking": True},
        },
        timeout=180,
    )
    response.raise_for_status()
    report["openai_chat"] = response.json()
    if "2" not in (report["openai_chat"]["choices"][0]["message"].get("content") or ""):
        raise RuntimeError("OpenAI chat did not return the arithmetic answer")

    events, content, done = [], "", False
    with requests.post(
        args.url + "/v1/chat/completions",
        json={
            "model": "GLM-5.3-Flash",
            "messages": [{"role": "user", "content": "只回答结果：1+1等于几？"}],
            "temperature": 0,
            "max_tokens": 64,
            "stream": True,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "low", "clear_thinking": True},
        },
        stream=True,
        timeout=180,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                done = True
                continue
            event = json.loads(line[6:])
            events.append(event)
            for choice in event.get("choices", []):
                content += choice.get("delta", {}).get("content") or ""
    if not done or content != report["openai_chat"]["choices"][0]["message"]["content"]:
        raise RuntimeError(
            "OpenAI streaming content differs from non-streaming content"
        )
    report["openai_streaming"] = {
        "event_count": len(events),
        "content": content,
        "done": done,
    }

    _, before = info()
    response = requests.post(
        args.url + "/generate",
        json={
            "input_ids": baseline_cases[0]["input_ids"],
            "return_logprob": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": 4},
        },
        timeout=30,
    )
    report["unsupported_request"] = {
        "status": response.status_code,
        "body": response.text,
    }
    if response.status_code != 400:
        raise RuntimeError(
            f"Unsupported logprob request should be HTTP 400, got {response.status_code}"
        )
    report["server_info_after"], after = info()
    if [x["token_steps"] for x in before] != [x["token_steps"] for x in after]:
        raise RuntimeError("Rejected request reached the stateful model")
    report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30253")
    parser.add_argument("--wait-timeout", type=int, default=600)
    parser.add_argument(
        "--standalone-report",
        type=Path,
        default=ROOT
        / "monokernel_reports/glm53_flash_gfx936/fp8_tp8_chat_reset/result.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"passed": False, "url": args.url, "native_accuracy_accepted": False}
    try:
        verify(args, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    print(
        json.dumps(
            {k: report[k] for k in ("passed", "url", "error") if k in report},
            ensure_ascii=False,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
