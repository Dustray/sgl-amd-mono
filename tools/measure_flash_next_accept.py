#!/usr/bin/env python3
"""A/B the MTP accept rate of the mono decode path across kernel rounding builds.

The question this answers: does restoring bit-exact reduction orders in the fused kernels
(normalize, and the router tie guard) raise `avg_spec_accept_length` back towards the
pre-split-K number, without giving up the split-K decode speed?

It launches one MTP mono server per build, replays the *same* prompts at temperature 0 through
each, and reads `avg_spec_accept_length` from `/server_info`. That counter is cumulative over
`spec_total_num_forward_ct` and is reset by `/flush_cache`, so flushing before each case makes the
reading belong to exactly that case's requests.

A build is selected by the hipcc flags handed to the kernel compile (see
`program.py:SGLANG_AMD_FLASH_HIPCC_FLAGS`), so both arms run the same source tree:

    # current build (bit-exact normalize + router tie guard) vs. the 2026-11-26/27 split-K build
    python3 tools/measure_flash_next_accept.py \
        --build exact= \
        --build split=-DFLASH_NORMALIZE_FOLDED -DFLASH_ROUTER_GUARD_DISABLE

Each `--build NAME=FLAGS` is one server launch (~4-5 min of checkpoint load each). Results land in
`bench_results/<stamp>_accept_ab/summary.{json,md}` with accept length, decode tok/s and the guard
counters, so speed and accept are read off the same run.
"""

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Natural-text prompts: accept rate is a property of how predictable the target's own output is,
# and random token ids drive the model out of distribution and compress every build's accept
# towards the same low number, which would hide the effect under test. These are fixed strings so
# every build sees byte-identical input.
PROMPTS = [
    "Explain, step by step, how a modern CPU's branch predictor works and why mispredictions are expensive.",
    "Write a short technical summary of how speculative decoding accelerates large language model inference.",
    "Describe the differences between bfloat16 and float16 for deep learning, including dynamic range and precision.",
    "What are the main trade-offs between tensor parallelism and pipeline parallelism when serving a large model?",
    "Summarize the key ideas behind mixture-of-experts routing and the load-balancing problems it creates.",
    "Explain how a GPU grid barrier differs from a block-level barrier, and when a persistent kernel needs each.",
    "Give a careful explanation of why floating point addition is not associative, with a concrete example.",
    "Describe how KV caching works during autoregressive decoding and how paged attention manages its memory.",
]


def build_prompts(model_path, length, count):
    """`count` distinct prompts of exactly `length` tokens, deterministic across builds and runs.

    Same round-trip trick as tools/profile_flash_next_serving.py: encode a repeated passage, cut to
    the token count, decode, and require the decode to re-encode to the identical ids, so the server
    really sees `length` tokens. Each prompt gets its own prefix word so the batch is not `count`
    copies of one sequence (which would make accept a single sample).
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    passage = ("A distributed inference system processes requests, maintains its key value cache, and "
               "generates one token at a time. Explain the process with concrete examples. ")
    prefixes = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
    results = []
    for index in range(count):
        prefix = f"{prefixes[index % len(prefixes)]} {index}: "
        token_ids = tokenizer.encode(prefix + passage * (length // 20 + 20), add_special_tokens=False)[:length]
        text = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
        if tokenizer.encode(text, add_special_tokens=False) != token_ids:
            raise ValueError(f"prompt of {length} tokens does not round-trip")
        results.append(text)
    return results


def prompt_count(requested, length):
    """Fewer prompts at long input lengths: prefill is O(length) and dominates the wall clock there.

    Accept itself is a per-decode-step average, so it does not need many requests to be stable; two
    is enough to keep more than one sequence in the sample.
    """
    if length <= 8192:
        return requested
    return max(2, min(requested, 131072 // length))


def request_json(url, payload=None, timeout=3600):
    """GET/POST and decode JSON, tolerating endpoints that answer in plain text.

    `/flush_cache` replies with a human-readable string, not JSON, so a strict json.loads here
    cost a full 335 GiB server load the first time this ran (2026-11-30).
    """
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"} if data else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode()
    if not body.strip():
        return {}
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return {"raw": body.strip()}


def wait_ready(url, process, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"{url}/health", timeout=3).read()
            return True
        except (urllib.error.URLError, OSError):
            time.sleep(2)
    return False


def accept_length(url):
    info = request_json(f"{url}/server_info")
    states = info.get("internal_states") or []
    for state in states:
        if "avg_spec_accept_length" in state:
            return state["avg_spec_accept_length"], info
    return None, info


def mono_state(url):
    info = request_json(f"{url}/server_info")
    states = info.get("internal_states") or []
    return [state.get("amd_flash_next_monokernel") for state in states if state.get("amd_flash_next_monokernel")]


def run_build(name, flags, args, output_dir):
    report_dir = output_dir / f"runtime_{name}"
    report_dir.mkdir(parents=True, exist_ok=True)
    server_log = output_dir / f"server_{name}.log"
    environment = dict(os.environ)
    environment.update(
        {
            "MONO_MTP": "1",
            "SGLANG_AMD_FLASH_NEXT_0518": "1",
            "SGLANG_AMD_MONO_0518": "0",
            "SGLANG_AMD_FLASH_SPEC_VERIFY": "1",
            "SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH": args.spec_verify_graph,
            # One shadow step per shape, recorded rather than fatal: the full-model logits gate is
            # known not to be reachable on this model (AGENTS), and a perf/accept run must not die
            # on it. Per-module mismatches still get recorded in the runtime json.
            "SGLANG_AMD_FLASH_SHADOW_STEPS": "1",
            "SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL": "0",
            "SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES": "1",
            "SGLANG_AMD_FLASH_REPORT_DIR": str(report_dir),
            "SGLANG_AMD_FLASH_HIPCC_FLAGS": flags,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    command = [
        "bash",
        str(ROOT / "launch_qwen_flash_next_api_monokernel.sh"),
        "--port",
        str(args.port),
        "--context-length",
        str(args.context_length),
    ]
    print(f"[{name}] launching server with hipcc flags {flags!r}", flush=True)
    with server_log.open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    url = f"http://127.0.0.1:{args.port}"
    try:
        if not wait_ready(url, process, args.ready_timeout):
            return {"build": name, "flags": flags, "error": f"server not ready; see {server_log}"}
        print(f"[{name}] ready", flush=True)
        cases = []
        failure = None
        try:
            for length in args.input_tokens:
                count = prompt_count(args.prompts, length)
                texts = PROMPTS[:count] if length == 0 else build_prompts(args.model_path, length, count)
                for repeat in range(args.repeats):
                    request_json(f"{url}/flush_cache")
                    time.sleep(2)  # the counter reset happens on the scheduler side
                    started = time.time()
                    generated = 0
                    prompt_tokens = 0
                    per_request = []
                    for prompt in texts:
                        payload = {
                            "text": prompt,
                            "sampling_params": {
                                "temperature": 0.0,
                                "max_new_tokens": args.output_tokens,
                                "ignore_eos": True,
                            },
                        }
                        result = request_json(f"{url}/generate", payload)
                        meta = result.get("meta_info") or {}
                        if "completion_tokens" not in meta:
                            raise RuntimeError(f"unexpected /generate reply: {str(result)[:300]}")
                        generated += meta["completion_tokens"]
                        prompt_tokens += meta.get("prompt_tokens") or 0
                        # Per-request accept (completion_tokens / spec_verify_ct, bonus token included).
                        # Independent of the server-wide counter and of flush timing, so the two
                        # together cross-check each other.
                        if meta.get("spec_accept_length") is not None:
                            per_request.append(meta["spec_accept_length"])
                    elapsed = time.time() - started
                    accept, _ = accept_length(url)
                    cases.append(
                        {
                            "input_tokens": length,
                            "prompts": count,
                            "repeat": repeat,
                            "accept_length": accept,
                            "accept_length_per_request": per_request,
                            "accept_length_per_request_mean": sum(per_request) / len(per_request) if per_request else None,
                            "generated_tokens": generated,
                            "prompt_tokens_total": prompt_tokens,
                            "wall_seconds": elapsed,
                            # NOTE: wall clock includes each request's prefill, so this is an
                            # end-to-end rate, not a decode rate. At long input it is dominated by
                            # prefill (100k: ~7 tok/s here vs. decode figures in the tens) and must
                            # not be compared with bench_flash_next.py's decode tok/s.
                            "output_tokens_per_second": generated / elapsed if elapsed else None,
                        }
                    )
                    speed = cases[-1]["output_tokens_per_second"]
                    print(f"[{name}] in={length} repeat {repeat}: accept_length={accept} "
                          f"per_request={cases[-1]['accept_length_per_request_mean']} tok/s={speed:.2f}", flush=True)
        except Exception as error:  # keep whatever cases did finish, and go on to the next build
            failure = f"{type(error).__name__}: {error}"
            print(f"[{name}] FAILED: {failure}", flush=True)
        except Exception as error:  # keep whatever repeats did finish, and go on to the next build
            failure = f"{type(error).__name__}: {error}"
            print(f"[{name}] FAILED: {failure}", flush=True)
        states = mono_state(url) if not failure else []

        def mean(values):
            values = [value for value in values if value is not None]
            return sum(values) / len(values) if values else None

        lengths = []
        for length in dict.fromkeys(case["input_tokens"] for case in cases):
            subset = [case for case in cases if case["input_tokens"] == length]
            lengths.append(
                {
                    "input_tokens": length,
                    "prompts": subset[0]["prompts"],
                    "prompt_tokens_total": subset[0]["prompt_tokens_total"],
                    "accept_length_mean": mean(case["accept_length"] for case in subset),
                    "accept_length_per_request_mean": mean(
                        value for case in subset for value in case["accept_length_per_request"]
                    ),
                    "output_tokens_per_second_mean": mean(case["output_tokens_per_second"] for case in subset),
                }
            )
        return {
            "build": name,
            "flags": flags,
            "cases": cases,
            "by_input_length": lengths,
            "error": failure,
            "accept_length_mean": mean(case["accept_length"] for case in cases),
            "accept_length_per_request_mean": mean(
                value for case in cases for value in case["accept_length_per_request"]
            ),
            "output_tokens_per_second_mean": mean(case["output_tokens_per_second"] for case in cases),
            "monokernel_rank0": states[0] if states else None,
        }
    finally:
        print(f"[{name}] stopping server", flush=True)
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGINT)
            process.wait(timeout=120)
        except Exception:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except Exception:
                pass
        time.sleep(20)  # let the cards drain before the next launch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="append", default=[], metavar="NAME=FLAGS",
                        help="one server launch; FLAGS go to the kernel hipcc compile (may be empty)")
    parser.add_argument("--port", type=int, default=30171)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--input-tokens", type=int, nargs="+", default=[0],
                        help="input lengths to sweep inside one server; 0 = the short built-in PROMPTS")
    parser.add_argument("--model-path", default="/public/home/panyq/yiny/modelscope/models/"
                                               "Qwen--Qwen3.8-Flash-Next/snapshots/master")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--spec-verify-graph", default="1")
    parser.add_argument("--ready-timeout", type=int, default=1800)
    parser.add_argument("--allow-busy-gpus", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    builds = []
    for entry in args.build or ["exact="]:
        name, _, flags = entry.partition("=")
        builds.append((name.strip(), flags.strip()))

    if not args.allow_busy_gpus:
        import sys

        sys.path.insert(0, str(ROOT))
        from sgl_amd_mono.common.gpus import check_gpus_idle

        check_gpus_idle(require=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or ROOT / "bench_results" / f"{stamp}_accept_ab"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"writing to {output_dir}", flush=True)

    results = []
    for name, flags in builds:
        results.append(run_build(name, flags, args, output_dir))
        (output_dir / "summary.json").write_text(json.dumps({"args": vars(args) | {"output_dir": str(output_dir)},
                                                             "results": results}, indent=2, default=str) + "\n")

    def cell(value, spec):
        return format(value, spec) if isinstance(value, (int, float)) else "n/a"

    lines = ["| build | hipcc flags | input tokens | prompts | accept (server) | accept (per request) | end-to-end tok/s | note |",
             "|---|---|---|---|---|---|---|---|"]
    for result in results:
        rows = result.get("by_input_length") or [None]
        for row in rows:
            source = row or result
            lines.append(
                f"| {result['build']} | `{result['flags'] or '(none)'}` | "
                f"{source.get('input_tokens', 'n/a') if row else 'n/a'} | "
                f"{source.get('prompts', 'n/a') if row else 'n/a'} | "
                f"{cell(source.get('accept_length_mean'), '.4f')} | "
                f"{cell(source.get('accept_length_per_request_mean'), '.4f')} | "
                f"{cell(source.get('output_tokens_per_second_mean'), '.2f')} | "
                f"{result.get('error') or ''} |"
            )
    table = "\n".join(lines)
    (output_dir / "summary.md").write_text(table + "\n")
    print("\n" + table, flush=True)


if __name__ == "__main__":
    main()
