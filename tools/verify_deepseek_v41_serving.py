#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify DeepSeek V4.1 DSpark serving and time the gfx936 kernel substitutions."""

import argparse
import asyncio
import math
import os
import time
from datetime import datetime
from pathlib import Path

import aiohttp
import requests

from bench_deepseek_v41 import case_inputs, check_server, running_server, server_arguments
from bench_flash_next import ROOT, generate, save, server_info, summarize, wave_metrics, write_csv
from sgl_amd_mono.common.gpus import check_gpus_idle


STATE = "amd_deepseek_v41_gfx936"
PREFIX = "SGLANG_AMD_DSV41_VALIDATION_DIR"


def set_mode(directory, mode, *, expert=False, output=None, shared=None):
    # Change the policy between requests, for every rank at once.
    policies = {}
    if expert:
        policies["k2-mode"] = mode
    if output is not None or shared is not None:
        output_modes = {"native": "native", "shadow": f"{output}-shadow", "candidate": output}
        policies["output-mode"] = output_modes[mode] if output is not None else "native"
        if shared == "joint":
            policies["shared-mode"] = {"native": "native", "shadow": "joint-shadow", "candidate": "joint"}[mode]
        else:
            policies["shared-mode"] = mode if shared == "standalone" else "native"
    policies["mode"] = mode
    for name, policy in policies.items():
        temporary = directory / f"{name}.tmp"
        temporary.write_text(policy + "\n")
        temporary.replace(directory / name)


def counters(url):
    states = server_info(url).get("internal_states", [])
    if len(states) != 8 or any(STATE not in state for state in states):
        raise RuntimeError("The verification service must expose the gfx936 hook on all eight DP ranks")
    return [state[STATE] for state in states]


def accuracy_cases(model_path, seed=42):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    prompts = (
        "List the first ten positive integers separated by commas: 1, 2, 3,",
        "用一句话回答：地球的天然卫星叫什么？答：",
        "Python code to recursively sum a list of integers:\ndef sum_list(xs):\n",
        "The largest planet in our solar system is",
    )
    cases = [
        {"rank": rank, "ids": tokenizer.encode(text, add_special_tokens=False), "output_tokens": 16}
        for rank, text in enumerate(prompts)
    ]
    for rank, length in enumerate((128, 256, 512, 896), start=4):
        cases.append({
            "rank": rank, "ids": case_inputs(model_path, length, 1, seed)[0], "output_tokens": 16,
        })
    return cases


async def accuracy_request(session, url, case):
    async with session.post(url + "/generate", json={
        "input_ids": case["ids"], "routed_dp_rank": case["rank"], "return_logprob": True,
        "return_text_in_logprobs": False, "logprob_start_len": -1,
        "sampling_params": {
            "temperature": 0, "max_new_tokens": case["output_tokens"], "ignore_eos": True,
        },
    }) as response:
        response.raise_for_status()
        result = await response.json()
    meta = result["meta_info"]
    if (
        len(result["output_ids"]) != case["output_tokens"]
        or meta["prompt_tokens"] != len(case["ids"])
        or meta["completion_tokens"] != case["output_tokens"]
        or meta.get("cached_tokens", 0) or meta.get("num_retractions", 0)
        or meta["dp_rank"] != case["rank"] or not meta.get("spec_verify_ct")
    ):
        raise RuntimeError(f"Invalid serving result on DP rank {case['rank']}: {meta}")
    return result


async def accuracy_wave(url, cases):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        return await asyncio.gather(*(accuracy_request(session, url, case) for case in cases))


def run_accuracy(url, directory, mode, cases, *, suffix="accuracy", expert=False, output=None, shared=None):
    set_mode(directory, mode, expert=expert, output=output, shared=shared)
    results = asyncio.run(accuracy_wave(url, cases))
    save(directory / f"{mode}-{suffix}.json", results)
    print(f"{mode}: generated on DP ranks 0–7", flush=True)
    return results


def verify_chat(url, directory, mode, model):
    set_mode(directory, mode)
    response = requests.post(url + "/v1/chat/completions", json={
        "model": model,
        "messages": [{"role": "user", "content": "用一句话回答：地球的天然卫星叫什么？"}],
        "chat_template_kwargs": {"thinking": False},
        "max_completion_tokens": 32,
        "temperature": 0,
    }, timeout=300)
    response.raise_for_status()
    result = response.json()
    save(directory / f"{mode}-chat.json", result)
    choice = result["choices"][0]
    return {"content": choice["message"]["content"], "finish_reason": choice["finish_reason"]}


def shadow_summary(states, layers):
    results = []
    for rank, state in enumerate(states):
        seen = {layer for layer in range(layers) if state.get(f"K1.shadow.layer.{layer}")}
        scores = {name: state.get(f"K1.shadow.nrmse.{name}") for name in ("qkv", "q_latent", "q")}
        passed = (
            "K1.shadow.unsupported" not in state
            and state.get("K1.shadow.swa_byte_mismatches", 0) == 0
            and len(seen) == layers and state.get("K1.shadow.target_verify", 0) > 0
            and all(value is not None and math.isfinite(value) and value <= 0.005 for value in scores.values())
        )
        results.append({"rank": rank, "layers": sorted(seen), "nrmse": scores, "passed": passed, "counters": state})
    return results


def compare_outputs(reference, candidate):
    summary = []
    for rank, (a, b) in enumerate(zip(reference, candidate)):
        mismatch = next((pos for pos, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
        meta_a, meta_b = a["meta_info"], b["meta_info"]
        logp_a = meta_a.get("output_token_logprobs") or []
        logp_b = meta_b.get("output_token_logprobs") or []
        compared = [
            abs(x[0] - y[0]) for x, y in zip(logp_a[:mismatch], logp_b[:mismatch])
            if x[0] is not None and y[0] is not None and x[1] == y[1]
        ]
        summary.append({
            "rank": rank, "matching_tokens": len(a["output_ids"]) if mismatch is None else mismatch,
            "first_mismatch": mismatch, "compared_logprobs": len(compared),
            "max_logprob_delta": max(compared, default=None),
            "speculation": {key: [meta_a.get(key), meta_b.get(key)] for key in (
                "spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts",
            )},
        })
    return summary


async def timed_wave(url, ids, output_tokens, rank):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        started = time.perf_counter()
        result = await generate(session, url, ids, output_tokens, routed_dp_rank=rank)
        elapsed = time.perf_counter() - started
        if result.get("dp_rank") != rank or not result.get("spec_verify_ct"):
            raise RuntimeError(f"Timed request did not exercise DSpark on DP rank {rank}")
        return wave_metrics([result], elapsed, output_tokens)


def run_performance(args, url, directory, mode):
    set_mode(directory, mode)
    summaries = []
    for input_len, output_len in ((128, 32), (512, 64)):
        ids = case_inputs(args.model_path, input_len, 1, args.seed)[0]
        for _ in range(args.warmups):
            asyncio.run(timed_wave(url, ids, output_len, rank=0))
        before = counters(url)
        samples = [asyncio.run(timed_wave(url, ids, output_len, rank=0)) for _ in range(args.repeats)]
        after = counters(url)
        key = "K1.candidate.target_verify"
        launches = sum(state.get(key, 0) for state in after) - sum(state.get(key, 0) for state in before)
        summary = summarize((1, input_len, output_len), samples)
        summaries.append(summary | {"samples": samples, "k1_launches": launches})
        save(directory / f"{mode}-benchmark.json", {"cases": summaries})
        if (launches > 0) != (mode == "candidate") or any("K1.candidate.unsupported" in state for state in after):
            raise RuntimeError(f"Unexpected K1 serving coverage in {mode} at {input_len}→{output_len}")
        print(f"{mode}: {input_len}→{output_len}, {summary['decode_tps']['mean']:.2f} tok/s", flush=True)
    write_csv(directory / f"{mode}-benchmark.csv", summaries, "deepseek_v41", mode)
    return summaries


def verify(args, url, directory, *, expert=False, output=None, shared=None):
    info = server_info(url)
    check_server(info, args.model_path, 896, 16, 8)
    save(directory / "server_info.json", info)
    counters(url)
    cases = accuracy_cases(args.model_path, args.seed)
    save(directory / "accuracy-inputs.json", cases)
    variants = {"expert": expert, "output": output, "shared": shared}
    native = run_accuracy(url, directory, "native", cases, **variants)
    native_repeat = run_accuracy(url, directory, "native", cases, suffix="repeat")
    native_chat = verify_chat(url, directory, "native", info["served_model_name"])
    baseline_perf = run_performance(args, url, directory, "native")

    run_accuracy(url, directory, "shadow", cases, **variants)
    states = counters(url)
    audit = shadow_summary(states, layers=40)
    save(directory / "shadow-audit.json", audit)
    if not all(item["passed"] for item in audit):
        raise RuntimeError("K1 shadow verification failed. See shadow-audit.json")
    if args.full_k2:
        for item in audit:
            state = item["counters"]
            seen = all(state.get(f"K2.full.shadow.layer.{i}") for i in range(40))
            errors = [state.get(f"K2.full.shadow.{name}.nrmse", float("inf"))
                      for name in ("residual", "moe", "pre", "post", "comb")]
            if (not seen or not state.get("K2.full.shadow.target_verify")
                    or any(not math.isfinite(error) or error > 0.01 for error in errors)):
                raise RuntimeError(f"Full K2 shadow failed on rank {item['rank']}. See shadow-audit.json")
    if expert and any(
        not state.get("K2.shadow.target_verify")
        or not state.get("K2.shadow.active_rows") or state.get("K2.shadow.bit_mismatches") != 0
        or state.get("K2.shadow.nrmse") != 0
        or state.get("K2.shadow.unsupported") for state in states
    ):
        raise RuntimeError("K2 expert shadow verification failed. See shadow-audit.json")
    checks = {}
    if output is not None:
        checks[f"K2.output.{output}-shadow"] = 0.0 if output == "project" else 0.005
    if shared is not None:
        # Live LightOp comparisons can differ on a few BF16 values at rounding thresholds.
        checks["K2.shared.joint-shadow" if shared == "joint" else "K2.shared.shadow"] = 0.0002
    for stage, tolerance in checks.items():
        for rank, state in enumerate(states):
            score = state.get(f"{stage}.nrmse", float("inf"))
            if (not state.get(f"{stage}.target_verify") or state.get(f"{stage}.unsupported")
                    or not math.isfinite(score) or score > tolerance
                    or (tolerance == 0.0 and state.get(f"{stage}.bit_mismatches") != 0)
                    or not all(state.get(f"{stage}.layer.{layer}") for layer in range(40))):
                raise RuntimeError(f"{stage} shadow failed on rank {rank}. See shadow-audit.json")

    candidate = run_accuracy(url, directory, "candidate", cases, **variants)
    candidate_chat = verify_chat(url, directory, "candidate", info["served_model_name"])
    coverage = counters(url)
    if any(
        state.get("K1.candidate.target_verify", 0) <= 0 or "K1.candidate.unsupported" in state
        or not all(state.get(f"K1.candidate.layer.{layer}") for layer in range(40))
        for state in coverage
    ):
        raise RuntimeError(f"K1 did not cover all layers on all eight ranks: {coverage}")
    if expert and any(
        not state.get("K2.candidate.target_verify") or state.get("K2.candidate.unsupported") for state in coverage
    ):
        raise RuntimeError(f"K2 did not execute on all eight ranks: {coverage}")
    candidates = ["K2.full.candidate"] if args.full_k2 else []
    if output is not None:
        candidates.append(f"K2.output.{output}")
    if shared is not None:
        candidates.append("K2.shared.joint" if shared == "joint" else "K2.shared.candidate")
    for stage in candidates:
        if any(not state.get(f"{stage}.target_verify") or state.get(f"{stage}.unsupported") for state in coverage):
            raise RuntimeError(f"{stage} did not execute on all eight ranks: {coverage}")
    comparison = compare_outputs(native, candidate)
    repeat = compare_outputs(native, native_repeat)
    result = {"baseline_repeat": repeat, "candidate": comparison,
              "candidate_vs_repeat": compare_outputs(native_repeat, candidate), "coverage": coverage,
              "chat": {"native": native_chat, "candidate": candidate_chat}}
    save(directory / "accuracy-comparison.json", result)
    candidate_perf = run_performance(args, url, directory, "candidate")
    performance = [
        {"input_len": a["input_len"], "output_len": a["output_len"],
         "native": {key: a[key]["mean"] for key in ("ttft_s", "tpot_s", "decode_tps")},
         "candidate": {key: b[key]["mean"] for key in ("ttft_s", "tpot_s", "decode_tps")},
         "decode_tps_ratio": b["decode_tps"]["mean"] / a["decode_tps"]["mean"],
         "k1_launches": b["k1_launches"],
         "matching_output_repeats": sum(
             x["requests"][0]["output_ids"] == y["requests"][0]["output_ids"]
             for x, y in zip(a["samples"], b["samples"])
         )}
        for a, b in zip(baseline_perf, candidate_perf)
    ]
    passed = (
        all(item["first_mismatch"] is None for item in comparison)
        and candidate_chat == native_chat
        and candidate_chat["finish_reason"] == "stop"
        and "月球" in (candidate_chat["content"] or "")
    )
    save(directory / "summary.json", result | {"passed": passed, "performance": performance})
    print(f"End-to-end token comparison passed={passed}. Reports in {directory}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    server_arguments(parser)
    parser.add_argument("--url", help="attach to a server launched with SGLANG_AMD_DSV41_VALIDATION_DIR")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--k2", action="store_true", help="validate the experimental fused expert stage with K1")
    parser.add_argument("--full-k2", action="store_true", help="validate attention-to-EP-combine in one K2 launch")
    parser.add_argument("--output-projection", choices=("project", "back"))
    parser.add_argument("--shared-expert", choices=("standalone", "joint"))
    args = parser.parse_args()
    if args.full_k2 and (args.k2 or args.output_projection or args.shared_expert):
        parser.error("--full-k2 is a separate candidate from the partial K2 variants")
    if args.warmups < 1 or args.repeats < 1 or (args.url and args.output_dir is None):
        parser.error("Require positive warmup/repeat counts and --output-dir with --url")
    if not args.url and args.context_length < 896 + 16:
        parser.error("The accuracy cases require at least 912 context tokens")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = (args.output_dir or ROOT / "monokernel_reports" / f"deepseek_v41_e2e_{stamp}").resolve()
    directory.mkdir(parents=True, exist_ok=bool(args.url))
    variants = {"expert": args.k2 or args.shared_expert == "joint", "output": args.output_projection,
                "shared": args.shared_expert}
    try:
        if args.url:
            passed = verify(args, args.url.rstrip("/"), directory, **variants)
        else:
            check_gpus_idle(require=not args.allow_busy_gpus)
            set_mode(directory, "native", **variants)
            os.environ[PREFIX] = str(directory)
            overrides = {}
            if args.full_k2:
                overrides["SGLANG_AMD_DSV41_FULL_K2"] = "1"
            if variants["expert"]:
                overrides["SGLANG_AMD_DSV41_K2_VALIDATION"] = "1"
            if args.output_projection or args.shared_expert:
                overrides["SGLANG_AMD_DSV41_DENSE_VALIDATION"] = "1"
            with running_server(args, directory, environment_overrides=overrides) as url:
                passed = verify(args, url, directory, **variants)
    finally:
        set_mode(directory, "native", **variants)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
