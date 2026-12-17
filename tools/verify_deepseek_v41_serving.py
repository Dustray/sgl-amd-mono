#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify ordinary and DSpark decode and time the gfx936 kernel substitutions."""

import argparse
import asyncio
import math
from datetime import datetime
from pathlib import Path

import aiohttp
import requests

from bench_deepseek_v41 import case_inputs, check_server, required_context, running_server, server_arguments, timed_wave
from bench_flash_next import ROOT, save, server_info, summarize, write_csv
from sgl_amd_mono.common.gpus import check_gpus_idle


STATE = "amd_deepseek_v41_gfx936"
PREFIX = "SGLANG_AMD_DSV41_VALIDATION_DIR"


def set_mode(directory, mode):
    # Change the validation policy between requests on all ranks at once.
    temporary = directory / "mode.tmp"
    temporary.write_text(mode + "\n")
    temporary.replace(directory / "mode")


def counters(url):
    states = server_info(url).get("internal_states", [])
    if len(states) != 8 or any(STATE not in state for state in states):
        raise RuntimeError("The verification service must expose the gfx936 hook on all eight DP ranks")
    # DP schedulers answer in completion order. Preserve rank identities
    # when taking before/after deltas, including on the profile endpoint.
    by_rank = {state[STATE].get("rank"): state[STATE] for state in states}
    if by_rank.keys() != set(range(8)):
        raise RuntimeError("Expected a distinct gfx936 counter reply from each DP rank")
    return [by_rank[rank] for rank in range(8)]


def accuracy_cases(model_path, seed=42, *, no_mtp=False):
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
    for case in cases:
        case["mtp"] = not no_mtp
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
        or meta["dp_rank"] != case["rank"] or bool(meta.get("spec_verify_ct")) != case["mtp"]
    ):
        raise RuntimeError(f"Invalid serving result on DP rank {case['rank']}: {meta}")
    return result


async def accuracy_wave(url, cases, batch_size=1):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        results = []
        for start in range(0, len(cases), batch_size):
            group = cases[start:start + batch_size]
            results.extend(await asyncio.gather(*(accuracy_request(session, url, case) for case in group)))
        return results


def run_accuracy(url, directory, mode, cases, *, batch_size=1, suffix="accuracy"):
    set_mode(directory, mode)
    results = asyncio.run(accuracy_wave(url, cases, batch_size))
    save(directory / f"{mode}-{suffix}.json", results)
    print(f"{mode}: generated on DP ranks 0–7 at batch size {batch_size}", flush=True)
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


def shadow_summary(states, layers, phase="target_verify"):
    results = []
    for rank, state in enumerate(states):
        seen = {layer for layer in range(layers) if state.get(f"K1.shadow.layer.{layer}")}
        scores = {name: state.get(f"K1.shadow.nrmse.{name}") for name in ("qkv", "q_latent", "q")}
        scores.update({name: state.get(f"K1.full.shadow.{name}.nrmse")
                       for name in ("residual", "pre", "post", "comb", "norm")})
        if phase == "target_verify":
            scores["aux"] = state.get("K1.full.shadow.aux.nrmse")
        passed = (
            all(f"K1.shadow.{name}_byte_mismatches" in state
                for name in ("swa", "compressed_kv", "index_k", "ring", "selection"))
            and not any(value for key, value in state.items()
                        if key.startswith("K1.shadow.") and key.endswith("_byte_mismatches"))
            and len(seen) == layers and state.get(f"K1.shadow.{phase}", 0) > 0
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


def check_draft(before, states, mode):
    for rank, state in enumerate(states):
        def launches(key):
            return state.get(key, 0) - before[rank].get(key, 0)

        active = launches(f"K1.{mode}.target_verify")
        idle = launches(f"K2.full.{mode}.idle_verify")
        if (active <= 0 or idle < 0 or active % 40 or idle % 40
                or launches(f"draft.attention.{mode}") != 3 * (active // 40)
                or launches(f"draft.ffn.{mode}") != 3 * ((active + idle) // 40)):
            raise RuntimeError(f"Incomplete BS1 DSpark {mode} coverage on rank {rank}")
        if mode == "shadow" and any(state.get(f"draft.{key}") != 0 for key in (
            "attention.shadow.swa_byte_mismatches", "attention.shadow.bit_mismatches",
            "ffn.shadow.bit_mismatches", "attention.shadow.nrmse", "ffn.shadow.nrmse",
        )):
            raise RuntimeError(f"DSpark shadow mismatch on rank {rank}. See shadow-audit.json")


def run_performance(args, url, directory, mode):
    set_mode(directory, mode)
    summaries = []
    for input_len, output_len in ((128, 32), (512, 64)):
        ids = case_inputs(args.model_path, input_len, 1, args.seed)[0]
        for _ in range(args.warmups):
            asyncio.run(timed_wave(url, ids, output_len, rank=0, no_mtp=args.no_mtp))
        before = counters(url)
        samples = [asyncio.run(timed_wave(url, ids, output_len, rank=0, no_mtp=args.no_mtp)) for _ in range(args.repeats)]
        after = counters(url)

        def launches(stage):
            phase = "decode" if args.no_mtp else "target_verify"
            key = f"{stage}.candidate.{phase}"
            return sum(b.get(key, 0) - a.get(key, 0) for a, b in zip(before, after))

        k1, k2 = launches("K1"), launches("K2.full")
        if k1 != k2 or k1 % 40 or (k1 > 0) != (mode == "candidate"):
            raise RuntimeError(f"Unexpected K1/K2 serving coverage in {mode} at {input_len}→{output_len}")
        summary = summarize((1, input_len, output_len), samples)
        summaries.append(summary | {"samples": samples, "k1_launches": k1, "full_k2_launches": k2})
        save(directory / f"{mode}-benchmark.json", {"cases": summaries})
        print(f"{mode}: {input_len}→{output_len}, {summary['decode_tps']['mean']:.2f} tok/s", flush=True)
    write_csv(directory / f"{mode}-benchmark.csv", summaries, "deepseek_v41", mode)
    return summaries


def verify(args, url, directory):
    info = server_info(url)
    phase = "decode" if args.no_mtp else "target_verify"
    check_server(info, args.model_path, 896, 16, args.batch_size, no_mtp=args.no_mtp)
    save(directory / "server_info.json", info)
    before = counters(url)
    cases = accuracy_cases(args.model_path, args.seed, no_mtp=args.no_mtp)
    save(directory / "accuracy-inputs.json", cases)
    native = run_accuracy(url, directory, "native", cases, batch_size=args.batch_size)
    native_repeat = run_accuracy(url, directory, "native", cases, batch_size=args.batch_size, suffix="repeat")
    native_chat = verify_chat(url, directory, "native", info["served_model_name"])
    baseline_perf = run_performance(args, url, directory, "native")

    run_accuracy(url, directory, "shadow", cases, batch_size=args.batch_size)
    states = counters(url)
    audit = shadow_summary(states, layers=40, phase=phase)
    save(directory / "shadow-audit.json", audit)
    if not args.no_mtp and args.batch_size == 1:
        check_draft(before, states, "shadow")
    if not all(item["passed"] for item in audit):
        raise RuntimeError("K1 shadow verification failed. See shadow-audit.json")
    for item in audit:
        state = item["counters"]
        seen = all(state.get(f"K2.full.shadow.layer.{i}") for i in range(40))
        errors = [state.get(f"K2.full.shadow.{name}.nrmse", float("inf"))
                  for name in ("mla", "attention", "ffn_input", "residual", "moe", "pre", "post", "comb",
                               "shared_same_input", "moe_same_input", "route_weights", "materialized")]
        if (not seen or not state.get(f"K2.full.shadow.{phase}")
                or state.get("K2.full.shadow.route_id_mismatches") != 0
                or any(error is None or not math.isfinite(error) or error > 0.01 for error in errors)):
            raise RuntimeError(f"Full K2 shadow failed on rank {item['rank']}. See shadow-audit.json")

    candidate = run_accuracy(url, directory, "candidate", cases, batch_size=args.batch_size)
    candidate_chat = verify_chat(url, directory, "candidate", info["served_model_name"])
    coverage = counters(url)
    if not args.no_mtp and args.batch_size == 1:
        check_draft(before, coverage, "candidate")
    for rank, state in enumerate(coverage):
        k1 = state.get(f"K1.candidate.{phase}", 0)
        if not k1 or k1 % 40 or k1 != state.get(f"K2.full.candidate.{phase}") or not all(
            state.get(f"{stage}.candidate.layer.{i}") for stage in ("K1", "K2.full") for i in range(40)
        ):
            raise RuntimeError(f"Incomplete K1/K2 coverage on rank {rank}")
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
         "k1_launches": b["k1_launches"], "full_k2_launches": b["full_k2_launches"],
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
    parser.add_argument("--batch-size", type=int, choices=range(1, 9), default=1,
                        help="simultaneous accuracy requests across eight pinned ranks (timing uses BS1)")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1 or (args.url and args.output_dir is None):
        parser.error("Require positive warmup/repeat counts and --output-dir with --url")
    minimum = required_context(896, 16)
    if not args.url and args.context_length < minimum:
        parser.error(f"The accuracy cases require at least {minimum} context tokens")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = (args.output_dir or ROOT / "monokernel_reports" / f"deepseek_v41_e2e_{stamp}").resolve()
    directory.mkdir(parents=True, exist_ok=bool(args.url))
    try:
        if args.url:
            passed = verify(args, args.url.rstrip("/"), directory)
        else:
            check_gpus_idle(require=not args.allow_busy_gpus)
            set_mode(directory, "native")
            with running_server(args, directory, environment_overrides={PREFIX: str(directory)}) as url:
                passed = verify(args, url, directory)
    finally:
        set_mode(directory, "native")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
