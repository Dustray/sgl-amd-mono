"""Stream fixed-token DeepSeek V4.1 requests using the repository's timing definitions."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_flash_next import make_inputs, save, server_info, wave
from sgl_amd_mono.common.gpus import gpu_usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31041")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-baseline", type=Path, help="known idle-server GPU usage JSON")
    parser.add_argument("--decode-graph", action="store_true", help="require full decode graph on the attached server")
    parser.add_argument("--case", action="append", help="batch,input,output; repeat for multiple cases")
    args = parser.parse_args()
    cases = [tuple(map(int, case.split(","))) for case in
             (args.case or ["1,64,64", "1,256,64", "1,512,64", "2,64,64", "4,64,64"])]
    assert args.repeats >= 1 and args.warmups >= 1
    info = server_info(args.url)
    assert "deepseek" in info["model_path"].lower(), info["model_path"]
    assert info["tp_size"] == 8, info["tp_size"]
    assert info["stream_interval"] == 1 and info["disable_radix_cache"]
    assert info["disable_overlap_schedule"]
    assert info["cuda_graph_backend_decode"] == ("full" if args.decode_graph else "disabled")
    assert all(len(case) == 3 and min(case) > 0 and case[2] > 1 for case in cases)
    assert max(case[0] for case in cases) <= info["max_running_requests"]
    assert max(case[1] + case[2] for case in cases) <= info["context_length"]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / "results.json").exists(), "Use a new output directory"
    save(output / "server_info_before.json", info)
    inputs = make_inputs(info["model_path"], {case[1] for case in cases}, max(case[0] for case in cases), args.seed)
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = {"complete": False, "arguments": arguments,
              "metric_definitions": {
                  "decode_tps": "batch*(output_tokens-1)/(latest_last_token-earliest_first_token); includes later admissions' prefill stalls",
                  "after_first_tokens_decode_tps": "tokens arriving strictly after every request's first token / time from latest first token to latest last token",
              },
              "input_sha256": {str(length): hashlib.sha256(json.dumps(rows).encode()).hexdigest()
                               for length, rows in inputs.items()},
              "inputs": inputs, "cases": [], "gpu_samples": []}
    save(output / "results.json", report)
    usage = gpu_usage()
    if usage is None or set(usage) != set(range(8)):
        raise RuntimeError("Cannot read all eight GPUs")
    baseline = json.loads(args.gpu_baseline.read_text()) if args.gpu_baseline else {
        str(k): v for k, v in usage.items()}
    assert set(baseline) == {str(i) for i in range(8)}
    report["gpu_baseline"] = baseline
    report["gpu_usage_before"] = usage
    save(output / "results.json", report)
    # Read while this service is idle. An outlying allocation can be another
    # job still loading weights even when its compute utilization is zero.
    if (any(v[1] > 10 for v in usage.values())
            or any(v[0] > baseline[str(k)][0] + 5 for k, v in usage.items())
            or max(v[0] for v in usage.values()) - min(v[0] for v in usage.values()) > 5):
        raise RuntimeError(f"GPUs have external load before timing: {usage}")
    stop = threading.Event()

    def sample_gpus():
        while not stop.is_set():
            usage = gpu_usage(samples=1)
            report["gpu_samples"].append({"monotonic_s": time.monotonic(), "usage": usage})
            if usage is None or set(usage) != set(range(8)):
                bad = "GPU occupancy telemetry became unavailable"
            else:
                changed = {k: v for k, v in usage.items() if v[0] > baseline[str(k)][0] + 5}
                bad = f"GPU memory grew by more than 5 percentage points: {changed}" if changed else None
            if bad and not stop.is_set():
                report["invalid_reason"] = bad
                print("INVALID RUN:", bad, flush=True)
                stop.set()
                os.kill(os.getpid(), signal.SIGINT)
                return
            stop.wait(2)

    sampler = threading.Thread(target=sample_gpus, daemon=True)
    sampler.start()
    summaries = []
    try:
        for batch, input_len, output_len in cases:
            prompts = inputs[input_len][:batch]
            label = f"B{batch} {input_len}->{output_len}"
            samples = []
            entry = {"batch": batch, "input_tokens": input_len, "output_tokens": output_len,
                     "summary": None, "samples": samples}
            report["cases"].append(entry)
            for _ in range(args.warmups):
                wave(args.url, prompts, output_len)
            for repeat in range(args.repeats):
                started = time.monotonic()
                measured = wave(args.url, prompts, output_len)
                measured["started_monotonic_s"] = started
                measured["finished_monotonic_s"] = time.monotonic()
                requests = measured["requests"]
                # Preserve the historical wave metric above; separately show
                # the interval after every request has received its first token.
                # Earlier requests can wait while the others are prefilling.
                latest_first = max(r["arrivals_s"][0] for r in requests)
                last = max(r["arrivals_s"][-1] for r in requests)
                remaining = sum(sum(t > latest_first for t in r["arrivals_s"]) for r in requests)
                measured["after_first_tokens_decode_tps"] = remaining / (last - latest_first)
                serialized = max(r["ttft_s"] for r in requests) > min(r["arrivals_s"][-1] for r in requests)
                measured["serialized"] = serialized
                assert not serialized, f"{label}: requests serialized; inspect scheduling"
                samples.append(measured)
                save(output / "results.json", report)
                print(f"{label} #{repeat + 1}: "
                      f"TTFT={statistics.fmean(r['ttft_s'] for r in requests) * 1000:.1f} ms "
                      f"TPOT={statistics.fmean(r['tpot_s'] for r in requests) * 1000:.1f} ms "
                      f"E2E={statistics.fmean(r['e2e_s'] for r in requests):.3f} s "
                      f"decode={measured['decode_tps']:.3f} tok/s "
                      f"after_all_first={measured['after_first_tokens_decode_tps']:.3f} tok/s "
                      f"output={measured['output_tps']:.3f} tok/s", flush=True)
            requests = [r for sample in samples for r in sample["requests"]]
            summary = {"batch": batch, "input_tokens": input_len, "output_tokens": output_len,
                       "repeats": args.repeats,
                       "ttft_ms": statistics.fmean(r["ttft_s"] for r in requests) * 1000,
                       "tpot_ms": statistics.fmean(r["tpot_s"] for r in requests) * 1000,
                       "e2e_s": statistics.fmean(r["e2e_s"] for r in requests),
                       "decode_tps": statistics.fmean(s["decode_tps"] for s in samples),
                       "after_first_tokens_decode_tps": statistics.fmean(s["after_first_tokens_decode_tps"] for s in samples),
                       "output_tps": statistics.fmean(s["output_tps"] for s in samples),
                       "decode_tps_stdev": statistics.stdev(s["decode_tps"] for s in samples) if len(samples) > 1 else 0}
            prefill = [r["prefill_s"] for r in requests if r["prefill_s"] is not None]
            summary["prefill_ms"] = statistics.fmean(prefill) * 1000 if prefill else None
            summaries.append(summary)
            entry["summary"] = summary
            save(output / "results.json", report)
            with (output / "summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary))
                writer.writeheader()
                writer.writerows(summaries)
        report["complete"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        stop.set()
        sampler.join(timeout=10)
        try:
            save(output / "server_info_after.json", server_info(args.url))
        except Exception as error:
            report["server_info_after_error"] = str(error)
        save(output / "results.json", report)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
