#!/usr/bin/env bash
# Native SGLang (no speculative/MTP, decode graph ON) serving-benchmark matrix:
# sweeps batch(concurrency) x input-len x output-len with sglang.bench_serving
# (random-ids, exact lengths) and writes one aggregated CSV at the end.
#
#   ./run_native_graph_matrix.sh                       # default matrix below
#   BATCH_SIZES="1 2 3" INPUT_LENS="512 4096" OUTPUT_LENS="128 1024" ./run_native_graph_matrix.sh
#   ATTACH=1 ./run_native_graph_matrix.sh              # use a server that is already running
#
# Notes / caps to respect:
#   * The server is sized from the sweep: max-running-requests / graph bs / mamba cache
#     all scale to max(BATCH_SIZES), so one server covers the whole matrix.
#   * The official config keeps radix cache ON, and this GDN model runs
#     mamba-radix-cache-strategy=extra_buffer with overlap ON: SGLang then needs
#     MAMBA_SLOTS_PER_REQ (measured 5, 11-22) GDN state slots PER REQUEST, and silently
#     caps max_running_requests (logs "capped to N by the mamba state cache") — with
#     bs>=2 silently serialized to bs=1. The script sizes --max-mamba-cache-size from
#     that and aborts if the cap fires anyway.
#   * KV: context-length is 40960 on the launch script, and every running request holds
#     input+output tokens, so bs*(in+out) must stay <= 40960; violating cases are skipped.
#   * num-prompts per case = bs * PROMPTS_PER_BATCH (default 4) so the concurrency
#     steady state is long enough; with bs==num-prompts the stats are queue artifacts.
#   * GPUs are shared on this host: refuses to start unless every card is idle
#     (ALLOW_BUSY_GPUS=1 to override). Loading takes ~4-5 min.
#
# Output: bench_results/<stamp>_native_graph_matrix/
#   results.jsonl   one line per case (full bench_serving result incl. server_info)
#   logs/<case>.log per-case bench_serving stdout
#   summary.csv     the aggregated table (batch,input_len,output_len,throughputs,latencies)
#   server.log      server stdout when this script launches the server
set -euo pipefail

cd "$(dirname "$0")"

QWEN_FLASH_PYTHON="${QWEN_FLASH_PYTHON:-/usr/bin/python3}"
MODEL_PATH="${QWEN_FLASH_NEXT_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master}"
PORT="${PORT:-30160}"
BASE_URL="http://127.0.0.1:${PORT}"

# Remember whether the caller chose the sweep (MODE=mono narrows the default, not an explicit
# list). Plain `[ -n ... ] && X=1` would abort the script under `set -e` when BATCH_SIZES is unset.
BATCH_SIZES_SET=0
if [ -n "${BATCH_SIZES:-}" ]; then BATCH_SIZES_SET=1; fi
BATCH_SIZES="${BATCH_SIZES:-1 2 3}"
INPUT_LENS="${INPUT_LENS:-512 2048 4096}"
OUTPUT_LENS="${OUTPUT_LENS:-128 512 1024}"
PROMPTS_PER_BATCH="${PROMPTS_PER_BATCH:-4}"
# Must match the launch script of the selected MODE; defaulted below once MODE is known
# (native/official: 40960, mono/api launcher: 262144).
ATTACH="${ATTACH:-0}"
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
# Decode engine: native = the official config (aiter MoE + FP8 KV + overlap/radix ON) via
# launch_qwen_flash_next_api_b3_official.sh; mono = the local monokernel decode (BF16 KV +
# Triton MoE + overlap/radix OFF, decode batch 1 or 2 ONLY) via
# launch_qwen_flash_next_api_monokernel.sh, which is the only launcher that sets
# SGLANG_AMD_FLASH_NEXT_0518=1 — launching the plain API script here would quietly measure
# native SGLang and label it "mono".
# With MODE=mono, MTP must stay 0 (this matrix is a no-MTP decode comparison) and BATCH_SIZES
# defaults to 1 (mono supports 1 or 2). The mamba slot guard is native-only — mono runs radix
# OFF, so it never emits "capped to".
MODE="${MODE:-native}"
# EAGLE/MTP speculative decoding: 0 = off (no-MTP baseline), 1 = on (official CSV config).
# With ATTACH=1 this only labels the run; the running server's MTP mode is whatever it was
# launched with. To actually test MTP you must launch a server with ENABLE_MTP=1 (ATTACH=0).
ENABLE_MTP="${ENABLE_MTP:-0}"
if [ "$ENABLE_MTP" = "1" ]; then MTP_TAG="mtp"; else MTP_TAG="nomtp"; fi
if [ "$MODE" = "mono" ]; then
  if [ "$ENABLE_MTP" = "1" ]; then echo "MODE=mono here is the no-MTP decode path; set ENABLE_MTP=0"; exit 1; fi
  # mono decode batch is 1 or 2 only; drop any bs>2 from the sweep instead of aborting.
  KEPT=""
  for b in $BATCH_SIZES; do
    if [ "$b" -gt 2 ]; then echo "[mono] dropping bs=$b (monokernel decode supports batch 1 or 2 only)"; else KEPT="$KEPT $b"; fi
  done
  BATCH_SIZES="${KEPT# }"
  # Without an explicit BATCH_SIZES, mono sweeps bs=1 only (pass BATCH_SIZES="1 2" to add bs=2).
  if [ "$BATCH_SIZES_SET" = "0" ]; then BATCH_SIZES="1"; fi
  if [ -z "$BATCH_SIZES" ]; then echo "mono: no usable batch size left after filtering (want 1 or 2)"; exit 1; fi
  LAUNCHER="launch_qwen_flash_next_api_monokernel.sh"
  ENGINE_TAG="mono_${MTP_TAG}"
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
elif [ "$MODE" = "native" ]; then
  LAUNCHER="launch_qwen_flash_next_api_b3_official.sh"
  ENGINE_TAG="native_graph_${MTP_TAG}"
  CONTEXT_LENGTH="${CONTEXT_LENGTH:-40960}"
else
  echo "MODE must be native or mono (got: $MODE)"; exit 1
fi
# GDN state slots per request with radix ON + extra_buffer + overlap (see header note).
# If the launch ever logs a different ratio the slot guard below aborts the run.
MAMBA_SLOTS_PER_REQ="${MAMBA_SLOTS_PER_REQ:-5}"

# Keep the client fully offline (bench_serving loads the tokenizer locally).
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="bench_results/${STAMP}_${ENGINE_TAG}_matrix"
mkdir -p "$OUT_DIR/logs"
RESULTS_JSONL="$OUT_DIR/results.jsonl"
: > "$RESULTS_JSONL"

MAX_BS=$(printf '%s\n' $BATCH_SIZES | sort -n | tail -1)

if [ "$ATTACH" != "1" ]; then
  # GPU idle gate, same helper the bench harness uses: one busy card stalls every TP8 barrier.
  if [ "$ALLOW_BUSY_GPUS" != "1" ]; then
    PYTHONPATH="$PWD" "$QWEN_FLASH_PYTHON" - \
      <<'PY' || { echo "refusing to start: GPUs busy (ALLOW_BUSY_GPUS=1 to override)"; exit 1; }
from sgl_amd_mono.common.gpus import check_gpus_idle
check_gpus_idle(require=True)
print("GPUs idle, proceeding")
PY
  fi

  if [ "$ENABLE_MTP" = "1" ]; then echo "launching server (graph on, MTP/EAGLE ON, max bs=${MAX_BS}); log: $OUT_DIR/server.log"; else echo "launching server (graph on, no MTP, max bs=${MAX_BS}); log: $OUT_DIR/server.log"; fi
  # mono: plain decode (no EAGLE) and shadow checks out of the timed path — one shadow per
  # batch shape, not re-armed on every prefill, and recorded-not-fatal (the full-model logits
  # gate is not reachable on this model; see AGENTS.md). Native branch sets none of these.
  MONO_ENV=()
  LAUNCH_ARGS=()
  if [ "$MODE" = "mono" ]; then
    MONO_ENV=(MONO_MTP=0 SGLANG_AMD_FLASH_SPEC_VERIFY=0
              SGLANG_AMD_FLASH_SHADOW_STEPS=1 SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL=0
              SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES=1)
    # The API launcher hardcodes its server flags (it reads none of the PORT/CUDA_GRAPH_*/
    # MAX_* env vars the official script honours), so size the server on the command line —
    # SGLang keeps the last occurrence of each flag and these come after the script's own.
    LAUNCH_ARGS=(--port "$PORT"
                 --max-running-requests "$MAX_BS"
                 --cuda-graph-max-bs-decode "$MAX_BS"
                 --cuda-graph-bs-decode $(seq -s ' ' 1 "$MAX_BS"))
    # --max-mamba-cache-size is left to the mono launcher (6 slots, sized for its bs<=2 cap);
    # MAMBA_SLOTS_PER_REQ is the radix-ON native ratio and would only lower it here.
    if [ -n "${MAX_MAMBA_CACHE_SIZE:-}" ]; then LAUNCH_ARGS+=(--max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE"); fi
  fi
  env "${MONO_ENV[@]}" \
    PORT="$PORT" \
    MAX_RUNNING_REQUESTS="$MAX_BS" \
    CUDA_GRAPH_MAX_BS_DECODE="$MAX_BS" \
    CUDA_GRAPH_BS_DECODE="$(seq -s ' ' 1 "$MAX_BS")" \
    MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-$((MAMBA_SLOTS_PER_REQ * MAX_BS))}" \
    ENABLE_MTP="$ENABLE_MTP" \
    bash "$LAUNCHER" "${LAUNCH_ARGS[@]+"${LAUNCH_ARGS[@]}"}" > "$OUT_DIR/server.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

  echo "waiting up to ${READY_TIMEOUT_S}s for ${BASE_URL}/health"
  for ((i = 0; i < READY_TIMEOUT_S; i++)); do
    if curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1; then
      echo "server ready in ${i}s"
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server died during startup; see $OUT_DIR/server.log"; exit 1
    fi
    sleep 1
  done
  curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null || { echo "server not ready"; exit 1; }

  # Slot guard: the mamba state cache silently lowers max_running_requests (server keeps
  # serving, bs>1 just serializes). Never measure that — see bench_results/20261122_170929
  # where every "bs2/bs3" row was effectively bs1. Native config runs radix ON + extra_buffer
  # + overlap (5 slots/req); mono runs radix OFF and never emits this, so the guard is native-only.
  if [ "$MODE" = "native" ] && grep -q "capped to" "$OUT_DIR/server.log"; then
    echo "FATAL: scheduler capped max_running_requests below the requested ${MAX_BS}; bs>1 would serialize:"
    grep -m1 "capped to" "$OUT_DIR/server.log"
    echo "raise MAX_MAMBA_CACHE_SIZE (>= MAMBA_SLOTS_PER_REQ*bs) or --mamba-full-memory-ratio, then rerun"
    exit 1
  fi
fi

for BS in $BATCH_SIZES; do
  for IN in $INPUT_LENS; do
    for OUT_LEN in $OUTPUT_LENS; do
      CASE="bs${BS}_in${IN}_out${OUT_LEN}"
      NEED=$((BS * (IN + OUT_LEN)))
      if [ "$NEED" -gt "$CONTEXT_LENGTH" ]; then
        echo "[skip] $CASE: bs*(in+out)=${NEED} > context ${CONTEXT_LENGTH}"
        continue
      fi
      NP=$((BS * PROMPTS_PER_BATCH))
      echo "[run ] $CASE  num_prompts=${NP} concurrency=${BS}"
      set +e
      "$QWEN_FLASH_PYTHON" -m sglang.bench_serving \
        --backend sglang --base-url "$BASE_URL" \
        --model Qwen3.8-Flash-Next \
        --tokenizer "$MODEL_PATH" \
        --dataset-name random-ids \
        --random-input-len "$IN" --random-output-len "$OUT_LEN" \
        --random-range-ratio 1.0 \
        --max-concurrency "$BS" --num-prompts "$NP" \
        --request-rate inf --seed 42 \
        --output-file "$RESULTS_JSONL" \
        > "$OUT_DIR/logs/${CASE}.log" 2>&1
      RC=$?
      set -e
      if [ "$RC" -ne 0 ]; then
        echo "[fail] $CASE (rc=$RC), see $OUT_DIR/logs/${CASE}.log"
      else
        echo "[done] $CASE -> $OUT_DIR/logs/${CASE}.log"
      fi
    done
  done
done

"$QWEN_FLASH_PYTHON" - "$RESULTS_JSONL" "$OUT_DIR/summary.csv" <<'PY'
import csv, json, sys

src, dst = sys.argv[1], sys.argv[2]
cols = [
    "batch_size", "input_len", "output_len", "num_prompts", "completed",
    "duration_s", "output_tok_s", "input_tok_s", "total_tok_s",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "p99_itl_ms",
    "mean_e2e_ms", "mean_concurrency", "accept_length",
]
rows = []
with open(src) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        def g(k):
            v = r.get(k)
            return "" if v is None else v
        rows.append({
            "batch_size": r.get("max_concurrency"),
            "input_len": r.get("random_input_len"),
            "output_len": r.get("random_output_len"),
            "num_prompts": g("completed"),
            "completed": g("completed"),
            "duration_s": round(r["duration"], 2) if r.get("duration") else "",
            "output_tok_s": round(r["output_throughput"], 2) if r.get("output_throughput") is not None else "",
            "input_tok_s": round(r["input_throughput"], 2) if r.get("input_throughput") is not None else "",
            "total_tok_s": round(r["total_throughput"], 2) if r.get("total_throughput") is not None else "",
            "mean_ttft_ms": round(r["mean_ttft_ms"], 2) if r.get("mean_ttft_ms") is not None else "",
            "median_ttft_ms": round(r["median_ttft_ms"], 2) if r.get("median_ttft_ms") is not None else "",
            "p99_ttft_ms": round(r["p99_ttft_ms"], 2) if r.get("p99_ttft_ms") is not None else "",
            "mean_tpot_ms": round(r["mean_tpot_ms"], 2) if r.get("mean_tpot_ms") is not None else "",
            "median_tpot_ms": round(r["median_tpot_ms"], 2) if r.get("median_tpot_ms") is not None else "",
            "p99_tpot_ms": round(r["p99_tpot_ms"], 2) if r.get("p99_tpot_ms") is not None else "",
            "mean_itl_ms": round(r["mean_itl_ms"], 2) if r.get("mean_itl_ms") is not None else "",
            "p99_itl_ms": round(r["p99_itl_ms"], 2) if r.get("p99_itl_ms") is not None else "",
            "mean_e2e_ms": round(r["mean_e2e_latency_ms"], 2) if r.get("mean_e2e_latency_ms") is not None else "",
            "mean_concurrency": round(r["concurrency"], 2) if r.get("concurrency") is not None else "",
            "accept_length": round(r["accept_length"], 2) if r.get("accept_length") is not None else "",
        })
rows.sort(key=lambda r: (r["batch_size"] or 0, r["input_len"] or 0, r["output_len"] or 0))
with open(dst, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows -> {dst}")
PY

echo "all cases done: $OUT_DIR/summary.csv"
