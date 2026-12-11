#!/usr/bin/env bash
# Single-batch (bs=1) serving matrix over the FULL decode matrix, using
# launch_qwen_flash_next_api.sh as the prototype server (BF16 KV + Triton MoE +
# mamba extra_buffer + radix/overlap OFF, context 200000). This is the mono-vs-native
# BF16 stack from the doc's main tables — NOT the official FP8-KV/aiter serving config
# (radix OFF here means the mamba "capped to" slot trap does not apply, so bs=1 is safe).
#
# Sweeps, for bs=1:
#   MODE  = mono | native      SGLANG_AMD_FLASH_NEXT_0518 = 1 / 0
#   MTP   = on   | off         MONO_MTP = 1 / 0 (EAGLE steps 3 / topk 1 / draft 4)
#   GRAPH = on   | off         decode graph full / disabled
# = 8 server launches by default, each measuring every INPUT_LENS x OUTPUT_LENS case.
#
#   ./run_bs1_api_matrix.sh
#   MODES="mono" MTPS="1" GRAPHS="0" ./run_bs1_api_matrix.sh          # mono, MTP on, eager
#   INPUT_LENS="512 4096" OUTPUT_LENS="128 1024" ./run_bs1_api_matrix.sh
#   DRY_RUN=1 ./run_bs1_api_matrix.sh                                  # print the matrix, no GPU
#
# Each server launch reloads the 335 GiB checkpoint (~4-5 min), so 8 combos is ~40 min of
# loading before any timing. Restrict MODES/MTPS/GRAPHS to a subset to keep a first pass short.
#
# Output: bench_results/<stamp>_bs1_api_matrix/
#   results_<mode>_mtp<MTP>_graph<GRAPH>.jsonl   per-combo bench_serving output (one line/case)
#   logs/<combo>_<case>.log                       per-case bench_serving stdout
#   server_<combo>.log                            server stdout for that combo
#   runtime_<combo>/                              mono reports / codegen cache (mono combos only)
#   summary.csv                                    one row per (combo, input, output)
set -euo pipefail

cd "$(dirname "$0")"

QWEN_FLASH_PYTHON="${QWEN_FLASH_PYTHON:-/usr/bin/python3}"
MODEL_PATH="${QWEN_FLASH_NEXT_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master}"
PORT="${PORT:-30161}"        # not 30160; the prototype launcher hardcodes 30160 before "$@", this appends an override
BASE_URL="http://127.0.0.1:${PORT}"

# Sweep dimensions (each a space list; the script takes their cross product).
MODES="${MODES:-mono native}"
MTPS="${MTPS:-1 0}"
GRAPHS="${GRAPHS:-1 0}"
# TARGET_VERIFY graph capture for the mono fused verify (native ignores it). 0 = eager verify
# (the historical matrix default); 1 = the launch_qwen_flash_next_api_monokernel.sh default. Set
# it to A/B the new verify-graph path in this harness. accept_length is identical for 0/1 (graph
# replay is bit-equal to eager mono), the difference is decode throughput, not accept.
SPEC_VERIFY_GRAPH="${SPEC_VERIFY_GRAPH:-0}"
INPUT_LENS="${INPUT_LENS:-512 2048 4096}"
OUTPUT_LENS="${OUTPUT_LENS:-128 512 1024}"
PROMPTS_PER_BATCH="${PROMPTS_PER_BATCH:-4}"      # bs=1, so num-prompts == PROMPTS_PER_BATCH
CONTEXT_LENGTH="${CONTEXT_LENGTH:-200000}"        # matches the api launcher
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1200}"        # mono codegen + 335 GiB load
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
DRY_RUN="${DRY_RUN:-0}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="bench_results/${STAMP}_bs1_api_matrix"

# ---- print the matrix / dry-run exit ----
combos=()
for MODE in $MODES; do for MTP in $MTPS; do for GRAPH in $GRAPHS; do combos+=("$MODE $MTP $GRAPH"); done; done; done
echo "bs=1 API matrix: ${#combos[@]} combo(s)"
for c in "${combos[@]}"; do echo "  [$c]  cases: ${INPUT_LENS} x ${OUTPUT_LENS} in (bs=1, prompts=${PROMPTS_PER_BATCH})"; done
if [ "$DRY_RUN" = "1" ]; then
  OUT_DIR="bench_results/${STAMP}_bs1_api_matrix (DRY)"
  echo "DRY_RUN=1: would write to $OUT_DIR ; no server started, no GPU touched"
  exit 0
fi

mkdir -p "$OUT_DIR/logs"

# ---- one idle gate at the start (we keep the cards across combos) ----
if [ "$ALLOW_BUSY_GPUS" != "1" ]; then
  PYTHONPATH="$PWD" "$QWEN_FLASH_PYTHON" - <<'PY' || { echo "refusing to start: GPUs busy (ALLOW_BUSY_GPUS=1 to override)"; exit 1; }
from sgl_amd_mono.common.gpus import check_gpus_idle
check_gpus_idle(require=True)
print("GPUs idle, proceeding")
PY
fi

wait_ready() {   # $1 = server pid, $2 = log
  local pid="$1" log="$2"
  echo "  waiting up to ${READY_TIMEOUT_S}s for ${BASE_URL}/health"
  for ((i = 0; i < READY_TIMEOUT_S; i++)); do
    if curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1; then echo "  server ready in ${i}s"; return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then echo "  server died during startup; see $log"; return 1; fi
    sleep 1
  done
  curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1 || { echo "  server not ready"; return 1; }
}

for MODE in $MODES; do
  for MTP in $MTPS; do
    for GRAPH in $GRAPHS; do
      COMBO="${MODE}_mtp${MTP}_graph${GRAPH}"
      case "$MODE" in
        mono)   MONO_ENV=1 ;;
        native) MONO_ENV=0 ;;
        *) echo "MODE must be mono|native (got $MODE)"; exit 1 ;;
      esac
      # SPEC_VERIFY only matters for mono+MTP: without it mono installs no runtime for the
      # fused verify batch (it falls back to plain native). Native ignores it entirely.
      if [ "$MODE" = "mono" ] && [ "$MTP" = "1" ]; then SPEC_VERIFY=1; else SPEC_VERIFY=0; fi

      RESULTS="$OUT_DIR/results_${COMBO}.jsonl"
      SERVER_LOG="$OUT_DIR/server_${COMBO}.log"
      REPORT_DIR="$OUT_DIR/runtime_${COMBO}"
      : > "$RESULTS"
      mkdir -p "$REPORT_DIR"

      # decode graph: on -> launcher default (full); off -> append override to disable it.
      GRAPH_ARGS=()
      if [ "$GRAPH" = "1" ]; then GRAPH_ARGS=(--cuda-graph-bs-decode 1 --cuda-graph-max-bs-decode 1)
      else GRAPH_ARGS=(--cuda-graph-backend-decode disabled); fi

      echo "[$COMBO] launching server (mode=$MODE mono_env=$MONO_ENV mtp=$MTP graph=$GRAPH spec_verify=$SPEC_VERIFY)"
      MONO_MTP="$MTP" \
      SGLANG_AMD_FLASH_NEXT_0518="$MONO_ENV" \
      SGLANG_AMD_MONO_0518=0 \
      SGLANG_AMD_FLASH_SPEC_VERIFY="$SPEC_VERIFY" \
      SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH="$SPEC_VERIFY_GRAPH" \
      SGLANG_AMD_FLASH_SHADOW_STEPS=1 \
      SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL=0 \
      SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES=1 \
      SGLANG_AMD_FLASH_REPORT_DIR="$REPORT_DIR" \
        bash launch_qwen_flash_next_api.sh \
          --port "$PORT" --max-running-requests 1 \
          "${GRAPH_ARGS[@]}" \
          > "$SERVER_LOG" 2>&1 &
      SERVER_PID=$!
      if ! wait_ready "$SERVER_PID" "$SERVER_LOG"; then
        kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true
        echo "[$COMBO] SKIP: server failed to start"; continue
      fi

      for IN in $INPUT_LENS; do
        for OUT_LEN in $OUTPUT_LENS; do
          CASE="in${IN}_out${OUT_LEN}"
          NEED=$((IN + OUT_LEN))
          if [ "$NEED" -gt "$CONTEXT_LENGTH" ]; then
            echo "[$COMBO] [skip] $CASE: in+out=${NEED} > context ${CONTEXT_LENGTH}"; continue
          fi
          echo "[$COMBO] [run ] $CASE  num_prompts=${PROMPTS_PER_BATCH} concurrency=1"
          set +e
          "$QWEN_FLASH_PYTHON" -m sglang.bench_serving \
            --backend sglang --base-url "$BASE_URL" \
            --model Qwen3.8-Flash-Next --tokenizer "$MODEL_PATH" \
            --dataset-name random-ids \
            --random-input-len "$IN" --random-output-len "$OUT_LEN" \
            --random-range-ratio 1.0 \
            --max-concurrency 1 --num-prompts "$PROMPTS_PER_BATCH" \
            --request-rate inf --seed 42 \
            --output-file "$RESULTS" \
            > "$OUT_DIR/logs/${COMBO}_${CASE}.log" 2>&1
          RC=$?
          set -e
          if [ "$RC" -ne 0 ]; then echo "[$COMBO] [fail] $CASE (rc=$RC) -> logs/${COMBO}_${CASE}.log"
          else echo "[$COMBO] [done] $CASE"; fi
        done
      done

      echo "[$COMBO] stopping server"
      kill "$SERVER_PID" 2>/dev/null || true
      wait "$SERVER_PID" 2>/dev/null || true
    done
  done
done

# ---- aggregate every combo's jsonl into summary.csv, tagging rows by combo ----
"$QWEN_FLASH_PYTHON" - "$OUT_DIR" "$OUT_DIR/summary.csv" <<'PY'
import csv, json, sys, os, re, glob

out_dir, dst = sys.argv[1], sys.argv[2]
cols = [
    "mode", "mtp", "graph", "input_len", "output_len", "num_prompts", "completed",
    "duration_s", "output_tok_s", "input_tok_s", "total_tok_s",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "p99_itl_ms", "mean_e2e_ms", "accept_length",
]
rows = []
pat = re.compile(r"results_(?P<mode>mono|native)_mtp(?P<mtp>[01])_graph(?P<graph>[01])\.jsonl$")
for path in glob.glob(os.path.join(out_dir, "results_*.jsonl")):
    m = pat.search(os.path.basename(path))
    if not m:
        continue
    tag = m.groupdict()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            def num(k):
                v = r.get(k)
                return round(v, 2) if isinstance(v, (int, float)) else ""
            rows.append({
                "mode": tag["mode"], "mtp": tag["mtp"], "graph": tag["graph"],
                "input_len": r.get("random_input_len"), "output_len": r.get("random_output_len"),
                "num_prompts": r.get("completed"), "completed": r.get("completed"),
                "duration_s": num("duration"), "output_tok_s": num("output_throughput"),
                "input_tok_s": num("input_throughput"), "total_tok_s": num("total_throughput"),
                "mean_ttft_ms": num("mean_ttft_ms"), "median_ttft_ms": num("median_ttft_ms"),
                "p99_ttft_ms": num("p99_ttft_ms"),
                "mean_tpot_ms": num("mean_tpot_ms"), "median_tpot_ms": num("median_tpot_ms"),
                "p99_tpot_ms": num("p99_tpot_ms"),
                "mean_itl_ms": num("mean_itl_ms"), "p99_itl_ms": num("p99_itl_ms"),
                "mean_e2e_ms": num("mean_e2e_latency_ms"), "accept_length": num("accept_length"),
            })
rows.sort(key=lambda r: (r["mode"], r["mtp"], r["graph"], r["input_len"] or 0, r["output_len"] or 0))
with open(dst, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows -> {dst}")
PY

echo "all combos done: $OUT_DIR/summary.csv"
