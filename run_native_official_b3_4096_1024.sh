#!/usr/bin/env bash
set -euo pipefail
# Reproduce the official BW1000/gfx936 baseline configuration for concurrency=3,
# input=4096, output=1024. Uses IFB (bench_serving) with EAGLE speculative decoding.

cd "$(dirname "$0")"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export SGLANG_USE_MODELSCOPE=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_FUSED_TOPK_SOFTMAX=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_AITER_AR=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_ROCM_USE_AITER_MOE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

QWEN_FLASH_PYTHON="${QWEN_FLASH_PYTHON:-/usr/bin/python3}"
MODEL_PATH="${QWEN_FLASH_NEXT_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master}"
PORT=30160

# Start server in background, matching the official command as closely as possible.
"$QWEN_FLASH_PYTHON" -u -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name Qwen3.8-Flash-Next \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp-size 8 \
  --pp-size 1 \
  --dp-size 1 \
  --ep-size 1 \
  --moe-runner-backend aiter \
  --speculative-moe-runner-backend aiter \
  --dtype bfloat16 \
  --context-length 40960 \
  --mem-fraction-static 0.9 \
  --chunked-prefill-size 4096 \
  --page-size 64 \
  --mamba-radix-cache-strategy extra_buffer \
  --kv-cache-dtype fp8_e5m2 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --watchdog-timeout 1200 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --ple-offload-embedding \
  --numa-node 3 1 1 0 7 5 5 4 \
  > bench_results/native_official_b3_server.log 2>&1 &
SERVER_PID=$!
echo "server PID $SERVER_PID loading; log bench_results/native_official_b3_server.log"

# Wait for /health to become ready.
for i in $(seq 1 1800); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "server ready after ${i}s"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "server exited early; see log"
    exit 1
  fi
  sleep 1
done

# Run IFB benchmark with concurrency=3, input=4096, output=1024.
OUTPUT_DIR="bench_results/$(date +%Y%m%d_%H%M%S)_native_official_b3_4096-1024"
mkdir -p "$OUTPUT_DIR"
"$QWEN_FLASH_PYTHON" -m sglang.benchmark.serving \
  --backend sglang \
  --host 127.0.0.1 \
  --port "$PORT" \
  --model "$MODEL_PATH" \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 1024 \
  --num-prompts 3 \
  --max-concurrency 3 \
  --request-rate infinity \
  --seed 42 \
  --disable-stream \
  --output-file "$OUTPUT_DIR/results.json" \
  --output-details \
  2>&1 | tee "$OUTPUT_DIR/benchmark.log"

# Stop server.
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
echo "results: $OUTPUT_DIR"
