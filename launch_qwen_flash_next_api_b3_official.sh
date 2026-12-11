#!/usr/bin/env bash
# Native SGLang server whose engine flags are aligned to the official
# "qwen3.8-flash-next-bf16-bw1000.CSV" serving baseline (aiter MoE, fp8_e5m2 KV,
# overlap + radix ON, decode graph covering the batch sizes we sweep), so a
# bench_serving run against this server is directly comparable to that CSV.
#
# This is a copy of launch_qwen_flash_next_api.sh with the serving knobs swapped;
# the base script is left untouched so the existing monokernel/native baseline stays reproducible.
#
# Deliberate deviations from the CSV (all documented in AGENTS.md — do NOT "fix" these):
#   1. SGLANG_USE_FUSED_TOPK_SOFTMAX=0, not =1.
#      The LightOp fused top-k selects the WRONG experts on real routing inputs on
#      this build; a perf run with =1 measures a mis-routed MoE. Kept at 0 on purpose.
#      If you truly need the =1 number, set it manually and label the run non-comparable.
#   2. No --numa-node. Loading here stages ~45 GiB/rank on the host; node-0 (and the
#      shared nodes) get OOM-killed (exit -9 at "loading shards"). The bench harness binds
#      with --numa off|auto|on instead of hard-binding at launch.
#   3. Local model path + --language-model-only + --weight-loader-disable-mmap + multithread
#      load are kept — required to load this checkpoint on this box. PLE embedding stays on
#      GPU (--no-ple-offload-embedding) to match the repo baseline, not the CSV's host offload.
set -euo pipefail

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HIP_GRAPH_ACCUMULATE_DISPATCH=0  # must be set before HIP init for decode graph
# See deviation #1 above — kept at 0 for correct expert routing.
export SGLANG_USE_FUSED_TOPK_SOFTMAX=0
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
# --- added to match the CSV env ---
export SGLANG_USE_AITER_AR=1
export SGLANG_ROCM_USE_AITER_MOE=1
export W8A8_SUPPORT_METHODS=3
# ----------------------------------
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# The PATH's python3 may point at a venv without sglang; pin the interpreter that has the
# server stack installed (override with QWEN_FLASH_PYTHON when needed).
QWEN_FLASH_PYTHON="${QWEN_FLASH_PYTHON:-/usr/bin/python3}"

# Default port changed to 30161 so this does not collide with a running :30160 server.
PORT="${PORT:-30161}"
# Decode batch sizes to capture into the graph; override with CUDA_GRAPH_BS_DECODE="1 2 3".
CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1 2 3}"
CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-3}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-3}"
# GDN state slots. With radix cache ON + mamba-radix-cache-strategy=extra_buffer + overlap
# (all kept ON to match the CSV), SGLang charges 5 slots PER REQUEST and silently caps
# max_running_requests below the requested value (verified 2026-11-22: 6 slots => bs 1 only).
# 15 covers bs 3; raise to 5*bs for larger batches.
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-15}"
# EAGLE speculative decoding (MTP). Default off to match the no-MTP baseline; set
# ENABLE_MTP=1 to reproduce the official CSV config (steps 3 / topk 1 / draft tokens 4).
ENABLE_MTP="${ENABLE_MTP:-0}"

SPEC_ARGS=()
if [ "$ENABLE_MTP" = "1" ]; then
  SPEC_ARGS=(
    --speculative-algorithm EAGLE
    --speculative-num-steps 3
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens 4
    --speculative-moe-runner-backend aiter
  )
fi

exec "$QWEN_FLASH_PYTHON" -u -m sglang.launch_server \
  --model-path "${QWEN_FLASH_NEXT_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master}" \
  --served-model-name Qwen3.8-Flash-Next \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp-size 8 \
  --dtype bfloat16 \
  --weight-loader-disable-mmap \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --language-model-only \
  --no-ple-offload-embedding \
  --attention-backend triton \
  --moe-runner-backend aiter \
  --kv-cache-dtype fp8_e5m2 \
  --page-size 64 \
  --mamba-radix-cache-strategy extra_buffer \
  --context-length 40960 \
  --chunked-prefill-size 4096 \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" \
  --max-total-tokens 200000 \
  --mem-fraction-static 0.90 \
  --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS_DECODE" \
  --cuda-graph-bs-decode $CUDA_GRAPH_BS_DECODE \
  --disable-cuda-graph-padding \
  --cuda-graph-backend-prefill disabled \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --watchdog-timeout 1200 \
  "${SPEC_ARGS[@]}" \
  "$@"

# NOTE: overlap schedule and radix cache are left ON here (SGLang defaults) to match the
# CSV serving run. If a run misbehaves, re-add --disable-overlap-schedule / --disable-radix-cache.
#
# Client to compare against the CSV (serving, not static single-batch):
#   python -m sglang.bench_serving --backend sglang --base-url http://127.0.0.1:30161 \
#     --model Qwen3.8-Flash-Next --dataset-name random-ids \
#     --random-input-len 4096 --random-output-len 1024 \
#     --max-concurrency 3 --num-prompts 3 --request-rate inf
# For the CSV "并发数=3" row: 生成吞吐 32.94 tok/s, 平均 TPOT 60.59 ms.
