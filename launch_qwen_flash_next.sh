#!/usr/bin/env bash
set -euo pipefail

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# The PATH's python3 may point at a venv without sglang; pin the interpreter that has the
# server stack installed (override with QWEN_FLASH_PYTHON when needed).
QWEN_FLASH_PYTHON="${QWEN_FLASH_PYTHON:-/usr/bin/python3}"
root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_path="${QWEN_FLASH_NEXT_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master}"
cache_root="${QWEN_TP8_CACHE_ROOT:-/dev/shm/monokernel-qwen38-flash-next-tp8}"
loader_args=(--model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}')
explicit_loader=0
require_draft="${QWEN_TP8_CACHE_REQUIRE_DRAFT:-0}"
for arg in "$@"; do
  case "$arg" in
    --model-path|--model-path=*|--load-format|--load-format=*|--model-loader-extra-config|--model-loader-extra-config=*) explicit_loader=1 ;;
    --speculative-algorithm|--speculative-algorithm=*) require_draft=1 ;;
  esac
done
if ((explicit_loader == 0)); then
  cache_command=("$QWEN_FLASH_PYTHON" "$root_dir/tools/qwen_tp8_cache.py" plan
    --model-path "$model_path" --root "$cache_root" --text-only)
  [[ "$require_draft" == 1 ]] && cache_command+=(--require-draft)
  [[ "${QWEN_TP8_PRESHARD_BUILD:-0}" == 1 ]] && cache_command+=(--force-build)
  cache_output="$("${cache_command[@]}")"
  mapfile -t cache_plan <<< "$cache_output"
  if [[ "${cache_plan[0]}" == presharded ]]; then
    loader_args=(--load-format presharded --model-loader-extra-config "${cache_plan[1]}")
  fi
fi

exec "$QWEN_FLASH_PYTHON" -u -m sglang.launch_server \
  --model-path "$model_path" \
  --served-model-name Qwen3.8-Flash-Next \
  --host 127.0.0.1 \
  --port 30160 \
  --tp-size 8 \
  --dtype bfloat16 \
  --weight-loader-disable-mmap \
  "${loader_args[@]}" \
  --language-model-only \
  --no-ple-offload-embedding \
  --attention-backend triton \
  --moe-runner-backend triton \
  --kv-cache-dtype bfloat16 \
  --page-size 64 \
  --mamba-radix-cache-strategy extra_buffer \
  --context-length 4096 \
  --chunked-prefill-size 256 \
  --max-running-requests 1 \
  --max-mamba-cache-size 4 \
  --max-total-tokens 4096 \
  --mem-fraction-static 0.90 \
  --cuda-graph-backend-decode disabled \
  --cuda-graph-backend-prefill disabled \
  --disable-overlap-schedule \
  --disable-radix-cache \
  --reasoning-parser qwen3 \
  "$@"
