#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_path="${QWEN4_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen4-35B-A3B/snapshots/master}"

export PYTHONPATH="$root_dir/compat/sglang0518/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3}"
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_FUSED_TOPK_SOFTMAX=0
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_AMD_MONO_0518=0
export SGLANG_AMD_FLASH_NEXT_0518=0
export SGLANG_AMD_FLASH_ACCURACY_REFERENCE=0
export SGLANG_AMD_GLM53_FLASH_0518=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

exec "${QWEN4_PYTHON:-/usr/bin/python3}" -u -m sgl_amd_mono_0518.qwen4_native \
  --model-path "$model_path" \
  --tokenizer-path "$model_path/tokenizer-compat" \
  --served-model-name Qwen4-35B-A3B \
  --host 127.0.0.1 \
  --port 30161 \
  --tp-size 4 \
  --dtype bfloat16 \
  --language-model-only \
  --no-ple-offload-embedding \
  --weight-loader-disable-mmap \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --attention-backend triton \
  --moe-runner-backend triton \
  --kv-cache-dtype bfloat16 \
  --page-size 64 \
  --mamba-radix-cache-strategy extra_buffer \
  --context-length 4096 \
  --chunked-prefill-size 1024 \
  --max-running-requests 1 \
  --max-mamba-cache-size 4 \
  --max-total-tokens 4096 \
  --cuda-graph-backend-decode disabled \
  --cuda-graph-backend-prefill disabled \
  --disable-overlap-schedule \
  --disable-radix-cache \
  "$@"
