#!/usr/bin/env bash
set -euo pipefail
# Native batch=3 parallel benchmark for input=4096 output=1024.
# Overrides the launch-script defaults so all 3 requests prefill together
# and then decode together, avoiding the "wave serialized" warning.
cd "$(dirname "$0")"
python3 bench_flash_next.py \
  --mode native \
  --graph \
  --batch-size 3 \
  --input-len 4096 \
  --output-len 1024 \
  --context-length 8192 \
  --repeats 3 \
  --warmups 1 \
  -- \
  --chunked-prefill-size 4096 \
  --prefill-max-requests 3 \
  --max-prefill-tokens 12288
