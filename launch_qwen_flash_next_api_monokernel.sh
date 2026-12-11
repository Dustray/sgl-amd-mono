#!/usr/bin/env bash
set -euo pipefail

# API-server variant of the Flash-Next monokernel launcher.
# This wraps launch_qwen_flash_next_api.sh (OpenAI-compatible API with the qwen3
# reasoning parser and qwen3_coder tool-call parser) and enables the mono decode path.
# Speculative decoding: contract.py accepts only the pinned MTP geometry (EAGLE/NEXTN, topk 1,
# steps 3, draft tokens 4); any other spec shape fails at startup. The sibling API script now
# builds those flags only when MONO_MTP=1, so this launcher runs plain mono decode by default and
# MTP is opt-in: `MONO_MTP=1 bash launch_qwen_flash_next_api_monokernel.sh`. The two
# SGLANG_AMD_FLASH_SPEC_VERIFY* knobs below only take effect in that MTP run; without MTP there is
# no verify batch and they are inert.
export MONO_MTP="${MONO_MTP:-0}"
# With MTP on, SGLANG_AMD_FLASH_SPEC_VERIFY=1 is what makes mono take part in it: the target
# runner installs the mono runtime and its TARGET_VERIFY batches (4 fused rows per request) run
# the mono kernels, while the draft worker stays native. With it 0 the whole server -- draft and
# target -- is plain native SGLang, i.e. "monokernel + MTP" would measure nothing of monokernel.
# Whether the verify batch itself runs under a graph is the separate SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH
# knob below (see contract.spec_verify_graph_policy for the policy). Set SPEC_VERIFY=0 to compare
# against the native MTP baseline.
export SGLANG_AMD_FLASH_SPEC_VERIFY="${SGLANG_AMD_FLASH_SPEC_VERIFY:-1}"
# On by default: capture the fused TARGET_VERIFY batch into the target decode graph instead of
# running it eager. With 0 verify runs eager and the decode line logs `cuda graph: False`, which
# costs ~15-20 tok/s at ~100k context vs. the native+graph path at the same accept rate (that
# eager-verify per-step launch overhead, not the accept rate, is the mono-vs-native speed gap).
# With 1 (default) SGLang captures the verify batch (bs x DRAFT_TOKENS rows) and replays it; the
# mono kernels run under capture and GraphExecution validates the first replay bit-for-bit against
# eager mono, failing the launch loudly if SGLang's replay does not refresh every mono input. The
# long-context serving win is large (AGENTS 2026-11-19: ~20 -> 28-41 tok/s at 75-85k). Set to 0 to
# fall back to the validated eager verify or to compare against the native MTP baseline.
export SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH="${SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH:-1}"
# Shadow one step per batch shape for the life of the server instead of re-arming on every
# prefill: the fused verify path is new, so the first verify batch is still compared module by
# module against native, but an interactive session does not pay a native re-run per request.
# Per-module mismatches stay fatal. The full-model logits comparison downgrades itself to a
# recorded diagnostic whenever native's own re-runs miss the same gate (KL <= 0.01, TV <= 0.05),
# which they do on this model -- native HC mix sums split-K with FP32 atomics, so it is not
# reproducible. Set SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES=1 to downgrade every check.
export SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL="${SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL:-0}"

export SGLANG_AMD_FLASH_NEXT_0518=1
export SGLANG_AMD_MONO_0518=0
export SGLANG_AMD_FLASH_REPORT_DIR="${SGLANG_AMD_FLASH_REPORT_DIR:-monokernel_reports/flash_next_tp8/serving_complete}"
export HIP_GRAPH_ACCUMULATE_DISPATCH=0  # must be set before HIP init for decode graph

# The shared API launcher is the native-benchmark shape (decode bs up to 3, radix cache on); the
# mono contract rejects that. Override the three contract-violating flags here rather than in the
# native script, so `launch_qwen_flash_next_api.sh` keeps its native defaults. The launcher passes
# its own args after these, and SGLang keeps the last occurrence of each (--cuda-graph-bs-decode is
# a nargs list, so a repeat replaces the 1 2 3 set), so anything the caller still passes wins.
# Same shape the non-API monokernel graph launcher uses: decode graphs for bs 1 and 2 only, radix
# cache off (checkpoint reuse unvalidated), and a running-request cap inside {1, 2}.
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch_qwen_flash_next_api.sh" \
  --max-running-requests 2 \
  --cuda-graph-max-bs-decode 2 \
  --cuda-graph-bs-decode 1 2 \
  --disable-radix-cache \
  "$@"
