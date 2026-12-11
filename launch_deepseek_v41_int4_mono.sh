#!/usr/bin/env bash
set -euo pipefail

model_path="${DEEPSEEK_V41_MODEL_PATH:-${DEEPSEEK_V41_INT4_MODEL_PATH:-/dsv41flash/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8}}"
layout="${DEEPSEEK_V41_LAYOUT:-tp8}"
parallel=(--tp-size 8)
batch=(--max-running-requests 1 --chunked-prefill-size 1024
       --cuda-graph-max-bs-decode 1 --cuda-graph-bs-decode 1 --disable-cuda-graph-padding)
case "$layout" in
    tp8) ;;
    dp8ep8)
        parallel+=(--attn-dp-size 8 --ep-size 8 --enable-dp-lm-head)
        batch=(--max-running-requests 16 --chunked-prefill-size 8192 --max-prefill-tokens 4096
               --cuda-graph-max-bs-decode 2 --cuda-graph-bs-decode 1 2)
        ;;
    *) echo "Unknown DeepSeek layout $layout (use tp8 or dp8ep8)" >&2; exit 2 ;;
esac
precision="$(python3 - "$model_path" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
quant = config.get("quantization_config") or {}
groups = quant.get("config_groups") or {}

def is_channel_w4a8(group):
    weights = group.get("weights") or {}
    activations = group.get("input_activations") or {}
    return (
        any("experts" in target for target in group.get("targets", ()))
        and group.get("format", quant.get("format")) == "pack-quantized"
        and weights.get("type") == "int"
        and weights.get("num_bits") == 4
        and weights.get("strategy") == "channel"
        and weights.get("symmetric") is True
        and activations.get("type") == "int"
        and activations.get("num_bits") == 8
        and activations.get("strategy") == "token"
        and activations.get("dynamic") is True
    )

use_int4 = quant.get("quant_method") == "compressed-tensors" and any(
    is_channel_w4a8(group) for group in groups.values()
)
print("int4" if use_int4 else "native")
PY
)"

quantization=()
plugins=()
flydsl="${SGLANG_AMD_DSV41_FLYDSL_0518-}"
legacy="${SGLANG_AMD_DSV41_INT4_MONO_0518-}"
if [[ "$precision" == int4 ]]; then
    quantization=(--quantization compressed-tensors --moe-runner-backend triton)
    if [[ -z "$flydsl" && -z "$legacy" ]]; then
        flydsl=1
    fi
    export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
    export SGLANG_USE_AITER=0 SGLANG_USE_AITER_AG=0 SGLANG_ROCM_USE_AITER_MOE=0
    export SGLANG_USE_FP8_W8A8_MOE=0 SGLANG_USE_DEEPGEMM_MOE=0 SGLANG_USE_INT4_W4A8=1
    export SGLANG_USE_LIGHTOP=1 SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
    export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1 SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
    export SGLANG_USE_LIGHTOP_PAGED_MQA_LOGITS_FP4=1 SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1
    export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1 SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
    export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=0 SGLANG_USE_FUSED_TOPK_SOFTMAX=0
    if [[ "$layout" == dp8ep8 ]]; then
        quantization=(--quantization compressed-tensors --moe-runner-backend deep_gemm
                      --moe-a2a-backend deepep --deepep-mode auto)
        legacy=0
        export SGLANG_AMD_DSV41_INT4_EP8_0518=0
        export SGLANG_AMD_DSV41_HIPC_COMPAT_0518=1
        export SGLANG_USE_DEEPGEMM_MOE=1 SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1 SGLANG_USE_W4A8_MASKED_HIPC=1
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
        export ROCSHMEM_MAX_NUM_CONTEXTS=48 DEEPEP_ENABLE_LL_LAYERED_OPT=1 ROCSHMEM_DISABLE_HDP_FLUSH=1
        plugins+=(sgl_amd_mono_dsv41_int4_ep8_0518)
    fi
else
    flydsl=0
    legacy=0
fi
export SGLANG_AMD_DSV41_FLYDSL_0518="${flydsl:-0}"
export SGLANG_AMD_DSV41_INT4_MONO_0518="${legacy:-0}"
if [[ "$SGLANG_AMD_DSV41_FLYDSL_0518" == 1 ]]; then
    export SGLANG_AMD_DSV41_INT4_MONO_0518=0
    if [[ "$layout" == dp8ep8 ]]; then
        export SGLANG_AMD_DSV41_FLYDSL_DP_ENGRAM="${SGLANG_AMD_DSV41_FLYDSL_DP_ENGRAM:-1}"
        export SGLANG_AMD_DSV41_FLYDSL_EP_TRANSPORT="${SGLANG_AMD_DSV41_FLYDSL_EP_TRANSPORT:-1}"
        export SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP="${SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP:-1}"
    fi
    plugins+=(sgl_amd_mono_dsv41_flydsl_0518)
elif [[ "$SGLANG_AMD_DSV41_INT4_MONO_0518" == 1 ]]; then
    plugins+=(sgl_amd_mono_dsv41_int4_0518)
elif [[ "$precision" == int4 && "$layout" == tp8 ]]; then
    export SGLANG_PLUGINS=sgl_amd_mono_dsv41_int4_0518
fi
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2

if (( ${#plugins[@]} )); then
    export SGLANG_PLUGINS="$(IFS=,; echo "${plugins[*]}")"
    python3 - <<'PY'
import os
from importlib import import_module
from importlib.metadata import entry_points

for name in os.environ["SGLANG_PLUGINS"].split(","):
    if not entry_points(group="sglang.srt.plugins", name=name):
        raise SystemExit("Install the plugin with python3 -m pip install -e . -e compat/sglang0518")
    if name == "sgl_amd_mono_dsv41_flydsl_0518":
        try:
            import_module("flydsl.compiler")
        except ImportError as error:
            raise SystemExit(f"Load the FlyDSL wheel for this Python, DTK and PyTorch environment: {error}") from error
        import_module("sgl_amd_mono.deepseek_v41.gfx938.flydsl_seam")
PY
fi

exec sglang serve \
  --model-path "$model_path" "${quantization[@]}" "${parallel[@]}" \
  --host 127.0.0.1 --port 30000 --trust-remote-code \
  --json-model-override-args '{"vision_n_layers":0,"max_position_embeddings":4096}' \
  --context-length 4096 --max-total-tokens 8192 \
  --dist-timeout 10000 --watchdog-timeout 3600 --skip-server-warmup \
  --mem-fraction-static 0.92 "${batch[@]}" \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --reasoning-parser auto --tool-call-parser auto \
  --disable-radix-cache --disable-overlap-schedule --stream-interval 1 \
  --enable-metrics --enable-cache-report --decode-log-interval 16 "$@"
