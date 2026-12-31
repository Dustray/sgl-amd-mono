#!/usr/bin/env bash
# Unified API launcher. Use --dry-run to inspect the launch command.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash launch_api.sh [options] [-- extra-sglang-args]

  --model qwen|qwen4|glm|deepseek  Default: deepseek
  --mode native|mono     Default: mono
  --mtp on|off           Default: on for Qwen, GLM and DeepSeek, off for Qwen4
  --graph on|off         Default: on
  --no-mtp, --no-graph   Short forms for off
  --model-path PATH      Override the selected checkpoint
  --host HOST            Default: 127.0.0.1
  --port PORT            Default: 30160 (Qwen and Qwen4), 30253 (GLM), 30353 (DeepSeek)
  --context-length N     Default: 262144 (Qwen and DeepSeek), 4096 (Qwen4), 1048576 (GLM)
  --chunked-prefill-size N   DeepSeek: prefill chunk before DP split (default: 8192)
  --enable-radix-cache   DeepSeek: reuse prompt prefixes with total_requests DP routing
  --report-dir DIR       Mono runtime report directory
  --stage-weights-dir DIR     GLM weight staging parent (default: /dev/shm)
  --staged-model-path DIR    Reuse an already staged GLM checkpoint
  --no-stage            GLM: read original weights directly, without a copy
  --qwen-cache-root DIR  Qwen TP8 presharded cache (default: /dev/shm/monokernel-qwen38-flash-next-tp8)
  --build-qwen-cache     Internal Qwen cache build flag; use tools/prepare_qwen_tp8_cache.py
  --weight-cache DIR     DeepSeek: require a verified cache matching the expert layout
  --no-weight-cache      DeepSeek: load the original checkpoint
  --dist-port PORT       DeepSeek: distributed rendezvous port (default: allocate)
  --python PATH          Default: /usr/bin/python3
  --allow-busy-gpus      Qwen, Qwen4 and DeepSeek: launch despite GPU occupancy and TP memory imbalance
  --dry-run              Validate and print argv without starting a service

Qwen supports native/mono, MTP on/off and graph on/off. Qwen4 supports
TP4 native/mono and graph on/off with MTP off. GLM mono currently requires
--mtp off. GLM native is unavailable in the installed SGLang build.
DeepSeek supports TP8/EP8/DP8 native/mono, DSpark MTP on/off, and the owned
mono graph; DeepSeek native has no monokernel graph and requires --graph off.
DeepSeek mono uses the same routed TP8 weights for prefill and decode.
TP8 single-request decode defaults to Peer K1, Engram WKV TP8, Greedy Head
and K3. K3 requires MTP and Greedy Head. Set SGLANG_AMD_DSV41_ENGRAM_WKV_TP8,
SGLANG_AMD_DSV41_GREEDY_HEAD or SGLANG_AMD_DSV41_K3 to 0 to disable each.
Set SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=0 to retain the EP8 experts.
EOF
}

die() {
  printf 'launch_api.sh: %s\n' "$*" >&2
  exit 2
}

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model=deepseek
mode=mono
mtp=
graph=on
host=127.0.0.1
port=
context_length=
chunked_prefill_size=
enable_radix_cache=0
model_path=
report_dir=
stage_weights_dir=/dev/shm
staged_model_path=
python="${FLASH_API_PYTHON:-${QWEN_FLASH_PYTHON:-/usr/bin/python3}}"
dry_run=0
allow_busy_gpus=0
no_stage=0
qwen_cache_root="${QWEN_TP8_CACHE_ROOT:-/dev/shm/monokernel-qwen38-flash-next-tp8}"
build_qwen_cache=0
weight_cache=
no_weight_cache=0
dist_port=
extra_args=()
gpu_cards=(0 1 2 3 4 5 6 7)

while (($#)); do
  case "$1" in
    --model|--mode|--mtp|--graph|--model-path|--host|--port|--context-length|--chunked-prefill-size|--report-dir|--stage-weights-dir|--staged-model-path|--qwen-cache-root|--weight-cache|--dist-port|--python)
      (($# >= 2)) || die "$1 requires a value"
      case "$1" in
        --model) model="$2" ;;
        --mode) mode="$2" ;;
        --mtp)
          [[ "$2" == on || "$2" == off ]] || die "--mtp must be on or off"
          mtp="$2"
          ;;
        --graph) graph="$2" ;;
        --model-path) model_path="$2" ;;
        --host) host="$2" ;;
        --port) port="$2" ;;
        --context-length) context_length="$2" ;;
        --chunked-prefill-size) chunked_prefill_size="$2" ;;
        --report-dir) report_dir="$2" ;;
        --stage-weights-dir) stage_weights_dir="$2" ;;
        --staged-model-path) staged_model_path="$2" ;;
        --qwen-cache-root) qwen_cache_root="$2" ;;
        --weight-cache) weight_cache="$2" ;;
        --dist-port) dist_port="$2" ;;
        --python) python="$2" ;;
      esac
      shift 2
      ;;
    --no-mtp) mtp=off; shift ;;
    --no-graph) graph=off; shift ;;
    --enable-radix-cache) enable_radix_cache=1; shift ;;
    --allow-busy-gpus) allow_busy_gpus=1; shift ;;
    --no-stage) no_stage=1; shift ;;
    --no-weight-cache) no_weight_cache=1; shift ;;
    --build-qwen-cache) build_qwen_cache=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    --help|-h) usage; exit 0 ;;
    --) shift; extra_args=("$@"); break ;;
    *) die "unknown option $1 (put SGLang arguments after --)" ;;
  esac
done

[[ "$model" == qwen || "$model" == qwen4 || "$model" == glm || "$model" == deepseek ]] || die "--model must be qwen, qwen4, glm or deepseek"
[[ "$mode" == native || "$mode" == mono ]] || die "--mode must be native or mono"
[[ "$graph" == on || "$graph" == off ]] || die "--graph must be on or off"
[[ "$model" == deepseek || "$enable_radix_cache" == 0 ]] || die "--enable-radix-cache is only valid for DeepSeek"
[[ -n "$host" ]] || die "--host cannot be empty"
[[ -x "$python" ]] || die "Python interpreter is not executable: $python"
[[ "$model" != qwen4 ]] || mtp="${mtp:-off}"
mtp="${mtp:-on}"
case "$model" in
  glm) port="${port:-30253}" ;;
  deepseek) port="${port:-30353}" ;;
  *) port="${port:-30160}" ;;
esac
[[ "$port" =~ ^[0-9]+$ ]] && ((10#$port >= 1 && 10#$port <= 65535)) || die "--port must be 1..65535"
if [[ "$model" != deepseek ]]; then
  [[ -z "$weight_cache" ]] || die "--weight-cache is only valid for DeepSeek"
  ((no_weight_cache == 0)) || die "--no-weight-cache is only valid for DeepSeek"
  [[ -z "$dist_port" ]] || die "--dist-port is only valid for DeepSeek"
  [[ -z "$chunked_prefill_size" ]] || die "--chunked-prefill-size is only valid for DeepSeek"
fi
((no_weight_cache == 0)) || [[ -z "$weight_cache" ]] || die "--weight-cache and --no-weight-cache are mutually exclusive"

if [[ "$model" == glm ]]; then
  ((build_qwen_cache == 0)) || die "--build-qwen-cache is only valid for Qwen"
  ((allow_busy_gpus == 0)) || die "--allow-busy-gpus is only supported for Qwen, Qwen4 and DeepSeek"
  [[ "$mode" == mono ]] || die "GLM native is unavailable: this SGLang install has no GLM5Next native model; use --mode mono"
  [[ "$mtp" == off ]] || die "GLM mono does not support MTP yet; pass --mtp off"
  ((${#extra_args[@]} == 0)) || die "GLM's owned-cache launcher does not accept extra SGLang arguments"
  [[ -n "$context_length" ]] || context_length=1048576
  default_glm_model_path=/public/home/panyq/yiny/modelscope/models/ZhipuAI--GLM-5.3-Flash/snapshots/master
  [[ -n "$model_path" ]] || model_path="${GLM53_MODEL_PATH:-$default_glm_model_path}"
  [[ "$context_length" =~ ^[0-9]+$ ]] && ((10#$context_length >= 1 && 10#$context_length <= 1048576)) || die "GLM --context-length must be 1..1048576"
  if ((no_stage)); then
    [[ -z "$staged_model_path" ]] || die "--no-stage cannot be combined with --staged-model-path"
  else
    [[ -n "$staged_model_path" ]] || staged_model_path="${GLM53_STAGED_MODEL_PATH:-}"
    if [[ -z "$staged_model_path" && "$model_path" == "$default_glm_model_path" && -d /dev/shm/monokernel-glm53-optimization-20261201 ]]; then
      staged_model_path=/dev/shm/monokernel-glm53-optimization-20261201
    fi
  fi
  command=("$python" -u "$root_dir/tools/serve_glm53_flash_gfx936.py"
    --model-path "$model_path" --host "$host" --port "$port"
    --context-length "$context_length" --stage-weights-dir "$stage_weights_dir"
    --console-log)
  [[ "$graph" == off ]] || command+=(--body-graph)
  [[ -z "$report_dir" ]] || command+=(--output-dir "$report_dir")
  [[ -z "$staged_model_path" ]] || command+=(--staged-model-path "$staged_model_path")
  ((no_stage == 0)) || command+=(--no-stage)
elif [[ "$model" == qwen4 ]]; then
  ((build_qwen_cache == 0)) || die "--build-qwen-cache is only valid for Qwen"
  [[ -z "$staged_model_path" ]] || die "--staged-model-path is only valid for GLM"
  ((no_stage == 0)) || die "--no-stage is only valid for GLM"
  [[ "$mtp" == off ]] || die "Qwen4 TP4 launch supports --mtp off"
  context_length="${context_length:-4096}"
  [[ "$context_length" =~ ^[0-9]+$ ]] && ((10#$context_length >= 1)) || die "Qwen4 --context-length must be positive"
  if [[ "$mode" == mono ]] && ((10#$context_length > 262144)); then
    die "Qwen4 mono --context-length must be 1..262144"
  fi

  IFS=, read -r -a gpu_cards <<< "${HIP_VISIBLE_DEVICES:-0,1,2,3}"
  gpu_cards=("${gpu_cards[@]:0:4}")
  export HIP_VISIBLE_DEVICES="$(IFS=,; printf '%s' "${gpu_cards[*]}")"
  [[ "$HIP_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+){3}$ ]] || die "Qwen4 needs four GPU indices in HIP_VISIBLE_DEVICES"
  export PYTHONPATH="$root_dir${PYTHONPATH:+:$PYTHONPATH}"
  export QWEN4_PYTHON="$python"
  [[ -z "$model_path" ]] || export QWEN4_MODEL_PATH="$model_path"
  export SGLANG_AMD_QWEN4_MONO=0
  export HIP_GRAPH_ACCUMULATE_DISPATCH=0
  if ((allow_busy_gpus)); then
    export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  fi
  if [[ "$mode" == mono ]]; then
    export SGLANG_AMD_QWEN4_MONO=1
    export SGLANG_AMD_FLASH_REPORT_DIR="${report_dir:-${SGLANG_AMD_FLASH_REPORT_DIR:-$root_dir/monokernel_reports/qwen4_tp4}}"
  fi
  command=(bash "$root_dir/launch_qwen4_native.sh" --host "$host" --port "$port"
    --context-length "$context_length" --max-total-tokens "$context_length")
  if [[ "$graph" == on ]]; then
    command+=(--cuda-graph-backend-decode full --cuda-graph-max-bs-decode 1
      --cuda-graph-bs-decode 1 --disable-cuda-graph-padding)
  fi
  command+=("${extra_args[@]}")
elif [[ "$model" == deepseek ]]; then
  ((build_qwen_cache == 0)) || die "--build-qwen-cache is only valid for Qwen"
  [[ -z "$staged_model_path" ]] || die "--staged-model-path is only valid for GLM"
  ((no_stage == 0)) || die "--no-stage is only valid for GLM"
  [[ "$mode" == mono || "$graph" == off ]] || die "DeepSeek native mode has no monokernel graph; pass --graph off"
  [[ -n "$context_length" ]] || context_length=262144
  [[ -n "$model_path" ]] || model_path="${DEEPSEEK_V41_MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8}"
  [[ "$context_length" =~ ^[0-9]+$ ]] && ((10#$context_length >= 1 && 10#$context_length <= 1048576)) || die "DeepSeek --context-length must be 1..1048576"
  [[ -n "$chunked_prefill_size" ]] || chunked_prefill_size=8192
  [[ "$chunked_prefill_size" =~ ^[0-9]+$ ]] && ((10#$chunked_prefill_size >= 1)) || die "DeepSeek --chunked-prefill-size must be positive"

  # SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS reindexes workers with
  # CUDA_VISIBLE_DEVICES; HIP_VISIBLE_DEVICES overrides it on ROCm.
  unset HIP_VISIBLE_DEVICES
  export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS="${SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS:-1}"
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export NCCL_SOCKET_IFNAME=lo
  export GLOO_SOCKET_IFNAME=lo
  export PYTHONUNBUFFERED=1
  export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
  export SGLANG_USE_AITER=0
  export SGLANG_USE_AITER_AG=0
  export SGLANG_ROCM_USE_AITER_MOE=0
  export SGLANG_USE_LIGHTOP=1
  export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
  export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
  export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
  export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
  export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
  export SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
  export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
  export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
  export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
  export SGLANG_HCU_OPT_ENGRAM_GATE=1
  export SGLANG_USE_W4A8_MASKED_HIPC=1
  export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
  export LIGHTOP_PREFILL_SPARSE_PREP_FUSION=3
  export SGLANG_DSV4_HC_BF16X3_MIN_ROWS=4096
  export SGLANG_DSV41_PAGED_MQA_LOGITS_FREE_MEM_FRACTION=0.05
  export SGLANG_KVALLOC_KERNEL=0
  export HSA_USERPTR_FOR_PAGED_MEM=0
  export SGLANG_HCU_FUSED_MHC_BOUNDARY=1
  export SGLANG_RAGGED_VERIFY_MODE=static
  export SGLANG_PLUGINS=sgl_amd_mono
  export SGLANG_AMD_GLM53_FLASH_0518=0
  export SGLANG_AMD_MONO_0518=0
  export SGLANG_AMD_FLASH_NEXT_0518=0
  export SGLANG_AMD_FLASH_SPEC_VERIFY=0
  export SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=0
  export SGLANG_AMD_QWEN4_MONO=0
  if ((allow_busy_gpus)); then
    export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  fi
  export SGLANG_AMD_DSV41_FULL_K2=0
  export SGLANG_AMD_DSV41_GRAPH=0
  if [[ "$mode" == mono ]]; then
    export SGLANG_AMD_DSV41_FULL_K2=1
    export SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8="${SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8:-1}"
    export SGLANG_AMD_DSV41_PEER_K1="${SGLANG_AMD_DSV41_PEER_K1:-$SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8}"
    export SGLANG_AMD_DSV41_ENGRAM_WKV_TP8="${SGLANG_AMD_DSV41_ENGRAM_WKV_TP8:-$SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8}"
    export SGLANG_AMD_DSV41_GREEDY_HEAD="${SGLANG_AMD_DSV41_GREEDY_HEAD:-$SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8}"
    if [[ "$mtp" == on && "$SGLANG_AMD_DSV41_GREEDY_HEAD" == 1 ]]; then
      export SGLANG_AMD_DSV41_K3="${SGLANG_AMD_DSV41_K3:-$SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8}"
    else
      export SGLANG_AMD_DSV41_K3=0
    fi
    if [[ "$graph" == on ]]; then
      export SGLANG_AMD_DSV41_GRAPH=1
      export HIP_GRAPH_ACCUMULATE_DISPATCH=0
    fi
  fi

  rank_cache_root=
  if [[ "$mode" == mono ]] && ((no_weight_cache == 0)); then
    weight_cache="${weight_cache:-${SGLANG_AMD_DSV41_RANK_CACHE:-}}"
    if ! rank_cache_root="$(PYTHONPATH="$root_dir${PYTHONPATH:+:$PYTHONPATH}" "$python" - "$model_path" "$weight_cache" <<'PYCHECK'
import sys
from pathlib import Path

from tools.deepseek_v41_cache import resolve_cache

try:
    print(resolve_cache(Path(sys.argv[1]), Path(sys.argv[2]) if sys.argv[2] else None))
except Exception as error:
    sys.exit(str(error))
PYCHECK
    )"; then
      die "DeepSeek rank cache is missing or invalid: $weight_cache"
    fi
  elif [[ "$mode" == native && -n "$weight_cache" ]]; then
    die "--weight-cache requires --mode mono for DeepSeek"
  fi
  export SGLANG_AMD_DSV41_RANK_CACHE="$rank_cache_root"
  if [[ -n "$rank_cache_root" ]]; then
    export SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
  fi

  if ! dist_port="$("$python" - "$port" "${dist_port:-}" <<'PYDIST'
import os
import random
import socket
import sys

http_port = int(sys.argv[1])
requested = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
rust = os.environ.get("SGLANG_RUST_SERVER", "").strip().lower() in ("1", "true", "t", "yes", "y", "on")
derived = 6 + (8 if rust else 0)


def free(port):
    if not 1 <= port <= 65535 or port == http_port:
        return False
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


if requested is not None:
    candidates = [requested]
else:
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as handle:
            ephemeral_low = int(handle.read().split()[0])
    except (OSError, ValueError, IndexError):
        ephemeral_low = 32768
    high = min(29999 - derived, ephemeral_low - 1)
    low = 22000
    candidates = random.sample(range(low, high + 1), min(64, high - low + 1)) if high >= low else []
for candidate in candidates:
    base = candidate - derived - 1 if candidate + derived > 65535 else candidate + 1
    ports = [candidate, *range(base, base + derived)]
    if all(free(value) for value in ports):
        print(candidate)
        break
else:
    sys.exit(1)
PYDIST
  )"; then
    die "Could not allocate a free DeepSeek DP8 rendezvous port range"
  fi

  pages=$(( (10#$context_length + 255) / 256 ))
  max_total_tokens=$(( (pages + 2) * 256 ))
  ((max_total_tokens >= 2048)) || max_total_tokens=2048
  command=("$python" -u -m sglang.launch_server
    --model-path "$model_path" --served-model-name DeepSeek-V4.1-Flash
    --host "$host" --port "$port"
    --dist-init-addr "127.0.0.1:$dist_port"
    --tp-size 8 --ep-size 8 --dp-size 8
    --enable-dp-attention --enable-dp-lm-head
    --moe-runner-backend deep_gemm --moe-a2a-backend deepep --deepep-mode auto
    --trust-remote-code --json-model-override-args '{"vision_n_layers":0}'
    --disable-cuda-graph --cuda-graph-backend-prefill disabled
    --mem-fraction-static 0.96
    --context-length "$context_length" --max-total-tokens "$max_total_tokens"
    --chunked-prefill-size "$chunked_prefill_size" --max-running-requests 8
    --dist-timeout 900 --watchdog-timeout 900
    --random-seed 42 --enable-cache-report --stream-interval 1
    --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41
    --skip-server-warmup)
  if ((enable_radix_cache)); then
    command+=(--load-balance-method total_requests)
    export SGLANG_AMD_DSV41_ALIGN_RADIX=1
  else
    command+=(--disable-radix-cache)
  fi
  if [[ "$mtp" == on ]]; then
    command+=(--speculative-algorithm DSPARK --speculative-dspark-block-size 5
      --speculative-moe-a2a-backend deepep --speculative-moe-runner-backend deep_gemm)
  fi
  command+=("${extra_args[@]}")
else
  [[ -z "$staged_model_path" ]] || die "--staged-model-path is only valid for GLM"
  ((no_stage == 0)) || die "--no-stage is only valid for GLM"
  [[ -n "$context_length" ]] || context_length=262144
  [[ -n "$model_path" ]] || model_path="${QWEN_FLASH_NEXT_MODEL_PATH:-/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master}"
  [[ "$context_length" =~ ^[0-9]+$ ]] && ((10#$context_length >= 1 && 10#$context_length <= 262144)) || die "Qwen --context-length must be 1..262144"

  explicit_loader=0
  qwen_text_only=0
  for arg in "${extra_args[@]}"; do
    case "$arg" in
      --load-format|--load-format=*|--model-loader-extra-config|--model-loader-extra-config=*) explicit_loader=1 ;;
      --language-model-only) qwen_text_only=1 ;;
    esac
  done
  if ((build_qwen_cache && explicit_loader)); then
    die "--build-qwen-cache cannot be combined with explicit SGLang loader arguments"
  fi
  qwen_loader_args=(--model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}')
  qwen_weight_source=original
  if ((explicit_loader == 0)); then
    qwen_cache_command=("$python" "$root_dir/tools/qwen_tp8_cache.py" plan
      --model-path "$model_path" --root "$qwen_cache_root")
    ((qwen_text_only == 0)) || qwen_cache_command+=(--text-only)
    [[ "$mtp" == off ]] || qwen_cache_command+=(--require-draft)
    ((build_qwen_cache == 0)) || qwen_cache_command+=(--force-build)
    qwen_cache_output="$("${qwen_cache_command[@]}")" || die "Qwen cache inspection failed"
    mapfile -t qwen_cache_plan <<< "$qwen_cache_output"
    qwen_weight_source="${qwen_cache_plan[0]}"
    if [[ "$qwen_weight_source" == presharded ]]; then
      qwen_loader_args=(--load-format presharded --model-loader-extra-config "${qwen_cache_plan[1]}")
    fi
  fi

  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
  export HIP_GRAPH_ACCUMULATE_DISPATCH=0
  export SGLANG_USE_FUSED_TOPK_SOFTMAX=0
  export SGLANG_USE_LIGHTOP=1
  export SGLANG_USE_CAUSAL_CONV1D=1
  export SGLANG_USE_AITER_LINEAR_ATTN=1
  export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  export SGLANG_AMD_GLM53_FLASH_0518=0
  export SGLANG_AMD_MONO_0518=0
  export SGLANG_AMD_FLASH_NEXT_0518=0
  export SGLANG_AMD_FLASH_SPEC_VERIFY=0
  export SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=0
  if ((allow_busy_gpus)); then
    export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  fi
  if [[ "$mode" == mono ]]; then
    export SGLANG_AMD_FLASH_NEXT_0518=1
    export SGLANG_AMD_FLASH_REPORT_DIR="${report_dir:-${SGLANG_AMD_FLASH_REPORT_DIR:-$root_dir/monokernel_reports/flash_next_tp8/serving_complete}}"
    export SGLANG_AMD_FLASH_SHADOW_REARM_ON_PREFILL=0
    if [[ "$mtp" == on ]]; then
      export SGLANG_AMD_FLASH_SPEC_VERIFY=1
      [[ "$graph" == off ]] || export SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=1
    fi
  fi

  max_running=3
  if [[ "$mode" == mono ]]; then max_running=2; fi
  command=("$python" -u -m sglang.launch_server
    --model-path "$model_path" --served-model-name Qwen3.8-Flash-Next
    --host "$host" --port "$port" --tp-size 8 --dtype bfloat16
    --weight-loader-disable-mmap
    "${qwen_loader_args[@]}"
    --no-ple-offload-embedding --attention-backend triton
    --moe-runner-backend triton --kv-cache-dtype bfloat16 --page-size 64
    --mamba-radix-cache-strategy extra_buffer
    --context-length "$context_length" --chunked-prefill-size 4096
    --max-running-requests "$max_running" --max-mamba-cache-size 6
    --max-total-tokens "$context_length" --mem-fraction-static 0.90)

  if [[ "$graph" == on ]]; then
    max_graph_bs=3
    graph_batches=(1 2 3)
    if [[ "$mode" == mono ]]; then max_graph_bs=2; graph_batches=(1 2); fi
    command+=(--cuda-graph-backend-decode full
      --cuda-graph-max-bs-decode "$max_graph_bs"
      --cuda-graph-bs-decode "${graph_batches[@]}" --disable-cuda-graph-padding)
  else
    command+=(--cuda-graph-backend-decode disabled)
  fi
  command+=(--cuda-graph-backend-prefill disabled --disable-overlap-schedule)
  [[ "$mode" == native ]] || command+=(--disable-radix-cache)
  if [[ "$mtp" == on ]]; then
    command+=(--speculative-algorithm EAGLE --speculative-num-steps 3
      --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
      --speculative-moe-runner-backend aiter)
  fi
  command+=(--reasoning-parser qwen3 --tool-call-parser qwen3_coder
    --weight-loader-prefetch-checkpoints --weight-loader-prefetch-num-threads 8)
  command+=("${extra_args[@]}")
fi

if ((dry_run)); then
  printf 'model=%s mode=%s mtp=%s graph=%s\n' "$model" "$mode" "$mtp" "$graph"
  if [[ "$model" == qwen ]]; then
    printf 'SGLANG_AMD_FLASH_NEXT_0518=%s SGLANG_AMD_FLASH_SPEC_VERIFY=%s SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=%s\n' \
      "$SGLANG_AMD_FLASH_NEXT_0518" "$SGLANG_AMD_FLASH_SPEC_VERIFY" "$SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH"
    printf 'qwen_weight_source=%s qwen_cache_root=%s\n' "$qwen_weight_source" "$qwen_cache_root"
    if ((allow_busy_gpus)); then
      printf 'SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=%s\n' "$SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"
    fi
  elif [[ "$model" == qwen4 ]]; then
    printf 'SGLANG_AMD_QWEN4_MONO=%s HIP_VISIBLE_DEVICES=%s QWEN4_PYTHON=%s\n' \
      "$SGLANG_AMD_QWEN4_MONO" "$HIP_VISIBLE_DEVICES" "$QWEN4_PYTHON"
    if [[ -n "${QWEN4_MODEL_PATH:-}" ]]; then
      printf 'QWEN4_MODEL_PATH=%s\n' "$QWEN4_MODEL_PATH"
    fi
  elif [[ "$model" == deepseek ]]; then
    printf 'SGLANG_AMD_DSV41_FULL_K2=%s SGLANG_AMD_DSV41_GRAPH=%s SGLANG_AMD_DSV41_RANK_CACHE=%s\n' \
      "$SGLANG_AMD_DSV41_FULL_K2" "$SGLANG_AMD_DSV41_GRAPH" "$SGLANG_AMD_DSV41_RANK_CACHE"
    if [[ "$mode" == mono ]]; then
      printf 'SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=%s SGLANG_AMD_DSV41_PEER_K1=%s\n' \
        "$SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8" "$SGLANG_AMD_DSV41_PEER_K1"
      printf 'SGLANG_AMD_DSV41_ENGRAM_WKV_TP8=%s SGLANG_AMD_DSV41_GREEDY_HEAD=%s SGLANG_AMD_DSV41_K3=%s\n' \
        "$SGLANG_AMD_DSV41_ENGRAM_WKV_TP8" "$SGLANG_AMD_DSV41_GREEDY_HEAD" "$SGLANG_AMD_DSV41_K3"
    fi
    if [[ "$SGLANG_AMD_DSV41_GRAPH" == 1 ]]; then
      printf 'HIP_GRAPH_ACCUMULATE_DISPATCH=%s\n' "$HIP_GRAPH_ACCUMULATE_DISPATCH"
    fi
    if ((allow_busy_gpus)); then
      printf 'SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=%s\n' "$SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"
    fi
  fi
  printf 'argv:\n'
  printf '  <%s>\n' "${command[@]}"
  exit 0
fi

# SGLang checks TP memory balance only after creating the workers. Catch
# shared-card occupancy before that expensive startup, including brief spikes.
if ! PYTHONPATH="$root_dir${PYTHONPATH:+:$PYTHONPATH}" "$python" - "$allow_busy_gpus" "${gpu_cards[@]}" <<'PY'
import sys

from sgl_amd_mono.common.gpus import gpu_usage

cards = tuple(map(int, sys.argv[2:]))
if len(cards) != len(set(cards)):
    sys.exit("launch_api.sh: HIP_VISIBLE_DEVICES must select distinct GPUs")
tp = f"TP{len(cards)}"
selection = "all eight GPUs" if len(cards) == 8 else "the four selected GPUs"
usage = gpu_usage()
if usage is None or not set(cards).issubset(usage):
    print(f"launch_api.sh: cannot read usage for {selection} from hy-smi", file=sys.stderr)
    if sys.argv[1] == "0":
        sys.exit(2)
    sys.exit(0)
busy = {
    card: usage[card]
    for card in cards
    if usage[card][0] >= 5 or usage[card][1] >= 10
}
if busy:
    detail = ", ".join(
        f"card {card}: VRAM {memory:g}%, compute {compute:g}%"
        for card, (memory, compute) in busy.items()
    )
    if sys.argv[1] == "0":
        print(
            f"launch_api.sh: {tp} requires {selection} idle; "
            f"occupied: {detail}. Wait for those jobs to finish, then retry.",
            file=sys.stderr,
        )
        sys.exit(2)
    print(f"launch_api.sh: forcing {tp} launch with occupied GPUs: {detail}", file=sys.stderr)
PY
then
  exit 2
fi

exec "${command[@]}"
