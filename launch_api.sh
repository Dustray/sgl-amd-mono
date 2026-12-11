#!/usr/bin/env bash
# Unified API launcher. Use --dry-run to inspect the launch command.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash launch_api.sh [options] [-- extra-sglang-args]

  --model qwen|qwen4|glm  Default: qwen
  --mode native|mono     Default: native
  --mtp on|off           Default: on for Qwen and GLM, off for Qwen4
  --graph on|off         Default: on
  --no-mtp, --no-graph   Short forms for off
  --model-path PATH      Override the selected checkpoint
  --host HOST            Default: 127.0.0.1
  --port PORT            Default: 30160 (Qwen and Qwen4), 30253 (GLM)
  --context-length N     Default: 262144 (Qwen), 4096 (Qwen4), 1048576 (GLM)
  --report-dir DIR       Mono runtime report directory
  --stage-weights-dir DIR     GLM weight staging parent (default: /dev/shm)
  --staged-model-path DIR    Reuse an already staged GLM checkpoint
  --no-stage            GLM: read original weights directly, without a copy
  --qwen-cache-root DIR  Qwen TP8 presharded cache (default: /dev/shm/monokernel-qwen38-flash-next-tp8)
  --build-qwen-cache     Internal Qwen cache build flag; use tools/prepare_qwen_tp8_cache.py
  --python PATH          Default: /usr/bin/python3
  --allow-busy-gpus      Qwen and Qwen4: launch despite GPU occupancy and TP memory imbalance
  --dry-run              Validate and print argv without starting a service

Qwen supports native/mono, MTP on/off and graph on/off. Qwen4 supports
TP4 native/mono and graph on/off with MTP off. GLM mono currently requires
--mtp off. GLM native is unavailable in the installed SGLang build.
EOF
}

die() {
  printf 'launch_api.sh: %s\n' "$*" >&2
  exit 2
}

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model=qwen
mode=native
mtp=
graph=on
host=127.0.0.1
port=
context_length=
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
extra_args=()
gpu_cards=(0 1 2 3 4 5 6 7)

while (($#)); do
  case "$1" in
    --model|--mode|--mtp|--graph|--model-path|--host|--port|--context-length|--report-dir|--stage-weights-dir|--staged-model-path|--qwen-cache-root|--python)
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
        --report-dir) report_dir="$2" ;;
        --stage-weights-dir) stage_weights_dir="$2" ;;
        --staged-model-path) staged_model_path="$2" ;;
        --qwen-cache-root) qwen_cache_root="$2" ;;
        --python) python="$2" ;;
      esac
      shift 2
      ;;
    --no-mtp) mtp=off; shift ;;
    --no-graph) graph=off; shift ;;
    --allow-busy-gpus) allow_busy_gpus=1; shift ;;
    --no-stage) no_stage=1; shift ;;
    --build-qwen-cache) build_qwen_cache=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    --help|-h) usage; exit 0 ;;
    --) shift; extra_args=("$@"); break ;;
    *) die "unknown option $1 (put SGLang arguments after --)" ;;
  esac
done

[[ "$model" == qwen || "$model" == qwen4 || "$model" == glm ]] || die "--model must be qwen, qwen4 or glm"
[[ "$mode" == native || "$mode" == mono ]] || die "--mode must be native or mono"
[[ "$graph" == on || "$graph" == off ]] || die "--graph must be on or off"
[[ -n "$host" ]] || die "--host cannot be empty"
[[ -x "$python" ]] || die "Python interpreter is not executable: $python"
[[ "$model" != qwen4 ]] || mtp="${mtp:-off}"
mtp="${mtp:-on}"
[[ "$model" == glm ]] || port="${port:-30160}"

if [[ "$model" == glm ]]; then
  ((build_qwen_cache == 0)) || die "--build-qwen-cache is only valid for Qwen"
  ((allow_busy_gpus == 0)) || die "--allow-busy-gpus is only supported for Qwen"
  [[ "$mode" == mono ]] || die "GLM native is unavailable: this SGLang install has no GLM5Next native model; use --mode mono"
  [[ "$mtp" == off ]] || die "GLM mono does not support MTP yet; pass --mtp off"
  ((${#extra_args[@]} == 0)) || die "GLM's owned-cache launcher does not accept extra SGLang arguments"
  [[ -n "$port" ]] || port=30253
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

[[ "$port" =~ ^[0-9]+$ ]] && ((10#$port >= 1 && 10#$port <= 65535)) || die "--port must be 1..65535"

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
