# Monokernel · SGLang inference on BW1000 (gfx936)

[Chinese version](NEW_README.md)

Monokernel (Mono) is an SGLang plugin tested with SGLang 0.5.18 on BW1000 GPUs. SGLang schedules requests and handles prefill. Mono fuses computation and communication into HIP kernels during decode and speculative verification.

## Supported models

| Model and weights | Parallelism |
| --- | --- |
| [Qwen3.8-Flash-Next BF16](sgl_amd_mono/qwen38_flash_next/gfx936/) | TP8 |
| [DeepSeek-V4.1-Flash-1017 Channel INT4 (W4A8)](sgl_amd_mono/deepseek_v41/gfx936/) | TP8 · Attention DP8 · EP8 |

### Qwen3.8-Flash-Next BF16

Both configurations used decode graphs. Native SGLang used AITER for the target model’s MoE layers. We matched runs by input hash, input and output lengths, MTP setting, and repeat count. Each row reports the median decode throughput ratio across matched pairs.

| Context window (tokens) | Input length (tokens) | MTP | Decode speedup (Mono / native SGLang) |
| ---: | ---: | :---: | ---: |
| 32,768 | 512–8,192 | Off | **1.97×** |
| 32,768 | 512–8,192 | On | **0.98×** |
| 262,144 | 512–204,800 | Off | **1.62×** |
| 262,144 | 512–204,800 | On | **1.01×** |

### DeepSeek-V4.1-Flash INT4

Both configurations used a global batch size of 1, a fixed output length of 64 tokens, and DSpark with a simulated draft acceptance rate of 60%. Native SGLang used decode graphs. Mono ran K1 and full-K2 with graphs disabled. Speedup is the ratio of mean decode throughput over three timed runs per configuration.

| Context window (tokens) | Input length (tokens) | MTP | Decode speedup (Mono / native SGLang) |
| ---: | ---: | :---: | ---: |
| 262,144 | 128 | On | **1.0494×** |
| 262,144 | 512 | On | **1.0428×** |
| 262,144 | 4,096 | On | **1.0022×** |
| 262,144 | 51,200 | On | **1.0206×** |
| 262,144 | 65,536 | On | **0.9279×** |
| 262,144 | 131,072 | On | **1.0012×** |

## First-time container setup

Use the image’s Python 3.10. DeepSeek uses the bundled SGLang build `g794ae0.dpsk` and keeps each rank’s Engram tables in host memory. HIP kernels compile on first use. Check the GPUs, compiler, and model mounts before installing the two local plugin packages and the profiling dependencies.

```bash
cd /path/to/monokernel
hy-smi
/opt/dtk/bin/hipcc --version
ls /models/{Qwen3.8-Flash-Next,DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8}/config.json

/usr/bin/python3 -m pip install --no-deps --no-build-isolation -e . -e compat/sglang0518
/usr/bin/python3 -m pip install ninja 'perfetto>=0.59.1'
/usr/bin/python3 - <<'PY'
from importlib.metadata import entry_points, version
import torch
print("SGLang", version("sglang"), "Torch", torch.__version__)
assert version("sglang").endswith("g794ae0.dpsk")
assert torch.cuda.device_count() == 8
plugins = {ep.name for ep in entry_points(group="sglang.srt.plugins")}
assert {"sgl_amd_mono", "sgl_amd_mono_flash_next_0518"} <= plugins
PY
```

### Qwen dependencies

Skip this section if you only run DeepSeek. Qwen requires SGLang build `g2b8d2b` and the matching DTK packages. Install these five wheels in a separate directory inside the container to preserve the DeepSeek environment. The command requires access to the SourceFind DTK package index.

```bash
/usr/bin/python3 -m pip install --no-deps --target /opt/qwen-flash-next \
  --index-url https://pypi.sourcefind.cn/das_nightly/dtk2604-rc4/simple/ \
  'torch==2.11.0+dtk2604.2609201441.gf74cd7' \
  'sglang==0.5.18+dtk2604.torch2110.2609201917.g2b8d2b' \
  'sglang-kernel==0.4.6.post1+dtk2604.torch2110.2609201917.g2b8d2b' \
  'lightop==0.6.0+dtk2604.torch2110.2609201832.g8cd3e1' \
  'aiter==0.1.6+dtk2604.torch2110.2609200940.g0cb699'
```

In each new Bash session, define the following function from the repository root. It selects the Qwen dependencies only for the command and its server processes. The [source check](sgl_amd_mono/qwen38_flash_next/gfx936/native_sources.json) should report 41 matching SGLang files.

```bash
cd /path/to/monokernel

run_qwen() {
  PYTHONPATH="/opt/qwen-flash-next:$PWD${PYTHONPATH:+:$PYTHONPATH}" "$@"
}

run_qwen /usr/bin/python3 - <<'PY'
from importlib.metadata import version
from sgl_amd_mono.qwen38_flash_next.gfx936.contract import validate_sources
assert version("sglang-kernel") == "0.4.6.post1+dtk2604.torch2110.2609201917.g2b8d2b"
print("Matched SGLang files", len(validate_sources()["sglang_source_sha256"]))
PY
```

## Start the API server

[launch_api.sh](launch_api.sh) supports `qwen`, `qwen4`, `glm`, and `deepseek`. The example below starts a text-only Mono server for Qwen3.8-Flash-Next with TP8. Use `--model deepseek --mode mono` for DeepSeek (default port 30353, context 262144, and automatic validation of the `/dev/shm/monokernel-dsv41-flash-ep8` weight cache); the [DeepSeek benchmark script](bench_deepseek_v41.py) can also start the server automatically.

Run these commands from the repository root. The first command uses `--dry-run` to show the launch arguments. The second starts the server in the foreground. The launcher passes arguments after `--` directly to SGLang. The `--language-model-only` flag loads only the language model.

```bash
qwen_api=(--model qwen --mode mono --model-path /models/Qwen3.8-Flash-Next
          --host 127.0.0.1 --port 30160 --context-length 32768 --mtp on --graph on)

run_qwen bash launch_api.sh "${qwen_api[@]}" --dry-run -- --language-model-only
run_qwen bash launch_api.sh "${qwen_api[@]}" -- --language-model-only
```

Once the server is ready, check its health and send a chat request from a second terminal.

```bash
curl -fsS http://127.0.0.1:30160/health
curl -fsS http://127.0.0.1:30160/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-Flash-Next",
    "messages": [{"role": "user", "content": "Describe the Moon in one sentence."}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

To use native SGLang, change `--mode mono` to `--mode native`. Use `--mtp off` to disable MTP and `--graph off` to disable decode graphs. Before changing configurations or running the benchmarks below, press `Ctrl+C` in the server terminal to stop the server and release GPU memory.

## Benchmark tools

These examples use random inputs generated with a fixed seed. Each script starts and stops its server and writes a summary, per-request results, and a server log to `bench_results/<run>/`. The Qwen table uses archived inputs, so the Qwen commands illustrate the workflow only.

### [Qwen · bench_flash_next.py](bench_flash_next.py)

Run native SGLang with AITER, then Mono, with graphs enabled and MTP disabled for both.

```bash
qwen_args=(--model qwen --model-path /models/Qwen3.8-Flash-Next --graph
           --batch-size 1 --input-len 512 --output-len 64 --context-length 32768)
SGLANG_ROCM_USE_AITER_MOE=1 run_qwen /usr/bin/python3 bench_flash_next.py "${qwen_args[@]}" \
  --mode native -- --moe-runner-backend aiter
run_qwen /usr/bin/python3 bench_flash_next.py "${qwen_args[@]}" --mode mono
```

### [DeepSeek · bench_deepseek_v41.py](bench_deepseek_v41.py)

The script defaults to Mono full-K2 with DSpark enabled and graphs disabled. The command below reproduces the Mono settings in the DeepSeek table. Remove `SGLANG_SIMULATE_ACC_LEN=4` to measure the actual acceptance rate. To disable DSpark, also add `--no-mtp`.

```bash
SGLANG_SIMULATE_ACC_LEN=4 /usr/bin/python3 bench_deepseek_v41.py \
  --context-length 262144 --batch-size 1 \
  --input-len 128 512 4096 51200 65536 131072 --output-len 64 \
  --warmups 2 --repeats 3
```

Compare mean decode throughput using `decode_tps_mean` in `summary.csv`. Check input hashes, output IDs, and speculative verification counts in `results.json`. For DeepSeek, check `k1_launches` and `full_k2_launches` to confirm that the fused kernels ran.

## Profiling and debugging

Capture two decode steps separately to keep profiling overhead out of the benchmark. Drag the corresponding trace file from `profiles/` into the [Perfetto UI](https://ui.perfetto.dev/).

```bash
run_qwen /usr/bin/python3 -m tools.profile_flash_next_serving --mode mono \
  --model-path /models/Qwen3.8-Flash-Next --decode-graph --mono-only --cu-stages --cu-steps 2

/usr/bin/python3 -m tools.profile_deepseek_v41_serving serving --cu-steps 2
```

Before profiling DeepSeek, install galaxyprof and its DeepSeek adapter in `build/galaxyprof-install` or set `GALAXYPROF_PREFIX` to the installation root. [Build and installation](galaxyprof/DESIGN.md#6-构建安装和使用)

| Profiler | Trace file | What to inspect |
| --- | --- | --- |
| [Qwen](tools/profile_flash_next_serving.py) | `inference.mono_only.cu_stages.json.gz` | GDN, QSA, and MoE computation and synchronization on each rank |
| [DeepSeek](tools/profile_deepseek_v41_serving.py) | `deepseek_v41_serving_per_cu.pftrace` | K1 and K2 by layer, expert exchange, and work distribution across compute units |

**Example DeepSeek DSpark tracks**

```text
rank 0 (device stages)
├── Decode Step
├── Target Verify
├── CPU target
├── CPU draft
├── K1 launches by layer
├── K2 launches by layer
└── grid (all CUs): active work

rank 0 (per-CU occupancy)
├── SE0.SH0.CU0
├── SE0.SH0.CU1
└── …
```

Select a round in `Target Verify`, zoom in on K1 and K2 for one layer, and compare the CU tracks across ranks at the same point in time. At batch size 1, only the rank handling the request runs K1. All eight ranks participate in K2. To investigate gaps on a CU track, match entries by rank, step, and layer in `grid-stages.csv` and `cu-stages.csv.gz`. This separates unassigned work from waits at barriers and waits for other GPUs.
