# Monokernel · SGLang on BW1000 (gfx936)

本项目以 SGLang 插件的形式提供，在BW1000卡和SGLang0.5.18中调试。SGLang 负责请求调度和预填充，Monokernel（Mono）将解码和推测验证中的多步计算与通信合并到 HIP 内核中。

This SGLang plugin targets small-batch text generation on eight BW1000 GPUs. SGLang handles scheduling and prefill. Monokernel (Mono) fuses computation and communication into HIP kernels to reduce launches per layer during decode and speculative verification.

## 适配模型 / Supported models

| 模型与权重 / Model and weights | 并行配置 / Parallelism |
| --- | --- |
| [Qwen3.8-Flash-Next BF16](sgl_amd_mono/qwen38_flash_next/gfx936/) | TP8 |
| [DeepSeek-V4.1-Flash-1017 Channel INT4 (W4A8)](sgl_amd_mono/deepseek_v41/gfx936/) | TP8 · Attention DP8 · EP8 |

### Qwen3.8-Flash-Next BF16

两侧均开启 Decode Graph。两列基线分别使用 AITER 和 Triton 执行原生目标模型的 MoE。按输入哈希、输入输出长度、MTP 设置和重复次数匹配用例，逐例求比值后在每组取中位数。

Both sides use Decode Graph. The two native baselines differ in the target model’s MoE backend. Cases were matched by input hash, input and output lengths, MTP setting and repeat count. Each cell is the median of the per-case speedups.

| 上下文窗口 / Context window | 输入 / Input | 用例数 / Cases | MTP | Mono / Native AITER | Mono / Native Triton |
| ---: | ---: | ---: | :---: | ---: | ---: |
| 32,768 | 512–8,192 | 41 | Off | **1.97×** | 2.97× |
| 32,768 | 512–8,192 | 41 | On | **0.98×** | 1.36× |
| 262,144 | 512–204,800 | 52 | Off | **1.62×** | 2.41× |
| 262,144 | 512–204,800 | 52 | On | **1.01×** | 1.37× |

每种 MTP 设置下，短窗口含 16 个代码用例和 25 个长度组合，长窗口含 50 个固定输出 512 的扫描点和 2 个额外用例。开启 MTP 后，Mono 与原生 AITER 的中位表现接近。

For each MTP setting, the short window covers 16 code cases and 25 length combinations. The long window covers 50 input lengths with a fixed 512-token output plus two additional cases. With EAGLE enabled, median performance is close to native AITER.

### DeepSeek-V4.1-Flash INT4

原生 SGLang 使用 Decode Graph、DeepEP 和 `deep_gemm`，Mono 使用 eager full-K2。两侧窗口均为 262,144，按相同输入下两组平均解码吞吐量之比计算。DSpark 的块大小为 5。

Native SGLang uses Decode Graph, DeepEP and `deep_gemm`. Mono uses eager full-K2. Both use a 262,144-token window. Each speedup is the ratio of mean decode throughputs for matching inputs. DSpark uses a block size of 5.

| 输入 → 输出 / Input → output | 每侧请求数 / Requests per side | DSpark Off | DSpark On |
| ---: | ---: | ---: | ---: |
| 512 → 64 | 6 | **1.45×** | 0.99× |
| 261,888 → 16 | 1 | **1.47×** | 1.00× |

长输入仅测一次。短输入的输出 ID 完全相同的配对数为 DSpark 关闭时 0/6、开启时 4/6，开启时验证轮数也有差异。以上比值仅描述归档请求的解码表现，生成一致性仍需单独验证。

The long input has one sample per side. For the short input, output IDs matched in 0/6 pairs with DSpark off and 4/6 with it on. Verification counts also varied with DSpark. These ratios describe the recorded decode workloads. Output parity requires separate validation.


## 创建容器 / Create the container

在宿主机执行。按实际部署调整左侧挂载路径，保留容器内路径。GLM 挂载沿用原环境，本页只涉及上面两个模型。

Run on the host. Adjust the host side of each mount as needed and keep the container paths below. The GLM mount is retained from the original environment. This guide covers the two models above.

```bash
docker run -itd \
  --network=host \
  --ipc=host \
  --name sglang_dsv41fi4 \
  --shm-size=16G \
  --device=/dev/kfd \
  --device=/dev/mkfd \
  --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /public/opendas/DL_DATA/llm-models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/:/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/:ro \
  -v /public/opendas/DL_DATA/llm-models/Qwen3.8-Flash-Next/:/models/Qwen3.8-Flash-Next/:ro \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  42.228.13.241:5000/jenkins/model_test_env/sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-20261113-1751-dpskv4 \
  /bin/bash

docker exec -it sglang_dsv41fi4 /bin/bash
```

## 首次进入容器 / First-time setup

使用镜像自带的 Python 3.10。DeepSeek 使用镜像中的 SGLang `g794ae0.dpsk`，Engram 表按 rank 存放在主机内存中。首次启动会编译 HIP 内核。先检查设备、编译器和模型挂载，再安装两个本地插件包及采集依赖。

Use the image’s Python 3.10. DeepSeek uses the bundled SGLang `g794ae0.dpsk` and stores per-rank Engram tables in host memory. HIP kernels compile on first use. Check the devices, compiler and model mounts, then install both local packages and the profiling dependencies.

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

### Qwen 专用依赖 / Qwen dependencies

仅运行 DeepSeek 时可跳过。Qwen 需要 `g2b8d2b` 及配套的 DTK 软件包。以下命令将五个 wheel 安装到容器内的独立目录，保留 DeepSeek 环境。需能访问 SourceFind 的 DTK 包索引。

Skip this step for DeepSeek alone. Qwen requires `g2b8d2b` and matching DTK packages. Install the five wheels in a separate directory inside the container to preserve the DeepSeek environment. This requires access to the SourceFind DTK package index.

```bash
/usr/bin/python3 -m pip install --no-deps --target /opt/qwen-flash-next \
  --index-url https://pypi.sourcefind.cn/das_nightly/dtk2604-rc4/simple/ \
  'torch==2.11.0+dtk2604.2609201441.gf74cd7' \
  'sglang==0.5.18+dtk2604.torch2110.2609201917.g2b8d2b' \
  'sglang-kernel==0.4.6.post1+dtk2604.torch2110.2609201917.g2b8d2b' \
  'lightop==0.6.0+dtk2604.torch2110.2609201832.g8cd3e1' \
  'aiter==0.1.6+dtk2604.torch2110.2609200940.g0cb699'
```

每次进入新 Bash 会话后，在仓库根目录定义以下函数。它只为 Qwen 命令及其服务进程切换依赖。校验通过后应显示 41 个匹配的 SGLang 源文件。

Define this function in the repository root in each new Bash session. It selects the Qwen stack only for the command and its server processes. The [source check](sgl_amd_mono/qwen38_flash_next/gfx936/native_sources.json) should report 41 matching SGLang files. Keep the launcher’s `--language-model-only` flag.

```bash
cd /path/to/monokernel

python - <<'PY'
from importlib.metadata import version
from sgl_amd_mono.qwen38_flash_next.gfx936.contract import validate_sources
assert version("sglang-kernel") == "0.4.6.post1+dtk2604.torch2110.2609201917.g2b8d2b"
print("Matched SGLang files", len(validate_sources()["sglang_source_sha256"]))
PY
```

## 基准工具 / Benchmark tools

以下示例使用固定种子的随机输入。脚本自动启动和关闭服务，将摘要、逐请求结果及服务日志写入 `bench_results/<run>/`。Qwen 表格使用归档输入，示例只演示运行方法。

These single-case examples use seeded random inputs. Each script starts and stops the server and writes a summary, request records and server log to `bench_results/<run>/`. The Qwen table uses archived prompts, so the examples demonstrate the workflow only.

### [Qwen · bench_flash_next.py](bench_flash_next.py)

按顺序运行原生 Triton、原生 AITER 和 Mono，均开启 Graph、关闭 MTP。

Run native Triton, native AITER and Mono in sequence with Graph enabled and MTP disabled.

```bash
qwen_args=(--model qwen --model-path /models/Qwen3.8-Flash-Next --graph
           --batch-size 1 --input-len 512 --output-len 64 --context-length 32768)
python bench_flash_next.py "${qwen_args[@]}" --mode native
SGLANG_ROCM_USE_AITER_MOE=1 python bench_flash_next.py "${qwen_args[@]}" \
  --mode native -- --moe-runner-backend aiter
python bench_flash_next.py "${qwen_args[@]}" --mode mono
```

### [DeepSeek · bench_deepseek_v41.py](bench_deepseek_v41.py)

此入口默认使用 Mono full-K2 和 DSpark。下例沿用表中短输入的窗口与重复次数，先关闭 DSpark，再开启。

This entry point runs Mono full-K2 with DSpark by default. These commands use the short-input window and repeat count from the table, first with DSpark off and then with it on.

```bash
ds_args=(--context-length 262144 --input-len 512 --output-len 64 --repeats 6)
/usr/bin/python3 bench_deepseek_v41.py "${ds_args[@]}" --no-mtp
/usr/bin/python3 bench_deepseek_v41.py "${ds_args[@]}"
```

用 `summary.csv` 的 `decode_tps_mean` 计算比值。在 `results.json` 中核对输入哈希、输出 ID 和推测验证轮数。DeepSeek 的 `k1_launches` 和 `full_k2_launches` 可确认融合内核已执行。

Use `decode_tps_mean` in `summary.csv` for ratios. Check input hashes, output IDs and speculative verification counts in `results.json`. For DeepSeek, inspect `k1_launches` and `full_k2_launches` to confirm that the fused kernels ran.

## 工具展示 / Perfetto walkthrough

单独采集两步解码，避免采集开销影响基准。将 `profiles/` 下生成的对应文件拖入 [Perfetto UI](https://ui.perfetto.dev/)。

Capture two steps separately from the benchmark to keep profiling overhead out of the comparison. Drag the corresponding file under `profiles/` into [Perfetto UI](https://ui.perfetto.dev/).

```bash
python -m tools.profile_flash_next_serving --mode mono \
  --model-path /models/Qwen3.8-Flash-Next --decode-graph --mono-only --cu-stages --cu-steps 2

python -m tools.profile_deepseek_v41_serving serving --cu-steps 2
```

| 采集工具 / Profiler | 打开文件 / Trace file | 观察内容 / What to inspect |
| --- | --- | --- |
| [Qwen](tools/profile_flash_next_serving.py) | `inference.mono_only.cu_stages.json.gz` | 各 rank 的 GDN、QSA、MoE 计算与同步 / GDN, QSA, MoE and synchronization across ranks |
| [DeepSeek](tools/profile_deepseek_v41_serving.py) | `deepseek_v41_serving_per_cu.pftrace` | 逐层 K1/K2、专家交换和各计算单元的工作分布 / K1 and K2 by layer, expert exchange and work distribution across compute units |

**DeepSeek DSpark 轨道示例 / Example DeepSeek DSpark tracks**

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

在 `Target Verify` 选中一轮，放大同一层的 K1 和 K2，再对齐查看各 rank 的 CU 轨道。BS1 下只有接收请求的 rank 执行 K1，八个 rank 都参与 K2。若某些 CU 出现空档，可按 rank、step、layer 对照 `grid-stages.csv` 和 `cu-stages.csv.gz`，区分未分配工作、同步等待和跨卡等待。

Select a round in `Target Verify`, zoom into K1 and K2 for one layer, then compare CU tracks across ranks at the same point. At batch size one, only the request’s rank runs K1 and all eight ranks participate in K2. For gaps on a CU track, match rank, step and layer in `grid-stages.csv` and `cu-stages.csv.gz` to distinguish unassigned work, barrier waits and peer waits.
