# Monokernel · BW1000（gfx936）上的 SGLang 推理

[英文版](NEW_README_en.md)

本项目以 SGLang 插件的形式提供，在 BW1000 上使用 SGLang 0.5.18 调试。SGLang 负责请求调度和预填充，Monokernel（Mono）将解码和推测验证中的多步计算与通信合并到 HIP 内核中。

## 适配模型

| 模型与权重 | 并行配置 |
| --- | --- |
| [Qwen3.8-Flash-Next BF16](sgl_amd_mono/qwen38_flash_next/gfx936/) | TP8 |
| [DeepSeek-V4.1-Flash-1017 Channel INT4 (W4A8)](sgl_amd_mono/deepseek_v41/gfx936/) | TP8 · 注意力 DP8 · EP8 |

### Qwen3.8-Flash-Next BF16

两侧均开启解码 Graph。原生 SGLang 使用 AITER 执行目标模型的 MoE。按输入哈希、输入输出长度、MTP 设置和重复次数匹配测试，逐项计算解码吞吐量之比，再取各组中位数。

| 上下文窗口（token） | 输入长度（token） | MTP | 解码加速比（Mono / 原生 SGLang） |
| ---: | ---: | :---: | ---: |
| 32,768 | 512–8,192 | 关 | **1.97×** |
| 32,768 | 512–8,192 | 开 | **0.98×** |
| 262,144 | 512–204,800 | 关 | **1.62×** |
| 262,144 | 512–204,800 | 开 | **1.01×** |

### DeepSeek-V4.1-Flash INT4

整机 BS1，每次请求固定输出 64 个 token。两侧均开启 DSpark，模拟 60% 的草稿接受率。原生 SGLang 开启解码 Graph，Mono 使用 K1 和 full-K2，关闭 Graph。加速比按两侧各三次计时的平均解码吞吐量计算。

| 上下文窗口（token） | 输入长度（token） | MTP | 解码加速比（Mono / 原生 SGLang） |
| ---: | ---: | :---: | ---: |
| 262,144 | 128 | 开 | **1.0494×** |
| 262,144 | 512 | 开 | **1.0428×** |
| 262,144 | 4,096 | 开 | **1.0022×** |
| 262,144 | 51,200 | 开 | **1.0206×** |
| 262,144 | 65,536 | 开 | **0.9279×** |
| 262,144 | 131,072 | 开 | **1.0012×** |

## 首次进入容器

使用镜像自带的 Python 3.10。DeepSeek 使用镜像中的 SGLang `g794ae0.dpsk`，Engram 表按 rank 存放在主机内存中。首次启动会编译 HIP 内核。先检查设备、编译器和模型挂载，再安装两个本地插件包及采集依赖。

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

### Qwen 专用依赖

仅运行 DeepSeek 时可跳过。Qwen 需要 `g2b8d2b` 及配套的 DTK 软件包。以下命令将五个 wheel 安装到容器内的独立目录，保留 DeepSeek 环境。需能访问 SourceFind 的 DTK 包索引。

```bash
/usr/bin/python3 -m pip install --no-deps --target /opt/qwen-flash-next \
  --index-url https://pypi.sourcefind.cn/das_nightly/dtk2604-rc4/simple/ \
  'torch==2.11.0+dtk2604.2609201441.gf74cd7' \
  'sglang==0.5.18+dtk2604.torch2110.2609201917.g2b8d2b' \
  'sglang-kernel==0.4.6.post1+dtk2604.torch2110.2609201917.g2b8d2b' \
  'lightop==0.6.0+dtk2604.torch2110.2609201832.g8cd3e1' \
  'aiter==0.1.6+dtk2604.torch2110.2609200940.g0cb699'
```

每次进入新 Bash 会话后，在仓库根目录定义以下函数。它只为 Qwen 命令及其服务进程切换依赖。[源码校验](sgl_amd_mono/qwen38_flash_next/gfx936/native_sources.json)通过后应显示 41 个匹配的 SGLang 源文件。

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

## 启动 API 服务

[launch_api.sh](launch_api.sh) 支持 `qwen`、`qwen4`、`glm` 和 `deepseek`。下例使用 Qwen3.8-Flash-Next，以 TP8 启动 Mono 文本服务。DeepSeek 使用 `--model deepseek --mode mono`（默认端口 30353，context 262144，自动校验并使用 `/dev/shm/monokernel-dsv41-flash-ep8` 权重分片缓存），也可用下方的 [DeepSeek 基准脚本](bench_deepseek_v41.py)自动启动服务。

在仓库根目录执行。第一条命令用 `--dry-run` 检查启动参数，第二条在前台启动服务。`--` 后的参数直接传给 SGLang，`--language-model-only` 指定只加载语言模型。

```bash
qwen_api=(--model qwen --mode mono --model-path /models/Qwen3.8-Flash-Next
          --host 127.0.0.1 --port 30160 --context-length 32768 --mtp on --graph on)

run_qwen bash launch_api.sh "${qwen_api[@]}" --dry-run -- --language-model-only
run_qwen bash launch_api.sh "${qwen_api[@]}" -- --language-model-only
```

待服务就绪后，在另一个终端检查服务状态并调用聊天接口。

```bash
curl -fsS http://127.0.0.1:30160/health
curl -fsS http://127.0.0.1:30160/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-Flash-Next",
    "messages": [{"role": "user", "content": "用一句话介绍月球。"}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

要切换到原生 SGLang，将 `--mode mono` 改为 `--mode native`。可用 `--mtp off` 和 `--graph off` 分别关闭 MTP 和解码 Graph。切换配置或运行下方基准前，在服务终端按 `Ctrl+C` 停止服务并释放显存。

## 基准工具

以下示例使用固定种子的随机输入。脚本自动启动和关闭服务，将摘要、逐请求结果及服务日志写入 `bench_results/<run>/`。Qwen 表格使用归档输入，示例只演示运行方法。

### [Qwen · bench_flash_next.py](bench_flash_next.py)

依次运行原生 SGLang（AITER）和 Mono，均开启 Graph、关闭 MTP。

```bash
qwen_args=(--model qwen --model-path /models/Qwen3.8-Flash-Next --graph
           --batch-size 1 --input-len 512 --output-len 64 --context-length 32768)
SGLANG_ROCM_USE_AITER_MOE=1 run_qwen /usr/bin/python3 bench_flash_next.py "${qwen_args[@]}" \
  --mode native -- --moe-runner-backend aiter
run_qwen /usr/bin/python3 bench_flash_next.py "${qwen_args[@]}" --mode mono
```

### [DeepSeek · bench_deepseek_v41.py](bench_deepseek_v41.py)

此入口默认使用 Mono full-K2 和 DSpark，关闭 Graph。下例复现上表的 Mono 测试条件。要测自然接受率，去掉 `SGLANG_SIMULATE_ACC_LEN=4`。要关闭 DSpark，再加上 `--no-mtp`。

```bash
SGLANG_SIMULATE_ACC_LEN=4 /usr/bin/python3 bench_deepseek_v41.py \
  --context-length 262144 --batch-size 1 \
  --input-len 128 512 4096 51200 65536 131072 --output-len 64 \
  --warmups 2 --repeats 3
```

用 `summary.csv` 的 `decode_tps_mean` 比较平均解码吞吐量。在 `results.json` 中核对输入哈希、输出 ID 和推测验证轮数。DeepSeek 的 `k1_launches` 和 `full_k2_launches` 可确认融合内核已执行。

## 性能分析与调试

单独采集两步解码，避免采集开销影响基准。将 `profiles/` 下生成的对应文件拖入 [Perfetto UI](https://ui.perfetto.dev/)。

DeepSeek 首次采集前需安装 galaxyprof 和 DeepSeek 适配器。默认安装目录为 `build/galaxyprof-install`，其他路径通过 `GALAXYPROF_PREFIX` 指定。[构建与安装](galaxyprof/DESIGN.md#6-构建安装和使用)

```bash
run_qwen /usr/bin/python3 -m tools.profile_flash_next_serving --mode mono \
  --model-path /models/Qwen3.8-Flash-Next --decode-graph --mono-only --cu-stages --cu-steps 2

/usr/bin/python3 -m tools.profile_deepseek_v41_serving serving --cu-steps 2
```

| 采集工具 | 打开文件 | 观察内容 |
| --- | --- | --- |
| [Qwen](tools/profile_flash_next_serving.py) | `inference.mono_only.cu_stages.json.gz` | 各 rank 的 GDN、QSA、MoE 计算与同步 |
| [DeepSeek](tools/profile_deepseek_v41_serving.py) | `deepseek_v41_serving_per_cu.pftrace` | 逐层 K1/K2、专家交换和各计算单元的工作分布 |

**DeepSeek DSpark 轨道示例**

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
