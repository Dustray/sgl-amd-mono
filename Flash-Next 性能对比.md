# Qwen3.8-Flash-Next BF16：原生 vs Monokernel 性能

## 2026-12-14 Native AITER MoE 复测

12 月 5 日的 BF16 Native 基线使用 Triton target MoE，MTP on 的 draft runner 参数为 AITER。本次用 `--moe-runner-backend aiter` 与 `SGLANG_ROCM_USE_AITER_MOE=1` 启用 HCU 的 BF16 AITER MoE。当前 AITER 包为这一专家形状调用 BoltOps Triton 内核。服务使用仓库锁定的 SGLang `g2b8d2b`、Torch `gf74cd7`、LightOp `g8cd3e1` 和 AITER `g0cb699`，保留 8 × gfx936 TP8、batch 1、BF16 KV、Triton attention、4096-token prefill chunk、decode Graph、radix/overlap 关闭和 EAGLE 3/1/4 配置。[参数稽核](bench_results/qwen_native_aiter_20261214_123907/server-argument-audit.json) · [输入与轮次计划](bench_results/qwen_native_aiter_20261214_123907/workload-plan.json)

短表沿用 32768-token 窗口，最长输入为 8192 tokens。长表和固定输出 512 的 50 点扫描沿用 262144-token 窗口。使用归档的输入 IDs、输出预算、轮次和预热。MTP off 的 P99 为逐 token SSE 间隔，MTP on 为非空 SSE 块间间隔。[逐用例数据](bench_results/qwen_native_aiter_20261214_123907/comparison.csv) · [按工作负载汇总](bench_results/qwen_native_aiter_20261214_123907/workload-summary.csv)

逐格 decode 吞吐提升的中位数，短表 MTP off/on 为 51.0% / 43.6%，5×5 补测为 51.1% / 39.1%。对应的 P99 中位降幅为 32.8% / 27.1% 和 32.9% / 26.7%。四张短表共 82 格、200 次正式请求，各格吞吐均提升。以下为历史 Native Triton → 本次 Native AITER。

| 窗口 | MTP | 输入 → 输出 | Decode tok/s | TPOT ms | P99 ms |
|---:|---|---|---:|---:|---:|
| 32768 | off | 512 → 64 | 22.55 → 34.97 | 44.35 → 28.60 | 45.68 → 29.69 |
| 32768 | off | 8192 → 512 | 21.07 → 31.61 | 47.47 → 31.64 | 49.70 → 33.55 |
| 32768 | off | 8192 → 8192 | 21.04 → 31.63 | 47.54 → 31.61 | 49.84 → 33.48 |
| 262144 | off | 8192 → 16384 | 21.01 → 31.58 | 47.60 → 31.67 | 49.92 → 33.59 |
| 262144 | off | 204800 → 256 | 20.58 → 30.34 | 48.58 → 32.96 | 49.92 → 34.48 |
| 262144 | on | 8192 → 16384 | 54.77 → 82.28 | 18.26 → 12.15 | 58.55 → 42.82 |
| 262144 | on | 204800 → 256 | 38.36 → 52.81 | 26.07 → 18.93 | 62.18 → 46.77 |

8192→16384 的固定输出预算包含 EOS 后续写。按两边共同的 EOS 前窗口计算，MTP off 的 7197 个 token 为 21.11→31.75 tok/s，MTP on 的 6319 个 token 为 54.27→77.58 tok/s。[共同 EOS 前窗口](bench_results/qwen_native_aiter_20261214_123907/long-output-pre-eos.json)

固定 512 输出的 50 个输入长度覆盖 512–204800 tokens，两种 MTP 配置下各 50 点均提升。MTP off 的 decode 增幅为 44.1%–53.0%，中位 48.3%，逐 token P99 中位下降 31.5%。MTP on 的 decode 增幅为 0.5%–50.2%，中位 36.8%，块间 P99 中位下降 25.3%。以下为历史 Native Triton → 本次 Native AITER 的 decode tok/s。[固定 512 输出数据](bench_results/qwen_native_aiter_20261214_123907/context-sweep.csv)

| 输入 tokens | MTP off | MTP on |
|---:|---:|---:|
| 512 | 22.35 → 34.18 | 47.43 → 68.77 |
| 8192 | 21.17 → 31.88 | 46.03 → 64.61 |
| 65536 | 20.85 → 31.02 | 43.14 → 55.13 |
| 204800 | 20.28 → 29.23 | 42.92 → 55.59 |

186 格、306 次正式请求共生成 188,544 个 token，核对了 127,873 次 target Graph 回放。所有正式请求达到输出预算、零前缀命中和零 eager decode。两种 MTP on 窗口均捕获 target verify、draft decode 和 draft extend Graph。历史 Triton 与本次 AITER 在 18 个配对请求上输出 ID 完全一致。受外部 GPU 进程影响的一次预热和一次正式试跑均已丢弃并重试。服务退出后八卡均空闲。[运行核验](bench_results/qwen_native_aiter_20261214_123907/validation.json)

## 2026-12-08 优化版 Mono 全量复测

复跑 12 月 5 日对话中已有的九项 Mono 数据，共 188 个用例、310 个正式请求。使用本次请求开始时的工作树快照，基于 20088df，包含当时暂存的 GDN 和 Post 源码。原始提示词、MTP 配置、窗口、缓存池、输出预算和各用例轮次沿用归档。同窗口及 MTP 配置的用例共用服务进程，保留各项预热。Native 列使用 12 月 5 日归档。[逐用例 CSV](bench_results/qwen_mono_rerun_20261208/replay_comparison.csv) · [九项汇总](bench_results/qwen_mono_rerun_20261208/workload_summary.csv) · [50 点交互曲线](bench_results/qwen_mono_rerun_20261208/context_sweep.html)

下表先按用例计算新旧 Mono 的比值，再在每项工作负载内取中位数。MTP off 的 P99 使用逐 token SSE 间隔，MTP on 使用块间间隔。

| 工作负载 | 用例数 | 吞吐变化中位数 | P99 变化中位数 | 提速用例 |
|---|---:|---:|---:|---:|
| 短上下文真实输入，MTP off | 16 | +24.5% | -18.1% | 16/16 |
| 短上下文 5×5，MTP off | 25 | +27.4% | -19.9% | 25/25 |
| 短上下文真实输入，MTP on | 16 | +7.0% | -7.6% | 13/16 |
| 短上下文 5×5，MTP on | 25 | +8.2% | -5.7% | 24/25 |
| 长窗口真实输入，MTP off | 2 | +21.6% | -15.9% | 2/2 |
| 50 点上下文扫描，MTP off | 50 | +21.5% | -16.1% | 50/50 |
| 长窗口真实输入，MTP on | 2 | +14.1% | -8.5% | 2/2 |
| 小说与前端任务，MTP on | 2 | +3.7% | -6.1% | 2/2 |
| 50 点上下文扫描，MTP on | 50 | +8.7% | -8.3% | 47/50 |

长窗口 MTP off 的 8192→16384 和 204800→256 从 48.06→60.30 和 35.02→41.22 tok/s，MTP on 分别从 70.69→80.67 和 46.76→53.30 tok/s。204800→512 的上下文扫描从 34.92→41.76 tok/s（off）和 52.95→59.86 tok/s（on）。小说和前端任务分别从 50.44→51.29 和 82.76→87.52 tok/s，两个平均 verify 轮都从约 44 ms 降到约 41 ms。

MTP on 共 7 格吞吐略降，其中 4096→4096 从 73.07 降到 70.20 tok/s。该格平均 verify 轮从 44.34 降到 42.64 ms，每轮输出也从 3.24 降到 2.99 tokens。GPU 占用变化的请求已排除并重试。138,449 次 decode 或 target verify 均核对了八 rank Graph 回放。四种配置的五个 HIP 库有一致的 SHA256，八 rank graph/eager 对照通过。MTP off 的 serving shadow 通过，MTP on 的 Native 参考 logits 重复运行无法复现。[原始结果目录](bench_results/qwen_mono_rerun_20261208/results/)

## 2026-12-05 真实代码输入 Decode 对照，Graph 开启，MTP 关闭

Qwen3.8-Flash-Next BF16，8 × gfx936，TP8，batch 1。两边共用权重、BF16 KV、Triton attention/MoE 配置和 4096-token chunked prefill，关闭 radix cache 与 overlap。Native 使用镜像自带的默认 Triton MoE kernel 配置。每组使用同一份真实仓库代码输入及同一组 token IDs。每边预热一次，每轮清空缓存，贪心生成并忽略 EOS 以达到表中输出预算。[输入、长度和哈希清单](bench_results/qwen_real_decode_20261205/prompts/manifest.json)

表中成对数字为 **Mono / Native**。Decode tok/s 和平均 TPOT 从首 token 到末 token 计算。P50、P95、P99 取该组所有正式轮次中相邻输出 token 的 SSE 到达间隔，单位为 ms。每轮的 Graph 计数均与 decode 步数吻合。

### 短上下文，32768-token 窗口

| 输入→输出 | 次数 | Decode tok/s | Mono 加速 | TPOT ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512→64 | 3 | 53.95 / 22.55 | 2.39× | 18.54 / 44.35 | 18.32 / 44.25 | 19.78 / 45.31 | 20.20 / 45.68 |
| 512→256 | 3 | 54.07 / 22.48 | 2.40× | 18.49 / 44.48 | 18.25 / 44.35 | 19.80 / 45.50 | 20.27 / 46.09 |
| 512→512 | 3 | 54.51 / 22.30 | 2.44× | 18.34 / 44.85 | 18.21 / 44.74 | 19.25 / 46.09 | 20.34 / 46.72 |
| 512→1,024 | 2 | 53.84 / 21.98 | 2.45× | 18.57 / 45.49 | 18.42 / 45.45 | 19.79 / 46.99 | 20.62 / 47.72 |
| 2,048→64 | 3 | 50.09 / 21.26 | 2.36× | 19.96 / 47.03 | 19.79 / 46.78 | 21.45 / 48.43 | 21.74 / 48.81 |
| 2,048→256 | 3 | 50.18 / 21.24 | 2.36× | 19.93 / 47.08 | 19.77 / 46.90 | 20.77 / 48.52 | 21.64 / 49.09 |
| 2,048→512 | 3 | 50.14 / 21.19 | 2.37× | 19.94 / 47.20 | 19.78 / 47.02 | 21.00 / 48.61 | 21.74 / 49.20 |
| 2,048→2,048 | 2 | 49.96 / 21.12 | 2.37× | 20.02 / 47.35 | 19.83 / 47.17 | 21.12 / 48.77 | 21.79 / 49.42 |
| 4,096→64 | 3 | 48.95 / 21.09 | 2.32× | 20.43 / 47.42 | 20.38 / 47.26 | 21.26 / 48.88 | 21.83 / 49.04 |
| 4,096→512 | 3 | 49.70 / 21.10 | 2.36× | 20.12 / 47.39 | 19.92 / 47.19 | 21.21 / 48.89 | 22.10 / 49.63 |
| 4,096→1,024 | 2 | 49.75 / 21.04 | 2.36× | 20.10 / 47.53 | 19.90 / 47.32 | 21.27 / 48.95 | 21.93 / 49.49 |
| 4,096→4,096 | 1 | 49.62 / 21.07 | 2.36× | 20.15 / 47.47 | 20.02 / 47.29 | 21.18 / 48.91 | 21.79 / 49.64 |
| 8,192→64 | 3 | 48.58 / 21.06 | 2.31× | 20.59 / 47.49 | 20.22 / 47.29 | 21.56 / 48.95 | 22.07 / 49.61 |
| 8,192→512 | 3 | 49.12 / 21.07 | 2.33× | 20.36 / 47.47 | 20.20 / 47.27 | 21.45 / 49.03 | 22.23 / 49.70 |
| 8,192→1,024 | 2 | 49.21 / 21.07 | 2.34× | 20.32 / 47.47 | 20.19 / 47.28 | 21.27 / 49.04 | 22.04 / 49.72 |
| 8,192→8,192 | 1 | 48.96 / 21.04 | 2.33× | 20.43 / 47.54 | 20.25 / 47.35 | 21.55 / 48.99 | 22.27 / 49.84 |

16 组中，Mono 的 decode 吞吐为 Native 的 **2.31–2.45 倍**，P99 低 **55.3%–56.8%**。每边 40 个正式请求、30,936 个 token 间隔均纳入统计。[短表 CSV](bench_results/qwen_real_decode_20261205/short_comparison.csv)

### 短上下文 5×5 补测，MTP off

32768-token 窗口与 BF16 KV 池，TP8 batch 1，Decode Graph 开启。每个输入长度的五档输出共用同一份真实代码提示词，Mono/Native 的输入 IDs 完全相同。64 和 128 输出各测三轮，256、512 和 1024 各测两轮。预算使用 ignore_eos。[25 格 CSV，含 TPOT、P50、P95、P99 和 TTFT](bench_results/qwen_short_grid_20261205/nomtp_short_comparison.csv) · [提示词与哈希](bench_results/qwen_short_grid_20261205/prompts/manifest.json)

下表为 Mono / Native 的 decode tok/s。

| 输入 → 输出 | 64 | 128 | 256 | 512 | 1024 |
|---:|---:|---:|---:|---:|---:|
| 512 | 52.21 / 22.48 | 51.85 / 22.44 | 52.38 / 22.39 | 53.81 / 22.28 | 53.11 / 21.95 |
| 1024 | 53.47 / 21.85 | 53.41 / 21.84 | 52.99 / 21.78 | 53.20 / 21.67 | 53.21 / 21.53 |
| 2048 | 49.56 / 21.07 | 50.13 / 21.10 | 49.75 / 21.13 | 50.28 / 21.07 | 50.08 / 21.09 |
| 4096 | 48.99 / 21.05 | 49.16 / 21.10 | 49.67 / 21.04 | 49.57 / 21.05 | 49.34 / 21.08 |
| 8162 | 48.97 / 21.11 | 48.98 / 21.08 | 49.10 / 21.06 | 48.72 / 21.03 | 48.71 / 21.05 |

Mono 的吞吐为 Native 的 2.31–2.47 倍，中位 2.35 倍。逐 token P99 低 54.4%–58.2%。每边 60 个正式请求的 20,740 个 token 间隔均纳入统计，且每步均匹配 Graph 回放。[完整对照](bench_results/qwen_short_grid_20261205/nomtp_short_comparison.json)

### 长上下文，262144-token 窗口

| 输入→输出 | 次数 | Decode tok/s | Mono 加速 | TPOT ms | P50 ms | P95 ms | P99 ms | TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192→16,384 | 1 | 48.06 / 21.01 | 2.29× | 20.81 / 47.60 | 20.69 / 47.46 | 22.03 / 49.16 | 22.65 / 49.92 | 1.00 / 1.00 |
| 204,800→256 | 2 | 35.02 / 20.58 | 1.70× | 28.55 / 48.58 | 28.26 / 48.47 | 29.87 / 49.55 | 30.28 / 49.92 | 33.35 / 33.41 |

两边的上下文上限和 KV 池均设为 262144 tokens。204800→256 的 TTFT 两边均约 33.4 s，Mono 的逐 token P99 低 39.3%。[长表 CSV](bench_results/qwen_real_decode_20261205/long_comparison.csv)

8192→16384 每边实测一轮，Mono / Native 的首个 EOS 分别在第 5,450 / 7,198 个输出 token。固定预算表包含 EOS 后续写。取两边 EOS 前共同的 5,449 个输出 token，吞吐为 48.63 / 21.13 tok/s。[EOS 前窗口的计算结果](bench_results/qwen_real_decode_20261205/long_8192_16384_pre_eos.json)

完整配置、请求、逐 token 到达时间和核验记录见 [短表稽核](bench_results/qwen_real_decode_20261205/short_comparison.json) 与 [长表稽核](bench_results/qwen_real_decode_20261205/long_comparison.json)。

## 2026-12-05 真实代码输入 Decode 对照，Graph 和 MTP 开启

同一份 BF16 权重、TP8 batch 1、同一批 18 组输入、窗口、输出预算和轮次。MTP 使用 EAGLE 3 步、top-k 1、4 个 verify 行，draft 使用 AITER MoE。两边捕获 target verify、draft decode 和 draft extend 的 Graph。[输入及哈希清单](bench_results/qwen_real_decode_mtp_20261205/prompts/manifest.json)

成对数字为 **Mono / Native**。Decode tok/s 和 TPOT 取首 token 到末 token 窗口。P50、P95、P99 统计相邻非空 SSE 输出块的到达间隔，每块可输出多个 token。每轮输出 token 数取首 token 之后的输出数除以 target verify 轮数，含 bonus token。CSV 另含 draft 接受率和同一用例的 MTP on/off 吞吐比。

### MTP on 短上下文，32768-token 窗口

| 输入→输出 | 次数 | Decode tok/s | Mono 加速 | TPOT ms | 块间 P50 ms | 块间 P95 ms | 块间 P99 ms | token/轮 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512→64 | 3 | 61.63 / 46.76 | 1.32× | 16.23 / 21.39 | 40.77 / 51.72 | 42.53 / 52.75 | 43.06 / 53.81 | 2.52 / 2.42 |
| 512→256 | 3 | 57.48 / 44.17 | 1.30× | 17.40 / 22.64 | 41.02 / 52.40 | 42.50 / 53.73 | 43.39 / 54.46 | 2.36 / 2.32 |
| 512→512 | 3 | 64.81 / 57.52 | 1.13× | 15.43 / 17.39 | 41.97 / 52.68 | 43.72 / 54.08 | 44.35 / 54.93 | 2.72 / 3.04 |
| 512→1,024 | 2 | 71.60 / 51.96 | 1.38× | 13.97 / 19.25 | 41.39 / 53.53 | 43.13 / 55.43 | 43.86 / 56.19 | 2.97 / 2.78 |
| 2,048→64 | 3 | 54.39 / 43.62 | 1.25× | 18.39 / 22.93 | 44.36 / 55.42 | 45.98 / 57.23 | 46.81 / 57.69 | 2.42 / 2.42 |
| 2,048→256 | 3 | 62.50 / 50.40 | 1.24× | 16.00 / 19.84 | 44.81 / 55.49 | 46.10 / 56.97 | 47.06 / 57.69 | 2.80 / 2.80 |
| 2,048→512 | 3 | 66.33 / 51.70 | 1.28× | 15.08 / 19.34 | 44.33 / 55.54 | 45.86 / 56.88 | 46.55 / 57.70 | 2.95 / 2.88 |
| 2,048→2,048 | 2 | 71.41 / 56.93 | 1.25× | 14.00 / 17.57 | 44.33 / 55.55 | 46.04 / 56.93 | 46.73 / 57.64 | 3.18 / 3.17 |
| 4,096→64 | 3 | 60.35 / 45.25 | 1.33× | 16.57 / 22.10 | 43.94 / 55.67 | 45.62 / 57.19 | 45.87 / 57.53 | 2.66 / 2.52 |
| 4,096→512 | 3 | 67.44 / 51.65 | 1.31× | 14.83 / 19.36 | 43.63 / 55.81 | 45.39 / 57.27 | 46.20 / 57.83 | 2.96 / 2.89 |
| 4,096→1,024 | 2 | 67.67 / 53.23 | 1.27× | 14.78 / 18.79 | 43.87 / 55.81 | 45.73 / 57.34 | 46.45 / 58.28 | 2.99 / 2.98 |
| 4,096→4,096 | 1 | 73.07 / 56.99 | 1.28× | 13.69 / 17.55 | 44.12 / 55.84 | 46.05 / 57.21 | 47.11 / 57.90 | 3.24 / 3.19 |
| 8,192→64 | 3 | 61.75 / 49.71 | 1.24× | 16.20 / 20.12 | 43.99 / 55.84 | 45.88 / 57.16 | 47.42 / 57.92 | 2.74 / 2.78 |
| 8,192→512 | 3 | 62.05 / 47.93 | 1.29× | 16.11 / 20.86 | 43.84 / 55.92 | 45.49 / 57.34 | 46.07 / 58.05 | 2.73 / 2.68 |
| 8,192→1,024 | 2 | 66.61 / 51.40 | 1.30× | 15.01 / 19.46 | 43.91 / 55.90 | 45.71 / 57.32 | 46.55 / 57.78 | 2.94 / 2.88 |
| 8,192→8,192 | 1 | 60.37 / 52.97 | 1.14× | 16.56 / 18.88 | 44.14 / 56.08 | 46.01 / 57.64 | 46.74 / 58.78 | 2.68 / 2.98 |

16 组中 Mono 的 decode 吞吐为 Native 的 **1.13–1.38 倍**，块间 P99 低 **18.1%–22.0%**。对各自的 MTP off 测量，Mono 的吞吐为 1.06–1.47 倍，Native 为 1.96–2.71 倍。[MTP on 短表 CSV](bench_results/qwen_real_decode_mtp_20261205/short_comparison.csv)

### 短上下文 5×5 补测，MTP on

复用 MTP off 5×5 的五份真实提示词、32768-token 窗口与 KV 池、输出预算和轮次。开启 EAGLE 3 步、top-k 1、4 个 verify 行及完整 decode Graph。[25 格 CSV](bench_results/qwen_short_grid_20261205/mtp_short_comparison.csv)

下表为 Mono / Native 的 decode tok/s。

| 输入 → 输出 | 64 | 128 | 256 | 512 | 1024 |
|---:|---:|---:|---:|---:|---:|
| 512 | 77.32 / 58.09 | 62.89 / 49.99 | 56.88 / 46.65 | 59.70 / 47.74 | 63.20 / 48.90 |
| 1024 | 64.29 / 52.83 | 62.52 / 48.55 | 58.14 / 46.26 | 58.01 / 47.64 | 61.09 / 49.16 |
| 2048 | 60.70 / 45.88 | 53.70 / 44.46 | 53.57 / 46.77 | 56.33 / 45.66 | 57.78 / 46.58 |
| 4096 | 53.36 / 43.32 | 56.20 / 43.40 | 58.01 / 46.13 | 57.19 / 44.30 | 58.26 / 46.60 |
| 8162 | 61.55 / 48.99 | 58.36 / 46.63 | 52.32 / 44.37 | 57.74 / 46.21 | 58.93 / 47.88 |

Mono 吞吐为 Native 的 1.15–1.33 倍，中位 1.25 倍。SSE 块间 P99 低 18.0%–22.7%。25 格在两边开启 MTP 后均提升吞吐。按格取中位数，Mono 和 Native 分别是各自 MTP off 的 1.15 和 2.20 倍。CSV 保留逐格的 draft 接受率、verify 轮数、每轮输出 token 数及 on/off 吞吐比。

两边各完成 60 个正式请求，8,169 / 8,029 次 target verify 全部匹配 Graph 回放。Mono 八 rank 的 graph/eager 对照通过，全模型 shadow 的 Native 参考 logits 无法复现。[完整对照](bench_results/qwen_short_grid_20261205/mtp_short_comparison.json)

### MTP on 长上下文，262144-token 窗口

| 输入→输出 | 次数 | Decode tok/s | Mono 加速 | TPOT ms | 块间 P50 ms | 块间 P95 ms | 块间 P99 ms | token/轮 | TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192→16,384 | 1 | 70.69 / 54.77 | 1.29× | 14.15 / 18.26 | 44.10 / 56.14 | 45.93 / 57.67 | 46.89 / 58.55 | 3.13 / 3.08 | 1.05 / 1.04 |
| 204,800→256 | 2 | 46.76 / 38.36 | 1.22× | 21.39 / 26.07 | 50.09 / 60.62 | 51.73 / 61.66 | 52.33 / 62.18 | 2.35 / 2.33 | 35.36 / 35.22 |

相对各自的 MTP off，8192→16384 吞吐为 1.47 / 2.61 倍，204800→256 为 1.34 / 1.86 倍。[MTP on 长表 CSV](bench_results/qwen_real_decode_mtp_20261205/long_comparison.csv)

8192→16384 使用 ignore_eos 跑满，首个 EOS 在第 6,393 / 6,320 个输出 token。两边 EOS 前共同的 6,319 个输出 token 实测 70.24 / 54.27 tok/s。[EOS 前窗口](bench_results/qwen_real_decode_mtp_20261205/long_8192_16384_pre_eos.json)

两边各完成 43 个正式请求，分别记录 16,179 / 16,039 轮 target verify，每轮均有 Graph 回放。Mono 的八个 rank 通过 graph/eager 逐位对照。两种窗口启动时的全模型容差 shadow 均记录失败，Native 的重复参考 logits 无法复现。[短表稽核](bench_results/qwen_real_decode_mtp_20261205/short_comparison.json) · [长表稽核](bench_results/qwen_real_decode_mtp_20261205/long_comparison.json)

## 2026-12-05 固定 512 输出的 50 点输入长度扫描

262144-token 上下文与 BF16 KV 池，gfx936 TP8，batch 1，四组全开 Graph。输入取同一批真实代码的不同长度前缀，使用同一问题。50 点覆盖 512–204800 tokens，四组共用相同请求顺序和输入 IDs，每点每种配置测一轮，另在 512、65536、204800 三点预热。所有正式请求均生成 512 tokens，输出预算设置 ignore_eos。[50 点 CSV](bench_results/qwen_context_sweep_20261205/context_sweep.csv) · [交互曲线](bench_results/qwen_context_sweep_20261205/context_sweep.html) · [输入哈希](bench_results/qwen_context_sweep_20261205/prompts/manifest.json)

代表点的 decode 吞吐，单位为 tok/s。

| 输入 tokens | Mono off | Native off | Mono on | Native on |
|---:|---:|---:|---:|---:|
| 512 | 54.08 | 22.35 | 64.52 | 47.43 |
| 8,192 | 48.99 | 21.17 | 58.91 | 46.03 |
| 32,768 | 46.47 | 21.03 | 55.13 | 43.80 |
| 65,536 | 43.38 | 20.85 | 52.23 | 43.14 |
| 131,072 | 38.58 | 20.60 | 51.33 | 43.55 |
| 204,800 | 34.92 | 20.28 | 52.95 | 42.92 |

50 点中 Mono 全部快于 Native。MTP off 时为 1.72–2.45 倍，中位 1.98 倍。MTP on 时为 1.18–1.39 倍，中位 1.27 倍。开启 MTP 后，Mono 和 Native 的同输入吞吐中位比分别为 1.34 和 2.11。

Mono 开 MTP 后，在 108544 和 113152 输入处，每轮耗时为 46.73 和 46.57 ms，每轮输出从 3.02 降到 2.48 个 token，吞吐从 64.70 降到 53.27 tok/s。每个长度仅有一轮正式请求，真实代码前缀随长度扩展。

204800 输入处 MTP off 的逐 token P99 为 30.63 / 51.34 ms，MTP on 的 SSE 块间 P99 为 52.28 / 63.57 ms，顺序均为 Mono / Native。200 个正式请求共核对 70,897 次 decode 或 target verify 回放。Mono 的八 rank graph/eager 逐位对照通过，MTP on 的启动 shadow 记录了不可复现的 Native 参考。[运行摘要](bench_results/qwen_context_sweep_20261205/summary.json)

## 2026-12-05 小说与前端代码的 MTP 对照

Qwen3.8-Flash-Next BF16，gfx936 TP8 batch 1，262144-token 窗口和 KV 池。两边全开 Graph、EAGLE 3 步、top-k 1、4 个 verify 行，贪心生成，保留 EOS，上限 8192 tokens。中文长篇悬疑小说和单文件图书馆前端应用各用一份真实任务提示，含聊天模板都是 541 tokens。每份提示的 token IDs 在 Mono 和 Native 完全一致，每种任务每边测两轮。[提示词和哈希](bench_results/qwen_mtp_tasks_20261205/prompts/manifest.json) · [结果 CSV](bench_results/qwen_mtp_tasks_20261205/task_comparison.csv)

| 任务 | 模式 | 每次请求输出 tokens | Decode tok/s | Draft 接受率 | token/verify | 每轮 ms | 块间 P95 ms | 块间 P99 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 长篇小说 | Mono | 6,465–7,598 | 50.44 | 40.68% | 2.22 | 44.01 | 46.18 | 47.11 |
| 长篇小说 | Native | 5,350–6,248 | 40.81 | 41.99% | 2.26 | 55.36 | 57.04 | 57.87 |
| 前端应用代码 | Mono | 8,192 | 82.76 | 87.92% | 3.64 | 43.94 | 45.94 | 46.84 |
| 前端应用代码 | Native | 8,192 | 64.31 | 86.31% | 3.59 | 55.80 | 57.42 | 58.20 |

Draft 接受率为接受的 draft token 数除以提议数，排除 bonus。每轮输出包含 bonus。P95、P99 统计相邻 SSE 输出块间隔。前端任务相对小说在 Mono / Native 上分别多接受 47.24 / 44.32 个百分点，吞吐为 1.64 / 1.58 倍，每轮 verify 耗时分别维持约 44 / 55–56 ms。截取八轮共同的前 5349 个非 EOS 输出 tokens，小说仍为 50.00 / 40.63 tok/s，代码为 82.48 / 63.86 tok/s。

四轮小说均生成八章并自然结束。四轮代码均达到 8192-token 上限，停在 HTML 收尾前。原前端提示词试跑出现 CSS 重复，正式对照改用配平后的前端提示，两边均用修订版。同配置下的两轮 Mono 小说数据保留。八个正式请求合计 20,538 次 target verify，全部匹配 Graph 回放。Mono 各 rank 的 graph/eager 逐位对照通过，全模型 shadow 的 Native 参考 logits 重复运行无法复现。[逐轮数据和核验](bench_results/qwen_mtp_tasks_20261205/task_comparison.json)

## 2026-12-04 至 12-05 长上下文 Agent MTP 优化

Qwen3.8-Flash-Next BF16、gfx936 TP8、batch 1，开启完整 decode Graph 和 MTP（EAGLE 3 步、top-k 1、4 个 verify 行）。算子耗时来自同一份 108,043-token VS Code Agent 输入重放，在单个请求累计生成 1,000 个 token 后记录两个 verify round。表中默认记录跨层、跨 rank 的整网格中位数。Decode 吞吐来自同输入长度的 64-token 随机 ID 请求，每组预热 1 次、测量 3 次。单 expert LDS 优化及后续各组 A/B 均使用 131,072-token KV 池和 262,144-token 上下文上限。续写和 MTP 接受长度有波动，吞吐列保留同期观测。

| 算子 | 调整 | CU 分布或算子耗时（µs） | 对照 Decode（tok/s） | 状态 |
|---|---|---|---:|---|
| MTP draft extend | 异步读取 TP 失败状态，并尝试在调度器现有事件处检查 | Draft extend 5.42→3.53 / 3.55 ms，整轮 56.50→64.94 / 56.89 ms | 43.39→44.33 / 44.28 | 两版均回退 |
| GDN verify recurrence | 将每个头的状态分成四片，门控独立执行 | 6→24 CU，含门控 80.48→42.56 | 42.78→42.29 | 保留 |
| GDN / QSA top10 select | 按行分组排序，320 个 wave 并行排名 | GDN 选取 27.36→6.88，含 guard 的 GDN / QSA 路由 33.60 / 33.76→27.36 / 27.28 | 42.29→40.31 | 保留 |
| GDN / QSA attn.reduce | 80 个 block 各处理 128 个连续值，直读本 rank 发布值 | 40→80 CU，GDN / QSA 32.48 / 31.92→27.52 / 27.44 | 40.31→47.78 | 保留 |
| GDN / QSA moe.reduce | 复用 80-block 合并布局 | 40→80 CU，GDN / QSA 30.64 / 30.56→26.88 / 26.72 | 47.78→46.02 | 保留 |
| QSA index chunk sort | 先排真实分块，wave 内用 shuffle 做 bitonic compare | 75→80 CU，145.44→74.40 | 46.02→44.83 | 保留 |
| GDN verify recurrence | 单请求场景每个头切八片 | 24→48 CU，33.92→25.12 | 44.83→48.86 | 保留 |
| GDN / QSA top10 guard+weights | 只给命中 guard 的 16-expert tile 分派完整 K 重算 | GDN 阶段 p50 13.76→6.96，p95 27.04→21.44 | 48.86→44.53 | 保留 |
| QSA index merge | 一次读取合并选出 512 个候选，wave 内完成剩余排序 | sort 后到最终索引 100.96→64.96 | 44.53→48.83 | 保留 |
| QSA 最终 merge + 索引展开 | 合并和索引展开共用一次同步 | sort 后到最终索引 64.96→56.00 | 48.83→50.77 | 保留 |
| GDN verify recurrence | 六个头分到全网格，每个 block 负责九到十行状态 | 48→80 CU，24.96→18.08 | 50.77→47.72 | 保留 |
| GDN qkvz K2 dots / BA | 四个 BA dot 分到独立 wave，QKVZ 按 wave 分摊 | 中位 CU 到最后到达差 30.68→2.40，阶段 90.08→66.08 | 47.72→49.29 | 保留 |
| GDN / QSA moe.peer wait | 其余 block 在 block 0 等 peer 确认时执行残差注入 | 到下一 kernel 的尾段 GDN / QSA 19.68 / 18.24→18.88 / 16.48 | 49.29→48.03 | 保留 |
| GDN / QSA top10 guard+weights | 单 expert 重算复用 LDS，分段加载 K | 命中时最长 CU 的 GDN / QSA 中位数 17.60 / 17.44→13.60 / 13.36 | 51.08→51.76 | 保留，KV 池 131,072 tokens |
| QSA mix.normalize | 校验时并行算 RMS 逆值，80 个 CU 写归一化结果 | 超过 2 µs 的 CU 中位数 16→80，阶段 10.40→8.32，含前置校验 30.40→25.60 | 51.76→57.25 | 保留 |
| QSA index chunk sort | 每块改排 512 项，只调度真实分块，再并行合并两个半块 | CU 耗时 p10/p90 36.32/68.64→35.52/50.08，排序 73.60→54.72，含 merge 129.12→126.88 | 57.25→49.79 | 保留 |
| QSA / GDN moe.peer wait | 把 peer 确认延后到缓冲区下次写入前 | QSA block 0 9.68→3.52，到下次写入 QSA / GDN 289.60 / 291.52→286.24 / 287.52 | 49.79→51.85 | 保留 |
| GDN verify conv snapshots | 80 个 CU 各处理 16 个通道，省掉紧接着的重复同步 | 5→80 CU，快照 11.04→11.68，卷积到 gate/core 43.52→36.00 | 51.85→51.53 | 保留 |
| GDN gate+core | 72 CU 三分片及卷积阶段预计算门控 | gate/core 8.96→10.88 / 9.92，完整 GDN 251.60→257.92 / 260.40 | 51.53→50.44 / 57.63 | 两版均回退 |
| GDN gate+core | 通用入口中的 48-CU 成对加载 | gate/core 8.96→9.44，完整 GDN 251.60→256.96 | 51.53→50.10 | 通用入口版回退 |
| GDN gate+core | 单请求四行 verify 入口采用成对加载和双分片 | 超过 3 µs 的 CU 中位数 24→48，gate/core 8.96→8.00，完整 GDN 251.60→247.68 | 51.53→53.81 | 保留 |
| GDN / QSA router K2 dots | 4 个共享门控各用独立 block，注入 dot 仍和路由放在同阶段 | 65→80 CU，阶段 24.48→24.80 | 53.81→48.89 | 同阶段版回退 |
| GDN / QSA router K2 dots | 76 个 block 做半 K dot，4 个做共享门控，注入 dot 并入 router combine | 65→80 CU，阶段 24.48→24.96，含路由 GDN / QSA 45.44 / 45.28→45.44 / 45.68 | 53.81→52.69 | 保留负载均衡，整段耗时基本持平 |
| GDN / QSA top10 guard+weights | 单 expert 命中时复用 router K2 左半累加，只重算右半 | 最长 CU 中位数 14.08 / 13.92→8.96 / 9.12，整网格 p95 17.92 / 17.60→12.68 / 12.96 | 52.69→50.08 | 保留长尾改善，接受长度 2.53→2.39 |
| GDN / QSA top10 guard+weights | 并行执行 shared-expert gate/up，每个 wave 给两个 verify 行复用权重 | 超过 3 µs 的 CU 中位数 1 / 1→73 / 76，guard 到 gate/up 合计 66.56 / 66.88→60.96 / 61.12 | 50.08→48.16 | 保留并行版，接受长度 2.39→2.29 |

相对本轮六项改动前的同配置基线，Agent 重放的每轮 verify 平均耗时从 **48.82 降到 47.39 ms**，decode 从 **60.80 到 68.09 tok/s**，平均接受长度从 **2.97 到 3.23**。同配置随机 ID 基准的 TPOT 从 **19.33 降到 18.99 ms**，decode 从 **51.76 到 52.69 tok/s**。验收后服务已停止，八张卡的计算和显存占用均回到 0。

逐项配置、正确性和 trace 目录见 [AGENTS.md](AGENTS.md)。保留的算子改动均有实际模型权重的逐位对照和八 rank serving graph/eager 验证。历史 native 全模型 shadow 仍存在重复执行不一致。

六项改动后的 trace 收录输出计数 1003→1007→1011 的两轮 verify。Perfetto 读到 640 条物理 CU 轨道和 0 个 CU wait slice。[两步 Per-CU trace](profiles/qwen_agent_cu_optimizations_final_20261204/qwen-agent-mtp-per-cu-after-1000-2steps-no-wait.perfetto.json.gz)

复用左半 K 后，guard trace 收录输出计数 1000→1004→1005 的两轮 verify。Perfetto 验证了 640 条 CU 轨道和 0 个 CU wait slice。[guard 两步 Per-CU trace](profiles/qwen_guard_half_reuse_20261204/qwen-agent-mtp-per-cu-after-1000-2steps-no-wait.perfetto.json.gz)

guard 与 shared-expert gate/up 并行版在 `top10 guard+weights / shared gate+up` 下显示两类计算。两轮 verify 的输出计数为 1000→1004→1008。Perfetto 验证了 640 条 CU 轨道和 0 个 CU wait slice。[并行版两步 Per-CU trace](profiles/qwen_guard_shared_pair_20261205/qwen-agent-mtp-per-cu-after-1000-2steps-no-wait.perfetto.json.gz)

## 环境基本信息

2026-11-23 历史记录（"原生官方配置 serving 基准"一节：native SGLang + aiter MoE + FP8 KV + decode Graph，batch 1–3 × 输入 512–4096 × 输出 128–1024 的完整矩阵，no-MTP 与 MTP 各 27 格均已重跑有效、配成同一天对照）。上一轮 11-17：11-16–11-17 一批算子优化（#1–#10）后，Mono 已快于原生 + Graph，见"结论"和"最新性能"；mono 对比用的 batch 1 / batch 2 全长度矩阵仍是优化前（11-09 / 11-10）数据，待重测）。

基于光源 Qwen3.8-Flash-Next sglang 0.5.18 的镜像，将 monokernel 插件手动插入 sglang 中，并使用 DAS 的 FlyDSL。

| 项目 | 内容 |
|---|---|
| 平台 | bw1000 × 8（gfx936） |
| 框架 | sglang 0.5.18（来源：sglang-光合开发者社区）。上游带 monokernel 插件的 sglang 版本为 0.5.23 |
| 模型 | Qwen3.8-Flash-Next（来源：Qwen3.8-Flash-Next-光合开发者社区） |
| 数据类型 | 权重 BF16，KV cache BF16 |
| FlyDSL | DAS PyPI |
| 切片 | TP8 |

## 结论

- **11-16–11-17 一批算子优化后，Mono 已经比原生 + Graph 快。** batch 1、512→64：优化后 Mono 不开 Graph TPOT **32.9 ms**，开 Graph **29.2 ms**；原生 + Graph 为 45.5 ms（11-10），即单 token 快约 28% / 36%。优化前 Mono 是 94.7 / 90.1 ms，追不上原生 + Graph。
- **优化前瓶颈是 kernel 内有大量"任务太少、只有几个 block 在算、其余 block 在 grid barrier 里等"的阶段**（mix.down、top-10 选择、各处 gemv、softmax+attn 等）；这一轮把它们改成 split-K / 双缓冲流水 gemv / wave 内并行，见文末"Mono 算子修改记录"（#1–#11）。
- **Graph 对 Mono 的收益一直有限：** 优化前约 5%（94.7 → 90.1 ms），优化后约 11%（32.9 → 29.2 ms）。Mono 每步只有 99 次 kernel 发射，Graph 能省的发射开销少。
- **Mono 的完整精度验收还没通过**（和原生逐步对照时，部分步骤的分布差异超过门槛）；算子优化里只有 #1 验证过逐位一致，#2–#10 未验证。文中数字只代表性能。
- 下文 batch 1 / batch 2 全长度矩阵均为**优化前**基线数据，优化后的全矩阵和 batch 2 的 Mono + Graph 待重测。
- 11-22/23 另测了一套**纯原生 SGLang 的官方配置 serving 基准**（aiter MoE + FP8 KV + Graph），见"原生官方配置 serving 基准"一节。它与上面所有数是**不同技术栈**：那套是 BF16 KV + Triton attention/MoE，这套是 FP8 KV + aiter。原生在官方配置下 bs1 的 TPOT 只有 25–27 ms（no-MTP），远好于本文 BF16 栈的 45.5 ms；开 MTP 后 bs1 降到 9.9–15.4 ms（1.8–2.6×），但收益随 batch 增大而收窄（bs2 约 1.2–1.3×、bs3 多数 1.2–1.6×，短输出长输入格甚至转负）——**mono 的对比基线以后应对齐这套更快的原生配置重测**。

## 测试配置

四种模式除了下表列出的差异，其余服务配置完全相同：BF16 KV、Triton attention / MoE、page 64、context 4096、chunked prefill 256、关闭 overlap 和 radix cache、关闭 MTP。长上下文的数据（见下面“长上下文”一节）用 `--context-length` 覆盖 context，其余不变。

| 模式 | decode 路径 | decode Graph |
|---|---|---|
| 原生 | SGLang 原生 | 关 |
| 原生 + Graph | SGLang 原生 | 开（只捕获本次用到的 batch，不 padding） |
| Mono | Monokernel（每步 99 次发射） | 关 |
| Mono + Graph | Monokernel | 开（同上） |

请求：随机 token id 作为输入，`temperature=0`，`ignore_eos`；每轮前清空缓存，确认没有命中缓存。每组预热 1 次、正式测 3 次，取平均。

指标：
- **TTFT**：从发出请求到收到第 1 个 token。
- **TPOT**：(最后一个 token 时间 − 第一个 token 时间) / (输出数 − 1)。
- **E2E**：从发出请求到这一轮全部请求结束。
- **Decode tok/s**：batch × (输出数 − 1) / decode 时间。

## 最新性能（11-16–11-17，算子 #1–#10 后，batch 1，512→64）

| 模式 | TTFT ms | TPOT ms | E2E s | prefill ms | decode tok/s | output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Mono（#1–#9，11-16） | 584 | 34.48 | 2.76 | 578.40 | 29.00 | 23.22 |
| Mono（#1–#10，不开 Graph） | 616.62 | **32.92** | 2.69 | 609.91 | 30.38 | 23.80 |
| Mono（#1–#10，开 Graph） | 586.97 | **29.17** | **2.42** | 581.66 | **34.29** | 26.40 |
| 参照：原生 + Graph（11-10） | 660 | 45.5 | 3.53 | — | 21.96 | — |

数据在 `bench_results/20261111_monokernel_eager_b1_512-64-12362`（不开 Graph）、`…-12348`（开 Graph）；#1–#9 的数据在 `…-1234`。原来的 3 轮明细已删（不开 Graph 的第 2、3 轮记录完全相同，疑似重复，随全矩阵重测一并重跑）。#2–#10 的逐位一致还没验证，这些数字只代表性能。

## 长上下文（11-17）

Mono 原来的 context 上限是 4096：QSA 的 index top-k 是一次 1024 宽的 bitonic 排序，一个 block 排完
全部 4 token 分组。现在改成按 1024 组一块分块排序，再把每块的前 512 名两两归并（`log2(块数)` 轮，
barrier 416/417），上限变成 64 块 = **262144**。比较器是全序（分数降序、下标升序），所以归并出来的
前 512 名和把所有分组做一次完整排序的结果相同。

关键一点：**块数是在设备端按这一次 launch 里最长的那一行算的，不是按服务的 context 算的**。所以在一台
128k context 的服务上发一个 512 token 的请求，不会多排一次序、也不会多走一轮归并 barrier；块数为 1 时
走的就是原来那段单次排序的代码，逐位一致。

### 性能（batch 1，output 16，context 128000）

| 模式 | in→out | TTFT ms | TPOT ms | decode tok/s |
|---|---:|---:|---:|---:|
| Mono 不开 Graph | 512→16 | 316.27 | **33.03** | 30.28 |
| Mono 不开 Graph | 8192→16 | 1311.38 | **43.68** | 22.90 |
| Mono 不开 Graph | 32768→16 | 5274.27 | **44.16** | 22.64 |
| Mono 开 Graph | 32768→16 | 5342.21 | **40.10** | 24.94 |
| 原生不开 Graph（output 64） | 512→64 | 713.51 | 583.21 | 1.72 |
| 原生不开 Graph（output 64） | 8192→64 | 1582.93 | 550.18 | 1.82 |
| 原生不开 Graph（output 64） | 32768→64 | 5229.34 | 459.52 | 2.18 |

同样 128k 的服务上，mono 每 token 比原生快 10–18 倍（512 约 17.7×，8192 约 12.6×，32768 约 10.4×，
开 Graph 11.5×）。原因不是 mono 变快了，而是**原生的 decode 成本跟着分配的 context 走**：原生在 4096
context 上 TPOT 是 45.5 ms，换到 128k context 就变成 460–583 ms，而且 512 和 32768 的输入几乎一样慢。
Mono 跟着实际序列长度走——512 token 在 128k 服务上是 33.03 ms，和它在 4096 服务上的 32.92 ms 基本相同。

TTFT 和 prefill 两边接近，因为 **prefill 一直都是原生 SGLang 跑的**，mono 只接管 decode。

注意原生那三行是 output 64、mono 是 output 16（TPOT 是每 token 的，可比；但原生的均值摊在 63 个 token 上，
mono 摊在 15 个上）。数据：`bench_results/20261117_mono_longctx_ctx128k`、`…_graph_32768`、
`…_8192-16_r2`（context 16384，8192→16，TPOT 43.36），原生是 `bench_results/20261117_native_eager_ctx128k`。

### 精度

- 算子级（`tools/verify_flash_next_qsa.py`，真实权重、单卡、eager 和 graph replay）：context 4096 /
  16384 / 262144 都通过，长度覆盖到 262141。新加的 `selected_exact_topk` 用自己的精确 top-512 做基准
  （而不是原生那个在 tie 上不确定的顺序），要求逐位相同。context 4096 的结果和改之前逐位一致。
- 也加了**两行长度不同**的 batch 2 用例（如 `[63, 16381]` 和 `[16381, 63]`）：短的那一行只有在同一
  批里有更长的行把块数顶到大于 1 时，才会走到那条分支，之前从没测过。
- **分组数超过 512 之后，选中的集合可能和原生不一样，这不是 kernel 的 bug。** 两边的 index score 都是
  BF16 算的，`index_queries` 差约 5e-4 nrmse、分数差最大 6e-2；而分组数到几千时，第 512 名和第 513 名
  可能只差 1e-3。实测 `[4099, 16383]`：mono 选了 1864 组、原生选了 3983 组，这两组在原生分数里只差
  1.6e-3，比噪声小 40 倍。所以验证脚本改成：① 始终检查 kernel 选的就是它自己分数的精确前 512 名
  （全序，不依赖原生）；② 只有当原生自己的 511/512 间隔大于两倍噪声时才比对集合；③ 集合真的不同时，
  用 kernel 选的 token 列表重跑参考（`native(..., selection=...)`），这样算术仍然严格检查——这一项把该层
  输出的 nrmse 从 0.062 降到 0.0015，说明那 6% 完全来自 tie 的选择而不是计算。长上下文 24 个检查里只有
  1 个走到 ③；context 4096 的 192 个检查仍然和原生集合完全一致。
- 服务级 shadow check：8192（context 16384）KL 0.00192 / TV 0.0305、32768（context 128000，开 Graph）
  KL 0.00017 / TV 0.00194，argmax 都相同，99 个算子级检查全部 nrmse 0（最大 0.004），都通过门限。
- 开 Graph 时，32768 的 graph replay 与 eager **逐位相同**（logits nrmse 0，123 个状态张量全等）。

这些只是每次运行里的**单个** shadow step 通过了门限，不等于 AGENTS.md 里那套完整精度验收——那套
（多长度 × 多步）目前仍然不通过，长上下文下也还没跑过。

## batch 1, 512→64，四种模式（优化前基线，11-09 / 11-10）

| 模式 | TTFT ms | TPOT ms | E2E s | Decode tok/s |
|---|---:|---:|---:|---:|
| 原生 | 632 | 246.0 | 16.13 | 4.06 |
| 原生 + Graph | 660 | **45.5** | **3.53** | **21.96** |
| Mono | 633 | 94.7 | 6.60 | 10.56 |
| Mono + Graph | 588 | 90.1 | 6.27 | 11.09 |

## batch 1 全部长度（优化前基线，11-09 / 11-10）

下面的表都是**算子优化前**的基线，优化后的全矩阵待重测。每格四个数的顺序是 **原生 / 原生+Graph / Mono / Mono+Graph**。

| 输入→输出 | TTFT ms | TPOT ms | E2E s | Decode tok/s | Mono+Graph 耗时 ÷ 原生+Graph 耗时（E2E） |
|---|---:|---:|---:|---:|---:|
| 16→1024 | 306 / 324 / 308 / 300 | 244.6 / 46.0 / 94.1 / 89.8 | 250.56 / 47.41 / 96.60 / 92.12 | 4.09 / 21.73 / 10.62 / 11.14 | 1.94× |
| 64→16 | 321 / 345 / 320 / 286 | 248.8 / 44.9 / 90.7 / 86.2 | 4.05 / 1.02 / 1.68 / 1.58 | 4.02 / 22.26 / 11.02 / 11.60 | 1.55× |
| 64→64 | 329 / 346 / 307 / 292 | 248.1 / 44.9 / 91.0 / 86.3 | 15.96 / 3.17 / 6.04 / 5.73 | 4.03 / 22.28 / 10.99 / 11.59 | 1.81× |
| 64→128 | 386 / 350 / 317 / 294 | 283.7 / 45.3 / 91.2 / 86.6 | 36.41 / 6.10 / 11.90 / 11.29 | 3.53 / 22.09 / 10.97 / 11.55 | 1.85× |
| 512→16 | 657 / 687 / 635 / 611 | 246.4 / 45.6 / 94.7 / 90.2 | 4.35 / 1.37 / 2.06 / 1.96 | 4.06 / 21.95 / 10.56 / 11.09 | 1.43× |
| 512→64 | 632 / 660 / 633 / 588 | 246.0 / 45.5 / 94.7 / 90.1 | 16.13 / 3.53 / 6.60 / 6.27 | 4.06 / 21.96 / 10.56 / 11.09 | 1.78× |
| 512→128 | 661 / 686 / 620 / 582 | 250.1 / 46.4 / 94.5 / 90.4 | 32.42 / 6.58 / 12.62 / 12.06 | 4.00 / 21.53 / 10.58 / 11.07 | 1.83× |
| 2048→16 | 2517 / 2767 / 2600 / 2260 | 240.3 / 49.0 / 108.4 / 102.4 | 6.12 / 3.50 / 4.23 / 3.80 | 4.16 / 20.41 / 9.22 / 9.77 | 1.09× |
| 2048→64 | 2520 / 2784 / 2517 / 2369 | 251.6 / 49.0 / 107.2 / 102.7 | 18.37 / 5.87 / 9.27 / 8.84 | 3.98 / 20.43 / 9.33 / 9.73 | 1.51× |
| 2048→128 | 2477 / 2713 / 2531 / 2340 | 247.6 / 48.8 / 107.3 / 102.9 | 33.93 / 8.92 / 16.16 / 15.40 | 4.04 / 20.47 / 9.32 / 9.72 | 1.73× |

## batch 2 全部长度（优化前基线，11-09 / 11-10）

每格三个数的顺序是 **原生 / 原生+Graph / Mono**。Mono + Graph 还没测 batch 2，整张表是优化前数据，待重测。

| 输入→输出 | TTFT ms | TPOT ms | E2E s | Decode tok/s（2 路合计） | Mono 耗时 ÷ 原生+Graph 耗时（E2E） |
|---|---:|---:|---:|---:|---:|
| 16→1024 | 330 / 489 / 316 | 244.1 / 45.8 / 96.3 | 250.05 / 47.35 / 98.86 | 8.19 / 43.51 / 20.76 | 2.09× |
| 64→16 | 323 / 535 / 297 | 243.4 / 56.2 / 92.6 | 3.97 / 1.38 / 1.69 | 8.22 / 29.76 / 21.60 | 1.22× |
| 64→64 | 313 / 536 / 312 | 246.5 / 48.3 / 93.1 | 15.84 / 3.58 / 6.18 | 8.11 / 39.21 / 21.47 | 1.73× |
| 64→128 | 316 / 547 / 321 | 243.5 / 47.1 / 93.4 | 31.24 / 6.53 / 12.19 | 8.21 / 41.19 / 21.41 | 1.87× |
| 512→16 | 918 / 1049 / 934 | 265.1 / 67.9 / 117.6 | 4.90 / 2.07 / 2.70 | 7.01 / 22.23 / 14.46 | 1.30× |
| 512→64 | 947 / 1078 / 913 | 250.7 / 52.3 / 101.5 | 16.74 / 4.37 / 7.30 | 7.83 / 34.47 / 18.84 | 1.67× |
| 512→128 | 917 / 1039 / 940 | 249.5 / 49.3 / 99.5 | 32.60 / 7.30 / 13.57 | 7.94 / 38.53 / 19.64 | 1.86× |
| 2048→16 | 3767 / 3756 / 3751 | 333.0 / 131.1 / 193.8 | 8.76 / 5.72 / 6.66 | 4.79 / 9.32 / 7.20 | 1.16× |
| 2048→64 | 3740 / 3779 / 3628 | 269.9 / 67.5 / 128.8 | 20.75 / 8.03 / 11.74 | 6.90 / 22.86 / 13.53 | 1.46× |
| 2048→128 | 3819 / 3943 / 3677 | 258.0 / 57.9 / 119.3 | 36.58 / 11.29 / 18.83 | 7.47 / 29.33 / 15.52 | 1.67× |

batch 2 的两个请求同时发出，但 prefill 是一个接一个做的。前一个请求的 decode 会和后一个请求的 prefill 重叠，所以长输入、短输出时 TPOT 偏高（例如 2048→16）。

## 原生官方配置 serving 基准（11-22 / 11-23）

**纯原生 SGLang** 的服务基准（不含 monokernel），用官方 `sglang.bench_serving` 并发压测，配置对齐官方 `qwen3.8-flash-next-bf16-bw1000.CSV`：aiter MoE + FP8(e5m2) KV、decode Graph（捕获 bs 1–3 不 padding）、prefill Graph 关、context 40960、chunked prefill 4096、overlap / radix 默认开，MTP（EAGLE steps 3 / topk 1 / draft tokens 4）开关控制。

> **⚠ 与本文其余所有表是不同技术栈，数字不要跨栈比。** 其余表是 BF16 KV + Triton（`bench_flash_next.py` 批量口径），本节是 FP8 KV + aiter。脚本相对 CSV 有 3 处刻意偏离（记在 `launch_qwen_flash_next_api_b3_official.sh` 头部注释），最关键一条是 `SGLANG_USE_FUSED_TOPK_SOFTMAX=0`——本机 fused top-k 会选错专家，开 1 测的是错误路由。

### 怎么跑

```bash
./run_native_graph_matrix.sh          # 关 MTP；ENABLE_MTP=1 ./run_native_graph_matrix.sh 开
# 默认 bs {1,2,3} × 输入 {512,2048,4096} × 输出 {128,512,1024}；起服务(30160)→逐格 bench_serving→汇总 summary.csv
```

每格 num-prompts = 4×bs，`random-ids` 数据集（离线）、`--random-range-ratio 1.0`（定长）、必须流式（加 `--disable-stream` 会废掉 TTFT/TPOT/ITL）、`--request-rate inf --max-concurrency bs`、seed 42。`rate=inf` 是波次准入，后来的请求要等前一批**整条生成完**才进场，**mean TTFT 随波数上升**；恒等式 `E2E ≈ TTFT + (输出−1)×TPOT` 已校验吻合。

> **⚠ 坑：mamba state slot 限流会把并发静默砍成 1。** GDN 混合模型在官方配置（radix ON + `extra_buffer` + overlap）下每请求占 **5 个 GDN state slot**，SGLang 会把 `max_running_requests` 悄悄砍到 `max_mamba_cache_size // 5`——给 6 就退化成 bs=1、并发全串行排队，看着"吞吐不涨"其实是假并发。脚本现按 `MAX_MAMBA_CACHE_SIZE = 5 × max_bs` 配置，并在就绪后检测 server.log 的 `capped to`，命中即报错退出。**核验真并发**：`#running-req` 出现过目标 bs、graph 捕获行为 `bs=[1, 2, 3]`。

数据（修好 slot 后的有效轮，同一天 11-23 配对）：no-MTP `bench_results/20261123_085025_..._nomtp_matrix/summary.csv`，开 MTP `.../20261123_094640_..._mtp_matrix/summary.csv`，各 27 格；两轮的 graph 捕获都是 `bs=[1,2,3]`、`#running-req` 达 3、无 `capped to`。更早的 `174256`、`170929`、`144424` 因本坑作废。表中 **TPOT 每 token、不受波数影响可比；out/总 tok/s 与 mean TTFT 受波次排队影响**——尤其 bs3 长输入（in≥2048）concurrency 只到 ~2.8、TTFT 被排队严重拉长（mean≫median），这些格只看 TPOT。

### no-MTP 矩阵

| bs | 输入→输出 | TPOT ms | mean TTFT ms | out tok/s | 总 tok/s |
|---:|---|---:|---:|---:|---:|
| 1 | 512→128 | 25.06 | 465.8 | 35.01 | 175.1 |
| 1 | 512→512 | 25.43 | 347.8 | 38.35 | 76.7 |
| 1 | 512→1024 | 25.81 | 330.8 | 38.29 | 57.4 |
| 1 | 2048→128 | 27.44 | 425.6 | 32.67 | 555.5 |
| 1 | 2048→512 | 27.47 | 367.8 | 35.53 | 177.7 |
| 1 | 2048→1024 | 27.47 | 373.2 | 35.95 | 107.8 |
| 1 | 4096→128 | 27.46 | 407.0 | 32.81 | 1082.8 |
| 1 | 4096→512 | 27.48 | 338.3 | 35.59 | 320.3 |
| 1 | 4096→1024 | 27.46 | 328.0 | 36.02 | 180.1 |
| 2 | 512→128 | 25.62 | 616.9 | 66.00 | 330.0 |
| 2 | 512→512 | 25.86 | 630.5 | 73.92 | 147.8 |
| 2 | 512→1024 | 26.25 | 661.1 | 74.41 | 111.6 |
| 2 | 2048→128 | 27.94 | 712.3 | 59.97 | 1019.5 |
| 2 | 2048→512 | 27.94 | 692.0 | 68.37 | 341.9 |
| 2 | 2048→1024 | 27.97 | 697.2 | 69.86 | 209.6 |
| 2 | 4096→128 | 28.41 | 1267.3 | 52.43 | 1730.2 |
| 2 | 4096→512 | 28.07 | 1226.0 | 65.73 | 591.6 |
| 2 | 4096→1024 | 28.05 | 1206.1 | 68.47 | 342.3 |
| 3 | 512→128 | 26.59 | 636.1 | 95.51 | 477.6 |
| 3 | 512→512 | 26.86 | 659.9 | 106.70 | 213.4 |
| 3 | 512→1024 | 27.25 | 658.3 | 107.62 | 161.4 |
| 3 | 2048→128 | 29.85 | 1081.8 | 78.67 | 1337.5 |
| 3 | 2048→512 | 29.12 | 1034.6 | 96.47 | 482.3 |
| 3 | 2048→1024 | 29.04 | 1015.7 | 99.96 | 299.9 |
| 3 | 4096→128 | 27.99 | 3305.1 | 52.76 | 1741.1 |
| 3 | 4096→512 | 27.93 | 7748.2 | 65.84 | 592.6 |
| 3 | 4096→1024 | 28.02 | 13703.5 | 68.46 | 342.3 |

完整指标（TTFT P99、ITL、E2E、并发度）在 `summary.csv` / 各格 `results.jsonl`。

### 服务启动命令与参数

矩阵脚本 `run_native_graph_matrix.sh` 内部调用 `launch_qwen_flash_next_api_b3_official.sh` 起服务（也可单独跑它手动 attach）。环境变量：

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_GRAPH_ACCUMULATE_DISPATCH=0        # decode graph 必需，且必须在 HIP init 之前设
export SGLANG_USE_FUSED_TOPK_SOFTMAX=0        # 注意：官方 CSV 为 1，本机 fused top-k 会选错专家，故改 0（不可比来源之一）
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_AITER_AR=1                   # 与 CSV 对齐新增
export SGLANG_ROCM_USE_AITER_MOE=1            # 与 CSV 对齐新增
export W8A8_SUPPORT_METHODS=3                 # 与 CSV 对齐新增
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export OMP_NUM_THREADS=8
```

服务启动（`python -m sglang.launch_server`，`exec` 直执）：

```bash
/usr/bin/python3 -u -m sglang.launch_server \
  --model-path .../Qwen--Qwen3.8-Flash-Next/snapshots/master \
  --served-model-name Qwen3.8-Flash-Next --host 127.0.0.1 --port 30161 \
  --tp-size 8 --dtype bfloat16 \
  --weight-loader-disable-mmap \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --language-model-only --no-ple-offload-embedding \
  --attention-backend triton --moe-runner-backend aiter \
  --kv-cache-dtype fp8_e5m2 --page-size 64 \
  --mamba-radix-cache-strategy extra_buffer \
  --context-length 40960 --chunked-prefill-size 4096 \
  --max-running-requests 3 --max-mamba-cache-size 15 \
  --max-total-tokens 200000 --mem-fraction-static 0.90 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 3 \
  --cuda-graph-bs-decode 1 2 3 --disable-cuda-graph-padding \
  --cuda-graph-backend-prefill disabled \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --watchdog-timeout 1200
```

开关／可变项：
- **MTP（EAGLE）**：默认关；`ENABLE_MTP=1` 时追加 `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-moe-runner-backend aiter`（与官方 CSV 一致）。
- `MAX_RUNNING_REQUESTS` / `MAX_MAMBA_CACHE_SIZE`：矩阵脚本按 `max_bs` 与 `5×max_bs` 自动传入（单独跑时默认 bs=3 / slot=15）。
- overlap schedule 与 radix cache **保持开启**（SGLang 默认，不传 disable 开关），以对齐 CSV。

与官方 CSV 的 **3 处刻意偏离**（详见 `launch_qwen_flash_next_api_b3_official.sh` 头部注释 / AGENTS.md）：1）`SGLANG_USE_FUSED_TOPK_SOFTMAX=0`（非 1）；2）不加 `--numa-node`（本机 node-0 会 OOM）；3）PLE embedding 留在 GPU（`--no-ple-offload-embedding`，非 CSV 的 host offload）。

压测客户端（与脚本逐格调用一致）：

```bash
python -m sglang.bench_serving --backend sglang --base-url http://127.0.0.1:30161 \
  --model Qwen3.8-Flash-Next --dataset-name random-ids \
  --random-input-len 4096 --random-output-len 1024 --random-range-ratio 1.0 \
  --max-concurrency 3 --num-prompts 12 --request-rate inf --seed 42
```

### MTP 开 / 不开对比（全 bs1–3，11-23 配对轮）

no-MTP 用 `20261123_085025`、MTP 用 `20261123_094640`，同一天、同服务配置、同输入（num-prompts = 4×bs），均验证过真并发；上一节 no-MTP 表与本表不开 MTP 一列同源。MTP = EAGLE（steps 3 / topk 1 / draft tokens 4）。**accept** 是平均接受长度（含 bonus，理论上限 4）。`×` 列为 不开 / 开 的比值，>1 即开 MTP 更快：

| bs | 输入→输出 | TPOT 不开ms | TPOT 开ms | TPOT× | accept | out 不开tok/s | out 开tok/s | out× |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512→128 | 25.06 | 11.52 | 2.18× | 2.79 | 35.0 | 65.8 | 1.88× |
| 1 | 512→512 | 25.43 | 10.15 | 2.51× | 3.16 | 38.4 | 92.0 | 2.40× |
| 1 | 512→1024 | 25.81 | 9.87 | 2.61× | 3.31 | 38.3 | 97.9 | 2.56× |
| 1 | 2048→128 | 27.44 | 15.10 | 1.82× | 3.22 | 32.7 | 54.3 | 1.66× |
| 1 | 2048→512 | 27.47 | 13.28 | 2.07× | 3.08 | 35.5 | 71.2 | 2.00× |
| 1 | 2048→1024 | 27.47 | 14.93 | 1.84× | 2.82 | 36.0 | 65.3 | 1.82× |
| 1 | 4096→128 | 27.46 | 13.21 | 2.08× | 2.81 | 32.8 | 61.0 | 1.86× |
| 1 | 4096→512 | 27.48 | 13.94 | 1.97× | 2.78 | 35.6 | 68.4 | 1.92× |
| 1 | 4096→1024 | 27.46 | 15.37 | 1.79× | 2.67 | 36.0 | 63.7 | 1.77× |
| 2 | 512→128 | 25.62 | 20.53 | 1.25× | 2.68 | 66.0 | 78.1 | 1.18× |
| 2 | 512→512 | 25.86 | 19.46 | 1.33× | 2.71 | 73.9 | 97.3 | 1.32× |
| 2 | 512→1024 | 26.25 | 19.77 | 1.33× | 2.70 | 74.4 | 95.0 | 1.28× |
| 2 | 2048→128 | 27.94 | 22.63 | 1.23× | 2.70 | 60.0 | 71.3 | 1.19× |
| 2 | 2048→512 | 27.94 | 21.49 | 1.30× | 2.68 | 68.4 | 81.0 | 1.19× |
| 2 | 2048→1024 | 27.97 | 21.79 | 1.28× | 2.65 | 69.9 | 85.7 | 1.23× |
| 2 | 4096→128 | 28.41 | 28.65 | 0.99× | 2.65 | 52.4 | 55.3 | 1.05× |
| 2 | 4096→512 | 28.07 | 21.15 | 1.33× | 2.65 | 65.7 | 82.6 | 1.26× |
| 2 | 4096→1024 | 28.05 | 21.17 | 1.32× | 2.65 | 68.5 | 86.3 | 1.26× |
| 3 | 512→128 | 26.59 | 22.22 | 1.20× | 2.65 | 95.5 | 101.2 | 1.06× |
| 3 | 512→512 | 26.86 | 17.84 | 1.51× | 2.63 | 106.7 | 148.0 | 1.39× |
| 3 | 512→1024 | 27.25 | 17.12 | 1.59× | 2.63 | 107.6 | 162.1 | 1.51× |
| 3 | 2048→128 | 29.85 | 23.18 | 1.29× | 2.63 | 78.7 | 101.5 | 1.29× |
| 3 | 2048→512 | 29.12 | 20.25 | 1.44× | 2.61 | 96.5 | 127.0 | 1.32× |
| 3 | 2048→1024 | 29.04 | 18.42 | 1.58× | 2.60 | 100.0 | 150.3 | 1.50× |
| 3 | 4096→128 | 27.99 | 32.07 | 0.87× | 2.59 | 52.8 | 49.1 | 0.93× |
| 3 | 4096→512 | 27.93 | 23.65 | 1.18× | 2.58 | 65.8 | 74.7 | 1.13× |
| 3 | 4096→1024 | 28.02 | 21.81 | 1.28× | 2.59 | 68.5 | 83.5 | 1.22× |

> **读表**：开 MTP 普遍把 out tok/s 拉高（bs1 ~1.8–2.6×、bs2/3 约 1.1–1.5×），TPOT 随之下降。但**收益随 batch↑ 和"短输出+长输入"↓**：accept 从 bs1 短输入的 ~3.3 一路降到 bs3 的 ~2.6；最差的格 `bs3 4096→128` 与 `bs2 4096→128` TPOT× 已到 0.87 / 0.99（开 MTP 反而更慢或持平）——这种格本来就被 prefill 主导、decode 占比小，draft+verify 的额外发射不划算。**结论：MTP 最适合中小 batch + 输出较长（≥512）的场景；bs3 且长输入短输出不要开。**

### 结论

- **bs≤3 decode 近似白送**：no-MTP 的 TPOT 几乎不随 batch 变（512→1024：bs1 25.8 / bs2 26.3 / bs3 27.3 ms），输出吞吐近乎线性翻倍（同格 38.3 → 74.4 → 107.6 tok/s）；只有长输入 × bs3（in≥2048）并发吃不满（~2.8），吞吐回落到 bs2 水平。
- **MTP 收益随 batch 增大而收窄**：bs1 大幅降 TPOT **1.79–2.61×**（accept 2.67–3.31），bs2 收窄到 **1.23–1.33×**、bs3 多数 **1.18–1.59×**；accept 也从 bs1 的 ~3.2 一路掉到 bs3 的 ~2.6。`bs2 4096→128` / `bs3 4096→128` 两格 TPOT× 仅 0.99 / 0.87，**短输出＋长输入＋大 batch 下 MTP 不划算**（prefill 主导、decode 占比小，draft/verify 的额外开销盖过收益）。
- **官方配置的原生远快于本文 mono 用的 BF16 栈**：bs1 no-MTP TPOT 约 25–27 ms（vs BF16 KV + Triton + Graph 的 45.5 ms），开 MTP 后 9.9–15.4 ms。差距来自 FP8 KV / aiter MoE / aiter all-reduce / overlap+radix 默认开（未逐项拆开），量级差距明确——**mono 后续对比基线应换成这套更快的原生配置重测**。
- **官方 CSV 对标**（并发 3、4096→1024、EAGLE 开、num-prompts 3）：官方 TPOT 60.59 ms / 生成 32.94 tok/s；本机同格（bs3 4096→1024、MTP）TPOT **21.81 ms**、out tok/s 83.5（注意本机这格 concurrency 仅 ~2.7、TTFT 被排队拉得很高，TPOT 可比但绝对吞吐口径不同）；CSV 每格只 3 请求、配置细节未知，仅作量级参考。

## 单 batch BF16 栈 decode 模式对比（11-23）

把上面"官方配置 serving 基准"那套 FP8/aiter 栈换回**本文主表用的 BF16 KV + Triton attention/MoE 栈**（`launch_qwen_flash_next_api.sh` 原型：KV BF16、Triton MoE、mamba extra_buffer、overlap / radix **关**、context **200000**、chunked prefill 4096、PLE embedding 留 GPU），在 **bs=1** 下把 decode 的三个开关排成矩阵，用 `run_bs1_api_matrix.sh` 跑、`sglang.bench_serving`（random-ids、定长、流式、num-prompts=4、`--max-concurrency 1`）测：

- **mode**：mono（`SGLANG_AMD_FLASH_NEXT_0518=1`）/ native（=0）
- **MTP**：开（EAGLE steps3/topk1/draft4）/ 关
- **Graph**：decode graph 开 / 关

radix 关，所以**不存在上一节那个 mamba slot 限流坑**，bs=1 安全。本次实测到 **6 个组合**（`MTP 开 × Graph 关` 那格按要求未测）。每组合重新加载模型单独起服务；脚本与原始数据见 `bench_results/20261123_153006_bs1_api_matrix/`（`summary.csv` + 每组合 `results_*.jsonl`）。

> **口径警告：本表 context=200000。** 原生 decode 的耗时随**分配**的 KV 大小增长，而 mono 只随实际序列长度走——所以 `native 关 Graph` 列被放大到 ~240 ms（AGENTS 记录的"128k server 上 native 每 token 460–583 ms"同理），**这不是 native 的正常速度**。同栈、同 context、都看 TPOT 时四列之间可比，但要把 native 的 eager 当结论，应在 context≈4096（与上文主表一致）重测。**本节不与"官方配置 serving 基准"（FP8/aiter）跨栈并列。**

### TPOT（ms，越左越优）

| 输入→输出 | mono·关MTP | mono·Graph | mono·MTP+Graph | native·关Graph | native·Graph | native·MTP+Graph |
|---|---:|---:|---:|---:|---:|---:|
| 512→128 | 32.8 | 40.9 | 21.9 | 230.9 | 44.5 | **16.4** |
| 512→512 | 34.0 | 33.7 | 21.9 | 245.0 | 44.9 | **20.4** |
| 512→1024 | 35.9 | 32.7 | 24.5 | 245.7 | 45.7 | **20.9** |
| 2048→128 | 43.8 | 38.8 | 31.8 | 237.4 | 47.4 | **20.1** |
| 2048→512 | 44.2 | 38.9 | 40.5 | 244.3 | 47.6 | **25.9** |
| 2048→1024 | 42.9 | 38.9 | 41.7 | 239.7 | 47.9 | **27.2** |
| 4096→128 | 43.6 | 39.6 | 29.3 | 238.2 | 47.7 | **21.5** |
| 4096→512 | 45.5 | 42.3 | 29.6 | 239.4 | 47.6 | **21.8** |
| 4096→1024 | 45.4 | 42.5 | 37.6 | 238.8 | 48.0 | **21.6** |

### 输出吞吐（out tok/s，bs=1，num-prompts=4）

| 输入→输出 | mono·关MTP | mono·Graph | mono·MTP+Graph | native·关Graph | native·Graph | native·MTP+Graph |
|---|---:|---:|---:|---:|---:|---:|
| 512→128 | 27.5 | 21.0 | 38.9 | 4.29 | 20.9 | **49.8** |
| 512→512 | 28.9 | 28.7 | 44.1 | 4.08 | 22.0 | **47.5** |
| 512→1024 | 27.6 | 30.3 | 40.1 | 4.07 | 21.8 | **46.9** |
| 2048→128 | 21.1 | 23.7 | 27.8 | 4.18 | 19.8 | **39.2** |
| 2048→512 | 22.3 | 25.3 | 24.2 | 4.09 | 20.8 | **37.6** |
| 2048→1024 | 23.2 | 25.5 | 23.8 | 4.17 | 20.8 | **36.3** |
| 4096→128 | 19.8 | 21.5 | 27.3 | 4.11 | 18.4 | **33.9** |
| 4096→512 | 21.2 | 22.7 | 32.0 | 4.16 | 20.4 | **42.5** |
| 4096→1024 | 21.6 | 22.9 | 26.1 | 4.18 | 20.5 | **44.3** |

MTP 平均接受长度（含 bonus，上限 4）：mono 2.46–3.24、native 2.40–3.14，两者基本相同。

### 结论（graph-ON 为主）

- **关 MTP：mono 略胜 native**（mono·Graph 33–42 ms vs native·Graph 44–48 ms）。mono 在短输入的 graph 反而比自己的 eager 慢（512→128：40.9 > 32.8），是单请求单步 decode 的 graph replay 固定开销在序列短时盖过收益；长输出才反超 eager。
- **开 MTP：native 反超 mono**（native·MTP 16–27 ms vs mono·MTP 22–42 ms）。两者 accept 相同（2.4–3.2），所以差距来自 **mono fused-verify kernel 的额外开销**而非接受率低；mono·MTP 在长输入（2048/4096→512/1024）最吃亏，verify batch（×4 行）成本盖过投机收益，甚至不如自己关 MTP。
- **取优组合**：关 MTP 用 mono，开 MTP 用 native。

### 与"官方配置 serving 基准"native 的差距（11-23）

本节 native（BF16 KV + Triton + context 200000 + radix/overlap 关）与"原生官方配置 serving 基准"一节的 native（FP8 e5m2 KV + aiter MoE + aiter all-reduce + context 40960 + radix/overlap 开）是**两个不同配置**的同 bs=1 native。差距来自四件事，未逐项拆开：

| 差异项 | 本节 native（BF16 栈） | 官方配置 native | 影响 |
|---|---|---|---|
| KV cache dtype | **bf16** | **fp8_e5m2** | FP8 KV 减半带宽，长上下文读 KV 时收益最大 |
| MoE backend | **triton** | **aiter** | aiter 是 ROCm 上优化的 MoE 内核 |
| all-reduce | 默认 NCCL | **`SGLANG_USE_AITER_AR=1`** | aiter 融合 all-reduce |
| overlap / radix | **都关**（mono 契约） | 都开 | radix 对合成 random-ids 无共享 prefix，影响小；overlap 让 prefill/decode 互叠 |
| context length | **200000** | 40960 | **关键嫌疑**：本节 native 慢的最大单一因素（见口径警告） |

**双 native 配置 TPOT 对比（bs=1、ms）**：

| 输入→输出 | 官方 native·Graph（FP8） | 本节 native·Graph（BF16） | 慢化 | 官方 native·MTP+Graph | 本节 native·MTP+Graph | 慢化 |
|---|---:|---:|---:|---:|---:|---:|
| 512→128 | 25.06 | 44.5 | 1.78× | 11.52 | 16.4 | 1.42× |
| 512→512 | 25.43 | 44.9 | 1.76× | 10.15 | 20.4 | 2.01× |
| 512→1024 | 25.81 | 45.7 | 1.77× | 9.87 | 20.9 | 2.12× |
| 2048→128 | 27.44 | 47.4 | 1.73× | 15.10 | 20.1 | 1.33× |
| 2048→512 | 27.47 | 47.6 | 1.73× | 13.28 | 25.9 | 1.95× |
| 2048→1024 | 27.47 | 47.9 | 1.74× | 14.93 | 27.2 | 1.82× |
| 4096→128 | 27.46 | 47.7 | 1.74× | 13.21 | 21.5 | 1.63× |
| 4096→512 | 27.48 | 47.6 | 1.73× | 13.94 | 21.8 | 1.57× |
| 4096→1024 | 27.46 | 48.0 | 1.75× | 15.37 | 21.6 | 1.41× |

- 关 MTP：BF16 native 比 FP8 native 稳定**慢 ~1.7–1.8×**，且**不随 input_len 增长**——更像是固定带宽/带宽无关部分的开销差，FP8 KV 减半 + aiter MoE 合计能贡献到这个量级；但 200000 vs 40960 的 context 也贡献了 native eager 那一大截。
- 开 MTP：BF16 native 慢 1.33–2.12×、波动大；MTP 路径上 draft + verify 的固定开销在两边都被放大，差异不如关 MTP 那么干净。
- **本节 mono vs native 的比较仍然有效**（同 BF16 栈、同 context、同 overlap/radix），只是把 native 当作"绝对吞吐基线"看时不能用本节数据；要看 native 真实速度请回到上一节（FP8 配置）。

## 数据来源和注意事项

- 主表（batch 1 / batch 2 全长度、四种模式）：原生、Mono（都不开 Graph）为 11-09 测的，两种模式共用同一个服务进程，输入完全相同；Mono + Graph 为 11-10，同一份输入；原生 + Graph 为 11-10，用 `bench_flash_next.py` 测的，随机输入和上面几组不同、长度相同，对 decode 速度基本没影响，但 TTFT 不适合和上面几组逐个比较。这些都是**算子优化前**的基线。
- “最新性能”一节（batch 1，512→64）：11-16–11-17，算子 #1–#10 之后，`bench_flash_next.py` 测的，目录见该节末尾。与主表的 Mono 数字是不同代码版本，不要跨表混用。
- “原生官方配置 serving 基准”一节（11-22/23）：不同技术栈（FP8 KV + aiter），`run_native_graph_matrix.sh` + `sglang.bench_serving`，num-prompts 每格 4×bs。现用数据为 11-23 同一天配对轮（no-MTP `085025` / MTP `094640`，各 27 格，均验证真并发）；失效轮 174256 / 170929 / 144424 已在该节说明。**TPOT 不受波数影响可比；TTFT / 吞吐看 num-prompts 口径。**
- “单 batch BF16 栈 decode 模式对比”一节（11-23）：`run_bs1_api_matrix.sh` + `sglang.bench_serving`，**bs=1、context 200000、overlap/radix 关**，BF16 KV + Triton（与主表同栈，非 FP8/aiter）。`bench_results/20261123_153006_bs1_api_matrix/`。context 200000 会放大 native 的 eager / graph TPOT（见该节口径警告），**只在本节四列之间比，不和上面任何一节跨栈或跨 context 并列**。MTP×关Graph 按要求未测。该节末尾给出与"官方配置 serving 基准"native 的双重对比（差异：KV dtype BF16 vs FP8 / MoE backend Triton vs aiter / all-reduce / radix-overlap / context 40960 vs 200000），关 MTP 差 ~1.7–1.8×，开 MTP 差 1.33–2.12×。- 之前常提的“原生 Graph 约 24.7 tok/s”用的是 FP8 KV + FA3 + AITER，还开了 overlap 和 radix，和这里的 BF16 配置不同，所以没放进表里。
- 每组只测 3 次，单个数字有波动，不适合用来估 P95 / P99。
- 还缺：算子优化后的 batch 1 / batch 2 全长度矩阵，和 Mono + Graph 的 batch 2 数据。

## 怎么测

```bash
# 原生 / Mono，开或不开 Graph，batch 与输入输出长度可以给多个值
python3 bench_flash_next.py --mode native --graph --batch-size 1 --input-len 512 --output-len 64
python3 bench_flash_next.py --mode mono --graph --batch-size 1 2 --input-len 64 512 2048 --output-len 16 64 128
# 额外为每组采一个 Perfetto trace（会让 TTFT/prefill 偏高）
python3 bench_flash_next.py --mode mono --graph --profile --input-len 512 --output-len 64
```

测试开始前会检查 8 张卡是否空闲，有别人的任务在跑就直接报错退出（`--allow-busy-gpus` 可以跳过检查）。这台机器是共用的，**任何一张卡被别人占满，整个服务都会卡住**：每层都要做两次 8 卡通信，一张卡慢，其余 7 张就全在等它，看起来像没有负载地卡死。

`bench_flash_next.py` 全部参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode native\|mono` | 必填 | decode 走 SGLang 原生还是 Monokernel |
| `--graph` | 关 | 只为本次用到的 batch 捕获 decode graph（不 padding） |
| `--batch-size N [N ...]` | 1 | 每轮同时发出的请求数；Mono 只支持 1、2 |
| `--input-len N [N ...]` | 512 | 每个请求的输入 token 数 |
| `--output-len N [N ...]` | 64 | 每个请求的输出 token 数（`ignore_eos`） |
| `--repeats` | 3 | 每组正式测量轮数 |
| `--warmups` | 1 | 每组正式测量前的预热轮数 |
| `--seed` | 42 | 随机输入 token 和服务端的种子 |
| `--profile` | 关 | 正式测量跑完后，每组再采一份 torch-profiler trace（见下面用例 1） |
| `--profile-mono-only` | 关 | 配合 `--profile`，只导出 Monokernel 相关事件的精简 trace |
| `--url` | — | 连接已经在跑的服务，不另外启动（服务须与 `--mode` / `--graph` 一致） |
| `--port` | 30160 | 自己启动服务时用的端口 |
| `--model-path` | Flash-Next 快照 | 模型路径 |
| `--output-dir` | `bench_results/<时间>_<模式>_<graph\|eager>_...` | 结果目录 |
| `--keep-server` | 关 | 测完不关服务，方便再用 `--url` 接着测别的组合 |
| `--numa auto\|on\|off` | off | rank i 绑 NUMA 节点 i；别人的任务常占满 NUMA 0，绑上会让 rank 0 加载时被 OOM 杀掉，所以默认不绑 |
| `--strict-accuracy` | 关 | Mono：shadow 精度检查失败时拒绝请求，而不是只记录 |
| `--allow-busy-gpus` | 关 | 卡被占用时只警告，不退出 |
| `--startup-timeout` | 1800 | 等服务启动的秒数（加载模型约 4–5 分钟） |
| `-- <sglang 参数>` | — | `--` 之后的内容原样传给 `sglang.launch_server` |

想看每个融合 kernel 内部各阶段各用了多久（torch profiler 只能看到 kernel 的起止，看不到里面）：

```bash
SGLANG_AMD_FLASH_STAGE_TIMING=1 SGLANG_AMD_FLASH_STAGE_TIMING_STEP=5 \
  python3 bench_flash_next.py --mode mono --graph --input-len 512 --output-len 64 --output-dir <运行目录>
python3 tools/merge_flash_next_stage_timing.py --run-dir <运行目录>/runtime
```

只采指定的第 5 个 fused decode step（可改），并覆盖 kernel 入口到末尾的所有阶段；eager 和 decode graph 都支持。八张卡分别记录设备端时间，合并后导出 `<运行目录>/runtime/stage-timing.perfetto.json` 和各阶段耗时汇总。粒度到混音、投影、卷积、稀疏注意力选块、路由、专家、两处 all-reduce 等待等。
kernel 入口时间由 kernel 内的设备端标记记录；`layer gdn/qsa` 从 attention kernel 的入口标记开始，在对应的 `post` kernel 最后一个 barrier 结束，不再用下一个 attention kernel 的开始时间代替结束时间。核内阶段只画 block 0 到达下一个 grid barrier 之前的计算区间。block 0 在 barrier 里等其余 block 的时间（`block 0 grid wait`，不等于整卡空闲）从 11-15 起默认不放进合并后的 trace，所以时间轴上两段计算之间的空白就是等待；要看这些等待，合并时加 `--keep-idle`（见下文“设备端阶段计时与每 CU 计时”）。

要把每一步 decode 的核内阶段直接放进完整 torch-profiler trace（与 GPU kernel 同一时间轴），用全量采集工具：

```bash
python3 tools/profile_flash_next_serving.py --mode monokernel --kernel-stages \
  --input-tokens 512 --output-tokens 64 --batch-size 1 --output-dir <运行目录>
```

完整 trace 输出在 `<运行目录>/monokernel/inference.perfetto.json.gz`。工具会跳过预热，只对正式请求的每个 decode step 记录核内阶段；trace 采集会有额外开销，不用于性能验收。

结果默认写到 `bench_results/<时间>_<模式>_<graph|eager>/`。其中 `summary.md` / `summary.csv` 是汇总表，`results.json` 记录每个 token 的到达时间和服务配置，`profile/` 里是 trace。Mono 只支持 batch 1 和 2；context 默认 4096，用 `--context-length` 可以加到 262144（输入加输出不能超过 context）。

已有的 Perfetto trace（batch 1，512→64）在 `profiles/` 下：原生、原生 + Graph、Mono 各一份，用 Perfetto UI 的 Open trace file 打开。这三份是 torch profiler 采的，带模型分层标记。

要采 hipprof 的 trace（HIP 层面的 kernel 和 API，比 torch profiler 更底层），用同一个采集工具加 `--hipprof`：

```bash
python3 tools/profile_flash_next_serving.py --mode native --hipprof \
  --input-tokens 512 --output-tokens 64 --batch-size 1 --output-dir <目录>
python3 tools/profile_flash_next_serving.py --mode native --hipprof --decode-graph ... # 原生 + Graph
python3 tools/profile_flash_next_serving.py --mode monokernel --hipprof ...            # Mono
```

加载模型和预热不会被采集，只采被测的那一次请求。输入 token 和 `profiles/` 下现有三份完全一致。结果是 `<目录>/<模式>/hipprof/<模式>.pftrace`，同样用 Perfetto 打开。

## 三个 profile 工具的区别（11-13 更新）

三个工具都走同一个合并核心 `merge_profiles`，但定位完全不同：要性能数字顺带 trace 用基准脚本；要干净可复现、带核内阶段的深度 trace 用专用采集工具；trace 已抓过只想换种方式重导出用离线重合并工具（不碰 GPU，秒级）。

| 工具 | 定位 | 服务器 | trace 数量 |
|---|---|---|---|
| `bench_flash_next.py --profile` | 性能基准跑完后顺手采 trace | 自己拉起或 `--url` 附加，配置即基准配置 | 每个 case 一份 |
| `tools/profile_flash_next_serving.py` | 专用单次全推理采集，支持 hipprof / 核内阶段 | 自己拉起（或 `--url` 附加），一次采集一个请求 | 每 mode 一份 |
| `tools/summarize_serving_profile.py` | 对已保存的原始 rank trace 离线重新合并 | 不启动，必须已有 `ranks/*TP-*.trace.json.gz` | 覆盖 / 重建 |

校验（decode 覆盖、8 rank 完整性、token 行数）三者在**完整** trace 上做，只有导出内容受 `mono_only` 影响。

### 用例 1：性能基准 + 顺带 trace（`bench_flash_next.py`）

先跑完全部 timed waves 拿到干净性能数字，然后每个 case 单独 `start_profile → 一轮 wave → stop_profile`。`with_stack` 固定关闭，`--profile` 会拖慢 eager 步（prefill 和不开 graph 的 decode 的 timed 数字也受影响）。

```bash
# 基准 + 每 case 一份完整 Perfetto trace
python3 bench_flash_next.py --mode mono --graph --profile \
  --batch-size 1 --input-len 512 --output-len 64

# 基准 + 精简 trace：只保留融合 kernel、核内阶段、inference/ 步进标记
python3 bench_flash_next.py --mode mono --graph --profile --profile-mono-only \
  --batch-size 1 2 --input-len 64 512 2048 --output-len 16 64 128
```

| 参数 | 说明 |
|---|---|
| `--profile` | timed 重复跑完后，每个 case 抓一份 torch-profiler trace（Perfetto `.json.gz`） |
| `--profile-mono-only` | 配合 `--profile`：导出精简版 `inference.mono_only.json.gz`，约 1% 事件量（b1 512→64 实测 313 MB → 2.3 MB）；丢弃 host / 前端 / client 事件 |
| `--url` | 附加到已在跑的服务（须已开 `SGLANG_AMD_PROFILE_RANGES=1`） |

输出在 `bench_results/<stamp>/profile/b{batch}_{in}-{out}/` 下，含 `inference.perfetto.json.gz`（或精简版）、`summary.json`、`ranks/`、`host/`。

### 用例 2：专用单次采集（`tools/profile_flash_next_serving.py`）

一次启动只服务一次采集，全程只包裹一个被测请求。可 `--mode both` 依次跑 native + monokernel 做对比。独有能力：`--hipprof`（HIP 层 `.pftrace`）、`--with-stack`、`--kernel-stages`（把核内阶段嵌入 torch trace 时间轴）、`--keep-python-functions`。额外校验：mode 与实际路由匹配、shadow 工作未污染请求、fused 路由 decode 计数与 trace 对齐、tokenize / detokenize host range 必须捕获到。写 `manifest.json` 记录源码 SHA256，保证可复现。

```bash
# Mono + decode graph + 核内阶段，精简导出
python3 tools/profile_flash_next_serving.py --mode monokernel --decode-graph --kernel-stages --mono-only \
  --input-tokens 512 --output-tokens 64 --batch-size 1 --output-dir <目录>

# native + monokernel 各采一份完整 trace 对比
python3 tools/profile_flash_next_serving.py --mode both \
  --input-tokens 512 --output-tokens 64 --output-dir <目录>
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode native\|monokernel\|both` | both | 采哪种模式；`both` 让 native 和 monokernel 各启动一次，输出到同一目录方便对比 |
| `--input-tokens` / `--output-tokens` | 512 / 64 | 被测请求的输入 / 输出长度 |
| `--batch-size 1\|2` | 1 | 被测请求数 |
| `--warmup` | 2 | 正式采集前的预热轮数（不采集） |
| `--decode-graph` | 关 | 只为被测 batch 捕获 decode graph |
| `--mono-only` | 关 | 合并时只导出 monokernel 相关事件 → `inference.mono_only.json.gz`（校验仍用完整 trace）；要求 torch-profiler 采集且 `--mode monokernel` |
| `--kernel-stages` | 关 | 把每个被测 decode step 的设备端阶段 span 嵌入 torch trace；要求自启动的 monokernel torch-profiler 采集 |
| `--cu-stages` | 关 | 同时记录每个 CU 在每个时刻跑的是什么（每 CU 一行），采完自动合并成 `inference.perfetto.cu_stages.json.gz`（加 `--mono-only` 时为 `inference.mono_only.cu_stages.json.gz`），见下文 |
| `--cu-steps N` | 1 | 配合 `--cu-stages`：记录几个 decode step，取值 1..输出数−1；每多一步每卡多约 66 MB JSON，建议 ≤ 4 |
| `--hipprof` | 关 | 改用 hipprof 在 HIP 层采集（`.pftrace`），与 `--mono-only` 互斥 |
| `--with-stack` / `--keep-python-functions` | 关 | 保留 python 调用栈 / python 函数事件 |
| `--url` / `--host-event-dir` | — | 附加到已开 `SGLANG_AMD_PROFILE_RANGES=1` 的服务；后者是该服务配置的前端事件目录 |
| `--port` | 30160 | 自己启动服务时的端口 |
| `--model-path` | Flash-Next 快照 | 模型路径 |
| `--output-dir` | `profiles/<时间>_<模式>_<选项>` | 输出目录 |
| `--resume` | 关 | 往已有目录里补采缺少的模式，不覆盖已有结果 |
| `--allow-busy-gpus` | 关 | 卡被占用时只警告，不退出 |
| `--startup-timeout` | 1200 | 等服务启动的秒数 |

输出在 `<目录>/{native,monokernel}/` 下，含 `inference.perfetto.json.gz`（或精简版）、`operators.csv`、`summary.json`、`manifest.json`、`README.md` 汇总表。

### 用例 3：离线重合并（`tools/summarize_serving_profile.py`）

对用例 2 保存的原始 rank trace 重新合并，不启动服务器、不加载模型。原始 `ranks/*TP-*.trace.json.gz` 一直保留在运行目录里，任何时候都能换一种合并方式重导出。

```bash
# 从已有运行目录重建精简版 trace（无需重新加载模型）
python3 tools/summarize_serving_profile.py --run-dir <目录>/monokernel --mono-only

# 重建带 python 函数事件的完整版
python3 tools/summarize_serving_profile.py --run-dir <目录>/monokernel --keep-python-functions
```

| 参数 | 说明 |
|---|---|
| `--run-dir` | 用例 2 的运行目录（须含 `capture.json` 和 `ranks/*TP-*.trace.json.gz`） |
| `--mono-only` | 重建成 `inference.mono_only.json.gz` 精简版 |
| `--keep-python-functions` | 重建成保留 python 函数事件的完整版 |

每次重导出会在 `<run-dir>/postprocess.json` 记录所用 `profile_trace.py` 的源码 SHA256 和选项，之前 summary 里的 shadow 状态、prompt 长度等字段会合并回去。

## 设备端阶段计时与每 CU 计时（11-15 更新）

torch profiler 只能看到融合 kernel 的起止。要看 kernel 内部，有两种设备端计时，都只对 Mono 生效，eager 和 decode graph 都支持：

- **阶段计时**（`SGLANG_AMD_FLASH_STAGE_TIMING=1`）：只有 block 0 打点，得到“block 0 何时到达每个 grid barrier”，每卡一行。
- **每 CU 计时**（再加 `SGLANG_AMD_FLASH_CU_TIMING=1`）：每个 block 都打点并记下所在的 CU，trace 里每个计算单元一行（`SE<se>.SH<sh>.CU<cu> (block <b>)`），能看出某一时刻每个 CU 在跑哪个算子。

### 采集

```bash
# 方式 A：跑基准时顺带采（第 5 个 decode step；只要阶段计时就去掉 CU_TIMING）
SGLANG_AMD_FLASH_STAGE_TIMING=1 SGLANG_AMD_FLASH_CU_TIMING=1 SGLANG_AMD_FLASH_STAGE_TIMING_STEP=5 \
  SGLANG_AMD_FLASH_REPORT_DIR=<运行目录>/runtime \
  python3 bench_flash_next.py --mode mono --graph --input-len 512 --output-len 64 --output-dir <运行目录>
python3 tools/merge_flash_next_stage_timing.py --run-dir <运行目录>/runtime

# 方式 B：专用采集工具，采完自动合并（环境变量、buffer 大小和 watchdog 都由工具设置）
python3 tools/profile_flash_next_serving.py --mode monokernel --decode-graph --cu-stages --cu-steps 2 \
  --input-tokens 512 --output-tokens 64 --output-dir <目录>
```

环境变量：

| 变量 | 说明 |
|---|---|
| `SGLANG_AMD_FLASH_STAGE_TIMING=1` | 打开 block 0 阶段计时 |
| `SGLANG_AMD_FLASH_CU_TIMING=1` | 打开每 CU 计时（与上一项共用时间基准，两组行在同一时间轴上对齐） |
| `SGLANG_AMD_FLASH_STAGE_TIMING_STEP` | 从第几个 decode step 开始导出；0（默认）不自动导出 |
| `SGLANG_AMD_FLASH_STAGE_TIMING_STEPS` | 导出几个 step |
| `SGLANG_AMD_FLASH_STAGE_TIMING_RECORDS` / `SGLANG_AMD_FLASH_CU_TIMING_RECORDS` | 记录 buffer 大小；CU 默认 8192 条/ block，约两个 step（每步每 block 约 3150 条），超了会在结果里标 `dropped` |
| `SGLANG_AMD_FLASH_REPORT_DIR` | 原始 `stage-timing-*-rank-*.json` / `cu-timing-*-rank-*.json` 的写出目录 |

注意事项：
- 一个 64 token 的请求只有 63 个 decode step，`--cu-steps` 最多填输出数 − 1，填满会什么都导不出来。
- 导出在调度进程里同步进行，步数多时很慢（32 步约 7 分钟、每卡 2.1 GB）。手动启动服务时要自己加大 `--watchdog-timeout`（工具会自动传 `max(300, 60·N)`），否则 SGLang 的 300 秒 watchdog 会把服务杀掉，客户端只看到 `Connection refused`。
- 每 CU 计时每步每卡约 25 万个 span，打开整个 trace 很吃内存，一次采 1–4 步就够。

### 合并（`tools/merge_flash_next_stage_timing.py`）

八张卡各用自己的时钟打点，合并时用跨卡 all-reduce 最后一个 `peer wait` 的释放时刻拟合出每张卡相对 rank 0 的偏移和漂移（#12 之前每步约 99 对；#12 去掉了 attn 的 peer wait 14，之后约 51 对：post 48、PLE 514、entry 614、tail 634），把所有行对齐到 rank 0 的时钟上。实测残差中位数约 0.3 us、最大 1.7 us，**跨卡相差 2 us 以内的差异当作噪声**。

**合并后的 trace 默认只保留计算区间**：每 CU 行上的 `wait ...`（barrier 等待）、`gap ...`（两次 launch 之间的空闲），以及阶段行上的 `block 0 grid wait` 都不导出，所以一行上的空白就是等待或空闲。这些等待只是不画出来，对齐、跨卡检查和汇总里的 compute / wait / gap 合计照样用它们计算。`merge_profiles` 嵌入 torch trace 的核内阶段（`--kernel-stages`）同样默认不带 `block 0 grid wait`。

有每 CU 数据时，合并结果还会在每个 rank 下增加 `grid (all CUs)` 轨道：对每个 `(step, layer, kernel, stage)`，用最早 block 计算开始到最晚 block 到达 barrier 的时间范围。它补足只记录 block 0 的 device-stage 算子行看不到其他 block 尾部工作的限制；例如 block 0 先到 barrier 后等待的时间，会落在 grid 范围行而不是 block 0 的计算行上。`args.blocks` 是参与该范围的 block 数，`median_arrival_us` 是从范围起点到 block 中位到达时间的偏移。用 `--no-grid` 可关闭该轨道；其范围只表示 block 到达 barrier，不包含 barrier 释放后的等待。

```bash
python3 tools/merge_flash_next_stage_timing.py --run-dir <运行目录>/runtime                # 默认：只有计算区间
python3 tools/merge_flash_next_stage_timing.py --run-dir <运行目录>/runtime --keep-idle    # 加回 wait / gap span
python3 tools/merge_flash_next_stage_timing.py --run-dir <运行目录>/runtime --steps 1-4    # 多步采集只保留其中几步
python3 tools/merge_flash_next_stage_timing.py --run-dir <运行目录>/runtime --no-grid     # 不生成 grid (all CUs) 轨道
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--run-dir` | 必填 | 含 `stage-timing-*-rank-*.json` 的目录 |
| `--output` | `<run-dir>/stage-timing.perfetto.json`（有 CU 数据时为 `.json.gz`） | 合并后的 Perfetto 文件 |
| `--summary` | `<run-dir>/stage-timing-summary.json` | 汇总：每阶段耗时、对齐结果（`alignment`）、每 CU 的 compute / wait / gap 合计（`compute_units`） |
| `--no-cu` | 关 | 有 `cu-timing-*` 也不合并每 CU 行 |
| `--steps 5` / `3-6` / `1,4-5` | 全部 | 每 CU 数据只保留这几个 decode step（从 1 开始数，阶段行全保留）；32 步只留 4 步约 253 MB、13 分钟 |
| `--gzip` | 关 | 没有 CU 数据时也输出 `.gz` |
| `--align fit\|offset\|none` | fit | 对齐方式：偏移 + 漂移 / 只偏移 / 不对齐（各卡保留原始时钟，只能比较时长） |
| `--keep-idle` | 关 | 把 barrier 等待和 launch 间空闲也导出成 span |
| `--no-grid` | 关 | 不生成基于每 CU 计算区间的 `grid (all CUs)` 轨道 |

终端会打印对齐结果、所有 CU 的计算 / 等待 / 空闲合计，以及最受 barrier 限制和最受计算限制的 5 个 CU。

在 Python 里调用时对应的开关是 `merge(..., keep_idle=True)` 和 `merge_profiles(..., keep_device_waits=True)`。

### 读 trace

- 每 CU 行上的 span 名形如 `layer 12 gdn: conv state`，`args` 里有 block、step、layer、kernel、stage、CU。
- 一个 block 在同一次 launch 内不会换 CU，但下一次 launch 可能被放到别的 CU 上，所以同一行会先后出现多个 block（汇总里的 `shared_units`），这是正常的；launch 内换 CU 的次数记在 `migrated_launch_count`，目前实测为 0。
- 每 CU 行是单独的 Perfetto 文件，不在 torch-profiler 合并 trace（`inference.perfetto.json.gz`）里。

### 设备自检（不加载模型，单卡约 1 秒）

改过 `kernel.cpp` 后跑一次，确认 CU 分布、打点顺序和有无丢失：

```bash
python3 tools/verify_flash_next_cu_timing.py --device 0 --launches 4
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--device` | 0 | 用哪张卡 |
| `--launches` | 4 | 跑几次 `hc_mix` |
| `--rows 1\|2` | 1 | decode 行数 |
| `--records` | 1024 | 每 block 的记录容量 |
| `--output-dir` | — | 写出 Perfetto trace 和报告 |

11-13 在 card 0 上：80 个 block 落在 80 个不同的 CU 上，每 block 36 个打点，没有丢失；`hc_mix` 每次 launch 每个 CU 约 23 us 在算、约 361 us 在 grid barrier 里等。


## Mono 算子修改记录（11-16–11-24，#1–#16）

下面几处改动都是同一类问题：某个阶段的任务数太少，只有少数几个 block 在算，其余 block 停在 grid barrier 里等；或者任务数够但每个 wave 内是串行的 load-等待。per-CU trace 里看到的“某几个 CU 特别长”就是这几个 block 所在的 CU（block 每次 launch 落在不同 CU 上，所以每层长的 CU 不一样）。

trace 里的阶段名按“结束于哪个 barrier”命名。11-24 之前的 trace 里 post kernel 的 `router.top10`（stage 40）实际是 **router gemv**，`shared gate`（stage 41）实际是 **top-10 选择 + shared gate gemv**；#12 之后改名为 `router+inject dots`（40，router gemv + shared gate + 第 2 轮 inject gate dot）和 `top10 select`（41）。旧编号（14、21、43、50–54、60/61）保留在 `stage_timing.py:LEGACY_SEGMENTS`，重新合并旧 trace 时名字不变。

| # | 算子 | 改前 | 改动 | 精度 | 状态 |
|---|---|---|---|---|---|
| 1 | HC `mix.down`（10240→320，`run_mix`，hc_mix / post / gdn / qsa / tail 共用） | 普通 gemv，20 个 tile，只有 block 0–4 在算，每个 wave 走完 640 步 K；layer 8 gdn 约 276 us | `mix_down_partials`：拆成 tile × 256 列的 split-K 任务（b1 共 800 个，所有 wave 都有活），FP32 部分和写到 `partials [2, 40, 320]`；barrier 后每个 block 按 chunk 顺序把 40 个部分和加进 LDS（`mix_down_reduce`），直接给 mix.up 用 | 求和顺序与 `matvec16(split_k=256)` 相同，**逐位一致**（72/72 个张量：输出、lowrank、gates，4 层，b1/b2） | 已验证：单独测 `hc_mix` b1 从 340–360 us 降到 91 us，b2 111 us；`verify_flash_next_{hc,gdn,qsa,io,moe}` 通过 |
| 2 | MoE top-10 选择（post kernel，stage 41） | block 0 一个线程串行：10 轮 × 512 个专家，每轮从显存重读 logits，还要和已选专家逐个比较；rank 0 上 block 0 中位数约 **493 us/层**，48 层约 24 ms/token | `router_topk`：每行用一个 wave（block 1+row 的 wave 0，和 block 0 上的 shared gate gemv 并行）。每个 lane 在寄存器里放 8 个 logits，最大值和每轮 argmax 都用 wave 内 butterfly 归约，已选专家用位掩码标记 | 选择规则不变（严格 `>`、相同值取最小 id、-inf/NaN 不会选中）；概率按选择顺序串行求和再相除，按设计应逐位一致 | 已改代码，逐位一致**尚未验证** |
| 3 | router gemv（2560→512，post kernel，stage 40） | 512/16 = 32 个 tile，只有 block 0–7 在算；`matvec16` 每 16 列发一次 load 就等它返回，一个 tile 要等 160 次；约 **64 us/层** | `router_gemv`：每个 wave 一次预取 128 列，算当前块的同时加载下一块（双缓冲），等待次数降到约 20 次 | 一个累加器串过整个 K，MMAC 顺序与 `matvec16(split_k=0)` 相同，按设计应逐位一致 | 已改代码，逐位一致**尚未验证**。改完后仍只有 32 个 wave 在算，所以这几个 CU 仍会比其余的长 |
| 4 | GDN `qkvz+ba gemv`（2560→2048 + 2560→12，gdn kernel，stage 310） | 两次普通 gemv：qkvz 128 个 tile（b1）用 wave 0–127，ba 1 个 tile 又从 wave 0 开始，所以 wave 0 串行做两个 tile；每个 tile 同样是 160 次串行 load | 双缓冲 gemv 抽成公共的 `matvec16_pipelined`（router gemv 也改用它）；qkvz 和 ba 放进同一个任务空间，ba 排在 qkvz 之后（b1 在 wave 128，b2 在 wave 256/257），不再和 qkvz tile 0 挤在 wave 0 | 与 #3 相同，按设计应逐位一致 | 已编译运行，stage 310 降到改前的约 30%；TPOT 43.09 → 40.37 ms。逐位一致**尚未验证**。b1 仍只有 129/320 个 wave 有活，见下文“待做” |
| 5 | shared gate gemv（2560→1，post kernel，stage 41，trace 名 `shared gate`） | #2 之后 stage 41 里 block 0（shared gate）约 **46 us/层**，block 1（top-10 选择）约 28 us，其余 block 1.8 us（`profiles/20261116_173021_…_csteps2`，rank 0，96 次 launch 中位数）。原来是普通 `gemv`，只有 1 个有效输出，同样要串行等 160 次 load | 直接在 block 0 的 wave `row` 上调用 `matvec16_pipelined(..., valid=1)`。block 和 wave 的分配不变，仍和 block 1/2 上的 top-10 并行 | 累加顺序与 `matvec16` 相同，按设计应逐位一致 | 已编译运行（和 #6–#9 一起测，见下文“改动后的端到端性能”），逐位一致**尚未验证**。改完后 stage 41 预计由 top-10 的约 28 us 决定 |
| 6 | MoE `gate+up gemv`（post kernel，stage 42） | 所有 block 都在算，但每个 tile 用 `matvec16`，160 次串行 load；约 **59.5 us/层** × 48 = 2.86 ms/步 | 改用 `matvec16_pipelined` | 同 #3，按设计应逐位一致 | 已编译运行，逐位一致**尚未验证** |
| 7 | `normalize`（HC 4 个分支的 RMSNorm，post / gdn / qsa 的 `mix.normalize`，stage 30 / 300 / 401） | b1 只有 4 个任务，全挤在 block 0 的 4 个 wave 上，每个 lane 串行 load 40 次；post 约 **30.6 us/层**，gdn 约 37 us，qsa 约 36.5 us，合计约 3.2 ms/步 | 任务改为先横向铺到不同 block（`wave = wave_in_block * Blocks + blockIdx.x`）；每个 lane 一次 load 完 40 个值放寄存器，平方和与输出两遍都复用 | 每个任务仍由一个 wave 算完，每个 lane 的求和顺序和输出表达式不变，按设计应逐位一致 | 已编译运行，逐位一致**尚未验证** |
| 8 | QSA `qkv+index gemv`（2560→2048 + 2560→640，qsa kernel，stage 405） | 两次普通 gemv 都从 wave 0 开始，wave 0–39 串行做两个 tile；约 **148 us/层** × 12 = 1.75 ms/步 | 同 #4：两个 gemv 合进一个任务空间（qkv 168 个任务中前 128 个，index 在后），都用 `matvec16_pipelined` | 同 #3，按设计应逐位一致 | 已编译运行，逐位一致**尚未验证** |
| 9 | GDN / QSA `output gemv`（768→2560，stage 313 / 413） | `matvec16` 串行 load；gdn 约 25 us，qsa 约 29 us | `matvec16_pipelined` 加模板参数 `Width`（K=768 也能用），新增 `pipelined_gemv<Width>`，tile 到 wave 的映射与 `gemv` 相同 | 同 #3，按设计应逐位一致 | 已编译运行，逐位一致**尚未验证** |
| 10 | QSA `softmax+attn`（qsa kernel，stage 412） | b1 只有 3 个任务（3 个 head），一个 block 一个任务；block 内 64 个线程一组一组处理 64 个 token，每组两次经 shared memory 往返 + `__syncthreads`，value 累加每 token 3 次依赖 global load 串行；约 **330 us/层** × 12 = 3.96 ms/步 | 每个 (row, head, 64 列 chunk) 一个 wave（b1 共 12 个任务，先横铺到不同 CU）。每个 lane 固定一列，score / slot 用 wave 内 `__shfl` 广播，不再走 shared memory；64 个 value load 提前发出（16 个在飞，一次发 64 个要 256 VGPR 会 spill） | 每个 lane 的 max / normalizer / accumulator 仍按 token 原顺序逐 token 累加，表达式不变，按设计应逐位一致 | 已编译运行（11-17），TPOT 34.48 → 32.92 ms（不开 Graph）/ 29.17 ms（开 Graph）。逐位一致**尚未验证**，stage 412 还需复测一次 per-CU profile |
| 11 | QSA `softmax+attn` 再优化（qsa kernel，stage 412，11-24） | #10 之后 b1 仍只有 12 个 wave（row × head × 4 个 64 列 chunk），每个 wave 要串完该行全部 token；每个 lane 一列，一个 token 一次 2 字节 load；**254.6 us/层** × 12 = 3.06 ms/步（`profiles/20261124_101804_…_csteps2`，rank 0/1） | 对选中 token 做 split-K：一个 wave 负责 (row, head, 64 个 token 的 split)，b1 512 时 24 个 wave，2051 token 预算下 99 个。lane 持有 4 列，一次 8 字节向量 load 覆盖一个 token。原子计数器选出每个 (row, head) 最后到达的 wave 做串行合并，不加 grid barrier | **split 宽度取 native Triton 的 `BLOCK_N`，每个 wave 取到自己 split 为止的 score 前缀 max**，合并时按 `alpha = exp2(prev_max - cur_max)` 回放，逐块复刻 native 的 flash-attention 链。先写的“全局 max + partial 直接相加”版本对 native 误差翻三倍（len 2048 core nrmse 5.7e-4 → 1.6e-3），前缀 max 版把 24 个 case 中 23 个恢复到与旧 kernel 完全相同的 nrmse，20/24 逐位相同（其余 4 个差几 ULP，为 block 内 fmaf 重结合，对 native 的 max-abs 误差不变） | 已验证：`verify_flash_next_qsa` 384 项全过（context 4096 全层全 rank 192 项 + 16k + 256k，eager 与 graph replay）；115 VGPR 无 spill（基线 192 VGPR / 102 SGPR spill）。TPOT 32.92 → **31.01 ms**（不开 Graph）/ 29.17 → **26.23 ms**（开 Graph），服务端 `serving_shadow_passed`，8 卡 graph replay 与 eager 逐位一致。stage 412 的新耗时**尚未复测**（机器被别的任务占住） |
| 12 | post kernel barrier 重排（11-24） | 22 个 grid barrier：attn all-reduce（10–14）、inject 第 1 轮 gate/add（20/21）、mix（30–33）、router（40）、top-10 + shared gate（41）、gate+up（42）、silu（43）、down（44）、combine（45）、MoE all-reduce（50–54）、inject 第 2 轮（60/61） | 降到 15 个：① 第 1 轮 inject gate dot 提到 attn all-reduce 之前，第 2 轮放进 router 窗口（固定在最高的 `rows×4` 个 block 上），每个 (row, branch) 一个 block，b1 时 4 个 block 并行而不是 1 个 block 串 4 次；② shared expert gate 并入 router 的任务空间（排在最后一个 router tile 之后的 wave）；③ silu 并进 down gemv，每个 wave 在自己的 LDS 行里算 80 宽激活（wave 内同步，不再有 barrier 43 和全局往返）；④ combine 并进 MoE all-reduce 的 publish 循环；⑤ attn all-reduce 末尾的 peer wait（14）推迟到 MoE all-reduce 的 epoch 自增处（44）做，跨卡偏差和整段 mix+MoE 重叠 | 运算顺序、每个线程的操作数和两次 BF16 舍入都不变，按设计应逐位一致 | 已编译，无 VGPR spill；离线单测通过。11-24 上卡跑通（见下文 #12–#16 一行），服务端 shadow 通过；`verify_flash_next_*` 逐模块对比**还没跑** |
| 13 | GDN decode 递推（gdn kernel，stage 312 → 315 + 312） | b1 每个 head 一个 block，共 6 个 block 在算 | 每个 head 的 128 个 value 行拆成 4 份放到不同 block（b1 24 个 block），新 barrier 315 之后再按 (row, head) 做 head RMSNorm + gate，读已写出的 BF16 `recurrent`。barrier 315 只在 decode 时执行，MTP verify 不走 | 每行独立，读回的 BF16 值与原来寄存器里的 `head_output` 相同，按设计应逐位一致 | 已编译，11-24 上卡跑通、服务端 shadow 通过；逐模块对比**还没跑** |
| 14 | QSA `norm+rope+kv`（qsa kernel，stage 406） | q/k 的 norm+rope（每行 4 个任务）和 index-q 的 norm+rope + ring 写（每行 4 个任务）是两个前后串行的循环，b1 各 4 个 block | 合进一个任务空间，b1 一次 8 个 block | 任务体不变，每个 block 最多一个任务 | 已编译，11-24 上卡跑通、服务端 shadow 通过；逐模块对比**还没跑** |
| 15 | PLE key/value gemv（stage 520）、lm head（stage 644） | `matvec16`，每 tile 160 次串行 load | 换成 `pipelined_gemv`，tile 到 wave 映射不变 | 同 #3 | 已编译，11-24 上卡跑通、服务端 shadow 通过；逐模块对比**还没跑** |
| 16 | `matvec16_pipelined` 预取深度 | 双缓冲（`PipeDepth = 2`，每个 wave 同时有 1 块 128 列在飞） | 试过 `PipeDepth = 3`（同时 2 块在飞），**已退回 2** | 任意深度下 K 的累加顺序都相同，逐位一致 | 上卡实测无收益、寄存器多 37–55 个，见下文“PipeDepth 2 vs 3” |

#1 的改前数据来自 `profiles/20261116_150357_monokernel_monoonly_cu_512-64_b1_csteps2`，#6–#10 的改前数据来自 `profiles/20261116_173021_monokernel_monoonly_cu_512-64_b1_csteps2`（均 rank 0，2 个 decode step × 48 层，per-CU 计时）。

关于 #3：要让 80 个 block 都参与 router gemv，只能做跨 wave 的 split-K，但这会改变 router logits 的舍入。路由边界（第 10/11 个专家）打平本来就是已知的精度问题，所以这次没有做 split-K。

### 还没做的较大项

来自同一份改前 profile（`20261116_173021…`）：

- `attn.reduce` / `moe.reduce`（stage 13 / 53，#12 之后 MoE 的是 47）：各约 25 us/层，时间花在跨 8 卡的 system-scope atomic load 等待上，改计算没用。
- QSA `top512 select`（stage 410）：约 86 us/层，bitonic 排序，改排序网络会影响 tie-break。
- `qkvz+ba gemv` 的 CU 占用率：见下文“待做：gemv 阶段仍有空闲 CU”。

原列表里最大的 QSA `softmax+attn`（约 3.96 ms/步）已在 11-17 作为 #10 改掉（降到 3.06 ms/步），11-24 又作为 #11 做了 split-K。

### 待做验证（#2–#10 的逐位一致）

```bash
python3 tools/verify_flash_next_moe.py            # router logits / top_ids / top_weights 与改前逐位一致（#2、#3）
python3 tools/verify_flash_next_gdn.py            # #4、#9、#10 涉及的 GDN/QSA 输出
python3 tools/verify_flash_next_cu_timing.py --device 0 --launches 4
python3 tools/profile_flash_next_serving.py --mode monokernel --decode-graph --cu-stages --cu-steps 2 --mono-only \
  --input-tokens 512 --output-tokens 64 --output-dir <目录>   # 看 stage 40/41/412 是否变短
```

### 改动后的端到端性能（11-16–11-17，batch 1，512→64）

除最后一行外都是 Mono 不开 Graph：

| 版本 | TTFT ms | TPOT ms | E2E s | decode tok/s |
|---|---:|---:|---:|---:|
| 改前 Mono（11-10，主表） | 633 | 94.7 | 6.60 | 10.56 |
| 11-16 前一次测量（#1、#2） | 604 | 45.03 | 3.44 | 22.21 |
| 11-16（#1、#2、#3） | 587 | 43.09 | 3.30 | 23.21 |
| 11-16（#1–#4） | 597 | 40.37 | 3.14 | 24.77 |
| 11-16（#1–#9） | 584 | 34.48 | 2.76 | 29.00 |
| **11-17（#1–#10）** | **617** | **32.92** | **2.69** | **30.38** |
| **11-17（#1–#10，开 Graph）** | **587** | **29.17** | **2.42** | **34.29** |
| **11-24（#1–#11）** | **649** | **31.01** | **2.60** | **32.24** |
| **11-24（#1–#11，开 Graph）** | **593** | **26.23** | **2.25** | **38.13** |
| **11-24（#1–#16，`PipeDepth = 2`，开 Graph）** | **616** | **25.57** | **2.23** | **39.12** |
| 参照：原生 + Graph（11-10，主表） | 660 | 45.5 | 3.53 | 21.96 |

3 轮明细已删（均值即上表；#1–#10 不开 Graph 的第 2、3 轮记录完全相同，疑似重复，待随全矩阵重测一并重跑）。

11-24 的 #11 数据目录：`bench_results/20261124_qsa_splitk_eager`（prefill 642.15 ms、output tok/s 24.59）/ `…_graph`（prefill 586.50 ms、output tok/s 28.51），3 轮；两次运行服务端均为 `serving_shadow_passed`，开 Graph 的那次 8 个 rank 的 `AMD_FLASH_GRAPH_EAGER_CHECK` 全部 logits nrmse 0.0、48 层状态全 match。

各版本 prefill / output tok/s 与数据目录：#1–#3：prefill 581.07 ms、output tok/s 19.38（`bench_results/20261111_monokernel_eager_b1_512-64-1/`）；#1–#4：prefill 590.22 ms、output tok/s 20.38；#1–#9：prefill 578.40 ms、output tok/s 23.22（`…-1234`）；#1–#10 不开 Graph：prefill 609.91 ms、output tok/s 23.80（`…-12362`）；#1–#10 开 Graph：prefill 581.66 ms、output tok/s 26.40（`…-12348`）。

- Mono 不开 Graph 的 TPOT 从 94.7 ms 降到 31.01 ms（−67%），比原生 + Graph 的 45.5 ms 快约 32%；开 Graph 后 26.23 ms，快约 42%。各步增益：#5–#9 这一轮 −5.9 ms/token（40.37 → 34.48），#10 再 −1.6 ms（不开 Graph）/ 开 Graph 增益约 11%（3.75 ms），#11 再 −1.9 ms（不开 Graph，32.92 → 31.01）/ −2.9 ms（开 Graph，29.17 → 26.23，−10%）。
- 精度：#1、#11 已验证（#11 为 `verify_flash_next_qsa` 384 项全过，且 24 个 case 中 20 个与旧 kernel 逐位相同）；#2–#10 的逐位一致还没验证，这些数字只代表性能。
- #1、#2、#3 之后的 per-CU profile：`profiles/20261116_162253_monokernel_monoonly_cu_512-64_b1_csteps2`；#10 之后的在 `profiles/20261124_101804_monokernel_monoonly_cu_512-64_b1_csteps2`（softmax+attn 254.6 us/层）。#11 之后还没采（想看 stage 412 新耗时，11-24 开测时机器被别的 TP8 任务占满，服务端 OOM 退出）。

### PipeDepth 2 vs 3（11-24）

两次都是 #1–#16 的代码，只改 `PipeDepth`；Mono 开 Graph，batch 1，512→64，3 轮，阶段计时取 decode step 20–23（8 卡对齐后平均）。数据在 `bench_results/20261124_pipedepth/depth{2,3}/`，对比脚本 `compare.py`。两次服务端都是 `serving_shadow_passed`。

| | depth 2 | depth 3 |
|---|---:|---:|
| TPOT ms | **25.57** | 25.59 |
| decode tok/s | 39.12 | 39.08 |
| router+inject dots（stage 40），us/层 | 39.3 | 39.3 |
| gate+up gemv（42） | 39.2 | 39.3 |
| qkvz+ba gemv（310） | 40.3 | 40.3 |
| qkv+index gemv（405） | 40.1 | 40.0 |
| output gemv（313/413） | 15.0 | 15.0 |
| PLE key+value gemv（520） | 112.2 | 112.5 |
| lm head gemv（644） | 245.1 | 244.1 |
| VGPR：post / qsa / ple / tail / gdn | 155 / 115 / 117 / 99 / 175 | 198 / 152 / 151 / 147 / 214 |
| 每 SIMD wave 数：qsa / ple / tail | 2 | 1 |

结论：所有 gemv 阶段两种深度相差都在 ±0.1 us/次以内，3 级预取没有带来任何收益。这说明双缓冲之后这些阶段受限于每个 CU 上的并发访存，不是单个 wave 的 load 延迟。因此退回 `PipeDepth = 2`，省下寄存器。`entry` / `tp.reduce` 两项 depth 3 多约 280 us/步，来自某一步的跨卡偏差离群值（step 3），与 gemv 无关。

#12–#16 的 TPOT：开 Graph 26.23 → **25.57 ms**（−2.5%）。不开 Graph 的数还没测。

### 待做：gemv 阶段仍有空闲 CU（未实现）

现象：#4 之后 `qkvz+ba gemv` 仍有约 60% 的 CU 空闲；有负载的 CU 里有一个明显较短。

原因：
- 一个 tile 是 16 个输出（MMAC 16x16x16 的宽度），每个 tile 由一个 wave 走完整个 K = 2560。b1 时 qkvz 128 个 tile 加 ba 1 个，共 129 个任务，对 320 个 wave。
- 任务按 `wave = blockIdx.x * 4 + wave_in_block` 分配，先把前面的 block 排满：qkvz 落在 block 0–31（每个 block 4 个 wave），ba 单独落在 **block 32** 的 wave 0（b2 为 block 64）。block 32 那个较短的 CU 应该就是 ba，可以在 Perfetto 里看 `args.block` 确认。
- ba 每个 wave 的工作量和 qkvz 差不多（12 行对 16 行），却明显更短。这说明现在每个 tile 的耗时主要受同一 CU 上 4 个 wave 抢访存限制，而不是单个 wave 的速度。

可选做法，按建议顺序：

| 做法 | 内容 | 任务 / CU 占用（b1） | 精度 |
|---|---|---|---|
| 1. 换映射 | 改成 `wave = wave_in_block * Blocks + blockIdx.x`，先横向铺满 80 个 block。qkvz+ba 和 router gemv 都改 | qkvz+ba：80 个 CU 各 1–2 个 wave；router：32 个 CU 各 1 个 wave（原来 8 个 CU 各 4 个） | 逐位一致，改一行 |
| 2. 按行拆 tile | 一个 tile 分给两个 wave，各算 8 行，另外 8 行权重读 0（`matvec16_pipelined` 的 `valid` 加指针偏移）。MMAC 第 i 行只依赖权重第 i 行，累加顺序不变 | 257 个任务，约 80% 的 wave | 逐位一致；MMAC 条数翻倍，但这一段受访存限制 |
| 3. split-K | K 切 2 段写 FP32 部分和，在 conv state 阶段（z 部分在 recurrent 阶段）读取时求和，不用加 barrier | 258 个任务，配合做法 2 为 514 个 | **舍入会变**，不再和现在的 mono 逐位一致。qkvz 是连续值，不像 router 有离散跳变；native 用 hipBLAS，求和顺序本来就不同。要重跑 `verify_flash_next_gdn` 和对 native 的精度矩阵 |

拆成每 wave 4 行（516 个任务，1.6 轮）负载反而不均，不建议。做法 3 之前，先用 stage 310 的时间算一下带宽：qkvz+ba 权重每层每卡约 10.5 MB（2060 × 2560 × 2 B）。如果已经接近 gfx936 实测的 HBM 带宽，铺到更多 CU 也快不了多少。
