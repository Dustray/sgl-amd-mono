# DeepSeek V4.1 Flash INT4 性能对比

## 测试条件

- SGLang 0.5.18
- SGLang 原生基线和早期 monokernel 版本使用 TP8/DP8/EP8，上下文上限默认为 262,144 个 token
- BS1 路由到 DP rank 0。BS8 每轮并发 8 个请求，DP rank 0–7 各处理 1 个请求
- DSpark 的 block size 为 5。主表所有开启 MTP 的测试均设置 `SGLANG_SIMULATE_ACC_LEN=4`，固定接受率为 60%，每轮接受 3 个草稿 token，另输出 1 个目标 token
- 各组串行运行，rank 0 使用相同的输入 token。关闭前缀缓存，默认每档预热 2 轮、计时 3 轮，输出 64 个 token
- 表中为整机 decode 总吞吐量（token/s），取计时轮次的算术均值。BS8 每轮扣除各请求的首个 token 后，共计 504 个 token，除以该轮最早首 token 到最晚末 token 的时间差
- 12 月 26～27 日版各测项均从 `/dev/shm/monokernel-dsv41-flash-ep8` 加载 EP8 分卡权重。路由 TP8 在首次 prefill 后、首次 decode 前重排专家权重，每个新进程执行一次
- 常规输入为 128、512、4,096、51,200、65,536、131,072 个 token。12 月 26～27 日版 monokernel 输入 128 和 4,096 的上下文上限分别为 4,096 和 8,192，其他输入沿用 262,144。另测 4,096→256
- 12 月 26～27 日版 monokernel 主表每个进程独立启动，不预热，计时 1 轮。路由专家 TP8 以及 12 月 26 日版的 EP8 对照均关闭 Peer K1、QKV TP8、Engram WKV TP8、独立 Shared Expert TP8 开关和 Greedy Head。Router 优化版及后续路由 TP8 内置共享专家切分。Router 版的 MTP + Graph 及 12 月 27 日版的所有 MTP 测项均取两次独立启动的均值。12 月 27 日版关闭 MTP 时，Graph 开、关各测一次
- 12 月 29 日版使用当前路由专家 TP8、Peer K1、QKV TP8、Engram WKV TP8、共享专家切分和 Greedy Head。沿用 12 月 27 日版的输入、上下文上限和计时轮数，每次独立启动，零预热。131,072 档设置 `NCCL_BUFFSIZE=524288`。相对原生增幅沿用主表的同长度 BS1 基线，备注对比 MTP 开启时 Graph 开与关的吞吐。原始结果见[本轮测试目录](bench_results/deepseek_v41_tp8_matrix_20261229_083610/)。

- 12 月 29 日原生 TP8 prefill 版使用 MoE TP8、EP1、Attention DP8，目标模型和 DSpark 从 `/dev/shm/monokernel-dsv41-flash-tp8` 加载。原生 prefill 用 Triton，分块大小为 256。单请求 decode 使用 K1、K2 和 Greedy Head，MTP 开启时也使用 TP8 草稿 FFN。按上轮的长度、上下文上限、MTP 接受率、Graph 开关和计时轮数复测。相同上下文上限的请求共用服务进程，零显式预热，关闭前缀缓存。262,144 上下文组设置 `NCCL_BUFFSIZE=524288`。[原始结果](bench_results/deepseek_v41_native_tp8_matrix_20261229_204445/)

- 12 月 30 日恢复 EP8 DeepEP prefill 和路由专家 TP8 decode。每次独立启动、零预热，沿用 12 月 29 日 EP8 prefill 版的输入、上下文上限及 MTP 接受率。主表启用 Greedy Head，HIP 扩展在模型初始化时加载。Greedy Head 开关对照使用同配置，在两个重复轮次间交换测试顺序。[原始结果](bench_results/deepseek_v41_ep8_prefill_tp8_decode_20261230_001210/)

- 12 月 30 日 TP8 直读版从 `/dev/shm/monokernel-dsv41-flash-tp8` 加载，主模型 Prefill 和 Decode 共用路由专家 TP8 权重。启用 Peer K1、QKV TP8、Engram WKV TP8、共享专家切分和 Greedy Head，MTP 开时启用八卡 K3。每次独立启动、零预热，MTP 开时每项取两次均值，关时每项测一次。沿用上版各档上下文上限，Prefill 分块为 2,048，静态显存比例为 0.90。仅 131,072 档设置 `NCCL_BUFFSIZE=524288`。[原始结果](bench_results/deepseek_v41_direct_tp8_k3_matrix_20261230_2052/)

## 实测 SGLang 原生数据

原生推理开启 MTP 和 decode Graph，仅在加载权重时使用按 rank 切分的缓存。

| 输入 | 输出 | 当前实测 BS1 | 当前实测 BS8 |
| ---: | ---: | ---: | ---: |
| 128 | 64 | 137.22 | 895.98 |
| 512 | 64 | 134.60 | 916.37 |
| 4,096 | 64 | 134.31 | 926.50 |
| 51,200 | 64 | 132.24 | 878.57 |
| 65,536 | 64 | 132.43 | 876.43 |
| 131,072 | 64 | 130.59 | 843.81 |

## monokernel 优化性能主表

相对原生增幅按相同输入、输出长度计算。输出 64 个 token 沿用[12 月 17 日原生 BS1 基线](bench_results/deepseek_v41_bs1_acc60_20261217_1109/native/results.json)，4,096→256 采用[12 月 26 日原生 BS1 补测](bench_results/deepseek_v41_routed_tp8_matrix_20261226/native_acc4_graph_4096x256/results.json)。12 月 26 日版备注对比 MTP 开、Graph 关时的路由 TP8 和同配置 EP8。12 月 27 日版主表只列路由 TP8，备注为固定 60% 接受率下开启 Graph 相对关闭 Graph 的吞吐变化。

| 日期 | 输入 | 输出 | MTP 关 / Graph 关 | MTP 关 / Graph 开 | MTP 开 / Graph 关 | MTP 开 / Graph 开 | 相对原生 BS1 Graph 关 | 相对原生 BS1 Graph 开 | 优化点简介 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2026-12-17 | 128 | 64 | — | — | 144.00 | 166.78 | +4.94% | +21.54% | K1 + full K2 | |
| 2026-12-17 | 512 | 64 | — | — | 140.35 | 157.06 | +4.28% | +16.69% | K1 + full K2 | |
| 2026-12-17 | 4,096 | 64 | — | — | 134.61 | 154.05 | +0.22% | +14.70% | K1 + full K2 | |
| 2026-12-17 | 51,200 | 64 | — | — | 134.97 | 151.92 | +2.06% | +14.88% | K1 + full K2 | |
| 2026-12-17 | 65,536 | 64 | — | — | 122.88 | 151.10 | −7.21% | +14.10% | K1 + full K2 | Graph 关时中位数为 131.39 |
| 2026-12-17 | 131,072 | 64 | — | — | 130.75 | 148.85 | +0.12% | +13.99% | K1 + full K2 | |
| 2026-12-19 | 128 | 64 | 57.92 | 66.60 | 154.62 | 179.61 | +12.68% | +30.89% | DSpark 采样、专家投影、Sparse MLA | 每项 3 轮 |
| 2026-12-19 | 512 | 64 | 59.89 | 65.14 | 148.12 | 168.46 | +10.05% | +25.16% | DSpark 采样、专家投影、Sparse MLA | 每项 3 轮 |
| 2026-12-19 | 4,096 | 64 | 59.32 | 63.83 | 149.21 | 165.07 | +11.09% | +22.91% | DSpark 采样、专家投影、Sparse MLA | 每项 3 轮 |
| 2026-12-19 | 51,200 | 64 | 57.92 | 62.83 | 147.37 | 162.38 | +11.44% | +22.79% | DSpark 采样、专家投影、Sparse MLA | 每项 3 轮 |
| 2026-12-19 | 65,536 | 64 | 57.80 | 62.52 | 146.48 | 161.56 | +10.61% | +22.00% | DSpark 采样、专家投影、Sparse MLA | 每项 3 轮 |
| 2026-12-19 | 131,072 | 64 | 56.52 | 62.67 | 145.36 | 159.00 | +11.32% | +21.76% | DSpark 采样、专家投影、Sparse MLA | 每项 3 轮 |
| 2026-12-23 | 128 | 64 | 72.43 | 74.09 | 188.61 | 188.47 | +37.46% | +37.35% | Peer K1、Shared Expert TP8、Greedy Head | MTP + Graph 较 22 日原值 +5.56% |
| 2026-12-23 | 512 | 64 | 71.20 | 72.78 | 180.94 | 180.84 | +34.43% | +34.36% | Peer K1、Shared Expert TP8、Greedy Head | MTP + Graph 较 22 日原值 +8.18% |
| 2026-12-23 | 4,096 | 64 | 69.30 | 70.89 | 175.31 | 174.72 | +30.53% | +30.09% | Peer K1、Shared Expert TP8、Greedy Head | MTP + Graph 较 22 日原值 +6.63% |
| 2026-12-23 | 51,200 | 64 | 68.24 | 69.79 | 165.86 | 170.27 | +25.42% | +28.75% | Peer K1、Shared Expert TP8、Greedy Head | MTP + Graph 较 22 日原值 +5.63% |
| 2026-12-23 | 65,536 | 64 | 68.20 | 69.65 | 166.36 | 169.05 | +25.62% | +27.65% | Peer K1、Shared Expert TP8、Greedy Head | MTP + Graph 较 22 日原值 +5.64% |
| 2026-12-23 | 131,072 | 64 | 68.13 | 69.62 | 163.53 | 165.65 | +25.23% | +26.85% | Peer K1、Shared Expert TP8、Greedy Head | MTP + Graph 较 22 日原值 +5.00% |
| 2026-12-26 | 128 | 64 | 61.05 | 67.76 | 158.33 | 172.93 | +15.39% | +26.02% | 路由专家 TP8、K2 量化与合并 | 较 EP8（139.78）+13.27% |
| 2026-12-26 | 512 | 64 | 60.66 | 63.83 | 142.77 | 162.51 | +6.07% | +20.74% | 路由专家 TP8、K2 量化与合并 | 较 EP8（131.53）+8.54% |
| 2026-12-26 | 4,096 | 64 | 64.07 | 65.47 | 153.32 | 168.56 | +14.16% | +25.50% | 路由专家 TP8、K2 量化与合并 | 较 EP8（147.44）+3.99% |
| 2026-12-26 | 51,200 | 64 | 63.83 | 64.94 | 145.59 | 165.44 | +10.09% | +25.10% | 路由专家 TP8、K2 量化与合并 | 较 EP8（138.18）+5.37% |
| 2026-12-26 | 65,536 | 64 | 63.38 | 64.89 | 150.16 | 164.74 | +13.39% | +24.40% | 路由专家 TP8、K2 量化与合并 | 较 EP8（142.55）+5.34% |
| 2026-12-26 | 131,072 | 64 | 64.47 | 64.38 | 150.44 | 162.60 | +15.20% | +24.52% | 路由专家 TP8、K2 量化与合并 | 较 EP8（141.31）+6.46% |
| 2026-12-26 | 4,096 | 256 | 66.63 | 66.24 | 154.09 | 165.23 | +15.00% | +23.32% | 路由专家 TP8、K2 量化与合并 | 较 EP8（149.97）+2.74%，原生基线为 26 日补测 |
| 2026-12-26 | 4,096 | 256 | 65.85 | 67.77 | 160.87 | 167.74 | +20.07% | +25.19% | 路由专家 TP8、K2 Router 与共享专家并行 | 较 EP8（151.79）+5.99% |
| 2026-12-27 | 128 | 64 | 74.46 | 75.61 | 197.34 | 204.62 | +43.81% | +49.12% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +3.69% |
| 2026-12-27 | 512 | 64 | 71.34 | 72.13 | 178.73 | 196.81 | +32.79% | +46.23% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +10.12% |
| 2026-12-27 | 4,096 | 64 | 70.95 | 72.24 | 195.03 | 206.32 | +45.21% | +53.61% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +5.79% |
| 2026-12-27 | 51,200 | 64 | 69.16 | 70.68 | 193.55 | 200.76 | +46.36% | +51.81% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +3.72% |
| 2026-12-27 | 65,536 | 64 | 69.40 | 69.57 | 190.46 | 198.67 | +43.82% | +50.03% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +4.31% |
| 2026-12-27 | 131,072 | 64 | 68.92 | 70.19 | 191.84 | 194.60 | +46.90% | +49.02% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +1.44% |
| 2026-12-27 | 4,096 | 256 | 71.64 | 73.06 | 200.47 | 203.08 | +49.62% | +51.57% | 路由专家 TP8、K2 mHC、Sparse MLA 与本地 Top-k | MTP 开时 Graph +1.30% |
| 2026-12-29 | 128 | 64 | 54.47 | 85.07 | 151.88 | 205.90 | +10.68% | +50.05% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +35.57% |
| 2026-12-29 | 512 | 64 | 60.99 | 80.99 | 118.18 | 207.70 | -12.20% | +54.31% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +75.75% |
| 2026-12-29 | 4,096 | 64 | 53.77 | 81.59 | 110.35 | 219.77 | -17.84% | +63.63% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +99.17% |
| 2026-12-29 | 51,200 | 64 | 59.40 | 77.57 | 124.69 | 214.80 | -5.71% | +62.43% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +72.27% |
| 2026-12-29 | 65,536 | 64 | 67.28 | 77.98 | 111.93 | 213.40 | -15.48% | +61.14% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +90.66% |
| 2026-12-29 | 131,072 | 64 | 55.54 | 79.06 | 117.76 | 209.36 | -9.82% | +60.32% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +77.78% |
| 2026-12-29 | 4,096 | 256 | 69.34 | 82.70 | 196.12 | 217.21 | +46.37% | +62.12% | TP8、Peer K1、索引与 KV 更新 | MTP 开时 Graph +10.75% |
| 2026-12-30 | 128 | 64 | 80.08 | 84.63 | 181.54 | 217.02 | +32.30% | +58.16% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +19.55% |
| 2026-12-30 | 512 | 64 | 65.79 | 80.50 | 191.29 | 209.21 | +42.12% | +55.43% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +9.37% |
| 2026-12-30 | 4,096 | 64 | 70.82 | 78.85 | 192.64 | 220.05 | +43.43% | +63.84% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +14.23% |
| 2026-12-30 | 51,200 | 64 | 74.16 | 76.31 | 204.52 | 216.12 | +54.66% | +63.43% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +5.67% |
| 2026-12-30 | 65,536 | 64 | 75.42 | 78.81 | 192.68 | 212.90 | +45.49% | +60.77% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +10.50% |
| 2026-12-30 | 131,072 | 64 | 76.15 | 77.85 | 198.12 | 209.09 | +51.71% | +60.11% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +5.54% |
| 2026-12-30 | 4,096 | 256 | 70.99 | 81.85 | 205.72 | 216.67 | +53.54% | +61.71% | EP8 prefill、TP8 decode、Greedy Head 提前加载 | MTP 开时 Graph +5.32% |
| 2026-12-30 | 128 | 64 | 73.00 | 84.57 | 222.43 | 238.98 | +62.10% | +74.16% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +7.44%，双开于 12 月 31 日复测 |
| 2026-12-30 | 512 | 64 | 78.08 | 81.22 | 181.80 | 227.18 | +35.07% | +68.79% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +24.96%，双开于 12 月 31 日复测 |
| 2026-12-30 | 4,096 | 64 | 75.29 | 82.28 | 187.14 | 245.50 | +39.34% | +82.79% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +31.18% |
| 2026-12-30 | 51,200 | 64 | 69.79 | 80.56 | 227.73 | 238.87 | +72.21% | +80.63% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +4.89% |
| 2026-12-30 | 65,536 | 64 | 67.47 | 80.27 | 208.97 | 236.08 | +57.80% | +78.27% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +12.97% |
| 2026-12-30 | 131,072 | 64 | 72.79 | 79.32 | 215.38 | 228.42 | +64.93% | +74.92% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +6.05% |
| 2026-12-30 | 4,096 | 256 | 80.15 | 83.62 | 235.27 | 243.03 | +75.60% | +81.38% | TP8 权重直读、Prefill 和 Decode 共用 TP8、八卡 K3 | MTP 开时 Graph +3.30% |

## 测试历史说明

### 2026-12-31 BS8 多源 Decode 优化

DeepSeek V4.1 Flash INT4，TP8、Attention DP8、EP8，每个 DP rank 一条请求。使用 TP8 直读缓存、Monokernel Graph、Greedy Head 和 K3。DSpark 每轮提议 5 个 token，固定接受 3 个（60%），连同目标 token 每条请求每步输出 4 个。上下文上限 262,144，关闭前缀缓存和 profile。

| 每路输入 → 输出 | 版本 | 八卡 Decode 三轮（token/s） | 均值（token/s） | 稳态每步（ms） |
| ---: | --- | ---: | ---: | ---: |
| 131,072 → 1,024 | [优化前](bench_results/deepseek_v41_multi_bs8_131072x1024_20261231/benchmark/results.json) | 785.62、786.78、785.99 | 786.13 | 38.30 |
| 131,072 → 1,024 | [优化后](bench_results/deepseek_v41_bs8_opt_20261231/final/benchmark/results.json) | 1040.05、1039.48、1039.75 | **1039.76** | **28.40** |
| 4,096 → 1,024 | [优化后](bench_results/deepseek_v41_bs8_opt_20261231/final/short_control/results.json) | 1113.47、1164.83、1165.45 | **1147.92** | **27.40** |

各组预热 2 轮，每路预热输出 64 个 token。128K 输入的八卡 Decode 提升 **32.26%**，每卡三轮共回放 771 次多源 Graph，24,576 个输出 ID 与优化前逐一一致。八路首 token 到达时间相差约 0.60 s。按每路第 2 至第 1,022 个 token 间的 255 个完整步计，稳态吞吐从 835.58 提至 1126.72 token/s。计入完整 Prefill 后，每轮平均耗时从 202.46 s 降至 198.64 s。

满载 Verify 时，K1 用 WQ_B 分片批量投影 48 行输入。K2 将逆 RoPE 结果发给对应的 WO_A 分片，重叠共享专家和路由交换，并分批预取 W4A8 权重。K3 汇集草稿隐状态和起始 token，分片计算词表，每步 Markov 采样只交换候选分数和 ID。[第 10、11 步逐 CU 采集](profiles/deepseek_v41_bs8_opt_131072x1024_decode10_11_20261231/deepseek_v41_serving_per_cu.pftrace)中，K1、K2、K3 的每步累计耗时分别从 7.10、24.30、5.32 ms 降至 6.12、19.20、2.99 ms。

[短输入回归](bench_results/deepseek_v41_bs8_opt_20261231/)中，自然接受率下四轮 BS8 的 2,048 个输出 ID 和 Verify 次数均与逐卡 BS1 一致。关 Graph 后，固定接受率下 512 个 ID 与优化前一致。关 MTP 后，同步入队和逐步降至 BS1 共 656 个 ID 与逐卡 BS1 一致。错峰入队仍会触发原生 Prefill 与 Decode 混跑，DP0 从第 4 个 token 起与单跑结果不同，两组错峰结果均与对应旧测一致。

### 2026-12-31 多源 TP8 Decode

每张卡最多持有一条请求。BS2～8 时各卡在本地计算 Attention、维护 KV，K2 用同一套 TP8 权重处理所有请求的路由专家，空闲卡也参与计算。贪心模式下，八卡分片计算目标词表，K3 在各请求所在卡完成草稿 Attention 和采样，草稿路由专家仍为 EP8。降至 BS1 时复用单请求路径。

| 输入 | 输出 | 并发 | MTP 接受率 | Mono Graph | 三轮整机 Decode（token/s） | 均值（token/s） |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 4,096 | 64 | 8 | 固定 60% | 开 | 531.46、820.45、821.52 | **724.48** |

[八卡实测](bench_results/deepseek_v41_multi_transition_20261231/benchmark/results.json)使用 TP8 直读缓存，上下文上限 8,192，关闭前缀缓存和 profile，预热 2 轮。首轮各请求的首 token 相差 336.26 ms，后两轮相差不到 4 ms，均按最早首 token 到最晚末 token 计时。三轮共 408 次多源目标层 Graph 回放、408 次 K3 调用、384 次草稿复用。1,536 个输出 token 均与[同输入逐卡 BS1](bench_results/deepseek_v41_multi_target_20261231/single.json)一致。

[自然接受率测试](bench_results/deepseek_v41_multi_natural_20261231/)中，8 条贪心请求各生成 64 个 token，逐卡核对 BS1 输出及 Verify 次数均一致。混合非贪心请求时，目标层仍走多源 Graph，整组保留原生采样，停用贪心 K3。

[关闭 MTP](bench_results/deepseek_v41_multi_ordinary_20261231/)后，同步进入 Decode 的 BS8 测试及逐步降至 BS1 的测试共 400 个 token，与各卡单独生成一致。若一条请求先进入 Decode，而其他卡仍在 Prefill，混合步骤沿用原生路径，输出可能与独立 BS1 不同。第二张卡仅做 Prefill、多源 K2 调用为零时仍能复现该差异。

### 2026-12-31 TP8 路由专家、单行 WO_A 与主机调度

K2 路由专家在 wave 内共享路由 ID 和 Down 的输入缩放系数。Gate/Up 分两批预读权重和输入，每批 5 组。各轮结果先保存在不同线程的寄存器中，最后一起写入供八卡读取的非缓存显存。Down 一次预读 9 组数据。

关闭 MTP 时，WO_A 每个 wave 计算的列数由 4 增至 16。每卡 64 个 CU 各处理一块输出，分批读取 16 组操作数，保持原有累加顺序。主机在加载时准备好各层固定参数，每次前向只取一次 SWA 写入位置，按压缩比复用页表视图。各层仍读各自的 KV 缓冲区。没有新增权重副本、跨卡通信或显存缓冲区。

下表沿用[主表原始测试](bench_results/deepseek_v41_direct_tp8_k3_matrix_20261230_2052/) 4,096→256 的输入和服务配置，BS1、TP8、DP0、零预热，关闭 profile，取独立进程的首个请求。MTP 开时固定 60% 接受率，取两次均值，关时取一次。六次首请求的输出 ID 和接受数均与对应旧样本一致。

| MTP | Graph | 优化前（token/s） | [优化后](bench_results/deepseek_v41_verify_opt_20261231/)（token/s） | 变化 |
| --- | --- | ---: | ---: | ---: |
| 关 | 关 | 80.15 | 91.62 | +14.31% |
| 关 | 开 | 83.62 | 95.96 | +14.76% |
| 开 | 关 | 235.27 | 247.96 | +5.39% |
| 开 | 开 | 243.03 | 252.89 | +4.06% |

双关时，只改 GPU 的首轮为 [76.38](bench_results/deepseek_v41_verify_opt_20261231/woa64_off_eager/) token/s。对比[主机优化前](profiles/deepseek_v41_tp8_woa_single_eager_decode10_11_4096x64_20261231/)和[优化后](profiles/deepseek_v41_tp8_k2_host_eager_checked_decode10_11_4096x64_20261231/)的双关 HIP 轨迹，4,096→64，第 13～63 步，卡 0 提交 40 层的中位耗时为 8.74→5.75 ms。最后一个 K2 结束到下一步 K1 开始的间隔中位数为 3.82→0.94 ms，优化后 P90 仍有 3.45 ms。

每个版本在同一进程连续测 3 轮 4,096→256，[原版](bench_results/deepseek_v41_verify_opt_20261231/baseline_off_eager/)、[只改 GPU](bench_results/deepseek_v41_verify_opt_20261231/woa64_repeat_off/) 和 [加上主机优化](bench_results/deepseek_v41_verify_opt_20261231/checked_off/) 依次为 77.79、76.93、92.21 token/s。关闭 MTP、开启 Graph 时，[三轮均值](bench_results/deepseek_v41_verify_opt_20261231/checked_no_mtp/)从 83.87 提升到 96.42 token/s。

[双开原版](bench_results/deepseek_v41_verify_opt_20261231/baseline/)和[优化版](bench_results/deepseek_v41_verify_opt_20261231/checked_mtp/)各连续运行 4 轮 4,096→256，再运行 4 轮 4,096→1,024。解码均值分别为 242.28→251.87（+3.96%）和 242.12→251.60（+3.92%）token/s。长输出每轮 Verify 用时 16.51→15.88 ms。5,120 个输出 ID 逐个匹配，接受数和图回放计数也相同。

[75K 项目代码采样](bench_results/deepseek_v41_verify_opt_20261231/checked_agent/)沿用[前一版](bench_results/deepseek_v41_agent_75k_20261231/tp8/)请求顺序。按默认配置运行 `launch_api.sh`，指定 DP2，温度 0.7，输出 1,024 token，真实接受率，无前缀命中。三轮采样前后各经历 986 次 Verify，每次 18.55→17.95 ms，合计解码吞吐 167.75→173.38 token/s（+3.36%）。平均解码时间 6.10→5.90 秒，首 token 等待 23.43→23.38 秒，整次请求 29.53→29.28 秒（−0.86%）。含贪心和短输入对照共 4,352 个输出 ID 全部匹配。

[双开逐 CU 轨迹](profiles/deepseek_v41_tp8_k2_host_checked_decode10_11_4096x64_20261231/deepseek_v41_serving_per_cu.pftrace)对比[优化前](profiles/deepseek_v41_direct_tp8_k3_decode10_11_4096x64_20261231/deepseek_v41_serving_per_cu.pftrace)，4,096→64，第 10、11 步，八卡共 640 条 CU 轨道。卡 0 跨 40 层的阶段耗时中位数，路由 Gate/Up 为 73.76→47.36 µs，Down 为 29.52→24.00 µs，Gate/Up 开始至 FFN 输出结束为 131.20→100.96 µs。

4,096 输入的六个压测进程共完成 17 个请求，均返回 HTTP 200。7,424 个输出 ID、接受数和调用计数与对照一致，未比对整词表 logits。测试脚本发出 SIGTERM 后，六个服务均以状态码 1 退出。

### 2026-12-31 Agent 长上下文采样和前缀复用

单请求、TP8、DSpark 5、Mono Graph 开启，关闭 profile，种子 42，使用真实接受率。用项目代码构造 75,000 token 输入，指定 DP2，温度 0.7，输出 1,024 token。每个版本独立启动，零预热，三次采样之间分别插入一次贪心和一次短输入请求。关闭前缀缓存，按三次输出的首末 token 时间合并计算吞吐，按 `spec_verify_ct` 计算每轮耗时。主表使用固定 60% 接受率。

| 配置 | 解码吞吐（token/s） | 每轮耗时（ms） | 平均接受长度 |
| --- | ---: | ---: | ---: |
| [优化前](bench_results/deepseek_v41_agent_75k_20261231/before/) | 152.31 | 20.44 | 3.12 |
| [三层 Draft 八卡分摊](bench_results/deepseek_v41_agent_75k_20261231/draft/) | 152.99 | 20.35 | 3.12 |
| [再分摊 Draft 和 Verify 词表投影](bench_results/deepseek_v41_agent_75k_20261231/tp8/) | 167.75 | 18.55 | 3.12 |

随机采样时，三层 Draft 复用 K3 的 TP8 计算，两个词表投影各卡计算 1/8 行，源卡收齐完整 logits 后执行原生采样、拒绝判断与 KV 提交。三轮解码吞吐提升 10.14%，989 次目标图回放均命中两个分片投影。另测 4,096→256 采样为 116.80→128.91 token/s，75,000→1,024 贪心为 342.40→341.92 token/s。五个请求共 4,352 个输出 ID 及各请求的接受统计均一致。75K 三轮请求端到端均值从 29.98 秒降至 29.53 秒，完整预填充仍占约 23 秒。

`bash launch_api.sh` 默认使用上述采样优化。多轮 Agent 可用 `bash launch_api.sh --enable-radix-cache` 开启前缀缓存和 `total_requests` 路由。Mono 只复用完整的输入预填充分块。默认每卡每块 1,024 token，排除末尾不足一块的输入和已生成的 KV，避免改变分块边界时出现贪心结果差异。

[流式聊天实测](bench_results/deepseek_v41_agent_75k_20261231/agent/)使用 `/v1/chat/completions`，携带工具定义，不指定 DP，输出 256 token。首轮 75,353 token，首段内容等待 25.57 秒。第二轮温度 0.7，75,629 token 中命中 74,752 个，仅处理 877 个新 token，首段等待 0.55 秒，端到端 2.16 秒。清空 KV 后重发同一请求，分别为 23.22 秒和 24.58 秒。省略温度的重复请求命中同一前缀，首段等待 0.52 秒。

`total_requests` 按负载分配请求，不保证会话固定在同一 DP。未指定 DP 的八轮短对话有六次命中。连续、隔轮和自动路由共 20 个贪心请求与对应冷跑的 1,280 个 token ID 一致，其中连续八轮另核对了 512 个 token 的 logprob，全部一致。温度 0.7 的独立缓存测试中，冷跑与复用前缀的首个位置前 10 个候选及 logprob 一致，实际抽样结果有差异。

### 2026-12-31 TP8 直读版主表复测

12 月 31 日按主表口径另测 MTP、Graph 双开短输入，每轮独立启动，零预热，固定 60% 接受率。128→64 两轮为 240.80、237.15 token/s，均值 **238.98**，首段间隔为 9.45、9.83 ms。512→64 两轮为 228.48、225.87 token/s，均值 **227.18**，首段间隔为 36.53、39.92 ms。四轮输出 ID 均与首次测试对应样本一致。主表双开列采用本次复测均值。[复测原始结果](bench_results/deepseek_v41_tp8_acc4_graph_retest_20261231_0855/)

主表按开测日期 12 月 30 日标记。12 月 31 日补测 MTP 关、Graph 开的 4,096→256 和双关七档。42 次请求均返回 HTTP 200，3,840 个输出 token ID 与上一版对应样本一致。校验范围为输出 ID 和接受数。服务收到 SIGTERM 后，8 次退出码为 0，33 次为 1，1 次为 −9。最后一种情况发生在 MTP 关、Graph 开的 131,072→64，结果已在清理前写出。[逐轮吞吐](bench_results/deepseek_v41_direct_tp8_k3_matrix_20261230_2052/main_table.json)

首次测试中，MTP 和 Graph 双开时，512 至 131,072 各档较上一版提升 9.25%～12.16%。128→64 两次分别为 177.24 和 238.52 token/s，首 token 至下一批输出间隔分别为 82.67 和 9.08 ms。首次测试均值为 207.88 token/s，较上一版下降 4.21%。512→64 首次测试均值为 228.77 token/s。

### 2026-12-30 DeepSeek Mono TP8 启动默认值

`bash launch_api.sh` 默认开启 Engram WKV TP8、Greedy Head 和 K3，保留真实接受率和 262,144 上下文上限。可分别将 `SGLANG_AMD_DSV41_ENGRAM_WKV_TP8`、`SGLANG_AMD_DSV41_GREEDY_HEAD`、`SGLANG_AMD_DSV41_K3` 设为 `0` 关闭。关闭 MTP 或 Greedy Head 会同时关闭 K3。用 `bash launch_api.sh --dry-run` 查看生效配置。

八卡 TP8，BS1、DP0、贪心采样、MTP 和 Graph 开启，关闭 profile。新旧脚本各启动一次服务，每种长度预热一次、计时三次。下表为 Decode 吞吐均值，六组配对请求的 960 个输出 token ID 和接受数全部一致，未比较 logits。

| 输入→输出 | 真实接受率 | [改动前](bench_results/deepseek_v41_launch_defaults_before_20261230/results.json)（token/s） | [改动后](bench_results/deepseek_v41_launch_defaults_after_20261230/results.json)（token/s） | 提升 | 平均 TTFT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096→64 | 46/85（54.12%） | 190.29 | 221.46 | +16.38% | 1,166.51 → 1,172.63 |
| 4,096→256 | 206/245（84.08%） | 267.45 | 312.76 | +16.94% | 1,167.01 → 1,170.71 |

### 2026-12-30 主模型直接加载 TP8 缓存

`bash launch_api.sh` 默认从 `/dev/shm/monokernel-dsv41-flash-tp8` 加载主模型。每卡直接读取 40 层路由专家的 K2 权重和量化尺度，Prefill 和 Decode 共用同一份显存，启动时省去 EP8 转 TP8 的跨卡重排。DSpark 仍使用 EP8。缓存共 408 个文件，460.73 GiB，原 EP8 缓存目录已删除。

八卡禁用旧重排函数后成功启动。与原版重排后的显存对比，1,920 个张量的形状、类型和 SHA-256 全部一致。原来的权重交换还会初始化 TP 设备通信组。直接加载后，启动时保留一次设备组同步，切换请求和阶段时均不增加同步。单独用设备事件测得，40 层 Verify Graph 耗时中位数从约 17.0 ms 回到 14.2 ms。

BS1，4,096→256，开启 MTP、Graph、Greedy Head 和 K3，固定接受率 60%，零预热，同一进程连续两轮。各版本输出 ID 及各类内核启动和 Graph 回放次数一致，未比较 logits。

| 主模型加载方式 | 首轮 Decode（token/s） | 第二轮 Decode（token/s） | 均值（token/s） |
| --- | ---: | ---: | ---: |
| [EP8 加载后重排](bench_results/deepseek_v41_resident_tp8_fixed_20261230/results.json) | 243.22 | 242.07 | 242.65 |
| [TP8 直读，未提前同步](bench_results/deepseek_v41_direct_tp8_fixed_4096x256_20261230/results.json) | 205.18 | 203.61 | 204.40 |
| [TP8 直读，启动同步一次](bench_results/deepseek_v41_direct_tp8_sync_fixed_4096x256_20261230/results.json) | 241.21 | 231.54 | 236.37 |

最终两轮输出间隔中位数分别为 16.59 和 16.57 ms，第二轮最长间隔为 29.65 ms。两轮平均吞吐比原版低 2.59%。本次加载期间因主机可用内存下降短暂停过测试进程，不比较该轮启动耗时。

调整启动默认值前，API 使用真实接受率，开启 MTP 和 Graph，关闭 Engram WKV TP8、Greedy Head 和 K3。4,096→64，[首次启动两轮](bench_results/deepseek_v41_direct_tp8_api_20261230/results.json)均值 169.12 token/s，[再次启动五轮](bench_results/deepseek_v41_direct_tp8_api_repeat_20261230/results.json)均值 180.57 token/s。七轮均值 177.30 token/s，每轮接受 46/85，输出 ID 均与[原版首轮](bench_results/deepseek_v41_resident_tp8_api_20261230/results.json)一致。原版首轮为 197.80 token/s。两次启动之间检测到 6 号卡短时繁忙，尚未确认波动原因。上述三个正式服务的九个请求均返回 HTTP 200，服务收到 SIGTERM 后在清理阶段以退出码 1 结束。

### 2026-12-30 Prefill 和 Decode 共用一份路由专家 TP8 权重

沿用 EP8 分卡缓存。服务初始化时按层把目标模型的路由专家重排为 TP8，随即释放该层的 EP8 权重。每卡路由权重和量化参数由 31.87 GiB 降至 31.68 GiB。请求期间只交换输入、激活和结果，切换阶段或请求来源时不搬运权重。DSpark 保持 EP8。

Prefill 和多路并发继续使用 SGLang 的 DP Attention、Router 和共享专家。新算子分块处理路由专家，每卡计算 288 个 Gate/Up 通道和 640 个 Down 输出通道。单请求 Decode 沿用 K1、K2 和可选的 K3。默认 `bash launch_api.sh` 在同一进程完成 [27 个请求](bench_results/deepseek_v41_resident_tp8_api_20261230/)，含两卡、五卡、八卡并发和不同长度输入。并发前后的 4,096→64 输出 ID 全部一致。

下表比较服务就绪后的首个请求。BS1、4,096→256、seed 42、MTP、Graph、Greedy Head、K3，关闭 profile，零预热。旧版在首个请求中重排权重，新版在服务启动时完成。TTFT 包含这一时点变化，无法单独衡量 Prefill 算子耗时。

| 接受方式 | 旧版 TTFT（秒） | 新版 TTFT（秒） | 旧版 Decode（token/s） | 新版 Decode（token/s） |
| --- | ---: | ---: | ---: | ---: |
| 固定 60%，192/320 | 11.98、11.73 | 4.54 | [242.64](bench_results/deepseek_v41_k3_peer_tp8_4096x256_20261230/results.json)、[242.42](bench_results/deepseek_v41_k3_peer_tp8b_4096x256_20261230/results.json) | [243.22](bench_results/deepseek_v41_resident_tp8_fixed_20261230/results.json) |
| 真实接受，206/255 | 11.92 | 4.49 | [302.04](bench_results/deepseek_v41_k3_peer_natural_4096x256_20261230/results.json) | [305.35](bench_results/deepseek_v41_resident_tp8_natural_20261230/results.json) |

固定接受率下，新版同进程第二次请求 TTFT 为 2.65 秒，Decode 为 242.07 token/s。两种接受方式分别与旧版核对，输出 ID 均为 256/256 一致，K1、K2、K3 启动和 Graph 回放次数相同。未比较 logits。

按 12 月 30 日主表配置另测 [131,072→64](bench_results/deepseek_v41_resident_tp8_131072x64_20261230/results.json)，开启 MTP、Graph 和 Greedy Head，关闭 K3，固定接受 48/80。旧版两次均值为 119.81 秒、209.09 token/s，新版一次为 85.30 秒、212.58 token/s，TTFT 下降 28.81%。输出 ID 与两次旧版均为 64/64 一致。

关闭 MTP 和 Graph、开启 Greedy Head，128→64 的独立进程首请求在 [3e60782](bench_results/deepseek_v41_eager_3e60782_128x64_20261230/results.json) 为 75.89 token/s，[新版](bench_results/deepseek_v41_resident_tp8_eager_128x64_20261230/results.json) 为 70.39，第二次为 76.54。固定新版 Prefill 和同一份权重，在[同一进程交替运行两版 K1、K2](bench_results/deepseek_v41_resident_tp8_eager_ab_128x64_20261230/results.json)，各预热一次，再按新、旧、旧、新的顺序测四组。旧版均值 77.38，新版 77.00 token/s，四组中两快两慢，18 次输出均与旧版一致。独立进程的首轮差异尚未归因。

以上七次服务共完成 69 个请求。收到 SIGTERM 后，服务均在清理阶段以退出码 1 结束。

### 2026-12-30 两轮 Verify 之间的 K3

K3 适用于 BS1、静态五步 DSpark、贪心采样，依赖 Greedy Head。下列测试通过环境变量显式开启 K3。每卡每轮启动一次，融合接受判断、Engram 历史和 KV 提交、三层 Draft、八卡词表投影及 Markov 采样。五个草稿位置使用私有 SWA 页，下一轮仅在同一请求连续解码时复用候选。目标隐藏状态投影使用原生 BF16 GEMM，调度器继续分配下一轮 Verify 窗口并准备页表。

4,096→64，EP8 prefill、TP8 decode、MTP、Graph、零预热，各测一次，无 profile。固定接受率 60% 时，两组均接受 48/80 个草稿 token，输出 ID 64/64 一致。开启 K3 后八卡共启动 136 次，复用 16 次候选。[基线 222.55 token/s](bench_results/deepseek_v41_current_mtp_graph_no_profile_4096x64_20261230/results.json) · [K3 225.49 token/s](bench_results/deepseek_v41_k3_inline_4096x64_20261230/results.json)

同一输入使用真实接受，均接受 46/95 个草稿 token，输出 ID 64/64 一致。固定接受和真实接受的单次吞吐分别变化 +1.32% 和 −0.80%，尚未观察到稳定提速。[基线 189.37 token/s](bench_results/deepseek_v41_k3_natural_off_4096x64_20261230/results.json) · [K3 187.86 token/s](bench_results/deepseek_v41_k3_natural_on_4096x64_20261230/results.json)

第 10 轮末层 K2 结束到第 11 轮首层 K1 开始，Device 0 的计算 kernel 从 50 个减至 23 个，间隔从 4.393 ms 变为 4.404 ms，其中 K3 用时 3.152 ms。八卡各执行一次 K3。两份 trace 均包含采集开销。[基线 trace](profiles/deepseek_v41_verify_gap_decode10_11_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace) · [K3 trace](profiles/deepseek_v41_k3_inline_decode10_11_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace)

#### K3 逐 CU 时间线

同一 4,096→64 输入，TP8、BS1、MTP、Graph、固定接受率 60%，采集第 10、11 轮。八卡共 640 个 CU、16 次 K3，输出 ID 与无 profile 的 K3 基线 64/64 一致。每层 Draft 按 26 个阶段记录，最后一层跳过下一层的 RMSNorm。可在 Perfetto 搜索 `K3 Draft 0`、`K3 Draft 1`、`K3 Draft 2` 或 `K3 Markov`。通信等待单独标记。

| Device 0 设备端跨度（µs） | K3 整体 | Draft 0 | Draft 1 | Draft 2 |
| --- | ---: | ---: | ---: | ---: |
| Decode 10 | 2,932.64 | 866.88 | 859.20 | 758.56 |
| Decode 11 | 2,897.44 | 865.44 | 845.44 | 742.40 |

七张 peer 卡每层的 EP 分发发布与等待为 572.00–778.40 µs。以上时间含打点开销，K3 整体还包含接受判断、KV 提交、词表投影和采样。此次采集使用上下文上限 4,608 和 `NCCL_BUFFSIZE=524288`。[逐 CU trace](profiles/deepseek_v41_k3_cu_decode10_11_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace) · [阶段汇总](profiles/deepseek_v41_k3_cu_decode10_11_4096x64_20261230/grid-stages.csv) · [CU 明细](profiles/deepseek_v41_k3_cu_decode10_11_4096x64_20261230/cu-stages.csv.gz)

#### K3 三层 Draft 八卡分摊

每卡负责 8 个注意力头，分片计算 WQ_B、MLA、WO_A、WO_B 和共享专家。七张 peer 在源卡计算 QKV 和各卡接收路由数据时，分别计算注意力和 FFN 的 mHC 部分和。源卡保留 WQ_A、WKV、路由、归约和状态提交。每卡每轮仍启动一次 K3。

沿用上面的 4,096→64 配置，只采集 Decode 10、11。下表取两轮均值。CU 任务时间占比按各卡 80 个 CU 的标记工作时间除以工作与空闲时间之和计算，包含数据搬运，纯轮询计入等待。

| 指标 | 原 K3 | 八卡分摊 |
| --- | ---: | ---: |
| 卡 0 的 K3 设备端跨度 | 2.915 ms | 1.589 ms |
| 卡 0 的三层 Draft 跨度 | 2.470 ms | 1.171 ms |
| 三层 Draft 期间卡 0 的 CU 任务时间占比 | 79.96% | 54.27% |
| 三层 Draft 期间卡 1–7 的 CU 任务时间占比 | 2.40%–7.46% | 21.74%–31.02% |
| 每张 peer 每层纯轮询等待，含新增通信 | 754.86 µs | 183.28 µs |

HIP 时间线上，卡 0 从第 10 轮末层 K2 结束到第 11 轮首层 K1 开始的间隔从 4.899 ms 降到 2.936 ms，两版均有 23 个计算 kernel。两轮共 16 次 K3，输出 ID 64/64 一致。[八卡逐 CU trace](profiles/deepseek_v41_k3_tp8_decode10_11_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace) · [阶段汇总](profiles/deepseek_v41_k3_tp8_decode10_11_4096x64_20261230/grid-stages.csv) · [CU 明细](profiles/deepseek_v41_k3_tp8_decode10_11_4096x64_20261230/cu-stages.csv.gz)

关闭 profile，BS1、4,096→256、EP8 prefill、TP8 decode、MTP、Graph、Greedy Head，seed 42，零预热，每次独立启动服务并发送一个请求。原版和新版均开启 K3。各组内输入、接受数和输出 ID 256/256 一致，未比较 logits。

| 接受方式 | 原 K3（token/s） | 八卡分摊（token/s） | 均值变化 |
| --- | ---: | ---: | ---: |
| 固定 60%，192/320 | [221.45](bench_results/deepseek_v41_k3_peer_base_4096x256_20261230/results.json)、[222.20](bench_results/deepseek_v41_k3_peer_base2_4096x256_20261230/results.json)，均值 221.82 | [242.64](bench_results/deepseek_v41_k3_peer_tp8_4096x256_20261230/results.json)、[242.42](bench_results/deepseek_v41_k3_peer_tp8b_4096x256_20261230/results.json)，均值 242.53 | +9.33% |
| 真实接受，206/255，各一次 | [276.45](bench_results/deepseek_v41_k3_peer_base_natural_4096x256_20261230/results.json) | [302.04](bench_results/deepseek_v41_k3_peer_natural_4096x256_20261230/results.json) | +9.25% |

六次请求均成功返回。收到 SIGTERM 后，五次服务在清理时以退出码 1 结束。

### 2026-12-30 K2 FFN RMSNorm 和 shared INT8 分摊到 48 CU

六行 MTP verify 每行使用 8 个 CTA，按分片就绪归一化，保持 FP32 平方和的合并顺序与整行 INT8 scale。源卡把 mHC logits 与 Sinkhorn 放到 shared Gate+Up 之后。八卡前四个 decode step 的 1,280 个 K2 均核对到 48 个执行归一化的物理 CU。

| Decode 1 指标 | 基线 | 优化后 |
| --- | ---: | ---: |
| 每卡执行 RMSNorm 和 shared INT8 的物理 CU | 6 | 48 |
| FFN partials 完工到归一化完工，P50 | 16.64 µs | 15.04 µs |
| 同 CTA 的 FFN partials 完工到 Shared Gate+Up 开始，八卡 P50 | 18.40 µs | 16.96 µs |
| 同上，八卡 P95 | 21.76 µs | 19.68 µs |
| 同上，Device 0 P50 | 18.72 µs | 17.28 µs |

归一化从部分输入分片就绪时提前启动，最早 CTA 起点到最后 CTA 完工的 P50 从 8.96 升到 12.96 µs，包含分片等待与两轮归约。Decode 1 的同 CTA 间隔 P99 从 25.60 升到 30.88 µs，本轮第 19 层观察到约 16.1 µs 的跨卡分片发布时间差。

BS1、4,096→64、EP8 prefill、TP8 decode、MTP 固定接受率 60%、Graph 开、零预热。两组 64 个输出 ID 一致，均接受 48/80 个草稿 token。单轮带 profile 的 decode 吞吐为 182.03 和 180.62 token/s。[基线 trace](profiles/deepseek_v41_ffn_parallel_row_ready_mtp_graph_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace) · [优化后 trace](profiles/deepseek_v41_ffn_norm48_late_mhc_mtp_graph_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace)

### 2026-12-30 K2 FFN 收集按 token 放行

Decode 1 中，FFN partials 和 Shared gate+up 之间有跨卡分片收集、RMSNorm、INT8 量化和设备内同步。Device 0 第 1 层 block 42 的 23.04 µs 中，FFN partials 后同步耗时 1.44 µs，跨卡收集及其同步耗时 8.16 µs，归一化阶段及其同步耗时 13.44 µs。

每个 token 保留 7 个并行的 peer 搬运任务。RMSNorm 和 mHC CTA 按 token 等待分片，Gate+Up 仍在输入量化完成后开始。Decode 1 八卡共 23,040 个同 CTA 样本，P50 从 22.56 降到 18.40 µs，P95 从 26.24 降到 21.76 µs。Device 0 P50 从 23.04 降到 18.72 µs，block 42 的同位置从 23.04 降到 17.60 µs。

BS1、4,096→64、EP8 prefill、TP8 decode、MTP 固定接受率 60%、Graph 开、零预热。复测将显存预算由 0.90 调到 0.93 以通过 KV pool 初始化，两组的 KV 容量都是 8,704 token。64 个输出 ID 全部一致，两组均接受 48/80 个草稿。单轮带 profile 的 decode 吞吐为 182.23 和 182.03 token/s。[基线 trace](profiles/deepseek_v41_wo_a_pipeline_mtp_graph_4096x64_20261230_0921/deepseek_v41_serving_per_cu.pftrace) · [优化后 trace](profiles/deepseek_v41_ffn_parallel_row_ready_mtp_graph_4096x64_20261230/deepseek_v41_serving_per_cu.pftrace)

### 2026-12-30 K2 本地 MLA 到 WO_B 流水线

MLA combine 期间预取首批 WO_A 权重，后续批次以双缓冲交错加载和计算。WO_A 写回 BF16 tile 时同步生成局部峰值，空闲 CU 按 token 归约和交换八卡峰值。重排权重每卡新增 320 MiB。

gfx936 八卡，EP8 prefill、TP8 decode、BS1、4,096→64、Graph 开、MTP 固定接受率 60%，零预热。采集前四个 decode step，共 1,280 个 K2。时间单位为 ns。

| 指标 | 基线 | 优化后 |
| --- | ---: | ---: |
| Device 0 第 1 步第 0 层 block 0，MLA combine 结束到 WO_B multicast 开始 | 28,960 | 25,600 |
| 各卡各层最后一个 combine 结束到第一个 multicast 开始，P50 | 32,320 | 28,960 |
| 同上，P95 | 34,560 | 31,680 |
| WO_A 投影耗时，P50 | 20,960 | 15,840 |

同位置距离 10,000 ns 的目标仍差 15,600 ns。两次请求的 64 个输出 ID 全部一致，均接受 48/80 个草稿 token。[基线 trace](profiles/deepseek_v41_ep8_tp8_mtp_graph_4096x64_20261230_083630/deepseek_v41_serving_per_cu.pftrace) · [优化后 trace](profiles/deepseek_v41_wo_a_pipeline_mtp_graph_4096x64_20261230_0921/deepseek_v41_serving_per_cu.pftrace)

### 2026-12-30 EP8 prefill 与 TP8 decode 复测

已恢复 `/dev/shm/monokernel-dsv41-flash-ep8`，保留 Greedy Head 提前加载。42 次主表请求全部完成，逐项与 29 日同配置的 EP8 prefill 结果比较，输出 ID 全部一致。主表中 MTP 开、Graph 关、输出 64 token 的 12 轮首个非零输出间隔为 19.89～44.20 ms，中位数 21.84 ms。29 日同组的中位数为 274.26 ms。

131,072→64、MTP + Graph 从原生 TP8 prefill 版的 124.77 token/s 恢复到 209.09，首 token 延迟由 215.56 秒降到 119.81 秒。54 次有效请求完成后，服务收到 SIGTERM，50 个返回 1，4 个返回 0。[主表原始结果](bench_results/deepseek_v41_ep8_prefill_tp8_decode_20261230_001210/main_table.json)

### 2026-12-30 Greedy Head 开关对照

EP8 prefill、TP8 decode。相同输入、固定接受率、独立启动、零预热。吞吐单位为 token/s，按轮次取均值。两轮对照交换 Greedy Head 开、关顺序，12 对请求的输出 ID 和 MTP 接受数均一致。[逐轮首 token 延迟与吞吐](bench_results/deepseek_v41_ep8_prefill_tp8_decode_20261230_001210/greedy_head_ab.json)

| 输入→输出 | MTP | Graph | Head 关 | Head 开 | Head 开的变化 | 每侧轮次 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 128→64 | 开 | 开 | 205.68 | 217.02 | +5.52% | 2 |
| 128→64 | 开 | 关 | 204.42 | 181.54 | -11.19% | 2 |
| 128→64 | 关 | 开 | 79.33 | 84.63 | +6.67% | 1 |
| 128→64 | 关 | 关 | 76.42 | 80.08 | +4.78% | 1 |
| 4,096→64 | 开 | 开 | 215.03 | 220.05 | +2.34% | 2 |
| 4,096→64 | 开 | 关 | 206.67 | 192.64 | -6.79% | 2 |
| 4,096→64 | 关 | 开 | 76.98 | 78.85 | +2.43% | 1 |
| 4,096→64 | 关 | 关 | 74.30 | 70.82 | -4.68% | 1 |

MTP 开、Graph 关、Greedy Head 开启的四轮首个输出间隔为 20.40～40.93 ms，后续最大间隔为 44.16 ms。提前加载后未复现旧版的数百毫秒首轮等待。Graph 开时两档均有收益。Graph 关时，MTP 开启的两档吞吐均值下降，关闭 MTP 的两档各只有一轮，结果方向不同。

### 2026-12-29 原生 TP8 prefill 主表复测

旧 EP8 共享内存缓存已替换为 460.80 GiB 的 TP8 缓存。每 rank 加载全部目标和草稿专家的 288 个中间通道，首次 decode 直接使用这些权重。下投影先跨卡汇总 INT32 部分和，再乘量化缩放系数。

42 次请求全部完成。同一输入、输出长度和 MTP 模式下，Graph 开关及重复轮次的输出 ID 全部一致。28 次 MTP 请求均实测接受率 60%。18 个服务在请求完成、收到 SIGTERM 后退出，15 个返回 1，3 个返回 0。

开启 MTP 和 Graph 时，128→64 的首 token 延迟均值从同日旧版 9.82 秒降至 2.79 秒，decode 从 205.90 降至 134.26 token/s。131,072→64 的首 token 延迟从 119.34 升至 215.56 秒，decode 从 209.36 降至 124.77 token/s。4,096→64 的两轮 Graph 吞吐为 136.08 和 63.51 token/s，完整计入均值 99.79 token/s。该档较慢一轮的首个非零输出间隔为 13.73 ms，较长的等待发生在后续步骤。

### 2026-12-29 gfx936 原生 MoE TP8 prefill 试跑

八卡原生 SGLang 使用 TP8、EP1、Attention DP8、MoE DP1，关闭 DeepEP、MTP 和 Graph。BS1、seed 42、贪心解码。同一进程连续完成 128→1、128→64、4,096→64 三次请求，均无缓存命中。原始权重加载耗时 856.24 秒。两次 128 token 请求的首 token 延迟分别为 14.87 和 0.54 秒，4,096 token 分 16 块处理，首 token 延迟为 7.55 秒。

与主表同输入的 EP8 prefill、TP8 decode 对照，128 token 的首个输出 ID 从 4729 变为 15401。4,096 token 的前 5 个输出一致，第 6 个分叉。原生 Triton 使用默认配置，日志中的配置类型为 `int4_w4a16`，对照组使用 W4A8 DeepEP。两组 decode 路径也不同。现有 K2 仍要求 EP8 权重。[试跑结果](bench_results/deepseek_v41_native_moe_tp8_no_mtp_triton_20261229_201326/results.json) [服务日志](bench_results/deepseek_v41_native_moe_tp8_no_mtp_triton_20261229_201326/server.log)

### 2026-12-29 gfx936 TP8 主表复测

共完成 42 次 BS1 请求。按输入长度、输出长度和 MTP 开关分成 14 组，每组内所有输出 token ID 一致。逐项核对了输入哈希、K1/K2 启动次数和 Graph 回放次数。28 轮 MTP 请求均为固定 60% 接受率，输出 64 和 256 个 token 时分别接受 48/80 和 192/320 个草稿 token。

输出 64 个 token 时，MTP 开、Graph 关的 12 轮中有 11 轮首个非零输出间隔为 199.50～344.94 ms。Graph 开启时，该间隔为 11.28～38.63 ms。按客户端接收时间统计，主表保留全部计时样本。4,096→64 的两次非 Graph 吞吐为 105.22 和 115.48 token/s，Graph 开启后为 220.37 和 219.18 token/s。

全部请求均成功。37 个服务进程在请求完成、收到 SIGTERM 后返回 1，其余 5 个返回 0。[原始结果](bench_results/deepseek_v41_tp8_matrix_20261229_083610/)

### 2026-12-29 Greedy Head 首轮延迟

27 日版和 29 日版均启用路由专家 TP8。27 日版关闭 Greedy Head，29 日版开启 Greedy Head、Peer K1、QKV TP8 和 Engram WKV TP8。MTP 开、Graph 关、4,096→64 的两次测试中，27 日版 Greedy Head 调用次数为 0，首个非零输出间隔为 20.93 和 21.19 ms。29 日版每轮调用 17 次，间隔为 325.15 和 273.21 ms。后续输出间隔的中位数分别为 20.05、19.10 ms 和 18.29、17.99 ms。[27 日版](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_4096x64/results.json) · [29 日版](bench_results/deepseek_v41_tp8_matrix_20261229_083610/tp8_acc4_eager_4096x64/results.json)

对照已有的 128→16 八卡 HIP 轨迹，首次词表投影在各 rank 上间隔约 50 ms 启动。Graph 关时最早和最晚启动相差 353.07 ms，首次 Top-1 归约在客户端收到首 token 后 87.54 ms 结束。Graph 开时启动相差 345.48 ms，归约在首 token 到达前 111.42 ms 结束。主表从首 token 到达开始计算 decode 吞吐，两个模式计入的等待时间不同。[Graph 关](profiles/galaxyprof_eager_final/serving.db) · [Graph 开](profiles/galaxyprof_graph_final/serving.db)

Greedy Head 的 HIP 扩展原先在首轮投影时加载，八个进程命中已编译缓存时也要串行获取文件锁。现已将扩展加载提前到目标模型初始化，已完成的缓存允许并发加载。上述轨迹只记录了 GPU 启动间隔，文件锁的等待时间没有单独计量。原生 TP8 prefill 版还更换了专家分片和计算路径，无法单独衡量这次加载调整的收益。

### 2026-12-29 gfx936 K1 索引与 K2 八卡 KV 更新

六行 MTP 验证时，索引长度达到 3072 且无需同时发布候选分块，K1 用 80 个线程块分段打分并生成首轮 radix 直方图，复用打分后的同步。K2 源卡按线程块发布选择结果和变化标记，7 张协作卡各自拉取变化的 KV 行。每个线程块收到对应分段后即可开始搬运。

TP8 Graph，BS1，4096→64，固定 60% MTP 接受率，零预热。采集前三轮，统计第 2～3 轮的 8 个索引层。源卡从 Index logits 开始到 MLA 开始的每轮累计时间均值从 **1.050 降至 0.858 ms（−18.32%）**。协作卡从 K2 开始到 MLA 开始的单层中位耗时从 153.44 降至 136.80 μs，包含等待和搬运。每张协作卡每层有 35～80 个 CU 拉取变化行，中位数为 57。

源卡单层 KV 发布中位耗时从 77.04 降至 53.60 μs。索引打分和 Top-512 合计每轮从 365.04 降至 364.64 μs，包含全部 radix 阶段。5 个索引层用 80 个 CU 做 Top-512，另外 3 层每行用一个 CU。两次采集的 64 个 token ID 一致。[前版时间线](profiles/deepseek_v41_k1_follow_20261229/long_graph/deepseek_v41_serving_per_cu.pftrace) · [本版时间线](profiles/deepseek_v41_kv_index_20261229/final_graph/deepseek_v41_serving_per_cu.pftrace)

同配置关闭采集，4096→256，每版独立启动两次，零预热，每次计时一轮。前版为 216.76、216.90 token/s，本版为 217.57、217.04 token/s，均值从 **216.83 增至 217.31 token/s（+0.22%）**。四次输出的 256 个 token ID 完全一致，均接受 192/320 个草稿 token。服务侧仅比对输出 ID。四次吞吐请求和本版采集均成功，服务在收到 SIGTERM 后返回 1。[前版吞吐](bench_results/deepseek_v41_k1_follow_20261229/) · [本版吞吐](bench_results/deepseek_v41_kv_index_20261229/)

### 2026-12-29 DeepSeek API 启动默认值

`bash launch_api.sh` 默认在 DeepSeek mono 单请求解码中启用路由专家 TP8 和 Peer K1。TP8 在首次 prefill 后重排并释放 EP 权重，同一进程需要再次执行原生 prefill 时，启动前设置 `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=0` 切回 EP8。Peer K1 默认随路由开关切换，可单独设置。历史测试仍按各轮实际配置记录。

### 2026-12-29 gfx936 K1 归一化至查询投影的 CU 分工

六行 MTP 开启 QKV TP8 和 SWA 镜像时，源卡用 6 个线程块做归一化和量化，其余 74 个线程块回收 7 张协作卡的残差及 mHC 统计量。生成 Q latent 时，72 个线程块提前读取查询权重，并与 Sinkhorn 和压缩投影重叠。随后 8 个线程块各负责一张卡的 SWA 更新，每块用 4 个 wave 处理 6 行，再发出一次完成通知。其余 72 个线程块分担 256 个查询分块，需要索引时再处理 32 个索引分块。

TP8 Graph，BS1，128→64，MTP 固定接受率 60%，零预热。前 3 步共 120 次层执行，源卡在 FFN post 后的四个阶段均有 80 个物理 CU 实际工作。7 张协作卡的 QKV 和查询投影也各用满 80 个 CU。每卡每层启动 2 个 kernel，64 个输出 token ID 与基线一致。下表为第 2～3 步中位耗时，单位 μs。阶段耗时从首个线程块开始到最后一个线程块完成，相邻阶段可能重叠。

| 源卡阶段 | 上版 | 本版 |
|---|---:|---:|
| RMSNorm、INT8、QKV 输入发布和分片回收 | 11.68 | 11.36 |
| wq_a、wkv 与 mHC logits | 16.16 | 15.84 |
| Q latent、SWA 写入、Sinkhorn 和压缩投影 | 9.76 | 10.88 |
| wq_b、RoPE 和 SWA 更新 | 27.20 | 10.24 |
| 从归一化开始至 SWA 更新结束 | 71.36 | 55.52 |
| 完整 K1 | 95.76 | 79.60 |
| 完整 K2 | 282.24 | 281.92 |

普通层的 wq_b 阶段从 27.28 降到 10.24 μs，4 个压缩层从 26.24 降到 19.28 μs。短输入未触发索引打分。第 2～3 步从首层 K1 到末层 K2 的平均耗时从 15.82 降到 15.18 ms。[上版时间线](profiles/deepseek_v41_k1_post_opt_20261229/writeback_graph/deepseek_v41_serving_per_cu.pftrace) · [本版时间线](profiles/deepseek_v41_k1_follow_20261229/graph/deepseek_v41_serving_per_cu.pftrace)

TP8 Graph 关闭采集，BS1，4096→256，固定 60% MTP 接受率。每版独立启动两次，零预热，每次计时一轮。解码吞吐从 210.53、210.72 增至 216.76、216.90 token/s，均值从 **210.63 增至 216.83 token/s（+2.95%）**。四次的 256 个输出 token ID 完全一致，均接受 192/320 个草稿 token。四次请求均成功，服务在收到 SIGTERM 后返回 1。[吞吐复测](bench_results/deepseek_v41_k1_follow_20261229/)

另用 4096→64 采集前 3 步，源卡四个阶段每次都使用 80 个 CU。第 2、8、14、20、24、28、32、36 层触发索引打分，源卡每层用 8 个线程块计算 32 个索引分块。64 个输出 token ID 与吞吐复测前 64 个一致。两次采集服务均返回 0。服务侧仅对比 token ID。[长输入时间线](profiles/deepseek_v41_k1_follow_20261229/long_graph/deepseek_v41_serving_per_cu.pftrace)

### 2026-12-29 gfx936 八卡 K1 混合输入写回

六行 MTP 开启 QKV TP8 和 SWA 镜像时，八卡各用 80 个 CU。各卡先将混合输入写入源卡暂时空闲的共享专家输出缓冲区，再保存本地残差。源卡只让负责 RMSNorm 的 6 个线程块等齐所有分片，回收线程块按卡合并读取残差和 mHC 统计量，省去一次整卡同步。RMSNorm 保持原浮点求和顺序和 INT8 舍入规则。

BS1，128→64，MTP 固定接受率 60%，零预热，采集前 3 步。下表列出上版八卡实现 → 本版的第 2～3 步中位耗时，单位 μs。目标阶段包括 FFN post、注意力 mHC 分块计算和 SWA 历史检查。连续区间从该阶段开始，直到源卡完成 RMSNorm、INT8 量化、QKV 输入发布及分片回收。两阶段可重叠，按首尾时间戳测量。TP8 Graph 使用[本轮基线](profiles/deepseek_v41_k1_post_opt_20261229/start_graph/deepseek_v41_serving_per_cu.pftrace)，另两组对照[此前八卡分片版本](profiles/deepseek_v41_k1_post_tp8_20261228/)的同配置采集。

| 模式 | 源卡目标阶段 | 协作卡目标阶段 | 源卡连续区间 | 源卡完整 K1 | 源卡完整 K2 |
|---|---:|---:|---:|---:|---:|
| [TP8 Graph](profiles/deepseek_v41_k1_post_opt_20261229/writeback_graph/deepseek_v41_serving_per_cu.pftrace) | 16.16 → 15.84 | 11.20 → 11.84 | 29.76 → 26.88 | 99.44 → 95.76 | 282.24 → 282.24 |
| [TP8 eager](profiles/deepseek_v41_k1_post_opt_20261229/writeback_eager/deepseek_v41_serving_per_cu.pftrace) | 16.16 → 15.68 | 11.20 → 11.84 | 29.52 → 26.72 | 101.92 → 97.36 | 286.24 → 285.44 |
| [EP8 Graph](profiles/deepseek_v41_k1_post_opt_20261229/writeback_ep8/deepseek_v41_serving_per_cu.pftrace) | 16.32 → 15.84 | 11.20 → 11.84 | 29.52 → 27.04 | 99.44 → 95.84 | 380.32 → 382.96 |

TP8 Graph 有 34 层可复用上层准备的分片，源卡目标阶段为 16.00 → 15.68 μs。需现场分发的第 0、1、14、37～39 层为 21.20 → 20.80 μs。最初只在源卡执行时，这两组分别为 17.44 和 14.88 μs。三种配置的 640 个物理 CU 均各有 120 条有效记录，各组 64 个输出 token ID 均与基线一致。TP8 Graph 每卡每层仍启动 2 个 kernel。EP8 Graph 本次采集的 K2 中位耗时增加 2.64 μs。

[TP8 Graph 无采集复测](bench_results/deepseek_v41_k1_post_opt_20261229/)使用 BS1、4096→256 和固定 60% MTP 接受率，每版独立启动两次，每次零预热、计时一轮。解码从 209.23、209.09 提升至 210.65、210.88 token/s，均值从 **209.16 提升至 210.77 token/s（+0.77%）**。四次的 256 个输出 token ID 完全一致，均接受 192/320 个草稿 token。服务输出仅比对 ID，未比对 logits 或 logprobs。两版的首次无采集复测和本次 TP8 eager 采集均在请求成功、收到 SIGTERM 后返回 1，其余本轮服务返回 0。

### 2026-12-29 gfx936 六行 K1 分片

开启 QKV TP8 和 SWA 镜像时，8 张卡共同计算 FFN post 和注意力 mHC 分块结果，并检查 SWA 历史。每卡 80 个 CU，每个 CU 处理 6 行中相同的 8 个隐藏列，计算所在分块 24 个 mHC 分量中的 3 个。源卡负责查页表和汇总结果。SWA 历史按行轮流分给 8 张卡，再按数据片段分给各 CU，满窗口时每个 CU 比较 6～8 个片段。单行 decode 沿用原路径。

BS1，128→64，MTP 固定接受率 60%，开启 Peer K1，每次独立启动，零预热，采集前 3 步，每步 40 层。三种配置下，该阶段都从源卡 80 个 CU 扩展到 640 个物理 CU，每个 CU 均有 120 条有效记录。每组的 64 个输出 token ID 与对应基线一致。下表为阶段计算耗时中位数，单位 μs。源卡两列按修改前 → 修改后列出，协作卡一列汇总修改后其余 7 张卡的样本。

| 路由专家与执行模式 | 源卡第 1 步 | 源卡第 2～3 步 | 协作卡第 2～3 步 |
|---|---:|---:|---:|
| [TP8 Graph](profiles/deepseek_v41_k1_post_tp8_20261228/final_graph/deepseek_v41_serving_per_cu.pftrace) | 33.92 → 31.28 | 17.28 → 16.16 | 11.36 |
| [TP8 eager](profiles/deepseek_v41_k1_post_tp8_20261228/final_eager/deepseek_v41_serving_per_cu.pftrace) | 33.76 → 31.04 | 17.28 → 16.16 | 11.20 |
| [EP8 Graph](profiles/deepseek_v41_k1_post_tp8_20261228/final_ep8/deepseek_v41_serving_per_cu.pftrace) | 33.44 → 30.72 | 17.28 → 16.32 | 11.20 |

TP8 Graph 每卡每层仍为 2 次 HIP kernel 启动。第 2～3 步，源卡整段 K1 的中位耗时从 99.04 增至 99.52 μs，K2 从 279.36 增至 282.08 μs。

TP8 Graph 关闭采集后，[4096→256 解码复测](bench_results/deepseek_v41_k1_post_tp8_20261228/)每版独立启动两次，每次零预热、计时一轮。基线为 210.05、209.79 token/s，修改后为 208.42、208.27 token/s，均值从 209.92 降至 208.34 token/s（−0.75%）。四次输出的 256 个 token ID 完全一致，均接受 192/320 个草稿 token。四次复测和 TP8 eager、EP8 Graph 采集的服务均在请求完成、收到 SIGTERM 后返回 1，TP8 Graph 采集服务返回 0。

### 2026-12-28 galaxyprof 采集验证

DeepSeek 原 `serving` 命令统一使用 galaxyprof，生成 `runtime/rank-*.gprof` 和 `runtime/requests.gprof`。历史 Graph 的 8 份 `.pt` 用原合并脚本重新导出，PFTrace、网格 CSV、解压后的逐 CU CSV 和摘要均与原结果逐字节一致。

切换后在 gfx936 上用 TP8、BS1、128→16 复测。[Graph](profiles/galaxyprof_migration_graph/deepseek_v41_serving_per_cu.pftrace) 开启固定 60% MTP、Peer K1 和 hipprof，采集第 1、2 步。[eager](profiles/galaxyprof_migration_eager/deepseek_v41_serving_per_cu.pftrace) 关闭上述三项，采集第 2、3 步。两次输出的 16 个 ID 均与各自基准一致，逐轨事件配对通过。

gfx936 八卡 Routed TP8，BS1，128→16，MTP 固定接受率 60%，开启 Peer K1，每次启动新进程，零预热，采集前两步。
[Graph](profiles/galaxyprof_graph_final/deepseek_v41_serving_per_cu.pftrace) 和 [eager](profiles/galaxyprof_eager_final/deepseek_v41_serving_per_cu.pftrace) 均覆盖 640 个物理 CU，记录 K1 含 Peer 和 K2 各 640 次启动。两次请求的 16 个输出 ID 分别与对应历史样本一致。

两份历史采集使用相同原始时间戳和 HIP 数据库重新导出，逐 CU 表共 2,828,800 行与原结果一致，网格阶段数值和原有摘要字段一致。

[普通 decode](profiles/galaxyprof_decode_final/deepseek_v41_serving_per_cu.pftrace) 关闭 MTP、Graph 和 Peer K1，跳过首步后采集第 2、3 步。rank 0 执行 80 次 K1，八卡共执行 640 次 K2。三份 trace 均通过 Perfetto 消息解析及逐轨事件配对检查。

### 2026-12-27 gfx936 路由专家 TP8

#### 各输入长度复测

主表按版本归档。12 月 27 日版包含注意力 mHC、Sparse MLA 和本地 Top-k 三项优化。原始目录保留实际采集日期。
131,072 档在专家权重重排时出现显存不足。该档 TP8 正式测量统一设置 `NCCL_BUFFSIZE=524288`，上下文上限保持 262,144。
以下为路由 TP8、BS1 每次独立启动的 decode 吞吐量（token/s）。开启 MTP 的每项测两次，主表取算术均值，关闭 MTP 的每项测一次。
所有开启 MTP 的请求均固定接受率 60%。输出 64 个 token 时接受 48/80 个草稿 token，输出 256 个时接受 192/320 个。

| 输入→输出 | TP8 MTP 关 / Graph 关 | TP8 MTP 关 / Graph 开 | TP8 MTP 开 / Graph 关 | TP8 MTP 开 / Graph 开 |
| ---: | ---: | ---: | ---: | ---: |
| 128→64 | [74.46](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_128x64/results.json) | [75.61](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_128x64/results.json) | [195.01](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_128x64/results.json) / [199.67](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_128x64/results.json) | [204.13](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_128x64/results.json) / [205.11](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_128x64/results.json) |
| 512→64 | [71.34](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_512x64/results.json) | [72.13](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_512x64/results.json) | [192.14](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_512x64/results.json) / [165.32](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_512x64/results.json) | [195.56](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_512x64/results.json) / [198.06](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_512x64/results.json) |
| 4,096→64 | [70.95](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_4096x64/results.json) | [72.24](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_4096x64/results.json) | [186.83](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_4096x64/results.json) / [203.24](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_4096x64/results.json) | [206.48](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_4096x64/results.json) / [206.15](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_4096x64/results.json) |
| 51,200→64 | [69.16](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_51200x64/results.json) | [70.68](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_51200x64/results.json) | [197.90](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_51200x64/results.json) / [189.19](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_51200x64/results.json) | [200.42](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_51200x64/results.json) / [201.09](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_51200x64/results.json) |
| 65,536→64 | [69.40](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_65536x64/results.json) | [69.57](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_65536x64/results.json) | [185.34](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_65536x64/results.json) / [195.58](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_65536x64/results.json) | [198.79](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_65536x64/results.json) / [198.56](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_65536x64/results.json) |
| 131,072→64 | [68.92](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_131072x64/results.json) | [70.19](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_131072x64/results.json) | [191.57](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_131072x64/results.json) / [192.11](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_131072x64/results.json) | [194.85](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_131072x64/results.json) / [194.36](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_131072x64/results.json) |
| 4,096→256 | [71.64](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_eager_4096x256/results.json) | [73.06](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_off_graph_4096x256/results.json) | [200.47](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_4096x256/results.json) / [200.48](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_eager_repeat_4096x256/results.json) | [203.23](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_4096x256/results.json) / [202.94](bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/tp8_acc4_graph_repeat_4096x256/results.json) |

共完成 42 次 TP8 请求，其中 28 次开启 MTP。按输入长度、输出长度和 MTP 开关分为 14 组，组内输出 ID 均一致。有 36 个服务进程收到停服信号后返回 1，均发生在请求完成后。
512→64 的 MTP 非 Graph 两次为 192.14 和 165.32 token/s。第二次按客户端收到新 token 的时间统计，间隔中位数为 19.70 ms，最长为 49.39 ms。4,096→64 的同配置两次为 186.83 和 203.24 token/s。两档均保留全部样本。

#### 4,096→256 分阶段结果

以下保留开发期间逐项加入优化的实测结果，主表采用上方全档复测数据。

| 优化阶段 | MTP 关 / Graph 关 | MTP 关 / Graph 开 | MTP 开 / Graph 关 | MTP 开 / Graph 开 | 较原生 Graph 关 | 较原生 Graph 开 | MTP 开 / Graph 关对照 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 注意力 mHC 与 FFN 分块 | 65.92 | 68.63 | 163.19 | 169.70 | +21.79% | +26.66% | 较 EP8（146.81）+11.15% |
| Sparse MLA 多卡分块 | 68.64 | 70.20 | 193.89 | 196.81 | +44.71% | +46.89% | 较 EP8（150.50）+28.83% |
| 本地 Top-k 和输入分发 | 70.93 | 73.03 | 200.43 | 203.15 | +49.59% | +51.62% | 较 EP8（150.33）+33.33% |

#### K2 本地 Top-k 和输入分发

旧版由源卡选专家并准备两路量化输入。其余七卡等源卡发布结果，再拷贝输入。
输入 4,096 个 token、Graph 和五项优化全开时，对端卡从原 Top-k 阶段结束到开始拷贝的中位间隔为 16.16 µs，显式等待的中位数为 12.80 µs。
本版广播路由分数，各卡就地选专家并量化输入。共享专家的激活分片在路由 Gate/Up 尾部收集并量化，只有两层仍需收集 Engram 输入。EP8 保留原流程。

以下为八卡合并 trace。BS1，MTP 固定 60%，输出 16 个 token，采样两步验证。每份包含源卡 80 个、对端卡 560 个层样本。
准备时间从旧版 Top-k 或新版的本地分发阶段开始，计至路由 Gate/Up 开始。空泡取此期间整张卡没有 CU 执行已标记任务的最长连续时间，轮询计入空泡。表中均为中位数（µs）。

| 输入 | Graph / 五项优化 | 合并 trace | 源卡空泡 | 对端空泡 | 源卡准备 | 对端准备 | 源卡 K2 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 开 / 开 | [改动前](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_graph_4k/deepseek_v41_serving_per_cu.pftrace) / [本版](profiles/deepseek_v41_routed_tp8_k2_dispatch_20261228_i_graph_4k/deepseek_v41_serving_per_cu.pftrace) | 6.72 → 0.80 | 14.72 → 0.80 | 26.88 → 11.04 | 30.88 → 11.04 | 308.40 → 288.16 |
| 128 | 开 / 开 | [改动前](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_graph_128/deepseek_v41_serving_per_cu.pftrace) / [本版](profiles/deepseek_v41_routed_tp8_k2_dispatch_20261228_final_graph_128/deepseek_v41_serving_per_cu.pftrace) | 6.88 → 0.80 | 14.88 → 0.80 | 27.04 → 11.20 | 31.04 → 10.88 | 300.32 → 279.52 |
| 128 | 关 / 关 | [改动前](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_grid_eager_128/deepseek_v41_serving_per_cu.pftrace) / [本版](profiles/deepseek_v41_routed_tp8_k2_dispatch_20261228_final_eager_128/deepseek_v41_serving_per_cu.pftrace) | 6.72 → 0.80 | 14.72 → 0.80 | 26.80 → 11.20 | 30.88 → 10.72 | 302.72 → 282.72 |

输入 4,096 个 token 时，原阶段的源卡和对端卡分别有 54 和 7 个 CU 接到任务。本版每卡 80 个 CU 各量化 64 列。每个 CU 执行 80 次本地分发，部分 CU 兼做归约或 Sinkhorn，各 CU 的阶段耗时中位数为 1.76～3.84 µs。
随后的 Top-k 每卡用 6 个线程块处理 6 行，源卡另用 60 个线程块并行收集残差。
准备期内，源卡、对端卡的 CU 任务时间占比分别从 20.36% 升到 51.14%、从 4.65% 升到 34.97%。该比例按任务时长除以 80 倍准备时间计算，不能用作硬件占用率。
对端空泡 P95 从 17.76 降到 0.96 µs。源卡从 FFN 归一化到路由 Gate/Up 结束的中位耗时从 134.64 降到 115.52 µs。
输入 128 个 token、Graph 和五项优化关闭时，另取 HIP 记录中未加 CU 埋点的 3 步，源卡每步 40 层的 K2 累计耗时均值为 11.06 → 10.42 ms，首层 K1 开始至末层 K2 结束为 14.67 → 14.08 ms。

4,096→256，BS1，MTP 固定 60%，单位为 token/s。新版 TP8 与 EP8 分别独立启动两次，按相反顺序复测，均值保留所有样本。旧版 TP8 为同日复测。五项优化全开的第二组在环境恢复后测得，另一次未完成初始化的启动未产生请求。

| Graph / 五项优化 | 旧版 TP8 | 本版 TP8 | TP8 均值 | 较旧版 TP8 | EP8 实测 | EP8 均值 | TP8 相对 EP8 |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 开 / 关 | [196.68](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/base_tp8_graph_4096x256/results.json) | [203.14](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/tp8_graph_4096x256/results.json) / [203.16](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/tp8_graph_repeat_4096x256/results.json) | 203.15 | +3.29% | [165.70](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/ep8_graph_4096x256/results.json) / [165.79](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/ep8_graph_repeat_4096x256/results.json) | 165.75 | +22.57% |
| 关 / 关 | [194.12](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/base_tp8_eager_grid_4096x256/results.json) | [200.31](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/tp8_eager_grid_4096x256/results.json) / [200.56](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/tp8_eager_grid_repeat_4096x256/results.json) | 200.43 | +3.25% | [151.14](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/ep8_eager_4096x256/results.json) / [149.52](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/ep8_eager_repeat_4096x256/results.json) | 150.33 | +33.33% |
| 开 / 开 | [203.03](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/base_default_tp8_graph_4096x256/results.json) / [202.93](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/base_default_tp8_graph_repeat_4096x256/results.json) | [209.89](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/default_tp8_graph_4096x256/results.json) / [209.16](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/default_tp8_graph_repeat_4096x256/results.json) | 209.53 | +3.23% | [184.40](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/default_ep8_graph_4096x256/results.json) / [184.31](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/default_ep8_graph_repeat_4096x256/results.json) | 184.36 | +13.65% |

Graph 和五项优化全开时，TP8 首 token 平均延迟从 11.70 秒变为 12.47 秒，同配置 EP8 为 7.39 秒。
计入首 token 后，TP8 请求总耗时均值从 12.96 秒变为 13.69 秒，EP8 为 8.77 秒。
两者仍从 EP8 分卡缓存加载，TP8 首次 decode 前需重排专家权重。
关闭 MTP 和五项优化时，TP8 开 Graph 测得 [73.03](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/ordinary_graph_4096x256/results.json)，关 Graph 测得 [70.93](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/ordinary_eager_grid_4096x256/results.json) token/s。
本地 Top-k 单项测试含旧版和三个候选版本，共完成 21 次请求，同一 MTP 设置下的 256 个输出 ID 均与旧版一致。收到停服信号后，16 个服务进程返回 1。
另测 [DP 7 的 TP8 Graph](bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228_dp/tp8_graph_dp7/outputs.json)，256 个输出 ID 和逐 token logprob 均与 [DP 7 的 EP8](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_dp/ep8_peer_sources/outputs.json) 一致。该服务在收到停服信号后也返回 1。

#### K2 Sparse MLA split

64 个注意力头按卡均分，每卡从 WQ_B 到 WO_A 负责 8 个头。MTP 验证时，每卡把 80 个线程块分给 6 行，每行 13 或 14 个。
QK 按 KV 位置切分，PV 按输出列切分，两阶段复用解码后的 KV。分块保留 FlashMLA 的归约顺序。
关闭 Peer K1 时，对端卡在 K2 内做查询投影，每卡新增 26.08 MiB 的 KV 镜像。开启时复用原镜像。
EP8 保留原专家流程，开启 Peer K1 时共用新版注意力分块。

下表为源卡 80 个层样本的中位耗时（µs）。每份合并 trace 记录两步验证，输出 16 个 token，MTP 固定 60%。
split 从最早开始 QK 到最后一个 CU 完成 PV，包含两阶段之间的同步。最后一列包含 K1、K2 及其间隔。

| 输入 | Graph / 五项优化 | 合并 trace | split | split 开始至 WO_A 开始 | K2 | K1 开始至 K2 结束 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 4,096 | 开 / 开 | [改动前](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_default_base_4k/deepseek_v41_serving_per_cu.pftrace) / [本版](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_graph_4k/deepseek_v41_serving_per_cu.pftrace) | 51.36 → 34.72 | 62.56 → 41.76 | 337.84 → 308.40 | 465.36 → 423.60 |
| 128 | 开 / 开 | [改动前](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_default_base/deepseek_v41_serving_per_cu.pftrace) / [本版](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_graph_128/deepseek_v41_serving_per_cu.pftrace) | 34.88 → 24.64 | 46.08 → 31.68 | 323.76 → 300.32 | 450.16 → 415.36 |
| 128 | 关 / 关 | [改动前](profiles/deepseek_v41_routed_tp8_k2_mhc_post_20261226_gather/deepseek_v41_serving_per_cu.pftrace) / [本版](profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_grid_eager_128/deepseek_v41_serving_per_cu.pftrace) | 52.00 → 28.64 | 70.88 → 35.68 | 298.00 → 302.72 | 397.76 → 403.36 |

改动前，开启五项优化时每卡有 46～60 个 CU 参与 split，关闭时只有源卡参与。
本版三份 trace 每份均有 640 次 K2 调用，每次 QK 和 PV 都覆盖本卡的 80 个物理 CU，每层启动次数不变。
输入 4,096 个 token 时，各卡 split 耗时中位数为 34.16～34.72 µs，源卡降幅为 32.40%，P95 从 52.32 降至 35.52 µs。
逐个 CU 统计，QK 中位数为 23.20～24.00 µs，PV 为 8.64～9.28 µs。

输入 128 个 token、关闭 Graph 和五项优化时，源卡 split 中位耗时为 28.64 µs，其余七卡为 21.12～21.28 µs。
带 CU 埋点的源卡 K2 中位耗时增加了 4.72 µs。核对同批 HIP 记录中未加 CU 埋点的 3 步，
源卡每步 40 层的 K2 累计耗时均值从 11.79 降至 11.06 ms，核间空隙从 1.13 降至 0.06 ms。
首层 K1 开始到末层 K2 结束的总耗时均值从 16.43 降至 14.67 ms。

4,096→256，BS1，MTP 固定接受率 60%，单位为 token/s。各组独立启动两次，保留全部样本。

| Graph / 五项优化 | TP8 实测 | TP8 均值 | 较上一版 TP8 | EP8 实测 | EP8 均值 | TP8 相对 EP8 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 开 / 关 | [196.73](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/tp8_graph_4096x256/results.json) / [196.88](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/tp8_graph_repeat_4096x256/results.json) | 196.81 | +15.97% | [165.65](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ep8_graph_4096x256/results.json) / [165.67](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ep8_graph_repeat_4096x256/results.json) | 165.66 | +18.80% |
| 关 / 关 | [193.99](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/tp8_eager_grid_4096x256/results.json) / [193.79](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/tp8_eager_grid_repeat_4096x256/results.json) | 193.89 | +18.81% | [149.35](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ep8_eager_4096x256/results.json) / [151.66](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ep8_eager_repeat_4096x256/results.json) | 150.50 | +28.83% |
| 开 / 开 | [203.31](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/default_tp8_graph_4096x256/results.json) / [203.02](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/default_tp8_graph_repeat_4096x256/results.json) | 203.16 | +11.52% | [184.30](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/default_ep8_graph_4096x256/results.json) / [184.23](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/default_ep8_graph_repeat_4096x256/results.json) | 184.26 | +10.26% |

主表口径下，EP8 的 Graph 吞吐比上一版低 1.16%。TP8 与 EP8 开 Graph 的平均首 token 延迟分别为 12.50 和 6.45 秒，
请求总耗时分别为 13.79 和 7.99 秒。TP8 首次 decode 前仍需重排权重，释放 EP 权重后同进程不能再次执行原生 prefill。
单开 QKV TP8 时，[MTP + Graph](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/qkv_graph_4096x256/results.json) 为 191.34 token/s。
关闭 MTP 后，TP8 开 Graph 单次测得 [70.20](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ordinary_graph_4096x256/results.json)，关 Graph 两次测得 [68.63](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ordinary_eager_grid_4096x256/results.json)、[68.64](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/ordinary_eager_grid_repeat_4096x256/results.json)，均值为 68.64 token/s。

非 Graph 路由 TP8 用 `hipLaunchKernel` 直接提交 `dsv41_k2_graph`，复用卡内同步计数器，Graph 回放次数为 0。
相同分块使用协作启动时，单行三次均值为 61.52，MTP 两次均值为 168.06 token/s。
含启动方式对照的 21 次基准请求均已完成，同一 MTP 设置下每次的 256 个输出 ID 均与改动前一致。
其中 17 个服务进程收到停服信号后返回 1。
另测 [EP8 开启 Peer K1 和 Graph](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_dp/ep8_peer_sources/outputs.json)，同进程切换 DP 0、3、7，相同输入的输出 ID 和 logprob 完全一致。
在 DP 7 上，[TP8 非 Graph](bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_dp/tp8_eager_dp7/outputs.json) 与该 EP8 对照的 256 个输出 ID 和 logprob 也完全一致。

#### Attention mHC post 与 FFN partials

每卡沿用 WO_B 的 640 列分工。每个 CU 在片上接收 8 列结果，完成注意力残差更新，再计算 3 个 FFN 投影系数。
每 8 个 CU 处理一个 64 列分块，保留原来的浮点累加顺序。六行验证时，其中 6 个 CU 还各算一行平方和。
八卡各自收齐混合输入，源卡在 Top-k 期间回收残差。EP8 沿用源卡计算路径。

[八卡合并 profile](profiles/deepseek_v41_routed_tp8_k2_mhc_post_20261226_gather/deepseek_v41_serving_per_cu.pftrace)
与[改动前](profiles/deepseek_v41_routed_tp8_k2_router_shared_20261226_packed/deepseek_v41_serving_per_cu.pftrace)均为 128→16、MTP 固定 60%、关闭 Graph。
两步验证共 640 次 K2 调用。八卡共 640 个物理 CU，每个 CU 均做了 80 次残差更新和 80 次 FFN 分块计算。
逐个 CU 统计耗时中位数，残差更新为 4.96～5.60 µs（含 WO_B 归并），FFN 分块为 3.52～4.32 µs。每层内核启动数不变。
Router 和 Shared Gate/Up 每卡仍按 8 + 72 并行。每个物理 CU 共执行 80 次投影，其中 Router 为 5～11 次，其余为 Shared Gate/Up。

| 源卡逐层中位耗时，含区间内的等待（µs） | 改动前 | 本版 | 降幅 |
| --- | ---: | ---: | ---: |
| WO_B 归并开始至 FFN 归一化开始 | 25.28 | 18.88 | 25.32% |
| WO_A 开始至路由 Gate/Up 开始 | 119.60 | 110.56 | 7.56% |
| 整个 K2 | 306.48 | 298.00 | 2.77% |

4,096→256，MTP 固定接受率 60%。各组独立启动两次，保留全部样本，吞吐量单位为 token/s。

| Graph | TP8 两次实测 | TP8 均值 | 较上一版 TP8 | EP8 两次实测 | EP8 均值 | TP8 相对 EP8 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 开 | [169.76](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/tp8_gather_graph_4096x256/results.json) / [169.65](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/tp8_gather_graph_repeat_4096x256/results.json) | 169.70 | +1.17% | [167.57](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/ep8_graph_4096x256/results.json) / [167.66](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/ep8_graph_repeat_4096x256/results.json) | 167.61 | +1.25% |
| 关 | [166.61](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/tp8_gather_eager_4096x256/results.json) / [159.77](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/tp8_gather_eager_repeat_4096x256/results.json) | 163.19 | +1.44% | [143.75](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/ep8_eager_4096x256/results.json) / [149.88](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/ep8_eager_repeat_4096x256/results.json) | 146.81 | +11.15% |

TP8 首次 decode 前仍需重排权重。开 Graph 时，TP8 和 EP8 的平均首 token 延迟分别为 11.42 和 6.64 秒，
请求总耗时分别为 12.93 和 8.16 秒。[单行 Graph](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/ordinary_graph_4096x256_retry/results.json) 和[单行非 Graph](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/ordinary_eager_4096x256/results.json) 各测一次。
同一 MTP 设置下，每次请求与改动前的 256 个输出 ID 均一致。首次单行 Graph 启动遇到端口冲突，换端口后通过。
10 次基准请求都已完成，其中 6 个服务进程在收到停服信号后返回 1。

另测脚本默认的五项优化全部开启，Graph 和 MTP 同开，接受率固定 60%。
[路由 TP8](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/default_switches_graph_4096x256/results.json) 和 [EP8](bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/default_ep8_graph_4096x256/results.json) 各测一次，
分别为 182.18 和 179.37 token/s，输出 ID 一致。两者仅切换路由 TP8，结果单列。

### 2026-12-26 gfx936 路由专家 TP8 的 Router 与共享专家投影

每卡的 8 个 CU 各算 6 个路由专家，另 72 个 CU 并发做共享专家 Gate/Up。
每卡负责 288 个中间通道，每 16 个通道分给 4 个 CU，各处理 1,280 个输入维度。
[八卡合并 profile](profiles/deepseek_v41_routed_tp8_k2_router_shared_20261226_packed/deepseek_v41_serving_per_cu.pftrace)
记录了 128→16 固定接受率 60% 下的两步验证，每步 40 层。640 次 K2 调用均覆盖每卡 80 个不同的物理 CU。
同类任务等量，两个算子的单 CU 耗时仍有差距。各卡中位数分别为 11.52～11.68 和 5.76～6.40 µs。

| 源卡逐层中位耗时（µs） | [上版](profiles/deepseek_v41_routed_tp8_k2_quant_combine_20261226/deepseek_v41_serving_per_cu.pftrace) | 本版 |
| --- | ---: | ---: |
| Router scores | 17.76 | 11.68 |
| Shared Gate/Up | 26.56，含激活 | 7.20，另用 3.04 归并并计算 SwiGLU |
| Attention mHC 结束至路由 Gate/Up 开始，含等待 | 62.56 | 51.36 |
| 整个 K2 | 317.12 | 306.48 |

两项投影并行，耗时不能直接相加。4,096→256 的 [TP8 Graph 对照](bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/baseline_graph_4096x256/results.json)为 164.97 token/s。
优化后两次独立启动分别为 [167.75](bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/packed_graph_4096x256/results.json) 和 [167.72](bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/packed_graph_repeat_4096x256/results.json)，
均值较 [EP8 Graph](bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/ep8_graph_4096x256/results.json) 的 166.11 高 0.98%。
TP8 首次重排权重，首 token 平均等待 11.65 秒，EP8 为 6.93 秒。
[关闭 Graph 的 TP8](bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/packed_eager_4096x256/results.json) 较 [EP8](bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/ep8_packed_eager_4096x256/results.json) 快 5.99%。
同一 MTP 设置下，各组与上版的 256 个输出 ID 均一致。
单行解码关闭 Graph 的单次测量从 66.63 降至 65.85 token/s。七次基准请求均完成，服务在收到停服信号后返回 1，采集 profile 的进程正常退出。

### 2026-12-26 gfx936 路由专家 TP8 量化与合并

修正了旧版重复收集同一份专家权重和 Down 输出列覆盖不全的问题。每张卡负责每个专家的
288 个 Gate/Up 通道和 640 个 Down 输出列。量化使用全部 2,304 个通道的最大值。
六行 MTP 验证时，每卡 36 个 CU 做路由激活量化，另 40 个 CU 同时做共享专家 Down。
八卡共 640 个 CU 参与路由 Down、六路加权和共享专家相加，源卡的 80 个 CU 写回结果并按需执行 mHC。

[八卡合并 profile](profiles/deepseek_v41_routed_tp8_k2_quant_combine_20261226/deepseek_v41_serving_per_cu.pftrace)
与[同精度对照](profiles/deepseek_v41_routed_tp8_row_20261226/deepseek_v41_serving_per_cu.pftrace)
均为 128→16，固定接受率 60%。采集两步 MTP 验证，每步 40 层。下表为源卡逐层耗时中位数。

| 阶段（µs） | 对照 | 优化后 |
| --- | ---: | ---: |
| 路由激活量化，单独统计活跃 CU | 7.20 | 5.60 |
| Gate/Up 结束到 Down 开始，含同步 | 12.48 | 13.52 |
| 路由 Down | 73.44 | 28.64 |
| 加权合并及 FFN mHC post，计算耗时之和 | 12.80 | 8.32 |
| Down 结束到 K2 结束，含同步 | 25.60 | 11.84 |
| 整个 K2 | 433.36 | 317.12 |

量化与共享专家 Down 并发，源卡上这段耗时 7.04 µs。其他七张卡从 Gate/Up 结束到
Down 开始的中位耗时从 50.24 降至 12.32 µs。旧 profile 将 Gate/Up 计入量化，已修正阶段标记。

12 月 26 日 monokernel 使用 BS1，各组独立启动，预热 0 轮、计时 1 轮。下表固定 MTP 接受率 60%，
吞吐单位为 token/s。关闭 Graph 时，EP8 与路由 TP8 仅切换 `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8`。
开启 Graph 的 TP8 使用目标层本地 HIP Graph，SGLang 整图保持关闭。

| 输入→输出 | EP8 关 Graph | TP8 关 Graph | TP8 较 EP8 | TP8 开 Graph | TP8 开启 Graph 增幅 | 三组输出 ID 一致 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128→64 | [139.78](bench_results/deepseek_v41_ep8_routed_check_128_20261226/results.json) | [158.33](bench_results/deepseek_v41_routed_tp8_k2_128_20261226/results.json) | +13.27% | [172.93](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_128x64/results.json) | +9.22% | 64/64 |
| 512→64 | [131.53](bench_results/deepseek_v41_routed_tp8_matrix_20261226/ep8_acc4_eager_512x64/results.json) | [142.77](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_eager_512x64/results.json) | +8.54% | [162.51](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_512x64/results.json) | +13.83% | 64/64 |
| 4,096→64 | [147.44](bench_results/deepseek_v41_ep8_routed_check_4096_20261226/results.json) | [153.32](bench_results/deepseek_v41_routed_tp8_k2_4096_20261226/results.json) | +3.99% | [168.56](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_4096x64/results.json) | +9.93% | 64/64 |
| 51,200→64 | [138.18](bench_results/deepseek_v41_routed_tp8_matrix_20261226/ep8_acc4_eager_51200x64/results.json) | [145.59](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_eager_51200x64/results.json) | +5.37% | [165.44](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_51200x64/results.json) | +13.63% | 64/64 |
| 65,536→64 | [142.55](bench_results/deepseek_v41_routed_tp8_matrix_20261226/ep8_acc4_eager_65536x64/results.json) | [150.16](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_eager_65536x64/results.json) | +5.34% | [164.74](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_65536x64/results.json) | +9.71% | 64/64 |
| 131,072→64 | [141.31](bench_results/deepseek_v41_routed_tp8_matrix_20261226/ep8_acc4_eager_131072x64/results.json) | [150.44](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_eager_131072x64/results.json) | +6.46% | [162.60](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_131072x64/results.json) | +8.09% | 64/64 |
| 4,096→256 | [149.97](bench_results/deepseek_v41_ep8_routed_check_4096x256_20261226/results.json) | [154.09](bench_results/deepseek_v41_routed_tp8_k2_4096x256_20261226/results.json) | +2.74% | [165.23](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_acc4_graph_4096x256/results.json) | +7.23% | 256/256 |

固定接受率 60% 时，EP8、TP8（Graph 关）和 TP8（Graph 开）在七组测试中的 640 个输出 ID 逐个一致。
关闭 MTP 后，TP8 在 Graph 开关两种设置下的 640 个输出 ID 也逐个一致。主表只比较 decode 吞吐。
在 MTP 开、Graph 关的对照中，路由 TP8 的首 token 延迟比 EP8 多 1.32～6.25 秒，
七组请求的总耗时均高于 EP8。重排后释放 EP 权重，同一进程无法再次执行原生 prefill，默认流程仍为 EP8。

4,096→256 的[原生 BS1 补测](bench_results/deepseek_v41_routed_tp8_matrix_20261226/native_acc4_graph_4096x256/results.json)沿用 12 月 17 日配置，
上下文 262,144，预热 2 轮、计时 3 轮，平均 133.99 token/s。原生三轮输出均与路由 TP8 不完全一致，
相对原生增幅仅衡量吞吐。

[本轮补测结果](bench_results/deepseek_v41_routed_tp8_matrix_20261226/)包含 Graph 回放计数和各次请求的输出。512→64 关闭 MTP 和 Graph 时，
[首次运行](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_off_eager_512x64/server.log)中卡 4 在 K2 第 2 阶段等待卡 0 超时，原因未确认。
[同参数复测](bench_results/deepseek_v41_routed_tp8_matrix_20261226/tp8_off_eager_512x64_repeat/results.json)完成并与 Graph 结果一致。
36 个有效测项中，26 个服务在请求完成后收到基准脚本的 SIGTERM 并以 1 退出，输出和计数已完整保存。

### 2026-12-25 gfx950 专家 TP8 源码适配

参考仓库中已有的 DeepSeek V4.1 gfx950 TP8 实现，补齐了注意力 8 头到 16 头
MFMA tile 的填充处理、288 通道 Down 投影的半步寻址、K1 reduction LDS，以及
TP8 的 target 和 DSpark draft 注册。TP2/TP4 路径保留。当前只完成源码和 CPU
静态验证，尚未在 gfx950 上编译或测端到端性能，主表暂不新增性能数字。

### 2026-12-25 原生 SGLang TP8/DP8/EP8 BS1 复测

原生 SGLang 开启 MTP 和 decode Graph，DSpark block size 为 5，使用
`SGLANG_SIMULATE_ACC_LEN=4` 固定接受率 60%。上下文为 262,144，关闭 radix
cache，每档预热 2 轮、计时 3 轮，输出 64 个 token。

| 输入 | 输出 | Decode 吞吐（token/s） | 接受率 | 结果文件 |
| ---: | ---: | ---: | ---: | --- |
| 128 | 64 | 117.63 | 60% | `bench_results/deepseek_v41_native_tp8dp8ep8_acc60_graph_bs1_20261225_155819/` |
| 512 | 64 | 131.05 | 60% | 同上 |
| 4,096 | 64 | 132.36 | 60% | 同上 |
| 51,200 | 64 | 132.44 | 60% | 同上 |
| 65,536 | 64 | 124.84 | 60% | 同上 |
| 131,072 | 64 | 129.95 | 60% | 同上 |

本次只复测 BS1。128 和 65,536 两档各有一个慢样本，表中保留完整三轮均值。

### 2026-12-24 路由专家 TP8 实验

本轮只测试了实验性的路由专家 TP8，主表仍保持 EP8 路由专家结果。测试固定
`SGLANG_SIMULATE_ACC_LEN=4`，上下文 4096，输入 128，输出 16，关闭 Graph、
Peer K1、QKV TP8、Engram WKV TP8 和 Shared Expert TP8，预热 0 轮、计时 1 轮。

| 路径 | Decode 吞吐（token/s） | TPOT（ms） | 接受长度 | 结果文件 |
| --- | ---: | ---: | ---: | --- |
| EP8 基线 | 119.88 | 8.34 | 4.00 | `bench_results/deepseek_v41_ep8_baseline_nok1_20261224/` |
| 路由专家 TP8 | 50.36 | 19.86 | 4.00 | `bench_results/deepseek_v41_routed_tp8_unroll_20261224/` |

路由专家 TP8 已完成真实服务调用，默认 EP8 流程仍保留并且路由 TP8 由环境变量显式开启。
当前 TP8 结果约为同配置 EP8 的 42%，还没有达到 EP8 基线。该实验路径与 EP8 的逐 token
输出一致性仍未完成完整端到端验收，主表不采用这组数据。

### 2026-12-25 Routed TP8 kernel work balancing

对 routed gate/up 的 CTA 行分配做了 4/2 到 4/3 的均衡调整，保持原有权重访问顺序和量化路径。
固定 MTP 接受长度 4、上下文 4096、输入 128、输出 16、关闭 Graph 和其他 TP8 专项后，吞吐为
50.12 token/s，TPOT 为 19.95 ms，输出 ID 与原 routed TP8 基线逐 token 一致。结果文件为
`bench_results/deepseek_v41_routed_tp8_balanced_gate_20261225/`，per-CU profile 为
`profiles/deepseek_v41_routed_tp8_balanced_gate_20261225b/`。

后续 stream 对照确认 profile 中的单次拷贝队列来自 RCCL P2P channel 初始化。将
`NCCL_MAX_P2P_NCHANNELS` 设为 1/2 后，固定 128→16 routed TP8 decode 分别降至
37.67/29.28 token/s，未采用。32-lane gate/up 版本输出 ID 已变化且只有 36.05 token/s，
也已回退。当前 stream 数量和 routed TP8 性能均未因这些实验改善。
单 wave 64-thread 的 288-wide activation quantization 保持输出 ID 不变，但吞吐仅为
30.41 token/s，也已回退。

### 2026-12-25 按 gfx936 现有 MoE 实现修正 Routed TP8

Routed TP8 现在以 `gfx936/moe.hip` 的 288 通道 TP shard、`project` 投影 helper、量化方式和
per-route mailbox 输出契约为准，没有采用文章中的 256/320 权重轮换。修正 Gate/Up 的通道索引后，
gfx936 K2 扩展重新编译通过，关闭 MTP 的 BS1 16→2 端到端 smoke 请求 `complete=true`，测得
decode 11.29 token/s。结果文件为 `bench_results/deepseek_v41_existing_moe_tp8_tiesaway_20261225i/`。
该请求只有 1 次计时，只用于确认路径可运行，不作为性能对比。
同输入 EP8 smoke 为 24.88 token/s，输出 ID 为 `[223, 18]`，TP8 为 `[223, 27595]`，因此当前
TP8 仍未通过逐 token 数值一致性验收。

### 2026-12-26 Routed TP8 优化前六档性能

固定 MTP 接受长度 4（接受率 60%）、关闭 Graph、Peer K1、QKV TP8、Engram WKV TP8、Shared
Expert TP8 和 Greedy Head，输出 16 个 token，每档 1 次计时。Routed TP8 和 EP8 使用相同输入、
相同启动参数，Routed TP8 每档单独启动进程以避免释放 EP 权重后影响后续原生 prefill。

| 输入 | Routed TP8 decode | EP8 decode | Routed / EP8 | Routed 结果 |
| ---: | ---: | ---: | ---: | --- |
| 128 | 49.12 | 115.95 | 42.4% | `bench_results/deepseek_v41_routed_tp8_current_128_20261225m/` |
| 512 | 52.62 | 141.37 | 37.2% | `bench_results/deepseek_v41_routed_tp8_current_512_20261225m/` |
| 4,096 | 55.60 | 139.16 | 40.0% | `bench_results/deepseek_v41_routed_tp8_current_4096_20261225m/` |
| 51,200 | 57.12 | 138.03 | 41.4% | `bench_results/deepseek_v41_routed_tp8_current_51200_20261225m/` |
| 65,536 | 55.93 | 136.54 | 41.0% | `bench_results/deepseek_v41_routed_tp8_current_65536_20261225m/` |
| 131,072 | 56.11 | 126.95 | 44.2% | `bench_results/deepseek_v41_routed_tp8_current_131072_20261225m/` |

EP8 六档结果为 `bench_results/deepseek_v41_ep8_current_matrix_20261226n/`。该轮 Routed TP8
比同配置 EP8 慢约 55.8%～62.8%。旧版 TP8 的阶段标记有偏移，对应的 per-CU profile 为
`profiles/deepseek_v41_routed_tp8_current_profile_20261226c/deepseek_v41_serving_per_cu.pftrace`，
原始 HIP trace 为同目录下的 `serving.pftrace`。

2026-12-12～23 BS1 贪心解码推荐 **MTP 开 / Graph 开**。主表按 60% 模拟接受率测得六档吞吐为 **165.65～188.47 token/s**，比 12 月 22 日原版提高 **5.00%～8.18%**，比原生 BS1 提高 **26.85%～37.35%**。自然接受率下运行 `python3 bench_deepseek_v41.py --graph`，不设置 `SGLANG_SIMULATE_ACC_LEN`。

12 月 22 日的六行采用 12 月 23 日的复测数据。四种组合均启用 Peer K1、QKV TP8、Engram WKV TP8、Shared Expert TP8 和词表并行 Greedy Head，路由专家保持 EP8。普通解码每步处理 1 行，DSpark 目标验证每步处理 6 行。每张卡每步执行 40 对 K1/K2。`--graph` 分别回放目标层和 Greedy Head 的本地 HIP Graph，页表准备、草稿模型和接受判断在图外执行。SGLang Graph 保持关闭。
两列相对原生增幅均以 [12 月 17 日原生 BS1 MTP + Graph](bench_results/deepseek_v41_bs1_acc60_20261217_1109/native/results.json) 为基线，分别比较 monokernel 在 MTP 开启时关闭和开启 Graph 的吞吐。备注对比同档 [12 月 22 日原版 MTP + Graph](bench_results/deepseek_v41_shared_expert_tp8_matrix_20261223/acc4_graph/results.json) 的吞吐。

MTP 接受率固定为 60% 时，开启 Graph 的前三档吞吐均值比关闭时低 0.06%～0.34%，后三档高 1.30%～2.65%。关闭 Graph 时，后三档各有一轮耗时较长，三轮中位数依次为 169.12、168.91、165.86 token/s。这三档的均值均按完整三轮计算。

本轮计入主表的 24 个组合均使用 `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1`。72 次计时请求的输出 ID 均与原版相同。Graph 开关对照中，普通解码 18/18 对、MTP 18/18 对输出 ID 逐 token 一致，MTP 验证轮数和接受数也一致。与原生 BS1 相比，MTP + Graph 有 3/18 对输出 ID 完全一致（128 档），相对原生的增幅仅衡量吞吐。

MTP 关 / Graph 开在 65,536 档预填充时中断，rank 0 调度进程退出，原因未确认。前四档保留完整结果。[首次补测](bench_results/deepseek_v41_unified_matrix_20261223/off_graph_tail/results.json)的 65,536 和 131,072 档分别为 51.99 和 62.29 token/s，最长 token 间隔达 198 毫秒，服务退出后卡 0 仍有计算负载。主表采用八卡空闲后两档整组复测的结果，代码、配置和权重缓存保持一致。

[MTP 开 / Graph 开](bench_results/deepseek_v41_unified_matrix_20261223/acc4_graph/results.json) · [MTP 开 / Graph 关](bench_results/deepseek_v41_unified_matrix_20261223/acc4_eager/results.json) · [MTP 关 / Graph 开（前四档）](bench_results/deepseek_v41_unified_matrix_20261223/off_graph/results.json) · [MTP 关 / Graph 开（后两档）](bench_results/deepseek_v41_unified_matrix_20261223/off_graph_recheck/results.json) · [MTP 关 / Graph 关](bench_results/deepseek_v41_unified_matrix_20261223/off_eager/results.json)

[MTP + Graph 八卡 profile](profiles/deepseek_v41_unified_20261223/acc4_graph_u3_profile/deepseek_v41_serving_per_cu.pftrace) · [MTP 开 / Graph 关八卡 profile](profiles/deepseek_v41_unified_20261223/acc4_eager_u3_profile/deepseek_v41_serving_per_cu.pftrace)


2026-12-19～20 在 gfx936 八卡上复测了 6 档输入。固定 MTP 接受率为 60% 时，monokernel 开启目标层 Graph 的 BS1 decode 吞吐为 **159.00～179.61 token/s**，比 12 月 17 日的原生 SGLang BS1 基线高 **21.76%～30.89%**。关闭 MTP 后，开启目标层 Graph 的吞吐为 **62.52～66.60 token/s**。

2026-12-17 固定 MTP 接受率为 60% 时，启用目标层 Graph 的 monokernel 在 6 档输入下的 BS1 decode 吞吐比原生 SGLang 高 **13.99%～21.54%**。输入 512 和 131,072 个 token 时，吞吐分别为 **157.06** 和 **148.85 token/s**。

12 月 17 日的测试中，同一输入长度下，三种 BS1 模式使用相同的输入 token。每个请求验证 16 轮，80 个草稿 token 中接受 48 个。monokernel 开关 Graph 的 18 对计时请求输出逐 token 一致。与原生 SGLang 对比时，仅 128 档输出完全一致，表中加速比只衡量固定接受率下的吞吐。

12 月 19～20 日复测使用 `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1`。每档输入哈希与原生基线一致。关闭 MTP 和固定接受率两种模式下，Graph 开关各有 18 对计时请求，输出 ID 均逐 token 一致。相对原生的两项增幅仅比较开启 MTP、固定接受率时的吞吐。

[本轮原始数据](bench_results/deepseek_v41_matrix_20261219_2054/)中，`off` 表示关闭 MTP，`acc4` 表示固定接受率，`eager` 和 `graph` 分别表示关闭和开启目标层 Graph。`acc4_graph` 在最长输入预填充时中断，前五档均已有完整的三次计时，131,072 档单独在 `acc4_graph_tail` 复测。前五档使用按 rank 切分的权重缓存，续跑从原始 checkpoint 加载，加载时间不计入吞吐。

### 2026-12-19～20 自然接受率下的 Graph 对照

不设置 `SGLANG_SIMULATE_ACC_LEN`，其余条件与主表相同。每档预热 2 次、计时 3 次，输出 64 个 token。Graph 开关的 18 对请求输出 ID、验证轮数和接受的草稿 token 数均一致。增幅以同档自然接受率下关闭 Graph 的吞吐为基准。

| 输入 | 每请求验证轮数 | 草稿接受率 | 平均接受长度 | Graph 关（token/s） | Graph 开（token/s） | Graph 增幅 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 25 | 34.40% | 2.56 | 101.77 | 111.85 | +9.91% |
| 512 | 33 | 18.18% | 1.94 | 74.78 | 80.27 | +7.35% |
| 4,096 | 19 | 48.42% | 3.37 | 128.62 | 138.42 | +7.62% |
| 51,200 | 24 | 34.17% | 2.67 | 99.60 | 107.39 | +7.82% |
| 65,536 | 17 | 58.82% | 3.76 | 140.70 | 151.33 | +7.56% |
| 131,072 | 20 | 43.00% | 3.20 | 117.90 | 127.45 | +8.10% |

原始数据见 [Graph 关](bench_results/deepseek_v41_matrix_20261219_2054/natural_eager/results.json)和 [Graph 开](bench_results/deepseek_v41_matrix_20261219_2054/natural_graph/results.json)。

### 2026-12-19 单独复测记录（未计入本轮均值）

BS1 开启目标层 Graph，每个请求输出 64 个 token。自然接受率由模型实际生成结果决定。固定接受率用于比较相同验证工作量下的性能。

| 输入 | MTP 模式 | 计时轮数 | 每请求验证轮数 | 草稿接受率 | 平均接受长度 | TPOT（ms） | Decode（token/s） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 自然 | 3 | 33 | 18.18% | 1.94 | 12.45 | 80.34 |
| 512 | 固定 | 3 | 16 | 60.00% | 4.00 | 5.93 | 168.61 |
| 4,096 | 自然 | 4 | 19 | 48.42% | 3.37 | 7.22 | 138.55 |
| 4,096 | 固定 | 8 | 16 | 60.00% | 4.00 | 6.05 | 165.36 |

512 档采用最新的[自然接受率复测](bench_results/deepseek_v41_full_k2_20261219_194915/results.json)和[固定接受率复测](bench_results/deepseek_v41_full_k2_20261219_195514/results.json)。4,096 档及关闭 MTP 的数据来自[同日优化对照](bench_results/deepseek_v41_opt_20261219/)。
