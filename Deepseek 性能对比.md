# DeepSeek V4.1 Flash INT4 性能对比

## 测试条件

- SGLang 0.5.18
- TP8/DP8/EP8
- 262144 Token Context
- BS1 路由到 DP rank 0。原生 BS8 每轮并发 8 个请求，DP rank 0–7 各处理 1 个请求
- DSpark 的 block size 为 5。主表的 MTP 开启项通过 `SGLANG_SIMULATE_ACC_LEN=4` 模拟每轮接受 3 个草稿 token，另输出 1 个目标 token
- 各组串行运行，rank 0 使用相同的输入 token。关闭前缀缓存，每档预热 2 轮，默认计时 3 轮，其他轮数见表中备注，每个请求固定输出 64 个 token
- 表中为整机 decode 总吞吐量（token/s），取计时轮次的算术均值。BS8 每轮扣除各请求的首个 token 后，共计 504 个 token，除以该轮最早首 token 到最晚末 token 的时间差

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

## 测试历史说明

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
