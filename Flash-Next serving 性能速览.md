# Qwen3.8-Flash-Next BF16：serving 性能速览

从 `Flash-Next 性能对比.md` 抽出的三张核心表 + 两套原生（native）SGLang 启动命令，便于快速对照。完整口径、坑与精度结论见原文。

> **⚠ 两套 native 是不同技术栈，不要跨栈比。** 表一/表三是 **FP8 KV + aiter**（官方 CSV 配置，context 40960，radix/overlap 开）；表二是 **BF16 KV + Triton**（与 mono 同栈，context 200000，radix/overlap 关）。表三专门量化这两套 native 的差距。

---

## 表一：官方配置 native serving 矩阵（no-MTP，bs1–3，11-23）

纯原生 SGLang（不含 monokernel），官方 `qwen3.8-flash-next-bf16-bw1000.CSV` 配置：**FP8(e5m2) KV + aiter MoE + aiter all-reduce、decode Graph（捕获 bs1–3 不 padding）、context 40960、radix/overlap 开、关 MTP**。`sglang.bench_serving` 并发压测，num-prompts = 4×bs，seed 42。数据 `bench_results/20261123_085025_native_graph_nomtp_matrix/`。

**TPOT 每 token、不受波数影响可比；out tok/s / 总 tok/s / mean TTFT 受波次排队影响**（bs3 长输入 in≥2048 并发只到 ~2.8、TTFT 被排队拉长，这些格只看 TPOT）。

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

**要点**：bs≤3 decode 近似白送——TPOT 几乎不随 batch 变（512→1024：bs1 25.8 / bs2 26.3 / bs3 27.3 ms），输出吞吐近乎线性翻倍。只有长输入 × bs3（in≥2048）并发吃不满（~2.8），吞吐回落到 bs2 水平。

### 官方 CSV 参考：并发扫描（4096→1024，**MTP/EAGLE 开**，1×8）

来自官方 `qwen3.8-flash-next-bf16-bw1000.CSV`（Intel Xeon 8468V + BW1000，TP8，EAGLE steps3/topk1/draft4，`--ple-offload-embedding --numa-node 3`），固定 **输入 4096 / 输出 1024**，扫并发。**注意这与上面 no-MTP 矩阵是不同口径：本表 MTP 开、且并发远超本仓库测的 bs≤3**，TPOT 随并发显著上升、TPOT×out tok 与本机 bs3 那格不可直接并列。

| 并发数 | 平均 TPOT ms | 生成 tok/s | 总 tok/s |
|---:|---:|---:|---:|
| 3 | 60.59 | 32.94 | 164.71 |
| 5 | 65.78 | 54.67 | 273.34 |
| 6 | 66.31 | 65.90 | 329.52 |
| 7 | 77.75 | 64.14 | 320.68 |
| 8 | 74.53 | 62.69 | 313.46 |
| 14 | 85.98 | 83.61 | 418.04 |
| 18 | 86.11 | 133.42 | 667.09 |
| 20 | 89.59 | 142.20 | 710.98 |
| 22 | 94.65 | 145.09 | 725.43 |
| 24 | 96.35 | 137.11 | 685.53 |
| 26 | 104.11 | 137.07 | 685.34 |
| 28 | 108.76 | 130.39 | 651.97 |
| 30 | 110.56 | 134.38 | 671.89 |
| 32 | 107.25 | 149.89 | 749.45 |
| 40 | 132.74 | 117.97 | 589.85 |
| 44 | 142.72 | 156.42 | 782.11 |
| 47 | 146.77 | 151.89 | 759.46 |
| 48 | 129.09 | 147.06 | 735.28 |
| 49 | 130.05 | 172.10 | 860.50 |
| 50 | 146.19 | 161.38 | 806.90 |

并发 3 那格（TPOT 60.59 / 生成 32.94 tok/s）即本机对标用的官方参考点。

---

## 表二：单 batch BF16 栈 decode 模式矩阵（bs=1，11-23）

把表一的 FP8/aiter 栈换回 **mono 用的 BF16 KV + Triton attention/MoE 栈**（KV BF16、Triton MoE、overlap/radix **关**、context **200000**、PLE embedding 留 GPU），bs=1 下排 decode 三开关矩阵，`run_bs1_api_matrix.sh` + `sglang.bench_serving`（num-prompts=4、`--max-concurrency 1`）。数据 `bench_results/20261123_153006_bs1_api_matrix/`。

- **mode**：mono（`SGLANG_AMD_FLASH_NEXT_0518=1`）/ native（=0）
- **MTP**：开（EAGLE steps3/topk1/draft4）/ 关
- **Graph**：decode graph 开 / 关（`MTP 开 × Graph 关` 按要求未测，共 6 格）

> **口径警告：context=200000。** 原生 decode 耗时随**分配**的 KV 大小增长，mono 只随实际序列长度走，所以 `native·关Graph` 被放大到 ~240 ms（AGENTS 记录的"128k server 上 native 460–583 ms"同理），**不是 native 正常速度**。同栈、同 context、同看 TPOT 时六列之间可比；要看 native 真实速度请用表一（FP8 配置）。

### TPOT（ms，每列加粗为该格最快）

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

**要点（graph-ON 为主）**：
- **关 MTP：mono 略胜 native**（mono·Graph 33–42 ms vs native·Graph 44–48 ms）。
- **开 MTP：native 反超 mono**（native·MTP 16–27 ms vs mono·MTP 22–42 ms）。两者 accept 相同（2.4–3.2），差距来自 mono fused-verify kernel 的额外开销；mono·MTP 在长输入（2048/4096→512/1024）最吃亏。
- **取优组合**：关 MTP 用 mono，开 MTP 用 native。

---

## 表三：两套 native 的差距（BF16 栈 vs FP8 官方配置，bs=1，11-23）

表二里的 native（BF16 KV + Triton + context 200000 + radix/overlap 关）与表一的 native（FP8 e5m2 KV + aiter MoE + aiter all-reduce + context 40960 + radix/overlap 开）是**两个不同配置**的同 bs=1 native。差异来自下表五项，**未逐项拆开**：

| 差异项 | BF16 栈 native（表二） | 官方配置 native（表一） | 影响 |
|---|---|---|---|
| KV cache dtype | **bf16** | **fp8_e5m2** | FP8 KV 减半带宽，长上下文读 KV 收益最大 |
| MoE backend | **triton** | **aiter** | aiter 是 ROCm 上优化的 MoE 内核 |
| all-reduce | 默认 NCCL | **`SGLANG_USE_AITER_AR=1`** | aiter 融合 all-reduce |
| overlap / radix | **都关**（mono 契约） | 都开 | radix 对合成 random-ids 无共享 prefix，影响小；overlap 让 prefill/decode 互叠 |
| context length | **200000** | 40960 | **关键嫌疑**：BF16 栈 native 慢的最大单一因素 |

**双 native TPOT 对比（bs=1、ms）**：

| 输入→输出 | 官方 native·Graph（FP8） | BF16 native·Graph | 慢化 | 官方 native·MTP+Graph | BF16 native·MTP+Graph | 慢化 |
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

**结论**：
- 关 MTP：BF16 native 比 FP8 native 稳定**慢 ~1.7–1.8×**，且不随 input_len 增长——更像固定/带宽无关部分开销差（FP8 KV 减半 + aiter MoE 可贡献此量级），但 200000 vs 40960 的 context 也贡献了 eager 那一大截。
- 开 MTP：BF16 native 慢 1.33–2.12×、波动大；draft + verify 的固定开销两边都被放大，差异不如关 MTP 干净。
- **表二内 mono vs native 的比较仍有效**（同 BF16 栈、同 context），只是别拿表二的 native 当绝对吞吐基线——看 native 真实速度用表一（FP8）。

---

## 两套 native 的 SGLang 启动命令

### 1. 官方配置 native（FP8 KV + aiter，表一 / 表三右，`launch_qwen_flash_next_api_b3_official.sh`）

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_GRAPH_ACCUMULATE_DISPATCH=0        # decode graph 必需，且在 HIP init 之前
export SGLANG_USE_FUSED_TOPK_SOFTMAX=0        # 官方 CSV 为 1；本机 fused top-k 选错专家，改 0
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_AITER_AR=1                   # aiter all-reduce（与 CSV 对齐）
export SGLANG_ROCM_USE_AITER_MOE=1            # aiter MoE（与 CSV 对齐）
export W8A8_SUPPORT_METHODS=3                  # 与 CSV 对齐
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export OMP_NUM_THREADS=8

python -m sglang.launch_server \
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
# MTP（默认关）：ENABLE_MTP=1 追加
#   --speculative-algorithm EAGLE --speculative-num-steps 3 \
#   --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
#   --speculative-moe-runner-backend aiter
# 与 CSV 的 3 处刻意偏离：FUSED_TOPK=0；不加 --numa-node（node0 会 OOM）；PLE 留 GPU（--no-ple-offload-embedding）。
```

### 2. BF16 栈 native（mono 同栈，表二 / 表三左，`launch_qwen_flash_next_api.sh`，`MONO_MTP`/`SGLANG_AMD_FLASH_NEXT_0518` 控制）

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export SGLANG_USE_FUSED_TOPK_SOFTMAX=0
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export OMP_NUM_THREADS=8

SGLANG_AMD_FLASH_NEXT_0518=0 \
python -m sglang.launch_server \
  --model-path .../Qwen--Qwen3.8-Flash-Next/snapshots/master \
  --served-model-name Qwen3.8-Flash-Next --host 127.0.0.1 --port 30160 \
  --tp-size 8 --dtype bfloat16 \
  --weight-loader-disable-mmap \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --language-model-only --no-ple-offload-embedding \
  --attention-backend triton --moe-runner-backend triton \
  --kv-cache-dtype bfloat16 --page-size 64 \
  --mamba-radix-cache-strategy extra_buffer \
  --context-length 200000 --chunked-prefill-size 4096 \
  --max-running-requests 3 --max-mamba-cache-size 6 \
  --max-total-tokens 200000 --mem-fraction-static 0.90 \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 3 \
  --cuda-graph-bs-decode 1 2 3 --disable-cuda-graph-padding \
  --cuda-graph-backend-prefill disabled \
  --disable-overlap-schedule --disable-radix-cache \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
# MONO_MTP=1 追加同上的 EAGLE 5 参数（mono 还要 SGLANG_AMD_FLASH_SPEC_VERIFY=1 才走 fused verify）。
```

### 两套 native 的关键差异一览

| 项 | 官方配置（`..._b3_official.sh`） | BF16 栈（`..._api.sh`） |
|---|---|---|
| `--kv-cache-dtype` | `fp8_e5m2` | `bfloat16` |
| `--moe-runner-backend` | `aiter` | `triton` |
| `SGLANG_USE_AITER_AR` / `SGLANG_ROCM_USE_AITER_MOE` | 1 / 1 | 未设 |
| `--context-length` | 40960 | 200000 |
| overlap / radix | 默认开 | `--disable-overlap-schedule --disable-radix-cache` |
| `--max-mamba-cache-size` | 15 | 6 |
| runtime | 纯原生 | 可切 mono（`SGLANG_AMD_FLASH_NEXT_0518`） |
