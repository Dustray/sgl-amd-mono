# SGLang-AMD-Mono

> 原生与 Monokernel 的完整推理时间线、八卡 GPU / CPU 详细算子及 Perfetto 文件采集见 [PROFILING.md](PROFILING.md)。

> 本地 SGLang 0.5.18 / gfx936 开发分支的源码基线、改动清单和升级流程见 [LOCAL_DEVELOPMENT.md](LOCAL_DEVELOPMENT.md)。Qwen 27B 实现位于 [sgl_amd_mono/qwen38_27b/](sgl_amd_mono/qwen38_27b/README.md)，旧版接口桥接位于 `compat/sglang0518/`；本机 TP1、BF16、gfx936/80 CU、batch 1/2 的完整 decode 路径已接入，每步 129 次发射。验收记录绑定源码和环境，实际配置与结果见 [接入进度](Qwen3.8-27B%20正式融合接入进度.md)。本地实现采用 DTK HIP；2026-11-06 已完成同卡 18 组[性能实测](Qwen3.8-27B%20原生与Monokernel性能对比.md)，当前配置下 Monokernel 端到端耗时为原生的 2.89–12.10 倍，尚未获得加速。

> 本机 BF16 Flash-Next 的原生记录见 [启动验证](Qwen3.8-Flash-Next%20启动验证.md)。本地 TP8 / gfx936 Monokernel 新实现、99-launch decode 路径、启动方式和实际验收结果见 [接入进度](Qwen3.8-Flash-Next%20TP8%20gfx936%20Monokernel%20接入进度.md)，计算代码位于 [模型 gfx936 目录](sgl_amd_mono/qwen38_flash_next/gfx936/README.md)。2026-11-06 的 batch 1、512→64 [实测](testresult.md)中，端到端 / decode 加速比分别为 2.015× / 2.105×；后续 [正确性补测](Qwen3.8-Flash-Next%20正确性验证.md)的 13 个标准答案通过，但 512→64 严格逐步数值验收未通过，完整等价性尚未成立，其余 batch / 长度尚未形成性能结论。

> 最新 [完整精度验收](Qwen3.8-Flash-Next%20完整精度验收.md)已测完 batch 1/2 的 7 个长度组合、472 个融合 decode forward，全部保留原有门槛，完整精度未通过。HC 最后混合的舍入差异已在固定输入下定位；长输入还有原生参考重复不一致。报告另列独立确定性基线和默认原生输出对照。历史性能数值不代表当前源码通过精度验收后的性能。

AMD monokernels for [SGLang](https://github.com/sgl-project/sglang). For each
model it covers, this package runs the small-batch decode and verify steps as
persistent kernels that run most of a decoder layer (its attention, its
mixture-of-experts block and both tensor-parallel all-reduces) in one or two
launches, instead of op by op.

The package is an SGLang
[general plugin](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/plugin.mdx).
Start SGLang with `--enable-amd-monokernel` and it checks the setup at startup,
builds the kernels after the model loads, and runs the covered steps with them;
every other step runs SGLang's own code. Without the flag, SGLang runs untouched.

> **Experimental:** the kernels, the models and setups they cover, and the switch
> may change.

## Supported models

| Model | GPU | Tensor parallel | Covered steps | Details |
| --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | MI350X, MI355X | 2; 4 | Decode, DSpark target verify and draft | [deepseek_v41](sgl_amd_mono/deepseek_v41/spec.py) |
| GLM-5.3-Flash | MI355X | 2; 4; 8 | Decode and MTP target verify | [glm53_flash](sgl_amd_mono/glm53_flash/spec.py) |
| GLM-5.3, GLM-5.2 (bf16 or MXFP4) | MI355X | 4; 8; 2 (MXFP4 only) | Decode, MTP target verify and NextN draft | [glm53](sgl_amd_mono/glm53/README.md) |
| Kimi-K3.1 | MI350X, MI355X | 8 | DSpark and DFLASH target verify | [kimi_k31](sgl_amd_mono/kimi_k31/spec.py) |
| MiniMax-M3.1-Flash | MI350X | 4 | Decode and DSpark target verify (o_proj and the FFN of the sparse layers) | [minimax_m31](sgl_amd_mono/minimax_m31/spec.py) |
| Qwen3.5-397B-A17B-FP8 | MI355X | 4; 8 (MTP verify: 4) | Decode and MTP target verify | [qwen35_a17b](sgl_amd_mono/qwen35_a17b/README.md) |
| Qwen3.8-2.4T-A95B (MXFP4) | MI355X | 8 | Decode and NEXTN target verify | [qwen38_a95b_mxfp4](sgl_amd_mono/qwen38_a95b_mxfp4/README.md) |
| Qwen3.8-Flash-Next (MXFP4) | MI355X | 1 | NEXTN target verify and MTP draft | [qwen38_flash_next](sgl_amd_mono/qwen38_flash_next/README.md) |
| Qwen4-35B-A3B (BF16) | MI355X | 1 | EAGLE target verify of up to 6 requests | [qwen4_35b_a3b](sgl_amd_mono/qwen4_35b_a3b/README.md) |
| Muse Spark (MXFP4) | gfx950, gfx1250 | 8 | DFlash2 target verify and draft; no serving recipe yet | [muse_spark](sgl_amd_mono/muse_spark/spec.py) |

MI350X and MI355X are gfx950. The details give the exact row widths, the launches
and what each was validated on. DeepSeek-V4-Pro and Kimi-K3 are still in the
tree but deprecated: their successors above replaced them, and CI runs them only
on request.

## Installation

Use SGLang's ROCm image, which provides SGLang, FlyDSL and AITER. The package
needs an SGLang with the monokernel plugin interface
(`sglang.kernels.plugin_kernels.amd`); the DeepSeek-V4.1-Flash step glue also
builds HIP C++ at first use, so it needs `hipcc` and `ninja`. Then:

```bash
git clone https://github.com/sgl-project/sgl-amd-mono.git
cd sgl-amd-mono
pip install -e .
```

## Quick start

DeepSeek-V4.1-Flash on 4 x MI355X:

```bash
SGLANG_USE_AITER=1 AITER_BF16_FP8_MOE_BOUND=0 \
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash \
  --tp 4 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --fp8-gemm-backend aiter \
  --enforce-shared-experts-fusion \
  --enable-amd-monokernel
```

Each model's launch flags are its recipe under `test/e2e/` (`<model>_server.py`),
the server its serving tests and CI run. An unsupported setup stops the server
at startup and names every reason. For PD disaggregation, enable the monokernels
on the decode server only.

## Repository structure

```text
sgl-amd-mono/
├── sgl_amd_mono/
│   ├── __init__.py    # registers each model's spec with SGLang
│   ├── common/        # HIP device runtime: guarded waits, epochs, peer memory
│   └── <model>/       # one package per model: spec, forward, check, <isa>/ kernels
├── scripts/ci/        # the AMD PR test and nightly
└── test/
    ├── unit/          # CPU tests: the specs and the SGLang interface contract
    ├── kernels/       # GPU tests: each launch against SGLang's reference ops
    └── e2e/           # GPU tests and the serving recipes
```

## Contributing

Read [AGENTS.md](AGENTS.md): the dev guide (what belongs in this repository and
how to write it), the contribution guide (the flow with SGLang and the PR) and
the CI test guide (unit, kernel and serving tests and the comparison protocol).
[scripts/ci/README.md](scripts/ci/README.md) describes the AMD PR test and the
nightly.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
