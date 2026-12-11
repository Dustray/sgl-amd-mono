# AGENTS.md — working notes for AI agents

This file is for coding agents. The human-facing performance summary is `Flash-Next 性能对比.md`. Keep exactly these two docs; put new findings here, not in new md files.

## Current focus

**New user request (2026-11-30): begin GLM-5.3-Flash adaptation to gfx936**, using
`/public/home/panyq/yiny/modelscope/models/ZhipuAI--GLM-5.3-Flash/snapshots/master/`.
Initial bring-up is TP8, text only, no MTP. Qwen3.8-Flash-Next remains the existing
BF16 TP8 reference; its notes below do not describe GLM's quantization or architecture.
Qwen3.8-27B and other upstream gfx950 models remain out of scope.
User working preference: run the relevant tests immediately after edits, fix failures
directly and rerun the affected checks; do not stop to ask whether to test or repair.

## Qwen gfx936 real-input decode benchmark (2026-12-05)

- The same-Qwen BF16 TP8 batch-1 comparison uses full decode graph and
  MTP off. Native uses the installed default Triton MoE configuration.
  Both paths use BF16 KV, 4096-token prefill chunks, radix off and overlap
  off. Prompts are tokenized repository code excerpts with per-case SHA256.
  The short matrix has 16 shapes from 512→64 through 8192→8192 and a
  32768-token context and KV pool. Mono throughput is 2.31–2.45× native.
  P99 inter-token latency is 55.3–56.8% lower.
- With the 262144-token context and KV pool, 8192→16384 measures 48.06 /
  21.01 tok/s and P99 22.65 / 49.92 ms in mono/native order. 204800→256
  measures 35.02 / 20.58 tok/s and P99 30.28 / 49.92 ms. Its TTFT is
  33.35 / 33.41 s. Requests use ignore_eos to reach fixed lengths. The
  long-output case includes a separate shared pre-EOS window audit.
- Each side passed all 43 measured requests and 47,829 SSE inter-token
  samples. SGLang's graph counter sums eight ranks. The deltas match eight
  times the decode steps with zero eager steps in every request. Mono
  also passed all eight per-rank graph and 99-operator counter checks,
  graph/eager validation and serving shadow. All four starts saw eight
  idle cards. The services exited and all cards returned to idle. The
  comparison CSV/JSON, raw timings, prompts and hashes are under
  bench_results/qwen_real_decode_20261205/.

- **Matched MTP-on rerun (2026-12-05).** The same 18 real prompts,
  layouts, output caps and repeat counts ran with EAGLE 3 steps, top-k 1,
  4 verify rows, AITER draft MoE and capture for target verify, draft
  decode and draft extend. Short decode throughput is 1.13–1.38× native
  and SSE chunk-gap P99 is 18.1–22.0% lower. At a 262144-token context
  and KV pool, 8192→16384 measures 70.69 / 54.77 tok/s and chunk P99
  46.89 / 58.55 ms. 204800→256 measures 46.76 / 38.36 tok/s and chunk
  P99 52.33 / 62.18 ms. The percentile uses inter-chunk intervals.
  Each arm completed 43 measured requests, 16,179 / 16,039 target rounds, all
  on Graph. Each target round corresponds to one measured chunk gap.
  Mono passed eight-rank graph/eager bitwise checks and all 98 fused
  verify counter deltas. PLE verify stays on the native path. The
  full-model shadow at both context sizes recorded a non-reproducible
  native reference. Results, raw SSE events, hashes and matched off
  throughput are in bench_results/qwen_real_decode_mtp_20261205/.

- **50-length sweep at fixed output 512 (2026-12-05).** At context and
  BF16 KV capacity 262144, 50 exact repository-code input lengths cover
  512 through 204800 tokens. Each TP8 bs1 arm runs the same input IDs
  and fixed shuffled order, one timed request per length and separate
  warmups at 512/65536/204800. All 200 requests finish with 512 tokens
  before emitting EOS, no prefix hits, and 70,897 exact graph passes
  after the first token. Mono beats native at every point, 1.72–2.45×
  with MTP off and 1.18–1.39× with MTP on. At 204800, mono/native are
  34.92/20.28 tok/s off and 52.95/42.92 on. Native off varies from
  22.35 to 20.28 tok/s over the endpoints, while mono off moves from
  54.08 to 34.92. MTP-off P99 is measured over single-token SSE gaps.
  MTP-on P99 uses inter-chunk gaps, with committed tokens per verify
  and mean verify round time recorded separately. Both mono starts
  pass graph/eager equality on all eight ranks. The MTP-on full-model
  shadow has a non-reproducible native reference. Bench results, raw
  timestamps, chart and prompts are in bench_results/qwen_context_sweep_20261205/.

- **Novel versus frontend-code MTP (2026-12-05).** Same TP8 bs1 BF16
  stack, 262144 context and KV, full decode Graph and EAGLE 3/1/4.
  Two Chinese prompts each tokenize to 541 tokens and each prompt's
  IDs match exactly across modes. Two trials per cell permit EOS and
  cap output at 8192. Novel mono/native are 50.44/40.81 tok/s with
  40.68%/41.99% draft acceptance. Frontend is 82.76/64.31 tok/s with
  87.92%/86.31% draft acceptance. Mean round costs within each mode
  are close, at 44.01/43.94 ms in mono and 55.36/55.80 ms in native
  in novel/frontend order. The common 5349-token pre-EOS prefix
  shows the same throughput ranking. All four novel trials end
  naturally with eight chapter headings. Code samples hit the cap
  before closing HTML. The first frontend brief produced repetitive
  CSS during screening. Both measured arms use the revised brief.
  Both unchanged mono novel samples were retained after the clean
  restart. Failed starts under external GPU pressure allocated a
  smaller KV pool and produced no accepted trials. All 20,538 timed
  target rounds have exact graph counts, eight-rank mono graph/eager
  equality and no observed foreign GPU process during the trials.
  Mono's full-model shadow records an irreproducible native reference.
  Data and generated samples live in bench_results/qwen_mtp_tasks_20261205/.

- **Short 5×5 MTP-off supplement (2026-12-05).** TP8 bs1, Graph on,
  32768 context and BF16 KV pool. Inputs 512/1024/2048/4096/8162 cross
  outputs 64/128/256/512/1024. A single real repository-code prompt
  at each length serves all five outputs and both modes. Repeats
  are 3/3/2/2/2. Mono is 2.31–2.47× native, median 2.35×, with P99
  54.4–58.2% lower. Both arms complete 60 measured requests and
  20,740 exact graph passes with no omitted token gaps. All eight
  mono ranks pass eager/graph equality and serving shadow. Artifacts
  are under bench_results/qwen_short_grid_20261205/.

- **Matched short 5×5 MTP-on supplement (2026-12-05).** The same prompts,
  shapes, repeats, 32768 context and BF16 KV pool ran with EAGLE 3/1/4
  and full decode graph. Mono is 1.15–1.33× native, median 1.25×, and
  SSE chunk P99 is 18.0–22.7% lower. Enabling MTP increases throughput
  in every cell on both arms. Per-cell median on/off is 1.15× mono and
  2.20× native. Both arms complete 60 requests, 8,169/8,029 exact
  graph verify passes with one SSE gap per round. Mono passes all
  eight graph/eager comparisons and its native full-model shadow
  reference remains non-reproducible. The paired MTP CSV and JSON
  are under bench_results/qwen_short_grid_20261205/.

## Qwen gfx936 Mono-only replay (2026-12-08)

The request-time snapshot is 20088df plus staged GDN and Post sources.
The nine Dec-05 real-input suites replay 188 cases and 310 timed requests
on the new Mono build. Profile and historical native runs remain archived.
The four context/MTP settings share one serving process per setting and
keep workload warmups, seeds, input IDs, budgets and repeats. Candidate
binaries agree across all four starts (Post SHA256 b1de8ed9bc60...).
All 138,449 timed rounds pass the eight-rank graph and operator-counter
audits, with every latency interval accounted for. GPU contention samples
were discarded and affected requests retried.

MTP-off case-median throughput gains are 24.5% for the 16-shape short
suite, 27.4% for 5x5, 21.6% for real long inputs/outputs, and 21.5%
for the length sweep. MTP-on gains are 7.0%, 8.2%, 14.1%, and 8.7% for
those suites, and 3.7% for the novel/frontend pair. All 93 off cases and
88 of 95 on cases improve. The largest on decline is 4096→4096,
where the mean verify round falls 44.34→42.64 ms and output per round
falls 3.24→2.99 tokens. New off shadow passes. Both new on runs keep
a non-reproducible native shadow reference. Graph/eager equality passes
on all eight ranks in every setting. Raw results, loaded binaries, the
new/old Mono and archived Native CSV, and updated context sweep chart
are in bench_results/qwen_mono_rerun_20261208/.

## DeepSeek V4.1 Flash channel INT4 decode on gfx938 (2026-12-07)

- The checkpoint is `/dsv41flash/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8`.
  SGLang `0.5.18+dtk2604.torch2110.2610221917.gb9d951.dpskv4` loads it
  with compressed-tensors and the HCU W4A8 Triton MoE path on 8 × gfx938.
  The text-only launch overrides `vision_n_layers=0` and
  `max_position_embeddings=4096` and serves a 4096 context with FP8 KV
  and an 8192-token pool. Both Engram tables are on GPU. The eight ranks
  load in 69m28s cold over the 1 Gb/s NFS link. The 48/48 shard progress
  line precedes completion of the asynchronous weight copies.
- TP8 batch 1, 512 fixed random input IDs (seed 42), 128 forced output
  tokens, full decode Graph, DSPARK off, radix and overlap off. One warmup
  and five measured requests average 21.92 decode tok/s, 45.63 ms TPOT
  and 593.29 ms TTFT. P99 inter-token latency is 47.06 ms over 635 timed
  gaps. All eight ranks report 762 graph decodes including warmup and
  zero eager decodes. Two English and two Chinese chat smoke requests
  pass. The five greedy synthetic-input requests yield four distinct
  output sequences. The launch command, raw timings, metrics and smoke
  results are under `bench_results/dsv41_int4_w4a8_tp8_decode_20261207_175842/`.
- The matched DSPARK block-size-5 run preserves the input IDs and serving
  limits. Its bundled compressed-tensors draft averages 32.81 decode tok/s
  (1.50× the off run), 32.10 ms TPOT and 609.08 ms TTFT. Repeats range
  20.52–39.09 tok/s with 35.30% weighted draft acceptance and 2.71
  committed tokens per round. P99 SSE chunk gap is 111.13 ms over 234
  intervals. All 234 measured and 55 warmup verify rounds are on Graph
  on each rank. The same four chat smoke requests pass. Evidence is in
  the run's `dspark/` directory.

## DeepSeek V4.1 Flash real-code decode sweep on gfx938 (2026-12-08)

- Channel INT4 W4A8 TP8 batch 1. The text-only SGLang launch uses 262144
  context and FP8 KV capacity, configured 4096-token prefill chunks,
  full decode Graph, radix and overlap off. Both arms use the same exact
  repository source token IDs and input SHA256 values. Each arm measures
  one request per shape after short and 8K prefill warmups.
- The full short grid crosses 512/1024/2048/4096/8192 input and output
  tokens. DSPARK off runs at 20.57–21.81 tok/s. DSPARK block size 5
  runs at 43.20–63.58 tok/s, 2.00–2.94× with median 2.55×.
  At 8192→8192 throughput is 21.65/58.42 tok/s, TPOT is 46.20/17.12 ms
  and TTFT is 4.34/4.35 s in off/on order. Its shared 1687-token
  pre-EOS window gives 21.61/50.01 tok/s.
- The six long inputs span 16384 through 261120 with 512 output tokens.
  Off/on decode runs at 19.76–20.35/36.71–50.13 tok/s. At 204800
  the measured pairs are 19.76/43.33 tok/s and 127.58/119.70 s TTFT.
  At 261120 they are 19.88/36.71 tok/s and 168.08/159.79 s TTFT.
- All 62 measured requests return the exact output length with zero
  prefix hits. The eight ranks each report 82401 graph decode steps
  off and 16133 graph verify rounds on, with zero eager steps.
  Ten paired shapes emitted EOS early on at least one arm under
  ignore_eos. Their common pre-EOS throughput ratios are 2.27–2.65×.
  GPU telemetry records one foreign CU activity sample per arm. The
  off sample occurred during 8192→8192 decode at a local 21.66 tok/s.
  The on sample occurred during 204800→512 prefill. Both services
  exited. Raw requests, comparison CSV and audits are under
  `bench_results/dsv41_int4_w4a8_tp8_matrix_20261207_223641/`.

## DeepSeek V4.1 Flash DP8 EP8 with DSPARK on gfx938 (2026-12-08)

- On eight BW1101 cards, use a TP world size of 8 with attention DP 8
  (attention TP 1), EP8 and DP LM head. The target and bundled
  compressed-tensors draft use DeepEP auto and DeepGEMM W4A8 with
  static DSPARK block-size-5 verification. Context and per-rank FP8 KV
  capacity are 262144. The requested 32768 prefill chunk resolves to
  4096 per attention rank.
- Both W4A8 HIPC options share the normal and masked packed weights
  and preserve the model's SwiGLU limit. The two-layout attempt OOMs.
  The runtime compatibility module in the run directory adapts the
  SGLang masked HIPC custom op to return the Tensor that DeepGEMM
  writes. The installed DeepGEMM version returns tile metadata.
  The adapter passes a gfx938 eager and Graph test at the target
  gate/up dimensions. The final launch uses a 32-token low-latency
  dispatch limit and captures local batches 1 and 2. The 256-token
  attempt recorded slow warmups and is archived separately.
- With the same code input IDs as the TP8 DSPARK sweep, single-request
  decode is 77.29 tok/s for 512→512, 89.86 for 8192→8192, and 53.21
  for 261120→512. The corresponding TP8 results were 49.29, 58.42
  and 36.71 tok/s. The shared 1687-token pre-EOS window for 8192→8192
  is 50.01/64.49 tok/s in TP8/DP8 EP8 order. At 261120→512, TTFT is
  159.79/104.80 s.
- At 512→512, concurrency 8/16 averages 435.16/706.90 aggregate
  decode tok/s and 69.77/65.82 per request. At 8192→512 it averages
  384.02/450.32 aggregate and 58.07/41.05 per request. Each concurrency
  wave pins an equal number of distinct code prompts to each attention
  rank. All 20 waves overlap, all 115 requests complete, and all
  12237 counted rank verify passes use Graph. Both chat checks pass.
  The 106 telemetry samples show zero external CU activity. Peak VRAM
  is 96%, and the test service exits. Results, launch and compatibility
  code live in `bench_results/dsv41_int4_dp8_ep8_dspark_20261208_135219/`.

## DeepSeek V4.1 Flash INT4 fused MoE prototype on gfx938 (2026-12-08)

- Target the installed SGLang `0.5.18+dtk2604.torch2110.2610221917.gb9d951.dpskv4`
  through HookRegistry. The prototype replaces the routed-expert compute
  within SGLang's native decoder layer. Its HIP C++ kernels are under
  `sgl_amd_mono/deepseek_v41/gfx938` and its hooks are under
  `compat/sglang0518`. The `Mono` label in these DeepSeek gfx938 A/B
  artifacts refers to this MoE prototype.
- For text-only TP8 batch-1 decode without DSPARK, use the 0.5.18 Triton
  runner's existing packed channel INT4 weights and per-channel scales.
  The first HIP launch fuses dynamic INT8 input quantization, gate/up GEMV
  and clamped SwiGLU, retaining BF16 projection and activation rounding.
  The second fuses INT8 requantization, down GEMV, BF16 expert outputs,
  the ordered FP32 sum and routed scale. Native routing, shared experts,
  FP8 KV, Engram, attention, prefill and TP collectives stay on SGLang.
  The mixed checkpoint's FP8 E4M3 Engram weights and E8M0 scales and
  its BF16 tensors are consumed through the installed native path.
- A prototype using a single cooperative launch passed individual eager
  and Graph checks and stalled on its first full-model Graph decode.
  The host logged an HCU reset and HSL RAS errors and temporarily exposed
  zero devices. The two-launch build uses ordinary stream ordering and
  passed 30 bitwise native/eager/Graph comparisons using real weights
  from layers 0/20/39, TP shards 0/7, five input amplitudes and routed
  scale 1.0/1.5. The full-model candidate recorded all 320 rank/layer
  pairs during Graph capture and 762 decode steps per rank without
  eager fallback, including warmup.
- Matched SGLang 0.5.18 full-Graph A/B, TP8 batch 1, 512→128, seed
  42, one warmup and five repeats. Native→Mono throughput was
  21.96→30.89 tok/s, TPOT 45.53→32.38 ms and P99 inter-token latency
  46.60→37.20 ms. TTFT was 590.08→747.36 ms. The input ID hash matches
  and each arm reports 762 Graph passes on each of eight ranks. Native
  produced three distinct synthetic-input output sequences, and the
  five repeat-matched sequences differ across arms. The separate raw
  completion smoke diverged at the first token, which comes from native
  prefill in both arms. Full-model token equivalence remains unverified.
  Both services exited and all eight cards returned to idle.
- A separate real-weight eager run enabled
  `SGLANG_AMD_DSV41_INT4_VERIFY=1` with decode Graph disabled. It supplied
  the same live hidden activations and routing to the native Triton and
  fused paths at every check. All 320 rank/layer pairs passed bitwise.
  English and Chinese chat returned the expected answers and a 24-token
  generation returned finite logprobs. The test service exited and all
  eight cards returned to idle. See `shadow/audit.json` in the run directory.
- Run `python3 -m tools.verify_deepseek_v41_int4_moe` then
  `bash launch_deepseek_v41_int4_mono.sh`. Set
  `SGLANG_AMD_DSV41_INT4_MONO_0518=0` for the matched INT4 native path.
  `DEEPSEEK_V41_MODEL_PATH` selects another local checkpoint. For
  original FP8/BF16 configurations, the launcher leaves quantization,
  dtype and MoE backend selection to SGLang. This selection is tested
  with config fixtures. The original checkpoint is absent from the
  historical local paths and has no full-model run on this port.
  Artifacts live under `bench_results/dsv41_int4_mono_gfx938_20261208/`.

## DeepSeek V4.1 Flash INT4 output A/B on gfx938 (2026-12-08)

- The same channel INT4 checkpoint, SGLang 0.5.18, TP8, single request,
  DSPARK off and full decode Graph. Nine fixed inputs ran three times
  per arm with greedy sampling. Both arms completed all 27 requests
  and 846 timed Graph steps on each rank. All paired input IDs matched,
  with zero cache hits, retractions or eager decode steps. Mono recorded
  kernel capture for all 320 rank/layer pairs.
- Twenty-five of 27 same-repeat pairs have identical token IDs.
  All 12 checked short answers per arm passed (English and Chinese
  QA, translation and strict JSON). Python generation and the
  512-token repository continuation match in all three repeats.
  The native Chinese explanation repeats exactly. Mono's second repeat
  changes wording at token 44 and shares the same explanation. The
  2048-token code continuation diverges at token 16 in repeat 3.
  Its native repeats produce three distinct sequences. Both Mono
  sequences occur among the native repeats.
- Saved the actual input and output IDs, visible text and selected
  and top-five token logprobs. On the generated prefix still shared
  by each same-repeat pair, the maximum absolute selected-token
  logprob delta is 0.267. Both services exited and the eight cards
  returned to idle. See `bench_results/dsv41_int4_output_ab_20261208/`.

## DeepSeek V4.1 Flash INT4 DP8 EP8 masked MoE prototype (2026-12-09)

- The TP8 prototype covers MoE TP8 / EP1. The experimental DP8 EP8
  plugin is enabled by `SGLANG_AMD_DSV41_INT4_EP8_0518=1` on SGLang
  0.5.18. It reads the existing HIPC N32 packed INT4 weights and
  replaces the two masked projections with gfx938 INT8 MMAC launches.
  DeepEP dispatch/combine, FP32 scales, BF16 stores and native clamped
  SwiGLU/requantization are preserved. The hook covers the 48-local-expert
  target shape. Native prefill and the original TP8 path are unchanged.
- Single-card checks use real checkpoint layers 0/20/39 and valid
  masks containing 0 to 32 tokens per expert. The two projections,
  their complete pipeline and eager/Graph replay match native bitwise.
  The installed hook also passes direct eager/Graph comparison with
  48 experts and the production 256-row buffer. The 48-expert
  component Graph A/B measures 79.64→371.83 us for one active expert
  and one row, and 97.16→375.80 us for four active experts and one row.
  The less sparse cases also regress. These are compute-module timings
  and carry no inference-throughput claim.
- Prepared a paired full-Graph serving run with attention DP8, attention
  TP1, EP8, DSPARK off, 4096 context and 8192-token FP8 KV capacity.
  It preserves the earlier single-request 512→128 input and also
  measures concurrency 8 and 16. The config resolved on the installed
  SGLang. GPU 3 sustained 100% compute and 16% VRAM from an external
  job, so the eight-card gate rejected the run before serving started.
  No matched end-to-end results were collected. Verification, component
  A/B, the launch and the serving gate log are in
  `bench_results/dsv41_int4_dp8_ep8_mono_20261209/`.

- **Matched serving A/B completed after the cards freed (2026-12-09).**
  The initial cold native start took 1238.74 s for weights and its
  fourth single-request wave observed foreign compute. That start
  and a warm retry that stopped on parallel warmup's eager counter
  are archived. Both final starts saw idle compute on all eight
  cards and 0% VRAM on GPU 2. All 49/82 native/Mono telemetry samples
  recorded zero external active CUs.
  Under the resolved attention DP8 / attention TP1 / EP8 settings,
  512→128 native→Mono aggregate decode was 30.89→21.65 tok/s at
  concurrency 1, 231.09→120.91 at 8, and 413.64→200.63 at 16.
  Mean request TPOT was 32.37→46.19, 32.91→64.42, and 35.77→76.83 ms,
  respectively. Each arm completed 77 requests in 11 timed waves.
  Both report 6728 Graph and three eager rank passes. All three
  eager passes occur at concurrency 8. Mono capture logs cover all
  320 rank/layer pairs. All paired first tokens match and 27 of 77
  entire output sequences match. Native's five single-request
  outputs are distinct despite the fixed input. Both services
  exited and returned the cards to idle. See `comparison.csv`,
  `comparison.json` and `output_and_gpu_audit.json` in the run directory.

## DeepSeek V4.1 Flash gfx938 layer fusion scope (2026-12-09)

- The gfx950 FlyDSL `deepseek_v41/gfx950/layer.py` and `spec.py` define
  the reference layer split. K1 handles attention input mixing and
  projections and writes KV. K2 runs sparse attention, output projection,
  FFN mixing, MoE and TP reductions. Indexer layers insert K2i and top-k.
  Qwen gfx936 serving uses HIP C++ and a layer-forward wrapper with fused
  GDN/QSA and post-attention stages. Its device synchronization and
  eight-rank Graph checks are the local integration reference.
- The gfx938 port target is layer-level decode on the installed 0.5.18.
  Adapt K1/K2 to the local KV and Engram state, preserve channel W4A8
  packing for INT4, and preserve the original FP8/BF16 precision paths.
  DP8 EP8 uses DeepEP dispatch/combine and needs a distinct integration
  from TP8 peer reductions. Accept a serving result after profiling the
  actual layer launches and checking real-weight output and KV state
  against native in eager and Graph. The existing hooks and A/B results
  cover only the MoE prototypes.

## DeepSeek V4.1 Flash direct FlyDSL decode port on gfx938 (2026-12-09)

- The requested nightly `0.2.0+dtk2610.torch2130.2612080009.g637d67` was
  downloaded as a cp312 wheel and checked against the index SHA256
  `2a5e4d9cf94220c61b290d96151d4cf2d0aaed0687091bea303f3f8bcbbfcc06`.
  The installed SGLang 0.5.18 DTK build uses Python 3.10 and Torch 2.11.
  The same FlyDSL commit's `0.2.0+dtk2604.torch2110.2612080909.g637d67`
  cp310 build was installed in `/tmp/dsv41-gfx938-flydsl-dtk2604` for the
  local checks. It detects gfx938 and passed BF16 MMA and SiLU-mul in
  eager and HIP Graph. The local AITER package lacks `aiter.ops.flydsl`,
  which the gfx950 layer imports. The INT4 checkpoint also uses channel
  INT8 attention projections and channel INT4 routed experts, so the
  gfx950 MXFP8/MXFP4 kernels need different device stages here.
- `SGLANG_AMD_DSV41_FLYDSL_0518=1` on `launch_deepseek_v41_int4_mono.sh`
  selects the direct FlyDSL plugin. On supported decode shapes the first
  layer boundary kernel fuses mHC post, the next sublayer's combine and
  RMSNorm. The first W8A8 K1 projection kernel fuses dynamic per-token
  quantization and merged Q/KV GEMV from SGLang's row-major weights.
  Both use the current PyTorch stream. Prefill and unsupported layouts
  use native dispatch. Original FP8/BF16 weight loading stays native.
- With checkpoint tensors from layers 0, 20 and 39, the installed hooks
  pass 27 mHC and 15 Q/KV comparisons. Eager and Graph replay match
  bitwise across all 42 checks. The Q/KV result also matches native
  bitwise. The mHC residual and normalized outputs have maximum absolute
  errors of 0.03125 and 0.015625 against native, respectively. Run
  `python3 -m tools.verify_deepseek_v41_flydsl --model-path <checkpoint> --output <json>`
  with the cp310 FlyDSL package on `PYTHONPATH`. Results live under
  `bench_results/dsv41_flydsl_gfx938_20261209/`.
- The next build routes batch-1 decode for the V4 paged SWA layout
  through three FlyDSL launches. The merged W8A8 Q/KV projection uses
  the first launch. The second fuses Q LoRA RMSNorm, dynamic INT8
  quantization and query expansion, producing the BF16 normalized row
  for the native low-ratio source builder. The third applies query
  RoPE and writes normalized KV to the SWA cache, preserving the DTK
  writer's 224-scale FP8 no-PE payload, BF16 RoPE and UE8M0 scale bytes.
  It honors invalid negative cache locations and padded query buffers.
  The 8- and 64-head expansions use 256 and 512 CTAs, respectively.
- On one gfx938, the installed 0.5.18 hooks passed 90 K1 checks using
  weights from layers 0/20/39, TP8 rank slices 0/7, and the full
  64-head projection used with DP attention. Eager and replay both
  match the native query and entire KV byte buffer bitwise. Replays
  change token data, position and cache slot, cross page boundaries
  and test the negative-slot case. Layer 20's normalized query row
  reaches the native source callback bitwise. The previous 42 mHC and
  Q/KV checks also pass. A 512-row isolated LightOp comparison guided
  the Q LoRA reduction order and division; normalized rows and query
  projection matched bitwise in the selected build.
- Matched single-card Graph timings of the attention front, excluding
  mHC and low-ratio source compute, have median native/FlyDSL latency
  60.89/38.48 us for eight heads and 93.16/67.39 us for 64 heads. The
  initial 64-CTA query grid cost 182.31 us at 64 heads. The grid sweep,
  checks and raw timings are in `bench_results/dsv41_flydsl_k1_gfx938_20261209/`.
  External GPU computation occupied the shared cards during the run,
  so eight-card serving output and throughput comparisons remain pending.

- The K2 sparse MLA implementation is attached to the installed
  `DeepseekV4AttnBackend._forward_flash_mla_decode` through HookRegistry.
  It consumes native V4-layout paged KV and existing SWA and compressed
  slot tables for batch-1 decode at ratios 0/1/2. The split launch
  dequantizes pages and writes FP32 local softmax statistics and output
  partials. The second launch combines the splits and folds in the
  attention sink. The eight-head SWA-only shape uses one head per CTA.
  With compressed keys or 64 heads, a CTA shares KV among up to 16 heads
  and uses BF16 matrix instructions for QK and PV, with a BF16 residual
  term in the PV probabilities. Verify and unsupported formats use
  native dispatch. Local eight-head outputs work with and without query
  padding.
- On gfx938, the native packed cache writer and weights from layers
  0/2/20 drive 45 attention comparisons. Cases cover eight-head TP
  slices 0/7 and all 64 heads, two physical page sizes, SWA and extra
  lengths, negative slots, empty lists and infinite sinks. Candidate
  eager/Graph results are bitwise equal while input data and metadata
  change. Maximum native NRMSE is 0.00246 and minimum cosine for nonzero
  outputs is 0.999997. Maximum NRMSE against the independent dequantized
  FP32 reference is 0.000156. The previous 132 mHC, projection and K1
  checks also pass with the new plugin entry point.
- Matched single-card Graph component medians in native/FlyDSL order
  are about 60.58/16.34 us for 8 heads and 60.61/20.27 us for 64 heads at
  128 SWA slots. At 128 SWA plus 512 compressed slots the pairs are
  64.57/30.07 us and 64.55/41.30 us. The initial per-head 64-head schedule
  took about 172 us on the latter shape. Checks, raw timings and the
  K1 regression are under `bench_results/dsv41_flydsl_k2_attention_gfx938_20261209/`.
  K1 launch consolidation, K2 output projections, W4A8 MoE and TP or EP
  integration remain open. Shared GPU activity prevented the eight-card
  serving comparison.

### Continued gfx938 FlyDSL integration (2026-12-09)

- TP8's routed MoE now uses two direct FlyDSL launches under the same
  DTK 0.5.18 Triton routing hook. They decode offset nibbles from the
  installed packed weights, use INT8 dot products, preserve both BF16
  SwiGLU rounding points and sum the weighted expert outputs in slot
  order. Thirty real-weight tests are bitwise across native Triton,
  candidate eager and Graph (layers 0/20/39, TP ranks 0/7, five amplitudes
  and routed scales 1.0/1.5). Matched component captures including the
  same BF16 input copy measure a median 691.59/230.59 us native/FlyDSL
  across six weight slices with amplitude 10. The script is
  `python3 -m tools.verify_deepseek_v41_int4_moe --flydsl --timing`.
- K1's second launch now runs query RMSNorm, INT8 projection and RoPE
  on its projection blocks and writes packed SWA KV on one other block.
  Each wave uses two half-waves for adjacent query outputs. The normalized
  BF16 query row remains available to the native compression/indexer.
  The checkpoint test again passes 90 K1 cases bitwise against SGLang,
  including every allocated KV byte and both query buffer forms. K2
  applies inverse RoPE in the split-merge launch after the same BF16
  rounding. The hook suppresses the second rotation only for that output
  pointer and position argument. Forty-five real-weight attention cases
  pass graph/eager bitwise and the inverse-RoPE check against the standalone
  SGLang rotation. The grouped BF16 `wo_a` and channel INT8 `wo_b` also
  have direct FlyDSL launchers. Contiguous per-row weight loads were faster
  than the first tiled matrix implementation, especially at 64 heads.
- DP8 EP8 uses native DeepEP dispatch/combine around the FlyDSL HIPC
  gate/up projection, masked clamped SwiGLU and requantization, and down
  projection. Uses the wheel's `llvm.hcu.mmac.i32.16x16x32.i8` signature
  with vector inputs and three immediate flags. The native DP8 HIPC
  wrapper's return-value adapter is now available via HookRegistry for
  both A/B arms, with no sitecustomize dependency. Set
  `DEEPSEEK_V41_LAYOUT=dp8ep8` on the existing launcher. Real checkpoint
  layers 0/20/39 pass nine two-projection checks with irregular masks.
  Tests with 48 experts and the production 256-row buffer pass registered native,
  eager and Graph comparisons including fully empty masks. The initial
  compact Graph schedule measures 79.66/84.54 us for one active expert
  and 97.20/184.76 us for four in native/FlyDSL order. The denser cases
  also regress. These are single-card module timings.
- The serving scripts and component evidence are under
  `bench_results/dsv41_flydsl_decode_gfx938_20261209/`. The full eight-card
  gate continued to report external GPU computation while these checks
  ran. No FlyDSL full-model A/B was available at this point. The existing
  HIP benchmarks above are separate builds. Native TP collectives,
  DeepEP communication, prefill and original FP8/BF16 precision policies
  remain in use. Target verify uses native kernels.

- The batch-2 decode path uses the same two K1 and two K2 launches.
  K1 writes each token's SWA slot with its position. The K2 grids read
  per-token SWA and compressed tables and apply inverse RoPE per token.
  K1 now has 135 bitwise cases across batch 1/2, TP slices and 64 heads.
  The 45 batch-2 K2 samples match eager/Graph bitwise with maximum
  NRMSE 0.00255 versus the native attention and inverse RoPE result.
  The 90 output-projection checks and 45 shared-expert projection checks
  pass eager/Graph bitwise, and shared projections match native bitwise.
  Output `wo_a`/`wo_b` use paired tokens per weight load when batch is 2.
  The ten indexer projection checks pass. Query projection is bitwise
  against native. The FP4 paged indexer scores directly in FlyDSL for
  the 64-slot page layout, decode batch 1/2 and the 4096-token graph.
  Twelve real-weight projection/packed-cache scoring cases pass bitwise
  eager/Graph and exact native top-k ID sets. SGLang still owns candidate
  and top-k selection. On a capacity-4096 capture with 511 visible
  positions, native/FlyDSL scores take 10.77/5.06 us at batch 1 and
  10.82/7.61 us at batch 2. At 4096 visible positions the pairs are
  10.83/11.70 and 10.93/15.55 us, respectively.
- The installed 0.5.18 launch resolves the default mHC post to AITER
  v3. Its BF16 residual store truncates the FP32 FMA result. The FlyDSL
  seam now keeps that rounding. Across 27 real-weight checks it differs
  from native on 10 of 2,027,520 residual elements, maximum absolute
  error 0.0078125. Maximum normalized absolute error is 0.00390625.
  Candidate eager/Graph results are bitwise. The standalone FMA and
  truncation probe matches all 122,880 sampled native post elements.
  The candidate skips other explicitly chosen mHC post policies.
- A BF16 gate GEMV was screened with the native BF16-to-FP32 rounding.
  Layer 39's near-tie changed one six-expert selection in 64 samples.
  The serving port retains the native router and top-k. The independent
  W4A8 TP and EP operator checks exercise exactly the same dispatch input.
- The EP masked projector now picks a two-way local split-K when up to
  four experts are active and a compact unsplit schedule otherwise. All
  workers read the same mask and synchronize only within a block. The
  real-weight irregular-mask and 48-expert registered Graph comparisons
  remain bitwise. Empty and single-active-expert component pairs measure
  27.52/12.00 and 79.44/65.98 us native/FlyDSL. At four active experts the
  pair is 96.88/173.51 us and there are larger regressions on denser input.
  These measurements exclude DeepEP transport.
  `python3 -m tools.verify_deepseek_v41_flydsl_ep8` also passes 24
  installed-hook checks across the three layers, changing sparse and
  dense expert masks after one Graph capture per layer. The attention
  rank is idle and the global batch is decoding in these comparisons.
- The installed server arguments resolved TP8/attention DP1/EP1/Triton
  and TP8/attention DP8/EP8/DeepEP/DeepGEMM exactly, both DSPARK off. All
  30 BF16, FP8 and channel INT4 launcher combinations pass config
  checks across both layouts and explicit backend switches. FP8 and BF16 retain SGLang's
  checkpoint-dependent backend and dtype selection. The original full
  checkpoint path is absent on this host. The GPU-independent index-plan
  tests passed (51). The upstream spec tests require newer SGLang
  registries than this local build.

- The channel INT4 launcher now selects FlyDSL by default on TP8 and
  DP8 EP8. Both prior INT4 backend switches continue to work. Explicit
  `SGLANG_AMD_DSV41_FLYDSL_0518=0` uses the native baseline unless legacy
  HIP is requested via `SGLANG_AMD_DSV41_INT4_MONO_0518=1` on TP8.
  On this Python 3.10 / Torch 2.11 / DTK 2604 host the compatible FlyDSL
  build is `0.2.0+dtk2604.torch2110.2612080909.g637d67`. The requested
  DTK 2610 / Torch 2.13 wheel targets Python 3.12. Both build names
  identify commit g637d67.
- For the two Engram tables in layers 1 and 14, the 1-token decode
  path uses FlyDSL for the channel W8A8 projection and FP32 gate with
  a BF16 output. SGLang performs FP8 E4M3/E8M0 lookup and distribution.
  The final real-weight check passes all 20 cases bitwise against
  native and between eager and Graph. The 10 single-token cases
  compare the FlyDSL path directly. The 10 two-token cases exercise
  the faster native projection and gate. Single-token Graph captures
  measure about 161.6/111.6 us native/FlyDSL. Packing BF16 pairs and
  replacing reciprocal or exponential lowering gave no speedup.
  At ratios 1 and 2 the compressed-KV BF16 projection screen found
  some differences from native rounding and slower 2-token captures.
  Compressed-KV projection and state updates continue through SGLang.
  Raw results are in the same FlyDSL decode benchmark directory.
- After all eight GPUs passed three consecutive idle samples, the
  TP8 native run started loading checkpoint shards at 19:04
  Asia/Shanghai. It completed all 27 accuracy requests, all 12 short
  expected-answer checks and 846 Graph decode steps per rank with
  zero eager steps. The real serving profile contains eight GPU
  traces. Two synthetic-input attempts stopped after two tokens
  with the native sampler's `NaN happened` finish reason. Performance
  now uses the shared 512-token repository source fixture with 128
  forced output tokens and discards waves with foreign GPU activity.
- The initial TP8 FlyDSL scheduler start failed during the default
  SGLang 0.5.18 model registry scan. Inkling initializes CUDA CUTLASS
  MLIR bindings that share the nanobind registration with FlyDSL.
  The DeepSeek FlyDSL plugin appends `inkling` to the installed
  registry's disabled-module list, retaining any user-specified
  entries. A clean-process registry check resolves DeepseekV4ForCausalLM.
  The eight-rank restart succeeds with the fix. The gate, startup
  traces and timings are under the same benchmark directory.
- SGLang exposes V4 cache pages under a float8 dtype alias. The first
  working TP8 startup fell through to native MLA because the hook
  expected a uint8 view. The hook accepts the float8 view when the
  original V4 shape and page stride match and reinterprets identical
  bytes for FlyDSL. Nine byte-view geometry cases cover three page
  sizes and three one-byte dtypes. Both final TP8 and DP8 EP8 captures
  exercise FlyDSL sparse MLA and routed experts on all 320 rank/layer
  pairs. TP8 has 846/842 Graph decode steps per rank in native/FlyDSL
  order and zero eager. Both finish all 27 requests and pass the
  12 expected-answer checks. Fourteen same-repeat pairs have exact
  token IDs. The largest absolute selected-token logprob difference
  along the shared prefixes is 0.6553.
- DP8 EP8 output smoke completes 25 rank-pinned requests across
  concurrency 1/8/16 and returns 32 tokens each. Exact matches by
  concurrency are 0/1, 5/8 and 10/16. Both arms have the same Graph
  counts in each wave. The concurrency-8 wave has one eager step per
  arm. Smoke timing was exposed to foreign compute on the FlyDSL arm.
  Use the dedicated matched performance runs for throughput and P99.
- The 32 serving traces cover eight ranks in each A/B arm. Each
  FlyDSL rank executes 440 query/cache kernels and 440 sparse MLA split
  kernels for the 11 decode steps. TP8 executes 440 launches of each
  routed projection stage. DP8 EP8 executes 880 masked projections
  and 440 activation kernels per rank. The native traces contain zero
  of these FlyDSL symbols. The per-rank audit is `serving_kernel_audit.json`.
  The float8-view regression passes all 45 real-weight attention
  checks at batch 1/2, with maximum native NRMSE 0.00246/0.00255.
- External GPU 2 computation repeatedly interrupted the performance
  requests. The rejected-wave logs retain the timings and monitor
  observations. The services released their GPU allocations. The
  timing queue waits for a quiet interval before starting, and
  releases an arm after repeated contention while keeping valid
  samples for the next run.

### gfx938 output projections and EP8 weight loads (2026-12-09)

- The BF16 grouped output projection uses 128-bit vector buffer loads.
  One group uses a wave per output and eight groups use 16 lanes per
  output. The channel W8A8 expansion uses 16 lanes per output and the
  same load width, with ordered scale multiplication and BF16 stores.
  The three-layer output pair Graph medians, in previous FlyDSL/current
  FlyDSL/native order, are 22.06/14.16/23.32 us for TP8 batch 1,
  28.92/18.27/24.16 us for TP8 batch 2, 118.24/69.45/82.90 us for DP8
  batch 1 and 130.77/86.85/90.09 us for DP8 batch 2. The single-token
  Engram lookup and projection chain measures about 111.6/98.7/161.6 us
  in the same order. The indexer retains its own BF16 projection.
- All 90 real-weight output pair cases match eager/Graph bitwise.
  Maximum output NRMSE against native is 0.0006610. The 20 Engram
  cases remain bitwise against native and eager/Graph. The same run
  passes 135 K1, 27 mHC, 15 QKV, 45 shared-expert and 22 indexer cases.
  A packed BF16 dot probe hit a gfx938 target-encoding error in the
  installed compiler. The retained kernel uses FP32 FMAs.
- In EP8, each wave loads a contiguous HIPC 32-N by 64-K weight brick
  with 128-bit reads. The four waves stage the bricks in LDS and read
  the INT4 fragments in their existing MMAC lane order. The split-K
  branch reuses the same scratch for its integer partial sums. There
  is no extra launch or device allocation. Real-weight layer 0 Graph
  pipeline medians are 65.94/49.52/79.48 us for one active expert,
  173.55/106.79/94.36 for four, 646.51/357.31/210.35 for sixteen,
  and 2345.44/1492.84/534.51 for forty-eight. Token rows per expert
  are 1, 1, 1 and 4 respectively. These timings exclude DeepEP
  transport. The single LDS buffer was selected after comparing
  paired-buffer schedules across the sparse and dense cases.
- The installed EP8 hook passes 27 bitwise native/eager/Graph
  comparisons across layers 0/20/39. The cases include empty and
  changing sparse/dense masks within the same capture, the 48-expert
  maximum, and an irregular mask that crosses three 16-token tiles.
  The evidence is in `bench_results/dsv41_flydsl_ep8_tune_20261209/`.
- Both optimized builds complete eight-card serving checks. TP8
  passes all 12 short answers and matches native token IDs in 16 of
  27 requests. Each rank records 836 Graph decode steps and zero
  eager steps. DP8 EP8 completes the 25 short requests with exact
  token matches of 1/1, 3/8 and 10/16 by concurrency. The optimized
  attention projections and EP8 masked projections hit all 320
  rank/layer pairs. The matched serving traces have 440 output
  projection sequences per rank. The median of per-rank medians from
  the start of wo_a through the end of wo_b is 24.80/18.56 us for TP8
  and 128.36/77.92 us for DP8 EP8, previous/current. These profile
  windows measure the GPU stages. The separate full serving
  throughput and P99 runs remain in the eight-card timing queue.

### gfx938 ordinary decode FlyDSL coverage (2026-12-09)

- The installed 0.5.18 integration now routes the text-only channel INT4
  checkpoint's small-batch decode through direct FlyDSL embedding, mHC
  boundaries and Sinkhorn, C1/C2 projections and paged cache writes,
  FP4 indexer packing and top-512 selection, Engram history and table
  lookup, MoE routing and epilogues, the BF16 LM head, and greedy
  sampling with optional log normalization. The channel W8A8 shared
  gate/up and its clamped SwiGLU run in the same launch. The existing
  FlyDSL attention and W4A8 TP8/EP8 experts remain on the same execution
  path. This uses multiple launches and SGLang's TP collective and
  DeepEP transport. The non-greedy sampler and speculative verify still
  use SGLang.
- Single-card regression covers 836 module configurations
  plus 30 TP8 W4A8, 27 EP8 masked W4A8 and 45 sparse attention cases.
  All 48 C1/C2 cache buffers match native byte-for-byte. Their ring
  state has maximum absolute delta 0.001953125. All 24 Engram hash
  and history cases match native bitwise. All 54 shared gate/up fusion
  cases match native exactly at the MLP output. Greedy IDs agree with
  native for 16 samples, including tied logits and both logprob settings.
  The actual SGLang indexer
  decode entry captures FP4 packing, scoring and page selection at
  batches 1 and 2. The 216 router tests match native selected expert IDs
  and order for shared logits, with no observed expert-set changes from
  the candidate projection. The DeepEP epilogue exercises both streams
  and routed-scale placements with a local test double for transport.
- Matched component Graph timing in native/FlyDSL order is about
  24.1–24.4/14.3–14.5 us for mHC mixing and 25.0–25.4/16.6–19.1 us
  for router projection and top-6. The two Engram blocks take about
  228/99 us at batch 1 and 228/124 us at batch 2. The full-vocabulary
  BF16 LM head for DP attention takes 664/690 us at batch 1 and
  669/858 us at batch 2. The TP vocabulary shard takes roughly
  142/90 us at batch 1 and 166/114 us at batch 2.
- The native original FP8/BF16 loading and inference paths are
  available from the existing launcher, as checked with config fixtures.
  The expanded FlyDSL checks
  use the channel INT4 checkpoint. Current component results and the
  guarded TP8/DP8 EP8 A/B harness are under
  `bench_results/dsv41_flydsl_full_decode_20261209/`. This snapshot
  still needs the full-model serving output, kernel coverage and
  throughput checks. The earlier benchmark gate's transient KFD PID
  directory race is handled by the new harness.

### gfx938 decode peer collectives (2026-12-09)

- SGLang 0.5.18 can opt into direct FlyDSL HIP IPC collectives for
  ordinary channel INT4 decode. Set `SGLANG_AMD_DSV41_FLYDSL_TP_REDUCE=1`
  for TP8 attention, expert and vocabulary embedding sums, Engram
  integer sums and BF16 vocabulary shard gathering. Set
  `SGLANG_AMD_DSV41_FLYDSL_DP_ENGRAM=1` for DP8 EP8 Engram ID gather
  and packed BF16 reduce-scatter in full decode Graph. Both Graph
  padding modes use equal-size rank slots on the installed SGLang.
  Each peer tile protects its payload through a ready and consumed
  epoch and reports a bounded failure when a rank does not participate.
  A per-decode host check reads the sticky status.
- The four-rank gfx938 run passes 768 mixed Graph collective checks
  through the installed hooks and 256 DP Engram Graph lookups with
  both captured batches and padding modes. The checks change the
  source values and IDs on replay and cover out-of-range IDs, skewed
  arrivals and absent-rank timeout. TP BF16 output matches a
  rank-ordered FP32 sum followed by BF16 conversion. The isolated
  5120-wide Graph timings, RCCL including input copy versus FlyDSL,
  are 23.36 versus 8.00 us at batch 1 and 24.39 versus 9.44 us at
  batch 2. The differing RCCL order gives maximum absolute deltas
  of 0.03125 and 0.0625.
- The DP Engram comparison uncovered a signed widening of E8M0 scale
  bytes in the FlyDSL FP8 lookup. Mask the byte before constructing
  the FP32 exponent. The 836 checkpoint component checks pass with
  both peer options registered. Four launcher fixtures confirm that FP8
  and BF16 retain their native precision configuration under both
  layouts with the INT4 flags inherited from the environment.
- Both options remain opt-in. The guarded eight-card queue first
  verifies both peer paths and then tests TP8 and DP8 EP8 versus
  native on fixed inputs with serving profiles and capture checks.
  External GPU compute still prevents the eight-card start.
  DeepEP dispatch/combine, non-greedy sampling, and speculative
  verify remain native. Decode still uses multiple launches.
  Component evidence is in
  `bench_results/dsv41_flydsl_collective_gfx938_20261209/` and the
  full-model queue is in `bench_results/dsv41_flydsl_full_decode_20261209/`.

### gfx938 DP8 EP8 FlyDSL transport (2026-12-09)

- The current serving queue runs DP8 EP8 only. Its candidate enables
  `SGLANG_AMD_DSV41_FLYDSL_EP_TRANSPORT=1` alongside FlyDSL Engram for
  channel INT4 on SGLang 0.5.18. The EP option targets one-node full
  decode Graph with one or two padded rows per rank. Eager and
  prefill continue through SGLang's DeepEP dispatcher. FP8 and BF16
  keep their native precision configuration.
- Dispatch quantizes each token to INT8 with DeepEP's 1e-6 amax floor
  and FP32 scale multiplication by 1/127. Expert owners read the
  peer packets and pack one row per source token and expert into the
  existing HIPC layout. Combine publishes only selected projections
  and accumulates each token's six output slots in FP32 before the
  BF16 store. The two IPC exchanges use alternating epochs and
  bounded peer waits. Payload copies use 16-byte buffer operations.
- Four ranks pass 96 eager and 96 Graph comparisons against a
  rank-ordered reference, plus 80 bitwise comparisons to the installed
  DeepEP dispatch and combine. Checks cover both batches, idle ranks,
  expert collisions, duplicate IDs, small and zero inputs, and
  missing-rank reporting. The real checkpoint layer-20 masked MoE
  path passes 48 eager/Graph comparisons from routing through combine
  against DeepEP plus native HIPC. Another 54 real-weight HIPC
  checks pass for capacities 8/16 across layers 0/20/39.
- Four-card Graph dispatch plus combine, with projection outputs
  provided, measures 80.18/63.11 us for batch 1 and 79.20/68.34 us for
  batch 2 in DeepEP/FlyDSL order. The initial scalar-copy candidate
  ran at 75.59 and 87.40 us. The guarded queue verifies the eight-card
  Engram and real-weight EP paths before the full-model A/B, and
  audits all 320 rank/layer captures. External GPU compute still
  prevents the start. Reports are under
  `bench_results/dsv41_flydsl_ep8_transport_gfx938_20261209/`.

### gfx938 DP8 EP8 DSPARK target verify (2026-12-10)

- `SGLANG_AMD_DSV41_FLYDSL_DSPARK_EP=1` on SGLang 0.5.18 enables
  FlyDSL dispatch, masked HIPC W4A8 and combine for the channel INT4
  target's static verify Graph. The installed target resolves
  `--speculative-dspark-block-size 5` to six verify rows per request,
  so the captured request batches 1 and 2 have six and twelve rows
  per rank. The rank-ordered expert compaction uses two waves for
  verify and supports up to 96 source tokens per expert. The native
  target body still owns auxiliary hidden capture, attention, Engram
  history and KV state. The draft runs its existing kernels.
- The greedy accept kernel reuses FlyDSL vocabulary reduction and
  fuses final argmax reduction, prefix acceptance and bonus selection
  in one launch. It preserves the installed 64-split argmax's tie
  behavior, including masked lanes and all-NaN inputs. Compact and
  capped verification and sampling accept retain their SGLang paths.
  The installed static DP8 worker runs acceptance after target Graph
  replay. The isolated kernel also passes Graph capture and replay.
- Four ranks at six and twelve rows pass 96 eager and 96 Graph
  transport checks, 80 bitwise DeepEP comparisons and 48 checkpoint
  layer-20 expert cases with bitwise eager and Graph output. Missing
  peer dispatch reports an error. The one-card greedy accept tests
  pass 40 eager/Graph cases at verify widths 5/6 with batches 1/2.
  Ordinary decode EP and greedy sampling regression checks also pass.
- Transport-only four-card Graph times are 78.07/76.55 us at six
  rows and 76.68/93.00 us at twelve rows in DeepEP/FlyDSL order.
  The six-row-width greedy accept component measures 12.58/10.06 us
  and 17.06/14.22 us at request batches 1 and 2. Full-model throughput
  and generated-token comparisons still await eight idle GPUs.
- Run `queue.sh dp8ep8_dspark` in
  `bench_results/dsv41_flydsl_full_decode_20261209/` for the guarded
  DSPARK A/B with 4096 context, 8192 FP8 KV tokens and one/two captured
  requests per rank. The pair shares fixed input IDs and seed and
  audits all rank/layer captures and greedy accept coverage. The queue
  and ordinary DP8 EP8 A/B share the same GPU lock. Evidence is in
  `bench_results/dsv41_flydsl_dspark_ep_gfx938_20261210/`.

### gfx938 DP8 EP8 DSPARK FlyDSL draft and target decode (2026-12-10)

- SGLang 0.5.18 serves the channel INT4 checkpoint with FP8 V4 KV.
  With DSPARK block size 5, static graph captures use 5/10 draft
  rows and 6/12 target rows. The draft has 16 local experts and
  top-3 routing. The target has 48 local experts and top-6 routing.
  Both use the repository FlyDSL EP transport and HIPC W4A8
  projections. Native SGLang owns request scheduling, graph buffers,
  auxiliary snapshots and model loading.
- Target decode covers Q/KV projection and SWA write, sparse MLA,
  grouped output, C1/C2 pooling and KV writes, and paged FP4 index
  scoring and top-512 at 4096 context. C2 pairs an odd draft row with
  its predecessor in the same block, or with the saved ring entry at
  the request boundary. The target also uses FlyDSL mHC, routing,
  shared experts, embedding, LM head and Engram. Verify hashing is
  read-only. A separate commit updates Engram with accepted tokens.
- Draft decode covers Q expansion and head norm, SWA, sparse MLA,
  mHC, routing, expert transport and greedy Markov proposals with
  a local DP LM head. DP8 EP8 runs acceptance after target Graph
  replay. FlyDSL computes accepted lengths, output IDs and the SWA
  mapping, then projects accepted target hidden states to all three
  draft caches and masks rejected slots. Compact and capped acceptance, sampling and
  long-context candidate indexing still use native kernels.
- On gfx938, 941 component cases use real checkpoint weights or
  explicit sequence/metadata fixtures. Eager and Graph replay agree
  on the tested compute outputs. Worst sparse MLA NRMSE versus native
  is 0.00262. Draft LM head NRMSE is at most 1.34e-6. Draft
  proposals match and target and draft each select the same experts
  as their own native references.
  The base decode component regression passes 836 cases. Static accept
  and its epilogue pass 40 and 44 cases. Two-card DP Engram passes
  64 Graph comparisons per rank across six/twelve rows and both
  padding modes. The 5/10-row draft EP test on two ranks passes 24
  eager and 24 Graph transport checks and 12 real-weight expert
  cases per rank, with bitwise DeepEP output. The DP8 launch enables FlyDSL transport,
  DP Engram and DSPARK on channel INT4 and keeps FP8/BF16 launch
  selection native. Original-precision checks use config fixtures.
- Native/FlyDSL component Graph times for target SWA are 65.11/33.57
  us at six rows and 68.34/63.08 us at twelve. At twelve rows C2
  measures 97.50/186.78 us and C1 measures 128.81/247.95 us. Draft
  SWA is about 64/32 us at five rows and 67/55 us at ten. Combining
  two compressed-KV partials in LDS passed the numerical checks
  but increased C2 and C1 times to 347.16 and 454.26 us at twelve
  rows, so the default kernel keeps one partial per tile.
- Run artifacts are in
  `bench_results/dsv41_flydsl_dspark_attention_gfx938_20261210/`.
  The final component and accept files are `passed_components.json`
  and `passed_accept.json`. The base decode report is `ordinary_final.json`.
  The eight-card serving harness under
  `bench_results/dsv41_flydsl_full_decode_20261209/` audits target,
  draft and Engram captures. Both queues are waiting behind the
  shared GPU gate. There is no matched full-model DP8 EP8 output
  or throughput result for this build yet.

- The early serving attempts reached different stages. Ordinary decode
  returned 77 timed requests, then the audit found no FlyDSL EP
  dispatch because the body used the target-verify transport lookup
  for both paths. DSPARK reached draft Graph capture and raised
  AttributeError for the MQALayer-only fake-quant flag. The ordinary
  body now binds its own EP transport and DSparkAttention treats the
  missing flag as false. The corrected build passed 836 ordinary and
  941 DSPARK component cases. Those reports and the archived attempts
  are under `bench_results/dsv41_flydsl_full_decode_20261209/`.
  The new paired run fixes the server seed at 42 in both modes and
  waits at the shared GPU gate before loading a model.

### DeepSeek V4.1 Flash gfx938 matched DP8 EP8 full-serving A/B (2026-12-10)

- The eight-card rerun fixed the draft sampler's batch-one strided
  anchor view and made the DP Engram lookup accept the target's
  non-contiguous per-table index view. Ordinary decode records all
  320 FlyDSL EP dispatch and combine rank/layer pairs. DSPARK records
  320 target and 24 draft pairs, 16 DP Engram table captures, and
  greedy acceptance on all eight ranks. Both arms in each pair
  load identical repository source digests.
- Matched SGLang 0.5.18 DTK serving, attention DP8, attention TP1,
  EP8, 4096 context, 8192 FP8 KV tokens and seed 42. Requests use
  identical 512 input IDs and 128 forced output tokens. Each arm
  accepts 11 timed waves and 77 requests across concurrency 1/8/16.
  The baseline uses installed operators and the shared HIPC return
  compatibility adapter. Per user approval the 10% VRAM start
  gate still requires zero external GPU computation. Seven waves
  with external activity or allocation growth were discarded and
  retried. All four services exited.
- Native/FlyDSL aggregate decode tok/s at concurrency 1/8/16 is
  24.29/15.71, 178.47/93.18, 387.03/156.18 with DSPARK off.
  Mean TPOT ms is 41.65/63.68, 42.28/81.75, 38.20/99.75.
  With DSPARK on it is 66.81/27.70, 332.24/118.43, 500.05/167.78
  tok/s and 15.42/36.14, 18.10/52.12, 21.09/74.32 ms. The on
  pair records 1777/1763 Graph and zero eager rank-steps. The off
  pair records 6723/6716 Graph and 8/15 eager rank-steps.
  Exact output IDs match for 12/77 requests off and 16/77 on.
- The separate rank-0 profile uses 2048 input and 12 output tokens.
  Kernels are grouped by the HIP graph launch correlation ID.
  Mean target verify GPU graph span is 34.11/101.24 ms over two
  verified rounds per arm. Draft is 5.01/6.65 ms. Mono's
  `_quantize_project_0` and `_query_and_store_0` accumulate
  66.56 ms per target verify on average. In the ordinary profile
  the corresponding whole-Graph mean is 32.17/50.73 ms over 11
  launches. These are GPU traces separate from serving latency.
  The main comparisons, samples, and traces are in
  `bench_results/dsv41_flydsl_full_decode_20261209/dp8ep8{,_dspark}/`.

### DeepSeek V4.1 Flash gfx938 batched DSPARK query expansion (2026-12-10)

- The installed 0.5.18 hook uses FlyDSL INT8 MMAC for channel-INT4
  DP8 EP8 target verify at 64 local heads and 6/12 rows. One launch
  normalizes and quantizes each Q LoRA row once and writes the packed
  SWA KV. The second shares `wq_b` tiles across verify rows and folds
  in Q RoPE. The preceding `wqkv_a` projection remains a separate
  launch. The ordinary decode and draft shapes keep their existing
  query kernels. The full-layer K1/K2 path remains open.
- On gfx938, 941 DSPARK and 836 ordinary component cases pass. The
  30 real-weight DSPARK front cases match native query and V4 cache
  bytes bitwise and pass
  eager/Graph replay. In a clean single-card Graph A/B across layers
  0/2/20, the Q expansion and SWA write take about 323/103 us at six
  rows and 614/123 us at twelve, previous/candidate. This timing excludes
  `wqkv_a` and the rest of the model. The paired outputs and normalized
  Q rows match bitwise in all six timing cases. Results, the GPU gate
  log, and the reproducer are under
  `bench_results/dsv41_flydsl_verify_mmac_20261210/`.

### DeepSeek V4.1 Flash gfx938 single-launch attention front and routed FFN (2026-12-10)

- The SGLang 0.5.18 DP8 EP8 static DSPARK target admits 64 local
  heads at 6/12 rows. The FlyDSL front defaults to one launch from
  normalized input through input quantization, split-K W8A8 Q/KV,
  Q LoRA RMSNorm, packed V4 SWA KV, and W8A8 Q expansion with RoPE.
  `SGLANG_AMD_DSV41_FLYDSL_FUSED_K1=0` selects the staged front.
  The mHC seam and indexer remain separate. The 128-workgroup build
  uses device-scope phase hand-offs with a bounded wait. On failure
  it writes the sticky local status and publishes to the EP header
  so the next exchange on each rank sees the failure. The ordered
  stream reuses workspace across layer and Graph launches.
- On one card, 941 DSPARK component checks pass. The 30 real-weight
  front cases (layers 0/2/20) match native query, indexer input and V4
  cache in eager and Graph replay. On the same three layers and real
  weights, split versus fused front including `wqkv_a` measures about
  182/148 us at six rows and 271/173 us at twelve. The comparison is
  between the previous three-launch FlyDSL path and the new one.
- `SGLANG_AMD_DSV41_FLYDSL_FUSED_ROUTED_FFN=1` selects the K2 routed
  expert substage on the same target. It runs masked HIPC gate/up,
  BF16 clamped SwiGLU, dynamic INT8 requantization and masked down in
  one FlyDSL launch. Attention, routing, EP dispatch/combine and the
  shared expert are separate. Captured layer-20 real-weight probes
  at 48-row capacity change masks between replays and match the
  existing three launches bitwise for every valid row. The 256-CTA
  variant measures 50/51 us for one expert, 107/125 us for four and
  526/582 us for 24, staged/fused. The 320-CTA variant uses a separate
  phase epoch and improves those points to 49/52, 107/110 and 526/530
  us. It remains opt-in. Ordinary component regression passes 836
  cases. A draft MLA fixture exceeded its error bound on one attempt
  with the final K1 build. The clean rerun passes all 941, including
  the same draft case, and passes all 30 front cases bitwise. The
  injected K1 timeout writes the EP failure word, returns finite zero
  outputs and leaves the tested SWA cache untouched. Results and
  reproducers are under `bench_results/dsv41_flydsl_layer_fusion_20261210/`.

- The first eight-card isolation pair uses the same source digests
  and toggles the single-launch K1 alone. Across concurrency 1/8/16,
  aggregate 512-to-128 decode is 43.96/190.06/248.80 tok/s staged
  and 45.77/193.96/252.62 fused. All 77 outputs match token for token.
- Final paired serving (same source, DP8 EP8, static DSPARK block 5,
  4096 context, 8192 FP8 KV tokens per rank, seed 42) compares the
  staged build with K1 and the 320-CTA routed FFN. The 512-to-128
  aggregate throughput pairs at concurrency 1/8/16 are
  44.55/44.99, 190.66/191.26 and 254.52/261.12 tok/s. Mean TPOT
  changes from 22.45/32.61/50.76 to 22.23/32.54/50.34 ms. Each arm
  accepts 11 waves and 77 requests with 1763 Graph rank-passes and
  zero eager. Five waves are discarded and retried for external GPU
  allocation changes. The fused stages each capture all 320 target
  rank/layer pairs. The paired rank-0 trace shows 1279-to-1119 kernel
  events per verify round, with 40 K1 and 40 routed FFN launches.
  Seventy-six output pairs match. The remaining C16 repeat-2 rank-7
  request diverges at generated token 79, and the alternate sequence
  appears once across the tested replay arms. Both services exited.
  See `serving_comparison_320.json`, `verify_profile_320.json` and
  `output_difference_320.json` in the same run directory.

### gfx938 K1 mHC seam for DP8 EP8 DSPARK verify (2026-12-10)

- With `SGLANG_AMD_DSV41_FLYDSL_K1_MHC=1`, K1 can collapse the
  streams and normalize a materialized residual or apply the previous
  FFN post before collapse, RMSNorm and W8A8 quantization. The kernel
  writes the normalized input for low-ratio sources. A deferred post
  writes the updated residual and signals the native mHC stats stream
  after K1 enqueues. The multi-stream prepare and unsupported front
  fallbacks materialize the same inputs before consumption.
- The SGLang layer loop still owns Engram, draft residual snapshots
  and layer order. The post only defers across eligible boundaries
  without a residual snapshot or Engram reader before K1. Eight-card
  capture records the previous post in K1 at 34 layers and mHC combine
  in K1 at layers 0/1/14. The three DSPARK snapshot boundaries at
  layers 37-39 materialize the residual before the layer. This flag
  covers 6/12-row static target verify. The routed FFN and the other
  K2 stages use their existing selection.
- A single-card probe at 6/12 rows compares no-pre combine, weighted
  combine, and deferred post in eager and replay, refreshing input,
  coefficients and SWA slots between replays. The normalized input,
  updated residual where applicable, Q LoRA, query and SWA KV bytes
  match the staged path in all 18 cases. Artifacts and the serving
  comparison are under `bench_results/dsv41_flydsl_k1_mhc_20261210/`.

- Matched eight-card serving holds the K2 pipeline staged and the
  K1 attention front enabled on both arms, toggling only the K1 mHC
  work. With 512 input and 128 output tokens, aggregate decode at
  concurrency 1/8/16 is 45.33/192.87/253.24 tok/s for the reference
  and 45.67/197.59/255.16 for the candidate. Each arm measures 11
  waves, 77 requests and 1763 Graph rank-passes with zero eager.
  Four waves with foreign allocation growth are discarded and retried.
  The 2048-to-12 rank-0 trace counts 1199 versus 1162 kernels per
  target verify. Seventy-five paired outputs have identical IDs. The
  same C16 prompt on DP rank 0 differs at tokens 31 and 26 in repeats
  1 and 3. Keep the mHC seam opt-in pending output equivalence. The
  ordinary component suite passes 836 cases, compatibility passes
  34 tests, and both services exit. See `serving_comparison.json`,
  `verify_profile.json`, `mhc_capture.json` and `output_differences.json`.

### gfx938 K2 attention-back fusion in DP8 EP8 (2026-12-10)

- On installed SGLang 0.5.18, `SGLANG_AMD_DSV41_FLYDSL_K2_ATTN=1`
  enables a single FlyDSL launch per target layer for split sparse MLA,
  inverse RoPE, BF16 grouped `wo_a` and dynamic INT8 `wo_b`. The
  optional `SGLANG_AMD_DSV41_FLYDSL_K2_MHC=1` folds attention mHC
  statistics, Sinkhorn, residual update and FFN input RMSNorm into
  the same launch. It reuses the existing phase-failure reporting
  through EP. The shape gate accepts attention TP1 with 64 local heads
  for ordinary 1/2 rows and static DSPARK 6/12 rows. FP8/BF16 checkpoints
  keep their native precision paths.
- With real checkpoint layers 0/2/20 and 1/2/6/12 rows, all 36
  cases match staged attention and output projections bitwise in
  eager and Graph. All 36 mHC cases also match staged coefficients,
  residuals and normalized FFN inputs. Each replay refreshes its
  sparse tables and inputs. The cached output and mHC handoffs are
  verified on all 320 rank/layer pairs in eight-card capture.
- On ordinary DP8 EP8, rank 0's 11 profiled decode graphs each contain
  40 K1 launches and 40 K2 attention launches. Adding attention mHC
  removes 120 standalone kernels, from 1014 to 894 per graph.
  Two DSPARK target verify graphs each count 1039 without and 919
  with attention mHC. Each smoke arm completes 25 requests at concurrency 1/8/16. One ordinary
  concurrency-8 rank pass uses eager execution. Paired input IDs and
  output IDs match for all 25 requests in each mode with attention mHC
  toggled. The 85 local 0.5.18 compatibility and index-plan tests pass.
- Ordinary DP8 EP8 also accepts `SGLANG_AMD_DSV41_FLYDSL_K1_MHC=1`
  with `SGLANG_AMD_DSV41_FLYDSL_FUSED_K1=1`. K1 consumes the deferred
  previous FFN mHC post at 37 layers and the materialized residual
  at three. Engram readers still receive materialized residuals.
  All 18 eager/Graph K1 seam probes at 1/2 rows match the staged
  normalized input, query, KV bytes and any updated residual.
  Eight-card capture covers 296 deferred and 24 materialized
  rank/layer pairs. Rank 0 records 854 kernels in each of 11
  profiled graphs, including 40 K1, 40 K2 attention, 240 EP
  transport and 120 routed expert compute kernels. All 25 smoke
  outputs match the same-input K2-only mHC arm token for token.
  One C8 rank pass uses eager execution.
- Kernel counts cover GPU events inside `hipGraphLaunch` and carry
  no throughput claim. The gfx950 two-launch layer includes the
  router, experts and peer reduction in K2. The gfx938 K2 attention
  build still runs these separately. Indexing, Engram and model
  I/O also contribute to complete graph counts. See
  `bench_results/dsv41_flydsl_k2_attention_20261210/`.

### DeepSeek V4.1 Flash layer monokernel on gfx938 (2026-12-10)

- `SGLANG_AMD_DSV41_MONOKERNEL=1` with
  `DEEPSEEK_V41_LAYOUT=dp8ep8` selects the layer runner on the
  installed SGLang 0.5.18. The gfx950 entry in
  `deepseek_v41/spec.py` and its device stages in `gfx950/layer.py`
  define the execution order. The gfx938 binder attaches the installed
  channel W8A8 projections, HIPC W4A8 expert shards and V4 KV pages.
  The decode Graph invokes the layer runner directly, using K1,
  the optional index source, and K2. K2 runs sparse MLA and output
  projection, both mHC trips, the router, shared and routed experts,
  and EP8 dispatch/combine within one device launch. Its FFN post
  can pass to the next K1. Engram readers and the model tail take
  the materialized residual. This serving entry covers ordinary
  text-only INT4 DP8 EP8 decode with local batches 1 and 2. FP8/BF16
  use their original precision paths.
- The EP FFN stage passes 192 real-weight eager and Graph cases
  across eight ranks at 1/2 rows and another 192 at 6/12 rows.
  The complete K2 passes 96 bitwise real-weight eager and Graph
  cases across eight ranks at layers 0/20, including variable
  sparse tables and padded route masks. The layer-20 6/12-row K2
  component also passes 48 bitwise cases. The 85 local compatibility
  and index-plan tests pass.
- Eight-card service capture records all 320 rank/layer pairs for
  each main kernel. The 2048-to-12 profile records 11 decode steps on
  each rank, each with 40 K1 and 40 K2 launches and 174 GPU kernels
  in the Graph. EP dispatch/combine and expert compute appear as
  K2 stages. The remaining kernels include index/Engram/model I/O
  and materialized mHC at boundaries. C1/C8/C16 smoke completes 25
  requests, with 525 Graph and two eager rank passes. With matched
  input IDs, 23 of 25 outputs match the previous gfx938 prototype.
  The two C16 rank-0 prompts diverge at tokens 6 and 8. A same-input
  native 0.5.18 smoke completes all 25 requests, with 16 full output
  matches and all 25 first tokens equal. The earliest divergence is
  generated token 6. Both arms observe zero foreign compute in smoke
  telemetry. Evidence is under `bench_results/dsv41_gfx938_monokernel_port_20261210/`.

### gfx938 K2 materializes FFN mHC at the three model boundaries (2026-12-10)

- Ordinary INT4 DP8/EP8 K2 writes the settled residual at layers
  0, 13 and 39. The first two feed Engram readers and the last feeds
  the final combine and norm. Each thread reads all four old
  stream values at its column before replacing that column. The
  post arithmetic, including the BF16 truncating store, shares
  the existing mHC implementation. The pending post path for
  the other 37 layers still feeds the next K1.
- All 96 real-weight layer-0/20 eager and Graph cases match the
  former split post bitwise. The eight-card 2048-to-12 profile
  shows 40 K1 and 40 K2 GPU launches and 171 GPU kernels per Graph
  on all eight ranks, down from 174. Each rank has 11 profiled
  steps. The three standalone post kernels are gone. The 25 matched-input smoke requests complete.
  Twenty-three retain identical output IDs. The two C16 differences
  begin at generated tokens 6 and 8, and both outputs match the
  earlier gfx938 prototype for the same inputs. All 85 compatibility
  and index-plan unit checks pass.
- The previous 94 auxiliary kernels are 20 before layer 0,
  56 between K1 and K2 at eight index layers, 14 across the
  two Engram boundaries and four after the last K2. The new
  count keeps the 56, removes two boundary posts and one tail
  post, and leaves 91 auxiliary kernels. Evidence is under
  `bench_results/dsv41_gfx938_k2_post_20261210/`.

### SGLang 0.5.21 DeepSeek DTK source archive (2026-12-10)

The retired 0.5.21 package, launchers, import patch and nine
version-specific verification and tuning tools were archived together
in `bench_results/dsv41_gfx938_monokernel_port_20261210/legacy_sglang0521_sources.tar.gz`.
The older 0.5.21 notes refer to those archived paths. The current
Monokernel launch uses the installed 0.5.18 and its own plugin.
The two service smoke and benchmark clients accept arbitrary HTTP URLs.

### gfx938 K1 index queries in the layer monokernel (2026-12-10)

- K1 reuses its channel INT8 Q LoRA input for the index query
  projection. It computes the BF16 head weights from its normalized
  hidden row, then applies the existing RoPE and FP4 packing after
  publishing both projections. The adapter hands the packed query
  to the indexer for the matching tensors and positions. The direct
  path covers the eight C1/C2 index layers of the ordinary INT4
  DP8/EP8 decode serving configuration.
- All 36 real-weight cases on layers 2/20/24 pass bitwise for
  1/2/6/12 rows in eager and Graph. Query rows, weights, packed
  payloads, scale codes and SWA bytes were checked with refreshed
  inputs and cache locations. The 85 compatibility and index-plan
  tests pass.
- The eight-card 2048-to-12 profile records **171 to 147 GPU
  kernels per Graph** on each of 11 steps per rank. All graphs
  retain 40 K1 and 40 K2 launches. The trace removes exactly
  eight query projections, eight head-weight projections and
  eight query packing launches. Each of the three handoffs covers
  all 64 index rank/layer pairs. Index scoring, top-512 and KV
  compression still run between K1 and K2.
- All 25 smoke requests complete. Their output IDs match the
  previous 171-launch run for 23 requests and the earlier
  174-launch run for all 25. The two differences are the same
  C16 requests and first differing tokens observed between the
  earlier runs. Two eager rank passes are recorded. No external
  compute appears in smoke telemetry and the service exits.
  Evidence is under `bench_results/dsv41_gfx938_k1_index_20261210/`.

## Qwen gfx936 operator optimization backlog

The user identified these stages in the CU profile for future optimization:

| Profile label | Kernel | Barrier |
|---|---|---:|
| `layer 32 gdn: mix.normalize` | `gdn_attention` | 300 |
| `gdn: attn.reduce` | `post_attention` after GDN | 13 |
| `qsa: moe.reduce` | `post_attention` after QSA | 47 |
| `qsa: top10 select` | `post_attention` after QSA | 41 |
| `qsa: output gemv` | `qsa_attention` | 413 |
| `qsa: softmax+attn` | `qsa_attention` | 412 |
| `gdn: moe.peer wait` | `post_attention` after GDN | 48 |

Complete all three checks for **each operator change** before moving to the next:

1. Run `bench_flash_next.py` before and after with matching model, TP, graph/MTP
   settings, workload, seed, warmups and repeats. Save TPOT and decode tok/s with
   the GPU occupancy observations so comparable runs can be identified.
2. Capture a real serving profile with `tools/profile_flash_next_serving.py`.
   Compare the target stage and the surrounding stages against the preceding
   build. Use CU timing for a block tail or peer wait, and report whole-grid
   stage time alongside individual CU spans. Check both layer types when a
   change touches their shared `post_attention` implementation.
3. Run the relevant CPU and real-weight GPU correctness checks, including TP8
   and graph/eager validation where the change affects those paths. Require
   bitwise equality for changes that preserve the arithmetic. If arithmetic
   changes, validate against the appropriate reference and report the measured
   error under the existing acceptance criteria. Record bench, profile and
   correctness artifacts together before considering the operator accepted.

- **`layer 32 gdn: mix.normalize` completed (2026-12-02).** The shared
  `normalize` implementation stages pairs of FP32 squares in LDS and loads
  normalization weights before the block barrier. It still adds all 40
  squares in the original order and uses the original wave reduction.
  In same-config TP8 batch-1 graph bench (512→64, seed 42, 2 warmups, 6
  repeats), mean TPOT was 22.13→21.32 ms and decode was 45.20→46.92 tok/s.
  All cards were idle at both starts and VRAM was balanced in both ending
  samples. Run directories are `bench_results/qwen_normalize_baseline_20261202`
  and `bench_results/qwen_normalize_packed_20261202`.
  In the real A/B profile against the 17:06:29 user capture, layer 32
  median first-start→last-arrival was 8.40→5.92 us and through the last
  barrier release 12.72→10.32 us (8 ranks × 2 steps). Across GDN layers,
  `mix.down` through release was 20.48→20.32 us. QSA, post, PLE and tail
  normalization also improved. Perfetto imported the trace and found
  exactly 1280 stage-300 spans for layer 32 on 640 CU tracks. Match stage
  number as well as label because the shared post kernel also has a
  `mix.normalize` span under the GDN layer label (stage 30).
  Correctness passed 114 CPU checks, 32,768,000 bitwise BF16 comparisons to
  the one-wave reference, and 44 real-weight layer-32 GDN decode/verify
  cases (checkpoint TP slices 0/7, decode eager and graph, verify rows 4/8).
  All 8 serving ranks passed real-weight startup and graph/eager state and
  logits equality, and the 64 output IDs match the baseline profile.
  Both benches passed serving shadow, while both CU captures recorded a
  failed shadow against a non-reproducible native reference. Full native
  accuracy remains open. Evidence in
  `monokernel_reports/qwen_normalize_20261202/` and
  `profiles/qwen_normalize_packed_512_64_b1_csteps2/`.
- **`gdn: attn.reduce` completed (2026-12-02).** Batch-1 post attention
  spreads its 40 peer-read waves from 10 to 40 blocks. Each wave still reads
  adjacent elements and each output sums ranks in the original order. Publish,
  epoch tags, fences and barriers use the existing protocol. The shared post
  path also accelerates QSA `attn.reduce`. Batch 2 and verify keep the original
  mapping because the broader candidate showed inconsistent gains there.
  Directly reading the local rank's contribution also passed bitwise checks,
  but did not consistently improve complete post latency.
  Same-config TP8 batch-1 graph bench vs the completed normalize build
  (512→64, seed 42, 2 warmups, 6 repeats) was 21.32→21.36 ms TPOT and
  46.92→46.86 decode tok/s, within run variance. All 8 cards started idle.
  `bench_results/qwen_attn_reduce_spread_20261202` records the new run.
  In the real CU trace, GDN stage 13 median first-start→last-arrival
  was 26.24→21.44 us and through last release 29.44→25.12 us (576
  windows). QSA was 26.08→21.44 us and 29.44→25.12 us (192 windows).
  Stage 11 was stable, stage 20 changed by at most 0.32 us at the median,
  and the observed `moe.reduce` and `moe.peer wait` medians did not grow.
  Perfetto read all 61,440 stage-13 CU spans across 640 tracks.
  The deployed serving binary passed 576 TP8 eager/graph cases and all
  9,216 tensor bit comparisons against the prior binary (layers 0/3/32,
  rows 1/2/4/8). The 114 CPU tests, eight-rank real-weight startup, and
  graph/eager logits and state comparisons passed. All 64 output IDs matched
  the preceding capture. Both benches passed serving shadow. Both CU captures
  recorded a failed shadow with a non-reproducible native reference, so full
  native accuracy remains open. Evidence in
  `monokernel_reports/qwen_attn_reduce_20261202/` and
  `profiles/qwen_attn_reduce_spread_512_64_b1_csteps2/`.
- **`qsa: moe.reduce` completed (2026-12-02).** Batch-1 MoE reduction
  spreads 40 peer-read waves from 10 blocks to 40 in the shared post kernel.
  Publish, epoch tags, fences, rank-order FP32 sums and BF16 stores retain
  the original behavior. Larger batches retain the original reader mapping.
  The 20-block candidate was slower than the 40-block candidate in the
  batch-1 TP8 A/B. The selected build reduced median stage 47 from
  27.24 to 22.72 us in that check.
  Same-config TP8 batch-1 graph bench (512→64, seed 42, 2 warmups, 6
  repeats) measured 21.36→21.66 ms mean TPOT and 46.86→46.17 decode
  tok/s. The repeat ranges overlap, so retain the stage-level claim. All
  8 cards started idle and VRAM was balanced at both ending samples.
  Candidate run: `bench_results/qwen_moe_reduce_spread_20261202`.
  The real CU capture's QSA stage-47 median first-start→last-arrival was
  26.08→22.56 us and through last release 29.28→25.92 us (192 windows).
  `moe.peer wait` through release grew 13.44→15.68 us, and paired
  reduce-through-wait was 41.92→41.12 us. The shared GDN path's 576 windows
  measured 29.44→25.76 us for stage 47 and 41.44→39.76 us for the pair.
  Stage 45 remained at 9.28 us for both layer types. Across the eight ranks,
  the median of per-rank mean `post_attention` kernel durations was
  261.82→257.51 us. Perfetto imported 61,440 stage-47 CU spans on 640 tracks.
  The serving binary passed 576 TP8 eager/graph cases and 9,216 bitwise
  tensor comparisons (layers 0/3/32, rows 1/2/4/8). CPU tests passed 114,
  all eight ranks passed real-weight startup and graph/eager state and
  logits equality, and the 64 profile output IDs match the prior build.
  Both benches passed serving shadow. The CU captures recorded a failed
  shadow against a non-reproducible native reference. Evidence in
  `monokernel_reports/qwen_moe_reduce_20261202/` and
  `profiles/qwen_moe_reduce_spread_512_64_b1_csteps2/`.
- **`qsa: top10 select` completed (2026-12-02).** The shared router wave
  reduces a packed key containing the ordered BF16 logit and reverse expert
  ID. This replaces two shuffles per reduction step with one. Signed zeros
  tie on score, expert IDs retain their original ordering, and the FP32
  maximum and probability reductions retain their original trees.
  All 4,384 device rows pass bitwise checks for IDs, weights, and the tenth
  score, including exhaustive BF16 bit patterns, NaNs, infinities, and ties.
  The serving binary passes 576 TP8 eager/graph cases and 9,216 bitwise
  comparisons on layers 0/3/32 and rows 1/2/4/8. CPU regression: 114 passed.
  Matching TP8 graph bench (512→64, batch 1, seed 42, 2 warmups, 6 repeats)
  measured 21.66→20.68 ms mean TPOT and 46.17→48.37 decode tok/s.
  The real QSA stage 41 measured 35.52→23.20 us to last arrival and
  39.20→26.40 us through release (192 windows). GDN measured 35.52→23.04 us
  to arrival and 39.20→26.40 us through release (576 windows).
  All 64 output IDs match, graph/eager state and logits agree across all
  eight ranks, and both benches pass serving shadow. Both CU captures
  recorded a failed shadow against a non-reproducible native reference.
  Perfetto imported 61,440 stage-41 CU spans on 640 tracks.
  Evidence in `monokernel_reports/qwen_top10_20261202/`,
  `bench_results/qwen_top10_20261202/` and
  `profiles/qwen_top10_512_64_b1_csteps2/`.
- **`qsa: output gemv` first candidate rejected (2026-12-02).** Separate
  batch-1 wave-major dispatch spread 160 tiles over 80 CUs instead of 40
  and used a three-chunk load pipeline. The real stage 413 median was
  18.08→13.44 us through release (192 windows), the median per-rank mean
  QSA kernel duration 243.50→238.97 us, and adjacent QSA stages changed
  by at most 0.32 us.
  Perfetto imported 15,360 stage-413 CU spans on 640 tracks. The matched
  512→64 bench measured 20.68→21.82 ms mean TPOT and 48.37→45.83
  decode tok/s, with disjoint six-repeat ranges. The later 20.07/20.81 ms
  repeat pair both loaded the candidate QSA binary (the runtime source
  SHA256 is `66f4880a…` in both runs). That pair measures variation across
  restarts of the same build. The valid matched pair passes serving
  shadow and starts with all eight cards idle. Raw QSA A/B passed 3,168
  bitwise comparisons across two variants. The deployed candidate passed 192 real-weight
  reference checks (worst output nrmse 0.00354). Graph/eager logits and state
  agree on all ranks and the 64 profile output IDs match. Evidence in
  `monokernel_reports/qwen_qsa_output_20261202/` and
  `profiles/qwen_qsa_output_512_64_b1_csteps2/`.
- **`qsa: output gemv` unified mapping accepted (2026-12-02).** One
  wave-major work loop serves every row count with the same FP32 MMAC
  chain per output. Batch 1 assigns two tiles per CU. Batch 2 reuses
  each output weight tile across the two rows on the same CU.
  The real stage 413 median was 13.60 us (baseline 18.08 us, 192
  windows). The median per-rank mean QSA kernel duration was
  238.76 us (baseline 243.50 us), and stages 409–412 were stable.
  Six-repeat TP8 mean TPOT was 20.46 ms, decode 48.88 tok/s. The verified
  preceding baseline was 20.68 ms and 48.37 tok/s, with overlapping
  per-repeat ranges. This supports a QSA stage improvement.
  The deployed library passes 192 real-weight reference checks (worst
  output nrmse 0.00354) and 6,336 bitwise tensor comparisons on 176
  cases. The latter cover rows 1/2 decode and 4/8 MTP verify, both KV
  layouts, ranks 0/7 weight shards, QSA layers 3/47, and eager/graph.
  All eight serving ranks pass startup and graph/eager equality; the 64
  profile output IDs match and the benchmark passes serving shadow.
  Evidence in `monokernel_reports/qwen_qsa_output_20261202/`,
  `bench_results/qwen_qsa_output_unified_20261202/` and
  `profiles/qwen_qsa_output_unified_512_64_b1_csteps2/`.
- **`qsa: softmax+attn` completed (2026-12-02).** Round each lane's
  probability once before the broadcast. The normalizer uses unrounded
  probabilities, and value FMAs and cross-split reductions retain their
  original order. Eight value loads are staged per lane. Keeping the outer
  loop rolled avoids the gfx936 register pressure of the hoist-only build
  (254–256 VGPR for the first candidates versus 114 in the selected
  component candidate). At 512 tokens and batch 1, the token-major /
  transposed component timings were 41.60→37.28 and 48.80→42.76 us.
  Real QSA stage 412 measured 45.92→40.00 us to last arrival and
  49.92→43.84 us through release (192 windows). Stage 413 stayed at
  13.60 us, stage 411 measured 30.56→30.24 us, and the median per-rank
  mean QSA kernel duration was 238.76→230.34 us. Perfetto imported
  15,360 stage-412 CU spans on 640 tracks.
  The matched six-repeat bench measured 20.46→20.72 ms TPOT and
  48.88→48.29 decode tok/s. Both runs pass serving shadow, with overlapping
  repeat ranges. The deployed QSA library is byte-identical to the library
  that passes 6,336 bitwise comparisons on 176 decode/verify cases and
  passes 192 independent QSA reference checks (worst output nrmse
  0.00354). CPU regression: 143 passed. All eight ranks pass startup and
  graph/eager state and logits equality, and all 64 profile output IDs
  match. The CU capture's native shadow reference was not reproducible.
  Evidence in `monokernel_reports/qwen_qsa_softmax_20261202/`,
  `bench_results/qwen_qsa_softmax_20261202/` and
  `profiles/qwen_qsa_softmax_512_64_b1_csteps2/`.
- **`gdn: moe.peer wait` completed (2026-12-02).** At batch 1, block 0
  publishes and waits for the same epoch-tagged consumed flags. After
  stage 47 completes the peer reads, other blocks inject the local MoE
  result while block 0 waits. Kernel completion orders the resulting
  output and the consumed acknowledgements before the next launch. Larger
  batches use the existing stage-48 grid barrier and inject afterward.
  Real GDN stage 48 measured 15.04→11.04 us through last completion
  (576 windows). The median block-0 span was 10.88→8.16 us and the other
  blocks' median wait was 10.88→1.60 us. Paired stages 47–48 measured
  39.52→35.04 us. Layer 32 measured 13.84→10.32 us for stage 48
  (16 windows). On the shared QSA path, stage 48 measured 15.04→11.68 us
  and paired stages 47–48 measured 40.00→35.76 us (192 windows).
  The instrumented stage now records local block completion at batch 1.
  These comparisons use durations within each rank. The merged trace's
  cross-rank check based on all-CU releases reaches 10.31 us residual.
  Perfetto imports 61,440 stage-48 CU spans across 640 tracks and reports
  overlapping slices on overflow tracks. The stage statistics use the
  raw per-rank CU records.
  The serving trace's GDN `post_attention` kernel median was 239.52→239.36 us
  and p95 was 256.80→256.32 us (18,144 kernels per arm). QSA medians were
  240.32→239.68 us (6,048 kernels per arm). The result supports a
  stage-level improvement. The real bench measured 20.72→20.35 ms TPOT
  and 48.29→49.17 decode tok/s with overlapping six-repeat ranges.
  Four variants passed 2,304 TP8 eager/graph cases and 36,864 bitwise
  tensor comparisons, including 576 cases and 9,216 comparisons for the
  selected variant (layers 0/3/32, rows 1/2/4/8). Its tested and deployed
  HIP code objects match by SHA256. CPU regression: 154 passed. All eight
  serving ranks pass graph/eager logits and state equality and the 64
  profile output IDs match. Both benches pass serving shadow; both CU
  captures record failures against a non-reproducible native reference.
  Evidence in `monokernel_reports/qwen_moe_wait_20261202/`,
  `bench_results/qwen_moe_wait_20261202/` and
  `profiles/qwen_moe_wait_512_64_b1_csteps2/`.
- **`qsa: softmax+attn` CU distribution follow-up (2026-12-02).** At
  512→64 with batch 1, each captured decode step had nine token splits.
  Three heads yielded 27 waves of work on the 80-CU grid. The transposed
  KV batch-1 launch now tiles value columns four ways at up to 16 splits,
  producing 108 tasks at the measured shape. Each tile's independent
  arrival counter triggers the original ordered rescale and combine for
  its own columns. The scalar scratch uses idle row slots. This preserves
  the existing 64-token split, per-token FMA order, probability RNE, and
  prefix maximum/normalizer sequence. At longer lengths it uses two tiles.
  Token-major KV and multi-row decode/verify use the regular specialization.
  Both kernel variants fit one cooperative block per CU. Trace merging
  keeps the QSA stage labels and records the original HIP kernel symbol.
  All 6,048 captured QSA decode launches used the column-tiled entry.
  In all 192 real CU windows, the count of CUs doing over 4 us of work
  was 27→80. The median of each window's median CU wait measured
  40.32→6.40 us. Stage 412 measured 40.32→30.24 us to last arrival
  and 44.16→33.60 us through release. The median per-rank mean of the
  entire QSA kernel dropped 230.76→221.10 us. Stages 409–411 and 413
  changed by at most 0.48 us through release.
  In transposed-cache single-card A/B, the 512-token case measured
  42.40→32.80 us at batch 1 and 44.36→44.48 us at batch 2. The
  2047-token input case (timed after four updates) regressed 50.00→54.96
  us at batch 1. The gated short-only candidate also incurred a smaller
  regression for that case and was screened separately. The serving
  measurement here covers the 512→64 workload.
  Six-repeat TP8 mean TPOT was 20.35→19.63 ms and decode was
  49.17→50.95 tok/s against the archived baseline. A fresh baseline in
  a separate worktree measured 20.00 ms and 50.02 tok/s, with overlapping
  TPOT repeat ranges. All eight ranks in the fresh baseline loaded the
  original QSA and kernel source hashes and the frozen QSA binary hash.
  All benchmark runs passed serving shadow. Perfetto imported 15,360
  stage-412 CU spans on 640 tracks, all longer than 4 us.
  CPU regression: 172 passed. The actual serving QSA binary passed 240
  cases and 8,640 bitwise tensor comparisons (layers 3/47, rank 0/7
  shards, decode rows 1/2 and MTP verify rows 4/8, both KV layouts,
  eager/graph), and 224 QSA reference checks through the 8192 context
  configuration (worst output nrmse 0.00378). All eight serving ranks
  passed graph/eager logits and state equality. All 64 profile output
  IDs matched. The CU capture's native shadow reference was not reproducible.
  Evidence in `monokernel_reports/qwen_qsa_balance_20261202/`,
  `bench_results/qwen_qsa_balance_20261202/` and
  `profiles/qwen_qsa_balance_512_64_b1_csteps2/`. The fresh baseline is
  `bench_results/qwen_qsa_balance_baseline_recheck_20261202/`.
- **CU distribution audit of all seven stages (2026-12-02).** The
  baseline is `qwen_qsa_balance_512_64_b1_csteps2`. Counts are the
  median number of CU compute spans longer than 4 us per window.
  Timings are from the raw per-rank CU records. The per-CU counts and
  wave assignments describe different scheduling limits.

  | Stage | Windows | CUs over 4 us / 80 | First start to last release (us) |
  |---|---:|---:|---:|
  | layer 32 GDN mix.normalize | 16 | 4 | 10.16 |
  | GDN attn.reduce | 576 | 40 | 25.12 |
  | QSA moe.reduce | 192 | 40 | 26.08 |
  | QSA top10 select | 192 | 1 | 27.36 |
  | QSA output gemv | 192 | 80 | 12.96 |
  | QSA softmax+attn | 192 | 80 | 33.60 |
  | GDN moe.peer wait | 576 | 35 | 14.56 |

  At batch 1, normalize assigns one CU to each of four residual branches
  and top-10 uses one wave. Output GEMV assigns 160 tiles across 80 CUs,
  two waves per CU. Softmax has 108 tasks across the same grid. The MoE
  wait window includes residual injection. Its longest span is always
  block 0's peer polling, and the median of the other work spans is
  about 4 us. Audit and candidate data are under
  `monokernel_reports/qwen_cu_balance_followup_20261202/`.
  Splitting each 64-element read range into two 32-element ranges
  passed 18,432 bitwise comparisons in the TP8 eager/graph A/B. Those
  candidates assigned all 80 CUs to readers and measured only 37.72→37.52
  us for the attention reduction and 22.48→22.16 us for the MoE reduction
  in that component test. The alternative that assigns peer ranks to
  different lanes is tested separately.
- **`gdn: attn.reduce` peer-parallel reads completed (2026-12-02).**
  The batch-1 grid assigns 32 output elements to each of 80 CUs. Each
  of the four waves reads eight elements from all eight ranks in
  parallel. Lane shuffles put the values back in rank order for FP32
  addition. The epoch protocol, failure stages and output BF16 truncation
  retain their original semantics. The same layout is used after QSA.
  The three candidate peer group sizes 2/4/8 passed 6,912 bitwise checks.
  The eight-rank-per-wave option produced the shortest total post span
  in that screening.
  In the real profile, GDN stage 13 changed 40→80 CUs with compute spans
  over 4 us in all 576 windows. The GDN and QSA stage-13 release medians
  both fell 25.12→14.40 us. GDN median CU wait fell 13.44→4.32 us. GDN
  stages 47–48 together fell 39.36→36.80 us. The median of rank means for
  the entire `post_attention` kernel fell 241.14→229.44 us.
  The same-config six-repeat 512→64 TP8 graph bench measured
  19.63→19.24 ms TPOT and 50.95→51.98 decode tok/s. Both runs pass
  serving shadow. The deployed library passes 576 eager/graph TP8 cases
  and 9,216 bitwise comparisons on layers 0/3/32 and rows 1/2/4/8.
  CPU regression: 154 passed. The eight-rank graph/eager state and logit
  checks pass and all 64 profile output token IDs match the baseline.
  Evidence in `monokernel_reports/qwen_cu_balance_followup_20261202/`,
  `bench_results/qwen_attn_peer_layout_20261202/` and
  `profiles/qwen_attn_peer_layout_512_64_b1_csteps2/`.
- **`qsa: moe.reduce` peer-parallel reads completed (2026-12-02).**
  The batch-1 MoE reduce reuses the 80-CU, eight-rank-per-wave layout.
  The independent baseline for this step already includes the attention
  reduce change. QSA stage 47 changed 40→80 CUs with compute spans over
  4 us in all 192 windows, and 25.44→14.56 us through release. GDN stage
  47 measured 25.28→14.40 us. QSA stage 48 grew 12.32→14.16 us, and its
  paired stages 47–48 fell 36.96→27.84 us. GDN stage 48 grew
  12.32→13.92 us, and the pair fell 36.80→27.28 us. GDN and QSA stage 13
  both measured 14.40 us. Post-attention kernel time across ranks
  (median of per-rank means) dropped 229.44→218.31 us.
  Six-repeat TP8 bench measured 19.24→19.34 ms TPOT and 51.98→51.74
  decode tok/s with overlapping repeat ranges. Both runs pass serving
  shadow. The stage and post-kernel effects justify the scheduling
  change for this workload. The deployed MoE library passes 576 TP8
  eager/graph cases and 9,216 bitwise comparisons (layers 0/3/32 and
  rows 1/2/4/8), with 154 passing CPU tests. All eight graph/eager
  logit/state checks passed, and the 64 profile output IDs match.
  CU captures for both reduce changes report a non-reproducible native
  shadow reference. Evidence in `monokernel_reports/qwen_cu_balance_followup_20261202/`,
  `bench_results/qwen_moe_peer_layout_20261202/` and
  `profiles/qwen_moe_peer_layout_512_64_b1_csteps2/`.
- **Grouped `qsa: top10 select` screening (2026-12-02).** An eight-CU
  fold groups the 512 logits and stores up to 16 leading keys per group.
  The final wave merges the presorted lists before the original tie guard.
  The TP8 real-weight candidate passes 576 eager/graph cases and 9,216
  bitwise comparisons. The initial single-block synthetic harness
  disagreed with the reference. A separate producer/consumer launch
  harness passes all 4,384 BF16 rows, including every bit pattern, ties,
  signed zeros, non-finite values and fewer than ten valid logits.
  In the interleaved batch-1 component screen against the deployed MoE
  build, stage 40 grew 4.32→6.24 us, stage 41 fell 24.64→21.56 us, and
  combined stages 40–41 fell 29.12→27.96 us. The whole
  post-through-stage-48 span grew 223.08→226.96 us. This candidate is
  rejected at screening. The remaining one-wave top-10 and four-CU
  layer-32 normalize windows are recorded in the CU audit.
- **Parallel `qsa: top10 select` (2026-12-03).** The 11:06:40 user
  capture confirmed a single long wave in all 192 batch-1 QSA stage-41
  windows. Stage 40 now sorts eight 64-expert groups and retains 16
  packed keys per group. In stage 41, one wave per CU ranks one of the
  80 local top-ten candidates using ballots over the compact lists.
  Stage 49 runs the original tie guard and computes exponentials by
  selected lane, preserving the ascending FP32 sum. Extreme and
  nonfinite maxima use the original selection/weight path. Multi-row
  post launches use their original selection algorithm.
  In the matched 512→64 graph capture, the QSA stage-41 longest-CU
  median fell 23.20→2.88 us and the release median fell 26.88→6.88 us.
  CUs with compute spans over 2 us went from a median 2 to 72 of 80.
  Including the fold, added barrier and guard, QSA routing through
  release fell 33.12→28.80 us. GDN fell 33.12→28.64 us across 576
  windows. The median of rank means for `post_attention` fell
  218.11→212.86 us. Perfetto imported 61,440 CU spans on 640 tracks
  for each of stages 41 and 49. All 64 generated IDs and all eight
  ranks' router-guard counters match the baseline profile.
  Matched six-repeat TP8 graph bench (MTP off, batch 1, 512→64,
  seed 42, two warmups) measured 19.34→18.52 ms mean TPOT and
  51.74→54.04 decode tok/s, with overlapping repeat ranges. Both
  benches passed serving shadow on all ranks. Both CU captures
  had non-reproducible native shadow references. Graph/eager logits
  and state agree on all eight ranks. The serving binary passed 576
  real-weight TP8 eager/graph cases and 9,216 bitwise comparisons
  across layers 0/3/32 and rows 1/2/4/8. The 5,792-row BF16 comparison
  checks IDs, weights and tenth score bitwise, including every bit
  pattern, ties, signed zero, scarce valid keys and extreme maxima.
  Targeted CPU tests: 134 passed. The same serving binary also passed
  fresh MTP-off 130,000-token retrieval and 130,000→128 generation.
  All three codes were correct, and the eight ranks recorded 22 and
  127 graph replays respectively with exact fused-operator counts.
  Retrieval IDs match the previous build. The free-form continuation
  differs while retaining the correct code prefix. Evidence in
  `monokernel_reports/qwen_top10_parallel_20261203/`,
  `bench_results/qwen_top10_parallel_20261203/`, and
  `profiles/qwen_top10_parallel_512_64_b1_csteps2/`.
- **MTP on/off on the 512→64 random-ID benchmark (2026-12-03).**
  `bench_results/20261203_133844_qwen_mono_graph_b1_512-64_r3` used
  EAGLE steps 3, topk 1, draft tokens 4, native draft graphs and the
  fused target verify graph on all eight ranks. The two verify env
  variables alone in `bench_results/20261203_134338_qwen_mono_graph_b1_512-64_r3`
  left `speculative_algorithm` unset. Prompt hashes, compiled post/QSA
  binaries, seed 42 and the three-repeat batch-1 workload match.
  MTP off/on measured 18.13/26.12 ms TPOT and 55.15/38.29 decode tok/s.
  MTP reports accept length 1.8824 and rate 0.2843 on all three repeats.
  The timed runs did 189 ordinary decode replays or 102 target verify
  replays across three requests. Dividing the MTP client decode windows
  by verify count gives 48.40 ms per round including native draft,
  verify and serving overhead. At that round cost, matching off requires
  about 2.67 post-TTFT output tokens per round. Eager/graph logits and
  state match on all ranks. The MTP warmup native shadow did not reproduce
  its logits (native-repeat nrmse 0.077–0.088), though all four argmax IDs
  agreed. These two runs quantify on/off speed for this random prompt.
  The same-prompt EAGLE control (`bench_results/qwen_native_eagle_512_20261203`)
  completed after the shared filesystem recovered. Native measured
  26.68 ms TPOT / 37.67 decode tok/s, with accept lengths 2.21, 1.83
  and 1.94 (mean 1.99). Mono's 1.88 lies inside that range. Native
  also has low acceptance on this random prompt.
  A mono phase capture correlated HIP launches with 34 rounds per rank
  on all eight ranks. Median GPU spans including local gaps were
  draft 5.59 ms, verify 39.31 ms and draft extend 5.94 ms. The target
  verify graph itself took 36.36 ms, with the 48 post-attention kernels
  summing to 17.61 ms per round. The median start-to-start round was
  53.99 ms and no attributed GPU spans overlapped across phases.
  Warmup and profiled output IDs matched, and TPOT was 26.59 ms without
  capture vs 28.95 ms under capture. The phase spans quantify where
  time goes under profiling. Measurements, raw profiles and round
  attribution are in `monokernel_reports/qwen_mtp_512_20261203/`.
- **4/8-row MTP post specialization (2026-12-03).** `flash_post`
  dispatches those rows to `post_attention_verify`. Ordinary 1/2-row
  launches keep the original scheduling path and the `post_attention`
  entry point. The verify HC down/up tiles reuse a weight load across
  four input rows, each with the original sequence of FP32 MMACs and
  BF16 conversions. A device probe confirmed that the first four
  columns are accumulator element 0 in lane groups 0–3. Gate/up fold
  writes the BF16 SiLU-product activation once per expert input, and
  down projection preloads all five K steps before the same MMAC chain.
  These changes reuse existing scratch and barrier stages. Profiler
  filtering and stage alignment recognize the verify entry as post.
  Real-weight TP8 screening measured the complete post window through
  stage 48 at 406.56→339.48 us for 4 rows and 636.48→497.28 us for
  8 rows. The two candidate variants passed 18,432 bitwise comparisons
  across eager/graph and rows 1/2/4/8. Targeted CPU regression: 152
  passed. In the matched 512→64, batch-1 MTP graph bench, TPOT fell
  26.12→24.53 ms and decode rose 38.29→40.77 tok/s. Accept length
  stayed 1.88 and all 64 profiled token IDs match the prior build.
  In the real eight-rank profile, target verify graph time fell
  36.36→33.43 ms and its post kernel sum fell 17.61→14.43 ms per
  round, across 34 rounds per rank. Graph/eager state and logits
  match on all ranks. The native MTP shadow reference remains
  non-reproducible. The deployed binary passed 576 real-weight TP8
  cases and 9,216 bitwise checks. It passed MTP-on 130,000-token
  retrieval and 130,000→128 generation with the right codes and exact
  fused counters on all eight ranks. The retrieval IDs match the
  previous build, and the free-form continuation differs.
  The first MTP-off bench measured 18.13→18.41 ms. A fresh six-repeat
  before/after pair, with the optimized build run first, measured
  18.213→18.207 ms TPOT and 54.91→54.93 decode tok/s. The two off
  profiles match all 64 output IDs, and each rank ran 63 ordinary
  graphs. Per-graph median post sums were 8.387→8.393 ms, with both
  serving shadows passing. The initial baseline recheck rejected a
  cache rewritten by the binary section dump. It was restored from a
  copy matching the original SHA256 before the passing run. Evidence
  in `monokernel_reports/qwen_mtp_opt_20261203/`.
- **Long-context Qwen Agent MTP comparison (2026-12-03).** Copilot's
  client logs agree with the user's reported pattern. For turns at or
  above 108k input tokens, weighted decode throughput was 36.52→45.40
  tok/s on mono and 20.69→45.59 on native when enabling MTP. The client
  logs omit acceptance counts. A controlled TP8 batch-1 replay used the
  same reconstructed 108,043-token Agent input on both paths (108,867
  tokens in the original call), temperature 0.1, seed 42, 320 generated
  tokens, full decode graphs and radix off. Plain mono/native requests
  took 59.28/57.28 ms per verify round including serving overhead, with
  acceptance lengths 2.71/3.40 and 45.60/59.25 decode tok/s. The profiled
  requests had acceptance lengths 3.30/3.05 and 53.72/49.64 tok/s.
  Acceptance varied across requests, with opposite rankings in these
  two samples. The captured round start-to-start medians were
  60.97/60.98 ms across 95/103 complete rounds per rank on all eight
  ranks. Mono/native GPU phase spans in ms were draft 5.32/5.68,
  target verify 47.65/49.53 and draft extend 5.37/2.61. The target graph
  itself took 44.80/48.84 ms. Mono's shorter target graph did not reduce
  full round time. Draft-extend graph spans were 3.64/2.31 ms. The three
  rank-0 AITER all-reduces in that graph totaled 0.61/0.09 ms per round
  at the median. The causes of the remaining phase and collective time
  differences are open. Within the mono target graph, QSA, post and GDN sum
  to 17.06, 14.50 and 11.15 ms per round respectively. The first
  graph/eager check passed and the native shadow reference was
  non-reproducible. Both test listeners exited. Raw traces and aggregate
  evidence in `monokernel_reports/qwen_agent_mtp_20261203.1qnw_oqy/`.
- **Long-context Qwen MTP QSA index scores (2026-12-03).** The long
  verify path keeps each request's four rows of index queries in
  registers. Two 32-lane groups per wave score separate compressed
  keys. Each lane forms two partials, adds the pair that previously met
  at shuffle offset 32, and runs the same remaining FP32 reductions.
  BF16 inputs, head accumulation order and top-512 ordering are
  preserved. The specialization applies to regular four-row verify
  groups once the score buffer spans at least four chunks.
  On the matched 108,043→320 Agent replay, real stage 409 measured
  574.88→185.44 us and the QSA kernel 1436.24→1054.24 us across
  384 windows. Chunk sort, merge, and attention-score medians changed
  by at most 0.96 us. Stage 412 measured 144.48→151.52 us.
  In the HIP trace, the target verify graph fell 46.12→41.54 ms,
  its QSA sum fell 17.22→12.65 ms, and the whole round fell
  62.37→57.38 ms across 108/104 complete rounds per rank. Draft
  extend measured 5.45→5.29 ms. The plain Agent replay measured
  59.50→55.13 ms per round and 50.58→49.46 tok/s, with acceptance
  lengths 3.02→2.74. The shorter round improved latency at equal
  acceptance, and replay acceptance varied.
  Matched three-repeat `bench_flash_next.py` at 108,043→64,
  batch 1, graph on, MTP on, seed 42 and one warmup measured
  24.62→20.45 ms TPOT and 40.79→49.89 decode tok/s, with mean
  accept lengths 2.47→2.84. Decode windows divided by verify rounds
  gave 59.64→56.04 ms. Both runs attached the same device-stage
  recorder and all eight GPUs started idle. Both passed graph/eager
  checks on eight ranks. Both had non-reproducible native shadow
  references and a failed native shadow.
  Targeted CPU tests passed 170. The deployed binary matched the
  component test binary and passed 8,320 bitwise comparisons in 208
  cases, including index scores, both KV layouts, eager/graph, decode
  rows 1/2, verify rows 4/8, layers 3/47, rank 0/7 weight shards and
  sequence lengths through 262,133. The 2,047-token component's stages
  409–413 took about 4–6 us more in some ordinary decode cases. No
  end-to-end MTP-off throughput was measured in this comparison.
  The owned test listeners exited. Evidence in
  `monokernel_reports/qwen_long_mtp_qsa_20261203.goule3ud/`.
- **Qwen MTP draft-extend peer-check scheduling screened (2026-12-04).**
  The TP8 Agent baseline's verify graphs finish within a median 2.4 us
  across ranks. The synchronous failure-stage read returns across 60.4 us.
  After that read, CPU work takes another 4.40 ms to enqueue the draft
  extend graph at the median. Its first AITER all-reduce spans 1.19 ms
  from first rank start to last rank finish, with 1.15 ms arrival skew.
  Two candidates copy the stage word asynchronously to pinned memory
  directly after verify. One waits for its own event at EAGLE worker exit.
  The other checks after the scheduler's existing result-copy event and
  before the result processor receives tokens. Both keep the first
  graph/eager validation and synchronous fallbacks. The first collective's
  arrival spread falls to 105/104 us and its full rank span to 164/164 us.
  Draft extend GPU spans fall 5.42→3.53/3.55 ms. Target verify graph
  medians grow 40.21→45.00/43.97 ms. Entire round medians are
  56.50→64.94/56.89 ms over 102/103/114 rank-aligned rounds using the
  same reconstructed 108,043→320 Agent input.
  Matched graph/MTP-on `bench_flash_next.py` at 108043→64,
  batch 1, one warmup, three repeats and seed 42 gives TPOT
  23.08→22.99/22.63 ms and decode 43.39→44.33/44.28 tok/s.
  Accept lengths are 2.43→2.56/2.50. Client time per verify
  round measures 55.19→57.01/55.56 ms. Both candidates passed 173
  CPU tests, and graph/eager checks passed for all ranks at batch 1.
  The scheduler-event candidate also returned both batch-2 responses
  and passed graph/eager checks on all ranks before the service hit a
  ROCr insufficient-scratch fault. A fresh service on the restored
  baseline also faulted during batch 2 after a full capture. The HSA
  queue dump named `post_attention_verify`. The restored baseline with
  profiling disabled completed three batch-2 waves (512→16), returned
  identical output IDs across waves, and passed all eight graph/eager
  checks at both widths. Each rank recorded 18 batch-2 verify replays.
  The profiler's role in the runtime faults remains open.
  The paired captures show shorter draft extend without a shorter
  full round, so both candidates were reverted. Restored-path CPU tests
  passed 170. Patches, benchmark results, eight-rank profiles and
  arrival statistics are in `monokernel_reports/qwen_draft_extend_20261204/`.
- **Live Qwen Agent MTP capture after 1000 generated tokens (2026-12-04).**
  A scheduler hook armed the profiler from the request's committed output
  length. The live 114,379-token prompt ran at batch 1 with TP8, Mono,
  MTP and decode graphs. The two complete rounds advanced output length
  1001→1005→1009 on every rank. Perfetto imported all 48 draft, target
  verify and draft-extend spans across eight rank tracks. The merged gzip
  is 568,563 bytes. Across-rank median target verify GPU phase spans
  were 46.77 and 43.62 ms, with HIP graph spans of 42.19 and 40.35 ms.
  The first draft-to-draft interval was 66.56 ms from the earliest rank's
  GPU start. Grouping the kernels linked to each graph launch gave median
  post/GDN/QSA sums of 14.44/11.15/12.63 ms over 16 rank-rounds. The
  archived 512→64 MTP-on profile of the preceding build measured
  14.43/11.14/4.93 ms over 272 rank-rounds. Its verify graph took 33.43
  ms. The archived MTP-off short graph took 15.87 ms per token over 504
  rank-rounds. This is a cross-build comparison. The service logged an
  HSA VMFault after all ranks exported their traces, and the scheduler
  exited with SIGSEGV. The cause of the VMFault remains open. Evidence and
  collection code are in
  `profiles/qwen_live_agent_mtp_after_1000_20261204/`.
- **Live Qwen Agent MTP operator profile (2026-12-04).** The same
  request-level trigger attached the device stage recorder only for two
  graph rounds. The live batch-1 request had 109,523 input tokens and
  advanced its output count 1000→1004→1006. All eight ranks exported two
  complete rounds with no dropped stage records. The 1,026,432-byte
  merged Perfetto trace contains 48 MTP phase spans and 23,664 aligned
  device stage spans, including 192 QSA index-scores spans. The service
  stopped making decode progress after export and reported a detokenizer
  heartbeat timeout. The traces had already passed the merge checks.
  Evidence in `profiles/qwen_live_agent_mtp_operator_after_1000_20261204/`.
- **Live Qwen Agent MTP per-CU profile (2026-12-04).** In a real
  108,414-token batch-1 request, two target verify graph replays advanced
  the output count 1002→1006→1009. The device timing buffers were attached
  for those replays. Each of the 80 blocks on each rank recorded 6,112
  marks, with zero dropped records and zero within-launch CU migrations.
  The 58,188,454-byte Perfetto gzip imported 640 physical CU tracks and
  all 1,893,120 compute and 1,893,120 barrier-wait spans. Perfetto moved
  41,467 overlapping slices to overflow tracks. Rank clocks were fitted
  to peer-barrier releases, with a maximum retained residual of 1.62 us.
  This capture used device counters without Kineto. The live request
  continued decoding after export and the listener passed its health
  check. The trace, compressed raw marks and capture metadata are in
  `profiles/qwen_live_agent_mtp_per_cu_after_1000_20261204/`.
  The wait-free view preserves all CU compute timestamps. In each of the
  576 GDN stage-312 windows, only blocks 0–5 had compute spans above 4 us.
  Their median prior-release-to-arrival span was 76.16 us. The other 74
  blocks measured 1.76 us before arrival and 78.72 us in the barrier.
  The whole-grid stage median was 81.28 us and summed to 2.93 ms across
  36 GDN layers per rank and verify round. In verify, stage 312 includes
  recurrence across all four draft rows plus RMSNorm and gating. The
  existing four-quarter recurrence split at stage 315 is decode-only.
  On the same four-row verify trace, GDN post stages 13/41/47 used
  40/4/40 CUs above 4 us in every one of their 576 windows. Whole-grid
  release medians were 32.96/27.36/30.56 us and p95 values were
  36.16/40.80/38.32 us. The 192 QSA post windows have the same CU counts
  and 31.44/27.20/30.56 us release medians. Both reductions run 10,240
  values through 40 blocks with 256 threads each. The peer-parallel
  reduction and parallel top-10 ranking are single-row specializations.
  QSA stage 416 has four rows of 27 valid chunks in a 32-list layout.
  Striding the 128 slots by the 80-block grid assigns zero, one and two
  real sorts to 5/42/33 blocks in all 192 windows. Their median compute
  spans were 2.72/74.08/137.92 us. Whole-grid stage 416 measured 145.60 us
  through release, summing to 1.75 ms per rank and verify round. The sort
  through final top-512 stage measured 247.36 us including five merge
  barriers. Evenly assigning the 108 valid sorts to 80 blocks still
  leaves 28 blocks with two full sorts each.
- **MTP verify GDN recurrence split (2026-12-04).** Each head's 128
  value rows are sharded over four blocks. Each shard replays the four
  steps on its own state rows, keeping the exact FP32 snapshots and
  BF16 recurrent output. A grid barrier precedes the shared row/head
  RMSNorm and gate. The matched 108,043-token Agent replay measured
  6→24 working CUs in all 576 recurrence windows and 80.48→42.56 us
  from barrier 311 release through 312 release, including the separate
  gate. The full marked GDN kernel fell from about 337 to 302.40 us.
  The matched 108,043→64 TP8 graph bench measured 23.39→23.79 ms TPOT
  and 42.78→42.29 tok/s over three repeats with overlapping ranges.
  The frozen 1,040-output Agent replay measured 56.42→54.60 ms per
  verify round with accept lengths 2.80→3.16. Output continuations
  varied across restarts. Graph/eager state and logits matched on all
  eight serving ranks. The native reference passed 132 component
  cases, and the actual serving binary matched 1,080 tensor bit
  comparisons in 120 real-weight eager/graph decode/verify cases,
  including padded slots and scratch indices. CPU checks: 125 passed.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/`
  under `base/` and `gdn/`.
- **MTP verify parallel top-10 (2026-12-04).** Each row forms its own
  eight sorted groups and ranked keys. Four rows use all 320 waves to
  rank the candidates. The row-local tie guard, ordered exponential
  sum, and extreme-value fallback are retained. From the router dot
  barrier through the guard, GDN/QSA post medians fell from 33.60/33.76
  to 27.36/27.28 us. GDN stage 41 fell from 27.36 to 6.88 us with the
  guard measured in stage 49. The full marked GDN and QSA post medians
  were 342.56→335.36 and 344.64→333.76 us. The matched 108,043→64
  bench measured 23.79→25.00 ms TPOT and 42.29→40.31 tok/s with
  overlapping repeat ranges and accept lengths 2.38→2.18. The 1,040
  output Agent replay measured 54.60→52.16 ms per verify round with
  accept lengths 3.16→3.06. CPU checks: 125 passed. The serving Post
  library passed 9,216 tensor bit comparisons across 576 real-weight
  TP8 eager/graph cases on layers 0/3/32 and rows 1/2/4/8. Eight-rank
  serving graph/eager state and logits agree. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/top10/`.
- **Four-row verify attention TP reduction (2026-12-04).** The 80
  blocks reduce 128 contiguous values each, using the already-published
  local BF16 values directly and preserving rank-order FP32 addition.
  The two-peer-lane trial reached 80 working CUs but did not shorten
  stage 13. Interleaved real-weight TP8 screening favored the contiguous
  mapping with direct local reads on layers 0/3/32. In the matched
  serving capture, stage 13 used 40→80 CUs in all GDN and QSA windows
  and measured 32.48→27.52 and 31.92→27.44 us through release. Stage 11
  grew 0.16 us and stage 20 fell 0.16 us. Whole marked post medians on
  GDN/QSA fell 335.36→331.04 and 333.76→330.72 us. The matched bench
  measured 25.00→20.96 ms TPOT and 40.31→47.78 tok/s, with accept
  lengths 2.18→2.47. Agent replay round time was 52.16→51.79 ms.
  CPU checks: 125 passed. The deployed library passed 576 real-weight
  TP8 eager/graph cases and 9,216 bitwise comparisons, and serving
  graph/eager checks passed on all ranks. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/` under
  `attn/`, `attn-screen/` and `attn-local/`.
- **Four-row verify MoE TP reduction (2026-12-04).** The MoE reader
  reuses the accepted 80-block attention reduction mapping and takes
  its local value from the published BF16 mixture. Compared with the
  attention-only build, stage 47 used 40→80 CUs in every window and
  fell 30.64→26.88 us on GDN and 30.56→26.72 us on QSA. Stage 48
  medians grew 12.80→13.60 and 13.20→13.76 us. From barrier 45 release
  through barrier 48 release, the medians fell 43.36→39.52 and
  43.20→39.92 us. Whole marked post time fell to 327.20 us for both
  layer types. The matched bench measured 20.96→21.84 ms TPOT and
  47.78→46.02 tok/s with overlapping repeats. Agent round time was
  51.79→51.91 ms. The stage improvement is isolated from throughput
  run variance. CPU checks: 125 passed. The deployed Post library
  passed 576 real-weight TP8 eager/graph cases with 9,216 exact tensor
  checks. Serving graph/eager state and logits agree on all ranks.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/moe/`.
- **Balanced QSA verify chunk sort (2026-12-04).** Four-row verify
  packs real chunks ahead of filler writes while keeping the existing
  chunk coordinates and merge tree. Bitonic exchanges within 64-entry
  groups use wave shuffles with the same score/index comparison. The
  108 real sorts distribute as 52 single-sort and 28 double-sort blocks.
  All 192 serving windows go from 75 to 80 working CUs. Stage 416 drops
  145.44→74.40 us through release, stage 409 measures 187.52→186.56
  us, and all five merge stages plus final selection take 101.12→101.44
  us. The marked QSA kernel median falls 1087.12→1005.60 us. The matched
  bench measures 21.84→22.32 ms TPOT and 46.02→44.83 tok/s with
  overlapping repeat ranges. Agent replay round time falls 51.91→50.78
  ms. The deployed QSA binary passed 1,728 bitwise checks across 192
  real-weight eager/graph cases with ranks 0/7, layers 3/47, both KV
  layouts and verify contexts through 261,997 tokens. It passed 96
  native component cases (worst output nrmse 0.00374). CPU checks:
  144 passed. Serving graph/eager state and logits matched on all
  eight ranks. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/qsa/`.
  Across all five changes, the matched 108,043→64 bench measured
  23.39→22.32 ms TPOT and 42.78→44.83 tok/s. The 1,040-output replay
  measured 56.42→50.78 ms per verify round and 49.50→53.15 tok/s at
  accept lengths 2.80→2.70. The full native serving shadow remains
  failed in both arms. The test services exited and all eight cards
  returned to zero reported memory and compute usage.
- **Live per-CU check of the five MTP changes (2026-12-04).** All
  eight ranks loaded the same GDN, Post and QSA binaries as the final
  benchmark arm. The live 124,203-token request advanced output count
  1001→1005→1009. In all 576 GDN windows, stages 315/312 each had
  24 CU compute spans above 4 us, and stages 13/47 each had 80. The
  stage-41 ranking counts above 2 us were 80 in 524 windows, 79 in 50,
  and 78 in two. All 192 stage-416 windows had 80 spans above 4 us.
  Perfetto imported two rounds on 640 CU tracks with zero wait slices.
  The request continued decoding after capture and the listener passed
  a health check. Evidence in
  `profiles/qwen_live_agent_mtp_per_cu_optimized_20261204/`.
  A follow-up audit of the two split stages found exactly 24 active
  blocks in all 576 recurrence windows (315), with 28.80 us median
  compute on those blocks and 31.36 us median wait on the other 56.
  The whole-grid median is 33.92 us, totaling 1.219 ms per rank and
  round. The router guard and weights (49) use four blocks in all 576
  GDN and 192 QSA windows. GDN through-release p50/p95/max are
  13.60/27.04/41.76 us. Stage 49 sums to 0.630 ms in GDN and 0.196 ms
  in QSA per rank and round. The guard code serially recomputes flagged
  full-K dots within each row's wave. The raw trace contains no expert
  recomputation counts per window.
- **MTP GDN recurrence split (2026-12-04).** A one-request verify launch
  assigns eight 16-value slices per head. Two-request verify still uses
  four 32-value slices per head, so both plans schedule 48 blocks. FP32
  state updates, per-step snapshots and BF16 results retain their
  operation order. The matched 108,043-token Agent replay's 576 stage-315
  windows measured 24→48 CUs with compute spans over 4 us, and
  33.92→25.12 us median through release. Recurrence plus gate/core
  measured 42.40→33.60 us and the GDN kernel median measured
  301.12→293.28 us. The matching three-repeat 108,043→64 TP8 MTP graph
  bench measured 22.32→20.48 ms TPOT and 44.83→48.86 decode tok/s,
  with accept length 2.32→2.46. Agent client time per verify round
  measured 50.78→49.94 ms, with accept length 2.70→3.37.
  Targeted CPU tests passed 125 cases. The real-weight GDN comparison
  passed 1,080 bitwise tensor checks in 120 eager/graph cases, including
  invalid state and scratch indices, and 132 reference checks passed.
  All eight serving ranks passed the graph/eager check. The full native
  serving shadow remains failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/recurrent8/`.
- **Parallel MTP router guard (2026-12-04).** The router fold records
  midpoint masks from the same two half-K sums. Each eligible 16-expert
  tile can run the original full-K recomputation on an independent wave,
  sharing one dot chain across the flagged experts in that tile.
  Ranked weights keep the original FP32 sum order. If any rounded logit
  changes, only the affected rows rerank before a conditional barrier.
  In the matched replay, GDN stage 49 measured 13.76→6.96 us at p50 and
  27.04→21.44 us at p95. Its full routing window after stage 39 measured
  27.36→21.28 us at p50 and 40.80→35.68 us at p95 across 576 windows.
  The same window after QSA measured 27.36→21.44 us at p50 and
  41.35→36.00 us at p95 across 192 windows. Stage 40 grew by 0.64 us
  and stage 42 by at most 0.80 us at the median. The complete marked
  Post median fell 329.12→324.32 us after GDN and 330.40→323.12 us after
  QSA. No logits were corrected in the two traced rounds. The component
  replay exercised stage 62 on all eight combinations of layers 0/3,
  rows 4/8, and eager/graph, with 40,320 bitwise tensor comparisons across
  2,520 cases. The main TP8 suite passed 576 cases and 9,216 bitwise
  comparisons. The serving binary matched the tested binary on all
  eight ranks, and all eight graph/eager checks passed. CPU regression
  passed 161 with five skips. The gfx950 registry suite could not collect
  with this SGLang installation. Both guard diagnostic switches compile.
  The matched three-repeat 108,043→64 TP8 MTP bench measured
  20.48→22.55 ms TPOT and 48.86→44.53 decode tok/s as accept length
  varied 2.46→2.27. The identical 1,040-output Agent input measured
  49.94→49.93 ms per verify round with accept length 3.37→3.21.
  The full native serving shadow remains failed. The test listener
  exited and all eight cards returned to zero memory and compute usage.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/guard-tiles/`
  and `profiles/qwen_agent_mtp_recurrence_guard_20261204/`. The latter
  contains the two rounds from output counts 1003→1007→1011, with
  640 CU tracks and no wait slices.
- **QSA top-512 merge (2026-12-04).** The first bitonic compare is
  folded into the list loads. It puts the 512 winners in the retained
  half. The remaining three inter-wave exchanges and the six intra-wave
  exchanges use the original score-first, index-second order. The latter
  run in wave shuffles. Across 192 matched Agent windows, the median
  from stage 416 release to the last stage 417 release fell
  90.96→55.04 us. Through stage 410 it fell 100.96→64.96 us.
  The marked QSA kernel fell 1004.08→967.84 us at the median.
  Stage 409 and 416 medians changed 186.88→186.72 and 74.40→73.60 us.
  The 108,043→64 three-repeat TP8 MTP bench measured 22.55→20.53 ms
  TPOT and 44.53→48.83 decode tok/s with accept lengths 2.27→2.44.
  The fixed-input Agent replay measured 49.93→49.26 ms per verify round
  at accept length 3.21 in both arms. Its generated continuations differed.
  The deployed QSA library passed 192 eager/graph cases and 1,728
  bitwise tensor comparisons covering four and eight verify rows,
  real-weight rank 0/7 shards, both KV layouts, and up to 261,997 tokens.
  It passed 96 native QSA checks. All eight serving graph/eager checks
  passed. CPU regression passed 149. The full native serving shadow
  still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/merge-top512/`.
- **Fused final QSA merge and index expansion (2026-12-04).** The last
  pair for each row expands token indices from LDS, or from the sole
  surviving list if its right half is empty. The final merge and expansion
  share stage 410, removing one grid barrier. Short rows in a mixed batch
  expand directly in that stage. Relative to the top-512-only arm, the
  matched serving routing window from 416 release through 410 release
  measured 64.96→56.00 us at p50 and 66.40→57.76 us at p95 across 192
  windows. The final merge and expansion together measured 20.64→11.84 us
  at p50. The marked QSA kernel measured 967.84→964.64 us at p50.
  Stage 409 and 416 measured 186.72→186.56 and 73.60→73.92 us.
  Stage 411 measured 214.24→218.72 us. The matched three-repeat bench
  measured 20.53→19.70 ms TPOT and 48.83→50.77 decode tok/s as accept
  length rose 2.44→2.53. Agent replay verify time measured 49.26→49.37 ms
  as accept length rose 3.21→3.30. Generated continuations differed.
  CPU regression passed 149. The deployed QSA binary passed 192 eager/graph
  cases and 1,728 bitwise checks, including mixed-length requests with
  empty right lists, and 96 native QSA cases. All eight serving ranks
  passed graph/eager checks. The full native serving shadow still failed.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/merge-final/`
  and `profiles/qwen_index_merge_optimized_20261204/`. Perfetto read both
  verify rounds at output counts 1001→1005→1006 on 640 CU tracks with
  zero wait slices. The test service exited and all eight cards were idle.
- **Full-grid single-request GDN recurrence (2026-12-04).** Verify assigns
  the six heads to 80 blocks in groups of 13 or 14 blocks. Each block owns
  nine or ten state rows. Its waves prepare Q/K for the draft steps in
  parallel. Each half-wave keeps the FP32 state for its rows in registers
  across the chain and stores every step's snapshot for commit.
  In the matched 108,043-token Agent replay, all 576 stage-315 windows
  had 48→80 CUs with spans over 4 us. Stage 315 measured 24.96→18.08 us
  at p50 through release and 25.44→18.56 us at p95. Stages 315 and 312
  together measured 33.28→26.56 us from the stage-311 release. The entire
  marked GDN kernel measured 292.64→285.76 us at p50. Adjacent stages
  311, 312, 316, and 317 moved by at most 0.16 us at p50.
  The three-repeat 108,043→64 TP8 MTP bench measured 19.70→20.97 ms TPOT
  and 50.77→47.72 decode tok/s with accept lengths 2.53→2.37. Agent
  client time per verify round measured 49.37→48.97 ms with accept
  lengths 3.30→3.09. Generated continuations differed across the runs.
  The change passed 149 CPU tests, 1,080 bitwise tensor comparisons in
  120 real-weight eager/graph cases, and 132 reference checks. Coverage
  includes two-request verify, ordinary decode, and invalid slot/scratch
  indices. All eight serving ranks passed graph/eager equality. The full
  native serving shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/recurrent-grid/`
  and `profiles/qwen_gdn_recurrent_grid_20261204/`. Perfetto verified two
  rounds at output counts 1000→1004→1008 across 640 CU tracks, with zero
  wait slices. The test server exited and the eight cards were idle.
- **Dedicated GDN BA waves (2026-12-04).** Four-row verify previously
  appended all four full-K BA dots to block 32, after six QKVZ tiles per
  wave. That block was the last arrival in all 576 windows. BA now has one
  reserved wave on each of four blocks. The other waves process the same
  QKVZ quarters in wave-major order. The K chains, FP32 fold and BF16
  stores use the same arithmetic. Block 32's median compute fell
  85.28→59.52 us. The median gap from the typical CU to the last arrival
  fell 30.68→2.40 us. Stage 316 through release fell 90.08→66.08 us at
  p50 and 91.20→68.00 us at p95. Stage 310 changed 8.32→7.52 us and stage
  315 changed 18.08→18.88 us at p50. The marked GDN kernel p50 fell
  285.76→258.56 us. The matched three-repeat TP8 MTP bench measured
  20.97→20.31 ms TPOT and 47.72→49.29 decode tok/s with accept lengths
  2.37→2.40. The Agent replay measured 48.97→48.16 ms per verify round with
  accept lengths 3.09→3.25. There were 149 passing CPU tests, 120 exact
  real-weight eager/graph cases with 1,200 bitwise tensor comparisons
  including BA, and 132 passing GDN reference checks. All eight serving
  ranks passed graph/eager validation. Full native serving shadow still
  failed. Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/ba-waves/`.
- **Overlap verify MoE inject with peer acknowledgement (2026-12-04).**
  After stage 47 releases, blocks 1–79 inject the local results while
  block 0 waits for all peers to acknowledge the epoch. The same stream
  orders the next kernel after both operations. The serving timeline had
  80 CU spans over 4 us in all 576 GDN and 192 QSA stage-48 windows.
  Measured from the last stage-47 release through the first CU start of
  the next marked kernel, the median GDN tail moved 19.68→18.88 us and
  QSA 18.24→16.48 us. This window includes residual injection in both
  builds. The full Post-start-to-next-start median changed
  329.12→331.28 us on GDN and 327.52→325.44 us on QSA. The single
  block-0 acknowledgement span measured 8.96→9.84 us on GDN and
  9.12→9.76 us on QSA. Stage 47 medians changed 27.04→26.72 us and
  26.40→26.72 us respectively. Stage 316 retained its 66.08 us p50.
  The matched bench measured 20.31→20.89 ms TPOT and 49.29→48.03 decode
  tok/s, with accept lengths 2.40→2.35. Fixed-input Agent round time fell
  48.16→47.85 ms at accept length 3.25 in both runs.
  The deployed Post passed 576 real-weight eager/graph cases with 9,216
  bitwise tensor comparisons over rows 1/2/4/8. All eight serving ranks
  passed graph/eager validation. CPU regression passed 149 tests. The
  parallel library prewarm segfaulted after the TP8 check passed, and a
  serial retry loaded all five libraries successfully. Full native
  serving shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/verify-peer-inject/`
  and `profiles/qwen_ba_moe_tail_20261204/`. Perfetto verified the two
  rounds at output counts 1002→1005→1006 on 640 CU tracks with zero wait
  slices. The test server exited.
- **Single-expert router guard loads (2026-12-04).** In the live
  130,969-token capture, 104 of 576 GDN stage-49 windows had a single
  span above 4 us. The long spans appeared on 12 distinct blocks. The
  reserved weight blocks finished within 3.52 us. A dynamic weight-load
  mask increased the matched GDN hit median from 17.60 to 23.52 us and
  was reverted. A single-expert packed variant preserved 1,280 FP32
  results in the device probe and cut the single-block median from
  276 to 204 ticks. The dedicated-LDS prototype increased post verify
  LDS from 25,640 to 56,368 bytes and made whole Post about 37 us longer.
  The selected variant reuses the shared gate scratch after stage 39.
  It stages 512 K columns per wave at a time, carries the original
  ordered full-K accumulator across panels, and retains dense tile
  recomputation for a tile with multiple eligible experts.
  The first two serving warmups exhausted memory in native shadow
  at the 262,144-token KV pool. The matched baseline and selected
  run use a 131,072-token pool, a 262,144-token context limit and the
  same 108,043-token Agent input. The conditional longest-CU medians
  in stage 49 fell 17.60→13.60 us on GDN and 17.44→13.36 us on QSA.
  Complete routing p95 after stage 39 measured 35.68→32.00 us and
  35.84→31.75 us, respectively. GDN stage 32 stayed at 23.68 us and
  stage 48 stayed at 12.48 us at p50. The whole marked Post p50 was
  321.60→321.44 us on GDN and 322.08→322.56 us on QSA. The deployed
  verify binary uses 25,640 bytes of LDS, matching the baseline.
  The matched bench measured 19.72→19.33 ms TPOT and 51.08→51.76
  decode tok/s at accept lengths 2.48→2.56. The Agent replay round
  time measured 47.99→48.82 ms at accept lengths 3.14→2.97. CPU
  regression passed 149 tests. The serving binary passed 576 TP8
  eager/graph cases with 9,216 bitwise comparisons and 2,520 more
  cases with 40,320 comparisons, including eight confirmed reranks.
  Graph/eager validation passed on all serving ranks. Full native
  serving shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/guard-packed-reuse/`,
  with the matching baseline in `guard-sparse-baseline-131k/`.
  `profiles/qwen_guard_packed_reuse_20261204/` contains the two profiled
  rounds at output counts 1002→1003→1005. Perfetto verified 640 CU tracks
  and zero wait slices. The test listener exited.
- **QSA mix.normalize distribution (2026-12-04).** Stage 400 uses
  separate blocks for RMS inverses and token-table validation. Verify
  rows with the same request validate only the new suffix, after validating
  the request and slot metadata for every row. Stage 401 uses the existing
  barrier to scale and write the original BF16 values across the grid.
  The square sum, inverse, and output expression keep their order.
  In 192 matched Agent windows, the median number of stage-401 spans
  above 2 us grew from 16 to 80. Its longest-CU median fell 5.92→3.52 us,
  and the grid release median fell 10.40→8.32 us. From kernel entry
  through stage 401 release the median fell 30.40→25.60 us. Stage 402
  measured 44.64→44.80 us and the marked QSA kernel 964.00→957.92 us.
  The matched 108,043→64 TP8 MTP benchmark measured 19.33→17.87 ms TPOT
  and 51.76→57.25 tok/s at accept lengths 2.56→2.76. On the fixed Agent
  replay, time per verify round measured 48.82→48.45 ms and throughput
  60.81→62.33 tok/s at accept lengths 2.97→3.02. CPU tests passed 149.
  The deployed QSA library passed 1,728 bitwise tensor comparisons across
  192 real-weight eager/graph cases and 96 native QSA reference checks.
  All eight serving ranks passed graph/eager validation. Full native
  serving shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/qsa-norm-split/`.
- **QSA half-chunk verify sort (2026-12-04).** Long verify rows enumerate
  only real 512-entry chunks. The existing score/index order is used
  for both halves and the top-512 merge. The halves occupy the two
  existing ping-pong buffers, and the new stage 418 combines each pair
  before the regular merge tree reuses those buffers. Empty subtrees
  are skipped. The first prototype with an LDS prefix faulted on the
  8,189-token real-weight case. The selected enumeration passes that
  case and the full suite through 261,997 tokens.
  The 108,043-token Agent replay after output 1,000 distributes the
  216 half-chunk sorts as 24 blocks with two and 56 with three. The
  p10/p90 CU compute spans in the median window measured
  36.32/68.64→35.52/50.08 us. Across 192 windows, stage 416 measured
  73.60→54.72 us through release and stage 418 measured 16.80 us.
  From stage 409 release through index expansion, p50/p95 fell
  129.12/130.88→126.88/128.39 us. Stage 409 grew 182.72→186.88 us.
  The full marked QSA median fell 957.92→956.16 us.
  The matched bench measured 17.87→20.32 ms TPOT and 57.25→49.79
  tok/s as accept length varied 2.76→2.42. Client time per verify
  round on the fixed Agent input measured 48.45→47.68 ms with accept
  lengths 3.02→3.23. The deployed library passed the 192 real-weight
  eager/graph cases with 1,728 bitwise tensor comparisons, and 96
  native reference checks. CPU regression passed 149. All eight
  serving graph/eager checks passed. Full native shadow still failed.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/qsa-half-sort-real/`.
- **Defer verify MoE acknowledgement to the next publisher (2026-12-04).**
  Verify completes the same peer reads, consumed stores and local inject.
  Every mailbox producer checks the previous epoch before advancing it
  and reusing the shared values, including decode I/O, attention reduce,
  MoE reduce and the generic TP collective. The timeout for a stale MoE
  epoch is still stage 48. Ordinary decode retains its terminal wait.
  In the matched Agent capture, the QSA block-0 tail measured
  9.68→3.52 us and the GDN tail measured 9.28→3.52 us. From the last
  stage-47 release to the next kernel start, QSA/GDN medians fell
  17.04/18.56→10.24/10.24 us. Through the next mailbox producer's
  epoch barrier they fell 289.60/291.52→286.24/287.52 us. Stage 10
  through release grew 10.56→13.44 us on both layer types. The full
  marked Post median measured 320.24→318.96 us on QSA and
  320.48→323.36 us on GDN, with a longer upper tail at stage 47.
  The matched 108,043→64 bench measured 20.32→19.29 ms TPOT and
  49.79→51.85 tok/s at accept lengths 2.42→2.53. Client verify round
  time on the Agent replay measured 47.68→47.80 ms at accept lengths
  3.23→2.94. The deployed Post passed 576 real-weight eager/graph cases
  and 9,216 bitwise comparisons. The primitive, I/O and PLE suites
  passed 2,080, 96 and 192 TP8 checks. CPU regression passed 149 and
  all eight serving graph/eager checks passed. The native shadow still
  failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/peer-deferred/`.
- **GDN verify convolution snapshots across the grid (2026-12-04).**
  Each block replays 16 contiguous convolution channels per request.
  The verify snapshot barrier now directly precedes recurrence. Decode
  retains its own convolution barrier. Slot checks, the rolling history,
  FP32 FMAs and BF16 stores preserve their original order.
  Across 576 matched Agent windows, stage 314 used 5→80 CUs above 4 us.
  Its median grew 11.04→11.68 us. Removing the redundant stage 311
  and retaining the snapshot release brought stage 310 release through
  stage 312 release from 43.52→36.00 us. Recurrence measured
  18.72→17.44 us and full marked GDN 258.16→251.60 us.
  The matched bench measured 19.29→19.46 ms TPOT and 51.85→51.53 tok/s
  at accept lengths 2.53→2.47. The Agent replay measured 47.80→47.57 ms
  per verify round at accept lengths 2.94→3.05. CPU regression passed 149.
  The deployed GDN library passed 120 real-weight eager/graph cases
  with 1,080 bitwise comparisons including scratch, and 132 GDN
  reference checks. All eight serving graph/eager checks passed.
  Full native shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/gdn-conv-grid/`.
- **GDN gate+core 72-CU candidates screened (2026-12-04).** Each
  row/head used three blocks for disjoint output pairs and repeated
  the original wave RMS reduction. The first mapping increased
  stage 312 from 8.96 to 10.88 us and the full GDN median from 251.60
  to 257.92 us. A second variant moved sigmoid evaluation to a spare
  wave during stage 314 and reused the projection scratch. It
  improved stage 312 relative to the first candidate to 9.92 us.
  From stage 310 release through 312 release it measured 41.12 us
  against the 36.00-us baseline, and full GDN measured 260.40 us.
  Both candidates used 72 CUs with compute spans above 4 us in all
  576 serving windows. Both passed 149 CPU tests, 120 real-weight
  eager/graph cases with 1,080 bitwise comparisons, 132 GDN reference
  cases and the eight-rank serving graph/eager checks. Matched bench
  TPOT was 19.46→19.87/17.69 ms and decode 51.53→50.44/57.63
  tok/s at accept lengths 2.47→2.44/2.80. The matched Agent verify
  round times were 47.57→47.63/47.95 ms. Both candidates were reverted.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/`
  under `gdn-gate-pairs/` and `gdn-gate-precompute/`.
- **GDN gate+core packed pair screening (2026-12-04).** Two blocks per
  row/head load packed BF16 recurrent, projection and weight pairs and
  write separate output pairs. In the generic kernel, stage 312 used a
  median of 48 CUs over 4 us and measured 9.44 us versus 8.96 us at
  baseline. Full GDN was 256.96 us versus 251.60 us. The 108,043→64
  benchmark was 19.97 ms TPOT and 50.10 tok/s at accept length 2.43.
  The Agent replay measured 47.72 ms per verify round. All 149 CPU
  tests, 120 real-weight cases, 1,080 bitwise tensor comparisons,
  132 GDN reference checks and eight serving graph/eager checks passed.
  The generic-kernel version was superseded. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/gdn-gate-vector/`.
- **GDN gate+core single-request verify specialization (2026-12-04).**
  Four verify rows dispatch to a GDN entry with fixed row and draft
  counts. It uses the packed-pair layout with two independent output
  partitions per row/head. The two CUs repeat the original full-wave
  RMS reduction and write disjoint pairs. Other shapes use the generic
  entry. The trace matcher recognizes the specialized HIP symbol.
  In the matched Agent capture, stage 312 grew from a median 24 to 48
  CUs over 3 us and fell from 8.96 to 8.00 us through release. Its p95
  fell 9.28→8.32 us. Recurrence measured 17.44→16.64 us, output K2 dots
  27.52→27.68 us, and marked GDN 251.60→247.68 us.
  The three-repeat 108,043→64 benchmark measured 19.46→18.60 ms TPOT
  and 51.53→53.81 tok/s at accept lengths 2.47→2.56. Fixed-input Agent
  verify round time measured 47.57→47.13 ms at accept lengths 3.05→3.17.
  The deployed GDN library passed 120 real-weight eager/graph cases with
  1,080 bitwise comparisons and 132 GDN reference checks. All eight
  serving graph/eager checks passed. CPU regression passed 149.
  The native full-model shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/gdn-gate-verify-entry/`.
- **Four-row router K2 with inject in the same stage screened (2026-12-04).**
  Four blocks stage the shared-expert gate in LDS. Router half-K tiles
  use the remaining CUs, including one wave on each of the 16 inject
  blocks. Across 768 GDN/QSA stage-39 windows, the median count
  of CUs above 4 us grew from 65 to 80. Whole-grid release grew 24.48→24.80 us
  on both layer types. The GDN/QSA routing windows from stage 33 release
  measured 45.44/45.28→45.76/45.76 us. Full marked Post measured
  321.44/320.80→323.52/324.72 us. The matched bench measured
  18.60→20.48 ms TPOT and 53.81→48.89 tok/s at accept lengths
  2.56→2.37. Agent round time measured 47.13→47.38 ms.
  The binary passed 576 TP8 eager/graph cases, 9,216 bitwise comparisons,
  eight serving graph/eager checks and 149 CPU tests. The variant was
  superseded. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/router-spread/`.
- **Four-row router K2 and inject/route overlap (2026-12-04).** Four
  blocks stage the shared gate in LDS. The other 76 run the unchanged
  half-K tiles in wave-major order. The 16 residual-inject dots run on
  idle blocks in stage 40 alongside the router combine. The original
  gate and logit accumulations, rounding, rank lists and guard are
  unchanged. Verify emits local MoE inject completion as stage 65
  so that it is excluded from peer-wait clock alignment.
  Compared with the gate-specialized baseline, all 576 GDN and 192
  QSA stage-39 windows have 80 CUs above 4 us, up from a median of 65.
  Both stage-39 release medians grew 24.48→24.96 us. Stage 40 stayed
  at 9.28 us. From stage 33 release through routing, GDN/QSA medians
  were 45.44/45.28→45.44/45.68 us. Full marked Post medians were
  321.44/320.80→321.92/320.64 us. Retain the CU distribution
  improvement with essentially flat routing and Post medians.
  The matched bench measured 18.60→18.99 ms TPOT and 53.81→52.69
  tok/s at accept lengths 2.56→2.53. Agent round time measured
  47.13→47.39 ms at accept lengths 3.17→3.23. The deployed binary
  matches the one that passed 576 real-weight TP8 eager/graph cases
  and 9,216 bitwise comparisons. The 149 CPU tests and eight serving
  graph/eager checks passed. Full native shadow still failed.
  Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/router-combine-inject/`.
  Across the six follow-ups from the matching 131,072-token KV pool
  baseline, the fixed 108,043→1,040 Agent replay measured
  48.82→47.39 ms per verify round and 60.80→68.09 tok/s with accept
  length 2.97→3.23. The 108,043→64 benchmark measured
  19.33→18.99 ms TPOT and 51.76→52.69 tok/s. The paired baseline is
  `guard-packed-reuse/` under the same reports directory. The owned
  listener exited. All eight cards returned to zero reported compute
  and memory usage.
  The final wait-free trace covers output counts 1003→1007→1011.
  Perfetto imported 16 rank-round spans on 640 physical CU tracks,
  61,440 `moe.inject` spans and 15,360 `index half merge` spans.
  It contains zero CU wait slices. The maximum retained clock-fit
  residual was 1.28 us. The compressed trace, raw records and import
  check are in `profiles/qwen_agent_cu_optimizations_final_20261204/`.
- **Reuse router K2 left half for a single guarded expert (2026-12-04).**
  The final preceding trace had 96 of 576 GDN windows with one CU above
  4 us and 480 with zero. The long spans occurred on 12 different
  blocks. The row weight waves finish within that threshold. A tile
  with one eligible expert now starts from the FP32 accumulator that
  stage 39 already computed from zero. Two 640-column LDS panels
  replay the original right-half MMAC chain. The four wave partitions
  fit in the existing 10,240-byte scratch. Tiles with multiple eligible
  experts keep the dense path.
  In the 108,043-token Agent replay, the longest-CU median on windows
  above 6 us was 14.08→8.96 us on GDN and 13.92→9.12 us on QSA. The
  GDN/QSA hit counts were 96/24 before and 64/40 after. A single
  remaining dot chain still executes on one CU. Stage-49 whole-grid
  p95 fell 17.92/17.60→12.68/12.96 us. GDN stage 41 stayed at 7.04 us,
  and stage 42 measured 61.76→61.12 us. From stage 39 release through
  the whole routing window, p95 measured 32.16/31.75→26.72/27.11 us
  and medians 21.12/21.12→20.96/21.12 us. GDN/QSA marked Post medians
  were 321.92/320.64→319.52/320.24 us.
  The matched bench measured 18.99→20.17 ms TPOT and 52.69→50.08 tok/s
  at accept lengths 2.53→2.39. The frozen Agent replay measured
  47.39→47.05 ms per verify round at accept lengths 3.23→2.89.
  The exact serving binary passed 576 TP8 eager/graph cases
  with 9,216 bitwise comparisons. The rerank suite passed 2,520 cases
  and 40,320 bitwise comparisons. All eight layer/row-width/mode
  combinations exercised a corrected row. The real-weight device probe
  compares the exact FP32 result of the resumed and full-width
  dots in 20,480 cases with four concurrent waves per block.
  CPU regression passed 149. The eight serving graph/eager
  checks passed. Full native shadow still failed. Evidence in
  `monokernel_reports/qwen_mtp_verify_schedule_20261204/guard-half-reuse/`.
  The test listener exited and all eight cards returned to zero reported
  memory and compute usage.
  Perfetto verified two rounds at output counts 1000→1004→1005,
  with 640 CU tracks, 61,440 guard compute spans, and zero CU wait
  slices. The trace and import check are in
  `profiles/qwen_guard_half_reuse_20261204/`.
- **Overlap four-row router guard and shared expert gate/up (2026-12-05).**
  The shared expert's gate/up weights do not depend on routed expert IDs.
  Its quarter-K dots now run on idle waves during the guard window and
  write their usual stage-42 slots. The four-row scratch ranges are
  disjoint from the live router partials, candidate lists, masks and
  corrections word. Stage 66 records both operations and replaces stage
  49 for this shape. Stage 42 projects the ten routed experts. The
  original corrected-row barrier, FP32 MMAC sequence and BF16 folds
  preserve their behavior. The two-row-per-wave variant uses output
  lane groups 0 and 1 and reuses the weight tile across the two inputs.
  The first variant launched one shared quarter per wave, two waves on
  each CU. In the matched Agent replay, GDN/QSA medians from stage 41
  release through stage 42 release were 66.56/66.88→62.88/63.20 us.
  The selected two-input variant further reduced them to 60.96/61.12 us
  and p95 to 66.28/65.60 us from 72.48/72.64 us. Stage 42 fell from
  61.12 to 52.96 us on both layer types. Stage 41 stayed at 7.04 us
  on GDN and stage 43 grew at most 0.32 us at the median. Marked
  Post medians were 319.52/320.24→314.96/312.32 us.
  Across 576 GDN and 192 QSA windows, the median counts of CUs above
  3 us were 1/1 in the baseline, 80/80 for the first variant and 73/76
  for the selected variant. All 80 CUs exceeded 2 us in all 576
  selected GDN windows. Median window p10/p90 CU compute was
  3.04/4.32 us. The two-input version lowers the shared dot cost and
  retains the conditional guard tail.
  Matched 108,043→64 bench measurements for baseline, first variant,
  and selected variant were 20.17/20.50/20.84 ms TPOT and
  50.08/49.26/48.16 tok/s at accept lengths 2.39/2.36/2.29. Fixed-input
  Agent verify round times were 47.05/46.86/46.77 ms, with accept
  lengths 2.89/3.26/2.94. Each candidate passed 149 CPU tests, 576
  real-weight TP8 eager/graph cases, 9,216 bitwise tensor comparisons and
  all eight serving graph/eager checks. The selected binary passed
  the 2,520-case rerank suite with 40,320 bitwise checks. The native
  shadow still failed. The owned listener exited, and all eight cards
  reported zero memory and compute usage.
  Evidence in `monokernel_reports/qwen_mtp_verify_schedule_20261204/`
  under `guard-half-reuse/`, `guard-shared-overlap/` and
  `guard-shared-pair/`.
  Perfetto imported the two selected rounds, 1000→1004→1008,
  with 640 CU tracks, 61,440 stage-66 compute spans and zero wait
  slices. Evidence in `profiles/qwen_guard_shared_pair_20261205/`.
- **Attention reduce and residual inject dependency audit (2026-12-05).**
  In the TP8 batch-1 512→64 MTP-off CU capture `20261203_131711`,
  the median block's stage-13 arrival precedes the last arrival by
  1.44 us for both layer types. Its median wait to the start of stage
  20 is 4.32 us, and stage 13 start through stage 20 release is 21.76 us
  (576 GDN and 192 QSA rank-local windows). The four-row Agent verify
  capture `qwen_guard_shared_pair_20261205` reports median stage-13 CU
  wait of 5.44/5.36 us on GDN/QSA and a stage-20 median of 8.80 us
  through release on both. Each reduced hidden-column tile can feed
  the residual inject for the same columns across all four branches.
  The current inject uses a different block-to-column mapping. A fused
  candidate would align those mappings, preserve the BF16 truncation
  and rank-order sum, and keep TP8 epoch acknowledgement ordered after
  all peer reads. Measure both the paired stages and the next mailbox
  publisher, since a delayed acknowledgement can move the wait.
- **Batch-1 attention reduce and inject fused (2026-12-05).** Each
  wave gives four groups of eight lanes the same rank-order FP32 sums
  and has each group inject the BF16-truncated values into one residual
  branch. Stage 19 publishes both results locally and precedes the
  existing TP8 epoch acknowledgement. The measured scope is TP8 bs1,
  full decode graph, MTP off, 512→64, seed 42, two warmups and six
  repeats. Mean TPOT was 18.587→18.192 ms and decode throughput was
  53.81→54.98 tok/s. Repeat ranges overlap. All cards started idle,
  with 75% VRAM on every card at each bench's ending sample. Both
  benches passed serving shadow and counted 378 measured decode steps
  per rank. In the matched CU captures the paired reduce-and-inject
  span fell 22.40→15.04 us at p50 and 23.04→15.68 us at p95 for both
  GDN and QSA. Median CU barrier wait across the pair was 10.16→4.32 us
  on GDN and 10.24→4.32 us on QSA. Local Post medians fell 240.00→228.64 us
  on GDN and 240.32→229.92 us on QSA. The next mailbox producer's
  stage 44 fell by at most 0.32 us at p50 and was unchanged at p95.
  MoE peer-wait p50 grew 1.44/2.00 us in GDN/QSA order. The decode
  Post kernel's private segment grew from 312 to 488 bytes per thread.
  The deployed binary passed 576 TP8 real-weight eager/graph cases
  and 9,216 bitwise tensor comparisons over rows 1/2/4/8. Eight-rank
  graph/eager logits and state matched, and all 64 profile output IDs
  agreed. CPU regression passed 190 with five skips. The separate
  upstream spec suite could not collect because the installed SGLang
  lacks its registry modules. Both CU captures recorded full-model
  native shadow failures. Evidence is in
  `monokernel_reports/qwen_post_tile_overlap_20261205/`, with matched
  `qwen_post_tile_overlap_{base,candidate}_20261205` in `bench_results/`
  and `profiles/`.
- **Further tile dependencies for decode (2026-12-05).** Prioritize
  GDN QKVZ combine→convolution. Each Q/K/V channel can run its own
  convolution after the split-K fold, while Z channels need only the
  fold. In the matched baseline, stages 310–311 take 14.88 us through
  release at p50, with respectively 8 and 5 CUs above 2 us across 576
  windows. QSA index-ring write→index compression can share the block
  that writes index head 0 at batch 1. Stages 406–408 take 18.24 us at
  p50, with respectively 8 and 1 CUs above 2 us across 192 windows.
  Multiple verify rows can share a request's ring and require that all
  source slots be ready. MoE reduce→residual inject is another column
  dependency on both layer types. Test the affected peer wait together
  with reduction since decode currently overlaps inject and consumed
  polling after stage 47. The CU distribution audit is in
  `monokernel_reports/qwen_post_tile_overlap_20261205/followup-cu-audit.json`.
- **Additional decode and verify dependencies (2026-12-05).** HC RMSNorm
  computes one inverse per residual branch. Each 256-column mix-down
  K chunk fits in one 2,560-column branch, so its GEMV can start once
  that branch is normalized. Retain the original split-K fold order.
  GDN recurrence can release gate+core per row/head once its 128 BF16
  recurrent values are ready. Verify state still advances in draft-row
  order. This differs from the screened sigmoid precompute at stage 314.
  MoE down projection needs only the 80 activations of its own row and
  expert slot. The existing verify activation fold can release slots
  separately. In QSA, each row/head can advance from scores to attention
  once its score prefix is ready. Keep the 64-token splits, BF16
  probability rounding and ordered rescale chain. The 108,043-token
  Agent capture at KV capacity 131,072 averages 217.00 and 153.05 us
  for stages 411 and 412. PLE conv normalization and short convolution
  also have branch-local dependencies and run once per decode step.
  These candidates come from the current data dependencies and existing
  timings in `profiles/qwen_comparable_timings_20261205/`.
- **Batch-1 HC normalize and down-project overlap (2026-12-05).** Four
  blocks publish the BF16 normalized branches with device-scoped epochs.
  Every CU has one wave per branch, issues that branch's split-K weight
  loads, and acquires the epoch before reading the normalized input.
  The down-project barrier still orders the original 40-part FP32 fold.
  This path applies to GDN, both Post layer types, standalone HC and the
  decode tail at one row. QSA attention's prepared norm and multi-row
  paths use the existing grid barrier and interleaved operand loads.
  The first variant reordered those loads and grew QSA attention's
  norm/down p50 from 28.32 to 29.60 us. Restoring the load order brought
  it to 28.64 us. The selected real CU profile measured norm/down p50
  of 30.72→28.32 us for GDN, 30.56→28.16 us for GDN Post,
  30.56→28.32 us for QSA Post and 30.88→28.80 us for tail. Median GDN
  CU grid wait across the pair fell 14.80→11.28 us. GDN whole mix p50
  fell 56.48→54.24 us. From norm start to GDN kernel release it measured
  139.04→139.36 us, while GDN/QSA Post fell 193.92→189.12 us and
  195.36→190.56 us. The performance comparison reuses the preceding
  attention-inject build's TP8 bs1 512→64 Graph bench, MTP off, seed 42,
  two warmups and six repeats. Its mean TPOT was 18.192 ms and decode
  was 54.98 tok/s. The selected build measured 18.187 ms and 54.99 tok/s
  with overlapping repeat ranges. Both starts observed eight idle cards
  and both benchmarks passed serving shadow. The selected build passed
  480 HC cases and 2,400 bitwise comparisons, 576 TP8 Post cases and
  9,216 bitwise comparisons, 80 real-weight GDN cases and 720 bitwise
  comparisons, and 88 GDN reference checks. CPU regression passed 190
  with five skips. All eight serving graph/eager checks passed and the
  64 profile output IDs match. Both CU captures recorded native
  full-model shadow failures. Data are in
  `monokernel_reports/qwen_hc_branch_overlap_20261205/`, with the selected
  bench and trace in the `qwen_hc_branch_overlap_v2_20261205` directories.
- **Remaining operator dependencies after HC overlap (2026-12-05).**
  The two-step 512→64 TP8 bs1 MTP-off trace in
  `profiles/qwen_hc_branch_overlap_v2_20261205/` gives these rank-local
  first-start-to-last-release medians.
  - GDN 317→313 takes 18.88 us over 576 windows. The output fold alone
    takes 7.36 us. Each batch-1 block already computes the two K halves
    of two 16-column tiles. Those halves can meet in LDS and fold in
    the original order before the final output barrier.
  - HC mix.up→mix.branch takes 25.92 us in GDN, 28.32 us in QSA and
    26.08 us on both Post layer types. The branch stage has a median
    of 10 CUs with compute over 2 us. Assign each block two 16-column
    tiles, one wave per residual branch. Once the four FP32 gates for
    a tile are ready, its block can combine them in the original order.
    The preceding mix-down fold already feeds mix-up in local LDS.
  - MoE down projection→combine/publish (44→45) takes 36.80 us on
    each Post layer type. A column pack can combine after all ten routed
    slots and the shared slot for those columns are ready. Publication
    still needs the previous mailbox epoch's consumed acknowledgements.
  - The tail LM head and gather take 247.68 and 217.44 us respectively
    over 16 windows, and 464.56 us as a pair. Each rank's 31,040 logits
    already gather in vocabulary chunks of 10,240. A complete chunk
    can publish while a later chunk's projection runs. Mailbox reuse
    and full sampling logits still require their existing ordering.
  For long MTP verify, each 512-score QSA half-chunk can sort once its
  own valid scores are ready, then merge adjacent halves. The current
  score producer strides across chunks and waits at stage 409, so this
  needs a chunk-aware producer mapping. In the 108,043-token Agent
  capture `qwen_guard_shared_pair_20261205`, stage 409 and local sort
  stage 416 take 186.88 and 54.88 us at p50 across 192 windows. Keep
  the existing score/index ordering and the compressed-key reuse across
  draft rows. These timings are the existing schedules' baselines.
- **Batch-1 GDN output K2 fold within a block (2026-12-05).** Each block
  computes two 16-column tiles with the existing four waves. The first
  half remains in registers, and the second half uses 128 bytes of LDS.
  One block barrier orders the original FP32 addition and BF16 store.
  Stage 318 records the combined projection and fold. Multi-row and
  verify launches retain the global-scratch fold and stage sequence.
  Reusing the preceding HC build as baseline, TP8 bs1 full decode Graph,
  MTP off, 512→64, seed 42, two warmups and six repeats measured mean
  TPOT 18.187→17.873 ms and decode 54.99→55.95 tok/s. Repeat ranges
  overlap. Both starts had eight idle cards, both ending benchmark
  samples showed 75% VRAM on every card and both passed serving shadow.
  In 576 paired rank-local windows, the GDN output pair's p50 through
  last release fell 18.88→12.32 us and p95 19.52→12.80 us. Median CU
  grid wait fell 8.80→3.92 us. The entire marked GDN kernel fell
  139.36→130.48 us at p50. Stage 312 measured 9.44→8.32 us and Post
  entry through inject 35.68→35.52 us. Perfetto imported all 46,080
  stage-318 spans across 640 CU tracks.
  CPU regression passed 190 with five skips. The deployed GDN binary
  passed 160 eager/graph cases and 1,440 bitwise comparisons over
  GDN layers 0/1/32/46, TP slices 0/7 and rows 1/2/4/8, plus 176 GDN
  reference checks. The first test invocation included QSA layer 3 and
  stopped on the missing GDN weight before the corrected run. All eight
  serving ranks passed graph/eager logits and state comparisons. The
  64 profile output IDs match. Both CU captures reported full-model
  shadow failures with non-reproducible native references. All cards
  returned to idle. Evidence is in
  `monokernel_reports/qwen_gdn_output_fold_20261205/` and the
  `qwen_gdn_output_fold_candidate_20261205` bench and profile directories.
- **Batch-1 HC mix-up and branch fold within a block (2026-12-06).** Each
  block owns 32 hidden columns and each wave computes one of the four
  branch gates. It stores the FP32 gates for diagnostics and stages the
  gated contributions in 512 bytes of LDS. A block barrier releases the
  original four-term addition and BF16 store, replacing the mix-up grid
  barrier. The path covers GDN, QSA including prepared norm, both Post
  layer types, standalone HC and decode tail. Multi-row paths keep the
  existing scheduling.
  In the matched TP8 bs1 512→64 full decode Graph capture with MTP off,
  mix-up through branch release p50 fell 26.08→22.08 us on GDN,
  28.16→22.88 us on QSA, 25.92→22.08 us on both Post layer types and
  26.24→22.08 us at the tail. Median CU grid wait fell 9.92→4.96 us for
  GDN and 11.04→5.12 us for QSA. Norm/down and the following stages moved
  by at most 0.32 us at p50. Full marked GDN and QSA medians fell
  130.48→126.88 us and 221.92→217.76 us. Post from norm start to kernel
  release fell 186.88→183.52 us for GDN and 188.00→184.88 us for QSA.
  Perfetto imported every branch compute span from all 640 physical CUs.
  Reusing the preceding GDN output build, the matched six-repeat bench
  with seed 42 and two warmups measured 17.873→17.496 ms mean TPOT and
  55.95→57.16 tok/s. The per-repeat TPOT ranges were 17.73–18.20 and
  17.31–17.61 ms. An external job initially occupied all eight cards.
  Validation resumed after all eight reported idle. Both bench starts
  were idle, both ending samples had balanced VRAM, and all cards
  returned to idle after the capture.
  Selected binaries passed 480 standalone HC, 576 TP8 Post, 80 GDN and
  192 QSA exact eager/graph cases with 14,064 bitwise comparisons in
  total. The 88 GDN reference cases and 190 CPU tests passed, with five
  CPU skips. Eight serving ranks passed graph/eager state and logits
  comparisons and all 64 captured output IDs match. Both benchmarks
  passed serving shadow. Both CU profiles reported full-model shadow
  failures with non-reproducible native references. Artifacts are in
  `monokernel_reports/qwen_hc_branch_fold_20261206/` and the matching
  `qwen_hc_branch_fold_candidate_20261206` bench and profile directories.
- **Batch-1 GDN QKVZ fold and convolution within a block (2026-12-06).**
  Each CU folds 16 Q/K/V channels and uses each BF16 result immediately
  in the original convolution and history update. A separate wave on
  the first 48 CUs folds the 768 independent Z channels. Stage 319
  records the combined work before recurrence. The old 310, 311 and
  314 barriers remain on the other shapes. The selected kernel has
  the same register and LDS metadata as the preceding build.
  In the matched TP8 bs1 512→64 full decode Graph profile, MTP off,
  the p50/p95 from fold start through convolution release fell
  14.88/15.52→8.48/8.96 us across 576 windows. Median CU grid wait
  fell 10.56→3.68 us. The median count of CUs above 2 us was 8 and 5
  in the separate stages and 80 in the fused stage. Stage 316 p50 was
  31.04→30.88 us, recurrence 13.76→14.88 us, and output stayed at
  12.64 us. Full marked GDN p50 was 126.88→122.72 us and p95 was
  129.12→124.80 us. Perfetto imported 46,080 stage-319 spans on 640
  CU tracks. The first profile start hit the GPU idle gate while
  the benchmark's VRAM was clearing. The resumed capture started
  idle, completed, and the eight cards returned to idle after exit.
  The seed-42, two-warmup, six-repeat bench against the preceding HC
  build measured 17.496→17.460 ms mean TPOT and 57.16→57.28 tok/s,
  with overlapping repeat ranges. Both arms passed serving shadow.
  The deployed GDN library passed 160 real-weight eager/graph cases
  and 1,440 bitwise comparisons across layers 0/1/32/46, TP slices 0/7
  and rows 1/2/4/8, plus 176 GDN reference cases. CPU tests passed 190
  with five skips. All eight serving Graph/eager checks passed and
  the 64 profile output IDs match. Both CU profiles recorded a
  non-reproducible native shadow reference. Evidence is in
  `monokernel_reports/qwen_gdn_conv_fold_20261206/` and the matching
  `qwen_gdn_conv_fold_candidate_20261206` bench and profile directories.
- **Batch-1 decode MoE acknowledgement deferral (2026-12-06).** The
  candidate uses the existing verify epoch protocol. Stage 47 still
  completes local peer reads and publishes the consumed acknowledgement.
  Post finishes after residual injection at stage 65. The next mailbox
  publisher checks the previous epoch before writing. Attention reduce,
  PLE reduce, logits gather and the generic TP collective already pass
  through this guard. Ordinary multi-row decode retains stage 48.
  In the preceding GDN fold capture, stage 47 release through the next
  local kernel start measured 15.36 us for GDN and 17.12 us for QSA at
  p50. Through the next Post mailbox entry release it measured
  157.12/156.96 us, with PLE and tail publishers measured separately.
  CPU regression passed 192 with five skips. The candidate compiled
  with the same Post register and LDS metadata. The gfx936 device text
  comparison found a byte-identical Post verify entry. Recompiling the
  libraries that include `kernel.cpp` also changed some GDN, PLE and
  tail instructions. The runner includes a GDN exact comparison and
  TP8 PLE and IO reference checks for those rebuilt entries. The
  prepared TP8 eager/graph check places an immediate generic collective
  after Post and compares its output and the three epoch advances.
  Validation resumed at 14:13 CST after two occupied 20-minute waits.
  The real TP8 check passed 576 eager/graph cases and 9,792 bitwise
  tensor comparisons, including the immediate next publisher. The
  rebuilt GDN entry passed 160 exact cases and 176 reference cases.
  The PLE and IO checks passed 192 and 96 TP8 reference cases.
  Across 576 GDN and 192 QSA windows, the median stage-47 release to
  next local kernel start fell 15.36/17.12→9.92/9.92 us. Through the
  next regular Post mailbox entry release it fell 157.12/156.96→
  152.00/150.96 us. The next publisher's own entry stayed within
  0.16 us for Post, PLE and tail. Whole marked Post fell 216.48→214.72
  us on GDN and 217.76→215.84 us on QSA. Perfetto imported 61,440
  stage-65 spans on 640 tracks. The matched six-repeat bench measured
  17.460→17.856 ms TPOT and 57.28→56.03 decode tok/s, with overlapping
  repeat ranges. Both started idle and passed serving shadow. All
  eight serving graph/eager comparisons passed and all 64 profile
  output IDs match. Both CU captures recorded a non-reproducible
  native shadow reference. Evidence is in
  `monokernel_reports/qwen_decode_moe_ack_20261206/` and the matching
  `qwen_decode_moe_ack_candidate_20261206` bench and profile directories.
- **Remaining batch-1 operator overlap after the GDN fold (2026-12-06).**
  The eight-rank 512→64 Graph/MTP-off CU records in
  `profiles/qwen_gdn_conv_fold_candidate_20261206/` give rank-local
  first-start-to-last-release medians. QSA stages 407→405 take 50.08 us
  over 192 windows. The two half-K waves already share a block, so they
  can fold through LDS before the single BF16 store. The extra eight
  tiles per row need a second pass on four blocks. Stages 406→408 take
  18.00 us, with median 8 and 1 CUs over 2 us. The index-head-zero block
  can compress after its ring write on every fourth token.
  Post stages 43→44 and 44→45 take 34.40 and 36.48 us on each layer
  type, across 576 GDN and 192 QSA windows. The first pair can materialize
  SiLU once per expert slot and release the slot's down tiles. The second
  can combine per column tile once its 11 slots are ready, with mailbox
  publish still guarded by the previous epoch. GDN 315→312 takes 23.36 us
  across 576 windows and can release the six head norms independently.
  Tail 644 through the last 634 takes 463.04 us over 16 windows. Its
  vocabulary chunks can pipeline projection and gather. These are stage
  baselines for separate candidates after the MoE acknowledgement check.
- **Batch-1 QSA K2 projection and fold within a block (2026-12-06).**
  Keep the existing tile-to-wave assignment for all 168 QKV/index tiles.
  Each wave pair retains the first FP32 half in registers and stages
  the second in LDS, then adds in the original order and stores BF16.
  Four blocks each handle two extra tiles. Stage 419 replaces 407 and
  405 for batch 1. The multi-row path retains its earlier ordering.
  Both kernel entries retain 100 SGPRs, 120 VGPRs and zero private
  bytes. LDS grows by 256 bytes to 25,368.
  The matched 512→64 TP8 bs1 full-Graph, MTP-off capture measured
  projection-through-release p50/p95 of 50.16/50.88→43.36/44.32 us
  across 192 windows. Median CU grid wait was 27.68→21.92 us.
  Whole marked QSA fell 230.72→215.84 us at p50. Norm/RoPE and
  compression medians stayed at 10.56 and 8.00 us. Softmax+attention
  also fell 37.92→32.48 us in this capture. Perfetto imported 15,360
  stage-419 spans on 640 CU tracks.
  Seed-42 six-repeat bench with two warmups measured 17.856→17.238 ms
  TPOT and 56.03→58.01 tok/s against the preceding MoE build. A fresh
  baseline using the same five library hashes measured 17.795 ms and
  56.23 tok/s, with overlapping single-repeat ranges. All three runs
  started idle, had balanced ending VRAM and passed serving shadow.
  The deployed QSA binary passed 272 real-weight eager/graph cases and
  2,992 bitwise tensor comparisons, including both projection buffers,
  covering decode rows 1/2, verify rows 4/8 and both KV layouts. The 256
  independent QSA reference checks passed with worst output nrmse
  0.00382. CPU regression passed 163 with five skips. The standalone
  upstream spec suite could not collect because the installed SGLang
  lacks its registry modules. All eight serving graph/eager checks
  passed and the 64 captured output IDs match. Both CU captures had
  a non-reproducible native shadow reference. The eight cards returned
  to idle. Evidence is in `monokernel_reports/qwen_qsa_projection_fold_20261206/`,
  the matching `qwen_qsa_projection_fold_candidate_20261206` bench and
  profile directories and the `qwen_qsa_projection_fold_baseline_recheck_20261206` bench.
- **Batch-1 MoE gate/up fold and down within a block (2026-12-06).**
  The 80 CUs split into groups of seven or eight for the 10 routed
  slots and one shared slot. After the existing stage-42 gate/up
  release, each CU folds its slot's four FP32 quarters, applies
  the original BF16 and SiLU rounding, and reuses one 80-value
  LDS activation for all its down tiles. One CU per slot writes
  the diagnostic buffers. Batch 1 drops stage 43. The larger-row
  paths retain the stage-43 barrier. Decode Post adds 160 bytes of
  LDS and retains its register and private-segment usage.
  Against the preceding QSA fold build, the TP8 512→64 bs1 full
  Graph/MTP-off capture measured fold-through-down p50 of
  34.40→20.16 us on both layer types across 576 GDN and 192 QSA
  windows. The median of the longest CU compute spans fell
  27.20→16.16 us, and median CU grid wait fell 13.12→5.92/5.84
  us in GDN/QSA order. Stage 42 grew 0.80/1.04 us. The folded
  window including stage 42 fell 58.72→45.44 us on both layer
  types. Whole marked Post fell 215.36→206.08 us on GDN and
  216.96→208.16 us on QSA. Perfetto imported 61,440 stage-44
  spans on 640 tracks and zero stage-43 compute spans.
  The matched seed-42, two-warmup, six-repeat bench measured
  17.238→17.023 ms mean TPOT and 58.01→58.75 decode tok/s with
  overlapping repeat ranges. Both runs started idle, had balanced
  ending VRAM and passed serving shadow. The deployed binaries
  passed 576 TP8 eager/graph cases and 9,792 bitwise comparisons,
  including the next mailbox publisher, across rows 1/2/4/8.
  The rebuilt GDN passed 160 exact cases and 176 reference checks,
  the rebuilt IO and PLE passed 96 and 192 TP8 reference cases,
  and both QSA device entry texts are byte-identical to baseline.
  CPU regression passed 163 with five skips. All eight serving
  graph/eager checks passed and all 64 profile output IDs match.
  Both captures recorded a non-reproducible native shadow reference.
  All eight cards returned to idle.
  Evidence is in `monokernel_reports/qwen_moe_slot_down_20261206/`
  and the matching `qwen_moe_slot_down_candidate_20261206` bench
  and profile directories.
- **Batch-1 MoE combine and publish distribution (2026-12-06).**
  An early-combine candidate assigned seven output bands to the down
  blocks and let each band's last expert combine the result before the
  next grid barrier. It passed 9,792 TP8 bitwise comparisons. In the
  interleaved real-weight Graph screen the down-through-publish median
  grew by 3.2%–6.4% across layers 0/3/32. The arrival and local-combine
  overhead outweighed the shorter publish stage. The experiment is
  archived in `monokernel_reports/qwen_moe_band_combine_20261206/`.
  The selected batch-1 build retains the existing down mapping and
  spreads combine and publish across 80 CUs, 32 columns per CU. Lanes
  load eight experts in parallel and then the remaining three slots.
  The original FP32 slot-order fold, BF16 intermediate rounding,
  shared FMA and system-scope tagged publish are preserved.
  The interleaved component graph's down-through-publish median fell
  8.3%–9.5% across layers 0/3/32. In the matched TP8 bs1 512→64
  full-Graph MTP-off CU capture, stage-45 release p50 fell
  9.44→8.64 us and stages 44–45 together fell 28.80→27.36 us on
  both layer types. Median longest-CU compute at stage 45 fell
  5.60→4.80/4.96 us in GDN/QSA order. The median count of CUs
  with stage-45 spans over 2 us rose from 61/60 to 80. Whole marked
  Post p50 fell 206.08→199.52 us on GDN and 208.16→201.84 us on
  QSA. QSA stage-47 p95 grew 19.52→21.58 us while its Post p95
  fell 222.70→213.90 us. Perfetto imported 61,440 stage-45 spans on
  640 tracks. Decode Post LDS is unchanged, with private bytes
  488→424 and SGPR/VGPR counts 106/224→90/221.
  Six repeats with seed 42 and two warmups measured 17.023→16.659 ms
  TPOT and 58.75→60.03 decode tok/s with overlapping repeat ranges.
  Both runs started idle and passed serving shadow. Eight TP8 ranks
  passed 576 real-weight eager/graph cases and 9,792 bitwise
  comparisons across layers 0/3/32 and rows 1/2/4/8, including the
  immediate next mailbox publisher. The rebuilt GDN passed 160
  exact cases and 176 reference checks, and the IO and PLE passed
  96 and 192 TP8 reference cases. Both QSA device entries retain
  byte-identical instructions. CPU regression passed 163 with five
  skips. All eight serving graph/eager checks passed and all 64
  profile output IDs match. Both captures recorded a non-reproducible
  native shadow reference. The eight cards returned to idle. Evidence is under
  `monokernel_reports/qwen_moe_publish_columns_20261206/` and the
  matching `qwen_moe_publish_columns_candidate_20261206` bench and
  profile directories.
- **Remaining per-tile dependencies after MoE publish (2026-12-06).**
  The eight raw rank traces in
  `profiles/qwen_moe_publish_columns_candidate_20261206/` give these
  rank-local p50 baselines at TP8 bs1 512→64, Graph, MTP off.
  MoE 47→65 takes 21.76/22.40 us on GDN/QSA Post, with 6.72 us
  in stage 65 on both. The batch-1 peer reducer already holds the
  same BF16-truncated value in multiple lane groups. Four groups
  can inject their own residual branches as stage 19 does for
  attention. Keep the consumed acknowledgement ordered after all
  local reads and compare through the next mailbox entry as well.
  GDN 315→312 takes 22.88 us, with six CUs above 2 us in the
  gate stage. Its six heads can release gate+core separately after
  the four recurrence quarters of each head complete. Check the
  cost of readiness signaling against the current grid barrier.
  QSA 406→408 takes 17.92 us. The index-head-zero block can
  compress in place on every fourth token at batch 1. PLE 520→521
  takes 125.76 us. Query RMSNorm reads the input and can be
  scheduled before the embedding exchange or beside K/V projection.
  PLE 522→524 takes 49.28 us and has branch-local dependencies.
  Tail 644 through the last 634 takes 467.12 us over 16 windows.
  Pipelining future vocabulary chunks needs explicitly ordered
  per-chunk mailbox ownership and unchanged final logits layout.
- **Batch-1 MoE reduce/inject variants screened (2026-12-06).**
  Three candidates used the attention reducer's lane-to-branch mapping.
  The first injected before acknowledging with the original system
  fence. The second used the device grid fence after the system-scope
  reads. The third carried each CU's truncated result in registers
  across the original barrier and injected afterward. Each passed
  576 TP8 eager/graph cases and 9,792 bitwise comparisons, including
  the next publisher. In interleaved graph runs on layers 0/3/32, the
  median time from reduce start through the next publisher grew
  1.5%–2.7%, 3.2%–4.8%, and 0.9%–4.1%, respectively. All three
  candidates were reverted at screening. The fresh baseline loaded
  the five preceding library hashes on each rank and measured
  16.566 ms TPOT and 60.37 decode tok/s over six repeats. Evidence
  is in `monokernel_reports/qwen_moe_reduce_inject_20261206/` and
  `bench_results/qwen_moe_reduce_inject_baseline_20261206/`.
- **Batch-1 GDN recurrence to gate per head (2026-12-06).**
  Each head retains its four recurrence quarters. The last arriving
  quarter normalizes and gates its own head with the original ordered
  BF16 and FP32 operations. Six device-scoped counters are reset at the
  convolution barrier, and the gate wave reads the published BF16
  pairs through L2. Stage 320 joins the completed heads for the existing
  output projection. Multi-row decode and verify retain their stage
  sequence. All three GDN entries retain the prior register, LDS and
  private-segment metadata. The other four serving libraries match
  their preceding hashes on all eight ranks.
  The matched TP8 bs1 512→64 full-Graph MTP-off profile measured
  recurrence-through-gate release p50/p95 of 22.88/23.68→
  16.96/17.76 us across 576 windows. Median CU wait fell
  18.24→14.08 us. Whole marked GDN p50/p95 fell
  122.08/125.12→120.48/122.72 us. QKVZ, convolution and output release
  medians each grew by 0.32 us. Perfetto imported 46,080 stage-320
  spans on 640 tracks. The fresh six-repeat baseline and candidate
  with seed 42 and two warmups measured 16.566→16.649 ms TPOT and
  60.37→60.07 decode tok/s. Repeat ranges overlap. Both runs began
  idle and passed serving shadow.
  The deployed GDN passed 160 real-weight eager/graph cases and 1,440
  bitwise comparisons, including invalid slots and verify rows 4/8,
  plus 176 reference checks. CPU regression passed 163 with five skips.
  All eight graph/eager comparisons passed, all 64 profile IDs match,
  and both captures report a non-reproducible native shadow reference.
  The cards returned to idle. Evidence is in
  `monokernel_reports/qwen_gdn_head_gate_20261206/` and the matching
  `qwen_gdn_head_gate_candidate_20261206` bench and profile directories.
- **Batch-1 QSA index ring write and compression within a block (2026-12-06).**
  The index-head-zero block compresses its completed four-token ring
  after its existing block barrier. Other heads normalize and rotate
  during that work. Batch 1 joins at stage 414, replacing 406 and 408.
  Multi-row and verify keep the grid barrier that orders all writers to
  a request's ring. The original input order, BF16 rounding, 1D and
  three-axis position mapping, and compressed-key writes are preserved.
  Both QSA entries retain their register, LDS and private usage.
  The first fused implementation saved 6.72/6.56 us in the target window
  in no-compression/compression order. It grew softmax+attention by
  4.80 us in both groups. The selected version shares the final barrier
  call site and folds out the multi-row branch in the transposed batch-1
  entry. In the component Graph screen it restored stage 412 and passed
  exact output checks across the three builds.
  The selected four-step TP8 bs1 512→64 full-Graph MTP-off capture
  measured 17.92→11.04 us p50 through release over 288 no-compression
  windows and 21.60→14.88 us over 96 compression windows. Median
  per-CU wait fell 13.44→8.48 and 17.28→12.48 us, respectively.
  Whole marked QSA fell 215.12→208.16 and 219.20→212.24 us.
  Across 6,048 serving QSA launches per arm, the median of rank
  mean kernel durations fell 208.83→203.38 us.
  Stage 412 stayed at 32.48 and 32.80 us. Perfetto imported 30,720
  stage-414 CU spans on 640 tracks.
  The matched six-repeat bench with seed 42 and two warmups measured
  16.649→16.583 ms TPOT and 60.07→60.30 decode tok/s. A fresh run of
  the same baseline binaries measured 17.507 ms and 57.17 tok/s.
  That restart difference exceeds the candidate effect. All runs
  began idle and passed serving shadow. The selected serving QSA
  binary passes 400 real-weight eager/graph cases and 4,400 bitwise
  comparisons, including 80 three-axis cases, both KV layouts,
  decode rows 1/2 and verify rows 4/8. All 320 reference checks pass,
  worst output nrmse 0.00392. CPU regression passed 163 with five skips.
  Eight-rank graph/eager state and logits match and all 64 profile
  output IDs match. The CU captures recorded a non-reproducible
  native shadow reference. All eight cards returned to idle. Evidence is in
  `monokernel_reports/qwen_qsa_ring_compress_20261206/`, its
  `shared_barrier/` subdirectory, and the matching
  `qwen_qsa_ring_compress_shared_barrier_20261206` serving runs.
- **PLE query normalization during embedding lookup rejected (2026-12-06).**
  At batch 1, four otherwise idle blocks normalized the query at stage
  501. The later stage 521 still had to normalize the projected key.
  Across 32 matched TP8 bs1 512→64 full-Graph MTP-off CU windows,
  stage 501 release p50 grew 7.68→9.60 us and stage 521 moved
  10.48→10.40 us. The subsequent gate stage grew 32.40→38.08 us.
  Perfetto imported 2,560 stage-501 spans on 640 tracks. The median
  of rank mean PLE kernel durations grew
  233.68→242.35 us over 504 launches per arm. The six-repeat bench
  measured 16.583→17.208 ms TPOT and 60.30→58.17 tok/s, with
  overlapping repeat ranges. Both starts were idle and both benches
  passed serving shadow. The candidate passed 384 TP8 eager/Graph
  cases, 3,840 bitwise tensor comparisons and 192 reference checks.
  CPU regression passed 163 with five skips. All eight serving ranks
  passed graph/eager equality and all 64 generated profile IDs matched.
  The CU captures reported non-reproducible native shadow references.
  Evidence is in `monokernel_reports/qwen_ple_early_query_20261206/`
  and the matching benchmark and profile directories.
- **Batch-1 PLE key normalization through short convolution (2026-12-06).**
  The four query-normalization blocks skip the value projection. Four
  branch blocks then run key normalization, gate and convolution norm
  with block barriers. The convolution blocks accumulate the three
  history taps during that work. Stage 525 releases the current tap,
  history shift and residual. The FP32 addition/FMA and BF16 rounding
  sequences are preserved. The interleaved TP8 Graph screen compared
  six builds. Query normalization in either early window regressed
  when moved by itself. The selected combined build measured
  218.44→206.84 us for the whole component, with bitwise equality
  across all builds.
  The matched TP8 bs1 512→64 full-Graph MTP-off capture measured
  59.20→44.16 us p50 from key normalization through convolution over
  32 windows. Whole marked PLE fell 244.08→229.44 us. Stages 501,
  520 and 524 changed by at most 0.08 us at p50. Stage 525's median
  longest CU span was 32.48 us and its release p50 was 36.64 us.
  Perfetto imported all 2,560 stage-525 spans on 640 tracks. Both
  builds use 10,248 bytes of LDS, 312 private bytes and 105 VGPRs.
  The median of rank mean PLE kernel durations over 504 launches per
  arm was 233.68→221.49 us. Six benchmark repeats with seed 42 and two
  warmups measured 16.583→16.868 ms TPOT and 60.30→59.29 tok/s.
  Repeat ranges overlap, and both benches started idle and passed
  serving shadow.
  The selected serving binary passed 384 TP8 eager/Graph cases and
  3,840 bitwise comparisons across rows 1/2/4/8, plus 192 TP8
  reference checks. The worst output nrmse was 0.000014. CPU regression
  passed 163 with five skips. All eight graph/eager state and logit
  checks passed and all 64 profile output IDs matched. The CU captures
  report non-reproducible native shadow references. Evidence is in
  `monokernel_reports/qwen_ple_conv_overlap_20261206/` and the
  matching benchmark and profile directories.
- **Batch-1 LM head and logits gather per block (2026-12-06).**
  Each block projects its original vocabulary tiles, publishes the
  same BF16 bytes with 24-bit epoch tags and releases a flag for those
  columns. It waits only for corresponding columns on the eight ranks
  and writes those logits in rank-major order. The tail uses one
  mailbox epoch, with the preceding consumed guard beside HC mix and
  the new consumed acknowledgements after all reads. A first candidate
  overwrote tagged words with packed BF16 and failed the next entry
  at stage 612. The selected build retains epoch tags in the shared
  words so the next collective can poll them while peers catch up.
  In 32 matched TP8 bs1 512→64 full-Graph MTP-off capture windows,
  LM head through final gather release p50/p95 fell
  470.32/477.51→371.12/374.40 us. Median time between the first actual
  peer read and the last block publishing its columns was 100.88 us.
  Whole marked tail p50 fell 520.00→426.72 us. The guard moves into
  stage 640, whose p50 grew 8.80→13.92 us. Over 504 launches per arm,
  the median rank mean kernel duration fell 501.88→418.31 us.
  Existing trace views show the tail at its original position and
  preserve the new launch symbol in the event arguments. Perfetto
  imported all 2,560 spans for each of stages 645, 646 and 647. The
  import placed overlapping slices on overflow tracks. The overlap
  and release measurements use raw rank-local CU timestamps.
  The six-repeat benchmark with seed 42 and two warmups measured
  16.868→16.461 ms TPOT and 59.29→60.75 tok/s, with disjoint
  repeat ranges for this pair. Against the build before the PLE
  changes, TPOT was 16.583→16.461 ms and throughput was 60.30→60.75
  tok/s, with overlapping repeat ranges. All benchmark starts were
  idle and passed serving shadow. Both CU captures report
  non-reproducible native shadow references.
  TP8 validation passed 768 eager/Graph cases and 3,072 bitwise
  comparisons across consecutive single- and multi-row launches.
  The 96 TP8 reference checks passed, with all argmax values matching
  and worst logit nrmse 0.000060. CPU regression passed 163 with five
  skips. All eight graph/eager state and logit checks passed and
  all 64 generated profile IDs matched. All eight cards returned to
  idle after serving. Evidence is in
  `monokernel_reports/qwen_tail_logits_overlap_20261206/` and the
  matching benchmark and profile directories.
- **Long-context QSA scores to attention by row and head (2026-12-06).**
  The single-request four-row MTP verify kernel groups the 80 CUs into
  twelve groups of six or seven. At a first-row length of 4,096 tokens
  or more, each group keeps its BF16-rounded query operands in registers
  and releases softmax as soon as its own scores are ready. Device-scope
  counters reuse the second half of the initialized split counter slots.
  Stage 415 records local group readiness. The 64-token split, prefix
  maximum, rounded probabilities, and ordered FMA and rescale chains
  are preserved. The earlier decode entries and the new verify entry
  all use 25,368 LDS bytes, zero private bytes and 120 VGPRs.
  In the real-weight interleaved Graph screen at 108,043 tokens with
  transposed KV, rank 7's score-through-softmax median was 385.12 us.
  Preparing the rounded query during index sorting reduced it to
  337.76 us. The selected per-head build measured 247.84 us. Both
  variants matched the baseline output bitwise in the screen.
  The matched 108,544→64 real-code serving profiles used TP8, batch 1,
  BF16 KV capacity 131,072 and EAGLE 3/1/4 with full Graph. Across
  384 raw rank-local windows, score through softmax release p50/p95
  fell 380.00/382.72→240.32/243.52 us. Whole QSA fell
  964.00/968.78→821.12/826.24 us. The earliest CU group could start
  softmax 10.40 us before the last group became ready at the median.
  Index score, sort-through-merge and output p50 were
  184.80→181.76, 127.36→127.68 and 27.52→28.16 us. The median rank
  mean Torch QSA duration fell 952.71→810.64 us over 1,920/1,824
  launches. Perfetto imported all 30,720 stage-415 spans on 640 tracks.
  It moved some overlapping stage-412 slices to overflow tracks.
  Both services ran all target rounds on Graph (21/20),
  with all 98 fused execution counters and graph/eager logits and
  state checks matching on eight ranks. The two generated sequences
  first differ at the twentieth token. Both captures and benches
  report non-reproducible native full-model shadow references.
  The matching three-repeat 108,544→64 synthetic-input benchmark used
  seed 42 and one warmup. Mean TPOT was 17.628→16.479 ms and decode
  was 56.77→60.81 tok/s, with overlapping repeat ranges. Total decode
  window time divided by exact graph verify passes was
  46.92→45.14 ms/round over 71/69 rounds, and mean accept length was
  2.71→2.79. Both were started with eight idle cards.
  Real-weight QSA A/B passed 480 eager/Graph cases and 5,760 bitwise
  tensor comparisons across both KV layouts, including 64 cases on all
  eight TP shards at the 108,544-token length. The selected binary
  also passes 320 QSA reference checks through 8,189 tokens (worst
  output nrmse 0.00374). CPU regression passed 163 with five skips.
  All eight cards returned to idle after the runs.
  Evidence is in `monokernel_reports/qwen_qsa_head_attention_20261206/`,
  the matching before/after benchmark and profile directories.
- **Long-context verify QSA index-score lookahead (2026-12-06).**
  Single-request four-row verify keeps the balanced score producer
  and its compressed-key reuse. Each 32-lane group loads its next
  compressed key ahead of the current score arithmetic. A contiguous
  fill writes the same negative-infinity score tail. The fast path
  applies when score scratch needs at least sixteen 1,024-group
  chunks. The score reduction order and top-512 selection are preserved.
  In the interleaved 108,043-token Graph screen (rank 7, transposed KV),
  grouping score producers by 512-score half-chunk so sorting could
  start early passed bitwise checks but grew the score-through-merge
  window 293.60→306.08 us. Lookahead measured 286.88 us. The variants
  for immediate half-pair merge and full-chunk wave sorting also
  passed exact checks. Both were slower than lookahead alone in the
  108,043-token index window in the second interleaved screen.
  The matched 108,544→64 real-code TP8 bs1 full-Graph EAGLE 3/1/4
  capture measured 181.76→174.88 us for stage 409 and 308.48→301.12 us
  p50 from index score through final merge across 384 windows. The
  latter p95 fell 311.04→303.02 us. Whole marked QSA fell
  821.12→813.28 us. Sort-through-merge, attention score-through-softmax,
  and output changed by at most 0.64 us at p50. All 64 profile output IDs
  match. The captures recorded 20/22 exact Graph verify rounds and all
  98 fused execution counters on each of eight ranks. Perfetto imported
  30,720 spans each for stages 409 and 416 on 640 tracks.
  The matching three-repeat benchmark with seed 42 and one warmup
  measured 16.479→16.847 ms TPOT and 60.81→59.43 tok/s, with overlapping
  repeat ranges. The decode window per verify round measured
  45.14→45.49 ms and mean accept length 2.79→2.75. Both starts were
  idle. The evidence supports the QSA stage gain. Both benchmarks and
  captures reported non-reproducible native full-model shadow references.
  Real-weight A/B passed 528 eager/Graph cases and 6,336 bitwise tensor
  comparisons, including the activation boundary, both KV layouts,
  and 64 cases over all eight TP shards at the serving length. The
  candidate also passed 320 independent QSA reference checks through
  8,189 tokens and 163 CPU checks with five skips. Evidence is in
  `monokernel_reports/qwen_qsa_index_handoff_20261206/` and the matching
  bench and profile directories.
- **Four-row verify MoE gate/up, fold and down by row (2026-12-06).**
  Twenty blocks own each row. They keep the original block-major
  gate/up K-part order and the shared expert projection hoisted into
  the router guard. A row counter releases the original BF16-rounded
  fold and SiLU, then the down projection. Stages 67 and 68 record
  these row-local waits. The counter slots lie beyond the live
  projection and routing scratch. The grid joins before MoE publish.
  The first wave-major projection candidate passed exact checks but
  grew gate/up through publish by 0.85–1.24% on layers 0/3/32. The
  block-major variant reduced the same window by 1.63–4.13% in the
  interleaved TP8 component replay.
  In matched 108,544→64 real-code TP8 bs1 full-Graph EAGLE 3/1/4
  profiles, gate/up through down p50 was 102.24→99.36 us for GDN Post
  and 101.76→99.36 us for QSA Post. Through publish it fell
  110.88→108.00 and 110.40→107.84 us over 1,152/384 windows. Whole
  Post p50 fell 304.80→301.12 and 304.16→300.32 us. The first row
  starts folding 1.12 us before the last row completes gate/up at p50.
  The fold-to-down overlap median is 1.60/1.76 us. Publish and reduce
  p50 changed by at most 0.48 us. All 64 generated IDs match and all
  98 fused operator counters match the 22/21 exact verify rounds on
  each rank. All eight ranks pass graph/eager equality. Perfetto
  imported 122,880 spans each for stages 67 and 68 on 640 tracks.
  The matched three-repeat bench measured 16.847→17.332 ms TPOT
  and 59.43→58.24 tok/s. Verify round time fell 45.49→44.27 ms over
  70/74 timed rounds with accept length 2.75→2.62. Both starts were
  idle. The two benches and captures report non-reproducible native
  shadow references.
  Each variant passed 576 real-weight TP8 eager/Graph A/B cases and
  9,792 bitwise tensor comparisons, including the next mailbox publisher.
  The rebuilt QSA entries are instruction-byte identical to baseline.
  The other rebuilt entries pass 160 GDN exact and 176 GDN reference
  cases, plus 96 IO and 192 PLE reference checks. CPU regression
  passed 163 with five skips. Evidence is in
  `monokernel_reports/qwen_verify_moe_row_handoff_20261206/`
  and the matching benchmark and profile directories.
- **Paired-row verify LM head and larger logits bands (2026-12-06).**
  One wave reuses a vocabulary weight tile for two rows, keeping each
  row's original FP32 MMAC chain and BF16 store. The four-row tail
  uses the full tagged mailbox capacity to gather two vocabulary
  bands instead of four. Eight-row verify also shares weights in
  pairs and uses its original four bands. Publish, consume and epoch
  ownership remain ordered by the existing collective protocol.
  In the interleaved real-weight TP8 screen, the four-row LM head
  measured 868.00→473.44 us using paired tiles. A two-band candidate
  that published and gathered within each block passed exact checks
  but grew the four-row tail 939.12→953.92 us against paired tiles
  alone. The selected larger-band gather reduced its gather median
  362.24→307.20 us. All retained paths are bitwise equal to baseline.
  In the matched 108,544→64 real-code TP8 bs1 full-Graph EAGLE 3/1/4
  profiles, the 32 rank-local windows measured LM head
  866.56→475.44 us, subsequent gather 373.60→300.24 us, and the
  entire marked tail 1,348.40→885.28 us at p50. Tail HC mix was
  108.48→108.64 us. Perfetto imported 2,560 stage-644 spans and 5,120
  stage-634 spans across 640 CU tracks. Stage medians use the raw
  rank-local timing records. Every profiled round used Graph (21/22), with
  98 exact fused counters and graph/eager state and logits equality
  on all eight ranks. The cross-start profile output IDs first
  differ at token 41. The native shadow reference was non-reproducible
  in both profiles and both benchmarks.
  The matched three-repeat bench measured 17.332→16.256 ms TPOT,
  58.24→61.68 tok/s, and 44.27→43.89 ms per verify round (74/70
  rounds), with mean accept length 2.62→2.75. Compared with the
  build before these three optimizations, the same bench measured
  45.14→43.89 ms per verify round and 60.81→61.68 tok/s. Repeat
  ranges overlap, and all four benchmark starts saw eight idle cards.
  The actual serving binary passed 768 real-weight TP8 eager/Graph
  cases and 3,072 bitwise comparisons across rows 1/2/4/8, including
  the following embedding collective. It also passed 192 reference
  cases with all argmax values matching (worst logit nrmse 0.000060).
  CPU regression passed 163 with five skips. Evidence is in
  `monokernel_reports/qwen_verify_tail_paired_rows_20261206/`
  and the matching benchmark and profile directories. The test
  service exited and all eight cards returned to idle.
- **Four-row GDN QKVZ projection and convolution within a block (2026-12-06).**
  Each block owns 16 Q/K/V channels. The four waves compute the four K
  quarters, sharing a weight tile between pairs of draft rows. The first
  wave folds the same FP32 partials in order, rounds to BF16 and advances
  the convolution for those channels in draft order. The first 48 blocks
  also project the independent Z channels. Four other blocks project BA
  before the grid joins for recurrence. Stage 321 replaces stages
  316, 310 and 314 for a single verify request.
  In the interleaved real-weight Graph screen, paired weights with the
  original barriers shortened projection through convolution by about
  34% at p50. The block-local handoff shortened it by about 47% and
  passed the exact checks. The selected verify kernel uses 24,584 LDS
  bytes and 187 VGPRs, with zero private bytes and zero VGPR spills.
  The matched real-code TP8 profiles at 108,544→64 recorded 1,152
  rank-local GDN windows per build. From the preceding grid release
  through convolution release, p50/p95 fell 82.24/84.32→44.00/44.80 us.
  The p50 to last arrival fell 78.40→40.32 us, and the median per-CU
  grid wait fell 14.72→10.88 us. Whole marked GDN p50 fell
  247.84→209.44 us. Mix, recurrence, gate/core and output p50 each
  changed by at most 0.16 us. The median rank mean Torch kernel
  duration fell 241.69→205.62 us, over 756/720 launches per rank.
  Perfetto imported 92,160 stage-321 compute spans on 640 CU tracks.
  Both profiles ran every verify round on Graph (22/21), passed all
  98 fused counter checks per rank and recorded non-reproducible
  native shadow references. The independently generated sequences
  first differ at token 15.
  The selected serving GDN binary passed 640 exact cases and 6,400
  bitwise tensor comparisons on all eight TP shards, including eager and
  Graph, widths 1/2/4/8, invalid slots, invalid scratch rows, BA,
  convolution history and recurrence snapshots. It passed 704 reference
  cases (worst output nrmse 0.00360). Targeted CPU regression passed 163
  with five skips. The broader contract/source tests reproduced the same
  49 failures on a clean HEAD snapshot. The gfx950 registry suite could
  not collect with this SGLang installation.
  In the matched TP8 full-Graph EAGLE 3/1/4 benchmark (108,544→64,
  seed 42, one warmup, three repeats), TPOT was 16.256→16.176 ms
  and decode was 61.68→62.54 tok/s, with overlapping repeat ranges.
  Decode window time per verify round was 43.89→43.06 ms over 70/71
  rounds, with mean accept length 2.75→2.73. Both starts saw eight idle
  cards, and the other four serving library hashes matched. All eight
  ranks passed Graph/eager checks. Both benches recorded native
  full-model shadow failures. Evidence is in
  `monokernel_reports/qwen_gdn_verify_projection_20261206/`
  and the matching benchmark and profile directories. The test
  service exited and all eight cards returned to idle.
- **Batch-1 short decode handoff audit (2026-12-06).** The 512→64
  TP8 full-Graph, MTP-off trace in `profiles/qwen_tail_logits_overlap_20261206/`
  is the latest matching CU capture. Measurements are rank-local p50
  over four steps on all eight ranks. These windows describe the
  recorded build and are baselines for candidates.
  - MoE stages 42–44 take 44.16 us for both Post types (1,152/384
    GDN/QSA windows). Median CU wait at stage 42 is 13.12/13.04 us.
    The existing down groups of seven or eight CUs can also own
    their slot's gate/up tiles and release SiLU and down per slot.
    Shared gate/up can start during routing. At stage 49 a median
    two CUs compute for more than 2 us and median CU wait is
    10.88 us. Routed slots still need the corrected IDs and weights.
  - QSA stages 409–410 take 21.44 us (384 windows). For up to 512
    complete four-token groups, token selection already expands in
    order independent of the index scores. The main attention score
    path can use that order while the index scores are written.
    Preserve ring and compressed-key updates, diagnostic tensors,
    and the existing sparse selection above the threshold. QSA
    stages 411–412 take 60.80 us, with median CU wait 6.52 us at
    stage 411. Attention can also release by head after the scores
    needed for that head's prefix maxima are available.
  - GDN stage 316 takes 30.88 us with median CU wait 12.64 us
    (1,152 windows). Batch-1 projection quarters can be grouped
    by channel tile so the owning CU folds and convolves directly.
    The four-row implementation demonstrates this handoff with
    paired weights. Screen batch-1 tile balance and the BA tail
    separately.
  - Across attention and Post launches, the first inject gate dot
    reads the normalized residual, which is available before the
    attention output projection. It can be computed in the attention
    launch before the Post handoff. Compare the full window through
    attention all-reduce because the current dot already overlaps
    peer epoch acquisition in Post.
- **Batch-1 MoE gate/up to down by expert slot (2026-12-06).** The
  gate/up projection reuses each existing seven- or eight-CU down
  group. Wave-major mapping spreads the second projection tasks
  among the group's blocks. Stage 69 uses a device-scope counter
  for that slot, initialized during routing. Each CU can then fold
  the four quarters and run SiLU and down, keeping the original
  FP32 accumulation and BF16 rounding. The grid still joins for
  the 11-slot combine and TP8 publish.
  Four variants passed 576 real-weight TP8 eager/Graph cases and
  9,792 bitwise comparisons each, including a subsequent mailbox
  publisher. On layers 0/3/32 the selected mapping shortened
  gate/up through down by 13.64–15.16% and whole Post by
  2.95–3.29% in the interleaved component screen. Block-major
  dispatch and local activation-tile fold shortened the former
  window by 0.83–1.65% and 2.49–3.29%, respectively. Shared-expert
  lookahead reduced the local stage further on some layers, with
  mixed effects on whole Post compared with the simpler mapping.
  In the matched real service profiles, gate/up through down p50
  fell 43.36→38.08 us for both Post types, across 1,152 GDN and
  384 QSA windows. Median CU wait fell 13.12/13.04→3.04 us.
  At p50, the first down started 3.36→0.16 us after the last
  projection arrival. Whole marked Post fell 199.68→196.00 us
  after GDN and 200.32→197.44 us after QSA. Stage 47 grew
  1.44/1.52 us and GDN/QSA stage 19 grew 0.48/1.76 us at p50.
  Perfetto imported all 122,880 stage-69 spans on 640 CU tracks.
  Its imported layout uses overflow tracks for overlapping slices.
  The stage comparisons use the raw rank-local timestamps.
  All 64 generated IDs matched. Both CU captures recorded a
  non-reproducible native shadow reference.
  The matched TP8 bs1 512→64 full-Graph MTP-off benchmark (seed 42,
  two warmups, six repeats) measured 16.548→16.247 ms mean TPOT and
  60.43→61.55 tok/s. The repeat ranges were disjoint. Both starts
  saw eight idle cards, both benchmarks passed serving shadow,
  and each counted 378 measured Graph steps per rank. The tested
  core library was loaded on all eight serving ranks, which pass
  graph/eager state and logit checks. Targeted CPU regression passed
  163 with five skips. The rebuilt GDN passed 160 exact and
  176 reference cases. QSA and IO device entry instruction bytes
  matched the baseline. The rebuilt QSA, IO and PLE also passed
  224, 96 and 192 reference cases, respectively. The services
  exited and all eight cards returned to idle. Evidence is in
  `monokernel_reports/qwen_decode_moe_slot_handoff_20261206/`
  and the matching benchmark and profile directories.
- **Batch-1 short QSA index and attention scores in parallel (2026-12-07).**
  With transposed KV and at most 512 complete four-token groups, eight
  CUs compute index scores while 24 CUs per attention head score
  tokens in sequence order. Each head's waves keep their BF16-rounded
  query operands in registers. The combined stage 420 keeps all score, index
  padding and selected-token scratch writes. KV and index ring updates,
  split softmax and output projection retain their arithmetic.
  In the interleaved Graph screen at 512 tokens, the two rank/layer
  pairs measured 44.00/45.84→17.76/18.16 us from KV/compression release
  through the score barrier. The candidate that pooled all valid
  score tasks measured 22.24/22.88 us. Above the 2051-token threshold,
  sparse selection follows the existing path. The recompiled tiled
  kernel measured 3.52–5.04 us longer at 2052 and 4093 tokens in
  that component screen. All QSA entries use 120 VGPRs, 25,368 LDS
  bytes and no private bytes.
  The matched 512→64 TP8 bs1 full-Graph MTP-off CU profiles recorded
  384 rank-local windows. KV/compression release through score release
  fell 48.64/50.08→20.32/24.00 us at p50/p95. Median CU wait across
  that window fell 20.16→9.44 us. The combined window through softmax
  fell 85.92→57.76 us and whole marked QSA fell 214.88→187.68 us
  at p50. Softmax grew 0.16 us and output grew 0.80 us at p50.
  The median rank mean serving QSA launch fell 208.53→184.37 us
  over 756 launches per rank in each capture. Perfetto imported
  30,720 stage-420 compute spans on 640 CU tracks and placed
  overlapping slices on overflow tracks. The quantitative comparison
  uses raw rank-local timings. All 64 generated IDs
  match. The preceding profile recorded a non-reproducible native
  shadow reference and the candidate profile passed its serving shadow.
  The serving QSA binary passed 952 eager/Graph exact cases and
  11,424 bitwise comparisons with real weights, including all eight
  TP shards, both layouts, three-axis positions, four-/eight-row
  verify and 40 same-Graph runs across 2047–2054 tokens. It also
  passed 384 reference cases. Targeted CPU regression passed 163
  with five skips.
  The seed-42 benchmark with two warmups and six repeats measured
  16.387→16.068 ms TPOT and 61.04→62.24 tok/s against the fresh
  baseline. The preceding baseline measured 16.247 ms and 61.55
  tok/s. Repeat ranges overlap. All three benchmark starts saw
  eight idle cards. All passed serving shadow, all eight graph/eager
  state and logit checks, and 378 timed Graph steps per rank. Both
  baselines loaded the same five library hashes on all ranks.
  Only the QSA library differs in the candidate. Evidence is in
  `monokernel_reports/qwen_qsa_short_scores_20261207/` and the
  matching benchmark and profile directories.
- **Batch-1 GDN QKVZ projection through convolution within a block (2026-12-07).**
  One block owns each tile's four K quarters. Blocks with a second tile
  stage both sets of quarters in LDS and use separate waves to fold the
  tiles after one block barrier. Each Q/K/V tile feeds the same channel
  convolution and history update directly. One block runs BA in parallel
  with the channel tiles, keeping the full-K accumulation chain.
  Stage 322 joins the grid before recurrence in place of stages 316/319.
  The interleaved real-weight Graph screen compared three mappings.
  One block barrier for both tiles shortened projection through
  convolution by 32.57% at p50. Folding and convolving each tile before
  starting the second saved 27.56%. Interleaving weight loads for both
  tiles saved 30.96% and used 120 VGPRs. The selected entry uses 90
  VGPRs and 25,736 LDS bytes with zero private bytes and VGPR spills.
  In 1,152 matched rank-local windows, projection through convolution
  release p50/p95 fell 38.72/39.68→25.92/26.72 us, and median CU
  wait fell 16.80→5.28 us. Single-tile blocks reached stage 322 a
  median 7.52 us before two-tile blocks. The BA block coincided with
  the last arrival at both p50 and p95. Whole marked GDN fell
  120.96→100.96 us. The mix, recurrence through gate/core, and
  output windows changed 53.92→49.60, 16.00→13.60, and
  12.32→11.84 us, respectively. The median rank mean serving GDN
  launch fell 117.21→96.98 us over 2,268 launches per rank in
  each capture. Perfetto imported 92,160 stage-322 compute spans
  on 640 CU tracks. All 64 output IDs matched and all eight Graph/eager
  state and logit checks passed. The preceding capture passed
  serving shadow and the candidate capture reported a
  non-reproducible native shadow reference.
  The deployed GDN binary passed 640 real-weight eager/Graph cases
  and 6,400 bitwise tensor comparisons on all eight TP shards,
  including rows 1/2/4/8, BA, convolution history, recurrence
  snapshots, and invalid slot/scratch indices. All 704 reference
  cases passed (worst output nrmse 0.00360). CPU regression passed
  163 with five skips.
  The matched TP8 bs1 512→64 full-Graph, MTP-off bench with seed 42,
  two warmups and six repeats measured 16.068→15.292 ms mean TPOT
  and 62.24→65.40 tok/s. The repeat ranges are disjoint. Both
  benchmarks started on eight idle cards, passed serving shadow
  and counted 378 timed Graph replays on each rank. Only the GDN
  library hash differs. Test services exited and all eight cards
  returned to idle. Evidence is in
  `monokernel_reports/qwen_gdn_decode_projection_20261207/` and
  the matching benchmark and profile directories.
- **Batch-1 GDN BA output partition and paired tile loads (2026-12-07).**
  Four blocks each project three BA outputs with the original
  full-K FP32 chains. The other blocks absorb their Q/K/V tiles.
  When a block projects two tiles, two independent MMAC accumulators
  share the pipelined input loads and keep the ordered K chains.
  The existing block-local fold and convolution and stage-322 grid
  join retain their ordering. Decode uses 120 VGPRs (previously 90)
  and 25,736 LDS bytes with zero private bytes and VGPR spills.
  Seven bitwise candidates were screened. Splitting BA alone moved
  its arrival earlier in several variants and left the overall
  component window near baseline. Four waves on one block lengthened
  the window. The selected four blocks with paired input loads cut
  the window 5.88% and whole GDN 1.83%. Two waves with paired inputs
  saved 2.63% and 1.16%, respectively. Staging BA in LDS alongside
  paired inputs slowed whole GDN by 12.27%.
  In 1,152 rank-local TP8 batch-1 512→64 full-Graph MTP-off serving
  windows, BA arrival p50/p95 changed 22.56/23.36→21.76/22.72 us.
  Last QKVZ arrival p50 changed 21.12→19.52 us, and the complete
  projection/convolution window fell 25.92→25.28 us. Whole marked
  GDN fell 100.96→100.32 us at p50 and 102.56→102.40 us at p95.
  BA was the last or tied arrival in 97.92%→91.41% of windows.
  Median CU wait grew 5.28→6.24 us as the other tiles finished earlier.
  The median rank mean serving GDN duration was 96.98→96.29 us
  over 2,268 launches per rank. Perfetto imported 92,160 stage-322
  compute spans across all 640 CU tracks.
  All 64 generated IDs match and all eight Graph/eager state and
  logit checks passed. Both captures had non-reproducible native
  shadow references.
  The deployed library passed 640 real-weight TP8 eager/Graph cases
  and 6,400 bitwise comparisons on all eight shards, including BA,
  rows 1/2/4/8, invalid indices, convolution and recurrence states.
  All 704 reference cases passed (worst output nrmse 0.00360).
  Targeted CPU regression passed 163 with five skips.
  The matched six-repeat benchmark with seed 42 and two warmups
  measured 15.292→15.377 ms mean TPOT and 65.40→65.07 tok/s.
  A second start with the same candidate binary measured 15.311 ms
  and 65.32 tok/s. The repeat ranges overlap. All three benchmark
  starts saw eight idle cards and each run passed serving shadow
  and 378 measured Graph steps per rank. All eight ranks report the
  same library hashes, with only GDN differing from the preceding
  build. The measured improvement is local to GDN. Test services
  exited and all eight cards returned to idle. Evidence is
  in `monokernel_reports/qwen_gdn_decode_ba_20261207/`.
- **Batch-1 attention to Post gate overlap (2026-12-07).** On each
  rank, four otherwise idle blocks compute the first residual inject
  gates during GDN recurrence (stage 320) or QSA rotary and cache
  writes (stage 414). The existing attention mix produces the
  normalized residual before either window. The original gate dot
  and FP32 sum order write to the existing Post scratch. Same-stream
  launch order makes the gates available to Post. Standalone,
  multi-row decode and MTP verify calculate their gates in Post.
  In the real TP8 batch-1 512→64 full-Graph MTP-off capture, Post
  stage 10 p50 fell 13.76→10.88 us after either layer type. The four
  gate blocks' longest compute span p50 changed 1.76→4.16 us in
  GDN and 1.92→4.00 us in QSA. Whole-grid stage 320 grew 14.40→14.88
  us and stage 414 grew 11.04→11.36 us. The full window from the
  attention start through residual injection fell 140.80→138.72
  us across 1,152 GDN windows and 228.16→224.96 us across 384 QSA
  windows. Through Post completion the medians fell 297.60→295.84
  us and 386.08→383.68 us, respectively. The median of rank means
  from the serving GPU timestamps including the launch gap fell
  275.63→274.17 us after GDN and 364.25→362.08 us after QSA.
  The real-weight interleaved TP8 screen passed 768 eager/Graph
  decode cases and 19,104 tensor comparisons, including attention
  outputs, Post intermediates, cache state, batch 2 and both QSA KV
  layouts. The same serving binaries passed 480 real-weight MTP
  verify cases and 12,288 bitwise comparisons at four and eight
  rows. CPU regression passed 163 with five skips. All eight
  serving ranks passed Graph/eager logit and state equality and
  all 64 generated IDs match. Perfetto imported 122,880 / 92,160 /
  30,720 compute spans for stages 10 / 320 / 414, each across
  640 tracks. Both profiles recorded a non-reproducible native
  full-model shadow reference.
  The matched six-repeat benchmark measured 15.311→15.341 ms mean
  TPOT and 65.32→65.21 tok/s. A fresh start with the same candidate
  binaries measured 15.342 ms and 65.27 tok/s. The repeat ranges
  overlap, so the measured improvement is local to the handoff.
  All three starts saw eight idle cards and ran 378 measured Graph
  steps per rank with serving shadow passing. The servers exited
  and all eight cards returned to idle. Artifacts
  are in `monokernel_reports/qwen_attention_gate_overlap_20261207/`,
  `bench_results/qwen_attention_gate_overlap_after_20261207/`,
  `bench_results/qwen_attention_gate_overlap_recheck_20261207/` and
  `profiles/qwen_attention_gate_overlap_after_20261207/`.
- **Remaining short-decode handoffs after attention gate overlap (2026-12-07).**
  Raw rank-local CU timing from the latest TP8 bs1 512→64 Graph,
  MTP-off capture covers 1,152 GDN and 384 QSA windows.
  - Post stage 49 is 13.76 us p50 for both layer types. The median
    is two CUs with compute spans over 2 us, with median CU waits
    of 11.20 us. From stage 41 release to stage 44 release, p50
    is 51.20 us and p95 is 63.91/52.48 us in GDN/QSA order.
    Screen the verify path's per-tile router guard for decode,
    keeping conditional rerank, expert order and weights exact.
  - At QSA stage 420 the last index-score CU arrives 4.16 us p50
    and 8.16 us p95 after the last main attention-score CU. Main
    attention heads finish within 0.16 us of each other at p50.
    At the short-context threshold the index scores are diagnostic.
    Let the main attention scores release softmax independently
    after their score and selection data are ready. The stage 414
    release through stage 412 release is 56.80 us p50.
  - QSA stage 419 is 42.88 us p50 with 21.76 us median CU wait.
    The four second-pass blocks arrive 16.80 us after the last
    single-pass block at p50. A head's norm/RoPE can run after its
    own projection tiles publish, with both K and V ready for the
    KV writer. Measure from projection start through stage 414
    release, currently 53.60 us p50.
    On the restored router-guard build, 384 windows measure
    42.08 us from stage 404 to 419 release, 53.12 us through
    stage 414, and 22.08 us median per-CU wait at stage 419.
    The four two-pass blocks arrive 16.96 us after the last
    one-pass block at p50. The first 160 tiles cover QKV and
    index queries. The last eight cover only the index key.
    Screen publishing the first pass before scheduling Norm/RoPE
    and the main KV write alongside those eight tiles. The index
    ring writer and compression need the index-key tiles ready.
- **Parallel batch-1 Post router guard (2026-12-07).** The batch-1
  router fold records the midpoint masks used by verify. One wave
  per 16-expert tile can recompute the flagged logits while another
  wave calculates the ranked weights. A changed rounded logit
  triggers the existing exact rerank and barrier 62. The large-logit
  fallback and the guard diagnostic flags retain their existing
  behavior.
  In the interleaved real-weight Graph screen on layers 0/3/32,
  stage 41 release through stage 44 release fell from 44.48–44.64
  to 38.72–38.88 us at p50. The real TP8 batch-1 512→64 full-Graph
  MTP-off capture measured 51.20→44.16 us at p50 for both Post types.
  GDN p95 fell 63.91→48.87 us and QSA p95 fell 52.48→46.24 us.
  Stage 49 fell 13.76→6.88 us at p50, with median CU wait falling
  11.20→4.32 us and CUs above 2 us increasing from 2 to 19.
  Stage 40 grew 0.16 us. Whole marked Post p50 fell
  191.52→183.68 us after GDN and 192.88→183.84 us after QSA,
  across 1,152 and 384 rank-local windows.
  The median of rank mean serving Post durations fell
  177.11→170.58 us after GDN and 177.47→171.04 us after QSA.
  Perfetto imported 122,880 stage-49 compute spans on 640 tracks.
  All 64 generated IDs and eight ranks' router counters match.
  All eight graph/eager logit and state checks passed. Both CU
  captures recorded non-reproducible native full-model references.
  The eight-rank real-weight screen passed 22,016 eager/Graph cases
  and 352,112 bitwise comparisons across rows 1/2/4/8 on the tested
  library, including the next mailbox publisher, five batch-1
  corrections with rerank and 48 scaled-router fallback cases.
  Both binaries counted the same 1,460 batch-1 recomputes and five
  changed logits in the unscaled screen. The screened Post weights
  and the serving weights map to the same 47 shard files.
  Targeted CPU regression passed 163 with five skips. Shared-source
  rebuilds passed 160 GDN exact cases and 176 GDN, 224 QSA, 96 IO
  and 192 PLE reference checks.
  The initial matched six-repeat benchmark with seed 42, two warmups
  and eight idle cards measured 15.342→14.648 ms mean TPOT and
  65.27→68.27 tok/s. A fresh start on the frozen baseline binaries
  measured 15.070 ms and 66.36 tok/s. The candidate throughput is
  2.88% higher than the fresh baseline, with disjoint repeat ranges.
  All three runs counted 378 measured Graph replays per rank and
  passed serving shadow. The test processes exited and all eight
  cards returned to idle.
  Evidence is in `monokernel_reports/qwen_decode_router_guard_20261207/`,
  `bench_results/qwen_decode_router_guard_after_20261207/`,
  `bench_results/qwen_decode_router_guard_baseline_recheck_20261207/` and
  `profiles/qwen_decode_router_guard_after_20261207/`.
- **Batch-1 QSA index scores overlap softmax screened and reverted (2026-12-07).**
  The default QSA path again computes main and index scores before
  stage 420. The restored sources match the five libraries from the
  preceding router-guard serving benchmark. After the rollback, 163
  CPU checks and 160 real-weight QSA reference checks passed. The
  trial source and measurements are archived with the report below.
  The trial assigned the 80 blocks in the transposed-KV path to the three
  main attention heads. Stage 421 releases main scores and token
  selection. The fourth wave on each block computes the diagnostic
  index scores during stage 412, where the first three waves provide
  enough tasks for all existing column tiles. The grid joins at 412
  before output projection. Softmax uses the 64-token split, prefix
  maxima and BF16 probabilities.
  The interleaved Graph component screen compared this schedule with
  72 blocks for main scores and with diagnostics during output GEMV.
  The selected schedule reduced whole QSA p50 by 2.88–3.20 us at
  512 tokens, 7.92–8.96 us at 1,024, and 17.44–18.00 us at 2,051
  on the two rank/layer pairs. At 4,093 tokens the rebuilt tiled
  sparse path measured 0.88–2.16 us slower in the same screen.
  All three QSA entries retain 120 VGPRs, 25,400 LDS bytes and zero
  private bytes. The selected serving binary passed 1,208 exact
  eager/Graph cases and 14,496 bitwise tensor comparisons, including
  all eight TP shards, both KV layouts, both short-path thresholds,
  and four- and eight-row verify through 261,997 tokens. The 384
  independent QSA reference cases passed with worst output nrmse
  0.00399. CPU regression passed 163 with five skips.
  The real TP8 batch-1 512→64 full-Graph MTP-off trace has 384
  rank-local windows. Cache release through score release fell
  20.16→14.72 us at p50, with median CU wait 9.20→4.48 us.
  Through softmax release, p50/p95 fell 57.28/60.48→52.96/54.06 us.
  The softmax window itself grew 37.12→38.24 us and output GEMV
  remained at 12.96 us at p50. Whole marked QSA fell 187.04→183.68
  us and the median rank mean serving launch fell 184.32→179.25 us.
  Perfetto imported 30,720 compute spans for each of stages 421 and
  412 on 640 CU tracks.
  All eight ranks passed Graph/eager logit and state equality, and
  the 64 generated IDs and router counters match. Both captures have
  non-reproducible native full-model shadow references.
  The initial same-config six-repeat benchmark measured
  68.27→68.13 tok/s with overlapping repeat ranges. Both starts
  saw eight idle cards and passed serving shadow.
  A fresh two-length six-repeat A/B measured 67.81→66.57 tok/s
  at 512→64 and 65.12→65.02 tok/s at 1,984→64. Repeat medians
  were 67.88→67.47 and 65.14→66.03 tok/s, respectively. Repeat
  ranges overlap. The candidate's 63.12 and 60.24 tok/s repeats
  are included in the means. Each shape counted 378 measured
  Graph steps per rank, with serving shadow passing in both arms.
  The first matrix start stopped when cache flush reached a
  draining request. Both measured arms used a bounded server
  flush timeout before timing. Test services exited and all eight
  cards returned to idle. Evidence is in
  `monokernel_reports/qwen_qsa_index_overlap_20261207/`,
  `bench_results/qwen_qsa_index_overlap_after_20261207/`,
  `bench_results/qwen_qsa_index_overlap_near_limit_before_20261207/`,
  `bench_results/qwen_qsa_index_overlap_near_limit_after_20261207/` and
  `profiles/qwen_qsa_index_overlap_after_20261207/`.
- **Batch-1 QSA projection and per-head Norm/RoPE readiness (2026-12-07).**
  Eight blocks pair one query-gate tile with one index-key tile.
  Both K-half FP32 accumulators share input loads and fold to BF16
  in the original order. The Q heads, main K/V writer, and index
  query heads each wait for their own producer group. Tail blocks
  write disjoint index-ring slices. On every fourth token, the
  last tail block compresses the completed index ring. Stage 414
  joins the grid before the score phases.
  The component screen compared a separate tail pass, paired loads
  on four blocks, and paired loads on eight blocks with grid and
  per-head readiness. The separate tail pass reduced the full
  cache window at 512 tokens by 1.76 us, and pairing on eight
  blocks with the grid barrier reduced it by 10.32–10.88 us.
  The selected per-head variant reduced this window by
  16.00–16.64 us at 512 tokens and 17.60–18.16 us at 2,051.
  Both KV layouts passed byte comparisons of output and caches.
  The serving candidate passed 1,336 exact eager/Graph cases,
  16,032 bitwise tensor comparisons, and 448 QSA reference cases
  with worst output nrmse 0.00376. Targeted CPU checks passed
  163 with five skips. The tiled QSA entry uses 131 VGPRs,
  25,400 LDS bytes and zero private bytes.
  The 384 real TP8 batch-1 512→64 Graph MTP-off windows measured
  projection through cache update p50/p95 of 53.12/56.80→
  35.52/40.96 us. Norm/RoPE starts 3.52 us before the last index
  key tile arrives at p50. Whole marked QSA p50 fell
  187.04→170.40 us and the median of rank mean serving QSA
  durations fell 184.32→167.80 us. The score, softmax, and output
  p50 changes are within 0.48 us. The 64 profile output IDs
  and per-rank router counters match. Both captures report
  non-reproducible native full-model shadow references.
  The initial matched ten-repeat benchmark measured 67.14→67.58
  tok/s at 512→64 and 65.05→65.25 tok/s at 1,984→64. All eight
  Graph/eager state and logit checks passed, and the timed
  decode used 630 Graph steps per rank and shape on both arms.
  The reverse-order pair measured 67.11→67.73 and 61.64→63.61
  tok/s. Both repeat ranges overlap. All four starts saw eight
  idle cards and both pairs passed serving shadow. Perfetto
  imported 30,720 compute spans each for stages 419 and 414 on
  640 CU tracks. The first candidate slowed the four-row verify
  kernel by 1.46–2.22% in the single-device component screen.
  The next build confines the handoff to the transposed-KV
  batch-1 entry at compile time. The generic and verify entry
  instructions and descriptors match the baseline apart from
  PC-relative data addresses. Its verify timing differences
  were within 0.31% across four- and eight-row cases. At 512
  tokens, its transposed-KV decode projection-through-cache window
  fell 54.24→37.12 us and 54.48→36.96 us on the two shard/layer
  pairs. All 38 interleaved component cases matched QSA output
  and the five cache tensors bitwise. The CPU suite passed 163
  with five skips.
  The specialized build averaged 67.99 and 65.67 tok/s at the
  two lengths, respectively, with TPOT of 14.71 and 15.23 ms.
  Against the first baseline this is +1.26% and +0.95% in
  decode throughput. The repeat ranges overlap, and the
  second baseline varied more at 1,984 tokens. Every start saw
  eight idle cards. Serving shadow and eight-rank eager/Graph
  logit and state checks passed. The deployed QSA library passed
  1,336 real-weight eager/Graph cases and 16,032 bitwise tensor
  comparisons. All 448 independent QSA reference cases passed
  with worst output nrmse 0.00379.
  In the specialized build's 384 serving CU windows, stage 419
  records local readiness. The projection-through-cache window
  fell 53.12→34.56 us at p50 and 56.80→40.62 us at p95. The first
  Norm/RoPE block starts 3.36 us before the last index-key tile
  at p50. Whole marked QSA fell 187.04→171.04 us. The score and
  output windows fell 0.48 and 0.32 us, while softmax grew
  37.12→39.36 us. The median of per-rank mean QSA durations fell
  184.32→169.78 us, and the through-post span fell 355.34→341.07
  us. Both GDN and QSA post means stayed within 0.25 us. All 64
  output IDs and eight ranks' guard counters match. Perfetto imported
  30,720 compute spans per stage for 419 and 414 on 640 CU tracks.
  Both CU traces recorded a non-reproducible native shadow reference.
  The long-context component A/B at 8,192, 32,768, 108,043,
  204,800 and 261,945 tokens reduced median total QSA time by
  3.0–5.0% on both shard/layer pairs. All outputs and caches
  match bitwise. The specialized build is the default for
  transposed-KV batch-1 decode. The installed source hashes match
  the serving and correctness binary identified by SHA256
  `9506d2cf538bebada3290d344214cb79c0bf84670a6392514e795cdd1c8efe7f`.
  All test servers exited and eight cards returned to idle.
  Evidence is under `monokernel_reports/qwen_qsa_projection_rope_overlap_20261207/`,
  `bench_results/qwen_qsa_projection_rope_overlap_tiled_20261207/`
  and `profiles/qwen_qsa_projection_rope_overlap_tiled_20261207/`.
- **Batch-1 GDN core-to-output handoff screen (2026-12-07).**
  The preceding QSA build's real 512→64 TP8 Graph trace has 1,152
  GDN windows. Stage 320 has 31 CUs doing over 2 us of work at p50,
  a 12.00 us median CU wait, and 14.88 us through release. From
  stage 322 release through output release, p50 is 26.24 us.
  The component screen on layers 0/32/46 and TP shards 0/7
  measured 79.48→79.07 us by graph events for terminal barrier
  removal alone. Prefetching the first output-weight chunk
  measured 79.85→82.44 us, and prefetch plus terminal barrier
  removal measured 79.43→80.29 us. The next two variants
  let output blocks wait for the six core producers or let each
  output K half wait for its three heads. They measured
  78.59→75.59 and 79.65→75.74 us, respectively. Their marked
  recurrence-through-output windows measured 25.60→23.28 and
  25.60→23.20 us. Each candidate passed 120 eager/Graph cases
  and 1,200 bitwise tensor comparisons, including invalid state
  slots and multi-row verify. The six-producer variant needs one
  counter and has comparable timing to the per-half variant.
  Its verify and generic entries match the baseline instructions
  except PC-relative globals. The tested decode entry uses
  120 VGPRs with zero private bytes. The first CPU pass had 163
  passes and five skips. The fresh baseline bench averaged 64.63
  and 63.91 tok/s at 512→64 and 1,984→64, with more repeat
  variation than the preceding QSA build's recorded bench.
  The candidate averaged 66.90 and 63.09 tok/s at these lengths.
  Both arms captured all 630 measured steps per rank and length
  and passed serving shadow and eight-rank eager/Graph equality.
  Both recorded 0% compute and 5% VRAM before starting. The loaded
  GDN library passed 640 TP8 eager/Graph cases, 6,400 bitwise
  tensor comparisons, and 704 independent GDN reference cases
  with worst output nrmse 0.00360. The simpler version of the
  six-producer source builds the byte-identical library
  `822930b2c6fa3dd1e6e5474eaffcff5099d631e9ef5970ad83fafe099b5a3241`.
  Targeted CPU checks for that source passed 163 with five skips.
  The real serving CU capture's 1,152 GDN windows measured
  recurrence through output at 26.24→23.20 us p50 and
  27.04→24.32 us p95. Stage 320's median CU wait fell
  12.00→9.44 us and stage 318's fell 4.56→1.44 us.
  The median of rank mean GDN kernel durations fell
  96.35→93.73 us. GDN through Post fell 267.02→265.98 us
  as GDN Post grew 170.67→172.25 us. QSA changed
  169.78→169.86 us and its Post grew 171.28→172.46 us.
  In both Post layer types, publish through attention reduce
  and inject grew 33.92→34.56 us at p50. The peer exchange
  measured 8.48 us in both captures.
  Perfetto imported 92,160 spans each for stages 320 and 318
  on 640 CU tracks. All 64 generated IDs and per-rank guard
  counters match. Both CU captures recorded non-reproducible
  native shadow references.
  Reversing launch order measured 66.32→65.29 tok/s at 512→64
  and 64.22→64.66 tok/s at 1,984→64. Both arms passed shadow
  and counted all 630 measured Graph steps per rank and length.
  Repeat ranges overlap in both pairs, with the direction of
  each throughput difference reversing. The six-producer build
  remains an experiment and the default path uses the baseline.
  All test servers exited with 0% compute on all eight cards.
  Evidence is under `monokernel_reports/qwen_gdn_output_handoff_20261207/`,
  the four `bench_results/qwen_gdn_output_handoff_*_20261207/`
  directories and `profiles/qwen_gdn_output_handoff_after_20261207/`.
- **Batch-1 GDN recurrence CU distribution (2026-12-07).**
  The baseline assigns four 32-value slices to each of six
  heads, using 24 recurrence blocks and four separate Post
  gate blocks. The decode-only variants assign eight 16-value
  slices or twelve 10/11-value slices per head. State rows
  retain the same half-wave FP32 chain and BF16 conversion.
  The last slice of each head runs the existing norm and gate.
  The subproblem boundaries cover all 128 values with no overlap.
  The interleaved component screen on layers 0/32/46 and ranks
  0/7 measured 79.43→77.33 us for 48 recurrence blocks and
  79.71→77.64 us for 72. Staging both rows per half-wave at
  48 blocks measured 79.59→77.09 us. Pairing the 48/72 block
  schedules with six-head output readiness and kernel-completion
  ordering measured 79.53→74.83 and 79.49→74.45 us,
  respectively. The latter's recurrence-through-output median
  fell 25.60→21.12 us, with 28→72 CU compute spans over 2 us.
  All five candidates passed 120 exact eager/Graph cases and
  1,200 tensor comparisons each. The 72-block combination was
  selected for the serving A/B. Its final binary's batch-1
  instructions equal the screened entry. The four-row verify
  entry changes only PC-relative addresses. The generic entry
  swaps two scalar operations and uses one alternate temporary
  register for the same slice offset. The decode entry uses
  120 VGPRs, 25,768 LDS bytes, and zero private bytes.
  The actual 72-block serving library passed 640 eager/Graph
  cases and 6,400 bitwise comparisons on all eight weight
  shards, plus 704 reference cases (worst output nrmse 0.00360).
  Targeted CPU checks passed 163 with five skips.
  Across 1,152 serving windows, the count of CU compute spans
  over 2 us at stage 320 rose 31→76 at p50. Median CU wait
  fell 12.00→2.24 us and stage 320 through last release fell
  14.88→11.68 us. Recurrence through output fell 26.24→21.44
  us at p50 and 27.04→22.08 us at p95. The median of rank mean
  GDN kernel durations fell 96.35→91.08 us and GDN through Post
  fell 267.02→262.14 us. Post publish through attention reduce
  and inject grew 33.92→34.08 us on both GDN and QSA layers.
  Perfetto imported 92,160 compute spans at each of stages
  320 and 318 on 640 CU tracks. All 64 generated IDs, per-rank router
  guard counters and eager/Graph state and logits matched.
  Both profiling captures recorded non-reproducible native
  shadow references. The first matched ten-repeat TP8 Graph
  MTP-off benchmark measured 64.47→67.71 tok/s at 512→64 and
  64.67→65.34 tok/s at 1,984→64. Every decode step was on Graph,
  and both benchmark arms passed serving shadow.
  The reverse-order A/B measured 67.47→68.63 and 65.77→65.99
  tok/s, with TPOT of 14.83→14.57 and 15.20→15.16 ms. Repeat
  ranges overlap. All four arms passed shadow and counted
  630 measured Graph steps per rank and shape. The reverse pair
  started at 0% VRAM and 0% compute on all cards. The selected
  version is the batch-1 default. Its installed source hashes
  match the tested library with SHA256
  `e03926c74f242334ae4f744d4cc97d2c3dc6e051b67fb8f32bd6ebfc5aba975b`.
  All test services exited. Evidence is under
  `monokernel_reports/qwen_gdn_recurrence_cus_20261207/`, the four
  `bench_results/qwen_gdn_recurrence_cus_*_20261207/` directories
  and `profiles/qwen_gdn_recurrence_cus_after_20261207/`.
- **GDN stage 300 CU placement audit (2026-12-07).**
  Batch-1 normalization uses logical blocks 0–3 for the four
  branches. In the 1,152 rank-local GDN windows of the current
  serving capture, each rank sees eight distinct physical CU
  assignments for those four blocks. The time from kernel entry
  to the last normalization mark is 8.00/8.48/8.64 us at
  p50/p95/p99. The first-to-last branch readiness spread is
  0.16/0.32 us at p50/p95. At layer 32, the last mark is
  7.84/8.16 us at p50/p95. Kernel entry through stage 301
  release is 28.16/28.96/29.28 us at p50/p95/p99.
  The earlier 17:32:22 capture's 576 windows measure
  8.00/8.48 us through normalization and 28.16/28.80 us
  through down projection at p50/p95. Stage 300 records branch
  publication without a grid barrier. Other blocks can load
  down weights and consume the corresponding branch epoch.
  Its legacy trace spans on the other 76 blocks cover entry to
  local timing marks. The active service reports the same GDN
  binary on all eight ranks as the latest saved capture.
  The logical-branch Perfetto export retains physical CU IDs
  as slice arguments. Import verified 4,608 branch spans on
  32 tracks and 1,152 norm-through-down windows on eight tracks.
  Audit and trace are in `monokernel_reports/qwen_gdn_normalize_stability_20261207/`.
- **Batch-1 GDN distributed normalization scaling (2026-12-07).**
  Four blocks calculate the existing ordered FP32 RMS inverses.
  Each of the 40 down-projection K chunks gets two blocks. Both
  scale 256 values to BF16 into LDS and consume them for disjoint
  output tile bands. One copy also goes to the original global
  normalized buffer for mix-up and downstream gates. All 80
  blocks execute the scaling. The original branch epochs publish
  the inverses, and the existing down barrier orders all stores.
  The original FP32 MMAC order, split fold and BF16 expression
  remain exact. Only single-row GDN decode uses this schedule.
  In the interleaved graph screen on layers 0/32/46 and shards
  0/7, normalization through down release measured 25.92→21.44 us
  and whole GDN by events 74.49→71.43 us. The extra weight
  prefetch variant measured 25.92→23.84 us and 74.50→74.22 us.
  Both passed 120 cases and 1,680 tensor bit comparisons each,
  including the normalized values, low-rank result, gates, and
  mixed output. The selected source builds the same binary as
  the screened schedule. The generic and four-row verify entries
  retain their baseline instructions except PC-relative addresses.
  The decode entry uses 123 VGPRs, 21,808 LDS bytes, and zero
  private bytes. The actual serving library passed 640
  eager/Graph cases and 8,960 bitwise comparisons on all eight
  shards plus 704 reference cases (worst output nrmse 0.00360).
  Targeted CPU regression passed 163 with five skips. The matched
  ten-repeat TP8 Graph MTP-off bench measured 68.57→69.70
  tok/s at 512→64 and 66.61→67.02 tok/s at 1,984→64. TPOT
  measured 14.59→14.35 and 15.01→14.92 ms, respectively.
  Repeat ranges overlap. Both arms started at 0% memory and
  compute on all cards, counted 630 measured Graph steps per
  rank and case, and passed all-rank eager/Graph validation
  and serving shadow. Across 1,152 serving CU windows, entry
  through stage 300 measured 8.00→5.92 us p50 and 8.48→6.24
  us p95. Entry through down release measured 28.16→24.00 us
  p50 and 28.96→25.12 us p95. Mix through stage 303 measured
  49.76→45.12 us p50. Projection through convolution grew
  24.64→25.12 us, and recurrence through output measured
  21.44→20.96 us. The median of rank mean GDN kernel durations
  fell 91.08→87.83 us and through Post fell 262.14→258.92 us.
  The QSA kernel and both Post kernel durations changed by at
  most 0.04 us. All 64 captured output IDs and all eight router
  guard counters match. Both captures record non-reproducible
  native shadow references. Perfetto imports 92,160 spans for
  each of stages 300 and 301 over 640 physical rank/CU pairs.
  Some stage-301 spans use overflow display tracks. The selected
  batch-1 implementation
  is installed in the working tree with the exact source hashes
  for GDN SHA256
  `5940dc6f18b4e43ce6283937aa0d118f7cd15b6a5892e4d4946d60d162ca9d83`.
  Evidence is in `monokernel_reports/qwen_gdn_norm_tiles_20261207/`,
  the matching before/after benchmark directories, and
  `profiles/qwen_gdn_norm_tiles_after_20261207/`.
- **Batch-1 QSA index-key projection tail (2026-12-07).**
  The 21:54:37 serving capture has 192 stage-419 windows. The
  last tile fold is on blocks 8–15 in every window and on block 8
  in 166. These blocks project the eight extra index-key tiles
  with their assigned gates. Their median last-arrival gap to the
  other blocks is 6.40 us, with 27.52 vs 20.96 us median longest
  compute spans. The preceding four-step serving capture measures
  34.56/40.64 us at p50/p95 from stage 404 through cache write.
  Its fourth step invokes compression and measures 40.32 us
  at p50. Splitting the additional projection into eight-row
  slices or tuning prefetch depth and chunk length does not
  remove the last-fold tail.
  The selected candidate puts the index key into the ordinary
  tile slot on blocks 8–15 and distributes the displaced gate
  outputs as eight-row slices to blocks 24–31 and 40–47. The
  compression step preloads the three older ring rows, folds
  the fourth in the original order and publishes each BF16 mean
  before compression. It keeps the two FP32 K-half accumulators,
  BF16 fold and index normalization order. Norm/RoPE readiness
  still uses the existing per-head counters. The generic and
  verify GPU instructions differ only in PC-relative addresses.
  The selected entry uses 132 VGPRs, 25,400 LDS bytes and zero
  private bytes.
  On the two real-weight shard/layer pairs, blocks 8–15 finish
  5.92–6.56 us earlier in the final component sweep. The overall
  last fold moves to gate producers and is 0.16–0.64 us later.
  The cache window is 5.76–6.40 us shorter on compression
  lengths from 512 to 8,192, and 0.32–0.64 us shorter on other
  tested lengths. The screen passed bitwise output and five-cache
  comparisons. The matched baseline averages 69.59 and 66.66
  tok/s for 512→64 and 1,984→64. The candidate averages 69.42
  and 66.67 tok/s. TPOT measures 14.37→14.41 and 15.01→15.00 ms.
  The captured starts saw idle cards, repeat ranges overlap,
  each length counts all 630 measured Graph steps per rank,
  and serving shadow passes. The selected serving binary passes
  1,336 eager/Graph cases, 16,032 bitwise tensor comparisons and
  448 QSA reference checks with worst output nrmse 0.00392.
  Long-context QSA component time improves 0.7–4.4% from 8,192
  to 261,945 tokens. Four-/eight-row verify timings differ by
  at most 0.19%. CPU checks passed 163 with five skips.
  In 384 real serving windows, the index-key owners' median
  longest compute span fell 27.36→20.96 us. The longest fold
  now falls on gate blocks and the median longest gate-region
  span is 27.52 us. From stage 404 release through cache write,
  p50/p95 fell 34.56/40.64→33.92/34.72 us. On compression step
  four the same span fell 40.32/40.96→33.92/34.44 us. The
  median of rank mean QSA kernel durations fell 169.82→163.21 us
  and QSA through Post fell 340.91→334.34 us. Other kernel
  durations changed by at most 0.03 us. The 64 generated IDs
  and per-rank guard counters match. Both serving traces have
  non-reproducible native shadow references. The last fold is
  on block 47 in 336 of 384 windows. Perfetto imported 30,720
  spans each for stages 419 and 414 on 640 physical rank/CU
  pairs. The reverse pair measures 68.91→69.71 tok/s at
  512→64 and 67.35→66.67 tok/s at 1,984→64, with overlapping
  repeat ranges. All four benchmark arms pass serving shadow
  and count 630 Graph steps per rank and length. The candidate
  cache contains two QSA code objects after shadow runs. The
  audit resolves the loaded source and binary hashes against
  all rank records, with the same candidate loaded in both
  arms that request it. The tested change improves the local
  projection/cache tail, and model throughput varies by run
  and workload. The working-tree default uses the previous QSA
  source. Test services have exited. Evidence is in
  `monokernel_reports/qwen_qsa_projection_tail_20261207/`,
  the four `bench_results/qwen_qsa_projection_tail_*_20261207/`
  directories and `profiles/qwen_qsa_projection_tail_after_20261207/`.
- **Batch-1 router K2 grouped fold handoff (2026-12-07).** The
  21:54:37 Qwen capture has 192 QSA and 576 GDN stage-39 windows.
  Blocks 0–63 each run one half-K router tile. Block 75 computes
  the shared-expert gate and blocks 76–79 compute the input gates.
  Blocks 64–74 have no dot work and record 2.08 us median compute
  and 11.52 us median wait on QSA. Router workers record 9.76 us
  median compute. All stage-39 last arrivals come from router
  producers. The first group of eight halves finishes just 0.16 us
  ahead of the last group at the median.
  The batch-1 Post kernel now uses blocks 64–71 to fold and sort
  64 experts per group. Each consumer waits for its eight
  half-K producers. A counter per group uses the same partials
  allocation, initialized before the final mix barrier. The
  stage-40 grid barrier orders the group outputs and the
  independent shared and input gates. Half-K accumulation, the
  BF16 fold, tie rules and guarded ranking keep their existing
  order. Multi-row decode and verify use the existing schedule.
  A second candidate ran the shared expert's 40 gate/up tasks
  on the idle blocks and passed the same bitwise screen. In
  layer 3 its mix-to-fold span was 17.60→18.88 us and Post
  measured 155.36→155.52 us. It remains in the report directory.
  The selected candidate's layer-3 component spans were
  17.60→15.84 us and 155.36→154.08 us, respectively.
  The matched four-step serving capture has 384 QSA and 1,152
  GDN windows. Mix release through fold release fell 21.60→18.88
  us at p50 for both types, and through the guarded router
  result fell 34.08→31.36 us. QSA stage 41 measured 6.88→7.04 us
  and stage 49 measured 6.88→6.72 us. QSA per-router-CU compute
  rose from 9.76 to 10.40 us, while its wait until proceeding
  fell from 3.68 to 1.60 us. The median fold CU started 3.52 us
  after the final router dot in the baseline and 0.08 us after
  it in the candidate. A median of two fold CUs per window
  started before the last dot. The QSA and GDN median of rank
  mean Post kernel times fell 171.12→168.43 and 171.09→168.36 us.
  Perfetto imported 122,880 spans each for stages 39 and 40 on
  640 physical rank/CU pairs.
  With TP8, batch 1, Graph, MTP off, seed 42, two warmups and
  ten repeats, mean TPOT at 512→64 fell 14.75→14.40 ms and
  throughput rose 67.83→69.47 tok/s. At 1,984→64 the results
  were 15.11→14.93 ms and 66.21→66.99 tok/s. Repeat ranges
  overlap on both workloads. Each arm starts on eight idle
  cards, has a balanced ending VRAM sample, and counts exactly
  630 measured Graph steps per rank per workload. Serving
  shadow passes for both benchmarks and the candidate trace.
  The preceding trace has a non-reproducible native reference.
  All 64 profiled output IDs and the eight ranks' guard counters
  match. All eight ranks pass serving Graph/eager logits and
  state equality. The deployed Post binary passes 22,016 TP8
  component cases and 352,112 bitwise tensor comparisons across
  layers 0/3/32, rows 1/2/4/8, eager and Graph, including guarded
  corrections and extreme logits. CPU checks passed 163 with
  five skips. The rebuilt GDN library passes 160 bitwise cases
  and 176 reference checks, and QSA passes 224 reference checks.
  All eight ranks also pass 96 I/O and 192 PLE reference checks
  in aggregate. In a separate interleaved TP8 Graph component
  run, the timing from Post entry to its last stage mark
  changes by +0.56 to +1.28 us for two rows, -2.40 to -1.04 us
  for four rows and +1.12 to +6.88 us for eight rows across the
  three layers. Layer 32 at eight rows measures
  469.92→476.80 us. Full-model MTP throughput was not measured
  in this change.
  The selected implementation is the working-tree default,
  with kernel.cpp SHA256
  `808fe2133b07dd30c27bbb1b3cb0e55e539a444c17343036055c5ffdeb408da5`.
  Evidence is under `monokernel_reports/qwen_router_group_handoff_20261207/`,
  `bench_results/qwen_router_group_handoff_{before,after}_20261207/`,
  and `profiles/qwen_router_group_handoff_after_20261207/`.
- **Batch-1 GDN QKVZ/convolution CU distribution (2026-12-08).**
  The preceding router-handoff profile has 1,152 stage-322
  windows. The 24 single-tile blocks have 13.12 us median compute
  and 12.00 us median wait. Two-tile blocks take about 19.2 us.
  The four BA blocks take 21.76 us at p50 and finish last in
  1,011 windows. The work distribution follows QKVZ and BA
  tile ownership across physical CUs.
  The candidate pairs each key head with its three value heads
  in one 40-CU group. Each group orders its local projection,
  convolution histories, and the two BA tiles before its own
  recurrence starts. The counters follow the inverse-normalization
  scratch and are published by the existing mix barrier.
  Each BA block assigns one full-K output to each of three
  waves with three load groups in flight. The original FP32
  MMAC chains, QKVZ four-quarter fold, BF16 rounding, and
  convolution/recurrence arithmetic retain their order.
  The initial grouped candidates reused the mix's inverse
  scratch for the counters and timed out. Moving the counters
  beyond its four floats repaired the eager/Graph tests.
  Other screens covered deeper BA, packed LDS BA, two depths
  for QKVZ tile pairs, one post-projection counter, and early
  state loads on 20 single-tile CUs. Packed BA shortened the
  BA tail but raised the complete Graph component time. Early
  state loads also raised the complete Graph component time.
  The selected grouped schedule with three BA waves measured
  25.28→22.40 us from mix release through stage 322 and
  70.95→68.71 us for whole GDN in interleaved Graph trials.
  It compiles to 136 VGPRs, 21,808 LDS bytes and zero private
  bytes. The generic and four-row verify instructions match
  apart from PC-relative addresses.
  The real four-step 512→64 TP8 serving capture measures
  25.12→22.72 us through stage 322 at p50 and 26.56→24.32 us
  at p95. At the median, fastest-to-slowest CU arrival spread
  fell 8.96→6.08 us and CU wait fell 6.08→3.84 us. Single-tile
  median wait fell 12.00→8.96 us. BA compute fell 21.76→16.24 us
  and BA finishes last in zero candidate windows. The group
  release gap is 0.80 us at p50 and 1.44 us at p95. A median
  of 27 recurrence workers start at least 0.8 us before the
  last projection release. Mix through recurrence/gate release
  fell 36.64→33.76 us at p50. The median of rank mean GDN
  kernel durations fell 87.79→85.12 us and GDN through Post
  fell 256.17→252.92 us. QSA kernel changed 169.38→169.42 us.
  Perfetto imported 92,160 compute spans for each of stages
  322 and 320 across 640 physical rank/CU pairs.
  All 64 serving output IDs, eight guard counters, and
  Graph/eager logits and state match. The candidate CU trace
  has a non-reproducible native reference. The serving GDN
  binary passes 640 eager/Graph cases and 8,960 bitwise tensor
  comparisons for TP8, layers 0/1/32/46, rows 1/2/4/8, and
  invalid state indices. It passes all 704 reference checks
  with worst output nrmse 0.00360. Targeted CPU checks pass 163
  with five skips.
  Matched batch-1 TP8 decode uses Graph, MTP off, seed 42, two
  warmups and ten repeats per shape and arm. The first pair
  measured 64.72→70.04 tok/s at 512→64 and 67.00→66.70 at
  1,984→64. The baseline's preceding run with identical library
  hashes measured 69.47 at 512→64. The 1,984-token candidate
  arm retains a 59.41 tok/s repeat with a 16.91 ms median SSE
  gap. The reverse-order pair measured 69.62→69.51 and
  67.30→67.27 tok/s, with TPOT of 14.37→14.39 and 14.86→14.87
  ms. Repeat ranges overlap. All four arms saw eight idle
  cards before launching, passed serving shadow, and counted
  630 timed Graph steps per rank and shape. The reverse pair
  supports similar end-to-end throughput with a shorter GDN
  stage and kernel. The selected implementation is the
  working-tree batch-1 default. The deployed GDN library is
  SHA256 `5b3e1b377bc7dcf1a5edd63fa7ce9649812db442a00aff7dff5b3ace2e7a968d`.
  Evidence is under
  `monokernel_reports/qwen_gdn_projection_balance_20261207/`,
  the four `bench_results/qwen_gdn_projection_balance_*_20261207/`
  directories, and `profiles/qwen_gdn_projection_balance_after_20261207/`.
- **Batch-1 GDN router dot-to-fold gap audit (2026-12-08).**
  The 08:36:04 capture loads the active router-handoff binary and
  contains 576 GDN and 192 QSA windows. The median of the eight
  rank-local group gaps from last producer publication to fold
  start is 0.16 us at p50 and 0.32 us at p95 on GDN. Fold starts
  before the last router dot in a median of two groups per window.
  The dot producers themselves wait for other work at stage 40.
  From their dot completion to the start of stage 41, their
  median span is 8.48 us, including 5.12 us of stage-40 wait.
  The earliest fold start is 0.16 us before the last router
  dot at p50. These are different CU assignments. The same
  group gap and dot-to-ranking medians appear in the preceding
  four-step capture, with 1,152 GDN and 384 QSA windows.
  The TP8 real-weight Graph screen covered eight candidates on
  layers 0/3/32. Using the last producer wave for fold, including
  the inline and explicit acquire variants, grew the
  mix-to-stage-40 span from 18.24 us to 19.68–20.64 us. Co-locating
  both K halves and folding the logits from LDS on 32 CUs
  measured 20.64 us, with a longer dot phase. Starting all 40
  or only 12 shared-expert gate/up tiles on dot CUs during
  fold also measured 20.48 us through stage 40.
  Replacing the per-group RMW with per-producer release flags
  shortened mix through stage 40 by 0.32 us across three
  interleaved runs and increased the group handoff gap.
  The full Post plus peer-probe Graph median varied by
  0.07–0.32 us in its paired runs. The version that lets rank
  waves wait only for the eight fold lists measured
  18.24→17.92 us through stage 40 and 29.76→29.44 us through
  the guard window. Its full marked Post and Graph event
  medians match its baseline at 172.00 and 169.56 us.
  The four component screens pass 3,600 tensor bit comparisons
  in aggregate. All 26 CPU timing tests pass. The default
  retains the existing group handoff. These component screens
  support the scheduling decision without an end-to-end
  candidate benchmark. All GPUs returned to idle. Raw group
  and component timing data are in
  `monokernel_reports/qwen_gdn_router_gap_20261208/`.
- **Batch-1 Post normalization CU distribution (2026-12-08).**
  The 08:36:04 trace has two stages named `gdn: mix.normalize`.
  In the 576 GDN attention windows, stage 300 has 80 CUs with
  more than 4 us of work and a 0.48 us p50 arrival spread. GDN
  Post stage 30 in the same capture has median work of 8.08 us
  on the four RMS producers and 2.24 us on the other 76 CUs.
  The p50 arrival spread is 6.40 us. The layer-32 arrival spread
  is 6.48 us across 16 windows. These measurements distinguish
  the two locations of the same display label.
  The batch-1 Post entry now reuses the tiled mix implementation
  from GDN. Four blocks publish the exact RMS inverses. All 80
  blocks scale their assigned 256-channel chunks to BF16 in LDS
  and consume these values for split-K down projection. Each chunk
  is also written once to the existing global normalized buffer.
  The inverse scratch occupies four words before the Post
  router readiness counters. Inverse, BF16 scale, and ordered
  MMAC and fold arithmetic match the original. The new batch-1
  entry selects this schedule at compile time. The generic
  decode and verify keep their mix algorithms. Profiler
  alignment recognizes the multi-row decode symbol.
  In the interleaved real-weight component screen on layers
  0/3/32, earliest-to-latest normalization spread measured
  6.24→0.48 us and normalization through down measured
  26.08→21.44 us. The Post-plus-peer-probe Graph event median
  measured 169.17→161.31 us for the selected entry and
  162.21 us for the variant with a runtime mix branch.
  The selected entry uses 222 VGPRs and zero reported VGPR
  spills with 424 private bytes.
  The matched four-step serving trace has 1,152 GDN Post
  windows and 384 QSA Post windows. GDN Post stage 30 has
  32→80 CUs with more than 4 us of work at p50. Arrival spread
  falls 6.40→1.28 us at p50 and 7.04→1.76 us at p95. The full
  normalization window falls 8.64→6.56 us at p50 and through
  down release 28.32→24.16 us. The latter's p95 is
  29.28→24.96 us. GDN Post mix through stage 33 falls
  49.76→44.96 us. QSA Post stage 30 and its down window show
  the same p50 reductions. At layer 32, GDN Post arrival
  spread falls 6.56→1.28 us and the through-down interval
  falls 28.64→24.40 us. The following router window to stage
  40 takes 18.88→18.56 us for both layer types.
  GDN attention stage 300 remains at 80 CUs over 4 us.
  Its p50 normalization measures 6.08→5.92 us and the
  attention kernel measures 85.12→85.31 us. The median of
  per-rank mean Post kernel durations falls 167.80→163.60 us
  for GDN and 167.87→163.65 us for QSA. GDN through Post
  measures 252.92→248.91 us. Perfetto imports 122,880
  compute spans each at stages 30 and 31, and 92,160 at stage
  300, across 640 rank/CU pairs. Stage 31 uses some overflow
  display tracks. The statistics use rank-local CU records.
  All 64 output IDs, eight ranks' guard counters, and
  Graph/eager logits and state match. Both profiles have a
  non-reproducible native shadow reference. The produced Post
  library passes 22,016 eager/Graph cases and 352,112 tensor
  bit comparisons across rows 1/2/4/8, guarded corrections and
  extreme logits. Independent checks pass for GDN (160 exact
  cases and 176 reference cases) and QSA (224 reference
  cases). The targeted CPU suite passes 164 with five skips.
  In the interleaved multi-row Post component check, the
  last-stage median changes by -1.52 to -0.32 us for two rows,
  -1.92 to +4.48 us for four rows, and -0.48 to +2.96 us for
  eight rows across layers 0/3/32. Full-model throughput is
  measured with MTP off.
  The first matched batch-1 TP8 full-Graph bench uses seed 42,
  two warmups and ten repeats. Average TPOT at 512→64 is
  14.85→14.00 ms and decode is 67.47→71.44 tok/s. At
  1,984→64, TPOT is 15.10→14.56 ms and decode is
  66.28→68.69 tok/s. Both starts see eight idle cards, count
  630 measured Graph steps per rank and length, and pass
  serving shadow. The reverse-order pair measures
  68.71→71.74 tok/s at 512→64 and 66.89→67.73 tok/s at
  1,984→64, with TPOT of 14.56→13.94 and 14.95→14.77 ms.
  In the reverse pair, repeat ranges are disjoint at 512 tokens
  and overlap at 1,984 tokens. Both arms pass the same Graph
  counts and serving shadow. I/O and PLE pass 96 and 192
  reference cases across eight ranks. Installed
  CPU checks pass 164 with five skips. The selected entry is
  the working-tree batch-1 default and uses the tested
  core library SHA256
  `b1de8ed9bc6081d4f409c7201b03fc55a29968a2bccb68fd6ae31124b5587fd4`.
  Evidence is in `monokernel_reports/qwen_gdn_mix_balance_20261208/`,
  the four `bench_results/qwen_gdn_mix_balance_*_20261208/`
  directories, and `profiles/qwen_gdn_mix_balance_after_20261208/`.
- **Batch-1 router K2 idle-CU screen (2026-12-08).** The
  11:08:29 capture uses the active normalization and router
  source hashes. Its 576 GDN Post and 192 QSA Post windows
  have a median 69 compute spans over 4 us in stage 39. Blocks
  0–63 each project one K half; block 75 produces the shared
  expert gate and 76–79 do the injection dots. Blocks 64–71
  perform their group fold after the K2 producers publish,
  and blocks 72–74 have no router task. The two idle cohorts
  report a median 1.92 us of marked stage-39 work. The eight
  fold owners also record 8.48 us median local wait. Through
  stage 40 is 18.56 us from mix release for both layer types.
  Interleaved TP8 Graph component runs used real weights on
  layers 0/3/32. Three column-split candidates split 3, 8,
  or 11 of the original K halves across extra CUs by output
  columns 0–7 and 8–15. The layout keeps the original FP32
  K chain and produces each of the 1,024 partials once. Group
  counters cover the new producers. CUs over 4 us increase
  from 69 to 72, 77 and 80. Mix through fold measures
  17.92 us in the baseline, 19.20 us with 3 extra producers,
  21.44 us with 8 and 21.12 us with 11. The 80-CU
  candidate measures 161.67→162.77 us for the Post Graph
  component plus its peer probe. Both a deeper weight
  pipeline and a uniform predicated dot measure 21.44 us
  through fold while keeping all 80 active.
  Using the 11 blocks for the first 12 shared-expert gate/up
  partials measures 17.92→17.76 us through fold and
  161.96→162.91 us by Graph events. Using a fixed single-row
  dispatch retains 69 work spans and measures 17.92→16.96 us
  through fold and 161.96→159.87 us by Graph events.
  The two screens pass 2,520 tensor bit comparisons in
  aggregate. The CPU suite passes 199 with five skips when
  the ROCm devices are visible.
  The overlap rerun on available cards measured the fixed
  router dispatch with 8 and 12 early shared partials. Both
  reach stage 40 in 16.80 us against 17.92 us for the current
  baseline and 16.96 us for fixed dispatch alone. Their Graph
  Post-plus-peer-probe medians are 160.09 and 159.81 us,
  versus 161.64 us on the current baseline and 159.32 us on
  fixed dispatch alone. The 12-partial arm uses all 80 CUs
  above 4 us. The overlap run passes 1,080 bit comparisons.
  These remain component candidates. Raw CU data, interleaved
  measurements and candidates are in
  `monokernel_reports/qwen_router_k2_idle_20261208/`.
- **Router dots, combine and release timeline (2026-12-08).**
  The 11:08:29 trace's 576 GDN Post windows measure a median
  9.60 us from stage-33 release to first K2 completion and
  9.92 us to the last. The first of the eight actual fold
  owners starts at 10.08 us. The p50 from final K2 completion
  to first fold is 0.16 us. An individual group's last dot
  to its fold start is 0.32 us at p50 and 0.48 us at p95.
  The p50 of each window's median ready-tile to ready-group
  gap is 0 us. The p50/p95 of its longest such gap is
  0.32/0.80 us. Fold owners work for 4.40 us at p50 and
  the last owner finishes 14.56 us from stage 33. Stage 40
  releases at 18.56 us at p50. The paired last-fold-to-release
  gap is 3.84 us at p50. Stage-40 display spans on other
  CUs begin at their local stage-39 mark. The earliest such
  mark through stage-40 release spans 15.52 us at p50.
  With the earlier pre-Post-normalization capture as the
  comparison, the median times from Post entry are
  94.24→88.32 us to the last K2 dot, 94.08→88.32 us to
  first fold, and 98.88→92.96 us through last fold compute.
  The distributions use rank-local times.
  Three real-weight TP8 component candidates keep the 64
  K2 producers. The fixed intra-quad exchange of score keys
  reduces the fold-owner work from 4.40 to 4.14 us at p50.
  Adding fixed XOR swizzles for the remaining exchanges
  within a half wave measures 3.98 us. The independent
  four-tile variant folds BF16 logits and sorts each 16-key
  list as its two K halves publish, then merges the lists
  inside the group. It measures 3.58 us. Its stage-39
  timestamp is the tile readiness of wave 0 on that block.
  Full mix-to-stage-40 p50 is 17.92 us on the baseline and
  17.60, 17.44, and 17.28 us for the three candidates.
  The interleaved Post-plus-peer-probe Graph medians are
  161.89, 161.15, 160.60 and 160.95 us. The 1,080 TP8
  tensor bit comparisons pass across layers 0/3/32. CPU
  simulation of the exchange networks matches unsigned
  descending order in 8,256 key rows.
  The batch-1 path now maps 64 fixed router
  dot tasks and 12 independent shared-expert gate/up
  tasks onto the 80-CU grid. Eight fold owners release
  their candidate lists through a device-scope counter.
  The rank wave acquires those publications and stage 41
  retains the grid barrier before the guard. The staged
  compute and the ranking keep their original arithmetic.
  In the interleaved TP8 component test (layers 0/3/32),
  the first fold moved from 0.16 us after the last dot to
  0.16 us before it. The last-fold-to-stage-40 gap fell
  3.20→2.08 us, stage 33 to stage 40 fell 17.92→15.84 us,
  and stage 33 to the end of the guard fell 29.60→27.36 us.
  The whole Post-plus-peer-probe graph event median fell
  161.56→158.39 us. CUs with stage-39 spans over 4 us
  increased from 69 to 80. The three combined candidates
  pass 1,080 TP8 bitwise tensor comparisons. The cleaned
  candidate code object is byte-identical to the tested
  build and the CPU unit run passes 199 tests with five
  skips. In matched 512→64 serving CU captures (four decode
  steps), GDN's first fold after stage 33 moves 10.08→8.80 us,
  the last fold completion 14.56→13.76 us, the subsequent
  release wait 3.84→2.56 us, and stage 40 releases at
  18.56→16.32 us (1,152 windows). QSA measures 10.08→8.96,
  14.56→13.76, 4.00→2.56 and 18.56→16.48 us respectively
  (384 windows). Over-4-us stage-39 spans increase from 69
  to 80 CUs for both layer types, with the new spans covering
  the early shared-expert work. Stage 41 after mix measures
  24.80→23.20 us for both layer types. Guard and expert-down
  completion also advance. Post kernel times (median of rank
  means) measure 163.60→160.67 us for GDN and 163.65→160.98 us
  for QSA. Perfetto imports 122,880 spans on 640 rank/CU tracks
  for each of stages 39 and 40. All 64 serving output IDs and
  the eight router-guard counter sets match. Both CU captures
  report a non-reproducible native shadow reference. The
  trace is `profiles/qwen_router_combine_overlap_after_20261208/`.
  The deployed candidate passes 22,016 TP8 eager/Graph Post
  cases and 352,112 bitwise tensor comparisons on layers
  0/3/32, including decode rows 1/2 and verify rows 4/8,
  corrected router rows and extreme logits. Its core code
  object matches the serving binary by SHA256. GDN passes
  160 bitwise and 176 reference cases; QSA passes 224
  reference cases through 8,192 context. Eight-rank IO and
  PLE pass 96 and 192 checks respectively.
  The first matched TP8 bs1 Graph bench (MTP off, seed 42,
  warmups 2, repeats 10) measures 68.92→72.57 tok/s and
  14.52→13.78 ms TPOT at 512→64. At 1984→64, it measures
  68.41→69.50 tok/s and 14.62→14.39 ms. All eight GPUs
  started idle in each arm. Both arms pass serving shadow
  and match input hashes, full Graph replays and eight-rank
  graph/eager state and logits checks. The runs are
  `bench_results/qwen_router_combine_overlap_before_20261208/`
  and `bench_results/qwen_router_combine_overlap_after_20261208/`.
  A fresh baseline with the same five baseline code objects
  and the same settings started idle and passed serving shadow.
  Against that baseline the candidate measures 71.54→72.57
  tok/s and 13.98→13.78 ms at 512→64, and 68.51→69.50 tok/s
  and 14.60→14.39 ms at 1984→64. Per-repeat ranges overlap.
  The rerun is
  `bench_results/qwen_router_combine_overlap_recheck_before_20261208/`.
  The validated source now runs by default for batch-1 decode.
  The installed gfx936 and serving unit suite passes 199 tests
  with five skips (`installed-unit.log`). The gfx950 spec suite
  requires an upstream SGLang plugin API absent in this image.
  The 15:27:34 CU capture confirms the stage-40 handoff over
  576 GDN windows. From the last of the eight fold owners'
  stage-1040 marks to the earliest stage-41 compute start,
  the median is 0.16 us. To the latest start it is 2.56 us.
  On a single fold-owner block, `wait router combine` has a
  median of 1.92 us. The owner publishes before marking 1040;
  the selecting wave marks 40 immediately after its acquire.
  The patch, baseline references and supporting evidence are in
  `monokernel_reports/qwen_router_combine_overlap_20261208/`.
- **Remaining grid handoffs in the 15:27 CU capture (2026-12-08).**
  TP8 bs1 Graph, MTP off, 512→64. Raw rank-local timings use
  paired last compute arrival to first/last barrier release.
  The shared Post stage 41 measures 3.20/4.00 us at p50 on
  both layer types (576 GDN and 192 QSA windows). Guard tiles
  need only the ranked maximum and tenth key. The weight wave
  needs all ten keys. A readiness handoff needs a completion
  fallback when fewer than ten valid keys exist and must retain
  guard completion ordering before expert work reuses scratch.
  Post stage 33 also measures 3.20/4.00 us. Each router dot
  consumes one K half of the mixed input. Its two groups of
  40 mix producers could publish separately once router scratch
  is disjoint from any still-live mix-down partials.
  Post stage 45 measures 2.72/3.52 us. The batch-1 publisher
  and reader own the same 32 columns per block. A per-column
  handoff can use the existing tagged peer loads, with correct
  rank-wide publish and consumed ordering. The prior stage-44
  band-arrival candidate regressed combined latency and is a
  separate design.
  QSA stage 412 measures 3.20/4.00 us. Only the last split of
  each head/column tile writes final core values. Those writes
  can publish readiness to the output GEMV, which needs the
  complete core before the existing full-K dot. QSA stage 413
  measures 3.68/4.48 us. Its ordering candidate is kernel
  completion before the same-stream Post consumer, as in GDN
  decode stage 318. These figures are baselines for screening.
- **Batch-1 ranked outputs release the router guard (2026-12-08).**
  Each ranked key publishes its position in a device-scope mask.
  Guard waves acquire the first and tenth keys, and the weight
  wave acquires every available key. The fold count bounds the
  mask to the available ranked keys, including underfilled lists.
  Stage 49 orders all writes before expert scratch reuse.
  In the matched real trace, last rank compute to first guard
  entry measures 3.20→−1.12 us for GDN and QSA. Stage 40 through
  stage 49 release measures 22.72→22.24 us (GDN, 576 windows)
  and 22.88→22.24 us (QSA, 192 windows). The earlier entry
  lengthens the displayed stage-49 span. The median of rank mean
  Post kernel durations measures 159.57→158.36 us after GDN
  and 159.82→159.04 us after QSA. The 512/1984→64 benchmark
  (TP8 bs1 Graph, MTP off, seed 42, two warmups, ten repeats)
  measures 71.87→71.94 and 68.36→68.41 tok/s and TPOT
  13.929→13.901 and 14.633→14.623 ms. All starts were idle.
  Both benchmarks pass shadow and eight-rank graph/eager
  validation. The CU traces match 64 output IDs and router
  counters with a non-reproducible native shadow reference.
  Post TP8 checks pass 22,016 cases and 352,112 tensor bitwise
  comparisons. Another 8,208 CPU rows cover every valid count.
  The gfx936 unit suite passes 199 with five skips. The source
  is installed. Evidence is under
  `monokernel_reports/qwen_stage_handoffs_20261208/01_rank_guard/`.
- **QSA output tail candidate screened and rejected (2026-12-08).**
  The transposed-KV batch-1 candidate used same-stream kernel
  completion for output ordering and removed the stage-413 grid
  barrier. In 192 real CU windows it reduced output stage p50
  13.60→11.36 us and its last-arrival tail 4.64→2.40 us.
  The median of rank mean serving QSA durations was
  169.39→167.53 us, and the 64 output IDs and router counters
  match. The source passes 736 all-rank and 600 long-context
  exact cases (16,032 tensor comparisons), 224 QSA reference
  cases, and 199 unit tests with five skips. The matching
  benchmark completed all ten 512→64 repeats and stalled on
  the second 1984→64 request. After termination, the eight cards
  showed 17.5% compute and 6% memory with no live serving
  process. Basic and full-grid probes passed. The queues cleared
  without reset before the profile, which completed but again
  left residual KFD queues after exit. The benchmark retry
  remained at the idle check.
  The incomplete benchmark and profile are
  `bench_results/qwen_stage_handoffs_02_qsa_tail_hang_20261208/`
  and `profiles/qwen_stage_handoffs_02_qsa_tail_20261208/`.
- **QSA final core tiles release output GEMV (2026-12-08).**
  Batch-1 transposed-KV output blocks acquire the completed
  head/column tiles through a device-scope counter. Only the
  last token split of each tile publishes. Stage 413 orders
  output before the following Post kernel. In 192 matched idle-start
  CU windows, stage 412 measures 40.00→36.96 us, its release
  tail 4.00→2.08 us, the joint stages 412–413 52.96→48.80 us,
  and stage 413 13.60→13.76 us. The real serving outputs and
  router counters match. The same-config idle-start baseline
  and candidate bench means are 71.94→73.77 and 68.41→70.37
  tok/s at 512/1984→64. A separate baseline that started with
  residual GPU activity and finished without it measured
  73.44 and 69.59 tok/s. Logs distinguish the two starts.
  Both idle-start benchmarks pass shadow and eight-rank
  graph/eager validation. The two CU native shadow references
  are non-reproducible. TP8 QSA exact and long-context checks
  passed 1,336 cases and 16,032 tensor comparisons, and all 224
  independent reference cases passed. The unit suite passed
  199 with five skips. The accepted source is installed.
  Evidence is in `monokernel_reports/qwen_stage_handoffs_20261208/03_qsa_core/`.
- **Post mix-half to router handoff screened and rejected (2026-12-08).**
  Two groups of 40 mix producers publish one K half each.
  Router dot partials use disjoint scratch. Early shared-expert
  work waits for both halves before reusing mix-down scratch.
  The initial candidate passed 22,016 TP8 component cases and
  352,112 bitwise tensor comparisons, but whole-model serving
  Graph/eager startup diverged (logit max absolute error
  0.609375). The retry adds consumer fences and non-temporal
  mixed-input loads. Its whole-model startup still diverged
  (max absolute error 0.765625). Both CPU suites passed 199
  with five skips. Timed serving and CU capture require a
  passing startup.
  The attempted runs are `bench_results/qwen_stage_handoffs_04_mix_router_20261208/`
  and `bench_results/qwen_stage_handoffs_04_mix_acquire_20261208/`.
- **Batch-1 MoE per-column publish-to-reduce screened and rejected (2026-12-08).**
  Each block issues the same tagged stores and reads for 32
  columns. Its peer reads can start after local publish, while
  the stage-47 join orders rank-wide publish and consumed
  flags. TP8 eager/Graph passed 22,016 cases and 352,112
  bitwise comparisons, including the next mailbox publisher.
  The unit suite passed 199 with five skips. In the real CU
  profile, publish through reduce release measures
  24.16→24.00 us on GDN and 23.68→23.20 us on QSA. The marked
  publish stage grows 9.12→13.60 us on both layer types as
  the release marker moves to each block's own completion.
  Output IDs and router guard counters match. The matched
  idle-start TP8 full-Graph benchmark falls from 73.77 to
  71.95 tok/s at 512→64 and 70.37 to 69.37 tok/s at 1984→64.
  Evidence is in `monokernel_reports/qwen_stage_handoffs_20261208/05_moe_columns/`.
  The working tree matches the accepted ranked-guard and QSA
  core builds. The final in-tree unit suite passed 199 with
  five skips. All eight devices reported zero use and VRAM
  after the runs.
- **Long-context serving regression after the CU changes (2026-12-02).**
  Used the current Qwen gfx936 TP8 byte-verified binaries, graph on,
  batch 1, radix off, 131,072-token context and 4,096-token prefill
  chunks. Both MTP off and MTP on passed greedy retrieval at 8,192,
  32,768, 100,000 and 130,000 input tokens. Each case recovered all
  three distinct literals at approximately 5%, 50% and 90% of the
  prompt and stopped normally. All four retrieval output-ID sequences
  agree across MTP modes. Both modes passed 130,000→128 generation
  with the correct codes on the first line and coherent prose reaching
  the length cap. MTP off also passed 32,768→128. Two OpenAI chat SSE
  runs with 32,765 retokenized input tokens agree and emit `[DONE]`.
  For every raw case, the eight ranks report matching forward counts
  and exact per-kernel counter deltas. Decode counts 99 fused operators
  per step. MTP target verify counts 98 because PLE uses the native
  state path, and graph replay counts match `spec_verify_ct`.
  Across current raw cases this is 342 decode forwards per rank with
  MTP off and 78 verify replays per rank with MTP on.
  The long prose continuation differs across MTP modes and across
  restarts of the same MTP build (first differing token 24 in the final
  comparison). A separate worktree using the binary before the two
  peer-read layout changes passes the same MTP 100,000/130,000 retrieval
  and 130,000→128 cases. Its retrieval IDs match the current build and
  its prose continuation first differs at token 27. Thus the supported
  result here is functional request and retrieval correctness. The
  native full-model shadow reference for MTP is non-reproducible in
  both builds. Graph/eager logits and state checks pass on all eight
  ranks. The launcher rejected the first MTP start while the previous
  server's VRAM was still clearing. The retry passed the idle-card check.
  All three owned test listeners are closed.
  Evidence: `monokernel_reports/qwen_long_context_20261202/summary.json`
  and the individual validation JSON files in that directory.

## GLM-5.3-Flash gfx936 bring-up (2026-11-30)

- The provided checkpoint is **original FP8 E4M3FN with 128 x 128 FP32 block scales**,
  dynamic activation quantization, not BF16 weights and not gfx950's Quark MXFP4 checkpoint.
  `weight_scale_inv` is a dequantization **multiplier**, not its reciprocal. Keep the
  weight and its scale grid together when taking TP slices. Do not rewrite the checkpoint.
- Geometry: hidden 4096, vocabulary 154880, 45 target layers (34 KDA, 11 NoPE MLA/DSA),
  first 3 dense MLPs, then 288 routed experts top-8 plus one shared expert; mHC has 4 streams
  and 20 Sinkhorn iterations. The checkpoint also has a vision tower and MTP layer 45.
  `moe_layer_freq` is omitted in config.json and defaults to 1 in GLM5Next.
- New independent backend: `sgl_amd_mono/glm53_flash/gfx936/`. `contract.py` checks model
  geometry/quantization without HIP or SGLang imports; `weights.py` reads rank-local
  safetensors slices for dense/MoE/KDA/DSA/mHC, retaining FP8 storage. The complete target
  header audit checks **74001 tensors, all 62 shards**. Estimated target weights per rank:
  **40399634488 bytes = 37.6251 GiB**, excluding vision, MTP, activations, caches and allocator overhead.
  Headers/shapes/dtypes are checked; full payload hashes are not.
- `kernel.cpp` and `program.py` provide standalone gfx936 HIP component launches for
  BF16-activation BF16/block-FP8 linear, mHC pre/post, and KDA conv + safe gate + FP32 delta
  recurrence + gated output norm. `runtime.py` assembles these into an experimental
  text decoder (see below); an opt-in SGLang owned-cache serving adapter now uses it.
  No Qwen kernel constants/ABIs are changed. Compilation is source/compiler/flags hashed,
  flock protected, records a manifest and checks its binary hash. Compile-only works with
  all GPU visibility masked. E4M3FN software decoding is used rather than gfx950-only FP8 MFMA;
  its host check exhausts all 256 byte patterns, including NaNs, subnormals and signed zero.
- `reference.py` is an FP32 dequantized-weight component oracle. Its linear accepts BF16
  intermediates; the optional `activation_quantization="fp8"` policy dynamically quantizes
  FP8-weight linear inputs per token and 128 channels (E4M3FN, max 448, FP32 amax scale,
  floor 1e-10). BF16-weight projections remain BF16. Default component checks use BF16. Do not
  call these component checks native-vs-mono acceptance. KDA's safe gate is
  `-5 * sigmoid(exp(A_log) * (forget + dt_bias))`; state layout is `[request,head,value,key]`.
  The KDA output norm and sigmoid multiply round to BF16 once at the end. mHC combines
  source stream -> destination stream; after finite Sinkhorn iterations only column sums
  are normalized exactly (real-weight row-sum residual up to 0.0031 in the CPU smoke).
- Mathematical reference inspected at SGLang commit `e4da960392ebec03a3e2201a77346b7feccaf0d1`,
  `python/sglang/srt/models/glm5_next.py` and `python/sglang/kernels/ops/layernorm/mhc.py`:
  https://github.com/sgl-project/sglang/tree/e4da960392ebec03a3e2201a77346b7feccaf0d1/python/sglang
  KDA equations were also checked against this machine's
  `sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py`.
- **Experimental single-request serving is available through the local adapter below.**
  Installed SGLang 0.5.18 still lacks all three of
  `srt/configs/glm5_next.py`, `srt/models/glm5_next.py`, and
  `srt/layers/attention/dsa/dsa_indexer_kpool.py`; the existing gfx950 spec also requires
  newer monokernel APIs and Quark expert layouts. The local adapter registers its own
  model and uses explicitly owned KDA/DSA caches, not SGLang native GLM/KPool forward.
  Keep model/KPool compatibility in repo code or an isolated compatible environment;
  do not patch the shared site-packages install. Native file presence is only a prerequisite,
  not a proof that its APIs, cache layouts or kernels work on this machine.
- Validation so far: **19 CPU unit tests pass** (`test/unit/test_glm53_flash_gfx936.py`);
  the actual checkpoint's CPU component smoke (ranks 0/7, layers 0/3, rows 1/2, 4 KDA updates)
  passed **68 checks**, worst FP32-vs-FP64 linear nrmse 0.000368. Reports and compile artifacts:
  `monokernel_reports/glm53_flash_gfx936/`. These results prove neither HIP arithmetic nor TP8
  collectives nor whole-model correctness. The mHC CPU implementation also matches the
  pinned upstream `_mhc_pre_torch` / `_mhc_post_torch` bit-for-bit on 8 real-weight cases
  (report `upstream-mhc-cpu.json`).
- **Device bring-up passed on physical GPU 0 after the cards freed.** The initial matrix
  (`device-components.json`: rank 0/7 weight shards, layers 0/3, rows 1/2) passed 208 checks;
  the boundary matrix (`device-boundaries.json`: rank 0/7 shards, layers 2/43/44, rows 4/8,
  `--expert 288` shared expert, 4 KDA updates each) passed 348. These **556 total checks include
  the CPU FP64/normalization checks**; they are not 556 device-only checks. Initial FP8 linear
  HIP-vs-CPU worst nrmse 0.000368; mHC post bit-equal; KDA convolution states bit-equal.
  Boundary matrix worst nrmse 0.000139 (layer 44, rows 8, KDA output). This proves component
  arithmetic on these real-weight slices, **not native activation quantization, TP8 collectives,
  DSA attention/cache writes, an integrated layer, or serving**. Other physical GPUs and the
  full per-layer/per-rank matrix remain untested. Compile log is clean (0 warnings).
- GPU work is always gated: initially all 8 GPUs held ~86% VRAM from an existing Qwen server
  (port 30160); it was not started by this task and was left alone. They later became free
  (all 8 at 0% VRAM/compute), allowing the component runs above. The verifier checks all eight
  cards before initializing HIP and fails closed if hy-smi is unavailable/incomplete or any
  card exceeds 5% VRAM / 10% compute. Never bypass that check under another service.
- **DSA/KPool implemented and device-verified (continued 11-30).** `dsa.py` owns contiguous
  request caches; `dsa_reference.py` is the equation oracle; `dsa_program.py` / `dsa.cpp`
  run projection absorption, KV RMSNorm / index-key LayerNorm, compression and cache writes,
  query Hadamard/FP8 quantization, signed head-gated index scores, exact top-512 pool selection,
  sparse latent attention, value projection and output projection. A cache has reserved
  request slot 0; live slots advance exactly one token per step, duplicates are rejected
  before writes, and a failed stateful call poisons the cache. MTP is explicitly rejected.
  These are **owned contiguous buffers, not SGLang paged-cache views**.
- DSA details: position `%4 == 3` closes a pool; compress each column with softmax over its
  four tokens using `gate + ape`; BF16-round the pooled key, Hadamard-rotate, BF16-round again,
  then E4M3FN-quantize with a power-of-two UE8M0 scale. The index head weight remains signed,
  is projected in FP32, and is multiplied by query/key scales and `128^-0.5 * 32^-0.5`.
  Up to 512 closed pools, attend to every token chronologically; above that retain exactly
  the best 512 pools (score descending/index ascending), expand each to four tokens, and
  always append the incomplete tail. The top-k sorts 1024-pool chunks and merges best-512
  lists. The max-width test covers **262144 pools (the 1M-token score width)**, crowded ties,
  padding and unequal row lengths; this does not prove a full 1M-token model run.
- DSA validation: `dsa-device-matrix.json` has **1452 passing checks**, physical GPU 0,
  rank 0/7 weight slices, layers 3/43, 2/4/8 rows, four consecutive updates. Inputs cover
  pool closure, 2048/2052-token selection transitions, 16k lengths, padding, reordered requests,
  bitwise preservation of every untouched cache region, and the full top-k merge depth.
  **All 48 compression comparisons with the pinned upstream Triton implementation are
  bit-equal**, including scales (`--upstream-source .../kpool_fp8_index.py`). Each arithmetic
  stage is checked on its actual inputs; selection must exactly match its own scores' top-k.
  This avoids hiding an arithmetic error behind a near-tied cutoff change. The FP8 software
  encoder also matches PyTorch on **11011** host probes (all rounding midpoints and neighbours,
  subnormals, signed zero, saturation), in addition to the 256-pattern decoder check.
- CPU suites now have **108 passing tests** across `test_glm53_flash_gfx936.py`,
  `test_glm53_flash_gfx936_dsa.py`, `test_glm53_flash_gfx936_config.py`,
  `test_glm53_flash_gfx936_serving.py` and `test_glm53_flash_benchmark.py`, including
  signed index gates, softmax axis, mHC orientation,
  request ownership, cache reuse, KDA bounded gating, and MoE correction-bias semantics
  (bias chooses experts; unbiased sigmoid values set normalized top-8 weights, scale 2.5).
  Reader tests also cover every FP8 byte pattern (NaNs/signed zero included), both TP
  slice axes, BF16/F32 raw reads and returned tensor lifetime after closing the mmap.
  Quantization tests cover independent scales, zero groups, ties-to-even, and exclusion
  of BF16-weight linears; config round-trip runs with all GPUs masked and proves that
  importing/registering the checkpoint config neither imports SGLang nor initializes HIP.
- `runtime.py` and `tools/run_glm53_flash_gfx936.py` now provide an **experimental standalone
  TP8, batch-1 text decoder** assembling all 45 layers, original FP8 dense/routed/shared
  weights, KDA/DSA, mHC, vocab-parallel embedding/head, and PyTorch/RCCL collectives. Prefill
  serially replays token steps; it is not SGLang native prefill. MoE dispatch is deliberately
  simple (eight routing IDs read to host per layer); no serving performance claim is made.
  The launcher gates GPUs before starting its own eight workers and only stops that owned
  process group on interruption/timeout. It leaves other services and site-packages alone.
  **Full-checkpoint TP8 smoke passed** at `.../standalone_tp8_local_staged/result.json`:
  all eight ranks completed both requests, 45 layers, original FP8 weights, BF16 activations,
  finite logits throughout, 23 token forwards total (4+7 and 5+7). `1+1=` generated
  `2，为什么？\n\n\n1+1`; `The capital of France is` generated
  ` Paris. In French, Paris is spelled` (eight output tokens each). The second request resets
  KDA/DSA state and reuses the same weights. Final allocation is 37.905 GiB per rank. This
  establishes a working standalone text path and TP8 collectives, **not native accuracy acceptance**.
- **Chat and reset validation passed** (`chat_reset_validation/result.json`, BF16 activations):
  two real chat-template prompts plus a repeat of the first, all 8 ranks complete, 192
  forwards in total. The repeated prompt has the same 64 output IDs and **all 64 full-logit
  SHA256 hashes bit-equal** after the other request. The arithmetic prompt completes
  `</think>2<|user|>` and stops on the checkpoint's EOS ID. The introduction prompt reaches
  the 64-token cap while producing coherent Chinese reasoning; this is not a completed
  final-answer correctness test. `--verify-reset` now repeats and checks this automatically.
- **Dynamic FP8 activations implemented and checked against installed native components.**
  `Program` / `DSAProgram` and the standalone runner accept `activation_quantization="fp8"`
  / `--activation-quantization fp8`. A separate HIP quantizer feeds raw E4M3FN bytes and
  FP32 scales directly to FP32-accumulating GEMV, without rounding the dequantized input
  back to BF16. Existing BF16 component entry points remain unchanged.
  `fp8_native_matrix_exact.json` passes **1788 checks** (ranks 0/7 weights, layers 0/2/3/43/44,
  rows 1/2/8, shared expert 288). These include **414 exact byte comparisons** against the
  CPU oracle, SGLang Triton and LightOp quantizers (138 each, including zeros/ties), and
  **126 native SGLang/LightOp dense GEMM comparisons**, worst nrmse **0.0001706**.
  All **414 scale comparisons are also bit-equal**; both bytes and scales now use an
  exact acceptance gate, and the entire matrix was rerun after tightening that gate.
  This does not validate native fused MoE reduction or the full native model. The
  `--native-fp8` verifier option requires a free-card gate before importing native kernels.
- **FP8-activation TP8 chat/reset passed** (`fp8_tp8_chat_reset/result.json`): all 8 ranks,
  45 layers, 79 token forwards across arithmetic / capital / repeated arithmetic requests.
  Outputs are `</think>2<|user|>` and
  `</think>法国的首都是**巴黎**（Paris）。<|user|>`, ending on configured EOS.
  Repeated arithmetic output IDs and every complete logit tensor's SHA256 are bit-equal.
  Logits stay finite, final GPU allocation is 37.909 GiB per rank, and owned workers and
  temporary weight copies are cleaned up. Default runner activation policy remains BF16;
  select FP8 explicitly. Correct short answers and repeatability do not constitute full
  native-model accuracy acceptance or a serving performance result.
- **Configuration compatibility now passes actual SGLang `ModelConfig` preflight.**
  `gfx936/sglang_config.py` backports the pinned GLM text/vision/container configs, with
  lazy SGLang cache imports. Explicit `sgl_amd_mono_0518.glm53_config.register()` registers
  Transformers config parsing, the existing KDA backend and a GLM-only shape hook. It
  corrects the checkpoint's `head_dim=0` sentinel to MLA geometry (query 256, latent 512,
  no rotary columns), instead of allowing generic MHA inference to allocate zero-width
  cache rows. `sglang_config_preflight.json` confirms MLA and all 34/11 layer IDs.
  Serving invokes this with `owned_cache=True`, skipping the native KDA registration:
  the decoder manages recurrent state itself while SGLang's ordinary token pool accounts
  scheduling capacity. Shared SGLang files remain unchanged. Native GLM forward and native
  KPool cache integration are still separate work.
- **SGLang API startup and validation passed (2026-11-30).** Opt-in entry point
  `sgl_amd_mono_glm53_flash_0518 = sgl_amd_mono_0518.glm53:register`, gated by
  `SGLANG_AMD_GLM53_FLASH_0518=1`; off is a no-op. `sglang_models/glm5_next.py` registers
  the owned-cache model and `amd_glm53_owned` backend. `tools/serve_glm53_flash_gfx936.py`
  gates free cards, stages weights and starts SGLang. Editable compatibility metadata
  was reinstalled; shared site-packages SGLang sources were not edited.
  **Initial API service (stopped for profiling): `http://127.0.0.1:30253/v1`, model `GLM-5.3-Flash`, server PID 3475025**;
  artifacts `monokernel_reports/glm53_flash_gfx936/serving_bringup_4/`.
  All 8 ranks load 45 layers and execute FP8-activation inference; loading took ~65 s
  after SGLang worker imports/spawn. `/server_info` exposes `amd_glm53_flash_gfx936`.
  This is **single-request eager serving with serial token prefill**, not native prefill,
  decode graph or a whole-model fused monokernel. Supports queued requests and text
  generation. Requires TP8/PP1/DP1/EP1, radix/overlap/graphs off, BF16 KV/intermediates,
  context <=16384 (4096 used in acceptance). MTP, vision, logprobs, embeddings, LoRA,
  hidden-state output, sessions and mutable weight loading are unsupported.
- `tools/verify_glm53_flash_serving.py` passed all HTTP checks at that service:
  `/generate` matches standalone FP8 token IDs exactly for arithmetic/capital/repeat;
  two concurrent clients complete through the single running slot; 100 input tokens
  exercise multiple 64-token prefill chunks; `/generate` SSE agrees with non-streaming;
  OpenAI chat and chat SSE both answer `2`; unsupported logprobs return HTTP 400 before
  any model token step. Final observation: all ranks unpoisoned, 58 forward calls / 327
  token steps / 11 resets. Report: `serving_bringup_4/api-validation.json`.
  This validates API plumbing and same-token runtime integration, **not full native
  accuracy acceptance or serving performance**. The already-loaded private staging
  shards were unlinked after acceptance, releasing 328337455672 host bytes; configs
  remain so the running server's model path is valid. Original checkpoint unchanged.
- Startup fixes are local and regression-covered: omit SGLang's restricted
  `--language-model-only` flag; explicitly disable multimodal auto-detection for this
  text adapter before resolution; make that hook idempotent because resolved ServerArgs
  is read-only on later `resolve_once` calls. The plugin's request validator rejects
  unsupported client features before any state write. Complete batch token positions,
  request owner and context bounds are checked before resetting or updating caches.
- **The benchmark separates model and execution mode**: `--model qwen|glm` selects a
  `BenchmarkModel` entry in `MODELS`, while `--mode` accepts only `native|mono`.
  Default model is `qwen`, preserving old Qwen command lines. Model paths, runtime state
  keys, counters, launchers and capability limits live in the registry; `runtime_states`
  and `audit_mono` are shared across models. The running GLM service uses
  `--model glm --mode mono --url http://127.0.0.1:30253`. GLM remains attach-only;
  its mono path is batch 1 and eager, with operator profiling but no Qwen shadow/prefix-cache options.
  GLM native can attach to a genuine native service, but the current owned-cache adapter
  is explicitly rejected as native before any generation. Qwen autolaunch disables
  other models' plugin flags before enabling its selected mode.
  It reuses the historical metric definitions, fixed random seed/input-ID policy and
  CSV/JSON/table outputs. Inputs use the public GLM checkpoint config (override with
  `--model-path`), not the service's private temporary weight directory. The report
  labels FP8 owned-cache execution and serial prefill explicitly; native accuracy remains
  false. The runtime's **observed ranks** (currently TP0 in `/server_info`) are audited
  against exact expected token-step deltas; this is not an all-rank state-dump audit.
  Live measurements passed 16->8 and 80->8 (`bench_results/glm53_adapter_benchmark_smoke`),
  exercising multiple 64-token prefill chunks; both have matching work counters.
  `glm53_adapter_benchmark_attach_check` passes 16->4 with the explicit observed-rank
  audit. Attach samples GPU usage without treating the attached service's own VRAM as
  an unrelated busy job; new-server launches retain the idle-card gate.
  The initial API service had metrics disabled, so its **prefill ms is unavailable (`-`)**;
  client TTFT/TPOT/E2E/throughput remain valid. No native-vs-mono comparison exists yet.
  New default result directory names and table titles include both model and mode.
  CSV appends `model`/`mode` columns, retaining all existing metric columns and their
  positions. All mono runs use the common `mono_audit` report key; older GLM artifacts
  retain their historical `mode=glm` / `glm_audit` schema and are not rewritten.
  The new interface passed live 16->4 and 80->4 checks
  (`bench_results/model_selection_glm_mono_smoke`) and an 8->4 two-turn check
  (`model_selection_glm_mono_turns`), whose observed 26 token steps match the exact
  request budget. CSV labels were checked on that run. `model_selection_glm_native_guard`
  confirms the current adapter cannot be measured as native.
  Thirty-four CPU benchmark regression checks cover both model/mode axes, Qwen launch
  defaults/graph support, shadow checks, plugin isolation, native model identity and
  exact token-step accounting. Qwen's `verify_flash_next_*`, MTP/graph,
  stage/CU timing scripts remain Qwen-specific. The torch profiling entry now selects
  Qwen/GLM explicitly with `--model`; GLM has its own operator coverage checks. GPU component verifiers require free cards; stop this owned service
  before running those, while `verify_glm53_flash_serving.py` attaches to it directly.
- **GLM operator profiling (2026-12-01 Asia/Shanghai).** Start a standalone capture with
  `python3 tools/profile_flash_next_serving.py --model glm --mode mono --input-tokens 4 --output-tokens 2 --warmup 1`.
  It gates idle GPUs, stages the original FP8 checkpoint, starts `serve_glm53_flash_gfx936.py --profile`,
  captures CPU/GPU traces on TP0..7, merges them, then stops its own service and removes staging.
  GLM defaults to 16->4; Qwen defaults and legacy `--mode monokernel|both` remain available.
  Attach with `--url ... --host-event-dir <server-output>/profile_events`.
  Benchmark attachment supports `--model glm --mode mono --profile`; new servers publish their
  frontend event directory in `/server_info`, while `--profile-event-dir` supports older servers.
  `--profile-mono-only`, Qwen device stages/CU timing and hipprof are not GLM capabilities.
- `glm53_flash/gfx936/profiling.py` installs opt-in `inference/<phase>/step=.../batch=...`,
  `glm/token/position=...`, all 45 `glm/layer.NN` scopes and operator ranges: mHC pre/post,
  RMS norm, KDA projections/recurrence, DSA projections/cache write/index quantization/scores/top-k/
  sparse attention/value projection, dense/shared/routed experts, router-to-host, FP8 activation
  quantization, TP all-reduce and logit all-gather. Qwen's plugin still installs common scheduler
  fixes for GLM but skips Qwen-only validation/hooks when the GLM plugin is selected.
- `common/operator_profile.py` associates HIP kernels with the CPU range that launched them using
  correlation IDs (external CPU IDs handle RCCL worker-thread launches). The extra GPU timeline
  `GLM operators / GPU kernel time` uses **actual kernel timestamps/durations**, and
  `gpu_operators.csv` groups kernel time/counts by rank, phase, layer and operator. CPU scopes remain
  inclusive in `operators.csv`. GPU totals are sums of kernel durations, not request wall time.
  The merger requires all eight ranks, prefill/decode coverage, exact token-step count, contiguous
  positions from zero and all 45 layers per token. The runtime counter delta independently rejects
  concurrent generation. Profiling does not change the native-accuracy acceptance status.
- Initial attached capture `profiles/glm_operator_smoke_1/monokernel`: 8->4, every rank has 11 token
  steps / 3 decode forwards, 91,951 correlated operator kernels; rank 0 has 990 mHC pre + 990 post,
  374 KDA, 121 DSA cache writes, 1,001 TP all-reduces and 4 logit all-gathers. API regression under
  enabled ranges passed (`serving_profile_1/api-validation.json`); benchmark `--profile` also passed
  (`bench_results/glm_operator_profile_smoke_1`, 4->2, metrics/prefill now enabled).
  The first real Perfetto import exposed an existing duplicate `emit(event)` for every host/client
  event in `common/profile_trace.py`; removed it and added a one-event-per-client regression check.
  It also showed some other ranks finishing forward bookkeeping ~14 ms after TP0's HTTP response.
  GLM validation now requires forwards to start within the HTTP request and finish within the
  recorded profiler capture window; exact rank/step/layer/operator counts still apply. No artificial
  TP barrier was added to the measured path. The initial artifact retains its failed validation;
  final captures use the corrected merger and explicit capture-window boundaries.
  `tools/summarize_serving_profile.py` detects saved GLM captures (or accepts `--model glm`),
  rebuilds GPU operator rows and preserves the capture window/counter audit; it rejects
  Qwen-only filtering before overwriting any GLM summary. Per-token layer checks also reject
  a missing decode layer hidden by a duplicated prefill layer with the same aggregate count.
- Final acceptance: `profiles/glm_operator_validated_1/monokernel/` (4->2, batch 1) completed
  automatic staging/start/capture/stop/cleanup, then a real saved-trace re-merge and Perfetto v59.1
  import/query validation (`perfetto-validation.json`: passed). All ranks cover 5 tokens, 45 layers
  per token and one decode forward; each has 41,847 correlated operator kernels. The trace retains
  335,451 raw GPU kernels, 334,776 GPU operator spans and 3,177,312 total events. Client tokens and
  frontend events are no longer duplicated; token/layer counts and capture-window checks pass.
  `bench_results/glm_operator_profile_discovery_1` additionally passed `--profile` without specifying
  a frontend directory, using the new server-reported path. Final CPU regression: **134 passed**
  (`monokernel_reports/glm53_flash_gfx936/profile-unit-tests.xml`); API correctness regression also
  passed with ranges enabled. The owned profile service PID 3576241 exited, port 30253 is closed,
  its temporary weight directory was removed and hy-smi shows all 8 cards at 0% VRAM / 0% compute.
  **No GLM service is left running at the end of this profiling task.**
- **Unified API launcher (2026-12-01):** `./launch_api.sh --model qwen|glm
  --mode native|mono --mtp on|off --graph on|off`; MTP and graph default on.
  Qwen's four switch combinations preserve the old API flags, with mono's
  TP8 contract (bs1/2, radix off, fused MTP verify) applied explicitly.
  GLM mono uses `tools/serve_glm53_flash_gfx936.py`, where graph means the
  owned-body graph; pass `--mtp off` because its adapter rejects speculative
  execution. Native GLM cannot start on the installed SGLang: it has no
  `srt/models/glm5_next.py`, and the config-only plugin does not provide a
  native forward. The launcher rejects that pair rather than mislabel the
  owned-cache decoder. `--staged-model-path` reuses a complete local GLM copy
  (for example the 306 GiB `/dev/shm` optimization staging) instead of
  copying it again. After the 2026-12-01 insufficient `/dev/shm` error,
  the default GLM command auto-reuses that existing optimization staging when
  the source is the default checkpoint. The serving wrapper checks matching
  config/index bytes and exact sizes of all 62 shards before reuse. `--no-stage`
  reads the original shared-storage model directly with no copy (much slower
  loading); it overrides the staged-path environment default. If no staged
  copy exists and `--no-stage` is absent, the original staging behavior still
  needs ~306 GiB plus 1 GiB free. `--dry-run` shows exact argv without GPU initialization.
  The 18 launcher checks and serving-stage checks pass (39 CPU checks).
  The repaired default command started the GLM mono service at
  `http://127.0.0.1:30253` (run `monokernel_reports/glm53_flash_gfx936/serving_20261201_144523`,
  PID 680055 at start). Its launch manifest recorded `reused=true`, 62 shards;
  all eight ranks loaded weights in ~57 s; `/health`, `/v1/models` and a short
  `/v1/chat/completions` request returned HTTP 200. This is a smoke check,
  not a new native-accuracy acceptance result.
- **Shared-GPU launch failure (2026-12-01):** Qwen mono startup reached SGLang's
  TP memory-balance check and failed before model load (`pre_model_load_memory`
  60.01 GiB vs. `local_gpu_memory` 71.67 GiB; 90% threshold 64.50 GiB).
  `hy-smi` then showed cards 0–3 at 10% VRAM and cards 4–7 idle; KFD PIDs
  were outside this namespace. **The 71.67 GiB figure is anomalous**: SGLang
  reads local free bytes from `torch.cuda.mem_get_info(gpu_id)`, while the
  distributed value is the minimum across ranks. `hy-smi --showmeminfo vram`
  reports 65520 MiB total per card (63.984 GiB), and a fresh Torch probe on
  physical card 4 reports 63.984 GiB total / 63.641 GiB free, as does SGLang's
  own helper. Thus 71.67 GiB cannot be real free VRAM on this host; the original
  balance exception cannot be explained solely by the observed 10% occupancy.
  The source of that one anomalous reading remains unproven. `launch_api.sh`
  samples all eight cards three times before execution, fails closed if usage
  is unreadable/incomplete, and reports cards at ≥5% VRAM or ≥10% compute.
  `--dry-run` skips this check. At the user's explicit request, Qwen-only
  `--allow-busy-gpus` reports occupancy but continues and sets
  `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0`; SGLang then warns instead of
  raising, but later weight/KV allocation can still fail. GLM rejects this
  switch because its owned launcher has another GPU gate. The 16 launcher
  tests cover both the default busy rejection and explicit override. The
  2026-12-01 forced Qwen mono startup advanced through the balance check and
  into weight loading while cards 0–1 had ~10% external VRAM use.
- **VS Code Custom Endpoint diagnosis (2026-12-01):** A separately started
  Qwen service on port 30160 (PID 625300 at inspection) returned HTTP 200
  for `/health`, `/v1/models`, ordinary and streaming `/v1/chat/completions`;
  a short arithmetic request returned visible content `2` after reasoning.
  `/v1` alone returned 404 because it is an API prefix, not a page. The
  `/v1/models` list contained only `Qwen3.8-Flash-Next`; port 30253 was closed.
  Sending `model=GLM-5.3-Flash` to 30160 still returned HTTP 200 but ran the
  Qwen server and echoed the false model ID, so do not list GLM on that port.
  The user's `chatLanguageModels.json` is on Windows: its `127.0.0.1` must
  reach this host through an SSH/VS Code port forward. VS Code's Custom Endpoint
  docs allow `/v1` auto-resolution but recommend the full
  `/v1/chat/completions` URL; their examples include `apiKey`. The unauthenticated
  SGLang service accepted a dummy `Authorization: Bearer sk-local` header.
- **VS Code 400 root cause (2026-12-01 22:19 CST):** Remote Copilot Chat log at
  `/root/.vscode-server/data/logs/20261126T093624/exthost2/GitHub.copilot-chat/`
  records `Unexpected reasoning effort high. Supported types are xhigh
  (default), medium, and low.` for both Qwen and the GLM-labelled entry.
  The exact validator is the original Qwen checkpoint's `chat_template.jinja`
  lines 47–49, not the new GLM plugin. `curl` with `reasoning_effort=high`
  reproduces HTTP 400; `low` and `medium` each return 200. The user's VS Code
  Custom Endpoint declaration advertised `high`, which this checkpoint rejects.
  Remove `high` from `supportsReasoningEffort` and choose `medium` or omit the
  field; start a new chat because VS Code retains per-session effort selection.
  Later Copilot log entry at 22:21:57 began a loop without a matching HTTP
  request, so that no-log symptom is client-side and separate from SGLang's
  400 response. Qwen launch has `SGLANG_AMD_GLM53_FLASH_0518=0`; its plugin
  register function is a no-op, and local chat requests still return 200.
  After replacing `high` with `xhigh`, a direct Qwen API probe returned 200,
  and the remote Copilot log recorded a successful Qwen request at 22:30:49
  (4.986 s). The user's GLM entry still points at Qwen's port 30160; there is
  no GLM listener on 30253. GLM's original chat template accepts `low` and
  `high`, mapping other values to `max`, and the experimental GLM server is
  text-only with a default 4096-token context, so do not copy Qwen's advertised
  vision/context/effort settings into a future GLM entry.
- **Qwen API / VS Code connectivity recheck (2026-12-03 20:40–20:42 CST):**
  The existing Qwen mono TP8 / EAGLE / graph service (PID 3369301) listens
  on `127.0.0.1:30160`. `/health` and `/v1/models` return 200 and advertise
  `Qwen3.8-Flash-Next`, context 262144. Non-streaming and SSE chat both
  return `OK` (0.94 / 0.53 s); required SSE tool calling returns structured
  `echo({"text":"OK"})`, `finish_reason=tool_calls`, usage and `[DONE]`
  in 1.56 s, including a dummy Bearer header. `reasoning_effort=high`
  still reproduces HTTP 400; the response allows `xhigh`, `medium`, `low`.
  The current Copilot log at the existing `exthost2/GitHub.copilot-chat/`
  path stops after a loop start and `Logged in as` at 20:38:13, without
  a subsequent Copilot-token success or model request result. Installed
  Copilot `_auth` code awaits token/user-info fetching immediately after
  that log. The extension-host log has `ECONNRESET` at 20:38:37. Its
  missing-translation warning about a temporarily blocked extension is
  emitted while constructing the message before the block check, so it
  does **not** establish rate limiting. Fresh unauthenticated curl and
  Node fetches reach GitHub/Copilot hosts; the current login stall's exact
  cause and the Windows port-forward path remain unverified. The server
  stayed running throughout these probes.
  **Follow-up at 20:46 CST:** Copilot finally records `Got Copilot token`
  at 20:44:37, about 383 s after `Logged in as`. The pending request then
  fails as `GLM-5.3-Flash` with `ECONNREFUSED 127.0.0.1:30253`; it was
  targeting the other model/port. A subsequent real VS Code request logs
  `success | Qwen3.8-Flash-Next | 1746ms` at 20:45:35. Installed Copilot's
  custom-endpoint `bMi` helper appends `/chat/completions` to URLs ending
  in `/vN`, so the user's `/v1` configuration is valid. Their reasoning
  levels `low/medium/xhigh` and 229376 + 32768 = 262144 token limits also
  match this service. These later logs confirm an actual Qwen client
  round trip; the earlier stall was in Copilot authentication, followed
  by a separate failed GLM request.
  **Spinner follow-up (20:49–20:54 CST):** The user still reports an
  indefinitely spinning Agent. Its newer loop
  `request_d25ec2cf-bdd5-4031-9c3c-edfe31130857` starts at 20:46:35 and
  has no subsequent model result. During the stall, all eight HCU-use
  samples are 0%, the service is `ready`, and port 30160 has no established
  connections. A direct SSE probe with the user's `xhigh` effort and
  `max_tokens=32768` returns 200, visible content at 1.168 s and `[DONE]`
  at 1.221 s; evidence is
  `monokernel_reports/qwen_vscode_20261203/xhigh_32768_probe.json`.
  The earlier successful request does not establish that this later
  Agent invocation works. Installed Copilot starts the loop by awaiting
  tool selection, then prompt construction. Tool grouping can await
  cloud embeddings and `copilot-utility-small`; BYOK utility routing
  defaults to `copilot`. Cloud auxiliary requests are a hypothesis for
  the current stall, not a confirmed cause. Added
  `chat.byokUtilityModelDefault=mainAgent` and
  `github.copilot.chat.agentDebugLog.fileLogging.enabled=true` to the
  remote Machine settings, preserving the other settings. Backup:
  `/tmp/monokernel-vscode-settings-20261203_205316.jsonc` (mode 0600).
  Parsed the edited JSONC and verified both values. The file logger
  checks enablement in its constructor, so Reload Window is required
  for diagnostic logging. User retry / fresh diagnostics remain pending;
  do not describe the Agent as fixed from direct API probes alone.
- **GLM Custom Endpoint and console logging (2026-12-01 23:36 CST):** The Qwen
  launcher execs SGLang directly, so its stdout reaches the terminal. The GLM
  wrapper originally redirected child stdout/stderr only to `server.log`; the
  unified `launch_api.sh` now passes `--console-log` to mirror the same bytes to
  the terminal and report file. The user's GLM port was corrected to 30253.
  `/v1/models` on that port advertises `max_model_len=4096`; the user's
  `maxOutputTokens=32768` request reproducibly returns HTTP 400
  (`max_completion_tokens is too large`), and `maxInputTokens=229376` plus
  `vision=true` overstates this text-only adapter. Recommend a total input and
  output budget within 4096, e.g. 3072/1024, and `vision=false`; Qwen's entry
  can keep its own capabilities. A separate non-greedy GLM request reproduced
  a fatal scheduler error: the model returned an inference tensor and SGLang's
  sampler called in-place `logits.div_(temperatures)` outside InferenceMode.
  `sampler_writable_logits` now clones under `inference_mode(False)` before
  returning to SGLang. Prior GLM server exited from this exception on all TP
  ranks. The service also had no tool-call parser despite the user's
  `toolCalling=true`; it now passes `--tool-call-parser glm47`, matching the
  checkpoint's `<tool_call>` XML format. Without it, a required tool request
  returned ordinary content with `tool_calls=null`. The restarted service
  `serving_20261201_153030` (port 30253, child PID 739427) returned HTTP 200
  for non-greedy chat, SSE chat, required tool calls and SSE tool calls; both
  tool formats returned structured `tool_calls` and `finish_reason=tool_calls`.
  A 256-token `xhigh` arithmetic request produced visible `**1 + 1 = 2**`;
  short 64-token `xhigh` requests can end while still in reasoning. Invalid
  32768-token requests return 400 without killing the service. `/health`
  remained 200, and the file and terminal both showed the same access logs.
  Relevant CPU tests: 40 passed across the GLM serving and unified launcher
  files; syntax/compile/diff checks passed. This validates local HTTP behavior,
  not the client's path through VS Code or native-model accuracy.
- Loader bring-up: earlier standalone trials were stopped via their own launcher because
  loading took ~65-76 seconds per MoE layer. Reusing safetensors readers and packing each
  layer into six bulk transfers alone did not fix that. Sampling an owned worker showed
  Torch CPU strided copies and repeated shard-path resolution consuming startup time.
  The standalone loader now caches resolved paths and uses NumPy raw mmap slices/byte
  packing into pinned buffers, then six asynchronous H2D copies per MoE layer. FP8 remains
  FP8 on device; one rank stages only one layer (~0.9 GiB). A separate microbenchmark of
  eight pinned FP8 copies took 133 ms typed vs 0.78 ms as bytes, but that is **not an
  end-to-end startup speed measurement**. All stopped trials retain source snapshots and
  `stopped.json` under `monokernel_reports/glm53_flash_gfx936/standalone_tp8_*`.
- **The remaining startup bottleneck was ParaStor mmap faults.** NumPy alone still stalled
  in `np.array` while reading the network filesystem. `--stage-weights-dir /dev/shm` now
  sequentially copies the 62 shards into an owned temporary directory with four readers,
  checks free space/source stability/byte counts, gates GPUs again before launch and removes
  that directory on normal exit or interruption. The passing run staged 328337455672 bytes
  in 74.90 s; rank 0 loaded all weights in 75.09 s **including mmap cleanup** (the last layer
  was copied by 25.47 s, but synchronous unmapping takes additional time). These are startup
  observations, not serving benchmarks. Temporary staging needs ~306 GiB free host storage.
  Source checkpoint and shared SGLang installation remain unchanged.
- `tools/source_status.py --verify` currently exits 1 solely because the existing `upstream`
  URL is `https://github.com/Dustray/sgl-amd-mono.git`, while `UPSTREAM.lock.json` records
  `https://github.com/sgl-project/sgl-amd-mono.git`. Native interface hashes pass; this task
  does not change the remote or lock. Full report: `.../source-status.json`.
- **Active autonomous optimization request (2026-11-30):** keep optimizing GLM kernels,
  measure CU use and throughput, verify correctness and the real Perfetto pipeline. Do not claim
  100% CU utilization from grid size, a short spike, profiler overhead or artificial busy work.
  The active thread goal persists across turns. No commits are authorized.
  The former owned checkpoint staging directory
  `/dev/shm/monokernel-glm53-optimization-20261201` held 62 shards / 328337455672 bytes.
  At the user's request it and the old GLM serving-bringup directory were removed from
  `/dev/shm` on 2026-12-02; original weights are unchanged. The historical staging
  metadata is `monokernel_reports/glm53_flash_gfx936/optimization/staging.json`.
  The immutable pre-optimization package snapshot is `optimization/baseline_source`; leave it unchanged.
  Frozen baseline service PID 3596864 has been stopped. Its exact kernel binary is
  `optimization/baseline_server/runtime/codegen/4955fcbca833938eb4c862bd/glm53_flash.so`.
  No-profiler baseline: `bench_results/glm_optimization_baseline`, 8->32, b1, warmup 1/repeats 3:
  TPOT **405.60 ms**, decode **2.4655 tok/s**. GPU samples are in
  `optimization/baseline_server/gpu-samples.json` (all-card sample mean 11.32% HCU; isolated max 100%
  is not sustained utilization). `fixed-generation.json` is the exact old-path greedy output control.
  First changes under test: exact-bit FP8 float-bit decoding; uncapped independent GEMV task grid;
  mHC dots/norm waves distributed across blocks with the original summation order, parallel mix/post;
  retain legacy mHC functions and `SGLANG_AMD_GLM53_KERNEL_POLICY=reference` for on-device controls.
  A separate K-split mHC candidate exists but is not the default because it changes reduction order.
  DSA skips unneeded top-k sorts while all <=512 pools are retained and scans only live token slots.
  Compile/codec checks pass; GPU correctness/performance must be established before acceptance.
- Optimization v3 device acceptance: `optimization/kernel_ab_v3.json` has **57 bit-exact old/new
  comparisons**. CUDA-event graph microbenchmarks (Python launch gaps excluded): b1 mHC pre
  **381.87 -> 21.90 us (17.44x)**; post **24.65 -> 2.25 us (10.93x)**; KDA q_proj
  **84.63 -> 26.11 us (3.24x)**. An early FP8 gate/up regression was fixed by branchless
  decoding and using up to 320 blocks rather than unlimited tiny blocks. The exact mHC path
  preserves lane summation, uses 28 independent dot/norm blocks, unrolls loads, parallelizes the
  16 Sinkhorn entries while keeping sum order, then mixes outputs in parallel.
  Grouped MoE (`Program.grouped_moe`) handles shared+8 routed experts entirely on GPU, shares
  activation quantization, combines gate/up GEMVs, batches the existing exact SwiGLU, runs grouped
  down GEMVs and preserves sequential BF16-boundary FP32 weighted addition. No route-ID D2H.
  `optimization/moe_ab_v1.json`: **112 bit-exact comparisons**, ranks 0/7, layers 3/43,
  random/saturated/zero inputs; expert gate/up/activation/down/output and FP8 bytes/scales all exact.
  Device time about **1129 -> 278 us (4.05x)** per nine-expert module.
  `optimization/components_v3.json`: **1452 passing checks** including native FP8 dense/quantizers;
  `optimization/dsa_v3.json`: **1356 passing DSA checks**, no upstream-source comparison requested.
  `optimization/fullhash_v3/baseline-comparison.json`: all three TP8 cases (including reset repeat)
  match the original FP8 report's input IDs, output IDs and **every full logits SHA256** exactly.
  Standalone decode dropped from ~315 ms to ~110-117 ms, but this is not the final serving comparison.
  `optimization/optimized_v3_source` is a second frozen package; leave it unchanged.
  An active controller (exec session 38025) starts that source's service on 30253, measures 8->32
  b1/repeats8 into `bench_results/glm_optimization_v3`, samples hy-smi, checks the frozen generation,
  runs API verification, captures `profiles/glm_optimization_v3`, validates with Perfetto, then stops
  its own service. Server record is `optimization/optimized_v3_server/server-process.json`.
  Do not start a second GPU job until that controller finishes; keep original staging for next runs.
- GLM profile ranges now enter `record_function` only while torch's recorder is enabled: one
  per-forward `_profiler_enabled()` check sets `program.profile_capture_active`; installed wrappers
  and scopes otherwise bypass recording. CPU regression proves outputs unchanged and capture ranges
  still present. This permits clean performance measurement and a later full profile on one service.
- Likely next optimization if sustained CU use remains low: capture the owned GPU layer body as CUDA
  graphs (including 90 RCCL all-reduces) to remove eager Python gaps, while preserving all kernel math.
  Keep embedding outside initially; persistent GPU position/request tensors feed DSA cache/index kernels.
  Refactor DSA to accept private device metadata without host cache commit inside capture; validate and
  advance owned cache lengths outside replay. Capture both with/without logits variants for serial prefill.
  Snapshot/restore all KDA/DSA state around warmup/capture; validate first real replay bit-for-bit against
  eager logits AND all caches, fatal on mismatch. HIP_GRAPH_ACCUMULATE_DISPATCH must remain 0.
  Correct graph profiling also needs work: CPU layer calls do not recur on replay. Generate per-rank,
  per-variant operator/kernel plans from an eager startup profiler trace; strictly match the replay GPU
  kernel sequence to that plan, use actual GPU times for operator/layer spans, and validate 45 layers/token.
  Profile-only per-token stream synchronization can bound replay events inside token ranges (never use
  synthetic busy work). Keep raw kernels, counters, capture-window/Perfetto checks, and distinguish GPU
  layer spans from CPU user_annotation. Do not report graph perf using an eager fallback trace.
- Optimization v3 serving acceptance finished: `bench_results/glm_optimization_v3`, 8->32 b1,
  repeats8, TPOT **199.081 ms**, **5.0236 tok/s** (2.04x initial baseline). API/fixed generation and
  `profiles/glm_optimization_v3/monokernel/perfetto-validation.json` pass. That service is stopped.
  All-card hy-smi mean remained ~11.34%, so the CU objective is NOT complete.
- **Owned body graphs implemented (opt-in `--body-graph` serving / env
  `SGLANG_AMD_GLM53_BODY_GRAPH=1`; benchmark `--model glm --mode mono --graph`).**
  `graph.py` captures 45 layers + optional logits, uses persistent GPU DSA position/request tensors,
  snapshots/restores all caches around capture, and compares the first real replay's logits and all
  123 cache tensors bit-for-bit against eager. Graph is separate from SGLang's disabled graph backends.
  Both logits/no-logits forms accelerate serial prefill; embedding stays eager. Private DSA metadata
  bypasses host cache commit inside capture; owned lengths are validated/advanced outside replay.
  `optimization/graph_v2_fullhash/baseline-comparison.json`: all 3 original full logits-hash cases
  still match exactly, and process shutdown is clean. 16 per-rank graph validations all pass.
  An initial `graph_v1_fullhash` matched hashes but hung destroying NCCL before its graphs; only its
  owned torchrun agent 3657081 was terminated. Fixed with `BodyGraph.close()` and `Model.close()`
  before explicit `destroy_process_group`; graph v2 proves clean teardown.
- `StatusReporter` now coalesces per-rank JSON snapshots on a daemon writer (about once/second),
  moving ParaStor writes off the model forward path. `/server_info` still reads live state; files
  are eventual snapshots, not exact final per-rank counters. Tests cover coalescing/final flush and
  I/O errors without blocking model submission. Constructor weight-load progress stays synchronous.
- Frozen `optimization/graph_v2_source` and its service have been stopped. Graph service benchmark:
  `bench_results/glm_optimization_graph_v2` (8->32, b1, repeats12) TPOT **41.695 ms**,
  **23.9851 tok/s** (~9.73x initial). `optimization/graph_v2_server/gpu-samples.json` gives all-card
  mean **34.61% HCU**, median35%, p95 82.5%; it includes benchmark startup/warmup/gaps and is not
  proof of continuous 100%. API and fixed-generation checks pass. CU objective remains active.
- Graph profiling is real replay profiling, not eager fallback. Eager startup traces generate
  per-rank variant operator plans. Replay matches every GPU kernel in order and exports actual GPU
  operator durations plus separate `gpu_layer` spans (not fake CPU layer ranges), exactly 45/token.
  Profile-only stream sync bounds each token; ordinary performance has no added sync. CPU markers
  must filter out `gpu_user_annotation` duplicates. ROCTracer can alias NCCL's generic entry-point
  label to AllGather even for AllReduce: use the HIP runtime event's actual kernel symbol and
  c10d `Collective name`, not the unreliable displayed GPU label. `eager_graph_plan()` in
  `common/operator_graph_profile.py` does this; all noncollective and physical kernel names remain strict.
  `attribute_kernels()` prefers c10d external IDs for collectives. Graph phase attribution uses bounded
  execution timestamps because replay can inherit stale capture correlation IDs.
  Prototype `profiles/glm_optimization_graph_v2` failed capture-time merge before these fixes; its
  raw traces were repaired offline using saved startup traces into `rebuilt_operator_plans`.
  It now **passes Perfetto**: 395320 events, 122611 raw GPU kernels, 5 tokens +225 GPU layer spans
  per rank. Initial manifest error remains; a fresh successful end-to-end graph capture is still
  required. New capture.json persists exact absolute capture windows before merging; re-merge can
  otherwise use the recorded per-rank `Trace` windows (explicit source), and preserves graph plans.
- Further kernel work: MoE output tile4 reuses activation decoding/scales across four outputs
  while preserving each output's lane summation. `optimization/moe_tiled_ab_v1.json`: 112 bit-exact
  comparisons pass; ~277 ->213 us (1.30x) vs grouped tile1, 5.3x vs frozen serial. C API now accepts
  an explicit tile integer; Program env `SGLANG_AMD_GLM53_MOE_TILE=1|4` (default4).
  Four-output BF16 GEMV and packed KDA q/k/v/beta/f_a/g_a (3336 outputs) use shared
  weight views (no duplicate resident weights). Stable GPU top8 uses one wave per expert and
  ranks scores with the same descending score / ascending ID order (NaNs first), retaining native
  sigmoid and weight normalization. `projection_ab_v1.json`: 60 exact checks; q_proj 84->15 us,
  LM head 1363->152 us (b1). `kda_top8_ab_v2.json`: 111 exact checks (including ties/NaN/Inf,
  8 recurrent output/conv/state updates for ranks0/7, layers0/44); top8 32.52->4.04 us,
  whole KDA 464.67->65.18 us. Both reports are under optimization/.
  Wave-uniform task IDs are explicitly scalarized with readfirstlane. FP8 GEMVs and tile4
  MoE use a shared 256-entry exact FN decode table and scalar K/64 loops. This removes costly
  vector address/scale calculations and repeated bit decoding without changing accumulation order.
  `moe_lookup_ab_v1.json`: 112 exact output/intermediate/quantization checks, nine-expert
  execution 1128->77 us (14.6x original serial; tile4-bit-decoder previously213 us).
  `lookup_projection_ab_v1.json`: 60 exact checks. `lookup_components.json`: 532 checks incl.
  native FP8 dense/quantizers; `lookup_dsa.json`: 1356 checks. CPU regression: 148 pass.
  Frozen `optimization/graph_v3_source` includes these changes. `graph_v3_fullhash` passes all
  3 original full logits SHA256 cases and clean shutdown; all16 first-replay validations pass.
  Its service/controller is running the short/steady benchmarks, API checks and a fresh graph
  profile; record is `optimization/graph_v3_server/server-process.json`. Do not start another GPU
  test until it finishes. Root has a further generic FP8 tile4 candidate, compiled but not yet
  device-tested; the frozen v3 service is unaffected. The public serving CLI now actually accepts
  `--body-graph` (the internal launch helper already did). Continue optimizing
  useful work rather than counting spins/padding or isolated HCU peaks as success.
- **v4 acceptance finished:** `optimization/graph_v4_fullhash` matches all 3 original complete
  logits SHA256 cases and shuts down cleanly. `parallel_attention_ab_v2.json`:135 exact checks
  including lengths1..4096, rows1/2/8 and padded rows. DSA projection weights are additionally
  packed at load as [8,512,256] for contiguous K loads; absorb22.9->5.7 us, value8.5->5.9 us.
  Parallel long attention separates token dots, softmax and output columns, retaining every
  original scalar summation order. Eight-token value prefetch windows hide memory latency:
  length2048 attention1589->381 us (4.17x), while lengths<=64 retain the fused short kernel
  plus no-op long kernels (~5 us overhead). `parallel_dsa_validation.json`1356 checks pass;
  `fp8_tiled_components.json`532 incl.nativeFP8 checks pass. Generic FP8 tile4 has a shape gate:
  rows*n>=4096 or K<=512; n>=1024 and n%4==0. The b1 dense gate/up1536x4096 regressed31->37 us
  with tile4, so it stays scalar. The4096x1536 down improves26.6->20.6 us.
  API/fixed-generation and **fresh end-to-end graph profile pass**, controller cleanly stopped
  the owned service. `profiles/glm_optimization_graph_v4/monokernel/perfetto-validation.json`:
  359120 events,114091 raw GPU kernels,5tokens+225GPU layers/rank, all8GPUs, HTTP/capture bounds pass.
  Bench8->32 b1/repeats12:TPOT24.437ms,40.9327tok/s(~16.6x initial);8->1024:25.722ms,38.8777tok/s.
  Default hy-smi HCU% average during the middle of the long test is29.68%, not100%.
  This is NOT yet a measured CU/wave occupancy ceiling.
- **v5 fusion work:** profile v4 shows ~4.1ms/token of unfused RMS scopes and ~1.4ms MoE SwiGLU
  GPU kernel sums (profiler overhead included; not unprofiled TPOT). `Program.rms_norm` replicates
  ATen Reduce.cuh's one-row, vector4,512-thread reduction and ROCm ascending wave-shuffle order
  for128/512/4096 widths; preserves BF16 outputs bit-for-bit. Other rows/policies use reference.
  `Program.swiglu` fuses FP32 conversion/clamp/SILU/mul/BF16 conversion. `fusions_ab_v2.json`:
  232 exact checks incl.all finite BF16 gate bit patterns; RMS20->6.35us, SwiGLU14->2.07us.
  `fused_moe_ab_v1.json`:112 exact checks; grouped nine-expert63.8us vs original1128.7us.
  `fused_dsa_validation.json`:1356 checks pass. Runtime RMS calls and all SwiGLU calls now use
  these methods, and the512-thread RMS kernel explicitly declares launch_bounds512.
  **v5 full-model acceptance FAILED; do not treat its fusions as accepted.** Frozen
  `optimization/graph_v5_source`; pipeline `optimization/accept_v5.py` completed:
  first v3 baseline128/512-token full-model hash controls (`graph_v3_longhash`), then v5 original
  3cases + both long controls (`graph_v5_fullhash`). All logits hashes differ, and512-token
  output IDs differ; service/API/profile were correctly skipped. Results/log:`graph_v5_controller.log`.
  Diagnosis `fusion_diagnosis_v1` enables fatal per-call checks against torch (eager only);
  it caught RMS mismatches on all8ranks despite232 random/exhaustive component checks passing.
  `runtime/failed-fusion-rms-*.pt` holds inputs/output pairs (rank0:3BF16 elements differ at
  width4096). Root is investigating with `glm_rms_norm_probe` and `optimization/rms_probe_*`.
  SwiGLU now has a65536-entry native-torch FP32 result table indexed by BF16 bits (256KiB/rank),
  to guarantee the installed SILU arithmetic rather than depend on exp/div lowering; LUT component
  checks pass, but full-model acceptance is pending. Root flags `SGLANG_AMD_GLM53_FUSED_RMS`,
  `_FUSED_SWIGLU` toggle controls; `_VERIFY_FUSIONS=1` saves and fails on a per-call mismatch
  outside capture. Last accepted source remains v4; no service is running.
  New controller sampling records **three distinct metrics** with per-card concurrent hy-smi calls:
  device active time (`--showhcuutil`), mean CU cycles with any resident wave (`--showcuutil`),
  and mean resident-wave occupancy (`--showwaveutil`). Default HCU% is insufficient to label all
  three as CU utilization. Headers in `/opt/hyhal/include/rocm_smi/rocm_smi.h` document the distinction.
- **v6 is accepted, v5 rounding bug fixed.** `rms_probe_v3.json`:65536 positive FP32
  inputs; DTK OCML rsqrt and the raw gfx936 instruction differ from torch on7243; computing the
  one-per-row scalar inverse in FP64 then rounding once matches all65536. All8 saved failure
  inputs now match exactly. `fusions_corrected_ab_v1.json`:233 exact checks; `fused_lookup_moe_ab_v1`
  112 and `corrected_fused_dsa`1356 pass. SwiGLU uses the native-result lookup table above.
  `graph_v6_fullhash/baseline-comparison.json`: all original3 cases AND128/512-token controls
  (5cases) match output IDs and complete logits SHA256, with fatal per-call fusion checks
  during eager graph validation. Clean shutdown;16graph/eager cache+logits validations pass.
  API/fixed generation and a fresh end-to-end **Perfetto pass**:
  `profiles/glm_optimization_graph_v6/monokernel`240080 events,74363 rawGPU kernels,
  5tokens+225GPU layer spans/rank, all8GPUs, capture/HTTP bounds pass. Graph operator plans now
  retain eager launch grid/block dimensions and copy them to matched replay operators (clearly
  labelled as startup dimensions, not a hardware CU measurement). CPU suite148 tests pass.
  Bench b1 8->32/repeats12:22.046ms,45.3682tok/s(~18.4x initial);8->1024:22.773ms,43.9121tok/s.
  Explicit concurrent hardware sampling during the long benchmark (incl.warmup/startup):
  **HCU active63.47%, CU active26.08%, wave residency5.12%**;72per-card samples. Thus high
  throughput gains do NOT imply CU saturation. No claim of a hardware/workload ceiling yet.
  The owned v6 server has been cleanly stopped.
- **v7 in progress:** fuse selected-probability gather, the same ascending8-way sum,
  divide and2.5 multiplier into one HIP kernel; retain native FP32 router GEMM/sigmoid/bias
  and exact stable top8. `router_ab_v1.json`:800 FP32 comparisons bit-exact (rows1/2/8,
  random/saturated probabilities and real layer3/43 router inputs);10.28->2.24us.
  Frozen `optimization/graph_v7_source`; `accept_v7.py` / `graph_v7_controller.log` runs
  the5 full-model hash controls, then service/bench/API/profile/Perfetto/hardware sampling.
  Do not launch concurrent GPU workloads while this pipeline runs. Next candidate (analysis only,
  NOT implemented): interleave FP8 MoE weights in four-output tiles at load so each lane loads
  a uint32 instead of four strided bytes, keeping all values/scale indices/accumulation order.
  Consider explicit packed-layout metadata and preserve the unpacked verifier controls; do not
  retain a second full resident copy of all42 MoE layers. Further throughput and useful CU
  optimization remain active; no agents, commits, foreign-process signals or shared SGLang edits.
- **v7 accepted:** all5 short/reset/128/512-token full logits-hash cases, API and fresh Perfetto
  pass; `graph_v7_fullhash`, `graph_v7_server`, `profiles/glm_optimization_graph_v7`.
  b1 8->32/repeats12:21.530ms,46.4545tok/s(~18.84x initial);8->1024:22.098ms,45.2539tok/s.
  Its service is stopped. Root now has optional FP8 expert weight interleaving, controlled by
  `SGLANG_AMD_GLM53_PACK_MOE_WEIGHTS=1` (default0). `Experts` packs directly during CPU staging,
  uses explicit packed-layout metadata in grouped_moe and unpacks individual experts for controls.
  New kernels load four output bytes as one uint32; no resident second weight copy.
  `moe_packing_ab_v1.json`:112 exact output/intermediate/quantization checks incl.CPU packing,
  ranks0/7 layers3/43; only1.3-1.7% faster than current unpacked grouped kernels (~64->63us),
  so **packing is not enabled by default**. `verify_glm53_flash_moe.py --pack-weights` now
  compares both layouts fairly, preparing control weights outside timed graphs.
  Current active GPU probe: `tools/benchmark_glm53_flash_collectives.py`, output
  `optimization/collectives_v2` (log `collectives_v2.log`), standalone TP8 BF16 4096-element
  allreduce graphs with channel-count controls, exact output checks vs default and raw kernel
  launch dimensions. Do not launch another GPU job until it finishes. The initial `collectives_v1`
  timed out because only rank0 entered the final profiled allreduce; its own process group was
  stopped by the timeout handler. Fixed by participating on all8ranks. This is a measurement
  probe, not a model/collective configuration change; any faster arm still needs full-model hash,
  serving and profile acceptance before adoption. Useful CU objective remains active.
- **Collective probes finished (no configuration change adopted).** `collectives_v2` default
  28.34us, channels1 38.01,channels2 32.58,channels8 28.98,channels16 29.48; all32 random BF16
  output vectors match default on all8ranks. Requested8/16 still launch4blocks;1/2 launch1/2.
  `collectives_v3`: default29.13us vs same-stream PyNccl28.84us, exact outputs, clean shutdown.
  Neither channel tuning nor replacing the communicator earns a meaningful speedup, so model
  collectives remain unchanged. `parallelism_v7.json` uses actual decode kernel durations and
  startup grid dimensions: current decomposition's time-weighted CU upper bound48.2-49.4%,
  with zero adjacent kernel overlap. This includes profiler overhead and is NOT an absolute
  hardware/workload ceiling. Many1/4/8-block stages explain low occupancy without proving no
  further optimization is possible. Do not mark the goal complete based on this bound.
- **v8 accepted:** enable exact fused RMS for the real DSA width1536 (previously fell back).
  ATen uses256threads here; mean's1/1536 multiplier is the exact host-rounded FP32 constant.
  Cache FP32 index norm/bias/APE constants at load. `dsa_norm_ab_v1`297 exact checks;
  width1536 RMS23.69->5.44us. `cached_dsa`1356 checks. All5 full-model hashes, API, Perfetto pass.
  Short8->32:21.050ms,47.5162tok/s; long8->1024:22.106ms,45.2372tok/s. Service stopped.
- **v9 accepted:** `pack_output_projections()` packs same-input output matrices and aligned
  FP8 scales; old weight fields become storage-sharing views, with no resident duplicate.
  DSA q_a1536 +kv_a512 share one FP8 projection/activation quantizer; BF16 index key128 +gate128
  share one projection. First3 dense layers pack gate/up. `projection_packing_ab_v1`:180
  real-weight exact comparisons rows1/2/8,rank0/7,layer3/43 +dense0. DSA q_a+kv_a53.6->36.3us,
  index key+gate31.1->15.6us,dense gate+up70.7->52.4us. `packed_projection_dsa`1356 pass;
  CPU packing tests check scale boundaries and shared storage. All5 full-model hashes, API,
  and fresh Perfetto pass. Short20.519ms,48.7437tok/s(~19.77x initial);long21.347ms,46.8457tok/s.
  Concurrent long-run HCU65.06%,CU30.71%,wave5.94%. Owned v9 service stopped.
- **v10 accepted:** mHC exact lane sums now have load-lookahead templates8/16/32/64, preserving
  every scalar addition. `hc_prefetch_ab_v1`:648 exact mixed/post/comb comparisons vs the accepted
  v8 binary,rows1/2/8,rank0/7,layers0/3/43. Lookahead16 reduces mHC pre21.9->17.7us;32/64 regress
  to63/65us, so default is16. Env `SGLANG_AMD_GLM53_HC_PREFETCH` retains explicit controls.
  CPU-only resource build: `hc_prefetch_v1/resources.hsaco` (compile log same dir).
  Frozen `optimization/graph_v10_source`; `accept_v10.py` passed five full-model hashes,
  API checks and fresh Perfetto validation. Short8->32,b1:19.861ms,50.3549tok/s;
  long8->1024:20.832ms,48.0028tok/s. Concurrent long-run HCU65.706%,CU30.914%,
  wave5.423%. Offline v10 decode profile (rank0, position4) contains1542 operator
  kernels totaling19.028ms serial GPU time. Of the1541 with known launch grid,
  351 one-block kernels take2.713ms and203 kernels with2-8 blocks take5.140ms;
  time-weighted `min(grid_blocks,80)/80` gives50.27% CU upper bound for this
  exact kernel decomposition, before waves, barriers and memory stalls. The
  remaining0.637ms is a collective with no grid in the merged profile. This
  is NOT an absolute batch1 hardware ceiling. Owned v10 service stopped.
  CPU suite:150 passed.
- User answered the workload question: prioritize **batch1 single-request latency**. Keep
  default adapter constraints intact. Multi-request runtime/serving is analysis only.
- KDA split value-row experiment (default off, `SGLANG_AMD_GLM53_KDA_VALUE_TILE=4|8|16`):
  all111 exact module checks passed, but whole KDA took67.12/70.55/68.06us vs accepted
  ~65.18us. Do not enable. Physical transposed recurrent state in one launch
  (`kda_transposed_v1.json`) passed111 exact module checks, but whole KDA took
  122.04us vs ~65.18us. Re-reading coalesced state for the second pass removed
  all register spills (80 VGPR/34 SGPR), yet was too slow. The candidate was
  removed from the working source; keep the accepted KDA layout. After removal,
  `kda_after_revert_v1.json` passed111 exact checks and measured65.28us.
- Optional router bias folding (`SGLANG_AMD_GLM53_ROUTER_FUSED_BIAS=1`, default off)
  computes `probability+bias` inside the stable top-8 rank kernel, saving one
  separate GPU add. It compiles with10 VGPR/26 SGPR and no spills;
  `router_bias_v1.json` passed800 real/random FP32 routing comparisons on free
  card2 (ranked IDs exact against Torch stable sort; expert weights bit-equal).
  Score-add+top8 GPU time6.00->4.19us. Full-model hash/bench/profile acceptance
  remains pending until all eight GPUs are idle. The source defaults off.
- Optional router sigmoid folding (`SGLANG_AMD_GLM53_ROUTER_FUSED_SIGMOID=1`, default
  off) ranks from FP32 logits by applying HIP sigmoid and bias inside the top-8
  kernel, then applies sigmoid to the selected8 logits in the weight-normalize
  kernel. Device probe compared393216 FP32 values including every BF16 encoding
  and found zero bit mismatches against Torch sigmoid (`router_sigmoid_probe.json`).
  `router_sigmoid_v1.json` passed800 random/real-weight routing comparisons,
  including exact top8 IDs and FP32 expert weights. Whole selection+weight path
  10.075->7.250us on one card. Frozen `graph_v12_source` and `accept_v12.py`
  enable both router flags and will run five full-model hashes, b1 benchmarks,
  API checks and fresh Perfetto after a stable60-second all-eight-card idle gate.
  A20-minute idle watcher found no such window; at the end all eight cards
  showed10% VRAM used by other work. `graph_v12_fullhash` does not exist yet;
  rerun `accept_v12.py` once the GPUs are genuinely free. These flags remain
  default off until that acceptance completes.
- Further TP8 collective probe prepared, NOT run: `benchmark_glm53_flash_collectives.py
  --arms default qwen_peer` compares the existing Qwen gfx936 IPC peer reducer
  on32 BF16 4096-element inputs against RCCL, including bit equality and
  capture/replay time. This is an independent probe only; no GLM model path
  uses that reducer. Run only after all eight GPUs meet the idle gate.
- mHC finish+mix fusion (`hc_finish_mix_v1` vs `hc_finish_mix_control`) passed
  648 exact real-weight comparisons, but the b1 prefetch16 device time regressed
  17.73->22.75us on card2. The single-block mix work outweighed one fewer
  launch. Candidate removed; the accepted three-kernel mHC pre remains.
- Next work: establish the native GLM model/prefill path and same-state native shadow
  checks before performance work. Owned-cache serving does not replace native-vs-mono
  acceptance. MTP and vision remain pending; owned-body graph replay is validated above.
  Dynamic-FP8 dense components now pass, but native fused MoE and
  whole-model FP8 accuracy acceptance remain pending.
- **1M-context owned service (2026-12-02):** The original checkpoint advertises
  `max_position_embeddings=1048576`; `launch_api.sh --model glm --mode mono --mtp off`
  and the serving adapter now default to that limit. The single-request DSA cache
  stores one physical request slot (logical slot 0 is reserved/aliased), and the
  SGLang MLA token pool is a one-page no-op because DSA/KDA use their own caches.
  This avoids duplicate 1M-token storage; live TP8 startup with graph allocates
  ~49.44 GiB per rank, leaving ~10.6 GiB per rank on the idle 64-GiB cards.
  Graph replays positions 0..2047, then uses dynamic eager selection; snapshots
  copy only live cache slices. GPU boundary tests actually wrote/scored/selected/
  attended at position 1048575 with the full 262144-pool score width; compact
  vs ordinary DSA cache was bit-exact at short and transition positions.
  `production_1m_api_validation.json` passes generate/reset, queued clients,
  100-token chunked prefill, SSE/chat and rejection checks. A live 2052-token
  input crossed the graph/eager boundary and completed. The full 1M-token
  prefill was NOT run: prefill still serially replays token steps and is too
  slow for practical maximum-context production traffic. The current adapter
  remains batch 1, text-only, with no native SGLang GLM path, MTP or vision.
  `bench_results/glm_1m_eager_active_pools` gave 83.33 ms TPOT/12.00 tok/s
  for 8->8 b1; `bench_results/glm_1m_graph_short` gave 20.05 ms TPOT/
  49.88 tok/s with the graph. These are short-context single-request numbers.
  The 98 targeted CPU regression checks pass after updating bench's 1M cap;
  `long_context_compile.json`, `long_context_dsa_device.json` (342 checks)
  and `long_context_boundary_device.json` hold the device evidence.
- **1M graph profile / Qwen scheduling (2026-12-02):** An attached 4->2 b1
  GLM capture at `profiles/glm_1m_graph_validated/monokernel` passed the real
  Perfetto import/query: 8 ranks x 5 token steps x 45 layers, all graph
  replays, 62256 correlated GPU-operator spans and 2 client tokens. The
  profiler-enabled service was stopped; restart without `--profile` for the
  ordinary API. The saved Qwen 512->8 b1 graph profile
  `profiles/qwen_current_schedule_512_8_b1/monokernel` supplies an 8-rank
  actual-kernel timeline (`operator_schedule_step16.html`): TP0's 99 fused
  kernels span 18.987 ms with 0.129 ms between those kernels; auxiliary GPU
  kernels are excluded from this figure. `post_attention` sums to 11.175 ms.
  A fresh device-stage capture `profiles/qwen_current_stages_512_4_b1`
  supplies `post_stages_occurrence1.html` (48 layers, real barrier-to-barrier
  stage durations). Its TP0 median post kernel is 257.60 us under stage
  instrumentation; top-10 selection is the largest stage at 36.24 us.
  A ten-lane parallel-exp router experiment produced identical 4 output IDs
  and passed 1536 independent route rows, but top-10 median was only
  36.24->35.84 us with other stage timing variation, so the candidate was
  reverted. Both full Qwen profiles passed real Perfetto validation after
  `validate_serving_profile.py` began applying capture-window checks to Qwen
  as well as GLM; 135 targeted CPU tests pass. This profile work does not
  establish Qwen native accuracy or a Qwen speed improvement. The ordinary
  GLM 1M graph service was restored at `http://127.0.0.1:30253/v1` (PID
  897707, `serving_20261201_172456/server.log`); `/health` and `/v1/models`
  are HTTP 200, and a 64-token OpenAI chat request returned `2`. It was
  launched without `--profile` and remains running at this writing.
- **Qwen graph operator-gap audit (2026-12-02).** Fresh 64->3 b1
  captures `profiles/qwen_gap_64_3_graph_baseline/monokernel` and
  `profiles/qwen_gap_64_3_graph_cached_lengths/monokernel` cover 8 ranks x 2
  decode steps. Of the 99 fused kernels per step, 12 `post_attention` ->
  `qsa_attention` pairs had a 4.8–5.3 us interval (median 5.12 us); each
  interval was occupied by a PyTorch int64->int32 copy kernel from the
  repeated `batch.seq_lens.to(torch.int32)` in every QSA layer. It was not
  true device idle. `FlashRuntime` now converts lazily once per forward and
  shares the int32 tensor across QSA layers; the direct graph/eager reference
  resets/restores this cache too. Across 16 rank-step samples, median copy
  kernels per step went 13 -> 2, sum copy duration 66.39 -> 10.24 us,
  12 post->QSA intervals 5.12 -> ~0.001 us, and fused-to-fused interval sum
  125.06 -> 67.14 us. The true idle inside those intervals remained ~0.12 us;
  most remaining interval time is auxiliary work at entry/tail. The profile
  GPU fused span median changed 19.133 -> 19.032 ms, but this is profiled
  timing, not a throughput claim. Comparison data:
  `profiles/qwen_gap_64_3_comparison.json`; `plot_qwen_operator_schedule.py`
  now draws auxiliary kernels and reports their occupancy separately from
  true idle (`operator_schedule_step11.html` in each capture).
  Both captures generated identical IDs `[11,30941,1141]`, and graph vs eager
  logits and every state tensor were bit-equal. Both retained the known
  non-reproducible native full-model shadow failure; it is not caused by the
  dtype conversion. The modified saved trace passed real Perfetto import
  (`perfetto-validation.json`, 33152 GPU kernels); 99 targeted unit tests
  pass. No-profile 512->64 b1 graph benchmark
  `bench_results/qwen_qsa_lengths_cached_512_64_graph` completed 3 repeats,
  189 decode steps, `serving_shadow_passed`, mean 45.04 tok/s. Cards 0–1
  held 10% external VRAM; this result does not establish a throughput gain
  against the earlier 45.72 tok/s clean-card run. Its service exited.
- **Qwen benchmark configuration check (2026-12-02):** A user invocation of
  `bench_flash_next.py --mode mono --batch-size 1 --input-len 512
  --output-len 64 --repeats 3 --warmups 1` measured 39.06 decode tok/s;
  its saved arguments show `graph=false`. This is eager execution, while the
  old ~46-47 tok/s cases used `--graph`; the five compiled Qwen source and
  binary hashes in the user's eager report match the old default graph
  report exactly. A new same-workload `--graph` run under the current code,
  `bench_results/20261202_083546_qwen_mono_graph_b1_512-64_r3`, measured
  46.34/46.04/46.05, mean **46.14 decode tok/s** (TPOT 21.67 ms), matching
  the old default 46.25 tok/s. The 47.33 figure was a separate experimental
  folded-normalize/router-guard-off build. There is no demonstrated Qwen
  kernel regression; `--graph` is required for the comparable production
  decode measurement. Earlier "service remains running" notes are historical;
  check live state before depending on a PID.
- Same source/binary hashes across the Nov-30 default graph benchmark and both
  Dec-02 graph runs. The user's second 3-repeat run averaged 45.72 tok/s,
  0.53 below the old 46.25. A 12-repeat run after the 306-GiB `/dev/shm`
  cleanup (`bench_results/20261202_qwen_graph_variance_b1_512-64_r12`)
  averaged 45.97, median **46.29** tok/s versus old median **46.33**.
  Repeats 4/5 temporarily fell to 44.93/44.21 and later repeats recovered
  to 46.3-46.7; repeat 4 contains one 51.74-ms inter-token gap. This does
  not establish a sustained kernel regression. The `/dev/shm` cleanup may
  have overlapped the user's 3-repeat timing window, but its causal role is
  unproven. Do not disable the router guard to chase this small variance.

- **Qwen TP8 `/dev/shm` cache (2026-12-02).** `tools/qwen_tp8_cache.py` selects SGLang's
  `presharded` loader only when a complete cache manifest matches the original
  config/index hashes and all 131 source shard inode/size/mtime records. The
  original checkpoint stays at `.../Qwen--Qwen3.8-Flash-Next/snapshots/master`
  and was unchanged by the build and validation. Cache root:
  `/dev/shm/monokernel-qwen38-flash-next-tp8`; target has 80 rank/common
  safetensors files (354975000910 bytes), MTP draft has 16 (5388962776 bytes).
  All 96 files passed safetensors header/key checks against SGLang's dump plan.
  `launch_api.sh`, `launch_qwen_flash_next.sh` (bench/profile) and the legacy
  API launcher automatically prefer this cache; a missing, incomplete, or
  source-mismatched cache falls back to original weights. Both target and
  draft cache roots are in `/dev/shm`; no shared SGLang source was edited.
  Build/revalidate with `python3 tools/prepare_qwen_tp8_cache.py`; if a changed
  source is detected, use a new `--root` instead of relabeling old cache files.
  The preparation tool uses `launch_api.sh --build-qwen-cache` internally to
  select SGLang's presharded loader, then publishes the checked manifest.
  Twenty launcher/cache CPU tests pass.
- Actual TP8 native, MTP-off original/cache greedy check returned identical
  IDs `[20,13,22,22]`. Original rank-0 weight load was 194.27 s and the
  server's tokenizer-to-ready time 236.68 s; cached rank-0 load was 19.50 s
  (slowest rank 32.11 s) and ready time 74.48 s. Reports/logs are under
  `monokernel_reports/qwen_tp8_cache_prepare/`. Native MTP-on startup loaded
  both target and draft from `/dev/shm` on all eight ranks and became healthy;
  its logged target/draft weight-load times were 14.83/0.42 s. The initial
  mono MTP-on warmup exposed an installed SGLang QSA access to missing
  `EagleDraftExtendInput.draft_token_num`; the repo-local 0.5.18 compatibility
  hook now aliases that field to `num_tokens_per_req` for Qwen4Exp. Native
  MTP-on generation then completed on both original and cached weights.
  With fixed seed 42 and three repeated 3->4 requests, cached MTP produced
  `[16,9,24,16]`, `[16,9,24,15]`, `[16,9,24,15]`; original MTP produced
  `[16,9,24,15]`, `[16,9,24,15]`, `[20,13,22,19]`. Thus MTP output is not
  deterministic even on the original path; this short comparison does not
  establish full MTP accuracy. A separate mono eager no-MTP check on original
  weights failed the QSA `[3,1]` position contract with strides `(4096,1)`.
  Preparation and validation services exited and released ports 30171-30173.
- **Qwen mono concurrent HIP builds (2026-12-08).** The initial change
  moved the five gfx936 builds to a TP0 thread pool bounded by its CPU
  affinity. The other ranks wait before loading. Each library uses its
  original cache key, file lock and manifest format. Startup logs show one start and finish
  per build, with compiler output in the per-library `compile.log`.
  The matched TP8 BF16 eager batch-1 512→64 runs started with all eight
  cards idle. Cold build wall time fell from 584 to 130 s and launch to
  SGLang's ready log fell from 688 to 304 s. All five binaries had identical
  SHA256 hashes. The concurrent run passed startup validation and serving
  shadow on all eight ranks, completed all three measured requests and
  audited 189 mono decode steps. Unit tests passed 108 with five skips.
  Existing sequential cache entries also passed the reuse check.
  Evidence in `bench_results/20261208_104314_qwen_mono_eager_b1_512-64_r3/`
  and `bench_results/20261208_105507_qwen_mono_eager_b1_512-64_r3/`.
  The follow-up starts the build pool in the server process before it
  launches the TP workers. TP0 checks the same cache entries after loading
  weights and waits on any compilation in progress. The TP8 Graph cold run
  started all five builds 37 s before checkpoint loading and overlapped the
  full 14 s load window. The binaries match the eager build by SHA256 and
  all eight ranks passed graph/eager equality and serving shadow. Three
  requests completed with 189 mono decode steps. All 139 targeted CPU tests
  passed. Evidence in `bench_results/20261208_111431_qwen_mono_graph_b1_512-64_r3/`.
- **Qwen mono MRoPE graph startup fix (2026-12-03).** SGLang captures
  batch 1 with a `[3,1]` slice of its `[3,2]` MRoPE graph buffer, so the
  slice retains strides `(2,1)`. QSA now accepts contiguous tokens per
  axis and passes the view's outer stride to the existing HIP ABI. This
  also handles the wider eager buffer and removes the verify-only copy.
  The full-checkpoint TP8 `launch_api.sh --mode mono --mtp off` run at
  the default 262,144 context captured batches 1/2 and served requests
  at both sizes. Graph and eager mono logits and state matched on every
  rank. Native shadow passed at batch 1 and failed at batch 2 with a
  non-reproducible native reference, while both argmax IDs agreed.
  The serving QSA binary passed 4,032 bitwise comparisons across 112
  real-weight contiguous/strided MRoPE cases (layers 3/47, rank 0/7
  shards, both KV layouts, eager/graph, decode rows 1/2 and verify rows
  4/8). Targeted CPU tests passed 154. Evidence in
  `monokernel_reports/qwen_mrope_graph_20261203.b7mf71zb/`.
- **Qwen cache variant repair (2026-12-02).** `bench_flash_next.py` starts
  `launch_qwen_flash_next.sh` with `--language-model-only`, whereas the first
  cache build used the full Qwen model. SGLang gave these different structural
  signatures (`1a2697c6ae30f7e4` text, `dd3ef56a24206f9c` full) and tried
  to dump a second ~330 GiB cache. The 2026-12-02 12:38 benchmark failed at
  ~156 GiB of that dump with `No space left on device`. All 8 text rank plans
  have identical stored tensor hashes and extra-tensor flags to the full plan;
  the 333 omitted names per rank are all `visual.*`. Saved the text plan at
  `monokernel_reports/qwen_tp8_cache_prepare/bench_text_plan_original.json`,
  removed only the failed incomplete directory, and derived the text cache
  using 80 hard links to full cache files. Both variants have their own
  `checksum.json` and READY; their shared files occupy one inode each.
  `tools/qwen_tp8_cache.py` now requires the matching full/text variant before
  selecting `presharded`, so a missing text variant falls back to original
  loading instead of silently starting another dump. The legacy API launcher
  no longer passes two conflicting `--model-loader-extra-config` flags.
  Readiness passes for both variants and MTP draft; all 4,044 unique text
  file/key references are in safetensors headers. The incomplete dump cleanup
  restored `/dev/shm` free space from 13 to 169 GiB. Launcher unit suite:
  21 passed. The user's batch-1 512->64 graph benchmark then completed at
  `bench_results/20261202_125659_qwen_mono_graph_b1_512-64_r3` using the
  repaired text cache on all 8 ranks: `complete=true`, mono decode-step audit
  189, serving shadow passed, three samples 44.53/44.44/46.27 tok/s (mean
  45.08). The service exited and `/dev/shm` remained at 169 GiB free. This
  run used `--allow-busy-gpus` and disabled SGLang's TP memory-balance check
  under the user's prior shared-GPU authorization; an external job held cards
  0–3 at 14% VRAM / 80% compute. Treat it as functional startup/correctness
  validation, not a clean performance comparison.

- **Qwen router-window investigation (2026-12-02).** The `router K2 dots`
  label is post_attention barrier 39, including router FP32 half-K dots,
  the full-K shared-expert gate and round-2 inject dots. At b1 the router's
  64 waves occupy blocks 0..15 under the contiguous mapping; shared gate
  uses block 16 and inject uses blocks 76..79. This is a task-count
  observation, not measured CU utilization or proof of the critical path.
  `monokernel_reports/qwen_router_window_20261202/probe.py` tests spreading
  waves across CUs (also reserving inject blocks), and depth-4 prefetch for
  shared gate / router, without changing split-K or the MMAC addition order.
  Its isolated physical-card-4 eager comparison passed 40 cases with original
  layer 0/33 weights and rows 1/2/4/8: FP32 router halves and shared/inject
  gates are bit-equal, with nonzero baseline outputs (`correctness.json`).
  Initial timing was INVALID: a cached default stream left graph captures
  empty (`invalid-capture-stream.json`). The probe now uses the current
  capture stream and poisons outputs to reject empty graph replays. The
  corrected timing run was blocked by another TP8 benchmark occupying all
  cards; that foreign job was left alone. No performance result or runtime
  kernel change is accepted. Related CPU regression: 106 passed.
- **Qwen router-window implementation (2026-12-02, subsequent request).**
  `kernel.cpp` now spreads the K2 router waves across CUs at decode rows 1/2
  and uses per-call depth-4 prefetch for the full-K shared-expert gate.
  Other GEMV calls retain default depth 2; rows 4/8 retain their original
  wave mapping. Split-K, MMAC operand/addition order, FP32 partial layout,
  BF16 rounding, tie guard, ABI, buffers and barrier sequence are unchanged.
  The selected `scatter4_all` candidate passed **384 complete TP8 cases /
  6144 raw-bit tensor comparisons**, original layer 0/33 weight slices,
  all eight ranks, rows 1/2/4/8, eager and graph, three evolving inputs each.
  Outputs and all 15 compared intermediate tensors (including route IDs,
  FP32 route weights and shared/inject gates) are bit-equal to the original
  kernel. Graph execution counters must advance, rejecting empty captures.
  This preserves the old kernel; it does not establish native full-model
  accuracy. CPU regression after the edit: **114 passed**.
  `tools/verify_flash_next_router_window.py` is the TP8 A/B verifier;
  `--replicated-peers` is explicitly a single-card compiler diagnostic,
  aliases the eight peer pointers, and proves no TP8 transport behavior.
- Accepted device-stage evidence: `monokernel_reports/qwen_router_window_20261202/`
  `acceptance.json` and `final-tp8-ab/`. Median barrier-33-release to
  barrier-39-release time, across eight ranks and layers 0/33, with 48
  interleaved graph samples per variant/rank/layer: rows 1 **22.48->19.28us
  (-14.2%)**, rows 2 **22.08->18.24us (-17.4%)**, rows 4 **24.96->22.08us**,
  rows 8 **42.24->39.44us**. These are whole-grid router/shared-gate/inject
  stage windows, not whole-kernel time or TPOT. The verifier's historical
  `post_us` field ends at barrier 48 and excludes the final inject add.
  Compiler: post 167->219 VGPR, occupancy remains one wave/SIMD, no VGPR
  spill; existing 40 SGPR spills and 16036-byte LDS allocation unchanged.
  The hot isolated window's ~50% result did not survive integration and
  must not be quoted as a serving gain. Separate gate CUs, pure spreading,
  depth 8 and an LDS-staged gate were measured and not selected.
- This round's clean baseline `bench_results/qwen_router_window_baseline_20261202`
  passed graph/eager identity and all 48-layer startup checks; 512->64,
  b1/b2, six timed repeats: 22.108/33.069ms mean TPOT, 45.249/52.152 tok/s.
  B1 serving shadow passed; B2 retained the known non-reproducible native
  reference failure. The first optimized launch (`qwen_router_window_optimized_20261202`)
  failed before model load: external card-0 VRAM appeared after the idle
  gate, giving 53.740 vs 60.012GiB free in SGLang's TP balance check.
  That owned process group exited. After 30 seconds of stable all-card idle,
  `bench_results/qwen_router_window_optimized_retry_20261202` completed
  with the normal gates and no busy override. All eight ranks pass the
  96 post / 72 GDN startup cases and both batch-size graph/eager checks
  (logits nrmse 0, every state tensor bit-equal). Each timed case audits
  exactly 378 decode forwards. Observed b1/b2 TPOT was 21.807/31.179ms,
  decode throughput 45.871/55.848 tok/s. **These are not clean causal gains:**
  external occupancy returned during the run on cards 0/1 (85% VRAM vs
  75% on the other six, 10% remaining after owned shutdown). The GPU monitor
  `optimized-gpu-samples.json` retains 42 samples. Retain the device-stage
  claim; a clean end-to-end improvement is still unproven. B1 serving shadow
  passes; B2 retains the known non-reproducible native reference failure.
  The owned benchmark service PID 1775430 and its workers exited; no task
  service is left running. Original weights and shared SGLang are unchanged.
  All five production translation units compile with GPU visibility masked
  (`production-compile/manifest.json`). Source/compiler/binary manifests,
  raw marks and rejected candidates remain in the report directory.
- **Real CU-profile tail diagnosis (2026-12-02 Asia/Shanghai).** User capture
  `profiles/20261202_160945_monokernel_graph_monoonly_cu_512-64_b1_csteps2/monokernel`
  matches the current kernel source hash. All 8 ranks x 2 steps x 48 layers
  (**768 router windows**) finish stage 39 last at **block 64**. At batch 1,
  block 0..63 each execute one router half-K tile (K=1280); block 64 executes
  the single full-K shared-expert gate (K=2560); blocks 76..79 execute the
  inject dots. CU compute-span medians across this capture are **9.60us
  router / 17.76us shared gate / 3.84us inject / 1.76us idle-block overhead**.
  The shared gate finishes ~7.4..8.2us after the last router tile (per-rank
  median); the earliest-start to last-arrival window is ~17.8..18.4us.
  Block 64 visits four distinct physical CUs per rank across these launches,
  so the persistent tail follows its task, not one fixed physical CU.
  Report `monokernel_reports/qwen_router_window_20261202/real-profile-tail.json`.
  The `gdn: router K2 dots` label is the post kernel's mixed task window;
  its long block is the shared gate, which has no K split. Further tail
  optimization should target this dot; its FP32 output is consumed by the
  shared-expert sigmoid, so parallel reductions require fresh numerical
  validation. This diagnosis makes no further runtime change.
- **Shared-gate tail optimized (2026-12-02 Asia/Shanghai).** Decode rows 1/2
  now reserve one shared-gate block per row and stage paired BF16 weight/input
  vectors in packed LDS using all 256 threads. `shared_gate_packed` reads both
  MMAC operands with one 128-bit LDS read and uses the original ascending
  full-K accumulator. Unused MMAC tile rows/columns are replicated; the
  consumed scalar's operands/order and FP32 result are unchanged. There is
  no new kernel, global barrier, buffer ABI or reduction policy. At b1,
  router blocks remain 0..63, shared gate moves 64->75, inject stays 76..79.
  At b2 the router uses the lower 70 blocks and shared gates use 70/71.
  Rows 4/8 keep the former global-memory gate and task mapping.
- Packed LDS passed **384 complete TP8 cases / 6144 raw-bit comparisons**
  against the immediately preceding kernel (all ranks, layers 0/33, rows
  1/2/4/8, eager/graph, three changing inputs). Every tensor, including the
  FP32 shared-gate output, is bit-equal. A separate **9760-row scalar check**
  covers all 48 layers' real gate weights, six input scales, every basis
  column on layers 0/33, and signed zeros. All packed outputs are bit-equal;
  no numerical tolerance was relaxed. CPU regression: **114 passed**.
  Compiler: 225 VGPR, 0 VGPR spills, existing 40 SGPR spills; LDS grows
  16036->26276 bytes, cooperative occupancy remains one wave/SIMD.
  Complete-post A/B median router window b1 **19.20->11.36us**, b2
  **18.40->13.92us**. Rows 4/8 measured 22.08->22.24 and 39.36->39.52us.
  K2/K4 shared-gate reduction candidates changed FP32 gates in 4004/4094
  scalar probes, so were not selected; no full-model claim is made for them.
  An exact global-load/shuffle candidate was slower; packed LDS was selected.
- **Real-profile acceptance:** `profiles/qwen_shared_gate_packed_512_64_b1_csteps2/monokernel`,
  same 512->64 b1 graph / 2 CU steps as the user's capture. Across all 768
  windows, shared-gate CU compute median **17.76->8.80us**; router stays
  **9.60us**. The shared gate is last in **0/768** windows (previously
  768/768); it now finishes ~0.96..1.28us before the final router block.
  Median of rank medians for earliest stage start -> last barrier arrival
  **18.16->10.28us**. These spans exclude barrier release overhead and are
  not request TPOT. Real Perfetto v59.1 import/query passes: 61440 router
  CU spans, 8 processes, 640 CU tracks, no negative CU duration or unexpected
  health error; the known overlapping-complete-event spill is retained.
  All 8 ranks pass 96 post / 72 GDN startup cases and graph/eager logits
  and state identity. All 64 output IDs match the user's preceding profile.
  This run's full-model native shadow is marked failed
  with `reference_reproducible=false` / `discriminating=false`; it is not
  native-model accuracy acceptance, despite the exact kernel A/B checks.
  Owned service PID 1839385 exited; all 8 cards were idle at final check.
  Reports and frozen candidates: `monokernel_reports/qwen_shared_gate_20261202/`;
  its older `_20261203` path is retained as a symlink for frozen compiler
  commands. The final comment-only cleanup matches the profile's C++ tokens;
  both source hashes are recorded in `acceptance.json`.

```bash
python3 tools/verify_glm53_flash_gfx936.py --inspect-only   # CPU: full target header audit
python3 tools/verify_glm53_flash_gfx936.py --compile-only   # no GPU allocation; includes codec check
OMP_NUM_THREADS=4 python3 tools/verify_glm53_flash_gfx936.py # CPU real-weight component smoke
python3 tools/verify_glm53_flash_gfx936.py --device cuda:0  # only once all cards are free
python3 tools/verify_glm53_flash_gfx936.py --device cuda:0 --activation-quantization fp8 --native-fp8
python3 tools/verify_glm53_flash_dsa.py --device cuda:0     # full DSA/cache boundary matrix
python3 tools/run_glm53_flash_gfx936.py --stage-weights-dir /dev/shm --prompt '1+1=' --max-new-tokens 8 # TP8; ~306 GiB host staging
python3 tools/run_glm53_flash_gfx936.py --stage-weights-dir /dev/shm --activation-quantization fp8 --chat --verify-reset --prompt '只回答结果：1+1等于几？' --max-new-tokens 64
python3 tools/serve_glm53_flash_gfx936.py --port 30253 # starts a service; default ctx1048576, TP8, single request eager
python3 tools/verify_glm53_flash_serving.py --url http://127.0.0.1:30253 --output <run>/api-validation.json
python3 bench_flash_next.py --model glm --mode mono --url http://127.0.0.1:30253 --batch-size 1 --input-len 16 80 --output-len 8 --repeats 1
```

## Machine and environment

- 8 × gfx936 (80 CU, 64 GiB each). Check with `hy-smi` (compute % is column 7, VRAM % column 6; `hy-smi --showuse`
  for compute alone). **The GPUs are shared**: other users' jobs appear as KFD PIDs under
  `/sys/class/kfd/kfd/proc/` that are not visible in `/proc`. Never kill processes you did not start; if a card
  is occupied, report it and wait. **One busy card stalls everything**: every layer does two TP8 all-reduces, so
  a job saturating card 0 alone drops the whole server to ~0.26 tok/s while the other seven GPUs sit idle in
  their barriers (looks like a hang with no load). `bench_flash_next.py` samples hy-smi first and refuses to
  start unless every card is below 5% VRAM / 10% compute (`--allow-busy-gpus` to override; it records
  `gpu_usage_before`/`_after` in `results.json`). Same gate in `tools/profile_flash_next_serving.py`; the shared
  helper is `sgl_amd_mono/common/gpus.py`.
- SGLang `0.5.18+dtk2604…` (installed under `/usr/local/lib/python3.10/dist-packages/sglang`, do not
  edit it), Torch `2.11.0+dtk2604`, DTK HIP compiler at `/opt/dtk/bin/hipcc`.
  **This install is no longer pristine (noticed 2026-11-19).** `srt/layers/attention/qwen_sparse_attn_backend.py`
  was edited in place on 2026-11-19 08:23 (89546 → 89764 bytes; every other file in that directory still has the
  2026-09-21 install mtime), and `native_sources.json` was repinned from `e889f26a…` to `da3a76ac…` to match.
  `e889f26a…` is the hash pip recorded at install time, so the old pin was the shipped file and the new pin only
  exists on this machine: `tools/source_status.py --verify` passes here but will fail on a clean install, and
  anything that depends on the edit will not reproduce there. The original is not recoverable locally (no wheel
  in the pip cache), so the edit is undocumented. Prefer working around SGLang bugs in the plugin, as commit
  `a9ecb7e` did, and if the install must be patched, keep the patch in the repo.
- Model: `/public/home/panyq/yiny/modelscope/models/Qwen--Qwen3.8-Flash-Next/snapshots/master`
  (≈335 GiB BF16, 48 layers = 36 GDN + 12 QSA, 512 experts top-10, HC, PLE). Loading takes ~4–5 min.
- Git branch `local/sglang-0.5.18-gfx936`; upstream base pinned in `UPSTREAM.lock.json`.
  Do not commit unless the user asks.
- Install (editable): `python -m pip install --no-deps --no-build-isolation -e . -e compat/sglang0518`

## Layout

| Path | What |
|---|---|
| `bench_flash_next.py` | **The** benchmark entry: `--model qwen|glm`, `--mode native|mono` (default model qwen). GLM currently attaches via `--url`; measures TTFT/TPOT/E2E/prefill/throughput. Torch operator profiles support both models |
| `launch_qwen_flash_next.sh` | Native BF16 server, base flags for every Flash-Next run (BF16 KV, Triton attn/MoE, page 64, ctx 4096, chunked prefill 256, overlap/radix off); `bench_flash_next.py --context-length` appends an override |
| `launch_qwen_flash_next_monokernel.sh` | Same + `SGLANG_AMD_FLASH_NEXT_0518=1` (mono decode) |
| `launch_qwen_flash_next_monokernel_graph.sh` | Mono + decode graph for batch 1/2 |
| `sgl_amd_mono/qwen38_flash_next/gfx936/` | Mono implementation: HIP C++ kernels (`kernel.cpp`, `gdn.cpp`, `qsa.cpp`, `ple.cpp`, `decode_io.cpp`), `runner.py` (runtime, shadow checks), `graph.py` (decode-graph capture/replay checks), `program.py` (hipcc build, cached by source hash under `$SGLANG_AMD_FLASH_REPORT_DIR/codegen`), `contract.py` (startup config checks), `native_sources.json` (pinned SGLang interface hashes) |
| `sgl_amd_mono/qwen38_flash_next/gfx936/{reference,accuracy_trace}.py` | Deterministic reference policy (opt-in); per-forward logits capture for native-vs-mono services (`SGLANG_AMD_FLASH_ACCURACY_TRACE_DIR`). `SGLANG_AMD_FLASH_CAPTURE_QSA_STEP` / `_LAYERS` dump QSA state on rank 2 for diagnosis |
| `compat/sglang0518/src/sgl_amd_mono_0518/flash_next.py` | SGLang 0.5.18 HookRegistry plugin: installs the runtime after `ModelRunner.initialize`, wraps decode-graph capture/execute, exposes state in `/server_info` |
| `sgl_amd_mono/qwen38_flash_next/gfx936/{stage_timing,cu_timing}.py` | Device-side timing exporters: per-barrier stages (block 0) and per-compute-unit occupancy (every block, one Perfetto row per CU) |
| `sgl_amd_mono/common/profiling.py`, `profile_trace.py` | Profile range markers (`SGLANG_AMD_PROFILE_RANGES=1`) and the 8-rank Perfetto merge. `merge_profiles(..., mono_only=True)` (CLI: `--mono-only` / `--profile-mono-only`) validates on the full traces but exports only fused kernels, device stages, `inference/` step markers and `mono/` ranges → `inference.mono_only.json.gz`, ~1% of the events (b1 512→64: 313 MB → 2.3 MB); host/frontend/client events dropped |
| `tools/profile_flash_next_serving.py` | Profile capture (`--model qwen|glm`, `--mode mono` alias for legacy `monokernel`); GLM owned-cache operators and Qwen native/mono → 8-rank Perfetto. Qwen also supports decode graphs, device stages/CU timing and hipprof |
| `tools/summarize_serving_profile.py`, `tools/validate_serving_profile.py`, `tools/profile_queries.sql` | Re-merge raw rank traces; validate a merged trace with Perfetto trace processor (`/tmp/monokernel-perfetto/linux-amd64/trace_processor_shell`, may need re-download) |
| `tools/verify_flash_next_{gdn,qsa,ple,io,hc,moe,tp8}.py` | Per-module real-weight checks; `verify_flash_next_gdn.py --verify` also covers the fused MTP verify branch |
| `tools/verify_flash_next_cu_timing.py` | Device check for the per-CU marks: runs `hc_mix` on one GPU (no model) and verifies CU placement, mark order and drops |
| `tools/verify_flash_next_rounding.cpp` | Device check for the rounding-class invariants (no model, one GPU, ~1 min): `normalize` bit-vs-1404ec7 over many random inputs, and the router tie guard vs a one-pass full-K router on tie-crowded rows. Build flags in its header |
| `tools/measure_flash_next_accept.py` | MTP accept-rate A/B: one server per `SGLANG_AMD_FLASH_HIPCC_FLAGS` set, same prompts at temperature 0, reads `avg_spec_accept_length` from `/server_info` |
| `tools/verify_flash_next_{serving,correctness,batch_accuracy,default_accuracy}.py`, `run_flash_next_accuracy_matrix.py`, `diagnose_flash_next_*` | Accuracy acceptance and diagnosis (still failing, see below) |
| `tools/source_status.py --verify` | Checks pinned SGLang interface files |
| `profiles/` | Curated Perfetto traces (git-ignored), b1 512→64: native eager, native decode-graph, mono eager |
| `bench_results/` | Output of `bench_flash_next.py` (git-ignored) |
| `monokernel_reports/` | Historical raw run data (git-ignored, 19 GiB) |
| `archive/` | 27B launch scripts and tools, superseded Flash-Next benchmark orchestration scripts, 27B benchmark data. Reference only |

## Running

```bash
# Native or mono, eager or decode graph, any lengths; prints and saves a table
python3 bench_flash_next.py --mode native --batch-size 1 --input-len 512 --output-len 64
python3 bench_flash_next.py --mode mono --graph --batch-size 1 2 --input-len 64 512 2048 --output-len 16 64 128
python3 bench_flash_next.py --mode mono --graph --profile --input-len 512 --output-len 64   # + Perfetto trace per case
python3 bench_flash_next.py --url http://127.0.0.1:30000 --mode mono --graph ...           # attach to a running server
python3 bench_flash_next.py --mode native ... -- --some-sglang-flag value                   # extra server args after --
```

Output dir (default `bench_results/<stamp>_<mode>_<graph|eager>/`): `summary.md`, `summary.csv`,
`results.json` (every request's token arrival times, server config, input SHA256), `server.log`,
`server_info.json`, `runtime/rank-*.json` (mono state), `profile/<case>/inference.perfetto.json.gz`.

Metric definitions used by the script (keep them when comparing to old data):
- TTFT: request send → first output token arrives (client side, streaming, `stream_interval=1`).
- TPOT: (last token − first token) / (output_len − 1), per request.
- E2E: request send → stream end. Prefill: server `prefill_finished_time − forward_entry_time` (needs `--enable-metrics`).
- decode tok/s: batch × (output_len − 1) / (last token of the wave − earliest first token). output tok/s: batch × output_len / wave wall time.
- Inputs are fixed random token ids (seed 42, ids in [1000, vocab−1000)); `temperature=0`, `ignore_eos`, cache flushed before every wave, cached tokens and retractions must be 0.

## Mono constraints (enforced by `contract.py` / `graph.py`)

- BF16 weights and KV, Triton attention + MoE, page 64, context ≤ 262144, decode batch 1 or 2 (a fused MTP
  verify batch is `DRAFT_TOKENS` rows per request, so up to `MAX_ROWS` = 8 rows),
  overlap schedule and radix cache off, PLE embedding on GPU. Prefill always runs native SGLang.
- **Long context (2026-11-17).** The QSA index top-k was one 1024-wide bitonic sort, which capped the
  context at 4096. It now sorts the 4-token groups in chunks of 1024 (one block per chunk) and merges
  the per-chunk best-512 lists pairwise, `log2(chunks)` rounds, barriers 416/417. The comparator is a
  total order (score descending, index ascending), so the merged top 512 equal one full sort of every
  group; `tools/verify_flash_next_qsa.py` checks exactly that (`selected_exact_topk`) rather than
  native's tie order. Cap is `QSAChunkLists = 64` chunks → `contract.QSA_CONTEXT_CAP = 262144`.
  The chunk count is chosen **on the device from the longest row of the launch**, not from the server
  context, so a short request on a long-context server costs no extra sorts or merge barriers and, at
  one chunk, runs the former single-sort code bit for bit. That also makes it correct under decode-graph
  replay, where the sequence grows between replays of one captured graph (`grid_sync` is epoch-based, so
  a per-launch barrier count is fine as long as every block agrees — they all read the same lengths).
  Buffers are still sized for the server context (`qsa_lists(context_length)` in `qsa.py`, ~1.5 MiB per
  QSA layer per rank at the cap). `index_scores` entries past the chunks a launch uses are left stale.
- **Above 512 groups the kept set may differ from native, and that is not a kernel bug.** Both sides build
  the index scores in BF16, so `index_queries` differ by ~5e-4 nrmse and scores by up to 6e-2, while at a few
  thousand groups the 512th and 513th scores can sit 1e-3 apart. Measured on `[4099, 16383]`: mono kept group
  1864, native kept 3983, whose native scores differ by 1.6e-3 — 40x below the score noise. So
  `verify_flash_next_qsa.py` now (a) always checks the kernel's selection *is* the exact top-512 of its own
  scores (`selected_exact_topk`, a total order, independent of native), (b) compares the selected set with
  native only when native's own 511/512 gap exceeds twice the score noise (`selection_unambiguous`), and
  (c) when the sets do differ at a tied cutoff, re-runs the reference on the kernel's own token list
  (`native(..., selection=...)`) so the arithmetic is still checked strictly — that moved this layer's output
  from nrmse 0.062 to 0.0015, i.e. the 6% was entirely the tie choice, not the math. Only 1 of 24 long-context
  checks needed (c); at context 4096 all 192 checks still match native's set exactly.
- Module verification runs (2026-11-17, layer 3 rank 0 unless noted, eager + graph replay, real weights):
  `--context 4096` (all layers/ranks, 192 checks), `--context 16384 --lengths 4097 16381`,
  `--context 262144 --lengths 65533 262141` — all pass. Lengths now go per row, so batch 2 covers two
  *different* lengths (`[63, 16381]`, `[16381, 63]`): the short row only reaches the multi-chunk branch when
  a longer row in the same wave pushes the chunk count above 1, which nothing tested before.
- Decode graph: `--cuda-graph-backend-decode full`, capture only bs ⊆ {1,2}, `--disable-cuda-graph-padding`,
  and `HIP_GRAPH_ACCUMULATE_DISPATCH=0` **before HIP init** (also required by the plugin for native+graph).
- Each decode step = 99 fused launches per rank (1 entry, 36 GDN, 12 QSA, 48 post-attention, 1 PLE, 1 tail).
  `/server_info` → `internal_states[*].amd_flash_next_monokernel` has `completed_decode_steps`, `executions`, `acceptance_status`.
- Always set `SGLANG_USE_FUSED_TOPK_SOFTMAX=0`: the LightOp fused top-k selects wrong experts on real routing inputs.
- **Startup weight validation flakes (2026-11-17).** `_validate_weights` can fail at a random layer with
  `reduced_moe` nrmse ~0.2 while `max_absolute_error` is ~0.003, killing every TP scheduler before the server
  is ready (exit -9). Seen at layer 18 rows=2; the same build passed on relaunch. It is the known router tie:
  the dump showed fused vs. native `mixed` differing by 3e-7 relative, `moe_same_input` at nrmse 5e-5, but
  `reduced_moe` (native MoE on *native's* mixed) 23% off — only a flipped expert does that, and native HC mix
  uses FP32 atomic split-K, so it is not reproducible. The layer output itself was fine (nrmse 0.0015).
  Just relaunch; do not relax the 0.02 threshold. Dumps land in `$SGLANG_AMD_FLASH_REPORT_DIR/failed-layer-*.pt`
  (only the ranks that finish writing before SIGQUIT are non-empty).
- Host memory: each rank stages ~45 GiB on the host while loading. Other users' jobs sometimes hold >100 GiB on
  NUMA node 0 (`/sys/devices/system/node/node0/meminfo`), so binding rank 0 to node 0 gets it OOM-killed (exit -9
  at "Multi-thread loading shards 0/131"). `bench_flash_next.py` does not bind by default (`--numa off|auto|on`).

Important environment variables:

| Variable | Meaning |
|---|---|
| `SGLANG_AMD_FLASH_NEXT_0518=1` | Attach the mono runtime (0 = native) |
| `SGLANG_AMD_FLASH_REPORT_DIR` | Per-run dir for `rank-*.json` and the kernel codegen cache |
| `SGLANG_AMD_FLASH_HIPCC_FLAGS` | Extra hipcc flags for the kernel build, part of the codegen cache digest. `-DFLASH_NORMALIZE_FOLDED` (11-26 normalize), `-DFLASH_ROUTER_GUARD_DISABLE` (plain split router), `-DFLASH_ROUTER_GUARD_VALIDATE` (recompute every checked expert) |
| `SGLANG_AMD_FLASH_STAGE_TIMING=1`, `_STEP`, `_STEPS`, `_RECORDS` | Block-0 device stage timing: enable, first decode step to export, step count, buffer records |
| `SGLANG_AMD_FLASH_CU_TIMING=1`, `_RECORDS` | Per-CU device timing (one row per compute unit); uses the same `_STEP`/`_STEPS` |
| `SGLANG_AMD_FLASH_SPEC_VERIFY=1` | Route MTP TARGET_VERIFY batches through the mono kernels. **Without it a speculative server installs no runtime at all** — draft and target are both plain native |
| `SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=1` | On top of `_SPEC_VERIFY=1`: capture the fused TARGET_VERIFY batch into the target decode graph (SGLang-native TARGET_VERIFY capture, bs x DRAFT_TOKENS rows) instead of running it eager. The first replay is validated bit-for-bit against eager mono and fails the launch if SGLang's replay does not refresh every mono input. This is the fix for the mono-vs-native long-context gap (the eager path logs `cuda graph: False` and costs ~15-20 tok/s at ~100k at the same accept rate). `launch_qwen_flash_next_api_monokernel.sh` defaults it to **1**; elsewhere default off = validated eager verify |
| `SGLANG_AMD_FLASH_SHADOW_STEPS` / `_REARM_ON_PREFILL=0` | Shadow (native reference) checks per batch size (verify batches count separately from decode); `REARM=0` keeps them out of timed requests |
| `SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES=1` | Record shadow accuracy failures and keep serving (needed for any perf run today) |
| `SGLANG_AMD_FLASH_ACCURACY_REFERENCE=1` | Deterministic reference policy for accuracy work only; never for perf |
| `SGLANG_AMD_PROFILE_RANGES=1`, `SGLANG_AMD_PROFILE_EVENT_DIR` | Install profile markers / frontend event capture |

## hipprof traces

`hipprof` (DTK, `/opt/dtk/bin`) traces HIP API, kernels and copies below torch. The server runs under
`hipprof --hip-trace --follow-fork --trace-off --session <name>`, so loading and warmup are not traced, and
the session client turns tracing on around the one measured request:

```bash
python3 tools/profile_flash_next_serving.py --mode native --hipprof \
  --input-tokens 512 --output-tokens 64 --batch-size 1 --output-dir <dir>      # add --decode-graph for native+graph
python3 tools/profile_flash_next_serving.py --mode monokernel --hipprof ...     # mono eager
```

Behaviour worth knowing:
- `--session-client <name> --start|--stop|--flush` work; **never call `--exit`** — it drops the control pipe and
  tracing keeps running (observed db growth after it).
- The `.pftrace` is written only when the traced process exits, so stop the **sglang python process**, not the
  hipprof wrapper (a signal to hipprof kills the exporter). `stop_under_hipprof()` finds it under `/proc` by
  `sglang.launch_server` + `--port`. Export of a large trace takes minutes.
- `-o <path>` gets `.pftrace` appended, and `<path>.db` / `.hipkernel.csv` / `.hiptrace.csv` land next to it.
- Prompts come from `prompts()` (tokenizer round-trip, deterministic): 512 tokens hash to `3ea5909efa03…`,
  the same ids as the existing traces in `profiles/`.
- `SGLANG_AMD_PROFILE_RANGES` is forced to 0 under `--hipprof`: the torch range markers are not in a HIP trace
  and would only slow the eager path.

## Device-side stage timing

Each kernel records a device-side start timestamp and each grid barrier records
`(stage, wall_clock64())`, so every kernel-internal phase appears in the profile even though torch
cannot see inside a fused launch.

```bash
SGLANG_AMD_FLASH_STAGE_TIMING=1 SGLANG_AMD_FLASH_STAGE_TIMING_STEP=5 SGLANG_AMD_FLASH_REPORT_DIR=<run>/runtime \
  python3 bench_flash_next.py --mode mono --graph --input-len 512 --output-len 64
python3 tools/merge_flash_next_stage_timing.py --run-dir <run>/runtime   # 8 ranks -> one Perfetto file + summary
```

- `stage_mark()` lives in `kernel.cpp` next to `grid_sync`; kernel-entry markers are 700-706 and
  barrier stage numbers are disjoint per kernel kind (hc_mix 1-4, post 10-48 (39 = router K-split dots, 43 = up combine),
  gdn 300-317 (314 = MTP verify conv snapshots, 315 = 4-way recurrent split, 316 = qkvz K-split dots,
  317 = output-gemv K-split dots),
  qsa 400-417 (407 = qkv+index K-split dots), ple 500-524, entry 600-620, tail 630-644).
  Names live in `stage_timing.py:SEGMENTS`; add a name there when you add a barrier. Old numbering is in
  `stage_timing.py:LEGACY_SEGMENTS` so re-merging pre-2026-11-24 traces still names correctly (several numbers were reused;
  the new post 43 "up combine" collides with legacy post 43 "silu act", so re-merged old traces mislabel stage 43 —
  current launches never emit the old 43, and segment_name checks SEGMENTS before LEGACY_SEGMENTS).
- Post kernel restructured 2026-11-24 (committed? no): 22 -> 15 barriers
  (10/11/13 attn AR, 20 inject add, 30-33 mix, 40 router+shared gate+round-2 dots, 41 top-10,
  42 gate+up gemv, 44 silu+down gemv + AR2 epoch bump, 45 combine+publish, 47 moe reduce, 48 moe peer wait).
  The 15-barrier form IS device-run (profiles/20261124_165118, b1 512-64 graph, TPOT 25.57 ms; traces carry
  post `10..48` + gdn 315). Then on 2026-11-26 the tile-bound gemvs got split-K (new barriers **39** router K2 dots,
  **43** up combine, **316** qkvz K2 dots; post now **17** barriers, emitted 10/11/13/20/30-33/39/40/41/42/43/44/45/47/48)
  — see the rounding-change note below; **the splits are NOT yet device-verified**.
  Key moves: round-1/2 inject gate dots hoisted out of their own windows (one (row,branch) dot per
  block, round 2 pinned to the top blocks `Blocks - rows*Branches` so it never shares a block with a
  router tile); shared-expert gate folded into the router task space; silu folded into the down gemv
  (wave-local LDS, `__builtin_amdgcn_wave_barrier` - HIP has no `__syncwarp`); the combine sum folded
  into the AR2 publish; and the attention AR's tail peer wait is **deferred**: `all_reduce(..., wait_consumed=false)`
  skips it, the values-buffer-reuse guard runs at the AR2 epoch bump (barrier 44, `flag_wait` = spin
  without grid barrier; only block-0 waves 0-7 read the epoch, and before the bump - an all-thread
  read deadlocks on waves 1-3 seeing the bumped epoch). Post kernel N's barrier 48 tail still guards
  kernel N+1's first bump via the stream order; single-AR kernels (entry 610, ple 510, tail 630-chain)
  keep the tail spin. Registers moved to post 155 VGPR / 50 SGPR spill (was 109/56 at HEAD), zero VGPR
  spills; gdn 175 VGPR.
- Buffer layout: `[0]` cursor, `[1]` dropped flag, then `(stage, ticks)` pairs. Attach happens per
  compiled library — each `.so` includes `kernel.cpp` and has its own copy of the device symbol.
- Only block 0 / thread 0 marks: each barrier gives block 0's arrival (`stage + 1000`) and the release. Since
  2026-11-16 a stage span runs **previous release → this release**, i.e. until the slowest block arrived, so it is
  the whole grid's time for that stage; block 0's own share is in `args.block0_compute_us` / `block0_wait_us`.
  Before that the span ended at block 0's arrival and read like an all-CU time while understating it (layer 8 gdn
  `mix.down`: block 0 235 us vs. 276 us release to release; only 20 tiles = blocks 0-4 work in that gemv, and block 0
  is not the slowest). Old `stage-timing-*.json` files are widened on read (`profile_trace.widen_segments`), so
  re-merging old runs gives the new spans. Ticks convert with `clock_khz` from `flash_info`.
- Per-CU rows are named by hardware CU, **not** by block: block 0 lands on a different CU every launch (one 2-step
  capture: 198 launches over all 80 CUs), so the block-0 stage row matches whichever CU row has `args.block == 0`.
- Ranks do not share a clock in the raw `stage-timing-*` / `cu-timing-*` files. `tools/merge_flash_next_stage_timing.py`
  aligns them (default `--align fit`): it matches the releases of the cross-rank `peer wait` barriers (since 2026-11-24:
  48, 514, 614, 634 - 51 per decode step; before that 14, 54, 514, 614, 634 - 99) and fits `t_rank0 = a·t_rank + b` per rank, applied to stage and per-CU rows
  alike; report in `alignment` of the summary. 2026-11-14 on `profiles/20261113_180938_…cu_512-64_b1`: offsets
  −142…+1035 us, drift ≤ 2.4 ppm, residual median ~0.3 us, max 1.7 us — cross-rank differences below ~2 us are noise.
  `--align none` gives the old unaligned layout (then compare durations only). Tests: `test/unit/test_flash_next_stage_alignment.py`.
- Graph replay works unchanged (the device pointer is a global, not a kernel parameter). Set
  `SGLANG_AMD_FLASH_STAGE_TIMING_STEP` to a positive decode-step number to export exactly that step;
  0 disables automatic export (the default). Eager and graph replay use the same step counter.
- Previous device validation (2026-11-10, before kernel-entry markers): 4 records per `hc_mix` launch,
  monotonic ticks; `hc_mix` 342 us, `mix.down` 316 us for one decode row. Unit tests:
  `test/unit/test_flash_next_stage_timing.py`.

## Per-CU timing (one Perfetto row per compute unit)

Stage timing is block 0 only. With `SGLANG_AMD_FLASH_CU_TIMING=1` **every** block marks the same
stages and each record carries its wave's `HW_ID`, so the trace gets one row per compute unit and
shows which operator a given CU was running at an instant, and whether it was computing or parked
in a grid barrier (`sgl_amd_mono/qwen38_flash_next/gfx936/cu_timing.py`).

```bash
SGLANG_AMD_FLASH_STAGE_TIMING=1 SGLANG_AMD_FLASH_CU_TIMING=1 SGLANG_AMD_FLASH_STAGE_TIMING_STEP=5 \
  SGLANG_AMD_FLASH_REPORT_DIR=<run>/runtime python3 bench_flash_next.py --mode mono --graph --input-len 512 --output-len 64
python3 tools/merge_flash_next_stage_timing.py --run-dir <run>/runtime   # stage rows + per-CU rows, one file
python3 tools/profile_flash_next_serving.py --mode monokernel --cu-stages --output-dir <dir>   # inside a profile run
```

- Rows are named `SE<se>.SH<sh>.CU<cu> (block <b>)`; spans are `layer 12 gdn: conv state` (cat
  `cu_compute`) and `wait conv state` (cat `cu_wait`), with `args` carrying block, step, layer,
  kernel, stage and CU. The merged file keeps per-CU processes at pid `100 + rank`, clear of the
  stage-timing pids, and the summary JSON gains a `compute_units` section (per-CU compute vs. wait
  totals and compute fraction, printed as the most barrier-bound / most compute-bound CUs).
- `cu_mark()` sits inside `stage_mark()` in `kernel.cpp`, so the per-CU and block-0 streams always
  agree and no kernel needs its own instrumentation. Only thread 0 of each block writes, into that
  block's own region, so there are no atomics and marks stay in program order.
- Buffer: `[0]` records per block, `[1]` dropped flag, then per block `[cursor, (stage, ticks, hw_id)...]`.
  `SGLANG_AMD_FLASH_CU_TIMING_RECORDS` (default 8192, ~15.7 MiB per rank) holds about two decode
  steps — one step is ~3150 marks per block — so capture one step at a time and check `dropped`.
  `profile_flash_next_serving.py --cu-steps N` sizes `_RECORDS` for N steps itself and requires
  N ≤ output_tokens − 1 (a 64-token request has 63 decode steps; export fires on the last requested step, so
  N = output_tokens silently exported nothing, 2026-11-14). Each step is ~254k span events / 66 MB JSON per rank.
  The export runs synchronously in the scheduler: `--cu-steps 32` took ~7 min (2.1 GB per rank), SGLang's 300 s
  watchdog killed the server and the client only showed `Connection refused` on `/stop_profile` (2026-11-14). The tool
  now passes `--watchdog-timeout max(300, 60·N)`; when launching by hand with CU timing, pass it yourself.
  With the watchdog raised, the next 32-step run exported fine, but rank 7 was then SIGKILLed (exit -9) during torch
  profiler `stop_trace` (host OOM, cgroup `oom_kill` rising, swap full). Streaming the JSON did not help (same crash on
  rank 6 at 20:45). Real cause: the export runs *inside* the torch-profiler capture and `stage_timing.launches()` indexed
  the record tensor per element (`int(records[i, 0])`), several aten ops per record × ~8M records, all recorded with
  shapes; `stop_trace` then OOMs. `launches()`/`cu_timing.export_trace` now `.tolist()` once (one step: 160 profiler
  ops, 4.6 s). Never iterate a tensor element-wise in code that can run during a capture. Keep N ≤ 4 unless needed.
  After that the 32-step capture succeeded, but the client's automatic CU merge (17 GB JSON, 164 GB RSS, one joined string
  gzipped at level 9) ran >40 min with 0 bytes written. `merge()` now streams with gzip level 1, and
  `merge_flash_next_stage_timing.py --steps 1-4` keeps only those per-CU steps (stage rows are kept in full):
  4 of 32 steps → 253 MB `.json.gz` in ~13 min, almost all of it spent reading the 8 × 2.1 GB inputs.
- The CU trace reuses the stage trace's tick base when both are on, so the two sets of rows line up
  in one timeline. The merge aligns ranks onto rank 0's clock (see stage timing above; ~2 us precision).
- `HW_ID` decoding is gfx9 (`cu` bits 8-11, `sh` bit 12, `se` bits 13-15); wave/SIMD/pipe are
  recorded but deliberately not part of a row's identity.
- **A block keeps its CU within one launch but is placed elsewhere on the next launch**, so spans
  are attributed per launch and one CU row legitimately hosts several blocks over a trace
  (`shared_units` reports that; it is not an error). A block that changed CU *inside* a launch
  would break attribution and is counted in `migrated_launch_count` — measured 0 so far.
- Device check (no model, one GPU, ~1 s): `python3 tools/verify_flash_next_cu_timing.py --device 0
  --launches 4`. Run it after touching `kernel.cpp`. 2026-11-13 on gfx936 card 0: 80 blocks land on
  80 distinct CUs on every launch (1 block per CU, 0 idle CUs, 36 marks per block, no drops), SE
  0-7 × CU ids 0-10. Same run: `hc_mix` for one decode row spends ~23 us computing and ~361 us in
  grid barriers per launch per CU — consistent with the 342 us `hc_mix` from the stage timing.
- Merged Perfetto files leave out idle spans (2026-11-15): `cu_wait`, `cu_gap` and `/ block 0 grid wait`
  spans are left out (the block-0 wait is still inside the release-to-release stage span) of `merge_flash_next_stage_timing.py` output and of the stages `merge_profiles` embeds, so an empty
  stretch on a row means wait or idle. Alignment, `cu_check` and the summary wait/gap totals still come from the raw
  inputs. Add them back with `--keep-idle` / `merge(..., keep_idle=True)` / `merge_profiles(..., keep_device_waits=True)`.
- When per-CU traces are merged, `grid (all CUs)` spans cover each `(step, layer, kernel, stage)` from the earliest
  block compute start to the latest block barrier arrival; this is distinct from the block-0 stage row and excludes
  post-arrival barrier release time. `--no-grid` disables these spans. `stage_mark` reads `wall_clock64()` once and
  shares that tick between stage and per-CU records.
- Not embedded in the torch-profiler merged trace (`inference.perfetto.json.gz`) — the per-CU rows
  are a separate Perfetto file. Unit tests: `test/unit/test_flash_next_cu_timing.py`.

## Status (2026-11-17)

- Mono decode runs end to end, with and without decode graph. Graph vs. eager mono is bit-identical
  on the first real request (logits and all 48 layers' caches) on all ranks.
- **Fused MTP verify is in progress (2026-11-19, uncommitted).** `contract.py` accepts only
  the pinned EAGLE/NEXTN geometry (topk 1, steps 3, draft tokens 4); without `SGLANG_AMD_FLASH_SPEC_VERIFY=1`
  a speculative server installs no runtime and decodes fully natively — so a "monokernel + MTP" run with the
  env unset measures plain native SGLang, mono contributes nothing. `launch_qwen_flash_next_api_monokernel.sh`
  therefore defaults it to 1. With it, only the target runner installs the runtime and its TARGET_VERIFY
  batches (`DRAFT_TOKENS` fused rows per request) run on the mono kernels, while the draft stays native.
  `MaxRows` is now 8 (`geometry.py`), so decode buffers grew with it.
  - **Keep `--cuda-graph-backend-decode full` with fused verify.** By default a verify batch is not
    graph-captured (verify runs eager), but `disabled` is the wrong way to express that: SGLang builds the
    *draft* worker's graph runners from the same flag (`_capture_cuda_graphs` returns early on `disabled`), and
    an MTP round is 3 draft forwards plus 1 verify forward. At `full` the plugin by default skips capture on the
    target runner only (`around_graph_capture`); `FullCudaGraphBackend.can_run` is `shape_key in self._graphs`,
    so an empty graph set sends verify down the eager path where the mono kernels run, and the draft keeps its
    graphs. `contract.spec_verify_graph_policy` reports which of the two a launch picked, and the choice shows
    up in `/server_info` and the `AMD_FLASH_TP8 speculative=` startup line. With `--cuda-graph-backend-decode
    full` and the opt-in `SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=1` the target instead installs a `GraphExecution`
    and captures the verify batch (see the next bullet).
  - **Verify-graph capture works on device (validated 2026-11-19, behind
    `SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=1`, default off).** The key finding: SGLang 0.5.18+dtk2604
    `DecodeCudaGraphRunner` captures TARGET_VERIFY natively — for a spec target it sets
    `capture_forward_mode=TARGET_VERIFY` and a `bs x captured_req_width(=DRAFT_TOKENS=4)` shape, and
    `can_run_graph` only needs `spec_info.num_tokens_per_req == 4` plus the shape in `_graphs`. So the
    capture/replay/static-buffer-refresh machinery was already there; the plugin only had to stop skipping
    it. The change: `flash_next.after_initialize` installs `GraphExecution` on the fused target when the flag
    is on and `full`; `around_graph_capture` now prefers `_runtime.graph.capture` (run SGLang capture, the
    fused `model.forward` supplies the mono kernels under capture) and falls back to the old "skip, verify runs
    eager" only when no graph was installed; `around_graph_execute` routes the replay through
    `GraphExecution.execute`, which for a verify batch calls `_decode_states(batch)` (so the compared state set
    includes the per-draft GDN scratch + PLE side states) and, on the first replay per shape, runs
    `GraphExecution._validate` with `native_shadow=True` — that forces the eager reference through the same
    fatal per-module native-vs-mono shadow (incl. the bf16-ULP gate) AND requires graph-vs-eager-mono logits
    and states to be bit-equal, so a mismatch fails the launch loudly and never serves silently. The eager
    reference pass doubles as the per-module verify shadow that would otherwise never run once verify goes
    through a graph (coverage preserved).
    - The two runtime unknowns both cleared on the first device run (2026-11-19): (1) the target replay's
      `attn_backend.init_forward_metadata_out_graph(fb_view)` in TARGET_VERIFY mode DOES refresh
      `forward_metadata.mamba_cache_indices` in the captured tensor each replay; (2) the PLE verify branch's
      buffers are all in the replay-time static set. `verify_intermediate_state_indices` is a constant `arange`
      built once in `GDNAttnBackend.__init__` (verified); pools/scratch/`req_to_token` are static; QSA verify uses
      the device-chosen chunk count + epoch `grid_sync`, already proven capture-safe by growing-length replay.
    - To try it: `SGLANG_AMD_FLASH_SPEC_VERIFY_GRAPH=1 bash launch_qwen_flash_next_api_monokernel.sh`
      (needs `--cuda-graph-backend-decode full`, which the launcher already sets). Offline unit tests for the
      reordered `around_graph_capture` and the `_validate` verify `native_shadow` path are in
      `test/unit/test_qwen38_flash_next_graph.py` / `test_sglang0518_compat.py` (pure CPU, run masked green).
    - **Device run (2026-11-19, 200k server, b1): first TARGET_VERIFY replay is bit-equal and it is a clear win at
      long context.** All 8 ranks: `route=gfx936_tp8_bf16_verify verify_graph=verify captured into the target
      graph, draft graphs kept`; `AMD_FLASH_GRAPH_CAPTURE batch_sizes=[1]`; `cuda_graph={... target_verify=2.03,
      draft_decode=2.49, draft_extend=2.22}`. On all 8 ranks `AMD_FLASH_GRAPH_EAGER_CHECK` reported
      `{rows:1, logits:{nrmse:0.0, max_absolute_error:0.0}, state_match:...}` on the first verify replay (graph
      replay bit-equal to eager mono — logits AND GDN/PLE/conv states), and the server reached "ready to roll"
      rather than failing `_validate` at startup, so both unknowns above are confirmed refreshed correctly. The
      only logged shadow failure is the known non-fatal full-model logits one (nrmse 0.1089, byte-identical across
      all 8 ranks = reference jitter, self-downgrading, server stays up). Steady decode (ignoring the post-prefill
      first-batch dips of 1.95/9.71/6.93/3.46 tok/s): ~28-41 tok/s at 75-85k context (accept len 2.25-3.38, accept
      rate 0.42-0.79), vs. pre-verify-graph eager-verify ~20 tok/s at ~73k — bigger than the predicted 5-6% because
      verify is where long-context cost concentrates, so graphing it strips fixed per-step overhead that dominates
      there. Perf only: full accuracy acceptance vs. native (below) is still the open gate.
    - **Device re-run 2026-11-27, default flipped to 1 in `launch_qwen_flash_next_api_monokernel.sh`.** `server_info`
      mono state: `captured_batch_sizes=[1,2]`, `replays_by_batch_size: {"1": 405}`, first `graph_eager_checks` logits
      `nrmse:0.0 / max_absolute_error:0.0` with every `state_matches: True` across all 48 layer slots
      (conv/ssm/conv_window/intermediate_ssm/key/value/qsa_ring/qsa_compressed) plus `qsa_positions/ngram_context/
      ngram_intermediate/ple_conv_intermediate/ple_conv.1`; `cuda graph: True` on every post-flush `Decode batch` line
      (the eager-verify `cuda graph: False` is gone). Steady 26.6-42.3 tok/s at ~112k context (accept rate 0.31-0.70,
      ignoring one post-prefill first-wave dip of 5.44), i.e. on/above the 28-41 band from 2026-11-19 even with
      ~27k more context. The whole residual gap to the 46.8 tok/s `20261127_105030` bench number is context regime
      (512-token bench vs ~112k live) plus MTP verify cost — no flag differs; verified the live and bench launches share
      batch, backend, page 64, ctx, chunked-prefill, cuda-graph-bs/padding and overlap/radix/HIP-accumulate settings,
      differing only by the two `SPEC_VERIFY*` envs (by design, since the bench has no MTP). Perf only; accuracy gate open.
  - GDN verify replays the chain per request: conv advances the working window and snapshots each step, the
    recurrent state stays in registers with per-step snapshots and the working ssm is never written (native
    does the same with `disable_state_update`); the worker's commit scatters the accepted prefix back.
  - Device-validated 2026-11-19: `python3 tools/verify_flash_next_gdn.py --verify` (layers 0/1/46, ranks 0/7,
    1 and 2 requests, 12 checks, real BF16 shards, eager). Reference is `DRAFT_TOKENS` serial decode steps on a
    copy of the state — one verify row is one decode step, so after step j the working conv state *is* that
    step's window snapshot and the working ssm *is* that step's ssm snapshot. Worst nrmse: output 2.1e-3,
    ssm snapshots 6.1e-4, conv window 2.2e-5; the working ssm, the unused scratch rows and the unwritten
    scratch bytes compare bit-identical. Index tables are deliberately non-identity and a negative control
    confirmed the snapshot checks are discriminative (wrong request or wrong step order scores nrmse ~1.4,
    vs. a 0.006 gate).
  - **Second serving run (2026-11-19) cleared every per-module check: 98/98.** Including the four
    GDN layers whose nrmse sat above the old gate (29/30/37 at 0.0061-0.0069, 44 at 0.0111) but
    whose peak-scale ULP was 0.5-1.25 — layer 44 has the worst nrmse in the run *and* the best
    ULP (0.5), which is the clearest demonstration that the two axes are independent.
  - **The full-model logits gate (KL <= 0.01, TV <= 0.05, argmax equal) is not reachable by
    anything on this model, so it now downgrades itself.** On that same verify batch the shadow
    re-ran native three times from the restored state: native against itself scored KL 0.02118 /
    TV 0.085 on row 2, i.e. **the reference misses the gate it is used to judge** (native HC mix
    sums split-K with FP32 atomics — the expert-flip already documented below). mono scored KL
    0.02234 / TV 0.0822 on the same rows, inside native's own spread, and its single argmax flip
    (row 1) is an exact bf16 tie: logit[271] == logit[561] == 14.9375, top-2 margin 0.0, where
    `argmax` returns the lower index. Per-row, mono is 1.7-9.7x native's self-noise, so mono is
    *not* bit-equal to native — but this comparison cannot separate that from reference jitter.
    `_full_model_shadow` therefore scores native's own repeats through the same gate and passes
    `discriminating=all(...)` to `_shadow_failure`: the check records and keeps serving only when
    the reference failed too, and stays fatal when native does reproduce. Per-module checks are
    unaffected and still fatal by default; `SGLANG_AMD_FLASH_SHADOW_RECORD_FAILURES=1` keeps its
    documented meaning of downgrading everything.
  - Not yet done: a perf number, and an accuracy statement that survives a reproducible
    reference. The GDN layer shadow saves, compares and restores the per-step scratch, because
    the native rerun inside the shadow overwrites exactly the buffers mono's verify produces —
    without that the shadow silently graded native against itself.
  - **Non-contiguous verify positions (2026-11-27, `runner.py:485`).** On the API launcher
    (`launch_qwen_flash_next_api_monokernel.sh`, eager verify, `--context-length 262144`) a TARGET_VERIFY
    batch runs through `eager_runner._execute_extend`, where SGLang hands the fused forward `positions`
    as a column slice of a context-length-wide buffer: shape `(3, rows)` is right but the outer stride is
    the buffer width (262144), not `rows`, so it is non-contiguous and `qsa.py:142 require_tensor` rejected
    it (fatal, all 8 ranks, first QSA layer). The QSA kernel already reads the three mrope axes via
    `positions.stride(0)`, so the guard was the only thing rejecting it; the fix copies verify positions
    to contiguous (value-neutral int copy) before the QSA call, decode path untouched. GDN/PLE/HC/TAIL
    do not consume `positions`, so QSA is the only affected kernel.
  - **First real serving run (2026-11-19, rank 6).** `forward_keys` reached
    `[["EXTEND", 1, false], ["TARGET_VERIFY", 1, true]]`, i.e. mono really ran the verify batch.
    Everything passed with margin except one check: QSA verify layers 3/7 bit-identical to native
    and 11/15 at nrmse 0.0012/0.0015 (gate 0.008); post-attention (HC/MoE at 4 rows) worst 0.0007;
    conv-window snapshots and the working conv state bit-identical. GDN output nrmse crept 0.0033
    (layer 0) to 0.0061 (layer 16) and tripped the 0.006 gate there.
  - **That trip was the metric, not the kernel — the GDN verify output is now gated on nrmse OR
    bf16 ULPs at the tensor peak** (`bf16_ulp_error`, tolerance `DRAFT_TOKENS`). Evidence from the
    saved dump: 70% of elements differ, but the elementwise relative error is bimodal — elements
    at |v| >= 0.05 sit at 0.5 ULP (correct rounding) while the 1110 elements below 1e-3 reach
    15843 ULP. Absolute error is capped at 4.9e-4 tensor-wide, exactly half a ULP at the peak of
    0.136, so this is cancellation in near-zero elements, and nrmse reads high only because it
    normalises by an RMS (0.0116) that those elements drag down. Two earlier hypotheses were
    checked and **disproved** by the per-row split: there is no accumulation along the draft chain
    (row 0 0.0061, row 3 0.0050), and the depth trend is not growing absolute error (layer 1 has
    the largest max_abs, 4.9e-3, at one of the lowest nrmse). Under the new gate the real dump
    scores 0.5 ULP (pass) while a single element perturbed by the tensor peak scores 138.8 (fail).
    Decode keeps the plain nrmse gate; only the verify output carries `bf16_ulp`.
  - **ULP tolerance is 16, not `DRAFT_TOKENS` (2026-11-19).** The next serving run died at the very first verify
    batch on GDN layer 32 (rank 3, nrmse 0.0113, 6 ULP at a peak of 0.0615, fatal because the full-model
    reference repeated cleanly that time). Rebuilding the whole verify chain off the checkpoint on CPU
    (bf16 in_proj, conv+silu, exp/softplus gating, l2norm, fp32 delta recurrence, sigmoid(z) norm) produced
    a `recurrent` buffer **bit-identical to mono's** and <= 1.3 ULP in `core`, so the kernel is the exact
    chain and the 6 ULP is the reference side's rounding: native verify runs the aiter Triton kernel with its
    own fp32 accumulation orders, plus native GEMMs and a differently-ordered 8-way bf16 all-reduce. The
    per-element diff is diffuse noise (86% of elements differ, mean ~0), and peak-scaled ULP divides by the
    layer's peak, so the same ~1.5e-3 absolute floor is 0.5 ULP at layer 16's peak 0.136 and 6 ULP at
    layer 32's peak 0.0615. 16 keeps ~2.7x headroom over the worst observed dump while real divergences
    stay orders above (flipped step ~nrmse 1.4, flipped expert ~0.2, mis-indexed row moves whole 128-wide
    head blocks). Updated test: `test_gdn_shadow_gate_combines_nrmse_and_ulp` includes the layer-32 dump.
- **Full accuracy acceptance vs. native still fails.** Gate per decode row: logits finite, `KL(P_native‖P_mono) ≤ 0.01`,
  `TV ≤ 0.05`, greedy argmax equal (raw NRMSE is reported only). 2026-11-06 matrix (b1: 64/512/2048/3072→64,
  b2: 64/512/1536→64, 472 fused forwards): all 7 combos fail; 13/13 short exact-answer prompts match native.
  Known causes: native HC mix uses FP32 atomic split-K, so the same input can flip the 10th/11th MoE expert
  (tie at the router boundary; reproduced 15×110 / 1×267 on layer 33); native QSA top-k is non-deterministic on
  ties above 512 blocks. Already fixed in mono: HC combine reduction order, short-context QSA block order, TP
  all-reduce rounds to BF16 with RTZ (matches AITER), SiLU rounded to BF16 before × up, HC down-proj split-K by 256.
  `SGLANG_AMD_FLASH_ACCURACY_REFERENCE=1` installs a deterministic reference (fixed HC sum order, stable QSA ties);
  even then b1 2048/3072→64 have 6/63 non-reproducible reference steps. Do not relax thresholds; do not call
  perf numbers "accepted". Raw evidence: `monokernel_reports/flash_next_tp8/` (`precision_*`, `accuracy_*`, `serving_complete_v5`).
- **Long-context mono output degrades (11-17, open).** Users see garbled tags then an early stop on long prompts, mono
  only. Prime suspect: the decode-time compressed index key write (`qsa.cpp` stage 406-408). It is irrelevant at <= 512
  groups (every group is kept) and was only checked against our own `QSAAttention.native()` plus whole-buffer shadow
  nrmse, which dilutes one wrong row below the gate (one row of ~50k at 200k context is ~0.006). The QSA shadow now also
  reports `written_{key,value,ring,ring_positions,compressed}` on exactly the rows the step wrote,
  `read_slot_matches` (the slot index scores read == the slot the write used) and `unwritten_{key,compressed}_rows_changed`
  (bitwise stray writes); any of them fails the check. Compressed keys are written only when `seq_len % 4 == 0`, so run
  with `SGLANG_AMD_FLASH_SHADOW_STEPS>=4` (plus `_SHADOW_RECORD_FAILURES=1`) on a > 2048-token prompt.
- **Long context works end to end (11-17).** Mono runs on a 128000-token server: b1 eager TPOT 33.03 ms at
  512 input, 43.68 at 8192, 44.16 at 32768; +graph 40.10 at 32768. Native on the same 128k server is
  460–583 ms per token at every input length, because native decode scales with the *allocated* context while
  mono scales with the sequence (mono's 512-token TPOT on a 128k server equals its 4096-server number).
  Prefill is unchanged — it is always native. Accuracy: the one shadow step each run does passed its gate
  (8192: KL 0.00192 / TV 0.0305; 32768 + graph: KL 0.00017 / TV 0.00194, argmax equal, 99 module checks at
  nrmse 0), and 32768 graph replay is bit-identical to eager. That is **not** the full accuracy acceptance
  described above, which still fails and has not been run at long context. Data in
  `bench_results/20261117_mono_longctx_{ctx128k,graph_32768,8192-16_r2}`.
- **Barrier/occupancy restructure (11-24, uncommitted; device-run 11-24: b1 512->64 graph TPOT 25.57 ms, `serving_shadow_passed`; per-module `verify_flash_next_*` not yet run). `PipeDepth` 3 was tried and measured identical to 2 on every gemv stage (+37-55 VGPRs), so it stays 2 — `bench_results/20261124_pipedepth/`.** Post 22→15
  barriers, gate dots / shared gate / silu / combine folded into neighbouring windows, attention AR peer wait
  deferred to the AR2 bump, gdn decode recurrent split 4-way (barrier 315), qsa q/k+index norm merged into one
  8-task window, and the remaining non-pipelined gemvs (ple key/value, lm head) switched to the bit-identical
  `pipelined_gemv`. All changes claim bit-exactness by preserving per-thread operand/reduction orders; registers
  checked (0 VGPR spills everywhere). Offline suites green (2 pre-existing `test_profile_trace.py` failures at
  HEAD, `test_qwen38_flash_next_spec.py` needs sglang#45389 and cannot collect here). Needs device proof:
  `verify_flash_next_{gdn,qsa,ple,io,hc,moe,tp8}` + a serving shadow run before any perf claim.
- **Idle re-audit + split-K batch (11-26 edit, 11-27 per-module device-VERIFIED, rounding-class).** Re-running the CU
  audit on the 15-barrier trace (profiles/20261124_165118, step2 rank0; ~19.5 ms idle/step, sort by `(1-util)*wall`,
  script /tmp/mono_stage_audit3.py) shows the rest of the idle is not fillable bit-exactly: attn/moe all-reduce
  (~4.8 ms, post 13/47/48 + entry 613) is TP8 comm-latency/skew; `top10 select` (post 41, util 6.4%) is hard-serial
  (1 wave/row, gate+up needs its ids); the b1 gemvs (router 32 tiles, gate+up 110, qkvz 128) are tile-count bound so
  the only fill is split-K = an fp rounding change that can flip the MoE router tie (what the still-failing accuracy
  guard is about). User accepted the rounding risk, then asked for **every** split-K-related fill; all are in (uncommitted).
  Shared idiom: far fp32 half-K sums go to the HC-down `partials` scratch (dead after each kernel's mix-down reduce barrier),
  a grid barrier, then the combine adds the halves ascending + one bf16 round — outputs differ from the full-K chain only by
  fp32 adds before the same bf16 rounding. `matvec16_pipelined` gained a `Stride` template arg (defaults to `Width`, so every
  non-split caller's bits are unchanged).
  - **gate+up gemv K-split 4** (KHalf 640, task space rows x Slots x UpTiles x 4; barriers 42 dots -> partials, 43 up combine ->
    `projected`; peak 56320 < 102400 floats).
  - **router gemv K-split 2** (barrier 39 dots -> 40 combine writes `router_logits`; the shared-expert gate dot and round-2
    inject dots stay in the same task window). **This was the one split whose rounding goes straight into the router logits and
    could flip the 10th/11th expert — the exact failure mode the still-failing accuracy guard is about. Cleared on device 11-27:
    `verify_flash_next_moe.py` on the historic tie layer 33 (and layer 0) matched native's top_ids/top_weights on all 8 ranks, so
    this split does NOT flip the expert — no revert needed.**
  - **gdn qkvz projection K-split 2** (barrier 316 dots -> 310 combine, stage renamed "qkvz combine"; the ba task stays
    full-K as the last task; partials dead since 302 and qkvz is the only consumer before 313).
  - **`normalize()` rewritten to a 4-wave intra-block split**: one (row,branch) group per block, all 4 waves cover the 2560
    columns (NormSteps = Hidden/Threads = 10 strided chunks per lane), per-lane ascending square-sum + wave_sum unchanged, then
    an ascending LDS block reduce to one rsqrt; output expression identical, but the variance tree change re-rounds EVERY
    normalized tensor — the widest rounding cascade (every run_mix caller in hc_mix/post/gdn/qsa/tail plus ple's 3 norms). It also
    dropped hc_mix from 208 to 64 VGPR.
  Registers after all of it (all TU compiles, zero VGPR spill everywhere): post 136-148 VGPR / 40 SGPR spill, gdn 166/81,
  qsa 115/120-SGPR, ple 108/0, hc_mix 64/0, entry 29, tail 97. Offline suites green (stage-timing emitted lists + names updated,
  post gains 39, gdn gains 316, stage 310 renamed). **Device-verified per-module 11-27 (GPUs freed, own leftover profiling
  server killed first): `verify_flash_next_{hc(sg 0/33+tail),gdn(0/16/32/46 r0/7 rows1-2),qsa(short + ctx16384),moe(layer 0+33,
  TP8,8/rank),ple(io,tp8}` ALL passed — incl the tp8 hc_mix check that exercises the new normalize. Still OPEN: a serving shadow
  run on THIS build, the full accuracy acceptance vs native (still fails at HEAD, unrelated to these splits), and the graph perf
  number — the eager profile 20261126_123440 shows device-stage wins (normalize −51%, router dots −27%, gate+up −25%, qkvz −17%,
  step wall −4-6%) but attn.reduce rose (+17%, eager launch skew) and host launch swamps it, so quote perf only from a graph bench
  vs 20261124_170620 (TPOT 26.23 ms). `bench_flash_next.py --mode mono --graph`.
- **Split-K wave 2 (11-27, edit-only, rounding-class, NOT device-verified).** The 11-27 per-module run above was done on the
  qkvz-split-**2** build; this second wave adds three more K-splits on top (re-audit of the device trace 20261126_123440 step2,
  rank0 — idle is now mostly TP8 all-reduce latency/skew + top10 serial, which are not CU-fillable; these were the last
  under-filled gemvs, each < 80 tasks/wave so half the blocks parked at their barrier):
  - **gdn qkvz split 2 → 4** (`ProjectionSplit=4`, KHalf 640, partials peak 65536 < 102400; combine now loops kpart ascending —
    only the projection activation rounding changes, no router).
  - **gdn output gemv K-split 2** (new barrier **317 output K2 dots**; `pipelined_gemv<768>` was 160 tiles < 320 waves → ~half the
    blocks idle, 41.1% util; now 320 half-K (384) tasks + partials + a new combine before 313; runs for decode AND verify so the
    barrier count stays uniform).
  - **qsa qkv+index gemv K-split 2** (new barrier **407 qkv+index K2 dots**; 168 tiles/row < 320, 48.7% util → 336 tasks; two
    output buffers `projected`(2048)/`index_projected`(640), one dots pass writing fp32 halves to partials, two combine windows
    after 407). qsa 405 renamed "qkv+index combine" (it now wraps only the combine).
  This wave changes **gdn output** and **qsa qkv**, both of which feed attention and thus the logits — the whole-cascade rounding
  is wider than wave 1, so device re-verification is required before any claim: `verify_flash_next_{gdn,qsa}` (these two changed;
  qkvz is in gdn) + a serving shadow + the accuracy path, and a graph bench vs 20261124_170620 for the perf number. The verify
  the user ran on 11-27 predates these edits. Registers after the wave (all TU compile, **zero VGPR spill**): gdn 163/0/79-sgpr,
  qsa 115/0/108-sgpr; stage_timing SEGMENTS + emitted-barrier lists updated (gdn gains 317, qsa gains 407); offline suites green
  (158/5). Not committed.
- **Keeping the split-K speed AND native-level MTP accept (11-30, uncommitted).** The premise that these are
  one knob — "speed ≡ the rounding deviation, so +5 tok/s and accept 2.3 cannot coexist" — does not survive its
  own evidence, and two of its three links are contradicted by data already in this file. (a) *accept ≠ bit-equality
  with native*: the pre-split mono was already 1.7-9.7x native's self-noise per row (11-19) and still got accept
  2.3, and native itself is not reproducible (native-vs-native KL 0.02118, the layer-33 expert flip 15x110), so
  there is no bit-exact partner for the draft head to be matched to — the draft was trained against the model, not
  against this machine's reduction order. (b) *the perturbation is orders too small for a 20% accept drop*: a
  reassociated fp32 sum moves a bf16 output only when it straddles a rounding midpoint, measured below at 3.1e-6
  of elements. What is real is the **discrete** failure the split can cause: a re-rounded `router_logits` flipping
  the 10th/11th expert, which changes that token's layer output outright. So the fix is not to give up the split
  but to make the two rounding-class changes that can reach a *decision* exact again, and leave the rest split:
  - **`normalize()` is bit-exact again** (`kernel.cpp`). The 11-26 rewrite had each wave sum its own quarter of the
    2560 columns and folded the four partial sums, i.e. a different tree for every normalized tensor in the model.
    It now keeps the 4-wave *load* (10 global loads per lane instead of 40 — that was the actual win) but stages
    them in LDS and has **every** wave replay the one-wave 40-step ascending chain + `wave_sum` from LDS, so all
    four waves hold the 1404ec7 inverse bit for bit and each writes its own 10 steps. LDS cost 10 KiB/block.
  - **Router tie guard** (`router_topk_guarded`, `kernel.cpp`). The router gemv **keeps** its K-split 2. After the
    top-10 is picked, any expert within `RouterGuardMargin` (4) bf16 ulps of the 10th value whose two fp32 halves
    sum within `RouterGuardTolerance` (2^-16 relative) of a bf16 rounding midpoint is recomputed with the exact
    former one-pass full-K chain, and the top-10 is re-picked if any logit changed. Correct by a one-ulp argument:
    a correction moves a logit by <= 1 bf16 ulp, so the 10th moves by <= 1 ulp and an expert > 4 ulps below it can
    never enter. The halves are still live in `partials` between barriers 40 and 41 and only blocks 1..rows work in
    that window, so there is **no new buffer and no new barrier**, and the cost hides in an idle window.
  - A/B without editing source: `SGLANG_AMD_FLASH_HIPCC_FLAGS` (new, `program.py`) appends hipcc flags and is part
    of the codegen cache digest, so each flag set gets its own `.so`. `-DFLASH_NORMALIZE_FOLDED` restores the 11-26
    normalize, `-DFLASH_ROUTER_GUARD_DISABLE` the plain split router, `-DFLASH_ROUTER_GUARD_VALIDATE` recomputes
    every checked expert and counts in `router_guard_counters[3]` any logit that changed without being flagged.
    Counters are readable from the host with `flash_router_guard_counters(out[4], reset)`.
  - **Device check, no model, one GPU, ~1 min**: `tools/verify_flash_next_rounding.cpp` (build line in its header).
    It compares against verbatim copies of the 1404ec7 `normalize` and one-pass router, and it is *discriminative*,
    which matters more than it passing: at 200 random inputs (32.7M bf16 words) the current normalize differs in
    **0** words while `-DFLASH_NORMALIZE_FOLDED` differs in **102** — so the folded tree perturbs ~3.1e-6 of
    elements by 1 ulp, i.e. ~3 bf16 elements per token-forward, which is why normalize alone was never a plausible
    cause of a 2.3 -> 1.85 accept drop. For the router it crowds the 10/11 boundary (rescales the weight rows of
    the 60 experts nearest the cutoff to within a few ulps of the 10th, with jitter — uniform random rows almost
    never reach the tie regime): over 600 such rows the **unguarded** split flipped an expert on 1 row, the guard
    corrected 2 logits and matched the one-pass top-10 ids *and* weights on all 600. The `VALIDATE` build
    recomputed every checked expert (58.8/row vs 0.31/row guarded) and found the identical 2 changes with
    `unflagged_changes = 0`, so the midpoint tolerance did not miss a change on that data.
  - **No-MTP decode speed is unchanged**: b1 512->64 mono+graph TPOT **21.89 ms**
    (`bench_results/20261130_124759_mono_graph_b1_512-64_r3`), inside the same-day pre-change spread of
    21.50/23.88/24.16 ms (`20261130_110021`, `_103614`, `_091402`). Registers: post 136 -> **167 VGPR** / 40 SGPR
    spill, **zero VGPR spill** in every TU; hc_mix/gdn/qsa/ple/entry/tail unchanged.
  - **The MTP accept A/B settles it: neither knob moves accept, and the premise is falsified** (11-30,
    `tools/measure_flash_next_accept.py`, MTP mono server, `SPEC_VERIFY_GRAPH=1`, context 8192, 8 fixed
    natural-text prompts x 128 tokens, temperature 0, 2 repeats, `avg_spec_accept_length` cross-checked against
    per-request `meta_info.spec_accept_length`):

    | build | hipcc flags | accept (server) | accept (per request) | output tok/s |
    |---|---|---|---|---|
    | split (the "damaged" one) | `-DFLASH_NORMALIZE_FOLDED -DFLASH_ROUTER_GUARD_DISABLE` | 2.8056 | 2.8306 | 49.29 |
    | exact (bit-exact normalize + guard) | none | 2.7500 | 2.7580 | 47.77 |

    `bench_results/20261130_131349_accept_ab` (split) and `20261130_133428_accept_ab` (exact). The split-K build
    — every rounding change in place — scores **2.81**, i.e. above the "native-level 2.3" the premise calls
    unreachable with split-K and nowhere near the 1.85 it predicts; restoring bit-exactness *lowers* accept
    slightly (2.75). Both differences are inside the 2-sample spread (exact 46.93/48.60, split 48.26/50.31 tok/s;
    accept repeats within 0.02), so the honest reading is **no effect either way**, in neither direction, on
    accept or on speed. The no-MTP TPOT agreed: 21.89 ms inside the 21.50-24.16 same-day spread.
  - **And this is not because the guard never fires.** On that exact run the `/server_info` counters read, byte
    identical on all 8 ranks (the router is replicated, so every rank decides the same): `rows 146256,
    recomputed 10386, corrected 67, unflagged 0` per rank (536 corrections over the run). So the K-split router
    *would* have picked a different expert than the one-pass router on **1 in 2183 (row, layer) decisions**, about
    one prevented flip every 11 decode steps — a real, measurable rate — **and preventing all of them changed
    accept by nothing**. That is the direct experimental refutation of the "split-K flips the router tie ->
    draft mismatch -> accept 1.85" link, not an argument from noise. `unflagged 0` over 83088 real recomputes
    also confirms the midpoint tolerance on real traffic, which the synthetic test could only show on crafted rows.
  - **Where the 1.85 probably comes from, since it is not the rounding.** That number was observed at ~112k
    context in live serving; this A/B is 8192. Accept is strongly regime-dependent, and this file already carries
    an open, unrelated bug for exactly that regime: *"Long-context mono output degrades (11-17, open)"* — garbled
    tags then an early stop on long prompts, **mono only**, prime suspect the decode-time compressed index key
    write (`qsa.cpp` stage 406-408), which is a no-op at <= 512 groups and whose whole-buffer shadow nrmse dilutes
    one wrong row below the gate at long context. Degraded long-context output would depress accept directly. The
    next experiment is therefore accept vs. context length on **one** build (512 / 8k / 32k / 100k), not more
    rounding work; if accept falls off with context, chase 406-408, not the reduction order.
  - **Disposition of the two changes.** Both are kept, as correctness at no measured cost, not as accept wins:
    `normalize` now matches its documented pre-11-26 bits (the folded tree's effect is quantified above at
    ~3 bf16 elements per token-forward, which is why it was never a plausible 20%-accept cause), and the router
    can no longer disagree with the one-pass router, which removes one of the two mechanisms the still-failing
    full accuracy acceptance explicitly blames (the other is native's own FP32-atomic HC mix). Do **not** cite
    either as an accept or a perf improvement. Flip them off with the two `-D` flags to re-measure.
  - **Accept does not fall with context either (11-30 sweep, `20261130_135611_accept_ab`).** One 131072-token
    MTP server, four input lengths, same build (exact), 2 repeats, `--output-tokens 128`, deterministic
    round-tripped prompts:

    | input tokens | prompts | accept (server) | accept (per request) |
    |---|---|---|---|
    | 512 | 8 | 3.2571 | 3.2314 |
    | 8192 | 8 | 3.8750 | 3.8986 |
    | 32768 | 4 | **4.0000** | 4.0000 |
    | 100000 | 2 | **4.0000** | 4.0000 |

    Accept *rises* with context and pins at **4.0, the ceiling** (3 draft + bonus = every draft token accepted)
    from 32k up, so there is no long-context accept collapse on this build — the opposite of what the 1.85-at-112k
    story needs. Repeats were bit-identical (3.257142857142857 twice), i.e. the measurement is deterministic.
    **But a saturated metric cannot detect degradation**: these prompts are one passage repeated, which the draft
    head predicts perfectly, so this sweep rules out a *collapse* and says nothing about a moderate loss. A probe
    for the open long-context bug needs diverse content that keeps accept off the ceiling (the 8 varied
    natural-text prompts give 2.75-2.81 at 8k, well below 4.0, and are the better base to extend).
    Guard counters over the sweep: `rows 300048, recomputed 47263, corrected 340, unflagged 0` — the recompute
    rate roughly doubles at long context (15.7% of rows vs. 7.1% at 8k) while `unflagged` stays 0.
    The run's only shadow failure is the known non-fatal full-model logits one (`discriminating: False`, nrmse
    0.1094, native's own repeats miss the same gate); **no per-module check failed**.
    Caveat on that tool's throughput column: its wall clock includes each request's prefill, so it is an
    end-to-end rate, not a decode rate (100k reads ~7 tok/s where decode is in the tens). Never compare it with
    `bench_flash_next.py` decode tok/s.
  - **Re-confirmed on the random-ids bench and at 1.1M real rows (11-30 evening).** `bench_flash_next.py` attach
    (random token ids seed 42 — a *different* prompt set from the natural-text prompts the `measure_flash_next_accept.py`
    A/B above uses), mono+MTP server on the default build (router guard ON, bit-exact normalize), b1 4096→128 ctx 8192:
    accept len 2.29 / 2.56 (mean 2.42), decode 41.5 / 46.3 tok/s. Same conclusion as above — default build ≥ native,
    no 1.85 — now reproduced on a second prompt set; `bench_results/20261130_145403_mono_graph_b1_4096-128_r2`
    (native same-shape random-ids baseline = 2.23, `20261127_155010`). The live server serving this also carried
    `/server_info` `router_guard` = `rows 1109136, recomputed 79671, corrected 494, unflagged 0`, so `unflagged 0`
    now holds over a ~13× larger real-traffic recompute sample than the single A/B run's 8-rank 83088. **Confirmation,
    not a new mechanism:** the two knobs remain "correctness at no measured cost" per the Disposition above — do not
    cite either as an accept or a speed win. `bench_flash_next.py` acc columns read
    the server's per-request `spec_accept_length`, so an attach-mode run costs no extra server launch.
  - **No-MTP speed on the default build: 46 tok/s is fully kept (11-30 evening, cards freed). The last unmeasured
    cell — and it closes the speed side of the premise.** The worry was that the bit-exact `normalize` (4-wave
    LOAD but every wave replays the 40-step ascending chain via LDS, ~4× the redundant work of the folded tree)
    might give back the gemv-2 split-K speed, dropping the default build to the ~41 that the full revert measured.
    It does not. Three arms, same tree, b1 512→64 mono+graph (no MTP), `--repeats 3`, TPOT mean / decode tok/s:

    | arm | hipcc flags | TPOT ms | decode tok/s |
    |---|---|---:|---:|
    | default (bit-exact normalize + router guard ON) | none | 21.62 | **46.25** |
    | folded normalize + guard ON | `-DFLASH_NORMALIZE_FOLDED` | 21.78 | 45.94 |
    | folded + guard OFF (pure full split-K) | `-DFLASH_NORMALIZE_FOLDED -DFLASH_ROUTER_GUARD_DISABLE` | 21.13 | 47.33 |

    `bench_results/20261130_151033` / `_151742` / `_152620`. Default **46.25** vs pure-split-K **47.33** — a 2.3%
    gap that sits just above the within-day spread (default singles 46.33/45.79/46.63, split-K 47.57/47.34/47.08),
    so the honest reading is the two knobs cost ~1 tok/s at most, all within the 46 band. The **41 was the full
    revert of split-K, not the normalize/guard knobs** — that is the whole speed cost attributed correctly at last.
    With the accept A/B above (split 2.81 / exact 2.75, both ≥ native, no 1.85) this means **split-K speed and
    native-level accept are not a trade-off after all**: the default build serves ~46 tok/s no-MTP and ≥ native
    accept with MTP simultaneously. Do not cite the 1 tok/s as a reason to prefer the folded build — the guard and
    the bit-exact normalize are kept.
  - Still OPEN on this build: per-module `verify_flash_next_{gdn,qsa,hc,moe,ple,io,tp8}`, a serving shadow pass
    (this run logged the usual 1 non-fatal full-model logits failure, nrmse 0.0787, byte-identical on all 8 ranks
    = reference jitter, self-downgrading), and the full accuracy acceptance, which still fails for the
    reasons above and is untouched by any of this.
  - **Source/artifact re-audit (2026-12-01): evidence limits for the claims above.** The guard/normalize work
    and both tools are committed in `1e4f798 fix: split-k mtp`, directly after `e366c03`; they are no longer
    uncommitted. All five frozen `kernel.cpp` copies and compile flags in the successful exact/split accept
    runs and the three no-MTP speed runs match the current Qwen source/configurations. Raw reports confirm
    exact/split accept lengths 2.7500/2.8056 and default/pure-split no-MTP decode 46.25/47.33 tok/s. The
    accept tool's 47.77/49.29 tok/s include prefill; keep these separate from decode throughput. These runs
    support high MTP accept and fast no-MTP decode on the same build, but are different workloads and do not
    establish same-request native-equivalent accept at 46.25 tok/s. The accept tool compares two mono builds,
    with no native arm; neither guard nor exact normalize showed an accept improvement in these samples.
    Corrections to earlier counter interpretations: `corrected` increments for each changed BF16 logit
    (`kernel.cpp`, `exact != current`), not for a changed top-10 set or a distinct row. Thus 67/494 corrections
    cannot be converted into expert-flip counts/rates. `unflagged` audits missed midpoint flags only under
    `FLASH_ROUTER_GUARD_VALIDATE`; zero in an ordinary build provides no missed-change evidence. Even VALIDATE
    checks only experts inside the boundary margin. The source explicitly calls the 2^-16 tolerance an
    empirical bound, not a proof: sampled bit-equality does not establish that the guard can never miss a
    one-pass difference on arbitrary inputs. Full native accuracy acceptance remains open as recorded above.
    The historical ~112k live-serving accept-length 1.85 observation still has no established root cause;
    later short-prompt A/B results do not reproduce or diagnose that exact workload. A concrete same-service
    workload control is `bench_results/20261130_111805_mono_graph_b1_4096-512_r1/results.json`: its four turns
    have per-request accept lengths 2.2555, 1.9394, 1.8893 and 3.3032 without a build change. This demonstrates
    substantial variation across conversation turns, not the cause of the original 1.85 observation. Content,
    context/state and measurement windows need matched controls; the previously suspected long-context cache
    issue also remains a hypothesis, not a confirmed explanation of the accept drop.
- Mono decode perf (11-24, operators #1–#11 in the doc): b1 512→64 eager TPOT 31.01 ms, +graph 26.23 ms
  vs native+graph 45.5 ms — mono is now ~32%/42% faster per token eager/graphed. Was 94.7/90.1 ms before
  #1–#11. Bit-exactness verified for #1 and #11; #2–#10 pending. The full b1/b2 matrices in the doc are
  still pre-optimization (11-09/11-10) and need a rerun; latest runs:
  `bench_results/20261124_qsa_splitk_eager` / `…_graph`.
- **QSA `softmax+attn` (stage 412) is split-K over the selected tokens (11-24, #11).** One wave per
  (row, head, 64-token split) instead of per (row, head, 64 columns): 24 waves at b1/512, 99 at the
  2051-token budget; a lane owns 4 of the 256 columns so one 8-byte load covers a token, and each value
  row is read once per head instead of column by column. The per-(row, head) combine runs on the last wave
  to arrive (atomic counter, no extra grid barrier), with `glc slc` loads so the fp32 partials are not
  served from a stale L1. **The split width must stay native's Triton `BLOCK_N` and each wave must take the
  max over the score *prefix* through its own split**, so the in-order combine rescales by
  `alpha = exp2(prev_max - cur_max)` and replays native's flash-attention chain block for block. Taking one
  global max and adding the partials flat also compiles and passes, but triples the error against native
  (core nrmse 5.7e-4 → 1.6e-3 at length 2048); the prefix max restores 23 of 24 cases to the old kernel's
  exact nrmse, 20/24 bit-identical (the rest differ by a few ULP from intra-block fmaf reassociation, with
  max-abs error vs native unchanged). Value staging is `QSAStage = 16` loads in flight — a whole 64-token
  split at once needs 256 VGPRs and spills 84 B/lane; at 16 the kernel is 115 VGPRs with no spill (the
  pre-#11 kernel was 192 VGPRs / 102 SGPR spills). Verified: `verify_flash_next_qsa` 384/384 at context
  4096 (all layers/ranks), 16384 and 262144, eager + graph replay; both serving runs reported
  `serving_shadow_passed` with graph replay bit-equal to eager on all 8 ranks. Stage 412's own new
  duration is still unmeasured — the stage-timing run OOMed because another TP8 server took the cards.
- **QSA verify index-score coalesce (2026-11-27, edit-only, bit-exact by construction, NOT device-verified).**
  Live serving showed native+MTP beating mono+MTP at high context (native ~58 ms/verify-forward @93k vs mono
  ~64 ms @ the *lower* 63.5k), so at equal context native's Triton QSA verify is faster — the earlier "mono
  wins long-context" claim from AGENTS does not hold for the MTP-verify path. Cause read from `qsa.cpp`
  index-score loop (now ~278): it iterates `(row, group)`, and in a TARGET_VERIFY batch the 4 (or 2×4) rows
  are `repeat_interleave(DRAFT_TOKENS)` of the SAME request, so every row of a request resolves the same
  `slot` and reads the **same `compressed_keys` row**, but as separate waves → the whole compressed table is
  streamed to DRAM `DRAFT_TOKENS`× (memory-bound, grows with context; this is why the gap worsens at long ctx).
  Fix: for `verify_requests>0`, one wave handles all rows of one `(request, group)`; the compressed key is
  loaded once (`ck0/ck1`, since IndexDim=128 = two 64-lane strides) and dotted against each row's
  `index_queries`. With the QSA build's `-ffp-contract=off` the per-head dot reduces with identical operand
  order, and `float(bf16)` is exact, so every score is bit-for-bit unchanged — only the key traffic drops to
  1/DRAFT_TOKENS. Draft-group size is derived in-kernel as the leading run of equal `requests[]` (distinct
  requests never share a req_pool_index), so no ABI change. Non-verify decode path is the untouched original
  loop (byte-identical). No new barriers (409 still one grid_sync after the loop). hipcc `-fsyntax-only` clean.
  Softmax+attn (stage 412) has the same repeat-read idea but the selected 512-token set differs per draft
  row, so the KV there is NOT shareable — left alone. OPEN: `verify_flash_next_qsa` (short + long ctx, eager
  + graph), a serving shadow on this build, and a confirm the index-score stage is the verify bottleneck
  (grab verify-step stage timing 407/409/412 in an exclusive window) before any perf claim.
- Full 20-case native+graph data: `bench_results/20261110_native_graph_{grid,16-1024,b2_2048_rerun}/`.

## DeepSeek-V4.1-Flash-1017 compatibility check (2026-12-02, user-requested)

- Model: `/public/home/yinyue2/modelscope/models/deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/master`.
  Download now includes all 48 indexed safetensors shards, tokenizer and weight index. Read all shard
  headers: 96,085 tensors, 510,286,023,000 tensor bytes (475.24 GiB), exactly matching index metadata;
  every indexed tensor exists in its shard and each file size matches its header/data extent. This is
  a structural check, not a payload checksum. Tokenizer loads locally and round-trips Chinese text.
- Actual installed versions are now SGLang `0.5.18+glm.g0979129`, Transformers `5.12.1`
  (the older DTK SGLang version above no longer describes this install).
- Checkpoint declares `architectures=["DeepseekV41ForCausalLM"]`, `model_type="deepseek_v41"`,
  nested text/vision configs, FP8 weights with FP4 experts, and no `auto_map`.
  Installed SGLang has only V4/V4-NextN/V4-DSpark entries; neither SGLang nor Transformers registers
  `deepseek_v41`. Installed V4 also lacks Engram and V4.1's KV/index/candidate source-layer machinery,
  so changing the architecture name to V4 would not supply the missing implementation.
- Rechecked after download: SGLang `get_config(..., trust_remote_code=True, local_files_only=True)`
  fails with `ValueError: ... model type deepseek_v41 ... Transformers does not recognize this architecture`.
  A CPU-mode `sglang.launch_server` startup check fails at the same config-loading stage, before weights;
  log: `/tmp/deepseek_v41_flash_support_20261202_114256/cpu_startup.log`.
  No serving process remains. No installed packages or model files were changed.
- Shared GPUs remain occupied (latest sample: card 2 VRAM 7%); no GPU model-load attempt was made.
  Need a V4.1-capable SGLang implementation compatible with gfx936 before a meaningful TP8 launch.
- Upstream version lookup (2026-12-02): v0.5.21 first lists DeepSeek-V4.1 Flash as a new model
  and contains `configs/deepseek_v41.py`; v0.5.22 adds end-to-end gfx950 serving (PR #41308).
  Current cookbook's AMD example uses `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`.
  These establish model/MI35x support, not gfx936 support; no verified gfx936/DTK V4.1 build was found.
  Upstream v0.5.22+ requires Python >=3.11 (this environment uses Python 3.10).
  Sources: https://github.com/sgl-project/sglang/releases/tag/v0.5.21,
  https://github.com/sgl-project/sglang/releases/tag/v0.5.22,
  https://github.com/sgl-project/sglang/pull/41308,
  https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx.
  Cookbook still has a stale pre-release warning; use release notes and tagged source for first-release facts.

## SGLang upgrade to 0.5.21 (2026-12-02, user-requested)

- Installed official PyPI `sglang==0.5.21` CPython 3.10 wheel with `pip install --no-deps`.
  Wheel SHA256: `0f7202ac852a46e3f478c18cd91448a2277792e532269bb6e2cf987dfe260857`.
  Only SGLang changed; Torch 2.11 DTK, Triton, AITER, TileLang and sglang-kernel 0.4.6.post1 remain
  at their existing DTK-compatible versions. Upstream default dependencies instead request Torch 2.13,
  sglang-kernel 0.4.7 and several CUDA packages; they were not installed over the gfx936 stack.
- Backup of the former installed SGLang tree, dist-info and CLI scripts:
  `/tmp/sglang_upgrade_0521_20261202_141734/sglang_before.tar.gz`.
  Package snapshots, dependency differences, install/check logs and `upgrade_summary.json` are next to it.
- PASS: metadata and module versions both 0.5.21; `python3 -m sglang.launch_server --help`;
  local V4.1 `get_config` now constructs `DeepseekV41Config`, remaps to `DeepseekV4ForCausalLM`, and reads
  hidden_size=5120, layers=40, experts=384 and Engram layers [1,14]. The unknown-model-type failure is fixed.
- FAIL: full `ModelConfig` import reaches Quark MXFP4's unconditional HIP import and raises
  `ModuleNotFoundError: No module named 'aiter.ops.triton.gemm'`. Existing DTK AITER has the old flat
  `ops/triton/gemm_afp4wfp4.py` layout and lacks the required fused split-cat module entirely.
  No fake modules, installed-source edits or substitute kernels were introduced to hide this incompatibility.
  `pip check` also reports the retained upstream/DTK dependency mismatches (baseline already failed).
  The package upgrade is installed, but serving compatibility is not established; a matching AITER/DTK
  integration is still needed before this upstream build can initialize a model on gfx936.
- Follow-up comparison against the backup: the 0.5.18 Hygon build also contains the same fused
  AITER split-cat import, but guards it with `if _is_hip and not _is_hcu` (and imports `is_hcu`).
  Upstream 0.5.21 uses only `if _is_hip`, so this host now enters a path the vendor build skipped.
  Thus the observed failure is specifically a lost HCU import guard, not evidence that simply updating
  AITER is sufficient. Matching HCU/DTK adaptations are needed for upstream 0.5.21 serving.

## Restore the 0.5.18 HCU import policy on 0.5.21 (2026-12-02, user-requested)

- Applied `tools/patches/sglang_0_5_21_hcu_imports.patch` to installed SGLang 0.5.21.
  It restores the former `is_hcu()` detector (gfx936/gfx938/gfx928) in `srt/utils/common.py` and changes
  Quark's optional AMD FP4 import group to `if _is_hip and not _is_hcu`, exactly the 0.5.18 policy.
  No kernel implementation, arithmetic, weight format or V4.1 model config was replaced.
  Reapply on a clean 0.5.21 install with:
  `patch -p1 -d /usr/local/lib/python3.10/dist-packages < tools/patches/sglang_0_5_21_hcu_imports.patch`.
  Backup of the two pristine 0.5.21 files: `/tmp/sglang_upgrade_0521_20261202_141734/sglang_0521_before_hcu_patch.tar.gz`;
  before/after SHA256 hashes are in `hcu_patch_manifest.json` next to it.
- PASS on the actual device: `is_hip=True`, `is_hcu=True`, Quark imports without loading the missing
  AMD FP4 kernels; full V4.1 `ModelConfig` construction and `DeepseekV4ForCausalLM` import succeed.
  Both installed file hashes match the saved patch, and reverse-patch dry-run passes.
  This clears the AITER import blocker without updating AITER or other DTK dependencies.
- TP8 launch after the shared-GPU idle gate passed: all ranks initialized communication and began loading
  the real checkpoint. Checkpoint is on NFS (`10.16.1.223:/public4/home/yinyue2`); loading progressed to
  18/48 shards over ~10 minutes, with long mmap reads (thread dump in `loading_thread_dump.txt`).
- A separate backend contract check found a conclusive later blocker before waiting for the remaining
  NFS reads: `DeepseekV4HipRadixBackend` has no `forward_low_ratio_sources`, but V4.1's model calls it for
  its low-ratio source layers (`deepseek_v4.py`); `DSV4AttnMetadata.get_flashmla_metadata(1)` and `(2)`
  both raise `ValueError`. The actual config needs compression ratios [0,1,2], while this HIP backend
  only handles [0,4,128]. Evidence: `hcu_patch_backend_contract.log`.
  Therefore this import patch does not establish V4.1 serving support on HIP. Keep these missing runtime
  paths explicit; skipping them would drop required attention computation.
- Stopped only this attempt's own process group (587874) after 702.75 s; health never became ready and
  no generation ran. No remaining members of that process group. Applied import patch remains installed.
  Logs, launch argv, stop reason, checks and updated `upgrade_summary.json` are under `/tmp/sglang_upgrade_0521_20261202_141734`.
- Live hardware audit during this run: all eight devices report `BW1101`,
  `gfx938:sramecc+:xnack-`, 95 whole GiB from `total_memory // 2**30` (approximately 96 GiB/card).
  The original gfx936/64-GiB machine description is stale for the current execution environment.
  The restored HCU detector covers gfx938 too, so the policy and the HIP backend blocker above still apply.
  Final hy-smi after cleanup: 0% compute on all cards, VRAM 0-1%; no test server left running.

## DeepSeek V4.1 DTK bring-up (2026-12-02, real-weight text serving verified)

- User clarified that they maintain Hygon DTK and want us to implement the adaptations locally.
  Implemented locally using SGLang 0.5.21 and the existing DTK Torch stack.
- Added editable opt-in plugin `compat/sglang0521` (`sglang-dtk-v41`, installed --no-deps), enabled by
  `SGLANG_DSV41_HCU=1`; launcher `launch_deepseek_v41_dtk.sh` sets eager TP4, ctx 512, max running 1,
  Triton MoE flag but plugin handles FP4 experts, no overlap/radix, BF16/FP32 reference math.
  Plugin chooses a subclass of upstream generic `DeepseekV4AttnBackend`: preserves upstream V4.1
  compression, index selection, candidate blocks and shared KV; overrides attention core using paged-cache
  dequantization + FP32 torch sparse attention with an attention-sink denominator. No computations skipped.
- Plugin currently also restores functional HCU fallbacks for RMSNorm, block-32 FP8 dense linears
  (cached BF16 dequantized weights + per-32 power-of-two FP8 activation rounding), packed FP4 routed MoE
  (expand selected experts only, FP32 clamp/SiLU, router weights before down-projection quantization,
  route_scale fused in top-k), shared-expert clamp/SiLU, reference KV RMSNorm/RoPE stores, combined FP4
  indexer payload/scale pages (upstream HIP default uses incompatible gfx950 split layout).
  These are bring-up reference implementations, not performance claims. FP8 cache keys include pointers
  and tensor version counters; no online-weight-update acceptance has been established.
- Numerical checks PASS: `tools/verify_deepseek_v41_dtk_attention.py --device 0` independently decodes
  cache bytes across page boundaries and compares attention to a float64 oracle (empty/partial/full rows,
  attention sinks); `tools/verify_deepseek_v41_dtk_moe.py` independently checks FP4 bytes, activation
  rounding and per-token routed W4A8 math. Both passed on this environment.
- Debug artifacts: `/tmp/deepseek_v41_dtk_port/`. PR #41308 diff and file list downloaded there as references.
  Reduced dummy model config in `tiny/` uses original 5120/2304 geometry, 5 layers, 8 experts top-2,
  ratios [0,2,2,1,1], KV/index sources [1,3], candidate source 3, tiny Engram layer 1, vision off. This is ONLY a plumbing
  test; successful dummy generation must never be described as real-model acceptance.
  Reduced server is STOPPED; historical PID is stored in `tiny_pid`; port 31042; `tiny_server.log`.
  Check first `Scheduler hit an exception` block, not the huge trailing compiler/crash-diagnostic output.
- Resolved reduced-server failures so far: unsupported negative SWA replay CLI flags (removed; default off),
  chunked-prefill must be multiple of page 256 (set 256), missing vLLM `_C.rms_norm` (native torch fallback),
  CUDA-only per-token quant JIT (`cuda_fp8.h` missing; reference FP8 linear), CUDA-only fused main KV
  norm/RoPE JIT (Triton store), missing AITER fused clamp_act_mul (reference shared MLP), HIP index pool
  combined buffer None (layout override). Later real-weight acceptance is recorded below.
- Checkpoint staging: copied both ~94.56 GiB Engram shards and a few regular shards to
  `/tmp/deepseek_v41_local/master`; stopped the 4-thread copier because cold NFS reads were extremely slow
  (~400 s for some 6.9 GiB files). `/tmp/deepseek_v41_view/master` has ALL 48 shard paths, each a symlink to
  completed local copies or the original NFS file, plus config/tokenizer metadata links. Safe complete view
  for the real launch; never use incomplete `deepseek_v41_local/master` as a standalone checkpoint.
  Copied files include 47/48 and 05/11/17; inspect actual directory for the complete set.
  Launcher uses NFS prefetch, one thread/rank, which disables competing multithreaded mmap loading.
- The notes below record intermediate failures; final successful real-weight serving follows them.

- Latest user steering: do not use occupied physical GPUs 0/2/4. Switched launcher to TP4 on physical
  GPUs 1/3/5/6, both HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES set consistently. Remaining GPU 7
  is unused by the service (temporary numerical checks on idle GPU 7 have completed). Launcher gates
  occupancy on selected devices only, never on excluded busy cards.
- TP8 reduced model reached ready and executed real prefill through all five layers (ratios 0/2/1,
  shared KV and candidate source), after all plugin adaptations listed above. A request returned zero
  completion tokens because max_total_tokens=512 left no allocator slack; raised to 4096 while keeping
  context_length=512. The later TP4 8-token test explicitly verified continuous decode.
- Added reduced Engram layer 1 with 10k rows and small hash buckets for plumbing tests. First such TP8
  launch hit external GPU memory imbalance before model load: invisible KFD processes on 0/2/4,
  ~95-100% compute. All our failed test processes stopped. User authorized avoiding those devices.
- For TP4, keep FP4 experts packed (~70 GiB weights/rank) and offload the ~189 GiB Engram tables to CPU.
  Plugin supplies CPU per-rank HostTable without cudaHostRegister or GPU direct host reads; selects rows
  on CPU, converts fp8/e8m0 to bf16, copies only selected rows to HCU, and uses upstream TP all-reduce.
  Launcher enables host table + per_rank layout. Both small and real Engram cases subsequently passed.
- Revised NFS staging resumed with sequential 32-MiB reads, 2 threads, fadvise(SEQUENTIAL), and updates
  view symlinks as local copies complete. COMPLETED: all 48 files (~475.3 GiB); progress/result JSON in artifact dir.
  Fast hot shards copy ~1s/GiB; cold shards ~40-110s/6.9GiB so far. Do not kill unrelated copy/download jobs.

- TP4 reduced model WITH CPU Engram now passes actual continuous generation: 8 output tokens,
  finite output logprobs, zero retractions; artifact `tiny_generation.json`. Uses ratios [0,2,2,1,1],
  shared KV/index sources and candidate source. Disabled `SGLANG_OPT_USE_TOPK_V2` and selected
  `--dsa-topk-backend torch` to avoid CUDA-only decode metadata JIT. Max total tokens is 4096.
  Random/dummy weights still establish plumbing only, not real-model accuracy.
- First complete model TP4 attempt OOMed during parameter construction, before shard loading:
  stock non-AITER FP4 expert scales were allocated FP32. Plugin now requests checkpoint-native
  `torch.float8_e8m0fnu` scale storage (~12 GiB/rank saved, same power-of-two values), and the CPU
  FP4 oracle now verifies both E8M0 and FP32 scale storage exactly. Real model subsequently loaded.
  Real server artifacts: `full_server.log`, `full_pid`, port 31041, under the artifact directory.
- Full checkpoint loaded successfully on TP4 with packed E8M0 scales: 48/48 shards, ~78-80 GiB/rank
  GPU weight usage and 47.2 GiB/rank CPU Engram. First cold load took ~1002 s. The next startup gate
  rejected `mem_fraction_static=0.90` (minimum ~0.912); launcher raised to 0.95, with explicit tiny
  4096-token KV allocation retained. First attempt log saved as `full_server_mem090.log`.
  Added `tools/verify_deepseek_v41_dtk_serving.py` for real-checkpoint arithmetic, continuous decode,
  finite logprobs, and 263-token (>256) chunked-prefill translation. Acceptance results follow.

- **Final numerical corrections and real-weight PASS (16:26).** The first full-model implementation
  started but answered unrelated questions (`full_server_v4cache.log`, `full_serving_checks.json`).
  Final implementation uses V4.1 main FP8 (per-32 E8M0) and compressed FP4 (per-16 E4M3) cache pages,
  reference HCU-safe pack/dequant in `cache.py`, explicit BF16 norm/RoPE rounding, upstream torch
  compression/pair-state handling for decode as well as prefill, FP8 activation rounding before BF16
  `wo_a`, and FP32 reference HC post mixing. These corrections were applied together; the individual
  contribution of each has not been isolated. Do not restore V4 cache layout just to bypass CUDA guards.
  Both pool selectors are overridden for this opt-in backend; the attention core never calls FlashMLA.
- `tools/verify_deepseek_v41_dtk_cache.py` PASS on idle physical GPU 7: FP8/FP4 cache reads/writes
  across page boundaries agree exactly with independent scalar rounding, including all seven FP4
  midpoint ties. Additional temporary checks: fused sqrtsoftplus routing agrees with torch for 1/16
  rows; HC split/combine agrees within ~1e-7; AITER HC post differs from the FP32 formula by ~0.4%
  nrmse, so final plugin uses the reference expression. No diagnostic process is left on GPU 7.
- `tools/verify_deepseek_v41_dtk_serving.py` **PASS on the complete downloaded checkpoint**:
  arithmetic `1+1` -> `2` (2 output tokens including stop), continuous decode ->
  `1,2,3,4,5,6,7,8,9,10` (20 output tokens), 263-token chunked-prefill translation -> `苹果`
  (2 output tokens including stop). All output logprobs finite. Log confirms prefill chunks 256 + 7.
  Results: `/tmp/deepseek_v41_dtk_port/full_serving_exact_checks.json`.
  These are functional smoke checks, not broad accuracy/performance acceptance.
- **Service left RUNNING** at `http://127.0.0.1:31041` (`/v1` OpenAI API), PID in
  `/tmp/deepseek_v41_dtk_port/full_pid`, log `full_server.log`, physical GPUs **1/3/5/6** only.
  Context 512, max running 1, eager, CPU Engram; no speculative decoding, graphs, or multimodal
  acceptance. Current hardware is gfx938/~96 GiB (see audit above), not the old gfx936 description.
  The full checkpoint view `/tmp/deepseek_v41_view/master` now links all shards to local cached copies;
  original NFS model files remain untouched. Cold load ~1002 s; complete local-cache reload ~1 min
  for weights plus startup/warmup. This is a correctness bring-up path with reference math.
- Reproduction after applying the tracked two-file HCU import patch above:
  `python3 -m pip install --no-deps --no-build-isolation -e compat/sglang0521`, then
  `DEEPSEEK_V41_MODEL_PATH=/tmp/deepseek_v41_view/master bash launch_deepseek_v41_dtk.sh`.
  Without the model-path override, the launcher loads the original downloaded NFS checkpoint.
  Do not commit these changes unless the user requests it.

## DeepSeek V4.1 TP8 performance work (2026-12-02, user-requested)

- User requested eight-card startup and performance measurement. Launcher now accepts
  `DEEPSEEK_V41_TP` (default 4) and honors `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` (default 1).
  TP8 run uses physical GPUs 0-7, TP=8, host table=0: Engram weights reside on GPU. Original checkpoint
  remains packed FP4/FP8 with E8M0 expert scales; all reference arithmetic corrections above retained.
  Current hardware is 8 x gfx938/~96 GiB, with ~75-77 GiB/device observed during serving.
- TP8 startup and complete-model correctness PASS: arithmetic, counting 1-10, 263-token chunked
  prefill translation, plus simultaneous 2/4-request arithmetic with finite logprobs. Artifacts in
  `bench_results/20261202_163915_deepseek_v41_tp8_gpu_engram/{correctness,concurrent_correctness}.json`.
- Performance config: context 1024, max running 4, max total tokens 4096, chunked prefill 256,
  mem_fraction_static=0.90, eager, no overlap/radix, stream_interval=1, metrics/cache report on.
  `tools/bench_deepseek_v41_dtk.py` reuses the benchmark's streaming timing helpers and definitions,
  saves JSON + CSV only (no new Markdown), random token ids seed 42, temperature 0, ignore_eos,
  fixed 64 generated tokens, one warmup and three timed repeats/case. Matrix: B1 inputs 64/256/512,
  B2/B4 input 64. Fresh-cache, exact output count and zero-retraction checks are enforced.
- First performance run INVALID: an external job allocated ~16 GiB on physical GPU 5 during the
  first case, then saturated its compute. Stopped only our benchmark and TP8 server; GPU 5 still
  showed 16% VRAM / 100% compute while every other device was idle, confirming external contention.
  Old JSON/CSV explicitly marked invalid; do not use their timing averages as uncontended results.
  User was asked to coordinate an idle window. GPU 5 subsequently released; all eight passed the
  idle gate and TP8 was restarted. No external process was signaled.
- Benchmark now checks idle-server GPU usage against a saved baseline and samples throughout;
  >5 percentage-point VRAM growth interrupts its own client and marks the run invalid. Samples
  are saved after each repeat, with monotonic wave start/end times and interruption errors.
  This memory-growth check does not detect every possible low-memory external workload.
- Current retry: `bench_results/20261202_165709_deepseek_v41_tp8_gpu_engram_retry`.
  PID in that directory's `server_pid`; pointers `/tmp/deepseek_v41_dtk_port/tp8_{run_dir,pid}`.
  Restart arithmetic PASS. Initial clean 64->64 result: TTFT 3.690 s, TPOT 391.90 ms,
  decode 2.552 tok/s, E2E 28.380 s (3 timed repeats). Remaining matrix in progress.

## DeepSeek V4.1 performance adaptation (2026-12-02 evening, ongoing)

- User flagged that a proper baseline should reach tens of tok/s and asked us to treat the low speed
  as an adaptation problem. Do not dismiss ~2.6 tok/s as normal hardware/SGLang performance.
  The original local backend was intentionally a torch reference path; now implement and validate
  fused HCU paths. No subagents or commits authorized.
- Timings audited: B1 streaming inter-token intervals really are ~0.39 s; server prefill timestamps
  match client TTFT within milliseconds. B2/B4 original wave throughput includes later admissions'
  prefill stalls. Driver now also reports `after_first_tokens_decode_tps`: tokens strictly after
  every request's first token divided by time to the final token. Keep the original wave metric too.
- Reference profile under `bench_results/20261202_214922_deepseek_v41_tp8_diagnosis/profile`:
  one decode step / rank 0 has 480 FP4 matrix dequant calls, 730 fake-FP8 rounds, 29,626 UNIQUE GPU
  kernels. CPU-only range counts are in `profile_summary_rank0_corrected.json` (exclude GPU annotation
  duplicates!). 64-token prefill has 9006 matrix dequant calls, 9256 FP8 rounds, 322778 GPU kernels.
  Profile durations include substantial profiler overhead and cross-rank export skew; use counts,
  not those durations as benchmark latency. Optional ranges: `SGLANG_DSV41_PROFILE_RANGES=1`,
  `profiling.py`; disabled returns original function at decoration time, no ordinary wrapper overhead.
- First uninstrumented complete baseline is `bench_results/20261202_215614_deepseek_v41_tp8_perf_completion`:
  B1 64->64 (3 repeats) TTFT 3.530 s, TPOT 383.12 ms, decode 2.611 tok/s;
  B4 64->64 wave decode 3.800 tok/s, after-all-first-tokens decode 4.637 tok/s.
  Previous afternoon retry was interrupted again by GPU 5 during B4's second repeat; first three
  B1 cases and B2 finished >4 s before the first sampled memory jump and are usable individually.
  That service later received SIGTERM at 19:09 and was dead when this user turn began (~21:44).
- New `moe_decode.py`: opt-in `SGLANG_DSV41_FUSED_DECODE_MOE=1`, rows 1-8 and H=5120,
  intermediate 288/576 (TP8/TP4). Gate/up GEMV reads packed FP4 + E8M0 scales directly, split-K=5,
  combines FP32 partials then rounds BF16. Activation keeps exact torch FP32 clamp/SiLU and routed
  weights BEFORE down quantization. Down GEMV reads packed weights and adds BF16 expert outputs
  in ascending expert-id order in FP32. No per-expert `.tolist()` / `.nonzero()` / BF16 weight buffers.
  Larger prefill batches keep the reference MoE. `SGLANG_DSV41_FUSED_FP8=1` uses a single Triton
  fake-FP8 rounding kernel throughout; NUMEL is runtime (constexpr caused many first-use compiles).
- `tools/verify_deepseek_v41_dtk_moe_decode.py` PASS: synthetic actual TP4/TP8 geometry, rows 1/2/4,
  outputs EXACTLY equal to reference. Local TP8 M4 module ~7.07 ms reference -> ~0.95 ms fused;
  TP4 ~10.39 -> ~1.62 ms (module-only, not model TPS). Real-weight checks layer 0/20/39, rank 0/7,
  rows 1/4, input amplitudes .1/1/10, eight selected experts: all 36 checks EXACTLY equal; artifact
  `/tmp/deepseek_v41_dtk_port/fused_moe_real_weight_checks.json`. Reference greedy random-prompt
  token outputs themselves differ across repeats; do not demand exact end-to-end tokens against
  one arbitrary reference run. Real module inputs + functional prompts are the acceptance checks.
- New `cache_triton.py`: opt-in `SGLANG_DSV41_FUSED_CACHE=1`, one launch each for main FP8 / extra
  FP4 cache quant+scatter, and direct paged dequant gather. Keeps existing torch RoPE before the
  compressed store, so rounding stays unchanged. GPU masking skips negative locs without dynamic
  boolean indexing / host sync. Tests compare FULL CACHE BYTES against torch, including negative
  locs, zero/signed zero, FP4 midpoint ties, cross-page locations, optional RoPE, rows 1/6/256.
  All tested bytes and dequant outputs exactly match. Cache verifier includes these comparisons.
- First fused eager full-model run `bench_results/20261202_222337_deepseek_v41_tp8_fused_decode`:
  all three real functional checks PASS. B1 64->64 (3 repeats) decode 5.136 tok/s, TPOT 195.30 ms;
  B4 wave decode 12.436 tok/s, after-all-first-tokens decode 22.382 tok/s (3 repeats).
  TTFT varied due to the initial NUMEL-constexpr compilation explosion; NUMEL/ELEMENTS now runtime.
  Not the final result yet; user expects substantially better B1, investigate host dispatch next.
- **HIP decode graph validated**: opt-in `SGLANG_DSV41_DECODE_GRAPH=1`, requires the three
  fused flags above. FULL decode, bs {1,2,4}, no padding, HIP_GRAPH_ACCUMULATE_DISPATCH=0;
  prefill eager, speculation/CP still rejected. All three functional tests and extra counting
  20-30 / 12+23 PASS; logs confirm actual decode `cuda graph: True`.
  `bench_results/20261202_224100_deepseek_v41_tp8_fused_graph`: complete, 3 repeats/case, no
  detected interference. B1 64->64 decode 15.952 tok/s, TPOT 62.687 ms, TTFT 2.909 s;
  B4 wave decode 17.677 tok/s, after-all-first-tokens decode 46.742 tok/s. B1 is 6.11x the
  complete reference result above. This server was stopped for the next experiment below.
- **Norm/active-head experiment**: `SGLANG_DSV41_FUSED_NORM=1` replaces reference RMSNorm and
  HC post with local Triton; reuses upstream `hc_combine_norm` for small decode tiles. The
  BF16 combine-before-normalize boundary is retained, as is tiny-batch stats-stream ordering.
  `tools/verify_deepseek_v41_dtk_norm.py` PASS: rows 1/2/4/8/64/256, widths 512/1280/5120,
  cast-before/after-weight. HC post exact; RMS maximum observed nrmse 2.25e-5 at rows=256,
  all small-row tested outputs exact. `SGLANG_DSV41_ACTIVE_HEADS=1` drops unused padded query
  heads inside the reference attention (TP8 8 real vs 64 padded); float64/active-vs-padded
  attention checks pass. Full-model functional and TP8 performance validation now PASS (results below).
  Validated current service pointer `/tmp/deepseek_v41_dtk_port/norm_run_dir`, directory
  `bench_results/20261202_225601_deepseek_v41_tp8_fused_norm_heads`, PID 1046300.
  New optimized wrapper `launch_deepseek_v41_dtk_tp8.sh` contains this configuration; generic
  `launch_deepseek_v41_dtk.sh` retains TP4/CPU-Engram/eager reference defaults for reproduction.
- Latest user preference: wait for external GPU work to finish before continuing; do not override
  the GPU idle gate. If a new external allocation appears mid-run, stop timing and mark affected data.
  Full model and tokenizer view remains `/tmp/deepseek_v41_view/master` (all 48 local cached shards).

## DeepSeek V4.1 optimized TP8 result (2026-12-02 23:05 Asia/Shanghai)

- Historical pass-1 service was **TP8 on physical GPUs 0-7, GPU Engram, full decode graph**, PID **1046300**,
  `http://127.0.0.1:31041/v1`, context 1024, max running 4, bs graph set {1,2,4}, no padding;
  prefill eager, no overlap/radix, stream interval 1. All six fast flags in
  `launch_deepseek_v41_dtk_tp8.sh` enabled. Native SGLang is 0.5.21 plus the tracked two-file HCU
  import patch and editable opt-in plugin; do not call the former torch-reference path a native
  performance baseline. The original TP4/CPU-Engram records above are historical, not current.
- Final run: `bench_results/20261202_225601_deepseek_v41_tp8_fused_norm_heads`.
  FULL five-case matrix complete, 1 warmup + 3 measured repeats/case, fixed random token IDs;
  `perf/results.json` complete=true, no invalid_reason. All GPU memory samples remained within
  the external-allocation gate. Telemetry cannot rule out every low-memory external job.
  Results (input -> output, decode only):
  - B1 64->64: **20.178 tok/s**, TPOT **49.561 ms**, TTFT **2.919 s**, E2E **6.041 s**.
  - B1 256->64: **20.298 tok/s**, TPOT 49.266 ms, TTFT 4.731 s.
  - B1 512->64: **20.274 tok/s**, TPOT 49.325 ms, TTFT 9.353 s.
  - B2 64->64: wave decode **18.951 tok/s**; after-all-first-token decode **33.303 tok/s**.
  - B4 64->64: wave decode **19.044 tok/s**; after-all-first-token decode **50.854 tok/s**;
    output throughput (includes first prefill) **15.910 tok/s**. These are aggregate, not per user.
  Keep both parallel metrics: later admissions' prefill pauses earlier decoders, so the whole wave
  is much slower than its final decode-only segment. No overlap is enabled.
- B1 matched-input improvement: reference **2.611** -> fused eager **5.136** -> fused graph
  **15.952** -> fused norm + real-head attention **20.178 tok/s** (**7.73x**). These are local
  adaptation comparisons, not a claim of parity with a mature vendor backend. All use the same
  64-token input SHA256 `ccc5033889daf9653a7db5fe19604c00229bee432951028ab3cbc81d03dfade3`.
  Comparison JSON: `/tmp/deepseek_v41_dtk_port/performance_comparison.json`.
- Full-model tests PASS: arithmetic, 1-10 counting, >256-token chunked prefill translation;
  additionally FOUR simultaneous different counting requests (1-11, 20-30, 40-50, 60-70) all
  exact and all logprobs finite. See `correctness.json`, `concurrent_correctness.json` in final run.
  Decode logs confirm graph replay. These are smoke checks, not broad model-quality acceptance.
- Module checks repeated after the final benchmark, one otherwise-idle service GPU 7:
  `module_checks/{cache,moe_decode,norm}.log` all PASS. Fused caches agree byte-for-byte with
  independent/reference rounding; synthetic MoE TP4/TP8 outputs exact; HC post exact, RMSNorm
  max observed nrmse 2.25e-5 (BF16 rounding at 256 rows). No test process remains on GPU 7.
- Reproduce optimized server (the idle gate prevents starting a second instance over this one):
  `DEEPSEEK_V41_MODEL_PATH=/tmp/deepseek_v41_view/master bash launch_deepseek_v41_dtk_tp8.sh`.
  The model-path env selects all 48 local cached shards; without it, the stable original downloaded
  checkpoint path is used. No original checkpoint file was changed. Benchmark:
  `python3 tools/bench_deepseek_v41_dtk.py --decode-graph --output-dir bench_results/<new-dir>`.
- `/tmp/deepseek_v41_dtk_port/{full_pid,tp8_pid,tp8_run_dir,bringup_manifest.json,full_server_info.json}`
  now point to this current service; `full_server.log` symlinks its log. Original TP4 pointer files
  and log preserved as `*.tp4_original*`. Manifest records the configuration, checks and source
  hashes. No git commit made.
- Remaining clear limitation: **large prefill still runs Python/per-expert reference MoE**. Even
  with fused FP8/cache/norm and real attention heads, TTFT is seconds (see above). Further work
  should implement a grouped FP4 prefill kernel and profile the optimized decode before claiming
  native backend parity. Speculation/MTP, longer contexts and >4 concurrent serving are not accepted.

## DeepSeek V4.1 next optimization candidates (2026-12-02, code review)

- User asked what optimization remains. This is candidate analysis, not measured new speedups.
  The existing profile is the OLD reference path: do not rank current fused-graph device time
  using its CPU range durations or its 29,626 kernel count. Profile the current ~49.6 ms decode
  step before choosing between the following decode changes.
- Prefill >8 rows still enters `moe.py:apply_fp4_moe`: Python loop over `unique(ids).tolist()`,
  dynamic `nonzero`, per-expert FP4 -> BF16 expansion and individual GEMMs. Highest-confidence
  remaining response-latency target: GPU routing plus grouped packed-FP4 W4A8 prefill GEMM.
- Decode `moe_decode.py` still separates split-K combine, BF16 rounding, FP32 clamp/SiLU,
  route weighting, BF16 rounding and FP8 activation quantization. Fuse the epilogue while keeping
  both BF16 boundaries and route weighting before FP8 quantization. Tune GEMV tiles/split-K for
  actual gfx938 batch 1/2/4. Any benefit needs module and full-model timing, not extrapolation.
- Attention is still gather/dequant -> BF16 temporary -> FP32 BMM/softmax/BMM. A fused paged
  sparse attention kernel can avoid these intermediates, but must preserve SWA + selected
  compressed candidates, distinct FP8/FP4 cache layouts, invalid-slot masking and sink denominator.
- Dense block-FP8 linears retain a persistent expanded BF16 weight cache and do fake-FP8 rounding
  then BF16 F.linear; this is not a native W8A8 GEMM. A gfx938-compatible quantized GEMV/GEMM
  backend may reduce weight bandwidth/VRAM; hardware/backend capability and benefit need checks.
- Scheduler overlap is currently disabled. Prefill pauses admitted decoders: B4 final decode
  segment 50.854 aggregate tok/s vs full-wave decode 19.044. First fix slow prefill, then validate
  batching/overlap and graph-input refresh. Do not present the final-segment rate as end-to-end.

## DeepSeek V4.1 optimization pass 2 (2026-12-02, completed; service STOPPED)

- User explicitly requested: **stop the service/test processes and free GPU resources after
  optimization is complete**. Do not leave a serving process running at the end of this task.
- Artifacts/current candidate server:
  `bench_results/20261202_230930_deepseek_v41_tp8_optimization2`, PID 1079061;
  pointer `/tmp/deepseek_v41_dtk_port/optimization_run_dir`. Previous service 1046300 stopped.
  Initial candidate 1079061 failed a cache-view startup assertion; fixed and replaced by 1093584.
  Final full-model acceptance now PASS, and 1093584 has been stopped (details below).
- New opt-in `SGLANG_DSV41_GROUPED_PREFILL_MOE=1`: `moe_prefill.py` GPU-routes tokens by expert
  with a scan, runs packed-FP4 grouped BF16-MFMA GEMMs, rounds gate/up to BF16, applies FP32
  clamp/SiLU/routing weights then BF16 + per-32 FP8 rounding, and combines BF16 down results
  in ascending expert-id order. Assumes normal top-k uniqueness per token. No CPU `.tolist`,
  dynamic `nonzero`, or expanded per-expert BF16 weights. Decode <=8 rows keeps its GEMV path.
- `SGLANG_DSV41_FUSED_MOE_ACT=1` fuses decode split-K combine + activation + FP8 rounding.
  `SGLANG_DSV41_MOE_GATE_BN=16`, `SGLANG_DSV41_MOE_DOWN_BN=auto` (8 for B1, 16 otherwise)
  selected from graph-replay module tuning. All 48 tile/batch combinations tested bit-exact vs
  the existing fused GEMV. Best per-module B1 0.241 -> 0.223 ms, B4 0.900 -> 0.813 ms.
- `tools/verify_deepseek_v41_dtk_moe_prefill.py`: TP4/8 geometry, 1/9/64/256 rows, crowded expert
  PASS. Actual 384-expert TP8 synthetic module checks PASS: 64-row 155.74 -> 6.06 ms;
  256-row 261.76 -> 11.18 ms. Module numbers, not whole-model improvements.
- `tools/verify_deepseek_v41_dtk_real_moe.py`: 72 real-weight TP8 checks PASS (layers 0/20/39,
  ranks 0/7, rows 1/4/64/256, amplitudes .1/1/10). Most exact; max observed nrmse under 1e-5.
  JSON in current run `real_moe_checks.json`; logs in `module_checks/`.
- `SGLANG_DSV41_PAGED_DECODE_ATTN=1`: new `attention_decode.py` reads raw paged FP8/FP4 KV,
  computes per-chunk FP32 QK/online softmax/PV and merges with the attention sink denominator.
  No gathered BF16 cache or torch BMM/softmax intermediates. Cache dequant retains BF16 boundary.
  `verify_deepseek_v41_dtk_attention_decode.py` PASS: B1/2/4, empty/partial rows, negative ids,
  all three extra-cache modes (none/FP8/FP4), padded-query strides, graph replay with changed
  lengths. FP4 B1 module 0.120 -> 0.071 ms; all tested nrmse <0.0005.
- Fresh BASELINE optimized-graph torch profile captured before pass-2 changes. Graph tracing is
  incomplete on many ranks: rank 0 only 2 layers, ranks 1/2/4/5/6 no graph nodes. **Ranks 3/7
  have all 40 gate/up + 40 down kernels and 83 all-reduces**, 5794 kernels per decode step;
  use `baseline_profile_summary_rank3.json`. All-reduce timings are distorted by profiler and
  inter-rank export skew; use uninstrumented benchmarks for latency. Do not cite rank-0's
  partial 452 kernels / 164 ms as a whole decode step. Rank-3 MoE GEMV kernels total ~9.3 ms,
  torch top-k ~4 ms, many remaining casts/pointwise kernels. No native-backend parity claim.

## DeepSeek V4.1 pass-2 acceptance and resource release (2026-12-02 23:32 Asia/Shanghai)

- **NO MODEL SERVICE IS RUNNING.** At the user's request, stopped the optimized service after
  correctness, benchmarks and profile capture. Last server PID 1093584; all 11 recorded process
  group members exited, port 31041 closed, no live SGLang/test worker left. GPU compute 0% on
  all eight; VRAM fell from ~78-81% to 0-1% at final recheck (initial release sample 0-3%).
  Do not start a server automatically without new user work requiring it. No unrelated job killed.
  Shutdown proof: current run `shutdown.json`; `/tmp/deepseek_v41_dtk_port/bringup_manifest.json`
  has running=false and checks_complete=true. PID pointer files are historical, not live services.
- Startup issue fixed before performance: SGLang's KV getters can return BF16/int8 typed views of
  raw bytes. New paged attention now `.view(torch.uint8)` on both buffers before byte addressing.
  Added matching typed-view unit checks, all PASS. Initial failed log retained as
  `server_failed_cache_view.log`; it is not the final validated server log.
- Final complete matrix: `bench_results/20261202_230930_deepseek_v41_tp8_optimization2/perf`.
  Identical model, TP8/GPU Engram, context 1024/max running 4, chunk 256, no overlap/radix,
  graph bs {1,2,4}, stream interval 1, fixed inputs and 3 repeats. Complete=true, no invalid_reason.
  All input hashes match the preceding five-case matrix.
  - B1 64->64: **TTFT 307.205 ms**, TPOT **43.822 ms**, decode **22.841 tok/s**, E2E **3.068 s**.
    Previous: 2918.598 ms / 49.561 ms / 20.178 tok/s / 6.041 s. Decode sample stdev 0.842 tok/s;
    use the three-run mean, not the best 23.36 sample.
  - B1 256->64: TTFT **669.100 ms**, decode **23.281 tok/s** (previous 4731.234 ms / 20.298).
  - B1 512->64: TTFT **1227.311 ms**, decode **23.287 tok/s** (previous 9352.745 ms / 20.274).
  - B2 64->64: wave decode **35.552 tok/s**, final decode segment **38.611 aggregate tok/s**,
    output throughput **33.251 tok/s**, mean TTFT 445.587 ms.
  - B4 64->64: wave decode **49.283 tok/s**, final decode segment **58.784 aggregate tok/s**,
    output throughput **47.045 tok/s**, mean TTFT 743.430 ms, E2E 5.442 s.
    Previous B4 wave 19.044, segment 50.854, output 15.910; thus end-to-end output throughput
    improved ~2.96x, while decode segment improved ~1.16x. Do not mix these different metrics.
- Full-model arithmetic/counting/chunked-prefill translation PASS; four simultaneous different
  counting requests PASS, with finite logprobs. 72 real-weight TP8 MoE checks PASS, plus synthetic
  grouped MoE (TP4/8 geometry, up to 384 experts), activation/tile tuning and paged attention
  layout/masking/graph-state checks. These are module and serving smoke checks, not broad PPL.
- Both prefill grouped MoE and the paged decode attention are active in final serving. Final
  complete graph traces (ranks 0/1/3/7) have 40 gate/up, 40 down, 40 fused activation and
  40 paged partial+finish calls. GPU kernel count **5794 -> 4412** per decode step vs pass-1
  complete traces. Other ranks can be partially visible due to HIP graph profiling limitations;
  see `final_profile_summary.json`. Profiling latency is NOT used as benchmark latency.
- `launch_deepseek_v41_dtk_tp8.sh` now enables all accepted pass-2 flags in addition to pass 1:
  GROUPED_PREFILL_MOE=1, FUSED_MOE_ACT=1, MOE_GATE_BN=16, MOE_DOWN_BN=auto,
  PAGED_DECODE_ATTN=1 (all prefixed SGLANG_DSV41_). Generic launcher keeps reference defaults.
  The optimized wrapper reproduces the validated configuration, but currently NOTHING is serving.
- Manifest records current source hashes, final checks/results and stop proof. Comparison JSON
  `/tmp/deepseek_v41_dtk_port/performance_comparison.json` adds `optimization2`; old results retained.
  No git commit. Syntax/compile and diff-whitespace checks passed.
- Remaining future work, outside this completed pass: dense FP8 still uses cached BF16 weights,
  routing/compression/HC still have torch fragments, scheduling overlap remains disabled, and
  speculation/long contexts/>4 concurrent acceptance has not been performed. Do not claim a
  mature native backend or peak hardware performance from these bring-up benchmarks.

# Upstream agent guide

This repository holds the AMD monokernels of SGLang. It is an SGLang general
plugin: `sgl_amd_mono/__init__.py` maps each HF architecture (and, where two
models share one, its model type) to a spec (`SPECS`), and SGLang imports that
spec only when the server runs with `--enable-amd-monokernel`. The spec admits
or refuses the setup, builds the kernels after the model loads, and runs the
steps it covers; every other step runs SGLang's own code.

This is the guide for contributing to this repository, written for coding
agents. Read it before you edit anything. It has three parts:

1. [Dev guide](#1-dev-guide): what belongs here and how to write it.
2. [Contribution guide](#2-contribution-guide): how to submit it.
3. [CI test guide](#3-ci-test-guide): how to test it.

Terms used below: a **Mono PR** is a pull request to this repository; a
**launch** is one persistent kernel launch, in which every workgroup (CTA) takes
tasks from the layer's **stages** and waits on flags other workgroups and GPUs
publish (a **hand-off**); **stock** code is the step as SGLang runs it without
the monokernels; a **width** is the row count a launch is built for.

[README.md](README.md) lists the supported models; each model's `spec.py`
docstring or package `README.md` describes what its launches cover, and its
recipe under `test/e2e/` (`<model>_server.py`) is how to launch it.

## 1. Dev guide

### What belongs here

1. **The model's forward and its kernels.** The step the monokernel takes over,
   its launches, and the build that prepares them.
2. **Speculative decoding.** The target-verify and draft steps of DSpark,
   DFLASH, MTP and EAGLE, the glue around them (accept, draft-KV inject, draft
   head, sampling) and their kernels.
3. **Small optimizations.** An improvement to the scheduler, PD disaggregation,
   CUDA graph capture and replay, an AITER op, or a copy removed.

**Kinds 1 and 2 live in this package.** They are large, specific to one model,
and change often. SGLang keeps only the interface
(`sglang.kernels.plugin_kernels.amd`, `sglang.srt.kernel_plugins.amd`); the
package decides for itself what it serves. **Kind 3 goes to SGLang** as an
ordinary PR that applies with or without the monokernels, turned on wherever it
applies and not behind a switch.

SGLang cannot see the code behind its interface, so an SGLang change can break
this package. The contract tests and the serving tests are what catch such
breaks (see [The SGLang contract](#the-sglang-contract)).

### Package layout

- One package per model, `sgl_amd_mono/<model>/`: `__init__.py` (the HF config
  constants), `spec.py` (admission, build and the forward), `draft.py` where the
  draft model's steps run on the kernels, `check.py` (the per-layer check mode)
  and one directory per ISA (`gfx950/`, `gfx1250/`) with the kernel builders,
  the layout and `runner.py` (buffers, peer handshake, kernel cache, launch
  wrappers, precompile). Models differ; read the model's package before assuming
  this layout, and copy the nearest existing model rather than starting blank
  (`deepseek_v41/` splits a layer into two launches, `glm53/` and `glm53_flash/`
  run a whole layer as one).
- The HIP device runtime every model shares is `common/`: the guard
  (`guard.py`), epochs, the mailbox and synchronization (`sync.py`), peer memory
  (`peer.py`), the plan and kernel cache key (`plan.py`), timeline stamps.
- **ISA directories do not overlap.** A file under `gfx950/` does not branch on
  another ISA or import from `gfx1250/`. When a new ISA needs a kernel another
  has, copy it and change the copy, so each can be tuned or removed alone; the
  model picks the directory once, from `common/arch.py`. A few Muse Spark files
  still branch on `GFX1250`; do not add more.
- Do not patch SGLang internals from this package. To replace an SGLang op from
  the plugin, check the first call against SGLang's bit for bit, agree on the
  verdict across ranks, and keep SGLang's op where they disagree
  (`deepseek_v41/glue/` is the reference).

### The SGLang contract

The package reads SGLang by name, so an SGLang refactor can break it. These
checks are static and run on CPU against the installed SGLang:

- A module that imports from `sglang` lists every name it reads in
  `SGLANG_READS`, by file (`"new.py|old.py"` for a file that moved between
  SGLang versions; `f(p)` for a parameter, `"x"` for a string literal).
  `test/unit/test_contract.py` checks each one.
- A forward that reproduces SGLang's own is pinned by source digest
  (`test/unit/test_<model>_forward_drift.py`). When a digest fails, read the
  SGLang change and update the copy before the digest, in the same commit.
- Every FlyDSL launcher's cache key covers its module's sources and every build
  parameter (`SOURCES = kernel_sources(__name__)`, checked by
  `test/unit/test_source_digest.py`). Build keys hold scalars only.

### Where a path runs

Decide where a path runs from what it needs, written in code: the ISA, the TP
size, the widths it was built for, the weight and KV layouts it reads. The
spec's `DeviceLimits` and `Requirements` state what the kernels are built for,
never the subset a benchmark used.

- **The whole setup cannot be served:** the spec refuses it at startup and
  names every reason (`config_disable_reasons` before the weights load,
  `model_disable_reasons` right after).
- **Some steps cannot be served:** they run SGLang's own code. The decision is
  made from the CUDA graph key alone, the same on every rank.
- **Route only the shapes that win.** The fastest design depends on batch size:
  one launch a layer at small batches, fused launches around stock GEMMs at
  medium ones, stock kernels beyond. A width where the launch loses to stock is
  not in the spec's widths.

Never fall back silently, and never return tokens from a failed step.

### Environment variables

The aim is that a user turns the monokernels on with `--enable-amd-monokernel`
and needs no other setting.

- Do not add an environment variable that would always be set the same way. If
  the new path should always run, make it the only path and delete the old one.
- Remove the debug and A/B switches you used while developing before the PR
  merges. Values found by a tuning sweep become constants or per-shape tables.
- A test hook enables test-only behavior; serving never sets it. The shared ones
  are `SGLANG_AMD_MONO_CHECK` (each covered layer against SGLang's own, eager
  only), `SGLANG_AMD_MONO_FAULT_INJECT` (a stalled wait, for the fail-stop
  tests) and `SGLANG_AMD_MONO_TIMELINE` (per-workgroup stage stamps). New ones
  take the `SGLANG_AMD_MONO_` prefix.
- If the model needs an SGLang or AITER environment variable, declare it in the
  spec's `Requirements` so that startup names it when it is missing.

Many existing variables are tuning switches left from development. They are
being cleaned up; do not add more like them.

### Invariants

A reviewer checks each of these on every kernel PR:

- **Reader-scope release and acquire.** Every hand-off publishes at the scope of
  its reader: workgroup, device (`CM_DEV`) between workgroups, system (`CM_SYS`)
  between GPUs. No blanket fence.
- **Bounded, trapping waits.** Every wait on another workgroup or GPU runs
  inside the guard, with a deadline below SGLang's watchdog. A failed wait flags
  every peer and stops the launch on every rank.
- **Ranks decide alike.** Routing, fallback and fault decisions depend only on
  state every rank shares, or are agreed across ranks before any acts on them. A
  captured CUDA graph replays the decision made at capture.
- **Stateless launches.** Every launch argument is a per-width buffer, counters
  are indexed by the epoch, and nothing mutable carries from one launch to the
  next, so an eager step cannot change what a graph replay reads.
- **Built at load.** Buffers and kernels for every covered width are allocated
  and compiled at build. Nothing is compiled or allocated inside a step, and no
  launcher is built during graph capture.
- **In-place weights.** The kernels read the weights SGLang loaded. A weight
  that needs another layout or precision is copied once at build, and each copy
  is logged.
- **Declared numerics.** A stage is bitwise identical to the stock op it
  replaces, differs only in reduction order, or changes the arithmetic on
  purpose. Say which in the spec's `Numerics` bounds and in the PR, and test it
  accordingly. Every rank's output of an all-reduce is the same bits.

### Code style

- New source files start with the SPDX header used across the package.
- Comments state what the code cannot show: layouts shared with a kernel, units,
  where a constant came from. History and measurements belong in the PR.

## 2. Contribution guide

### The flow

1. **SGLang changes first, if the change needs them.** Open an SGLang PR for the
   interface or model support the package needs, and link it from the Mono PR.
   Keep this repository's `main` working with SGLang `main` at every step: to
   replace an interface, add the new one in SGLang, move this package to it,
   then remove the old one.
2. **Open the Mono PR against `main`** with the implementation and its unit,
   kernel and serving tests, and fill in the
   [PR template](.github/pull_request_template.md).
3. **Run the local checks:** `pre-commit run --all-files` and
   `pytest test/unit`. `pre-commit` refuses commits on `main`.
4. **Request the AMD PR test.** A maintainer adds the `run-ci` label
   (`run-ci-extra` for a change to attention, the KV cache or long sequences);
   see the [CI test guide](#3-ci-test-guide).
5. **Read the result** (the `AMD PR test` status and its PR comment) and fix
   what fails.
6. **Merge** with "Squash and merge" after the checks pass and a code owner from
   `.github/CODEOWNERS` approves.

### Pull request

- Title the PR `[Type] scope: Title` or `[Type] [HARDWARE] scope: Title`. Type is
  one of Feat, Fix, Refactor, Perf, Doc, Test, CI or Chore; the scope is a
  module or model name; the hardware tag is uppercase. The `PR Title` workflow
  checks the format.
- Name the SGLang commit or PR the change was tested against. When kernel or
  forward code changes, give accuracy results with the monokernels on and off on
  the same server, and per-user decode speed on and off, including past the
  largest width.
- Keep PRs small. Port each change onto current `main` and measure it alone
  there; numbers from another stack stay with that stack. Keep enabling a TP
  size or a model separate from a speed change.
- A new model adds, in the same PR: its entries in `SPECS`, its unit, kernel and
  serving tests and its recipe under `test/e2e/`, its entry in
  `scripts/ci/models.py`, a `README.md` in its package, one row in the README's
  supported-models table, and one line in `.github/CODEOWNERS` naming its owner.
  The CI's scripts come from the base branch, so until that entry merges the
  author gives the model's results by hand.
- Stage files by name. A GPU fault can leave core dumps in the working
  directory; set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` when running GPU tests.

### Reporting results

- Report only tests that ran, on the hardware they name. Say which cases were
  skipped or not run. A pass on MI355X does not qualify MI350X, and a pass at
  one TP size or width does not qualify another.
- Never weaken an assertion, loosen a tolerance, swap in synthetic inputs or
  change a baseline to make a test pass. Find the cause.
- A result holds only for the code and inputs it was measured on. Re-measure
  when either changes: a kept step can become a loss after a later change, and a
  win on random token IDs can be a loss on real text.

## 3. CI test guide

| | Unit tests | Kernel tests | Serving tests |
| --- | --- | --- | --- |
| Location | `test/unit/` | `test/kernels/` | `test/e2e/` |
| CI check | `unit-tests` | `kernel-tests` | `server-tests` |
| Runs on | the CI's MI355X nodes, in the SGLang image (the `common` job); first on a GitHub-hosted CPU runner | the CI's MI355X nodes | the CI's MI355X nodes |
| Started by | the `run-ci` label; the CPU run by every push to a PR | the `run-ci` label | the `run-ci` label |
| Checks | the specs' admission and refusals, the SGLang contract, the digests | each launch against SGLang's reference ops | routing, KL against prefill, GSM8K, the fault stop |

[scripts/ci/README.md](scripts/ci/README.md) has the checks, the table of which
run when, which models a PR runs (`scripts/ci/models.py`), the nightly and weekly
runs, and the gate. In short, with `run-ci` the PR test runs `unit-tests` and the shared
`kernel-tests` (the `common` job), then, for each model the PR touches: `server-startup`, `server-tests`, `kernel-tests` and `kernel-speed`,
then `server-accuracy` (GSM8K with the monokernels on and off) when the model's own
code changed, and `server-speed` against the base branch when the model's or the
shared code changed. It stops at the first
check that fails. It fails on a failing test, a server that logs no routing, a significant
GSM8K loss with the monokernels on, or a median TPOT more than 5% worse than
the base branch at a covered concurrency.

### What a change must add

- **Unit tests** run without a GPU and without weights. Cover the spec's
  admission and each refusal reason, the plan and its widths, and the SGLang
  contract.
- **Kernel tests** compare each launch with SGLang's reference ops at every TP
  size and every width the spec declares (with `MONO_CI_QUICK_KERNELS=1` a PR run and the nightly may sample the widths; the
  weekly run sweeps them). Add a test of the graph replay across widths, and of the
  fail-stop: inject a stall on one rank and require every rank to stop.
- **Serving tests** launch the model's recipe with and without
  `--enable-amd-monokernel` and check that the covered steps are routed, the
  logprobs against prefill, and task accuracy.
- A setup the CI nodes cannot serve (MI350X, a checkpoint not staged) keeps its
  tests in the tree. Run them by hand on the hardware they name and attach the
  results to the PR.

### The verification ladder

Gate a change from the cheapest check to the most expensive, and do not skip a
rung:

| Rung | Cost | Check | Passes when |
| --- | --- | --- | --- |
| 1. Static | CPU, seconds | The unit and contract tests; the ISA of untouched variants | Every commit: the tests pass, and a TP size or width the change does not target compiles to the same ISA |
| 2. Kernel numerics | 1 GPU, minutes | The kernel tests | The raw bytes match the reference at every TP size and width, and a graph replay matches eager. Never `allclose` on a path declared bitwise |
| 3. Real prompts | GPU, minutes | Logprobs | The top-k KL against stock stays flat with generation depth |
| 4. Task scores | GPU, tens of minutes | GSM8K, all 1319 questions, paired with stock | No significant loss, and real speculative acceptance is unchanged |
| 5. Served speed | Multi-GPU, hours | End-to-end on and off | The gain exceeds the measured noise |

A change that is bitwise at rung 2 may go straight to rung 5. One that is not is
flagged until rungs 3 and 4 clear it.

### The comparison protocol

**The two arms.** The baseline is stock SGLang: the same build without
`--enable-amd-monokernel` (for a speed change, the base branch with the flag
on). The candidate is the Mono PR with the flag on.

- Use the same hardware, checkpoint, precision, TP size, server flags, requests
  and decoding parameters in both arms, on the same SGLang commit.
- Run the arms one after the other on the same box in the same session. A
  baseline measured earlier is not a baseline.
- Check that the candidate runs the path under test (the routing lines in its
  startup log) and that the baseline does not.

**Accuracy.** Compare the arms question by question; a fixed score is not the
reference. Use real model outputs and real speculative acceptance, with no
simulated acceptance: a lossy change can halve acceptance while GSM8K still
passes. Investigate any drop.

**Performance.**

- Warm both arms up the same way and keep compilation and loading out of the
  numbers. Report median time per output token per user at each concurrency the
  launches cover, and at one past the largest width.
- Interleave the arms (A B B A) and run the baseline against itself (A A) to
  measure the noise. A gain counts only if it exceeds that noise.
- Size a change by its share of the step before writing it: a kernel that is 20%
  of the step, made 1.25x faster, saves 4%. A per-launch gain in the harness
  that does not show in serving is not a gain: serving reads weights cold, and
  the step ends with the last workgroup, not the average one.
- State every measurement-only setting, such as forced acceptance, with the
  numbers. Accuracy must pass on its own, whatever the speed-up.
