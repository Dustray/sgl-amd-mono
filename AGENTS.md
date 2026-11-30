# AGENTS.md — working notes for AI agents

This file is for coding agents. The human-facing performance summary is `Flash-Next 性能对比.md`. Keep exactly these two docs; put new findings here, not in new md files.

## Current focus

Only **Qwen3.8-Flash-Next, BF16 weights, TP8 on 8 × gfx936**, and the performance of its decode path
in two modes: native SGLang vs. the local Flash-Next Monokernel (`mono`). Qwen3.8-27B work and the
upstream gfx950 models are out of scope unless the user asks.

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
| `bench_flash_next.py` | **The** benchmark entry: launches/attaches a server, measures TTFT/TPOT/E2E/prefill/throughput, optional torch profile |
| `launch_qwen_flash_next.sh` | Native BF16 server, base flags for every Flash-Next run (BF16 KV, Triton attn/MoE, page 64, ctx 4096, chunked prefill 256, overlap/radix off); `bench_flash_next.py --context-length` appends an override |
| `launch_qwen_flash_next_monokernel.sh` | Same + `SGLANG_AMD_FLASH_NEXT_0518=1` (mono decode) |
| `launch_qwen_flash_next_monokernel_graph.sh` | Mono + decode graph for batch 1/2 |
| `sgl_amd_mono/qwen38_flash_next/gfx936/` | Mono implementation: HIP C++ kernels (`kernel.cpp`, `gdn.cpp`, `qsa.cpp`, `ple.cpp`, `decode_io.cpp`), `runner.py` (runtime, shadow checks), `graph.py` (decode-graph capture/replay checks), `program.py` (hipcc build, cached by source hash under `$SGLANG_AMD_FLASH_REPORT_DIR/codegen`), `contract.py` (startup config checks), `native_sources.json` (pinned SGLang interface hashes) |
| `sgl_amd_mono/qwen38_flash_next/gfx936/{reference,accuracy_trace}.py` | Deterministic reference policy (opt-in); per-forward logits capture for native-vs-mono services (`SGLANG_AMD_FLASH_ACCURACY_TRACE_DIR`). `SGLANG_AMD_FLASH_CAPTURE_QSA_STEP` / `_LAYERS` dump QSA state on rank 2 for diagnosis |
| `compat/sglang0518/src/sgl_amd_mono_0518/flash_next.py` | SGLang 0.5.18 HookRegistry plugin: installs the runtime after `ModelRunner.initialize`, wraps decode-graph capture/execute, exposes state in `/server_info` |
| `sgl_amd_mono/qwen38_flash_next/gfx936/{stage_timing,cu_timing}.py` | Device-side timing exporters: per-barrier stages (block 0) and per-compute-unit occupancy (every block, one Perfetto row per CU) |
| `sgl_amd_mono/common/profiling.py`, `profile_trace.py` | Profile range markers (`SGLANG_AMD_PROFILE_RANGES=1`) and the 8-rank Perfetto merge. `merge_profiles(..., mono_only=True)` (CLI: `--mono-only` / `--profile-mono-only`) validates on the full traces but exports only fused kernels, device stages, `inference/` step markers and `mono/` ranges → `inference.mono_only.json.gz`, ~1% of the events (b1 512→64: 313 MB → 2.3 MB); host/frontend/client events dropped |
| `tools/profile_flash_next_serving.py` | Standalone profile capture (`--mode native|monokernel`, `--decode-graph`): torch profiler → merged Perfetto, or `--hipprof` for a HIP-level `.pftrace` |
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
