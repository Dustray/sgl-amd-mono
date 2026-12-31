# AGENTS.md — working notes for AI agents

This file is for coding agents. The human-facing performance summary is `Flash-Next 性能对比.md`. Keep exactly these two docs; put new findings here, not in new md files.

## 2026-12-31 DeepSeek V4.1 gfx936 BS8 Decode optimization

- Use a distinct K1 graph for eight active six-row owners. Gather the query latents, project 48 rows per WQ_B shard, apply RoPE, and return each head group. Partial batches keep local queries in the existing MLA workspace. K2 scatters rotated groups to the existing packed WO_A weights, overlaps routing with shared gate/up, and pipelines W4A8 loads in decode. Specializing the multi-source grid reduced compiler private storage from 1,096 to 24 bytes per thread in the isolated K2 build.
- Share a packed vocabulary projection across the 48 target or 40 draft rows. Keep Markov scores on vocabulary owners and exchange winners for all DP slots. Draft attention remains local. A separate sharded draft WO_A experiment failed uninstrumented replay checks and was excluded.
- BS8, 131072→1024 per DP rank, TP8 direct cache, 262144 context, Monokernel Graph and K3, five drafts with simulated accept length four, no prefix reuse or profiler. Two 64-token warmups and three timed waves improved aggregate Decode from 786.13 to 1039.76 token/s. Mean step time over 255 full intervals fell from 38.297 to 28.401 ms. All 24,576 IDs matched the pre-optimization BS8 runs. Each rank recorded 771 multi-source replays. The 4096→1024 control averaged 1147.92 token/s. Both BS8→1 orders, DP1+7 and DP0 matched 964 more reference tokens. See `bench_results/deepseek_v41_multi_bs8_131072x1024_20261231/` and `bench_results/deepseek_v41_bs8_opt_20261231/final/`.
- Decode steps 10 and 11 in `profiles/deepseek_v41_bs8_opt_131072x1024_decode10_11_20261231/` cover 640 CUs, 640 K1, 640 K2 and 16 K3 launches. Checked all 2,127,360 exported timestamp pairs against the rank files. Per-rank kernel durations summed over each step averaged 6.12 ms for K1, 19.20 ms for K2 and 2.99 ms for K3. The gaps around K3 in step 10 measured 1.24 ms and 0.73 ms. These intervals include work outside the instrumented kernels.
- Natural acceptance at 128→64 matched all 512 old greedy IDs and Verify counts using each 4096-token prompt's first 128 IDs. Generating eight fresh 128-token rows from the same seed changes DP1–7 inputs. On those inputs, four BS8 waves matched BS1 for 2,048 IDs and all Verify counts. With Graph off and fixed acceptance, all 512 IDs at 4096→64 matched the old eager run.
- Without MTP, pause generation in place and resume after all eight streams open to test synchronous admission. Two 128→32 waves and one BS8→1 wave matched all 656 BS1 IDs in `grouped_ordinary/`. Staggered admission in `matched_ordinary/` reproduced both earlier orderings (`batch.json` and `ordinary.json`, 256 IDs each), including DP0 diverging from BS1 at index 3. The two targeted unit suites passed 203 cases. The profile and short validation servers returned 1 during SIGTERM cleanup after results were collected. The main benchmark server returned 0.

## 2026-12-31 DeepSeek V4.1 gfx936 multi-source TP8 Decode

- Keep one sequence per active DP rank. With 2–8 sources, K1 and attention use local KV, K2 batches up to 48 token rows and 288 routes with the prefill W4A8 tiles and resident TP8 expert shards. Reuse the MLA split buffer. Retain the single-source path for BS1.
- Preserve the scheduler mask before DSpark padding. Share active and idle captures across masks, coordinate the first use of each mask, and reduce vocabulary keys for all sources. Multi-source K3 runs three local attention stages with EP8 routed experts. All active requests must have a valid pending proposal before skipping the initial draft. Mixed sampling retains the native sampler.
- `bench_deepseek_v41.py --graph --batch-size 8` with `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=1` pins one request per DP rank and checks per-rank replay counts. With K3, fixed acceptance length 4, context 8,192, no prefix cache or profiling, 2 warmups and 3 timed waves of 4,096→64, aggregate throughput was 531.46, 820.45 and 821.52 token/s (mean 724.48). All 1,536 IDs matched the same eight BS1 prompts. All 408 active graph replays were multi-source, including one overlap step per request. See `bench_results/deepseek_v41_multi_transition_20261231/benchmark/` and `bench_results/deepseek_v41_multi_target_20261231/single.json`.
- Tested BS8→1 in both completion orders, sparse ranks 1 and 7, and new admissions during decode. All 846 output IDs matched the corresponding fixed-acceptance prefixes. With natural acceptance, two 128→64 greedy waves matched all BS1 IDs and Verify counts. The 6 greedy rows in a mixed wave also matched the first 32 IDs, while 2 sampled rows were checked for completion only. See `bench_results/deepseek_v41_multi_natural_20261231/`.
- In `bench_results/deepseek_v41_multi_ordinary_20261231/`, no-MTP synchronous admission matched BS1 for all 256 IDs in `grouped.json` and all 144 in `ordinary_transition.json`. Staggered admission can mix a native decode step with another rank's prefill. DP0 diverged at zero-based index 3. A second request with zero output tokens reproduced the same 32 IDs with no multi-source K2 calls (`prefill_second.json`). Leave native mixed prefill scheduling unchanged.
- With Graph off, all 512 fixed-acceptance IDs and 288 variable-length IDs matched their references (`bench_results/deepseek_v41_multi_eager_20261231/`). The natural and eager servers returned 1 after SIGTERM during teardown. Requests and counter collection completed before termination. The full K2 and greedy head unit suites passed 202 cases.

## 2026-12-31 DeepSeek V4.1 gfx936 TP8 routed projections and single-row WO_A

- In K2, each wave reads the route IDs once after selection and retains one ID per lane through Gate/Up, activation quantization and Down. Load the valid activation scales in the same layout. Preserve the original 16 lanes per Gate/Up column. Issue two groups of five 32-channel loads per lane before INT4 unpack and dot products. Each of at most nine iterations leaves a BF16 value and pointer in a different lane of each 16-lane group. Flush the uncached stores together ahead of the existing system fence. Down groups all nine loads before the integer dots. No weight, prefill, barrier, scratch, sampler or graph layout changes.
- For one-token WO_A use a full 16-column tile per wave. Read 16 packed weight pairs and 16 pairs of LDS inputs before the dependent MMAC chain, preserving the 128-element stagger and FP32 order. Only the first 64 blocks stage the input. Both single-source decode paths consume the same packed weights. Verify and Draft keep their split-K projections.
- Evidence under `bench_results/deepseek_v41_verify_opt_20261231/`. With uncached PeerBuffer stores, 16 Gate/Up lanes outperformed the 32-lane alternative even though the latter led in the microbenchmark with ordinary memory. The separate push-notification trial at 16 lanes reduced 4,096→1,024 from 249.12 to 248.12 token/s. Kept the existing peer protocol. The routed-only build (`gate16_writeback/`) reached 251.60 token/s versus 242.12 for `baseline/` at fixed acceptance with MTP + Graph.
- With Graph and no MTP, a routed-only cold run (`final_no_mtp/`) had an unexplained 307.06 ms gap after the first token and reached 76.33 token/s. The gap did not repeat. Three 4,096→256 requests per server from cold gave 83.87 token/s at 14682fd (`baseline_no_mtp/`), 83.60 with only routed changes (`repeat_no_mtp/`) and 96.38 with the WO_A change (`woa64_no_mtp/`). All 768 IDs and replay counters matched. In the isolated 40-layer WO_A test, 4 columns with the original schedule took 48.32 µs, 16 with the original schedule 50.70 µs and 16 with grouped reads 12.23 µs. Results matched bitwise (`woaExact.log`).
- With both MTP and Graph disabled, the GPU-only build ran at 76.38 token/s cold (`woa64_off_eager/`). Rank 0 submitted the 40-layer stack in 7.62 ms against a 10.60 ms GPU interval in the instrumented `eager_cpu/` probe. In `profiles/deepseek_v41_tp8_woa_single_eager_decode10_11_4096x64_20261231/`, over steps 13–63, median rank 0 host time between the last K2 launch and the next K1 was 5.61 ms. The final K2 ended 1.78 ms after its submission. The next K1 started 3.82 ms later, with 3.47 ms of the intervening time free of recorded kernels. Those durations include HIP tracing overhead.
- Bind fixed router tensors and layer parameters at weight setup. Fetch the attention backend and SWA write slots once per forward. Share live SWA and sparse metadata slices per compression ratio for that forward only. The K1 updates and the layer-specific KV buffers remain live. No extra capture on the eager path. In three consecutive 4,096→256 requests with Graph and MTP off, measured 77.79 token/s for `baseline_off_eager/`, 76.93 for `woa64_repeat_off/`, 89.07 in the initial host trial `host_off/` and 92.21 in `checked_off/` with matching 768 IDs for each build. The final Graph run with MTP off reached 96.42 token/s over three requests (`checked_no_mtp/`) versus 83.87 at 14682fd. All 768 IDs and replay counts matched.
- Fixed acceptance length 4, TP8, BS1, DP0, Mono Graph, K3, seed 42, no profile or prefix cache. Each process ran 4,096→256 four times starting cold, then 4,096→1,024 four times. From `baseline/` at 14682fd to `checked_mtp/`, means rose 242.28→251.87 and 242.12→251.60 token/s. The longer case took 16.505→15.883 ms per Verify. All 5,120 output IDs, speculative counts and launch counters matched.
- For the four Dec 30 main-table configurations at 4,096→256, compared the first cold request of each final process in `checked_*/` with the corresponding raw samples in `bench_results/deepseek_v41_direct_tp8_k3_matrix_20261230_2052/`. Identical input digest, server arguments apart from ports, environment overrides, DP rank, acceptance and output IDs. Decode tok/s, MTP/Graph off/off, off/on, on/off and on/on respectively, were 80.15→91.62 (91.62), 83.62→95.96 (95.96), 235.27→247.96 (248.15, 247.77), 243.03→252.89 (252.86, 252.91). The main table remains unchanged.
- Replayed the five requests from `bench_results/deepseek_v41_agent_75k_20261231/tp8/` against `bash launch_api.sh` with a separate port in `checked_agent/`. All 4,352 IDs, speculative metadata and counter deltas matched. The three DP2 75K→1,024 code samples at temperature 0.7 had 348, 334 and 304 Verify intervals in each version. With identical real acceptance, aggregate decode rose 167.75→173.38 token/s (+3.36%) and Verify duration fell 18.555→17.952 ms. Mean time to first token stayed near 23 s without prefix reuse. The launch script server stopped cleanly.
- Compared `profiles/deepseek_v41_direct_tp8_k3_decode10_11_4096x64_20261231/` with `profiles/deepseek_v41_tp8_k2_host_checked_decode10_11_4096x64_20261231/` at 4,096→64, fixed 60%, MTP + Graph, profiling only steps 10 and 11 on the CU tracks. 640 CU tracks, 640 K1 launches, 640 K2 launches and 16 K3 launches. All 64 IDs matched. Rank 0 medians over 40 layers × 2 steps were 73.76→47.36 µs for Gate/Up, 29.52→24.00 µs for Down, 131.20→100.96 µs from Gate/Up start to FFN output end, and 281.28→252.24 µs from the first K2 stage to FFN output end. Instrumented time savings differ from unprofiled throughput. The final no-MTP eager comparison in `profiles/deepseek_v41_tp8_k2_host_eager_checked_decode10_11_4096x64_20261231/` matched all 64 IDs and the same CU capture settings. Across steps 13–63 in its full HIP trace, rank 0 host submission for 40 layers fell from 8.74 to 5.75 ms. The end of K2 to the next K1 fell from 3.82 to 0.94 ms, including 3.47→0.58 ms without recorded kernels. The P90 interval remained 3.45 ms. All figures except P90 are medians.
- `projection_bits.log` compares the two HIP projection bodies to the prior implementation on 1–6 rows, repeated IDs, masked and entirely invalid routes, zero and extreme INT8 inputs. All BF16 outputs matched bitwise. The focused full-K2 unit module passed 164 tests. The eight-device K2 BS1 eager check passed all four DP0/DP7 single-row and six-row cases on all ranks in `checked_kernel/`. The six final benchmark processes served 17 HTTP 200 requests with all 7,424 IDs and launch counters matching their controls. In each log the SIGTERM from the harness preceded scheduler exit −15 and server return code 1. No full-vocabulary logits comparison.

## 2026-12-31 DeepSeek V4.1 sampled TP8 heads and Agent prefix reuse

- Reproduced the Agent-like single-request path with real DSpark acceptance, TP8, mono Graph, DP2, seed 42 and 75,000 project code tokens. Temperature 0.7 disabled the compact greedy head and fused K3 despite the 80-node target graph replaying. Native projection took 1.128 ms (Draft) and 1.140 ms (Verify) in the separate 48-token diagnostic run. Six shadow checks spanning positions 48–75,094 matched all draft hidden states, new SWA bytes and BF16-shard vs native logits.
- Reuse the three TP8 K3 layers in the sampled proposal, writing to the scheduler's five SWA slots and gathering the active window. Keep native proposal sampling, rejection and commit. Split each BF16 vocabulary projection over the existing full TP group, restore token-major logits for the owner and retain FP32 Verify output. An initial DP2 test failed when the draft LM head selected the DP-local group. Save the TP8 group at decode entry, before entering that context.
- Keep the default cache setting. `bash launch_api.sh --enable-radix-cache` uses native total_requests routing. Consecutive requests can still go to different ranks. Guard Mono's UnifiedRadixCache checkpoints and matches with the per-rank prefill chunk. A 256-token page split changed the BF16 tie at generated position 20 for 5626- and 6190-token sequences. Cap publication to complete prompt chunks and re-match partial branches to obtain the right SWA node. The first integration stalled after 4864 tokens because get_server_args() reported 8192 before DP splitting. get_schedule() provides the scheduler's 1024.
- Evidence in `bench_results/deepseek_v41_agent_75k_20261231/`. Identical five-request order in `before/`, `draft/` and `tp8/`, no warmups or prefix reuse. Three 75000→1024 samples pooled over 986 reported Verify intervals improved from 152.31 to 167.75 token/s. The 4352 IDs and acceptance metadata matched including DP2 greedy and DP0 4096→256 controls. In `tp8/`, concurrent DP4/5 generation completed, top-p/top-k used both projections and a logprob request kept the native Verify output path.
- `agent/` ran the opt-in launcher. Direct OpenAI streaming with a tool schema reused 74752 of 75629 tokens. Identical temperature 0.7 follow-up took 0.55 s to first content with a warm prefix and 23.22 s after flushing. Twenty growing or branched greedy requests matched eight corresponding cold outputs. The eight logprob requests matched all 512 probabilities. Independent sampled streams differed across cache runs. The first-position top ten tokens and logprobs agreed in a separate warm/cold check. A restricted nucleus check (top_p 0.0001) matched 64 IDs, with different Verify counts. Five additional short, edited and exact-boundary comparisons matched all 160 IDs and logprobs. Focused tests passed (78).

## 2026-12-31 DeepSeek V4.1 direct TP8 main table

- Completed the Dec 30 matrix in `bench_results/deepseek_v41_direct_tp8_k3_matrix_20261230_2052/`. Seven lengths, four modes, one cold request per process. Two runs with MTP and K3 at fixed 60% acceptance, one with both off. All 42 requests returned HTTP 200 and all 3840 IDs matched corresponding Dec 30 EP8 prefill controls. Recomputed 28 cells and native BS1 gains from raw data. No logits comparison.
- The first runner stopped on exit −9 after the 131072x64 no-MTP graph request. Verified HTTP 200, all 64 IDs, graph counts and completed shutdown log before recording 79.32 tok/s. Resumed the remaining eight requests Dec 31. Cleanup exit codes were 0 for eight runs, 1 for 33 and −9 for one.

## 2026-12-30 DeepSeek V4.1 TP8 API defaults

- `launch_api.sh` enables Engram WKV TP8, Greedy Head and K3 for DeepSeek
  mono routed TP8. Respect explicit per-switch opt-outs. Disable K3 with
  MTP or Greedy Head off. Preserve EP8 and native defaults. Show all three
  switches in mono dry runs. Bash syntax and 11 DeepSeek launcher tests passed.
- Ran the old and new launcher once each with the direct TP8 cache, 262144
  context, BS1 on DP0, seed 42, MTP, Graph, natural acceptance and no profile.
  One 64-token warmup per length and three timed requests. 4096 to 64 went
  from 190.29 to 221.46 tok/s (46/85) and 4096 to 256 from 267.45 to 312.76
  tok/s (206/245). All 960 timed IDs matched. No logits comparison.
  The new server recorded 204 greedy head calls, 1632 K3 launches and 198
  reused proposals in timed requests. Each service returned eight HTTP 200
  responses and exited 1 during SIGTERM cleanup. Results are in
  `bench_results/deepseek_v41_launch_defaults_{before,after}_20261230/`.

## 2026-12-30 DeepSeek V4.1 direct routed TP8 cache

- Build a v2 cache with `python3 -m tools.deepseek_v41_cache`. Store the
  target's signed K2 INT4 words and BF16 channel scales by rank and layer.
  Both projections split output rows, with 288 Gate/Up and 640 Down rows
  per expert and rank. Reuse DTK's original allocations, skip its target
  expert postprocessing and pass the six views to both prefill and decode.
  The original checkpoint path still supports an uncached launch.
- Converted 320 expert files in bounded batches. Kept the 88 common,
  Engram and native DSpark files. Removed each old layer after checking
  every new tensor against the previous eight-GPU implementation.
  Published `/dev/shm/monokernel-dsv41-flash-tp8` with 408 files
  and 460.73 GiB. An independent build of layer 0 from
  the original checkpoint matched all 48 reference tensors.
- A validation build replaced the EP8 reshard routine with a hard error.
  All eight ranks loaded successfully. The 1,920 device tensors matched
  the reference by shape, dtype and SHA-256. All 256 output IDs matched.
- Direct loading initially skipped the first collective on the TP device
  group. Median time for the 40-layer verify graph rose from 14.23 to
  16.91–17.04 ms. Changing local storage, clearing the allocator or
  initializing collectives after capture did not recover the loss.
  Recreating the old loader in memory reproduced 14.23 ms. A 32-byte
  startup exchange recovered 14.20 ms but two client runs suffered long
  stalls of up to 2.2 seconds. The final implementation uses a single
  device-group barrier during setup, with no expert exchange. A timed
  test build recorded 14.20–14.21 ms and 243.16/241.86/241.90 tok/s.
- The uninstrumented 4096 to 256 pair used BS1, MTP, Graph, Greedy Head,
  K3, seed 42, fixed 60% acceptance and zero warmups. Decode averaged
  236.37 tok/s versus 242.65 previously and 204.40 without the barrier.
  Both requests matched all IDs and launch counts. The test process was
  briefly suspended during loading due to host memory pressure, so exclude
  its startup timing. See `bench_results/deepseek_v41_direct_tp8_sync_fixed_4096x256_20261230/`.
- Default API, 4096 to 64, natural acceptance, two sessions with two and
  five requests. All seven matched the prior 64 IDs and accepted 46/85.
  Mean 177.30 tok/s, range 167.59–189.93. Card 6 was briefly busy between
  sessions. The source of the timing variation is unresolved. No logits
  compared. All nine final requests returned HTTP 200. All three servers
  exited 1 on SIGTERM cleanup. 228 focused tests and `bash -n` passed.

## 2026-12-30 DeepSeek V4.1 gfx936 resident routed TP8 experts

- Move the existing layer-wise EP8 to TP8 exchange into target model setup.
  Keep the EP8 rank cache and the DSpark model unchanged. Release the
  original target expert tensors after each exchange. The native target
  router, shared expert and DP attention serve prefill and multi-source
  batches. Single-source decode and verify retain the K1, K2 and optional
  K3 path. Multi-source verify used to pass the sharded router to EP8 K2.
- Use the six resident K2 weight and scale tensors for each target layer.
  Pack up to 256 DP rows into the existing mailbox, bucket routes by expert,
  compute 288 Gate/Up channels per rank, exchange activations for the
  full-width INT8 scale and write 640 Down columns to each row's owner.
  The K2 mailbox and scratch remain 3,936,768 and 81,784,576 bytes per rank.
  An eight-rank load check found all 160 old weight and scale references
  released per rank. Unique routed storage went from 34,216,345,600 to
  34,011,217,920 bytes per rank before KV allocation.
- Match normal DeepEP by dividing the dispatch peak by 127 and accumulating
  top-k routes in FP32 within each original group of 48 experts. Round each
  subtotal to BF16 before adding the groups. These groups only affect local
  arithmetic. Low-latency verify uses reciprocal multiplication and one
  six-route sum. Reusing the low-latency input scale for prefill affected
  25 of 163,840 rows in a 4096-token same-input check.
- Checked both paths on eight GPUs against a PyTorch reference for 1, 17,
  12, 257, 273, 256 and 522 rows, including skew, empty ranks, masked routes
  and boundaries. All 14 BF16 comparisons passed. Replayed real DeepEP
  inputs from layers 0, 5 and 39. All 9,830,400 prefill and 276,480 verify
  output elements matched bitwise. Compared 64-bit SHA-256 prefixes of
  inputs, route IDs, probabilities and outputs for all 640 target MoE
  calls in a 4096-token prefill. All matched the original EP8 path.
  SGLang native validation and the candidate produced the same 524 IDs
  across 17 requests including two and eight simultaneous DP owners.
- The default API handled 27 requests in one service with 262144 context,
  including five owners with three idle ranks, all eight owners, unequal
  prompt and generation lengths, and a repeated 4096 to 64 after the waves.
  A separate no-MTP eager service completed 19 requests. Positive TP8
  profile warmup is now allowed. Its default remains zero.
- With K3, Greedy Head, MTP and Graph, 4096 to 256, seed 42 and no profiler,
  fixed acceptance stayed at 192/320 and natural acceptance at 206/255.
  First-request TTFT was 4.54 and 4.49 s and decode was 243.22 and 305.35
  tok/s. The second fixed request took 2.65 s to first token and decoded
  at 242.07 tok/s. Output IDs and launch counts matched the corresponding
  baselines. The fixed 131072 to 64 case without K3 took 85.30 s to first
  token and decoded at 212.58 tok/s. Both prior runs matched all 64 IDs.
- With MTP and Graph off, 128 to 64, the first request measured 75.89 tok/s
  on 3e60782 and 70.39 on the candidate. A test-only process kept prefill
  and weights fixed and varied the K1 and K2 libraries. After one warmup
  per pair of libraries, four new/old/old/new groups averaged 77.00 new
  and 77.38 old. All 18 requests matched the 3e60782 output. The difference
  between fresh processes is unresolved. No logits were compared.
- 224 focused pytest cases and the shell syntax check passed. All 69
  requests across the seven final launches returned HTTP 200. All seven
  servers returned 1 during SIGTERM cleanup. Results are under
  `bench_results/deepseek_v41_resident_tp8_*_20261230/` and
  `bench_results/deepseek_v41_eager_3e60782_128x64_20261230/`.

## 2026-12-30 DeepSeek V4.1 gfx936 K3 draft work across eight ranks

- Keep K3 opt-in with one cooperative launch per rank. The source prepares
  the five rows and distributes Q latent, positions, SWA bytes and scales.
  Pack the five sets of eight local heads into one sparse split, restore the
  token index for inverse RoPE, shard WO_A and WO_B, and quantize the complete
  WO_A result on the source. Keep the routed draft experts on EP8. Pack
  shared TP8 weights only for K3 and keep the standalone first proposal.
- Scatter eight residual slices across the seven peers. Compute attention
  mHC during source QKV and FFN mHC in unused draft expert slots. Preserve
  FP32 reduction order. Reuse mailbox storage and LDS. Instantiate the three
  layer offsets separately to avoid spilling the dynamic stage descriptor.
- Compare HIP builds `a9d4817ea81c621e` and `f339bcda5ad378f9` on eight GPUs.
  All 42 cases matched on BF16 hidden states, all ten outputs, history and
  the three SWA caches, including rotating sources, accepted lengths 0–5,
  missing entries and skewed routing. Isolated K3 without profiling took
  3040.88 vs 1483.12 µs median over 80 iterations after five warmups.
  Focused Python tests passed 233 cases and Galaxyprof CTest passed.
- The K3 layout flag selects source and peer labels in the same 102 slots.
  Re-export of the old capture reproduced both grid and uncompressed CU CSVs.
  `profiles/deepseek_v41_k3_tp8_decode10_11_4096x64_20261230` covers 640 CU
  tracks, 16 K3 launches and 130560 K3 stage records. HIP and CU counts agree.
  All 64 output IDs matched the prior capture and unprofiled baseline.
  Per peer per layer, pure polling including the new waits fell from 754.86
  to 183.28 µs on average. The profiled rank 0 gap from the last K2 of step
  10 to the first K1 of step 11 fell from 4899.10 to 2936.32 µs.
- Unprofiled 4096 to 256, BS1, seed 42, TP8, MTP, Graph, Greedy Head and K3
  enabled on both builds. Use context 4608, `NCCL_BUFFSIZE=524288`, zero
  warmups and one request per service. Under `bench_results/deepseek_v41_k3_peer_*`,
  fixed 192/320 acceptance averaged 221.82 token/s (base, base2) vs 242.53
  (tp8, tp8b), +9.33%. Natural acceptance was 206/255 with 276.45 vs 302.04
  token/s (base_natural, natural), +9.25% in one comparison. All 256 IDs
  matched within each mode. Logits were not compared. All clients succeeded.
  Five services returned 1 during SIGTERM cleanup after the requests finished.

## 2026-12-30 DeepSeek V4.1 gfx936 K3 per-CU profiling

- Bind the optional K3 view after the target graph or eager layer stack.
  Snapshot only the bound prefix and reset the tail for the next replay.
  Keep the target Verify span and its 40-layer counts independent of K3.
- `k3_profile.h` defines 102 timestamp pairs per block. The HIP path marks
  the existing barrier boundaries and zeroes the duration of skipped work.
  The exporter maps 26 stages per draft layer to layer IDs 0–2 and uses
  layer -1 for acceptance, commit, head and five Markov steps. EP polling
  contributes to wait time. HIP matching checks K3 order on every rank.
- Built the HIP extension `a9d4817ea81c621e` and both CMake targets.
  CTest and 233 relevant pytest cases passed. A frame reuse check recorded
  two K3 tails over three snapshots with the middle tail absent on both
  owner and peer. Re-export of the previous K3 capture reproduced identical
  grid and decompressed per-CU CSV data.
- `profiles/deepseek_v41_k3_cu_decode10_11_4096x64_20261230` covers steps 10 and 11.
  The first attempt failed in RCCL all-to-all during EP to TP resharding
  with about 70 MiB free on rank 0. Retried with context 4608 and
  `NCCL_BUFFSIZE=524288`. TP8, BS1, Graph, MTP, 4096 to 64, zero warmups,
  one fixed-acceptance request, 48/80 accepted. All 64 output IDs matched
  the prior unprofiled K3 run. Logits were not compared. Server exited 0.
  HIP and device counts agreed on 640 K1, 640 K2 and 16 K3 launches.
  Verified 130560 K3 stage rows across 640 physical CUs and both steps.

## 2026-12-30 DeepSeek V4.1 gfx936 K3 between static DSpark verifies

- Opt in with `SGLANG_AMD_DSV41_K3=1` and `SGLANG_AMD_DSV41_GREEDY_HEAD=1`.
  Single-source BS1 greedy verify uses the target head's packed shards and
  broadcasts the launch decision on the existing CPU group. The first proposal
  uses the regular proposer. K3 folds acceptance, history, committed KV,
  embedding, three draft stages, vocabulary projection and Markov top-1 into
  one cooperative launch per rank. Only the source runs draft MLA and mHC.
  Peers participate in EP FFN and each rank scores 16,160 vocabulary rows.
- The five speculative rows live in a private page alongside a copy of the
  committed window. Consume a proposal once on the next forward of the same
  request. The scheduler owns the next verify allocation, concatenation and
  target metadata. Commit hooks skip only the matching K3 acceptance.
- Reuse the split attention LDS for dense partials after grid synchronization.
  The draft-only launch measured 216.92 token/s. Fusing the target hidden
  projection changed 4 to 16 BF16 elements per step and diverged at output
  59 under forced acceptance. The original DTK projection runs on a separate
  stream before K3. In the final trace it ran ahead of the head projection.
  Unroll the three stage descriptors and inline mHC. Temporary timing probes
  were removed. Focused full-K2 and greedy head suites passed 149 tests.
- BS1, 4096 to 64, seed 42, EP8 prefill, routed TP8, Graph, MTP, no profiler,
  zero warmups and one request each. Fixed acceptance 48/80, matching 64/64
  IDs. Decode 222.55 to 225.49 token/s. Both benchmark clients succeeded,
  both servers returned 1 during SIGTERM cleanup. Results under
  `bench_results/deepseek_v41_{current_mtp_graph_no_profile,k3_inline}_4096x64_20261230`.
- With simulated acceptance unset, 19 verifies accepted 46/95 draft tokens
  and all 64 IDs matched. Measured 189.37 to 187.86 token/s. K3 ran 160 times
  across eight ranks and reused 19 proposals. Both clients succeeded. The
  baseline server exited 0, the K3 server exited 1 during SIGTERM teardown.
  Results under `bench_results/deepseek_v41_k3_natural_{off,on}_4096x64_20261230`.
  The single runs show no consistent throughput gain. The draft router uses
  split-K and the sharded vocabulary projection can differ in BF16 rounding.
  Validation covers output IDs and accept counts, without logit parity.
- Profiled steps 10 and 11 in `profiles/deepseek_v41_k3_inline_decode10_11_4096x64_20261230`.
  Rank 0 had 103 HIP kernels between first K1 launches, down from 130, with
  80 target layer kernels in each. K2 to K1 measured 4.404 vs 4.393 ms.
  Each GPU had one K3 in that interval. Output IDs matched the unprofiled run.

## 2026-12-30 galaxyprof integration guide

- Added the runner and exporter workflows to `galaxyprof/SKILL.md`.
  Documented runtime sizing, Graph snapshot ownership, request and rank
  records, the current HIP anchor convention and acceptance checks.

## 2026-12-30 DeepSeek V4.1 K2 sharded FFN RMSNorm and shared INT8

- Six-row verify assigns a CTA to each original half wave, for
  48 CTAs per rank. A CTA starts when the peer shards covering its
  packs are ready. It folds eight half-wave sums in the existing FP32
  order and uses the full row's BF16 peak for ties-away INT8.
- Compute source mHC logits with Sinkhorn after shared Gate/Up, before
  coefficient consumers run. It no longer holds the input-ready barrier.
  The exporter identifies the 48 normalization CTAs independently of
  the mHC and Engram assignments.
- BS1, 4096 to 64, EP8 prefill, routed TP8 decode, MTP 48/80,
  Graph, zero warmups, static fraction 0.93, KV cap 8,704.
  All 1,280 profiled K2 launches assigned 48 distinct physical CUs to
  normalization, up from six. In Decode 1, the FFN partials end to
  normalization end median was 16.64 to 15.04 us. The same-CTA
  Gate/Up interval P50 was 18.40 to 16.96 us and P95 was 21.76
  to 19.68 us. Device 0 P50 was 18.72 to 17.28 us.
- Decode 1 P99 was 25.60 to 30.88 us. Layer 19 showed approximately
  16.1 us of cross-rank FFN shard publication skew in the final run.
  Profiled single-request throughput was 182.03 to 180.62 token/s.
  All 64 output IDs matched. The 138 focused tests passed.
  Profiles: `profiles/deepseek_v41_ffn_parallel_row_ready_mtp_graph_4096x64_20261230`,
  `profiles/deepseek_v41_ffn_norm48_mtp_graph_4096x64_20261230`, and
  `profiles/deepseek_v41_ffn_norm48_late_mhc_mtp_graph_4096x64_20261230`.

## 2026-12-30 DeepSeek V4.1 K2 FFN row readiness

- Decode 1 had 23,040 same-CTA intervals from FFN partials to
  Shared Gate/Up, across eight ranks and 40 layers. The baseline
  median was 22.56 us. In the rank 0 layer 1 block 42 sample,
  the 23.04 us comprised 1.44 us of FFN synchronization,
  8.16 us of peer gather and its barrier, and 13.44 us through
  the normalization stage and barrier.
- Gathering all seven shards inside each row CTA cut the overall
  median to 21.60 us but raised rank 0 from 23.04 to 26.88 us.
  Kept one producer CTA per token and peer, with local flags
  releasing the RMSNorm and mHC CTAs by row. Kept the barrier
  after normalization so Gate/Up and the router read complete input.
- Final Decode 1 median and P95 were 18.40 and 21.76 us, from
  22.56 and 26.24 us. Rank 0 median was 18.72 us, from 23.04 us.
  The rank 0 layer 1 block 42 interval was 17.60 us. All 64 output
  IDs matched and both accepted 48/80 drafts. Profiled decode
  throughput was 182.23 and 182.03 token/s for the two requests.
- The baseline at 0.90 and the final run at 0.93 both allocated
  8,704 KV tokens. The first trial startup at 0.90 failed its
  post-draft KV budget check. Subsequent runs used 0.93.
  Profiles: `profiles/deepseek_v41_wo_a_pipeline_mtp_graph_4096x64_20261230_0921`,
  `profiles/deepseek_v41_ffn_row_pipeline_mtp_graph_4096x64_20261230_retry`, and
  `profiles/deepseek_v41_ffn_parallel_row_ready_mtp_graph_4096x64_20261230`.

## 2026-12-30 DeepSeek V4.1 local-head WO_A pipeline

- Prepack each rank's six-row verify WO_A weights in MMAC lane order.
  Prefetch the first batch during MLA combine and double-buffer subsequent
  weight loads. Preserve the K traversal and FP32 accumulation order.
  Extra weight storage is 320 MiB per rank across 40 layers.
- Emit BF16 tile peaks with the projection epilogue. Spare CTAs reduce
  the ready tiles and exchange each token's peak while the WO_A grid
  finishes. Retain the grid barrier before WO_B multicast. A trial
  with per-CTA scale polling increased the handoff wait.
- Compared EP8 prefill and routed TP8 decode profiles with Graph,
  BS1, 4096 input tokens, 64 output tokens, zero warmups, and MTP
  fixed at 48/80 drafts. The first four decode steps contain 1,280
  K2 launches. On rank 0, step 1, layer 0, block 0, the interval
  from MLA combine end to WO_B multicast start was 28,960 to
  25,600 ns. The rank/layer/step median from last combine to first
  multicast was 32,320 to 28,960 ns, and P95 was 34,560 to 31,680 ns.
  Median WO_A time was 20,960 to 15,840 ns.
- Checked 64/64 output IDs and the MTP counters. The 138 focused tests
  passed. The baseline, per-CTA polling trial, and final profile
  are in `profiles/deepseek_v41_ep8_tp8_mtp_graph_4096x64_20261230_083630`,
  `profiles/deepseek_v41_wo_a_pipeline_mtp_graph_4096x64_20261230_0909`, and
  `profiles/deepseek_v41_wo_a_pipeline_mtp_graph_4096x64_20261230_0921`.

## 2026-12-30 Restore EP8 prefill and measure Greedy Head

- Reverted the native TP8 prefill and TP8 cache changes. Kept the
  Greedy Head precompile and concurrent cached HIP extension loads.
  Restored EP8 DeepEP prefill, native EP8 DSpark weights and the
  one-time HIPC reshard to routed TP8 before decode.
- Reassembled the EP8 cache from the TP8 cache by layer. Verified all
  48 source partitions before publishing the 408-file, 460.74 GiB
  cache at `/dev/shm/monokernel-dsv41-flash-ep8`. Removed the TP8
  cache. Checked expert ownership on all ranks and compared three
  full expert samples each from target and draft against checkpoint.
- 156 focused tests passed. Completed 42 main-table requests and 12
  matched Greedy Head-off requests. The 42 matched their prior EP8
  prefill controls token for token, and all 12 Head A/B pairs also
  matched. The comparison used one fresh server per request, zero
  warmups, fixed 60% acceptance with MTP, and reversed A/B ordering
  in the second replicate. Configurations and timings are under
  `bench_results/deepseek_v41_ep8_prefill_tp8_decode_20261230_001210/`.
- A startup bind conflict at 4096→256 was resolved using an available
  HTTP port below the ephemeral range. The valid 54 launches exited
  with 50 status 1 and 4 status 0 after the requests and SIGTERM.
- In the 12 MTP/eager runs with 64 output tokens and Head enabled,
  first nonzero emission gaps were 19.89–44.20 ms, median 21.84 ms.
  The Dec 29 EP8-prefill controls had median 274.26 ms. The Head
  A/B tests still showed lower decode throughput with Head enabled
  for MTP/eager at 128 and 4096 input tokens.

## 2026-12-29 DeepSeek V4.1 MoE TP8 rank cache and serving

- Verified the 408-file EP8 manifest at `/dev/shm/monokernel-dsv41-flash-ep8`.
  Migrated layer by layer with three workers because the 504 GiB tmpfs
  could not hold both caches. Each verified layer freed the old files.
  Unchanged common files and per-rank Engram rows were reused by hard link.
  Published and verified the 408-file, 460.80 GiB TP8 cache at
  `/dev/shm/monokernel-dsv41-flash-tp8` and removed the old directory.
- Target and DSpark rank caches use the native packed INT4 layout. Each
  rank has all expert IDs with 288 intermediate channels. W1/W3 weights
  and scales are sliced along rows. W2 packed words are sliced along
  columns, with per-output scales shared. Reassembled both projections
  and scales for target experts 0/383 and draft 0/127 against checkpoint.
  The loader uses the FusedMoE presharded flag only for routed experts.
- Default mono launcher uses EP1, MoE TP8, Attention DP8, Triton with no
  A2A, and explicitly replicated W8A8 shared experts. Native prefill and
  the BS1 target/draft decode share the same packed routed weights. K2
  sums the eight Down INT32 partials before scaling. The native EP8
  launcher and the explicit EP8 mono override retain their topology.
- First MTP + Graph attempt reached verification and refused the old
  Down layout. The second exposed gathered token IDs on idle ranks.
  The resulting K2 uses native input-channel slices and owner-local
  IDs. The successful pilot used native draft FFN. The final builds use
  TP8 draft FFN and retain all weights for repeated prefill.
- Final gfx936 K2 compiled and loaded. 150 focused tests passed.
  Eight-GPU results, launch settings, inputs and client timings are under
  `bench_results/deepseek_v41_native_tp8_matrix_20261229_204445/`. Long-context tests
  use NCCL_BUFFSIZE=524288. Each context group uses a fresh service
  per repeat and one request per length, with no explicit warmup.
  All 42 completed, with all output IDs equal within each of the 14
  input/output/MTP groups. Counts confirmed paired K1/K2, seven peer
  K1 launches per layer, Greedy Head and the expected graph replays.
  MTP accepted 48/80 or 192/320 tokens. Three servers exited 0 and
  15 exited 1 after SIGTERM. The 4096→64 MTP/Graph samples were
  136.08 and 63.51 tok/s. The latter had later gaps up to 171.30 ms
  after a normal 13.73 ms first interval.
- For the earlier Graph-off slowdown, 27 and 29 both used routed
  TP8. The 27 table disabled Greedy Head, Peer K1, QKV TP8 and Engram WKV
  TP8. On 4096→64 with MTP on and Graph off, the first emission gap was
  20.93/21.19 ms on 27 and 325.15/273.21 ms on 29. Later median gaps were
  20.05/19.10 and 18.29/17.99 ms respectively. A first-use delay is visible.
  File lock time was not measured in isolation.

## 2026-12-29 DeepSeek V4.1 native MoE TP8 prefill trial

- The first launch in `bench_results/deepseek_v41_native_moe_tp8_no_mtp_triton_20261229_195057` set
  `SGLANG_AMD_DSV41_FULL_K2=0`. The plugin checks for a nonempty value, so
  K2 precompile rejected EP1 after loading. The second launch in
  `bench_results/deepseek_v41_native_moe_tp8_no_mtp_triton_20261229_201326` cleared the K2 and validation
  variables, selected `SGLANG_PLUGINS=cache_only` and bypassed the EP8 cache.
  The native server reported 8 ranks, TP8, EP1, Attention DP8, MoE DP1,
  Triton and no MoE A2A. No monokernel state was registered. Loading the
  original checkpoint took 856.24 s on rank 0. The server exited with 0.
- BS1, seed 42, greedy, rank 0, no MTP or Graph. Three requests completed
  in one process with zero cached tokens. The two 128-token prompts gave
  first ID 15401 for both 1 and 64 new tokens. The 4096-token request used
  16 chunks of 256. Compared input IDs and outputs against
  `bench_results/deepseek_v41_tp8_matrix_20261229_083610/tp8_off_eager_*x64`.
  The EP8 prefill gave ID 4729 for 128. The 4096 runs agreed through
  token 5 and differed at token 6 (470 vs 547). The remaining output
  comparison also includes different decode paths.
- Triton looked for `E=384,N=144,dtype=int4_w4a16` configs and used its
  defaults. The EP8 reference logged INT8 DeepEP HIPC. The older
  `deepseek_v41_native_tp8_ep1_20261225_native` trial rejected DeepGEMM
  without DeepEP. No equivalent W4A8 TP8 result was established.
  Full K2 still requires EP8 and converts its HIPC weights at first decode.

## 2026-12-29 DeepSeek V4.1 gfx936 first Greedy Head call

- Compared existing galaxyprof_eager_final and galaxyprof_graph_final
  serving.db traces using start_monotonic_ns, ttft_s and the HIP clock
  offset. In eager mode the first hidden broadcast finished on all ranks
  within 0.1 ms. The eight head_tiles launches followed at roughly 50 ms
  intervals across 353.07 ms. The first i64 Top-1 reduction ended 87.54 ms
  after the first token reached the client. The Graph trace showed the
  same stagger across 345.48 ms, with the reduction ending 111.42 ms
  before the first token. This explains why the client decode window
  includes much more of the initial delay in eager mode.
- The first sharded_top1 called greedy_head.ops() between broadcast and
  projection. The shared HIP loader held the same file lock across every
  cached dlopen. Load the optional extension during target precompile
  and allow concurrent reads of published libraries. Only a cache miss
  needs the build lock and a second check of the completion marker.
  The HIP traces capture the stagger, without direct Python lock timings.
- Static syntax and diff checks passed. Testing paused by request.
  No new throughput measurements were collected after the fix.

## 2026-12-29 DeepSeek V4.1 gfx936 TP8 main table

- Measured all seven input/output pairs in four BS1 modes. One independent
  server per request, zero warmups, two runs per MTP mode and one per
  ordinary decode mode. Enabled routed TP8, Peer K1, QKV TP8, Engram WKV
  TP8, shared experts and Greedy Head. DSpark block size 5, simulated
  acceptance length 4. Used NCCL_BUFFSIZE=524288 only for 131072 input.
- The interrupted 512→64 server had no generation request. Restarted on
  a free port. The 51200→64 repeat waited for GPU memory to clear.
  Recomputed all means and percentages from the 42 completed requests
  under bench_results/deepseek_v41_tp8_matrix_20261229_083610/. All input
  hashes matched the original BS1 baselines. All 14 groups matched token
  IDs across repeats and Graph modes. After successful requests, 37 servers
  returned 1 on SIGTERM and five returned 0.
- Eleven of the twelve ungraphed MTP requests with 64 output tokens had a
  first positive client arrival gap of 199.50–344.94 ms. All samples are
  included in the table. No kernel timings were collected in this matrix.

## 2026-12-29 DeepSeek V4.1 gfx936 index scoring and selected KV

- K1 uses the same logical segment for scoring and selection in the
  six-row parallel path. The first histogram occupies the second scratch
  plane, disjoint from the packed queries, scales and head weights. The
  existing scoring barrier makes it visible to the remaining three passes.
  Keep separate passes for candidate block publication and one CTA per row
  for short inputs. The six-row cutoff is 3072 keys.
- K2 keeps the physical-slot claims and collision spill rows on the owner.
  The claiming wave updates its local mirror and marks changed entries for
  peers. Each owner CTA releases its own segment after a system fence.
  Matching peer CTAs fetch the payload and clear the marker before the
  existing local grid barrier. Masked slots leave the mirror untouched.
  The trace adapter labels peer wait and pull together and counts CTAs
  that copied rows. The alternative sharded broadcast failed the mirror
  comparison and was discarded.
- Final JIT keys were 0c1f3ea83d4eece9 and d03d3c37ea137681. The isolated
  HIP checks compared score bits and ordered selections at seven lengths
  from 2048 to 32768. Eight-card mirror checks covered short prefixes,
  cutoff crossings, masked slots, collisions, zero length, repeated slots
  and sources 0, 1, 3 and 7. All 193 focused unit tests passed.
- TP8 Graph BS1, 4096→64, 60% simulated MTP, zero warmup. The 640 CU
  tracks recorded 960 K1 and 960 K2 launches. Steps 2–3 averaged 1050.08
  → 857.68 µs from index scoring through the start of MLA across eight
  layers. Peer K2 entry to MLA fell from 153.44 to 136.80 µs per layer
  at the median. Scoring plus selection totaled 365.04 → 364.64 µs per
  step. The 64 output IDs matched the preceding capture.
- Unprofiled 4096→256, two independent servers per build, one request
  each. The mean rose from 216.83 to 217.31 tok/s. Four outputs matched
  on 256 IDs and 192/320 accepted drafts. Requests succeeded before the
  servers returned 1 on SIGTERM. See profiles/deepseek_v41_kv_index_20261229/
  final_graph and bench_results/deepseek_v41_kv_index_20261229/fused{,_2}.

## 2026-12-29 DeepSeek V4.1 API launcher defaults

- DeepSeek mono in `launch_api.sh` defaults to routed TP8 and Peer K1.
  Peer K1 follows the routed setting unless explicitly overridden. The
  launcher prints both settings in dry runs. Native mode and benchmark
  defaults retain their existing behavior.
- Routed TP8 drops the EP weights after the first prefill. Set
  `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=0` for repeated native prefills.
  Shell syntax, both dry runs and all 10 DeepSeek launcher tests passed.
  A server stub checked the exported environment.

## 2026-12-29 DeepSeek V4.1 gfx936 K1 work distribution after FFN post

- For six-row TP8 verification with SWA mirrors, assign the first six
  CTAs to RMSNorm and INT8. Interleave the seven remote residual shards
  across the remaining 74 CTAs. Each peer gets 10 or 11 CTAs. The first
  six per peer copy one mHC statistics row each. Preserve DSpark output
  strides, including the source-local copy.
- Reserve the first eight query CTAs for SWA, one per device. All four
  waves share six rows and the source publishes one flag per peer after
  the CTA barrier. The other 72 CTAs cover 256 WQ_B tiles, with 32 more
  tiles for index queries when required. Load eight K stripes while the
  Q latent, Sinkhorn and compression run. Share the MMAC order and
  prefetch code with peer K1. The owner now records the compression ratio
  in the K1 activity layout. Re-exported the old TP8 Graph trace with
  identical PFTrace, grid CSV, decoded CU CSV and summary.
- Early mHC logits and early WQ_A prefetch both slowed the paired HIP
  benchmark. Four separate SWA notifications per peer also took longer
  than one per CTA. A seven-layer synthetic Graph test used 15 replays per
  sample and 16 samples per build in alternating order. The selected
  schedule before final trace annotations cut median K1+K2 per layer
  from 548.56 to 535.29 µs.
- Compared K1/K2 JIT keys d5e288c382df693e and 584f99315bd561f7 with
  563e41ce42a4c45a and da6b1cb3269a67c5. All 220 focused unit tests
  passed with serving environment overrides removed. The Greedy Head
  switch caused two failures with the benchmark environment. BS1 K2 passed
  32 rank cases. Seven eight-rank comparisons matched bytewise after direct
  execution, Graph replay and five more unprofiled replays. Covered TP8,
  EP8, sharded shared experts, embedded peer K1, one row and no mirrors.
- BS1 TP8 Graph, 128→64, 60% simulated MTP, zero warmup. Across the first
  three steps all 80 owner CUs worked in each of the four stages after post
  on all 120 layer visits. The seven peer grids also used all 80 CUs for
  each QKV and query projection. The two launches per rank per layer and
  all 64 output IDs matched. For steps 2–3 the interval from RMSNorm start
  through WQ_B and SWA fell from 71.36 to 55.52 µs. Median K1 fell from
  95.76 to 79.60 µs and K2 from 282.24 to 281.92 µs.
- Unprofiled TP8 Graph, 4096→256, two fresh servers per build and one
  timed request per server. Mean decode throughput rose from 210.63
  to 216.83 tok/s (+2.95%). All four outputs matched on 256 token IDs
  with 192/320 accepted drafts. No serving logits were compared. The
  four servers exited with code 1 after SIGTERM and successful requests.
  The 4096→64 CU capture matched the first 64 output IDs from the throughput
  run. All four stages again used 80 CUs per visit, including the eight
  layers with index scoring. The owner assigned eight CTAs to the 32 index
  tiles. The short and long capture servers returned zero.
  See deepseek_v41_k1_follow_20261229/ under profiles/ and bench_results/.

## 2026-12-29 DeepSeek V4.1 gfx936 K1 mixed input handoff

- For six-row QKV TP8 with SWA mirrors, each CU sends its mixed BF16
  pairs to the owner's shared-expert output buffer before storing local
  residuals. This buffer is free until K2. Keep the existing grid barrier
  for the local MMAC input, SWA history and mixed-input publication.
  Wave 1 in the six RMSNorm CTAs waits for all seven peer shards. All
  other consumers wait only for their own producers. The owner writes
  local stats in place and gathers each remote residual and its stats
  after the same completion flag. Join the grid before mHC logits.
- Preserve the RMSNorm sum order with DPP. Reduce independent maxima
  across packs and convert row-scaled values to INT8 using truncated
  half steps with ties away from zero. Start loading QKV weights before
  the logits reduction. No extra allocation or kernel launch.
- The selected K1/K2 JIT keys are d5e288c382df693e and 584f99315bd561f7.
  Compared against fb925f57a3c4bf32 and 7a41008d0572eb91. Both focused
  unit modules passed (220 tests). The BS1 check passed 32 rank cases.
  Standalone K1 matched at rows 1 and 6 with profiling on/off, including
  zero rows and exact quantization ties. Two-layer checks matched at 90
  checkpoints (six inputs, five layouts, eager, replay and five unprofiled
  replays). Covered routed TP8, EP8 with and without sharded shared experts,
  embedded peer K1 and no SWA mirrors. Checked mixed input, INT8 and scales,
  FP32 mHC stats, residuals, raw QKV, queries, SWA, auxiliary rows and K2 outputs.
  Alternating the two builds in ABBA order on seven synthetic layers gave
  medians of 342.57 and 338.85 µs per layer over 36 samples per build.
- Updated galaxyprof task labels for the combined gather. The original
  TP8 Graph PFTrace, grid CSV, decoded CU CSV and summary reproduced
  byte for byte. BS1 with simulated 60% MTP and no warmup, 128→64,
  TP8 Graph, TP8 eager and EP8 Graph matched 64/64 token IDs per run.
  All 640 physical CUs worked on all 120 visits in each trace. HIP
  tracing confirmed two kernels per layer per device in TP8 Graph.
  For TP8 Graph steps 2–3, the owner post median went from 16.16 to 15.84 µs,
  through RMSNorm and gather from 29.76 to 26.88 µs and whole K1 from
  99.44 to 95.76 µs. Peer post went from 11.20 to 11.84 µs.
  EP8 Graph K1 fell from 99.44 to 95.84 µs while K2 rose from 380.32 to 382.96 µs.
- Unprofiled TP8 Graph at 4096→256, two fresh servers per version and
  one request per server, averaged 209.16 and 210.77 decode tok/s
  (+0.77%). All four requests had identical output IDs and 192/320
  accepted drafts. The first server for each unprofiled build and the
  TP8 eager profile server exited with code 1 during SIGTERM shutdown.
  All eight requests succeeded. Serving checks compared IDs only.
  See deepseek_v41_k1_post_opt_20261229/ under profiles/ and bench_results/.

## 2026-12-29 DeepSeek V4.1 gfx936 six-row K1 FFN post

- Split FFN post, attention mHC partials and SWA history comparison across
  the DP owner and seven QKV ranks when the SWA mirror is active. Each rank
  covers 640 hidden columns. Each of its 80 CTAs handles eight columns
  across six rows and three of the 24 logits in a 64-column slice. Preserve
  the original FP32 accumulation order and BF16 conversion points.
- Reuse the TP cache for one layer of post inputs, partials and packed SWA
  history (62,224 extra bytes per rank). The owner resolves page slots and
  stripes rows across ranks. Each rank splits the comparisons across 80 CUs
  and broadcasts changed fragments. A 127-row history gives each CU 6–8
  words, including scales and validity.
- K2 stages deferred inputs and coefficients. K1 checks the epoch and
  output address before reuse. Routed TP8 keeps the local residual for WO_B.
  Group the Down loads and align the cache arguments to 16 bytes to avoid
  serialized loads and register spills in the unprofiled K2 kernel.
- Reuse the existing K1 and peer K1 timeline slots. The updated galaxyprof
  exporter reproduced the original Graph PFTrace, grid CSV, decompressed CU
  CSV and summary byte for byte. The two focused test modules passed all 220
  tests. The eight-rank BS1 check passed with sources 0 and 7 at rows 1 and 6.
  Two-layer tests against 457170b matched bytewise across 64 samples covering
  routed TP8, EP8 with and without shared expert TP8, the embedded peer path
  and the path without SWA mirrors. Cases included changing source ranks,
  masked slots, ring wraparound, partial valid batches and Graph replay.
- Select the K2 expert layout before launch. Mixing EP8 and routed TP8 in
  one grid serialized EP8 Gate/Up loads. With separate kernels, the EP8
  Graph Gate/Up median on the owner was 36.48 µs vs 36.64 µs at baseline.
  For steps 2–3 the K1 stage fell from 17.28 to 16.32 µs and K2 went from
  379.20 to 380.32 µs. Fixed the EP8 trace decoder's duplicate router
  range so blocks 60–65 report shared input quantization. Re-exported
  the baseline from the original timestamps and verified 720 such records.
- BS1, simulated 60% MTP, no warmup, 128→64. Routed TP8 Graph, TP8 eager
  and EP8 Graph matched their respective baselines on all 64 token IDs.
  All 640 physical CUs ran the stage on each of the 120 layer visits.
  HIP tracing confirmed two kernels per layer per device in TP8 Graph.
  TP8 Graph steps 2–3 reduced the owner stage median from 17.28 to 16.16 µs.
  Whole K1 changed from 99.04 to 99.52 µs and K2 from 279.36 to 282.08 µs.
  Without profiling, two fresh Graph servers per version at 4096→256
  averaged 209.92 and 208.34 decode tok/s (−0.75%). All four runs had the
  same IDs and 192/320 accepted drafts. The four benchmark servers and
  the TP8 eager and EP8 profile servers returned 1 after SIGTERM on cleanup.
  Both TP8 Graph profile servers returned 0. See deepseek_v41_k1_post_tp8_20261228/
  under bench_results/ and profiles/.

## 2026-12-28 galaxyprof for DeepSeek V4.1 gfx936

- Unified online profiling under the original `serving` command. Removed
  Python timeline allocation, clock sampling, Graph snapshots and PT writes.
  The legacy merger owns its historical stage definitions. Re-merging the
  eight-rank Graph PT sample reproduced the PFTrace, grid CSV, decompressed
  CU CSV and summary byte for byte. K1 and K2 now use shared device markers.
  The four HIP modules built successfully. CTest and 76 focused Python tests
  passed. With the default install prefix, the eight-rank Graph run generated
  nine GPROF files, reproduced all 16 output IDs and paired 1,084,930 events.
  Eager decode with MTP, Peer K1 and hipprof off captured steps 2 and 3.
  All 16 IDs matched the prior decode sample and 791,805 events paired.
- Moved the shared DLPack views, launch slices, step accounting, snapshot
  handling and file entry points into `galaxyprof_capture`. The DeepSeek
  bridge supplies the two factories and model-specific row selection.
  Single-device eager and Graph checks covered K1/K2, peer K1/K2 and
  K2-only frames. Distinct marker values survived two snapshots of each
  frame. The checks also covered skipped steps and view lifetime.
- The C++ model registry now builds the kernel definitions from
  `DeepSeekModel::register_kernels`. Capture and export share the registered
  stage order. K1, K1 Peer and K2 have separate typed schedules. Re-exporting
  the three final captures produced byte-identical PFTrace, CU CSV, grid CSV
  and summary files. Single-device bridge checks covered all three launch
  sequences and validated contiguous tensor views.
- The standalone CMake project is in `galaxyprof/`. The DeepSeek serving
  command uses the local installation or `GALAXYPROF_PREFIX`.
  The model bridge passes C++ buffers through DLPack. Each selected step
  submits one asynchronous copy of the contiguous K1/K1 Peer and K2
  records. The original Python path still reads legacy PT captures.
- The standalone HIP example covered 80 CUs with 320 blocks per launch.
  A separate build with `GALAXYPROF_HIP=OFF` merged the same example.
  CTest passed in both builds. The focused Python suites passed 53 profile
  tests and 14 Graph/profiling tests.
- Replayed the existing 128→16 Graph and eager samples using the same
  device timestamps and hipprof databases. The CU CSV rows matched
  exactly (1,548,800 and 1,280,000 rows). Grid CSV numeric values and all
  original summary fields matched. Centering absolute HIP timestamps
  before the median calculation avoided a 79 ns offset in the Graph sample.
- Routed TP8 releases the EP weights after the first prefill. An initial
  warmup caused the next prefill to fail on missing w13_weight_scale.
  Use a fresh process and zero warmups. The new backend selects that default
  for routed TP8. The final Graph and eager runs used BS1, 128→16, fixed
  60% MTP, two captured steps and all eight ranks. Each matched the 16
  output IDs of its historical input. Both used Peer K1, so each has 640
  K1 including peer launches and 640 K2 launches. The older eager sample
  had Peer K1 disabled. Final traces are under `profiles/galaxyprof_graph_final/`
  and `profiles/galaxyprof_eager_final/`.
- The initial Graph capture copied each launch separately. Grouping the
  device records into a single buffer per step reduced the observed HIP
  copy count from 9,956 to 6,796 in the two Graph runs. The final maximum
  HIP alignment residual was 1,469 ns for Graph and 84,788 ns for eager.
- A separate ordinary eager decode with MTP and Peer K1 disabled skipped
  step 1 and captured steps 2 and 3. Rank 0 ran 80 K1 and 80 K2 launches.
  Each peer ran 80 K2 launches. The maximum HIP alignment residual was
  881 ns. The trace is under `profiles/galaxyprof_decode_final/`. All three
  final traces parsed as Perfetto protobufs with paired slices per track.

## DeepSeek V4.1 gfx936 TP8 matrix for the 2026-12-27 version

- Group the mHC, Sparse MLA and local Top-k changes under the same
  version in the performance table. The original 4096-to-256 stage
  results are in the test history. Keep the actual capture dates in
  artifact paths. The new matrix reports routed TP8 only.
- Results in `bench_results/deepseek_v41_routed_tp8_k2_dispatch_matrix_20261228/`.
  BS1, DP 0, 128/512/4096/51200/65536/131072 inputs with 64 output
  tokens, then 4096 with 256 output tokens in table order. Same inputs
  as the native references. Five optional features off as in the prior
  main table. One request per fresh process, no warmup. Use one sample
  with MTP off and average two independent starts with MTP on.
  SGLANG_SIMULATE_ACC_LEN=4 gave 48/80 or 192/320 accepted drafts in
  every MTP run. The 87-file EP8 cache supplies the initial weights.
- TP8 decode in tok/s in the order above
  - MTP off, graph off 74.46/71.34/70.95/69.16/69.40/68.92/71.64
  - MTP off, graph on 75.61/72.13/72.24/70.68/69.57/70.19/73.06
  - Fixed 60%, graph off 197.34/178.73/195.03/193.55/190.46/191.84/200.47
  - Fixed 60%, graph on 204.62/196.81/206.32/200.76/198.67/194.60/203.08
- The 131072-token prefill left too little memory on rank 0 for the
  first expert redistribution. RCCL logged an out-of-memory error on
  a 2 MiB allocation. For this input only, set NCCL_BUFFSIZE=524288
  on all six measured TP8 launches and confirm it on all eight ranks.
  Context stays 262144. Incomplete runs are outside the means.
- All 42 TP8 requests completed, including 28 with fixed MTP.
  Checked output IDs within all 14 input/output/MTP groups, native
  prompt hashes, launch and replay counts, cache use and decode windows.
  36 services returned 1 after SIGTERM with child exit -15.
  Retain both samples for every MTP pair, including 192.14 and 165.32
  at 512 tokens without graph.

## DeepSeek V4.1 gfx936 routed TP8 local Top-k and dispatch (2026-12-28)

- The old owner selected all routes and quantized both inputs. Peers
  waited on its dispatch epoch and copied the inputs, despite already
  having identical BF16 rows after FFN normalization. Keep the EP8
  dispatch path and use local selection only in single-source routed TP8.
  Pass the unrounded row maxima through the unused routed scale slots.
  Keep the DeepEP reciprocal multiply for dispatch and division for
  SwiGLU output scales. Both use ties-to-even for INT8 conversion.
- Publish the row mask and hash tokens from the owner in stage 12.
  Reuse the shared expert LDS in the eight router CTAs for a 6 by 6
  tile of scores. Broadcast pairs to all ranks in stage 13. The other
  72 CTAs still project the shared expert. Each CTA then converts 64
  hidden columns, with separate waves for shared reduction and optional
  owner Sinkhorn. Only the six row CTAs need to acquire the seven remote
  score flags before local Top-k. Take six consecutive expert IDs per
  lane, use DPP and a ballot for the smallest ID on ties, and accumulate
  the uncorrected FP32 scores in selection order. The owner can collect
  residuals with ten CTAs per row in parallel. Synchronize the grid at
  stage 16. Skip stage 17 except for the two Engram layers. Gather the
  shared BF16 shards and quantize during the short tail CTAs of routed
  Gate/Up. No additional launches, streams or scratch allocation.
- The trace decoder identifies layout 5 with the same 23 mark pairs
  and still reads layout 13. Count score polling as wait time. Re-export
  of both old and new 4096 captures matched the merged trace, grid CSV
  and uncompressed CU rows byte for byte. Compare the 20261227 local
  Sparse MLA traces against `profiles/deepseek_v41_routed_tp8_k2_dispatch_20261228_*`
  (i_graph_4k, final_graph_128 and final_eager_128). Each used BS1, fixed
  60% MTP, 16 output tokens and the first two verification steps. All
  640 K2 launches per trace used all 80 physical CUs for local dispatch.
  The row selection itself uses six CTAs per rank and the owner runs 60
  concurrent residual CTAs. The 16 output IDs matched each reference.
- For 4096 tokens, graph on and all five features on, median active CUs
  in stage 14 changed from 54 on the owner and 7 on a peer to 80 each.
  From stage 14 start to first routed Gate/Up work, the longest interval
  with no marked work on a rank fell from 6.72 to 0.80 us on the owner
  and from 14.72 to 0.80 us on peers (P95 17.76 to 0.96 us on peers).
  The median maximum explicit wait on a peer fell from 12.80 to 0.64 us.
  Total marked work divided by this preparation span and 80 CUs rose
  from 20.36% to 51.14% and 4.65% to 34.97% respectively. Hardware
  wave occupancy was not measured. The owner median from FFN
  RMSNorm through Gate/Up fell from 134.64 to 115.52 us. Median K2
  fell from 308.40 to 288.16 us on the owner and 310.08 to 290.16 us
  on peers. Mean K2 time per step fell from 13.27 to 12.47 ms on the owner.
  At 128 tokens the owner K2 median changed from 300.32 to 279.52 us
  with graph and the five features on, 302.72 to 282.72 us with both off.
  For the latter, the three HIP steps without CU instrumentation showed
  a drop in mean K2 time from 11.06 to 10.42 ms per step. Mean time from
  first K1 to last K2 fell from 14.67 to 14.08 ms.
- Tested K2 `428ac96ca8d7231b` against `77e4bb5cef5564a2` on eight GPUs.
  Each rank ran 180 paired cases with one or six rows, owners 0/3/7,
  packed BF16 and FP32 routers, ties, masking, invalid and duplicate hash
  routes, zero inputs, Engram, Sinkhorn iteration counts 1/2/7/19/20/21,
  cooperative or local grid. Compared output bytes, mHC state, owner
  IDs, active weights, shared and FFN buffers and Engram where present.
  No mismatches or mailbox faults. The EP8 BS1 K2 check passed both
  row counts and owners 0/7 on all ranks. Focused full-K2 and profile
  tests passed 186 cases with 20 deselected.
- Earlier routing trials a through e in the 20261227 dispatch results
  measured 203.50, 202.55, 202.32, 204.54 and 202.57 tok/s. All matched
  the 256 IDs. The archived a–e and g/h merged captures are diagnostic
  evidence for those schedules. Use the final three captures above for
  the current layout.
- Results under `bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228/`.
  The three late scheduling trials g/h/i scored 209.51/209.36/209.70
  tok/s with all five features and graph on. Use i with a separate wave
  for Sinkhorn, 60 residual CTAs and only the necessary CTA barriers. These
  trials are separate from the final means. Run one 4096-to-256 request
  per fresh process without warmup, BS1, context 8192, fixed 60% DSpark
  (SGLANG_SIMULATE_ACC_LEN=4), DP 0. Repeat the paired matrix in reverse.
  With graph and all five features enabled, TP8 went from 202.98 to
  209.53 (209.89, 209.16) tok/s vs EP8 184.36 (184.40, 184.31).
  With Peer K1, QKV TP8, Engram WKV TP8, standalone Shared Expert TP8
  and Greedy Head disabled, TP8 graph went from 196.68 to 203.15
  (203.14, 203.16) vs EP8 165.75 (165.70, 165.79). Eager grid TP8 went
  from 194.12 to 200.43 (200.31, 200.56) vs EP8 150.33 (151.14, 149.52).
  Without MTP, TP8 graph and eager measured 73.03 and 70.93 once each.
- All 21 requests on Dec 28, including controls and trials, matched the
  prior 256 output IDs for their MTP setting. Verified inputs, flags,
  counters and the 87-file EP8 rank cache. 16 services returned 1 only
  after SIGTERM with child exit -15. One additional EP8 launch failed
  in communicator initialization before sending a request. Its logs are
  under `bench_results/deepseek_v41_routed_tp8_k2_dispatch_20261228_startup_failure/`.
  The last EP8 and TP8 repeats ran after the environment was restored,
  with NCCL_DEBUG=INFO and NCCL_DEBUG_SUBSYS=INIT for that EP8 launch.
  TP8 still reshards once before the first decode. Mean first token
  latency with graph and all five features changed from 11.70 to
  12.47 s vs 7.39 s for EP8. The separate
  `deepseek_v41_routed_tp8_k2_dispatch_20261228_dp/tp8_graph_dp7` run matched
  all 256 IDs and logprobs of the DP 7 EP8 reference from 2026-12-27.
  It recorded 65 owner graph replays on rank 7 and 65 idle replays per
  peer. That service also exited 1 after SIGTERM with child exit -15.

## DeepSeek V4.1 gfx936 K2 Sparse MLA split across eight ranks (2026-12-27)

- On single-source routed TP8, keep eight of the 64 heads on each rank
  from WQ_B through WO_A, including launches without Peer K1. Reuse the
  existing packed SWA ring and selected-page mirrors. A peer with no K1
  projects its queries in K2. Only QKV-sharded peers take index weights
  on selection layers. The EP8 expert path is intact. With Peer K1 both
  expert modes share the new local attention. Without it EP8 and the
  draft keep the 64-head paged split.
- In six-row verification assign 13 or 14 CTAs to each row and stripe
  keys across them. A wave expands 4, 8 or 16 keys. DPP rotations preserve
  the upper-half-first MMAC order. Stage the values and logits once in the
  existing scratch union. Reuse the FlashMLA tile grouping, online softmax
  and rounding order. Divide each PV result into four-column packs with
  one LSE writer. Pass the live split counts to combine. The new QK and
  PV stages occupy two existing timestamp slots. K2 scratch remains
  81,043,968 bytes and the mailbox 3,936,256 bytes. A new mirror costs
  27,342,352 bytes per GPU only where Peer K1 had not allocated one.
- The first eager version cut the split time but hurt the 128-token
  K1-through-K2 interval. Move history checks to 64 otherwise idle CTAs
  during K1 normalization without QKV sharding. All four waves of a send
  CTA now share the six current rows. Specialize cooperative and graph
  launches so routed local attention can omit the paged decoder. Keep
  the direct launch without mirrors available. The expanded KV cache
  did not improve the HIP probe and was dropped.
- Matched the previous local split on 380 masked, boundary and random
  six-row cases using gfx936 HIP. The 47,163,168 active FP32 LSE/PV
  values and 9,338,880 BF16 combined values matched bitwise. A separate
  one-GPU probe checked all eight head groups against DTK FlashMLA on
  eight inputs, including full shuffled selections and short prefixes.
  All 1,572,864 BF16 values matched. The eight-GPU EP8 K2 check with --bs1
  passed one and six rows on DP 0 and DP 7. The focused full-K2 and trace
  selection passed 182 tests, 20 deselected.
- The merged profiles in `profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_*`
  use two verification steps with HIP tracing, 16 output tokens and fixed
  60% acceptance. At 4096 tokens with the default features and graph on,
  the owner median from QK start to last PV arrival, including the barrier,
  fell from 51.36 to 34.72 us. P95 fell from 52.32 to 35.52 us. The interval
  to WO_A fell from 62.56 to 41.76 us and K2 fell from 337.84 to 308.40 us.
  At 128 tokens the split, split to WO_A and K2 medians fell from
  34.88 to 24.64 us, 46.08 to 31.68 us and 323.76 to 300.32 us.
  With all five switches and graph off at 128 tokens, split fell from
  52.00 to 28.64 us and split to WO_A from 70.88 to 35.68 us. With CU
  timestamps, K2 rose from 298.00 to 302.72 us and the median K1-through-K2
  interval rose from 397.76 to 403.36 us. In this setting only the owner previously
  computed the split. With the defaults it used 46 to 60 CUs per rank.
  All three new captures assigned QK, PV and combine to all 80 physical
  CUs on each of eight GPUs in all 640 K2 grids. Each CU recorded 80
  calls per operation. The kernel counts per layer stayed at two per rank
  with Peer K1 and two on the owner plus one on each peer without it.
- For eager serving, use the existing bounded grid counter for routed
  TP8. There is no graph capture or replay with graph disabled. Direct
  cooperative launches remain available. On the same local-head code
  before the switch the cooperative launch measured 61.52 tok/s
  (61.55, 61.36, 61.65) for one row vs 65.92 previously. With DSpark
  it measured 168.06 (166.87, 169.26). The controls are
  ordinary_eager and tp8_eager. The final eager results below use
  ordinary_eager_grid and tp8_eager_grid.
  The other three 128-token steps in each HIP recording run without
  CU timestamps. On the owner the mean 40-layer span from the first K1
  to the last K2 fell from 16.426 to 14.673 ms. K1 totals went from
  3.504 to 3.552 ms, K2 from 11.790 to 11.060 ms and combined gaps
  from 1.131 to 0.061 ms. The cooperative local-head control measured
  15.711 ms for this span in `profiles/deepseek_v41_routed_tp8_k2_mla_20261227_local_eager_128/`.
- BS1, DP 0, 4096 to 256 tokens, context 8192, no warmups, one request
  per fresh process. Results under
  `bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_local/`.
  Reused the 87-file EP8 rank cache. MTP fixed at 60% with
  SGLANG_SIMULATE_ACC_LEN=4. The main comparison disables Peer K1,
  QKV TP8, Engram WKV TP8, independent Shared Expert TP8 and Greedy Head.
  - TP8 graph 196.81 tok/s (196.73, 196.88) vs EP8 165.66 (165.65, 165.67).
    Changes vs the previous build were +15.97% and -1.16%. Mean TTFT
    was 12.50 s vs 6.45 s and E2E was 13.79 s vs 7.99 s. The one-time
    expert reshard still rules out a second native prefill in TP8.
  - TP8 eager 193.89 (193.99, 193.79) vs EP8 150.50 (149.35, 151.66).
    TP8 improved 18.81% vs the previous build and 28.83% vs EP8.
    Without MTP, TP8 reached 70.20 with graph and 68.64 without
    (68.63, 68.64). Enabling just QKV TP8 with MTP and graph reached
    191.34 and exercised peer query and index projection in K2.
  - All five switches enabled with MTP and graph gave TP8 203.16
    (203.31, 203.02) vs EP8 184.26 (184.30, 184.23). Mean TTFT was
    11.70 s vs 6.91 s and E2E was 12.95 s vs 8.29 s.
  - All 21 samples including launch controls matched the previous
    256 token IDs within each MTP mode. With graph the owner and peers
    made 65 and 455 replays for verification and 256 and 1792 for
    ordinary decode. Eager had no replays. All requests finished before
    shutdown. 17 servers returned 1 following SIGTERM during teardown.
- Separately checked source routing under `bench_results/deepseek_v41_routed_tp8_k2_mla_20261227_dp/`.
  A single EP8 graph server with Peer K1 and QKV TP8 ran five requests
  on DP 0, 3, 7, 0, 7. The 4096 to 256 pair and the 128 to 16 triple
  each matched token IDs and logprobs across owners. An eager TP8
  server on DP 7 with all five switches off matched all 256 IDs and
  logprobs from EP8 on DP 7 exactly. Acceptance was 60% in each request.
  Both servers returned 1 after SIGTERM. All six requests finished.


## DeepSeek V4.1 gfx936 distributed attention mHC post and FFN partials (2026-12-27)

- Routed TP8 follows WO_B output ownership. During WO_A the source uses
  14 of the 16 spare CTAs to send the required residual and coefficients to
  seven peers. The two WO_B CTAs for each tile put their eight BF16 columns
  in the existing LDS union. Each CTA applies attention post and forms the
  FFN mix directly. EP8 still returns WO_B to the source and runs the fused
  64-column mHC path there.
- Eight CTAs per 64-column slice split the 24 FFN logits into groups of
  three, keeping all four streams and the original MMAC accumulation order.
  One CTA per active row in each group also computes its squared norm.
  Each rank gathers seven mixed-input shards into cacheable scratch and
  computes RMSNorm and shared INT8 locally. The source gathers all FFN
  statistics and recovers the materialized residual during Top-k and Sinkhorn.
  The existing WO_B ready epoch protects the reads. The dispatch barrier
  prevents the next layer from recycling a peer's residual too early.
- Layout 13 splits the former source-only stage across WO_B reduction plus
  post, FFN partials, and gather. Layouts 9 and 11 remain readable.
  `profiles/deepseek_v41_routed_tp8_k2_mhc_post_20261226_gather/` contains
  the merged HIP and CU trace for 128→16, fixed 60% acceptance, steps 1–2.
  Every one of 640 K2 launches used 80 distinct physical CUs for each of
  the first two stages. Each of the 640 physical CUs recorded 80 samples
  per stage. Median work per CU ranged from 4.96 to 5.60 us and from
  3.52 to 4.32 us, respectively. Each physical CU received 5–11 router
  and 69–75 shared CTAs over 80 grids. Each rank retained the 72+8
  shared/router split. Per target layer the source still launched two
  kernels and the peers one each. Mailbox and scratch sizes are unchanged.
- Direct remote writes of scattered statistics and residuals regressed
  source K2 p50 to 354.96 us. Coalesced pulls reduced it to 305.84 us.
  Passing WO_B through LDS yielded 300.16 us and 168.57 tok/s with graph.
  Gathering mixed inputs on every rank and overlapping Sinkhorn with Top-k
  reached 298.00 us versus 306.48 us before this work. The WO_B reduction
  to FFN RMSNorm interval fell from 25.28 to 18.88 us. WO_A through the
  start of routed Gate/Up fell from 119.60 to 110.56 us.
- A HIP probe using cooperative WO_B compared the fused path with the
  pre-change mHC implementation on one GPU emulating eight shards.
  Both row counts, sources 0/3/7, and four input scales matched exactly
  for the residual, all eight mixed inputs, 24 logits and squared norm per
  slice. The full-K2 and trace selection passed 178 tests, 20 deselected.
  The real eight-rank profile matched all 16 target output IDs.
- BS1 4096→256, 8192 context, fixed 60% MTP, no warmups and one timed
  request per process in `bench_results/deepseek_v41_routed_tp8_k2_mhc_post_20261226/`.
  Reused the EP8 rank cache on m09r4n08 and the five disabled feature
  switches from the router control. Each MTP configuration uses two fresh
  processes. No slow samples were removed.
  - TP8 graph 169.70 tok/s (169.76, 169.65), EP8 graph 167.61 (167.57, 167.66).
    Mean TTFT was 11.42 s vs 6.64 s. End-to-end time was 12.93 s vs 8.16 s.
  - TP8 eager 163.19 tok/s (166.61, 159.77), EP8 eager 146.81 (143.75, 149.88).
  - Without MTP, one TP8 run per mode yielded 68.63 with graph and
    65.92 without it. The first ordinary graph start on port 33612
    failed before the request with EADDRINUSE (exit 3). The successful
    retry on 27420 is in `ordinary_graph_4096x256_retry`.
  - All 256 output IDs matched the corresponding pre-change runs within
    each MTP mode. Owner and peer replay counts were 65 and 455 with MTP,
    256 and 1792 without. 6 of ten benchmark servers returned status 1
    after SIGTERM at teardown. All ten requests and counters completed.
    The eight-rank profiler exited cleanly.
- Separately tested the benchmark defaults with Graph and fixed 60% MTP.
  With Peer K1, QKV, Engram WKV, Shared Expert TP8 and Greedy Head on,
  routed TP8 and EP8 measured 182.18 and 179.37 tok/s, one fresh process
  each. Both used 18200 peer K1 launches and 65 Greedy Head calls. They
  matched all 256 output IDs. TP8 used the integrated shared projections
  once and returned status 0. The EP8 server returned 1 after SIGTERM.


## DeepSeek V4.1 gfx936 routed TP8 router and shared Gate/Up (2026-12-26)

- Routed TP8 now packs 48 router rows and 288 pairs of shared Gate/Up columns
  per rank once. The FP32 router uses a contiguous row view. BF16 uses eight
  six-column tiles and combines the input and weight loads across the two
  halves of each 16-lane row. A DPP rotation feeds the same four MMAC stripes
  and FP32 reduction tree as before. The shared projections reuse the EP8
  shared-expert packer. The separate shared schedule is only needed under EP8.
  Routed TP8 remains opt-in. The lifetime limit of one native prefill per
  process still applies after redistribution.
- The source normalizes one row per destination CTA and pushes BF16 and INT8
  directly to peers during FFN Sinkhorn. Per-row flags protect these writes.
  Within each 80-CTA grid, eight CTAs compute six router scores per row each.
  The other 72 use four K splits of 1280 elements for each 16-column pair of
  shared tiles. A local grid barrier protects exact INT32 sums staged in the
  unused EP8 activation buffer. Only Top-k waits for the peer score flags.
  Shared reduction, SwiGLU and row-wise quantization overlap that wait.
  The BF16 activation maximum covers all 2304 channels. Layout 11 uses a CTA
  barrier after stage 14. Layout 9 remains readable. The K2 mailbox and scratch
  sizes remain 3936256 and 81043968 bytes, respectively.
- The 75-CTA version with two full-rank handshakes regressed to 322.24 us
  source K2 p50. Removing the handshakes and using 8+72 yielded 310.48 us.
  Overlapping row quantization and accelerating Sinkhorn and Top-k yielded
  306.88 us. Sending the mixed tensor before RMSNorm delayed peers, yielding
  315.60 us and 164.56 tok/s. That experiment was removed. With combined
  operand loads, batches of 10 beat 8 and 20 in the projection microbenchmark.
  The improvement over separate loads was small in full K2. The per-rank
  median time per router CTA narrowed from 11.36–12.32 to 11.52–11.68 us.
- HIP probes compared one and six rows over eight logical shards against
  the full-width reference. BF16 router scores and shared activations matched
  exactly in 8064 and 48384 elements. FP32 router checks also matched.
  Top-k matched 240 cases including ties, masked rows, hashes and both bias
  dtypes. DPP Sinkhorn matched 1572864 scalar results. The focused full-K2
  and trace suite passed 174 tests with 20 unrelated cases deselected.
- `profiles/deepseek_v41_routed_tp8_k2_router_shared_20261226_packed/`
  contains the merged eight-rank HIP and per-CU trace for 128→16, two
  verification steps and 40 layers. All 640 K2 grids used distinct physical
  CUs for the 8+72 split. Each target layer still launched K1 and K2 on the
  source and only K2 on the seven peers. The 16 output IDs matched the
  preceding TP8 profile. Source K2 p50 went from 317.12 to 306.48 us and
  the interval from the end of attention mHC to routed Gate/Up from 62.56
  to 51.36 us. Shared Gate/Up now has a separate reduction stage.
- `bench_results/deepseek_v41_routed_tp8_k2_router_shared_20261226/`
  uses BS1 4096→256 with context 8192 on m09r4n08, one timed request per
  fresh process with no warmup. MTP runs fix the accepted length at four
  (60%). The same EP8 rank cache and disabled optional projection switches
  as the previous TP8 matrix were used. The graph control measured
  164.97 tok/s. Final `packed_graph` and `packed_graph_repeat` averaged
  167.74 tok/s (167.75 and 167.72), versus 166.11 for EP8 graph. Source
  TTFT averaged 11.65 s against EP8's 6.93 s. Eager TP8 measured 160.87
  tok/s against EP8's 151.79. Ordinary eager and graph measured 65.85 and
  67.77 tok/s. All 256 output IDs matched the corresponding pre-change
  controls within each MTP mode. Graph replay counts were 65+455 for MTP
  and 256+1792 for ordinary decode. All seven final benchmark processes
  exited with status 1 after SIGTERM at teardown. Timed requests and
  counters completed. The profiling server exited cleanly. Ordinary
  eager was slightly below the previous 66.63 tok/s single sample.


## DeepSeek V4.1 gfx936 routed TP8 combine and activation quantization (2026-12-26)

- The TP8 capture `deepseek_v41_routed_tp8_current_profile_20261226c` placed
  Gate/Up in the activation-quantization slot. It also used a boundary after the
  last stage of a 23-stage buffer. Discard those per-stage timings. Layout 9
  records dispatch, Gate/Up, the concurrent quantization and shared Down, and
  the final two FFN stages independently. The last CTA participates in the combine.
- Each EP owner previously sent the same 288-channel slice of its 48 experts
  to every rank. Down also indexed the route by half-wave while indexing
  the output by thread group, leaving most columns unwritten. The loader
  now inverts the native HIPC tiling and exchanges all eight destination
  slices layer by layer after native prefill. Each rank receives all 384 experts,
  288 Gate/Up channels and 640 complete Down output columns. The on-device
  redistribution replaces the CPU preservation hook and runs once per model.
  Routed TP8 remains opt-in and single-source. It releases the EP tensors, so
  that process cannot serve another native prefill. Use a fresh process for
  each TP8 request. EP8 remains the default.
- A local 288-channel amax changed token 20 of the 4096-token control.
  Quantization now uses a common maximum across all 2304 BF16 activations
  and rounds ties to even. Down preserves the full INT32 dot, BF16 rounding
  and top-k accumulation order of EP8.
  All 80 CTAs on each rank carry their eight Down columns through a 576-byte
  LDS tile into the six-way weighted sum and shared add. Only the completed
  FFN rows cross back to the source for the output and optional mHC post.
- Top-k selection overlaps shared Gate/Up. Shared Down uses 40 CTAs per
  rank, each processing a 16-column tile, alongside 36 quantization CTAs for
  six-row verification. Single-row decode uses six quantization CTAs. Eager
  kernels specialize the routing mode at compile time. Graph launches use
  the existing device-local grid counter and ordinary HIP kernels.
- Eight-rank checks verified the HIPC redistribution. A single-GPU HIP probe
  covered one and six rows, all eight shard views, 246,528 INT8 activation
  elements, scales, routed and shared FFN results, invalid routes, both scaling
  modes and deferred/materialized mHC. It matched the reference bitwise.
  The related full-K2 and trace tests passed (168 passed, 20 deselected).
- BS1, 128→16, simulated acceptance length 4, two traced MTP steps. Compare
  `profiles/deepseek_v41_routed_tp8_row_20261226/` against
  `profiles/deepseek_v41_routed_tp8_k2_quant_combine_20261226/`.
  Both use the corrected weights, full-row amax and INT32 dot. Inputs, launch
  options and 16 output IDs matched. The merged `deepseek_v41_serving_per_cu.pftrace`
  includes 640 CU tracks, 80 K1 and 640 profiled K2 launches. HIP reports
  640 `dsv41_k2<true, true>` and 960 `dsv41_k2<false, true>` calls.
  The following medians cover 40 layers × 2 steps on the source rank. For
  each stage we measure from the first active CTA start to the last active
  CTA end. The two intervals including waits use the named boundaries.

  | Source interval (µs) | Control | Final |
  | --- | ---: | ---: |
  | Routed activation quantization alone | 7.20 | 5.60 |
  | Gate/Up end to Down start, including waits | 12.48 | 13.52 |
  | Routed Down | 73.44 | 28.64 |
  | Weighted combine and return | 7.04 | 4.48 |
  | FFN output and optional mHC post | 5.76 | 3.68 |
  | Down end to K2 end, including waits | 25.60 | 11.84 |
  | Entire K2 | 433.36 | 317.12 |

  On the other seven ranks the median interval from Gate/Up end to Down
  start fell from 50.24 to 12.32 µs. The new joint stage took 7.04 µs on
  the source. All 640 CUs executed Down and the weighted combine on every
  profiled layer. Per-CU median Down durations ranged from 26.88 to 27.84 µs.
  The final output and mHC post retained all 80 CUs on the source.
- BS1 serving covered six prompt lengths at 64 output tokens and a 4096→256
  case. DSpark used block size 5 and `SGLANG_SIMULATE_ACC_LEN=4` (60%).
  Non-MTP controls omitted the variable. Each monokernel process served
  one timed request with no warmup. Peer K1, QKV TP8, Engram WKV TP8, Shared
  Expert TP8 and Greedy Head stayed off. Context limits were 4096 for input
  128, 8192 for input 4096 and 262144 otherwise. All eight ranks reported
  cached EP8 weights at `/dev/shm/monokernel-dsv41-flash-ep8`, with 87 target
  files per rank and 6 draft files when applicable. TP8 conversion occurred
  once per fresh process, after prefill and before decode.
- The following measurements are decode tok/s. TTFT in seconds is shown for
  MTP eager, where only `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8` differs.

  | Input→output | EP8 MTP eager | TP8 ordinary eager | TP8 ordinary graph | TP8 MTP eager | TP8 MTP graph | EP8 TTFT | TP8 TTFT |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 128→64 | 139.78 | 61.05 | 67.76 | 158.33 | 172.93 | 3.363 | 8.266 |
  | 512→64 | 131.53 | 60.66 | 63.83 | 142.77 | 162.51 | 3.507 | 7.282 |
  | 4096→64 | 147.44 | 64.07 | 65.47 | 153.32 | 168.56 | 6.674 | 12.451 |
  | 51200→64 | 138.18 | 63.83 | 64.94 | 145.59 | 165.44 | 47.286 | 48.605 |
  | 65536→64 | 142.55 | 63.38 | 64.89 | 150.16 | 164.74 | 57.918 | 62.316 |
  | 131072→64 | 141.31 | 64.47 | 64.38 | 150.44 | 162.60 | 111.045 | 117.295 |
  | 4096→256 | 149.97 | 66.63 | 66.24 | 154.09 | 165.23 | 6.604 | 12.645 |

  Target-layer HIP Graph kept SGLang graphs disabled. The owner recorded
  17/65 replays with MTP and 64/256 without MTP at output lengths 64/256.
  Peers recorded seven times as many in aggregate. Each replay had 40
  paired K1/K2 layers on the source. Across the seven shapes, 640 output
  IDs matched between EP8 eager and both TP8 modes under MTP. Another
  640 matched across the TP8 ordinary graph and eager runs.
- The native 4096→256 control used the December 17 BS1 launch recipe,
  loader-only rank cache and native decode Graph, with two 64-token warmups
  and three 256-token samples at context 262144. Mean throughput was
  133.985 tok/s. The three native samples matched TP8 at 64, 91 and
  17 of 256 positions respectively. Native ratios compare throughput only.
- The first ordinary 512→64 eager run timed out in K2 while rank 4 waited
  for rank 0 at stage 2 (WO_A input). Cause unknown. A fresh process with
  the same settings and timeout matched graph output. The failed log is in
  `tp8_off_eager_512x64/`. The table uses `tp8_off_eager_512x64_repeat/`.
  26 of the 36 valid benchmark servers reported exit 1 after the harness
  sent SIGTERM during teardown. All timed requests and counters completed.
  The two profiling servers exited cleanly.
  Additional runs are in `bench_results/deepseek_v41_routed_tp8_matrix_20261226/`.
  The paired MTP eager numbers in `Deepseek 性能对比.md` link to their source
  files, including the three earlier pairs. The earlier 4096→64 TP8 kernel
  control reached 136.39 tok/s with matching output IDs
  (`bench_results/deepseek_v41_routed_tp8_row_4096_20261226/`).


## DeepSeek V4.1 gfx950 TP8 enablement (2026-12-25)

- Reused the repository's existing gfx950 TP8 design from commit `eac7c56` instead of
  copying the separate V4-Pro kernels. V4.1 attention now allows TP8, pads its eight
  local heads to the 16-head MFMA tile, zeroes the padded query rows and suppresses
  padded partial writes.
- The TP8 MoE shape is 288 real intermediate channels and 384 padded channels. The
  row-major Down GEMV accepts the 288-channel half step, and K1's reduction LDS is
  sized for the single wq_b task at TP8. Target and DSpark draft specs, the kernel
  test matrix and the README support table now include TP8.
- CPU syntax, TP2/TP4/TP8 geometry and flag-layout checks passed.
  `test/unit/test_deepseek_v41_index_plan.py` passed 51 tests. gfx950 FlyDSL
  compilation and numerical serving tests remain unrun because this shell has no
  FlyDSL or SGLang plugin installation.


## DeepSeek V4.1 gfx936 routed-expert TP8 preparation (2026-12-24)

- The routed K2 experiment was adjusted to follow the existing gfx936 `moe.hip`
  implementation. Gate/Up uses the existing 16-lane projection helper over the
  288-channel TP shard, while Down keeps the existing per-route mailbox output
  contract and projection order. The source rank then uses the existing TP
  mailbox reduction. The article's 256/320 rotation scheme is not used.
- The changed gfx936 K2 extension compiled successfully. The first serving retry
  with routed TP8 and Shared Expert TP8 disabled completed a BS1 16→2 smoke
  request with `complete=true` at 7.10 decode token/s. After aligning routed
  activation rounding with `moe.hip` (ties-away-from-zero), a fresh same-shape
  smoke completed at 11.29 decode token/s. These are one-repeat smoke results,
  not throughput comparisons. The earlier VM fault was caused by indexing
  Gate/Up over 2304 channels instead of the existing 288-channel TP shard.
- A same-input EP8 smoke request also completed with `complete=true` at 24.88
  decode token/s and output IDs `[223, 18]`; the routed TP8 request returned
  `[223, 27595]`. The TP8 path is therefore runnable but is not yet numerically
  equivalent to the existing EP8 path.
- A temporary FP32 per-rank Down partial mailbox was tested to remove one
  possible BF16 rounding point. It still changed the second output to `46048`
  and reduced the smoke decode to 11.64 token/s, so it was reverted. The
  existing BF16 per-route mailbox contract remains the active implementation.
- A full six-input current-code matrix was completed with MTP enabled,
  `SGLANG_SIMULATE_ACC_LEN=4`, Graph off, and Peer K1/QKV/Engram/Shared Expert/
  Greedy Head TP8 disabled. Routed TP8 decode was `49.12/52.62/55.60/57.12/
  55.93/56.11` token/s for inputs `128/512/4096/51200/65536/131072`. The
  same-process EP8 matrix was `115.95/141.37/139.16/138.03/136.54/126.95`
  token/s, so Routed TP8 reached `37.2%/44.2%/40.0%/41.4%/41.0%/44.2%` of
  EP8. Each case used one repeat and every result was `complete=true`.
  Routed mode releases EP weights before decode, so the six Routed cases were
  run in separate processes. A same-process multi-input attempt correctly
  failed at the later native prefill because those EP weights had been freed.
- A current-code TP8 profile was captured with MTP acceptance length 4, Graph
  off, all other TP8 options off, input 128 and output 16. It contains 640 CU
  tracks, 80 K1 launches and 640 K2 launches across two decode steps. The
  merged profile is
  `profiles/deepseek_v41_routed_tp8_current_profile_20261226c/deepseek_v41_serving_per_cu.pftrace`.
  The raw HIP trace is `serving.pftrace` in the same directory, with stage data
  in `cu-stages.csv.gz` and `grid-stages.csv`.

- The 2026-12-22 and 2026-12-23 serving work enabled Peer K1, QKV TP8,
  Engram WKV TP8, Shared Expert TP8 and the Greedy Head. The routed experts
  stayed on EP8. With `SGLANG_SIMULATE_ACC_LEN=4`, MTP+Graph reached
  188.47, 180.84, 174.72, 170.27, 169.05 and 165.65 token/s for input
  lengths 128, 512, 4096, 51200, 65536 and 131072. The corresponding
  MTP+Graph rows were 5.00%–8.18% above the 2026-12-22 version and
  26.85%–37.35% above the native BS1 Graph-off baseline. The raw results are
  under `bench_results/deepseek_v41_shared_expert_tp8_matrix_20261223/` and
  the comparison is recorded in `Deepseek 性能对比.md`.
- The article about fine-grained expert scheduling describes TP8 for routed
  experts with 2304 intermediate channels. A plain split gives 288 channels
  per rank. Its 256/320 rotation is only needed when the Down implementation
  requires a 64-channel tile. The gfx936 MMAC instruction accepts K=32, while
  this repository's HIPC helper currently consumes two 32-channel MMAC tiles
  together and therefore has a local 64-channel constraint. The existing
  `moe.hip` already uses `Inter = 2304 / 8` and is a rank-local TP8 numerical
  prototype, but it is not connected to full-K2 serving or to an inter-rank
  reduction.
- A routed-expert TP8 serving path must redistribute the current EP8 layout.
  Each rank currently owns 48 complete experts with 2304 intermediate channels.
  TP8 would make every rank hold all 384 experts with 288 intermediate channels,
  gather the routed input on all ranks, run Gate/Up and Down partials locally,
  then reduce the six weighted Down partials to the source rank. This is a
  separate path from Shared Expert TP8 and must preserve the existing EP8 path
  until numerical and serving checks pass.
- Before the integrated path was added, the first implementation step was to
  validate the existing 288-channel rank-local kernel and its full TP sum on
  real checkpoint weights. That standalone check passed, but it does not prove
  full-K2 serving equivalence. Do not combine this experiment with the
  prohibited full SGLang CUDA-Graph replay configurations.
- The first TP8 numerical probe was added as
  `tools/verify_deepseek_v41_gfx936_tp8.py`. On eight gfx936 cards it loaded
  real layer-0 checkpoint shards, reduced the Routed+Shared rank partials with
  NCCL and matched the reduced Python reference at `NRMSE=0.0` for four
  inputs. The same one-input check passed at layers 2, 20 and 39. The command
  was run with `torchrun --standalone --nproc_per_node=8`. This is a standalone
  kernel check and does not claim full-K2 serving integration or MTP support.
- The layer-0 four-input set also passed the optional CUDA/HIP Graph replay
  check with `NRMSE=0.0` for every input. The Graph result only covers the
  standalone prototype's capture and replay, not the forbidden full-K2 Graph
  configuration.
- A single-rank layer-0 timing probe measured 20 eager launches at a median
  proxy of `0.324 ms` per launch on rank 0. This excludes the inter-rank
  reduction and all attention, mHC, cache and scheduling work, so it is not a
  serving throughput measurement.
- Full-K2 now has an opt-in routed-expert TP8 path controlled by
  `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=1`. The default remains the original EP8
  flow. Routed TP8 captures the EP-local canonical packed weights on the host,
  gathers the same 288-channel slice from every EP rank, computes the routed
  partials on all TP ranks, and sums them with the existing mailbox reduction.
  The source rank still owns the routed input and final output row.
- The original EP8 flow was served successfully after the TP8 changes with a
  deterministic BS1 request. Routed TP8 also completed BS1 requests without
  the earlier invalid-address fault after fixing the route-output index in
  `combine_tp8` and adding the cross-rank readiness barriers.
- Routed TP8 generation is not token-identical to EP8 yet. For the same
  deterministic prompt and eight output tokens, EP8 returned
  `人工智能的发展历史可以追溯到20世纪`, while the current TP8 source-
  aggregation path returned a different continuation. Do not report routed
  TP8 as numerically equivalent until a logit-level comparison passes.
- The integrated routed path was corrected to take the same 288-channel TP
  slice from every EP-local expert shard before gathering experts. The earlier
  implementation assigned each expert to the channel range of its owner rank.
  Native EP8 GPU weights are now retained, while TP8 weights are materialized
  lazily and cached by layer in the routed-only process. This keeps the
  original EP8 path available in the default process.
- TP8 weight gathering now uses SGLang's `GroupCoordinator.all_gather`, which
  routes through the HCU-aware registered collective. The standalone layer-0
  verifier still passes three trials with `NRMSE=0.0` after this change. Full
  service parity is still unverified because subsequent launcher attempts were
  stopped during scheduler startup, by external GPU pressure or a child
  `SIGKILL`/Gloo disconnect before a request was served.
- The TP8 gather path now packs the Gate/Up and Down scale tensors into one
  scale collective per layer instead of two. The shape-only reshape check,
  Python compilation and eight-card standalone verifier passed, with the
  verifier remaining at `NRMSE=0.0` for all three trials.
- TP8 routed weights are now cached per layer after their first construction.
  Later decode steps reuse the GPU tensors instead of repeating host copies and
  cross-rank gathers. This changes launch overhead only and still keeps the
  native EP8 weights and flow intact.
- The benchmark launcher keeps `SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=0` unless
  the user explicitly enables it, so ordinary launches continue to use EP8.
- On 2026-12-24 the old `/dev/shm/monokernel-dsv41-flash-ep8` cache was removed
  and rebuilt from all 48 source shards. The new manifest passed verification.
  A default EP8 deterministic request completed after the rebuild with output
  IDs `[4729, 1875, 201, 1, 582, 19884, 89696, 98080]`. Routed TP8 still did
  not reach a request because a scheduler child exited during the startup
  DeepGEMM/Gloo rendezvous.
- A routed-TP8 BS1 smoke launch was retried with MTP and Shared Expert TP8
  disabled. All ranks loaded the model and reached scheduler initialization,
  but rank 4 then saw a Gloo `all_reduce` connection close from another exited
  rank in `refresh_deep_gemm_layout_memory_budget`. No routed K2 launch ran.
- A second launch with `SGLANG_DEEPGEMM_STANDARD_LAYOUT=compact` preserved the
  HCU W4A8 layout, but a scheduler child was killed before readiness and the
  remaining ranks reported Gloo disconnects. The standalone eight-card TP8
  timing still completed. Over 100 layer-0 launches, the rank-local kernel was
  `0.3238 ms` and the kernel plus NCCL TP reduction was `0.3682 ms` at the
  slowest rank, or about `2715.8` standalone TP8 expert calls/s. This excludes
  attention, mHC, cache, router scheduling and service overhead.

## 2026-12-24 routed expert TP8 optimization results

- The integrated route path reached a deterministic single-request MTP service with
  `SGLANG_SIMULATE_ACC_LEN=4`. Wave-parallel routed projections use eight 32-thread
  route groups per CTA, and Gate/Up share one input walk. The final measured routed
  TP8 result was `50.36` token/s and `19.86 ms` TPOT at context 4096, input 128,
  output 16, Graph off, with Peer K1, QKV TP8, Engram WKV TP8 and Shared Expert TP8
  disabled. The same configuration with routed TP8 disabled measured `119.88`
  token/s and `8.34 ms` TPOT. Routed TP8 is still `2.38x` below this EP8 reference.
  Results are in `bench_results/deepseek_v41_routed_tp8_unroll_20261224/` and
  `bench_results/deepseek_v41_ep8_baseline_nok1_20261224/`.
- The route32 kernel preserved the output IDs of the earlier validated route8
  implementation. A 16-thread route group was slower at `21.73` token/s. A
  temporary LDS copy of all six quantized inputs exceeded the gfx936 64 KiB
  local-memory limit and was removed. Partitioning Down output columns across
  ranks was removed after it dropped other ranks' intermediate-channel
  contributions. Fusing the six Down routes changed the floating-point
  accumulation order and output IDs, so that experiment was removed as well.
- A global packed-loop unroll and a `restrict` pointer variant were also
  measured and removed. They reduced the service result to `47.88` and
  `33.02` token/s respectively.
- The default EP8 path remains unchanged and the routed path remains opt-in.
  The integrated Peer K1/QKV/Engram configuration still has no successful routed
  end-to-end result. Routed mode releases duplicate EP8 expert tensors before
  building its TP8 cache, so a later native EP8 fallback in the same process is
  not supported. This limitation is confined to the opt-in routed mode.

## 2026-12-25 routed expert TP8 per-CU profile

- The first routed TP8 profiling attempt produced the raw hipprof
  `serving.pftrace` and per-rank `.pt` timelines, but the exporter stopped because
  the routed K2 early-return path did not write its activity mask. The path now
  completes the K2 timeline with the regular layout and refreshes the hardware
  CU ID before exporting.
- A full hipprof capture with MTP enabled and simulated acceptance length 4 now
  exports `profiles/deepseek_v41_routed_tp8_pftrace_20261225d/deepseek_v41_serving_per_cu.pftrace`.
  The same directory contains `cu-stages.csv.gz`, `grid-stages.csv` and
  `trace-summary.json`. The summary reports 640 physical CU tracks, 40 K1
  launches and 320 K2 launches across all eight ranks. The default EP8 flow was
  not changed.
- A packed byte-level per-layer gather reduced the logical collective count from
  three to one and preserved all output IDs, but the larger byte collective
  lowered routed TP8 from `50.36` to `42.10` token/s at the fixed 128→16 case.
  The experiment was reverted. The benchmark result is kept under
  `bench_results/deepseek_v41_routed_tp8_packed_gather_20261225b/`.

## 2026-12-25 routed TP8 CU work balancing

- Routed gate/up originally assigned four intermediate rows to the first 64
  CTAs and two rows to the final 16 CTAs for each selected route. The mapping now
  assigns four rows to the first 48 CTAs and three rows to the remaining 32
  CTAs. Weight access order and quantization remain unchanged.
- The balanced mapping compiled and produced the same output IDs as the routed
  TP8 baseline. At context 4096, input 128, output 16, MTP acceptance fixed at
  4, it measured `50.12` token/s and `19.95 ms` TPOT versus the previous
  `50.36` token/s and `19.86 ms` TPOT. The result is under
  `bench_results/deepseek_v41_routed_tp8_balanced_gate_20261225/`.
- The per-CU capture is under
  `profiles/deepseek_v41_routed_tp8_balanced_gate_20261225b/`. A two-part
  routed activation quantization experiment preserved output IDs after using
  the original `127 / amax` operation order, but raised TPOT to `37.08 ms` and
  was reverted. The rejected result is under
  `bench_results/deepseek_v41_routed_tp8_split_quant_exact_20261225/`.

## 2026-12-25 RCCL stream and routed K2 follow-up

- The per-CU profile still shows 104–136 RCCL queues per GPU, with 98–130
  queues containing one copy event. The one-copy queues are created by RCCL
  P2P channel setup and do not originate in the routed K2 source. They cannot
  be safely merged by changing the application-side stream selection.
- Capping `NCCL_MAX_P2P_NCHANNELS` to 1 and 2 reduced the channel count but
  lowered the same fixed 128→16 routed TP8 decode to `37.67` and `29.28`
  token/s respectively. Both settings were rejected and are not part of the
  default launch.
- A 32-lane routed gate/up dot-product variant compiled and passed the unit
  suite, but changed output IDs and measured `36.05` token/s. It was reverted.
  The validated source remains the 16-lane route-group implementation.
- A single-wave 64-thread quantizer for the 288-wide routed activation kept
  the output IDs identical but measured only `30.41` token/s. Register and
  launch overhead outweighed the smaller reduction, so this variant was also
  reverted.

## gfx936 device incident (2026-12-15) — do not repeat

**Keep `--disable-cuda-graph` for DeepSeek V4.1 Flash INT4 full-K2 serving on
gfx936. Do not retry full-K2 DSpark decode Graph replay, including warmups,
profiling, or automatic retries after a reboot.** This restriction applies to
the monokernel serving path. Native SGLang Graph was tested separately.

- The incident used `SGLANG_AMD_DSV41_FULL_K2=1`, TP8/attention DP8/EP8,
  DSpark block size 5, context 1024 and 2048 total tokens. The test removed
  the benchmark's Graph disable flag and set `--cuda-graph-backend-decode full`
  and `--cuda-graph-bs-decode 1`. K1 accepted the Graph's INT32 raw cache slots.
- All eight ranks captured target and draft graphs. The first global BS1
  warmup (128→32, DP rank 0) completed prefill at 14:06:48 in the server log.
  During replay, devices 1–7 reported `HSA_STATUS_ERROR_EXCEPTION` (0x1016)
  and `KERNEL VMFault`. Their queue dumps showed `dsv41_k2` first. No matching
  dump was found for device 0. The service aborted before any timed sample.
  The failing instruction and root cause remain unconfirmed.
- PyTorch subsequently saw zero GPUs. Device enumeration partially returned,
  but `hy-smi` still reported an `mkfd` open failure. All eight devices later
  recovered without a reboot and passed allocation, arithmetic and eager
  serving checks. The replay failure remains unresolved. Keep Graph disabled
  on this path and use the saved evidence for investigation.
- Evidence under `bench_results/deepseek_v41_monokernel_graph_20261215_1345/full_k2_1024/`
  includes `launch.json`, `server_info.json`, `server.log` and `client.log`.
- **Separate eager profiling incident at 14:55:01.** Do not retry the
  experimental 24-stage K2 with a separate EP epoch timestamp (gfx936
  extension `9ed784e68d9679f2`). On TP8/attention DP8/EP8, DSpark 5,
  BS1 512→64 with hipprof and four CU rounds, Graph was disabled.
  During the traced request one queue reported
  `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` and seven reported
  `HSA_STATUS_ERROR_EXCEPTION`. The first host traceback includes K2
  launch. The faulting device instruction is unknown. No CU dump was
  saved. The experimental instrumentation was removed. Use the existing
  23-stage captures offline for wait accounting. The launch and server
  log are in `profiles/deepseek_v41_bs1_idle_20261215_1451/`.
- **Eager synthetic K2 stress, 18:36:40.** Do not repeat the transition
  from single-source cases to a tight multi-source K2 loop on eight
  ranks (one row per rank, source -1, SWA only, no host sync between
  launches). With 23-stage instrumentation and Graph off, seven BS1
  cases completed. The BS8 bitwise checks passed before the timing
  loop hit `HSA_STATUS_ERROR_EXCEPTION` on all queues. The gap to
  failure was about 10 s, consistent with the EP wait timeout. No
  instruction or variant was identified. The cards returned to idle.
  Evidence is under
  `bench_results/deepseek_v41_operators_20261215_1811/incident_bs8/`.
- **Eager synthetic K2 stress, 20:09:55.** Do not run back-to-back
  standalone eight-rank K2 timing loops, even for BS1. With Graph off
  the harness queued 3 warmups, 27 timed launches and 27 launches with
  23-stage marks between host synchronizations. The last marker was
  for the original `9fe257e6ce90db5f` kernel, source 0, six rows,
  128 SWA and 256 extra keys. Bitwise checks had passed. VRAM use
  rose from about 1.3 to 5.3 GiB per card during the run. Eight
  queues reported `HSA_STATUS_ERROR_EXCEPTION`. The faulting
  instruction and cause remain unknown. All eight cards returned
  to idle and passed allocation, arithmetic and synchronization.
  Use normal BS1 serving for timing. Logs and partial measurements are
  in `bench_results/deepseek_v41_operators_20261215_1811/incident_bs1/`.
- **Eager ordinary serving, 20:49:09.** The full-K2 BS1 CLI completed
  512→64, 512→32 and 128→64 (one warmup and six samples each). The
  second timed 128→32 request was submitted at 20:49:09. All eight
  queues reported `HSA_STATUS_ERROR_EXCEPTION` after the last timestamp
  at 20:49:11. Graph, DSpark and profiling were off. After the workers
  exited, cards 1 and 7 still showed 6529 MiB each. The host stacks
  include K2 launches. No device instruction was identified. Contention
  and the EP timeout trap are possible factors, neither is confirmed.
  Do not repeat this matrix with the trapping kernel `6c21c9133b3453e5`
  or run GPU tests while other workloads occupy the cards.
  All eight devices subsequently passed allocation, arithmetic and
  synchronization. Evidence is in
  `bench_results/deepseek_v41_operators_20261215_1811/full_k2_decode/`.
  The gfx936 K2 now broadcasts a sticky error on the same 10 s timeout.
  Only local waiters set the grid exit flag. The scheduler checks the
  rank, peer and stage before consuming the result. The wait error
  path was simulated on CPU. Do not induce a GPU timeout to test it.
- **Ordinary decode, 2026-12-17 13:59, cooperative layer graph.** Do
  not replay the stack of cooperative K1/K2 HIP graph nodes assembled
  via `hipGraphKernelNodeSetAttribute(...Cooperative...)`. This test
  kept SGLang graphs disabled, MTP off, TP8/DP8/EP8 and one visible
  GPU per worker. A local graph captured just the target layers for
  one real BS1 request (248→24, context 8192). All eight schedulers
  reported `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (0x29) and
  VMFault on the first request. The queue dumps begin with a K1 on
  the owner and K2 on each peer, with 40 K1 and 320 K2 packets in
  total. The faulting instruction is unknown. No output was saved.
  The test's remaining process group was stopped and all eight cards
  returned to 2 MiB. Evidence is in
  `bench_results/deepseek_v41_mono_graph_20261217_1345/ordinary_graph/`.
  Keep the native SGLang full-graph replay prohibition above.

**Separate BS1 target-layer graphs (2026-12-17).** The user authorized
ordinary decode first and then the new six-row DSpark target path. Use
`python bench_deepseek_v41.py --graph --context-length 8192`, adding
`--no-mtp` for ordinary decode. Both keep `--disable-cuda-graph`.
The launcher sets `SGLANG_AMD_DSV41_GRAPH=1` and
`HIP_GRAPH_ACCUMULATE_DISPATCH=0` before HIP starts. With dispatch
accumulation enabled, DTK reports two opaque nodes for both 40 and 80
kernel launches. The new graph requires individual ordinary HIP nodes
and a bounded local grid barrier in cacheable device memory. Keep the
cooperative nodes and SGLang Graph configurations above disabled.

Each target step has one replay per rank, 40 K1/K2 pairs on the DP
owner and 40 K2 nodes on each peer. Page preparation, Engram hashing,
the draft, sampling and fault checks stay outside the graph. Per-CU
instrumentation still uses eager execution. On both paths the 248→24
page crossing and eight serial 16-token requests matched eager IDs.
The eight requests also matched output logprobs and DSpark work.
Evidence is under `bench_results/deepseek_v41_mono_graph_20261217_1345/`
in `ordinary_graph_local/` and `mtp_graph_nodes/`.

**BS1 graph tuning (2026-12-17).** Only lane 0 of the first wave polls
the local grid counter in each CTA. It broadcasts the stop bit through
LDS at the block barrier. The timeout and peer fault checks still apply.
K1 writes captured DSpark states into one packed buffer. The owner copies
it once per replay and padded peers skip the hidden-state transfers.
The 248→24 page crossing and eight serial 16-token requests still match
eager for ordinary decode and natural DSpark. At 512→64 and 4096→64 the
six-run means are 63.49/61.79 and 74.82/129.37 tok/s respectively.

Evidence is in `bench_results/deepseek_v41_graph_opt_20261217_1613/`.
`ordinary_final/` and `mtp_final/` use context 8192. At context 262144
with `SGLANG_SIMULATE_ACC_LEN=4`, `paired_mtp/pairs.json` records six
interleaved pairs per length with identical IDs and verify counts.
Retaining both implementations for all eight DP sources in the test
harness preceded a large slowdown. The cause is unknown. The subsequent
`paired_mtp/results.json` and the CPU-contended `mtp_acc60/results.json`
are incomplete. The single-version `mtp_acc60_final/` sweep completed all
six lengths with two warmups and three repeats each. All 18 output ID
sequences matched eager monokernel in
`bench_results/deepseek_v41_bs1_acc60_20261217_1109/mono/`. Only the
128-token input matched the native SGLang outputs.

## DeepSeek V4.1 gfx936 BS1 decode and profiling (2026-12-19)

See `Deepseek 性能对比.md` for the full throughput tables. Run the six
configurations serially on eight idle cards. Keep SGLang Graph disabled
as described above. Only `--graph` enables the local target-layer graph.

```bash
python3 bench_deepseek_v41.py --batch-size 1 --context-length 262144 \
  --input-len 128 512 4096 51200 65536 131072 --output-len 64 --warmups 2 --repeats 3
```

Run each row once without and once with `--graph`.

| Result prefix | Extra argument | `SGLANG_SIMULATE_ACC_LEN` |
| --- | --- | --- |
| `off` | `--no-mtp` | unset |
| `natural` | none | unset |
| `acc4` | none | `4` (3 of 5 drafts accepted) |

The 36 cases under `bench_results/deepseek_v41_matrix_20261219_2054/`
contain 108 timed requests. The interrupted `acc4_graph/results.json`
has five complete cases. Use `acc4_graph_tail/results.json` for 131072.
The first five used the rank cache. The resumed runs loaded the checkpoint
directly. All 54 eager/graph pairs matched output IDs and speculative work.
At fixed acceptance, graph decode reached 159.00–179.61 tok/s, 21.76–30.89%
above the Dec 17 native BS1 baseline. This comparison measures throughput
only. With natural acceptance, graph improved throughput by 7.35–9.91%
over eager monokernel.

**Visibility and timing.** Benchmark and profiler share `decode_environment`.
Keep `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1` (default). Explicit overrides
appear in `launch.json`. At 512→64 with fixed acceptance and no profiler,
setting it to 0 produced 72/120 steady intervals over 35 ms versus 0/120
with 1. The driver mechanism is unconfirmed. See `visible0_acc4/` and
`vec_acc4/` under `bench_results/deepseek_v41_opt_20261219/`.

**Profile interpretation.** Graph replays reuse instrumented buffers.
`--cu-skip` controls which marks are saved. hipprof can record more
replays than the client reports. The merger selects the saved step numbers
in groups of 40 K2 launches per rank and includes draft, heads, sampling
and copies. Eager captures already select the instrumented launches.
Check `profiles/deepseek_v41_opt_20261219/{final_64,final_plain}/` for
steps 9–10 with 80 K1 and 640 K2 launches across 640 CU tracks.

Use the owner timeline for draft FFN cost. Peer kernels include waits
for the owner. In the matched `before_one_visible/` and `vec/` captures,
the three owner FFNs together fell from 0.584 to 0.379 ms and sampling
from 0.487 to 0.307 ms. Paired HIPC loads, draft sampling changes and
vectorized sparse MLA combine with inverse RoPE reduced the full step
from 26.554 to 24.765 ms.

## Current focus

**New user request (2026-11-30): begin GLM-5.3-Flash adaptation to gfx936**, using
`/public/home/panyq/yiny/modelscope/models/ZhipuAI--GLM-5.3-Flash/snapshots/master/`.
Initial bring-up is TP8, text only, no MTP. Qwen3.8-Flash-Next remains the existing
BF16 TP8 reference; its notes below do not describe GLM's quantization or architecture.
Qwen3.8-27B and other upstream gfx950 models remain out of scope.
User working preference: run the relevant tests immediately after edits, fix failures
directly and rerun the affected checks; do not stop to ask whether to test or repair.

## DeepSeek-V4.1-Flash-1017 gfx936 bring-up (2026-12-11)

- The checkpoint is `/dsv41flash/`. All 48 Safetensors headers agree with
  the index (143,273 tensors) and shard file sizes. The text payload is
  263.83 GiB plus 188.83 GiB of FP8 Engram tables. Vision and MTP account
  for another 0.90 and 7.17 GiB. Start with TP8 and text decode, with
  speculation off. Even with Engram offloaded, four 64-GiB cards cannot
  hold the main text payload. The checkpoint has offset-8 packed INT4
  routed weights with BF16 channel scales, and INT8 attention, shared
  experts, and Engram projections with FP32 channel scales.
- Stock SGLang `0.5.18+dtk2604.torch2110.2610211227.g414c32` rejects
  `deepseek_v41` at `get_config`. The repo-local `register_config()` lets
  SGLang read the original config and tokenizer offline, with the V4.1
  architecture name, ratios 0/1/2, Engram layer IDs and channel quantization.
  Its registry still lacks `DeepseekV41ForCausalLM`, the V4.1 cache and
  Engram glue, and the upstream Mono registration API. The installed V4
  attention admits ratios 0/4/128. The next serving step is the repo-local
  model and prefill/decode cache backport. The installed package and
  snapshot were left untouched. The gfx950 K1/K2 expect MXFP8/MXFP4 and
  newer AITER FlyDSL helpers (`dpp_utils`, `tensor_shim`).
- The requested `0.2.0+dtk2610.torch2130.2612080009.g637d67` wheel does
  not resolve for this Python 3.10 and DTK 2604 / Torch 2.11 environment.
  The same commit's `0.2.0+dtk2604.torch2110.2612080909.g637d67` wheel
  passed the archived gfx936 BF16 MMA and SiLU verification, including
  Graph, in an isolated `/tmp/monokernel-dsv41-flydsl/overlay` install.
- `sgl_amd_mono.deepseek_v41.gfx936` ports K2's rank-local expert stages
  for one BF16 token. A single 80-block HIP launch computes the
  sqrt-softplus top-6 router, dynamic INT8 quantization, packed routed
  and INT8 shared SwiGLU, and rank-local accumulation. It keeps the
  packed checkpoint representation and emits a BF16 rank partial for
  the later TP sum and HC residual. Layer 0 weights from ranks 0 and 7
  pass ten component cases using synthetic BF16 inputs and SGLang's
  INT8 quantizer in the PyTorch reference. Expert IDs match, the worst
  output NRMSE is 0.00003792, and each Graph replay matches eager
  bitwise for the output, expert IDs and weights. The regression command is
  `python3 -m tools.verify_deepseek_v41_gfx936 --rank 0 7 --graph`.
  Evidence is under `monokernel_reports/deepseek_v41_gfx936_20261211/`.
- **BW1000 native HIP K1 and official recipe check (2026-12-11).**
  `attention_front.hip` implements the K1 `wq_a`, `wkv`, latent RMSNorm
  and `wq_b` stages in one gfx936 cooperative launch. K1 and K2 share
  the DTK launch, dynamic quantizer and INT8 dot primitives in `device.h`.
  K1 takes a BF16 input after the HC seam and input norm. It returns
  eight local query heads, replicated normalized KV and the Q latent
  before RoPE and cache writes. All 160 cases on layers 0/2/20/39 and all
  eight TP shards match the PyTorch and installed SGLang INT8 reference
  bitwise for all three tensors, including eager against Graph replay.
  The K2 header refactor reproduces the original five rank-0 results.
  The 56 CPU tests pass. These checks run without FlyDSL installed.
  Reproduce K1 with `python3 -m tools.verify_deepseek_v41_gfx936 --component
  k1 --layer 0 2 20 39 --rank 0 1 2 3 4 5 6 7 --graph`.
- Hygon's BW1000 eight-card IFB command uses TP8/DP8/EP8, DeepEP,
  `deep_gemm`, LightOp, W4A8 HIPC, per-rank host Engram tables and
  DSpark. The local HIP component checks use pure TP8 tensor shards
  with one row and no speculative decoding. Running the official
  command against `/dsv41flash/`, with loopback and a free local port,
  reaches `get_config` and fails before loading weights on the
  installed `g414c32` build. Enabling the repo-local config registration
  lets the same arguments resolve in a preflight, but the registry has
  no `DeepseekV41ForCausalLM` and the backend defaults to generic FA3.
  Static inspection of the downloaded
  `g60dc9d` (DTK 2604) and `g4ffdda` (DTK 26101) wheels also found
  the HIPC flags and no V4.1 architecture or per-rank Engram integration.
  Both wheels were inspected as archives. The official invocation,
  logs and wheel audit are in the same report directory.
  [Hygon BW1000 IFB recipe](https://github.com/HYGON-AI/inference-cookbook-das/blob/main/docs/model-deployment/sglang/deepseek-v4.1.md#deepseek-v41-flash-1017-channel-int4-w4a8-ifb-bw1000-8x-sglang-0518)
- Searching `deepseek_v4_1`, `DeepseekV4_1` and `deepseek_v4.1` also
  finds no alternate entry in the installed SGLang or either wheel.
  `vllm/models/deepseek_v4_1/` is the vLLM package name. Upstream SGLang
  normalizes the checkpoint architecture `DeepseekV41ForCausalLM` to
  `DeepseekV4ForCausalLM` in `configs/deepseek_v41.py`. Its shared model
  implements V4.1's ratios 1/2, compressor, indexer and Engram. The
  installed DTK model still admits ratios 0/4/128 and lacks those V4.1
  modules. The separate V4.1 registry name is therefore insufficient
  as a compatibility check for a build that performs normalization.
  [Upstream config](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/configs/deepseek_v41.py)
- **Native SGLang container `g794ae0.dpsk` (2026-12-11).** The checkpoint
  is mounted at `/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/`.
  SGLang `0.5.18+dtk2604.torch2110.2611131745.g794ae0.dpsk` parses it
  directly and dispatches `DeepseekV4ForCausalLM` with model type
  `deepseek_v41`, the `dsv4` attention backend and FP8 KV. The installed
  implementation includes V4.1 ratios 1/2, Engram and channel W4A8.
  The text smoke uses the BW1000 TP8/DP8/EP8 topology, DeepEP,
  `deep_gemm`, LightOp and HIPC, with a 1024-token context, eager
  execution, `vision_n_layers=0` and speculation off. This build selects
  per-rank host Engram storage using
  `SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank`. It divides the
  prefill chunk size by DP size, so `--chunked-prefill-size 2048` gives
  256 tokens per rank to match the KV page size. All eight ranks loaded
  all 48 shards. SGLang reported 47.04–49.18 GB of weight loading memory
  per rank and 23.60 GiB of host Engram per rank, with both tables backed
  by huge pages. Weight loading took 993 s and engine startup 1071 s.
  `/v1/chat/completions` returned the expected Chinese answer with a
  natural stop (14→8 tokens) and `/generate` returned all eight requested
  output IDs (12→8 tokens). The cold chat request includes kernel
  compilation. This establishes a native eager text baseline for the
  gfx936 port. Graph, DSpark, vision and the local K1/K2 serving hooks
  remain unverified. The service exited after the smoke and all eight
  cards returned to idle. The launch script, logs and responses are in
  `monokernel_reports/deepseek_v41_g794ae0_20261211_161854/`.
- **First gfx936 serving topology (2026-12-11).** Use TP8/EP8/DP8 and
  DSpark block size 5, with static verify and the same DeepEP HIPC
  dispatch on the target and draft. DP attention gives each rank all 64
  query heads and EP gives it 48 full routed experts of width 2304. The
  user requested an incremental port from the existing gfx950 FlyDSL
  implementation. Keep its structure and repair each reproduced failure
  on gfx936. Keep the existing pure-TP8 HIP checks as numerical references.
  The later DP8/EP8 HIP prototype was stopped and archived under
  `monokernel_reports/deepseek_v41_mono_dspark_g794ae0_20261211_170653/`.
  As component references, its K1 passes 20 six-row cases at up to
  0.00002290 NRMSE, and its K2 passes 24 nonempty cases against native
  masked HIPC/LightOp at up to 0.00067973 NRMSE. The LightOp path rounds
  both the SiLU result and its product to BF16 before INT8 rounding.
- The native DSpark attempt loads all target and draft weights. The
  draft adds 6.74–6.89 GB per rank. SGLang `g794ae0` charges it to the
  static budget before the KV pool, and the BW1000 recipe's 0.89 fails
  with a reported minimum of 0.937. The archived candidate launcher
  sets 0.96. The candidate was stopped during model loading when the
  implementation direction changed. Native startup diagnostics are in
  `monokernel_reports/deepseek_v41_dspark_g794ae0_20261211_164247/`.
- The native retry with 0.96, TP8/EP8/DP8, DeepEP and DSpark block
  size 5 serves eager text at context 1024. All target and draft ranks
  loaded. `/v1/chat/completions` returned the expected answer with a
  natural stop (14→8 tokens). `/generate` returned 48 output IDs from
  19 input tokens, with 15 verify steps and 36 of 75 draft tokens
  accepted. The service exited and all eight GPUs returned to idle.
  Raw responses and the launch script are in
  `monokernel_reports/deepseek_v41_native_dspark_retry_20261211_171337/`.
- **FlyDSL source reference for this container.** The Hygon `g637d67`
  DTK 2610 wheel is available as CP312 and was downloaded and unpacked
  for inspection. The DTK 2604 CP310 wheel from the same commit was
  installed in an isolated overlay. It recognizes gfx936 and uses HCU
  clang. Of 102 `flydsl/` Python and typing files, 101 are byte-identical
  and one MLIR typing stub differs between the two wheels. The CP310
  build passes BF16 MMA and SiLU in eager and Graph on this container.
  A `16x16x16` INT8 MFMA atom probe fails legalization at
  `fly.mma_atom_call_ssa`. Inline `v_dot4_i32_i8` matches the integer
  reference bitwise in eager and Graph. The source audit is in
  `flydsl-source-audit.json` in the same report directory.
- **Incremental FlyDSL probe.** Installed AITER `g834de8` has no
  `aiter.ops.flydsl`. The matching DTK AITER `gd8c2d5` wheel has HCU
  `buffer_ops` and compatibility helpers. Adding the upstream Python
  `dpp_utils`, `kernels_common` and `tensor_shim` from `499e64fa` in a
  process-local overlay lets the existing K1/K2 modules import. The
  upstream SGLang Mono spec overlay is for import and CPU checks only.
  The config gate accepts both the upstream and DTK import locations.
  All 10 spec and token-parallel checks pass with that overlay. The
  common gfx936 grid now takes the device's 80 CUs and gfx950 still
  uses 256 CTAs by default. In an isolated copy the first K1 failures
  are placement of 256-grid stages and the attention TP1 assertion.
  After local probe changes, tracing reaches the existing WQKV MFMA.
  The DTK wheel needs API compatibility for numeric casts, min/max,
  wait counters and pointer operations. Compiling the existing
  `mfma_scaled` alone for gfx936 reaches DTK clang and fails to link
  `llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4`. The original K1/K2
  and their dispatch in this checkout remain at the gfx950
  implementation. Import, tracing and instruction probes are in the
  same report directory as the wheel audit.
- **DeepSeek benchmark and profiling entry points (2026-12-11).** Run
  `python3 bench_deepseek_v41.py --input-len 512 --output-len 64` for
  the native TP8/EP8/DP8 DSpark baseline. It can launch the known
  g794ae0 recipe or attach with `--url`. It records exact input hashes,
  streamed token arrivals, output IDs, and speculative verify and accept
  counts in `results.json`, with timing aggregates in `summary.csv`.
  g794ae0 reports legacy `--dp-size 8` as `attn_dp_size=8` and one
  service replica. TTFT and TPOT use client arrivals, so tokens emitted
  in the same DSpark chunk share an arrival timestamp.
- `python3 -m tools.profile_deepseek_v41_serving serving` launches the
  same recipe under hipprof, warms up with collection disabled, and
  exports the traced request's HIP API and kernels to `serving.pftrace`.
  `python3 -m tools.profile_deepseek_v41_serving kernels` profiles the
  existing standalone single-row TP8 K1 and K2 kernels with checkpoint
  weights. Use `--graph` for graph replay and `--component k1` or
  `--component k2` for one kernel. The kernel exporter uses the Python
  `perfetto` package (`pip install '.[profile]'`). Both extensions
  have a profiling specialization that records HW_ID and wall-clock
  marks per CTA. Compute and grid-wait slices share the device clock.
  The trace and the raw rows are `kernel-stages.pftrace` and
  `device-timestamps.json`. Two K1 and two K2 launches on real layer-0
  rank-0 weights have 80 CU tracks, 760 compute slices and 1,120 wait
  slices in both eager and Graph. Instrumented outputs match the
  uninstrumented outputs bitwise. Perfetto Trace Processor v59.1
  reports zero import errors for both files. Artifacts are in
  `profiles/deepseek_v41_kernels_{eager,graph}_20261211_175506/`.
- The native benchmark smoke uses batch 1, 32→16 fixed random IDs,
  one warmup and two timed requests with hipprof collection disabled.
  Mean TTFT is 4.400 s and mean TPOT is 160.61 ms. Each request returns
  16 output IDs with zero prefix hits and accepts 3/60 draft tokens
  in 12 verify steps. Raw samples are in
  `bench_results/deepseek_v41_native_validation_20261211_175042/`.
  The serving profile reuses the same input IDs and exports 56,431
  GPU kernel slices and 1,959 copy slices over a 7.288 s device window.
  Perfetto Trace Processor reports zero import errors. The server
  exits and all eight cards return to idle. The binary trace and
  import results are in `profiles/deepseek_v41_serving_validation_20261211_175042/`.
- **First K1 serving validation (2026-12-11).**
  `python3 -m tools.verify_deepseek_v41_serving` uses one loaded eager
  TP8/EP8/DP8 DSpark server and switches its opt-in target K1 hook
  between requests. Eight routed requests exercise the whole model on
  DP ranks 0–7. The longest prompt has 896 tokens. The tool checks
  same-input K1 QKV projections and Q latent against SGLang, compares
  generated IDs and output logprobs, and checks the chat endpoint's
  natural stop. The timed cases are BS1 128→32 and 512→64 on DP rank 0,
  with two warmups and three repeats per shape and per mode.
- The first serving shadow ran all 40 K1 layers on all eight ranks.
  Worst QKV and Q-latent NRMSE were 0.0002774 and 0.0003798. The
  worst `wq_b` output NRMSE was 0.007635, above the 0.005 acceptance
  bound, so the run exited before substituting K1. A half-integer
  fixture showed the vendor LightOp path rounds ties to even in both
  its standalone and fused RMSNorm quantizers. K1 serving now selects
  that rounding mode. The standalone TP8 SGLang reference mode
  passes ten bitwise eager/Graph real-weight cases. The failed shadow
  and native timings are in
  `monokernel_reports/deepseek_v41_e2e_20261211_182326/`.
- A separate DP8 K1 check uses 576 rows over layers 0/2/20/39,
  each with all 64 query heads and the native LightOp and W8A8
  reference. Worst per-row Q NRMSE falls from 0.007682 to 0.001558
  with nearest-even. The targeted half-tie fixture and row-level
  results are under the retry report directory.
- The nearest-even retry passes all 320 rank/layer shadow checks. Worst QKV,
  Q-latent and Q NRMSE are 0.0002093, 0.0002865 and 0.0008383.
  Both arms answer the chat probe with the same text and natural
  stop. Strict generation parity fails. The native repeat differs
  on one of eight requests with 115/128 prefix-matching tokens.
  The candidate differs from the first native run on four requests
  with 90/128 prefix-matching tokens. Maximum output logprob delta
  over the matching prefix is 0.47350 for candidate versus native
  and 0.09727 for native versus its repeat.
- Matched eager BS1 timing on DP rank 0 gives native→candidate
  8.945→10.230 tok/s at 128→32 and 10.734→10.663 at 512→64.
  TTFT is 481.00→490.54 ms and 782.30→797.23 ms. TPOT is
  111.91→97.78 ms and 94.31→94.03 ms. The timed candidate requests
  record 2,040 and 3,920 K1 launches. Output IDs are equal for
  zero of three paired 128→32 repeats and one of three 512→64
  repeats. Every 128→32 native repeat takes 18 DSpark verify
  steps and every candidate repeat takes 16. These are diagnostic
  timings while strict generation parity is open. The service
  exits and all eight cards return to idle. Artifacts are in
  `monokernel_reports/deepseek_v41_e2e_retry_20261211_185102/`.
- A subsequent LightOp epilogue check matches all 1,720,320 QKV
  values and 31,457,280 fixed-input Q values when it multiplies the
  two FP32 scales before the integer dot. Applying the input scale
  first instead differs on six QKV and 140 Q values. The serving
  K1 now selects LightOp's order as well as its half-tie policy.
  This brings worst per-row Q NRMSE down to 0.00007850 in the
  576-row fused K1 check. The epilogue and fused checks are in
  `k1-native-epilogue.log` and `k1-lightop-numerics-matrix.json`
  in the same report directory.
- The scale-order retry passes 320 rank/layer shadow checks with
  bitwise QKV, worst Q-latent NRMSE 0.0001791 and worst Q NRMSE
  0.0007193. Candidate and native match all output IDs on seven
  of eight requests. The 128-token prompt on DP rank 4 first
  diverges at output token 4. The native repeat diverges on the
  512-token prompt on DP rank 6 at output token 13. Maximum
  matching-prefix output logprob delta is 0.26993 for candidate
  versus native and 0.09987 for the native repeat. Both chat
  responses match and stop naturally. Replaying the first eight
  nonzero-error fixtures confirms exact QKV. The candidate has
  three differing normalized Q-latent values and seven differing
  Q values. Replaying native RMSNorm, quantization and the W8A8
  projection on the saved raw QKV reproduces all eight outputs
  bitwise. Strict generation parity remains open.
- The scale-order retry's paired BS1 timings give native→candidate
  8.959→7.452 tok/s at 128→32 and 10.537→10.962 at 512→64.
  TTFT is 489.72→504.21 ms and 814.30→803.15 ms. TPOT is
  111.63→134.19 ms and 97.62→91.56 ms. Timed candidate
  requests execute 2,760 and 3,840 K1 launches. None of the
  three timed output pairs match in either case. Every 128→32
  native repeat takes 18 verify steps with 14 accepted draft
  tokens, and every candidate repeat takes 22 with nine accepted.
  These are diagnostic measurements. The eight GPUs return to
  idle. Results, captured fixtures and the Graph profile regression
  are in `monokernel_reports/deepseek_v41_e2e_scale_20261211_192355/`.
- **gfx936 six-row K1 MMAC and LightOp parity (2026-12-11).** The
  DSpark K1 uses a native INT8 `16x16x32` MMAC tile for `wqkv_a`
  and `wq_b`, keeping the original channel weights and FP32 scale
  order. Each weight tile serves all six rows. The existing dot
  path handles other row counts and operands with only four-byte
  alignment.
  Serving selects LightOp's eight-contiguous-elements-per-lane
  RMSNorm, wave reduction order and FP32 INT8 scale division.
  Eight serving fixtures from the scale-order retry match native
  bitwise in eager and Graph. Reproduce with
  `python3 -m tools.verify_deepseek_v41_gfx936 --component k1 --graph
  --serving-fixtures monokernel_reports/deepseek_v41_e2e_scale_20261211_192355`.
  On the real TP8/EP8/DP8 + DSpark service, all 320 rank/layer
  shadow checks report zero error on QKV, Q latent and Q. Both
  native waves and the candidate match all 128 generated IDs on
  eight ranks. The native and candidate chat responses match and
  stop naturally. The 103 targeted CPU tests pass.
- Interleaving graphs on three saved six-row inputs gives prior K1
  medians of 1474–1479 us and MMAC K1 medians of 183.3–183.6 us.
  The native projection chain takes 58.7 us on the same inputs.
  In the four-pair interleaved BS1 serving run, 128→32 decode is
  8.76→9.22 tok/s and TPOT is 114.18→108.54 ms. All four pairs
  match output IDs, 18 verifies and 14 accepted drafts. The 512→64
  run has 28–33 verifies on native and 17–35 on the candidate, with
  no pair sharing both output IDs and verify counts. Keep those
  samples as diagnostic timings. The one-row checkpoint regression
  passes 160 K1 and 10 K2 eager/Graph cases. The six-row fixture
  profile `k1-six-row-graph.pftrace` records two Graph K1 launches
  across 80 CU tracks, with 228 compute spans and bitwise output
  agreement with the uninstrumented kernel. The service exits and
  all eight GPUs return to idle. Reports are in
  `monokernel_reports/deepseek_v41_k1_optimized_20261211_195347/`.
- **gfx936 six-row K1 wave scheduling (2026-12-11).** Two waves split
  each `wqkv_a` tile's K dimension and fold their INT32 accumulators
  through LDS before the original FP32 scale and BF16 store. All 80
  CUs receive a tile. Each `wq_b` wave reuses its activation fragment
  across four output tiles. The final groups are distributed in wave
  order across blocks. The 80-block cooperative launch, checkpoint
  layouts, output shapes and LightOp arithmetic carry over.
- On eight six-row serving fixtures after the service exits, previous
  and tuned Graph medians are 182.87–183.57 and 108.54–108.82 us,
  respectively. QKV goes from 28 to 80 CUs above 4 us, with median
  time through release of 62.56→32.64 us. `wq_b` arrival measures
  116.00→68.08 us. All eight
  fixtures match native bitwise, including eager and Graph. Another
  18 layout cases exercise different row/head counts, internal and
  external INT8 operands, four-byte alignment and both norm modes.
  All 160 one-row TP8 K1 cases and 103 targeted CPU tests pass.
- `python3 -m tools.profile_deepseek_v41_serving kernels --graph
  --serving-fixture monokernel_reports/deepseek_v41_e2e_scale_20261211_192355/k1-shadow-rank0.pt`
  captures six-row K1 from a saved fixture. Perfetto imports the two
  tuned launches with 80 CU tracks and 332 compute spans, with zero
  import errors. A separate experimental grid larger than 80 blocks
  stalled and was stopped. HCU interfaces temporarily failed and
  the concurrent server exited during weight loading. Device
  enumeration and allocations recovered, and all eight boards
  released the failed server's allocations. Only the 80-block
  launches are used in the retry. Evidence is in
  `monokernel_reports/deepseek_v41_k1_schedule_20261211_202530/`.
- The TP8/EP8/DP8 + DSpark retry passes all 320 rank/layer same-input
  checks with zero error. Chat responses match and stop naturally.
  The initial eight-rank wave matches native on seven requests, with
  rank 6's 512→16 request first diverging at output token 4. Isolated
  and concurrent repeats produce two rank-6 sequences each on native,
  previous K1 and tuned K1, with a sequence common to all three modes.
  The initial strict output check records the mismatch.
- The same loaded server interleaves the previous and tuned K1 in
  six BS1 128→32 pairs. Every pair matches output IDs, 18 verifies
  and 14 accepted draft tokens. Decode moves from 9.135 to 9.288
  tok/s, with TPOT 109.49→107.67 ms and TTFT 497.44→489.62 ms.
  The three separate native/tuned pairs measure 8.725→9.208 tok/s
  with identical outputs and verify counts. At 512→64, all six
  previous/tuned pairs have different verify workloads. Treat those
  timings as diagnostic. The service exits and all eight cards
  release their allocations.
- **Live DeepSeek profile (2026-12-11).** Use
  `python3 -m tools.profile_deepseek_v41_serving serving --cu-stages --cu-steps 2`
  to capture real eager TP8/EP8/DP8 DSpark requests. The default is one
  512→16 request per DP rank. `--hipprof --trace-processor <path>`
  adds the native GPU operations to the same timeline and preserves the
  raw HIP API trace. Capture starts after warmup and records the first
  two verify rounds with work on all selected ranks. The Perfetto file
  uses the Qwen process groups `rank N (device stages)` and
  `rank N (per-CU occupancy)` directly at the top level. For DP8 there
  are sixteen groups. Each device group directly contains CPU target and
  draft dispatch, verify rounds, K1 launches, whole-grid stages and
  native HIP stream tracks. Each CU group directly contains 80 physical
  CU tracks with compute and grid waits. HTTP and token arrival records
  are in `requests.json`. Worker clock brackets align device timestamps
  to the host monotonic clock. `runtime/rank-*.pt` preserves raw marks
  and anchors, and `grid-stages.csv` holds stage and wait measurements.
- The live capture at `profiles/deepseek_v41_tp8_dpark_serving_20261211_233059/`
  warms up twice, then serves eight pinned 512→24 requests. All
  192 output IDs arrive. Verify rounds 1–2 contain 40 instrumented
  six-row K1 launches on every rank. Perfetto imports 640 CU tracks,
  106,240 compute spans, 153,600 grid-wait spans and 223,608 native
  GPU kernel slices with zero import errors. The native GPU timeline
  is aligned with 640 matched K1 GPU launch midpoints and a maximum
  alignment residual of 28.82 us. The server exits and all eight
  cards return to idle. Eight K1 serving fixtures remain bitwise equal
  in eager and Graph, and the 103 targeted CPU tests pass.

- **gfx936 K1 and EP-local K2 fusion (2026-12-12).** Follow the gfx950
  attention front/back boundary on the existing W4A8 TP8/EP8/DP8
  DSpark recipe. K1 adds query RoPE and the V4 SWA KV cache writer to
  the six-row MMAC projection and Q latent norm launch. It consumes
  the native MHC input and keeps compressor/indexer calls on the
  native path. The first live shadow finds three SWA byte differences
  across 2,720 launches, all with exact QKV, Q latent and Q. The real
  part of the KV rotation now uses the packed gfx936 FMA emitted by
  DTK's native writer. All 131,072 stress rows and 16 real-weight
  six-row cases match native byte for byte. The real-weight cases
  include 64/256-token pages and Graph replay.
- Reuse the archived HIPC layout and masked EP work list for K2's
  expert segment. One 80-block HIP launch computes INT8 MMAC gate/up,
  BF16 SwiGLU, dynamic INT8 quantization and down. Grouping two
  gate/up and four down tiles per wave reuses the activation fragment.
  On layers 0/2/20/39 and ranks 0/7, all 24 active-row component cases
  match HIPC + LightOp, including Graph replay and eager per-CU
  instrumentation. Another 12 cases cover 17–32 rows per expert and
  replay the profiled kernel in Graph. The first eight-rank service
  shadow checks 84,960 active expert rows with zero NRMSE. With the same
  K1 in both modes, four matched 128→32 pairs measure 8.97→9.45 tok/s
  (111.44→105.80 ms TPOT), with identical IDs, 18 verifies and 14 accepted drafts per
  pair. One of two 512→64 pairs matches IDs and verify work.
- `python3 -m tools.verify_deepseek_v41_serving --k2` tests both fused
  segments. The existing serving profile command accepts `--k2` with
  `--cu-stages` and adds expert stages to the same per-rank device and
  CU groups. K2 starts after DeepEP dispatch and ends before combine.
  The installed DTK DeepEP exposes separate host launches for both
  boundaries. Attention back, MHC and EP communication still account
  for additional launches. The reference gfx950 K2 uses an in-kernel
  attention back and TP reduction with a different MoE layout. A full
  two-launch target layer on gfx936 needs those remaining boundaries
  integrated. Evidence and the verification retry are in
  `monokernel_reports/deepseek_v41_gfx936_k1_k2_20261212_010315/`.
- The final TP8/EP8/DP8 DSpark shadow covers all 40 layers on every
  rank. All 3,000 K1 SWA writes match in bytes and all 87,840 active K2
  expert rows match in BF16 bits. Native and candidate return the
  same 128 greedy output IDs across eight ranks and the same chat
  response with a natural stop. In three matched 128→32 runs with
  18 verifies and 14 accepted drafts per request, decode goes from
  8.93 to 9.27 tok/s and TPOT from 111.99 to 107.83 ms. The 512→64
  timing runs differ in both output IDs and verify counts. The 118
  applicable CPU checks pass. The four legacy Qwen scheduler tests
  require the absent `sgl_amd_mono_0518` package.
- The same eight pinned 512→24 profile requests return all 192 output
  IDs and capture two verify rounds on every rank. Between successive K1
  starts within a round, each of the 624 rank/layer windows has four
  fewer HIP kernels than the previous profile. The median goes from 25
  to 21. Native FlashMLA decode, output projections, MHC, shared
  experts and DeepEP dispatch/combine are visible in the remaining
  launches. The merged `retry/deepseek_v41_serving_per_cu.pftrace`
  imports 640 K1 launches, 640 K2 expert launches, 640 CU tracks and
  216,068 native HIP slices with zero Perfetto errors. It uses the same
  sixteen top-level groups as the previous profile. All eight GPUs
  return to idle after shutdown.
- **gfx936 attention output and shared/routed expert fusion (2026-12-12).**
  The local attention backend produces BF16 rows for 64 heads. The
  `project` variant uses native inverse RoPE and BF16 WO_A, then folds
  LightOp's WO_B per-token INT8 quantization and channelwise projection
  into one cooperative launch. The `back` variant also folds inverse
  RoPE and the grouped 8×1024×4096 BF16 WO_A into that launch. Its
  four-tile MMAC schedule reuses activation fragments and keeps each
  one-tile MMAC dot's K order. On 12 component cases (layers
  0/2/20/39, 1/2/6 rows, real weights), `project` and inverse RoPE
  match bitwise. The complete `back` output has worst NRMSE 0.000623
  due to BF16 WO_A rounding differences against the SGLang batched
  GEMM. Instrumented Graph replay matches eager for both segments.
  For the layer-20 six-row fixture, interleaved Graph timing measures
  392→267 us for one to four WO_A tiles per wave. The native chain,
  including its per-replay input reset copy, measures 108 us.
- The shared expert uses the same W8A8 MMAC and clamped SwiGLU stages
  in a standalone launch or alongside the routed experts inside one
  K2 launch. All 12 shared component cases match LightOp bitwise,
  with or without upstream INT8 activations. Joint kernel replay on
  layers 0/2/20/39 and EP ranks 0/7 matches both independent expert
  outputs, including empty routed masks and Graph. The serving
  verifier and profiler accept `--output-projection {project,back}` and
  `--shared-expert {standalone,joint}`. Profiling these stages uses
  `--cu-stages` with the sixteen rank groups and the native DeepEP handoff.
- The first concurrent development run was interrupted during a
  baseline repeat by SIGKILL followed by temporary loss of HCU
  enumeration. The first baseline wave completed, and both dense
  switches were native at the time. The devices recovered and all
  eight returned to 2 MiB before the serial TP8 retry. Evidence is in
  `monokernel_reports/deepseek_v41_gfx936_dense_20261212_021547/`.
- The serial eight-rank shadow covers all 40 layers per rank. WO_B
  quantization and projection match bitwise in 2,720 launches. The
  initial full output variant's maximum NRMSE is 0.000862 and its
  greedy outputs diverge from the first baseline on four requests.
  Joint shared expert shadow differs at 17 BF16 values with worst
  NRMSE 0.0000852. Standalone shared shadow differs at 16 values with
  the same worst NRMSE. Joint `project` serving matches all 128
  baseline greedy IDs. Four matched 128→32 pairs with the same
  verify workload take 9.05→9.60 tok/s (110.58→104.15 ms TPOT) against
  the earlier K1 + routed K2. The 512→64 pairs have differing IDs or
  speculative work. The joint project profile captures 192 output
  IDs and removes four HIP launches in every one of 624 K1-to-K1
  intervals, changing the median from 21 to 17. See `joint/` in the
  same report directory.
- DTK's native grouped WO_A binary uses four wave partials per tile.
  Each wave handles its 32-element part of each K128 block in two
  MMACs. The epilogue sums `(wave0 + wave1) + (wave2 + wave3)`.
  Reusing those K groups and fold gives exact intermediate WO_A on
  all eight 2/6-row cases and exact projected output on all 12
  1/2/6-row cases, including profiled Graph replay. Single-row serving
  keeps native WO_A and uses the fused WO_B path because DTK may
  choose a different single-row reduction. The `native-fold/` retry
  tests the corrected full output variant with joint experts.
- The standalone mHC experiment calls DTK's existing Triton partials,
  norm and Sinkhorn stages in one launch. A four-wave last-consumer
  implementation matches all eight 1/6-row cases in eager and Graph.
  Its six-row Graph time is 76 us versus 18 us for the original pair,
  so the serving path retains DTK's two mHC launches per boundary.
- The corrected full output chain matches the native output in all
  2,800 same-input shadow launches across eight ranks. Its 128 greedy
  IDs match the baseline repeat. Rank 7 differs at token 6 between the
  two baseline waves and the candidate matches the second sequence.
  Against the `project` + joint experts in the same loaded service,
  all four 128→32 pairs match output IDs, verify work and accepted
  drafts. Decode rises from 9.64 to 10.37 tok/s. The two 512→64 pairs
  have differing speculative work or output IDs. Raw responses,
  counters and paired runs are in `native-fold/` under the same
  report directory.
- The corrected output path removes two more HIP launches in each
  of the 624 profiled intervals, changing the median from 17 to 15.
  Every sampled layer has the fully fused output specialization and
  the joint expert specialization. The extended 24-case component
  run covers every row count from one through six, with zero output
  bit mismatches including profiled Graph replay. The repeated
  shared component check finds one differing BF16 value at worst
  NRMSE 0.000063.
- Perfetto imports the final `native-fold/deepseek_v41_serving_per_cu.pftrace`
  with 16 named groups, 640 CU tracks, 640 launches each for K1, the
  attention output and the joint experts, and zero import errors.
  The profile served eight 512→24 requests and returned all 192 IDs.
  The 118 applicable CPU checks pass. All eight GPUs return to idle.
- The parallel-consumer mHC experiment also matches all eight 1/6-row
  component cases including Graph. Its six-row timing is 19.72–19.87 us
  against 18.10–18.21 us for the original pair. Requesting Triton's
  cooperative launcher yields exact eager results on the same cases,
  and the installed DTK launcher produces an empty Graph. The serving
  mHC path still uses the original launch pair. See `mhc-parallel.json`
  and `mhc-cooperative-eager.json` in the report directory.

- **Full gfx936 K2 development path (2026-12-14).** On the
  TP8/EP8/DP8 text DSpark recipe, K2 is one cooperative HIP launch.
  It reads the sparse SWA and compressed pages, runs inverse RoPE and
  the existing WO_A/WO_B stages, applies attention mHC and FFN norm,
  and runs the HIPC routed and W8A8 shared expert stages. A same-node
  HIP IPC mailbox publishes a token's INT8 payload after routing and
  returns each expert's BF16 value before the weighted combine. The
  FFN mHC post follows the model's existing pending-state contract.
  The attention TP group has width one. Compression, indexer and
  Engram remain on their existing paths outside K2.
- Enable the experimental path with `--full-k2` in
  `bench_deepseek_v41.py`, `tools.verify_deepseek_v41_serving` and
  `tools/profile_deepseek_v41_serving.py serving --cu-stages`.
  The eight-GPU component command is `PYTHONPATH=. python3
  test/kernels/deepseek_v41/check_gfx936_k2.py`. It covers uneven
  widths 0–6, padding, peer expert traffic and two Graph replays per
  case. After a concurrent run reported HCU hardware exceptions during
  the DSpark draft weight load, all eight cards recovered and the
  isolated rerun passed 56 eager cases and 112 bitwise Graph replays
  with both router paths. Real-weight mHC samples on layers 0/2/20/39
  match the native FFN input within 0.0000393 NRMSE. Twelve real-weight HIPC expert
  regression cases remain bitwise exact with Graph. The standalone
  sparse attention comparison is within 0.00242 NRMSE of DTK
  FlashMLA on the synthetic one/six-row V4 cache.
  Evidence is under `monokernel_reports/deepseek_v41_gfx936_full_k2_20261214/`.
- DTK's draft class aliases the target's precompile method. The
  target hook now checks for the target backbone before creating the
  K2 workspace. The fixed TP8/EP8/DP8 DSpark service starts and both
  native and full-K2 modes complete eight 128→8 requests. Full K2
  matches all greedy IDs on one of the eight requests. The 128→32
  diagnostic pairs average 9.01→10.39 tok/s with verification work
  changing from 18 verifies and 14 accepted drafts to 22 verifies and
  nine accepted drafts. These timings do not establish a matched gain.
- The eight 512→16 profile requests complete. In 624 K1-to-K1
  intervals on eight ranks, every interval contains one fused K2.
  The HIP launch median is 4, with 432 intervals at 4 and range
  4–21. Perfetto imports 640 K1 and 640 fused K2 slices, 640 CU tracks,
  and 16 top-level groups with zero errors. The validated trace and
  raw counts are in `serving-retry-draft/` in the same report
  directory. The shadow path compares live rows and replays native MoE
  on K2's own FFN input to isolate the remaining numerical difference.
- Starting in shadow mode reproduced a rank disagreement on the
  server's one-token health prefill. The active rank took native
  prefill while idle peers with no global forward mode entered K2's
  EP mailbox. The full-K2 hook now uses the shared DP prefill and
  speculative coordination flags before admitting any rank. The
  target/draft and short-prefill admission regressions pass with the
  60 targeted CPU checks. The serial retry completed a single-rank
  1→8 request and an eight-rank 128→8 shadow wave.
- The first same-input shadow reported maximum MoE NRMSE 0.20548
  and shared-expert NRMSE 0.00006925. The FFN operand exposed for
  shadow comparison was only eight-byte aligned, causing DTK to
  select its fallback router. The scratch now aligns that operand
  to 16 bytes, and the shadow records native versus K2 expert IDs
  and weights. A direct DeepEP probe found no change in INT8 payload
  or scale when given the unaligned source. An eight-rank full-K2
  probe used checkpoint experts and native LightOp routing,
  DeepEP dispatch/combine and HIPC compute. On 96 cases from layers
  0 and 20, the selected expert IDs all matched and 20 of 1,556,480
  BF16 outputs differed. Maximum NRMSE was 0.00011032. The
  misalignment's contribution to live generation still needs the
  serving rerun.
- Full K2 now uses 64-key FlashMLA tiles, staging two halves of
  the head dimension in LDS and preserving the native exp2, FMA
  and BF16 probability conversion order. On the synthetic 512-key
  cache, one/six-row NRMSE against DTK FlashMLA drops from
  0.002394/0.002356 to 0.0000175/0.0000557. Isolated kernel means
  change from 101/409 us to 234/642 us. The dimension-split
  schedule uses the same arithmetic as an earlier key-split
  prototype that measured 249/688 us. The eight-GPU peer and
  profile-instrumented Graph checks pass after both changes.
  Component logs are in `attention-rounding/` and
  `real-k2-native-ep.log` under the same report directory.
- The aligned 64-key live retry has zero shadow route ID
  mismatches, maximum route-weight NRMSE 0.000000276 and
  same-input MoE NRMSE 0.002106. The full MoE comparison with
  independently computed attention and FFN inputs still reaches
  0.12944 NRMSE. MLA, attention output and FFN input reach
  0.000323, 0.005552 and 0.002681, respectively. The native
  repeat and the shadow agree on all 64 greedy tokens. Full K2
  agrees on one of eight requests in both the 128→8 and the
  mixed-shape 16-token waves. Both chat probes answer with the
  same text and a natural stop. All four 128→32 timing pairs
  change output IDs and DSpark work (18→16 verifies and 14→16
  accepted drafts), so the raw throughput is diagnostic.
  The report is in `serving-aligned-tile64/`. Its custom harness
  reached profile arming without the runtime subdirectory. The
  capture entry point now creates that directory and the CPU
  regression covers a fresh output directory.
- Retaining the upper half of KV in LDS from QK to PV avoids an
  extra cache load. It matches all 72 cases bitwise for 64/256-token
  pages, 1/2/6 rows and lengths 0–512. On the same 512-key fixture,
  isolated one/six-row means change from 236/643 us to 190/511 us.
  Top-6 selects across one wave, with lower IDs winning equal scores.
  Only the lane that writes each rank's IDs issues the dispatch
  system fence. The isolated six-row Graph route and grid barrier
  median goes from 216.6 to 10.3 us, with exact IDs and weights in
  64 cases including hash routes, ties and masked rows. The final
  HIP kernel passes 56 eight-rank eager cases and 112 Graph replays,
  and repeats the 96 real-expert cases with zero route ID differences
  and the same 20 BF16 differences. All 81 targeted CPU tests pass.
  Results are in `wave-topk-real-k2.log`, `wave-topk-peer/` and
  `attention-rounding/tile64-reuse-exact.log` in the same report
  directory.
- The eight-card `serving-wave-topk/` rerun completes text
  TP8/EP8/DP8 + DSpark with the wave router and LDS reuse. The
  128→8 candidate IDs agree with the previous candidate on all
  eight ranks. Mixed-length candidate IDs agree on six of eight
  ranks across the two servers, and native mixed-length IDs agree on
  seven. Within the rerun, strict candidate/native IDs agree on one
  of eight requests in each wave. Both chat probes return the same
  answer with a natural stop. The 128→32 pairs average 9.15 and
  16.25 tok/s with different outputs, 18 versus 16 verifies and
  14 versus 16 accepted drafts, so these are diagnostic timings.
- The rerun's eight pinned 512→16 requests emit all 128 tokens.
  The merged `deepseek_v41_serving_per_cu.pftrace` imports 16 groups,
  640 CU tracks, 640 K1 and 640 full K2 launches, and 94,224 HIP
  kernel spans with zero Perfetto errors. Each of the 624 within-round
  K1 intervals has one full K2. The median HIP count is four, with
  432 windows at four. Median profiling time in Top-k routing
  falls from 286.88 to 13.60 us versus the first full-K2 profile.
  HIP reports one 15.3 ms K1 interval on rank 0 with a matching
  start and a delayed end. The merger retains the raw interval
  alongside the device marks, after checking the interval contains
  the device work and shares one aligned edge. The other matches
  are within 25 us. The 83 targeted CPU tests pass and all devices
  return to idle after shutdown.
- **K2 router, dispatch and sparse cache scheduling (2026-12-14).**
  The router shares each weight load across active rows while
  preserving the FP32 per-lane FMA and 32-lane reduction order.
  The routed and shared experts read a single INT8 activation payload
  from the home mailbox. EP receive ballots the choices per source
  rank, retains rank/token/top-k order, and copies packed vectors by
  wave. The work still fits the existing 80-CU launch. A single-GPU
  router Graph probe matches scores bitwise for FP32 and BF16 weights
  at widths 1–6. Its six-row BF16 median is 271.82→27.93 us.
  The initial eight-rank replay matches all 112 original outputs and
  route IDs using real layer-0/20 expert weights. At six rows, the
  complete K2 Graph medians are 2171.46→1988.46 and
  2543.25→2370.08 us. EP receive takes 77.60→22.80 and
  73.04→20.64 us. The reference includes native masked HIPC and
  DeepEP on each input. The 16-lane Sinkhorn trial differs by up to
  three FP32 ULP on the layer-0 fixture, so the scalar Sinkhorn stays.
- Sparse MLA decodes four adjacent cache elements per load. The
  original scalar path covers unaligned pages. The SWA, FP8 extra
  and FP4 extra fixtures match the previous kernel bitwise, including
  invalid slots, masked rows and unaligned strides. The six-row
  SWA-only 512-key Graph median is 481.50→270.28 us. The six-row
  128 SWA + 384 extra cases measure 484.33→272.92 us for FP8
  and 485.97→273.41 us for FP4. After all changes, the two real-weight
  six-row complete-K2 Graph medians are 2174.38→1973.73 us and
  2547.50→2357.37 us. All 112 eight-rank cases keep their original
  BF16 outputs and route IDs. Component results are under
  `monokernel_reports/deepseek_v41_gfx936_k2_schedule_20261214/`.
- In the same TP8/EP8/DP8 + DSpark service, all six BS1 128→32
  pairs match output IDs, 16 verifies and 16 of 80 accepted drafts.
  Decode increases from 15.86 to 17.40 tok/s and mean TPOT falls
  from 63.05 to 57.48 ms. All 64 IDs in the eight 128→8 requests
  match the previous K2. One of eight requests matches native
  SGLang. The optional attention fixture capture encounters an
  index dtype mismatch after the A/B run, so this rerun has no
  new serving trace. The A/B evidence is in `serving-retry/` and
  all eight GPUs return to idle.

## Qwen4-35B-A3B gfx936 compatibility assessment (2026-12-10)

- The BF16 snapshot is
  `/public/home/panyq/yiny/modelscope/models/Qwen--Qwen4-35B-A3B/snapshots/master/`.
  All 33 Safetensors shard headers agree with the weight index and file sizes.
  The tensor payload totals 105.84 GiB, including 38.15 GiB of PLE n-gram weights.
  After normalizing layer numbers, the non-vision tensor names match the local
  BF16 Flash-Next snapshot, including MTP. Qwen4 has 40 layers (30 GDN / 10 QSA),
  hidden/HC low-rank 2048/256, Q/KV heads 16/2, GDN key/value heads 16/32, and
  256 routed experts top-8 with width 512. The four HC streams, layer-1 PLE
  (zero-based), and QSA indexer geometry (4 heads of 128, compress by 4, budget
  2048 tokens) carry over. The text geometry matches `qwen4_35b_a3b/HF_CONFIG`.
- On installed SGLang `0.5.18+dtk2604` with Transformers 5.12.1,
  `get_config` rejects `qwen4_moe` before post-load overrides are applied.
  A temporary config normalized to `qwen4_exp` / `Qwen4ExpForConditionalGeneration`
  with the matching nested types parses through the installed SGLang and yields
  a PLE short-conv state of `(8192, 9)`. The checkpoint's `tokenizer-compat/`
  loads offline and formats a text chat prompt. Use the same input IDs for
  native/Mono checks because the reference tokenizer can encode control tokens
  differently. Upstream SGLang [Qwen4 support](https://github.com/sgl-project/sglang/pull/55182)
  uses the Qwen4-Exp backbone as well.
- For a TP8 port, preserve the Flash-Next peer synchronization, QSA cache
  protocol and graph integration. GDN needs two value heads per key head and
  four local value heads, and QSA needs two local query heads and a replicated
  KV head. The current HC decode tile assumes `Hidden % (80 * 16) == 0`.
  The router assumes 512 experts and the QSA decode schedule assumes three
  local query heads. Those schedules, the PLE and LM-head tensor strides,
  and the 48-layer runner and counters need shape-specific changes. The existing
  `qwen4_35b_a3b` implementation serves EAGLE target verify on gfx950 TP1.
- **Upstream SGLang backport review (2026-12-10).** The Qwen4 day-0 PR #55182
  at `6fe95caa` uses a config alias and pre-parse normalization that retain
  `source_model_type=qwen4_moe`. Both extracted entry points parse the original
  local snapshot with the installed Qwen4-Exp config classes. A dry patch check
  against DTK 0.5.18 fails in `qwen4_exp` config and model files and the GDN
  dispatcher. The upstream HF loader also lives under `srt/hf_transformers/`
  where the installed layout uses `srt/utils/hf_transformers/`.
  In the official forward, Qwen4 K/V are fake-quantized to FP4 before writing a
  non-FP4 cache. The pure PyTorch fallback ran on CPU with BF16 input and
  output, including zero blocks. The fused HIP branch is gated on gfx95.
  Preserve the Qwen4-only round-trip when matching the official BF16 recipe.
  [Day-0 code](https://github.com/sgl-project/sglang/tree/6fe95caa06e9ac6879f975757de41020af47f6d9)
- The official MI355X BF16 MTP recipe uses the ROCm 10 MI35x image, AITER
  unified attention and EAGLE 3/1/4, including AITER GDN verify. That verify
  wrapper calls AITER's FlyDSL GDN, while the installed DTK stack lacks FlyDSL
  and does not expose an `aiter` GDN verify choice. For a gfx936 native baseline,
  reuse the DTK Triton target path and validate EAGLE with the local draft and
  verify backends. AMD's QSA split-K (#55190), HIP HC (#55191), and M-RoPE
  (#55192) are follow-up candidates for independent tests. GDN GEMM tuning
  (#55193) and AITER's tuned FMoE table (#9198) target gfx950.
  [AMD Day-0 tracking](https://github.com/sgl-project/sglang/issues/55240)
- **Native bring-up (2026-12-10).** `bash launch_qwen4_native.sh` launches the
  repo-local `sgl_amd_mono_0518.qwen4_native` module on the existing DTK Python
  environment. It registers the `qwen4_moe` alias in the launcher and spawned
  workers, retains the source type on DTK's config reload, and applies the
  official FP4 round-trip to Qwen4 K/V just after projection and RoPE. It uses
  the checkpoint's `tokenizer-compat/` for text. No package installation is
  required. The original Flash-Next config still loads without the Qwen4 source
  marker.
- All eight gfx936 ranks loaded the real BF16 text model (13.77 GB reported
  per rank) at TP8 with Triton attention/MoE, BF16 KV, 4096 context and KV
  tokens, eager, and MTP off. The chat API completed 36→38 tokens with a
  natural stop. The generation API completed 2312→8 tokens, past the QSA
  index budget, with no prefix hits. Two unit tests passed, 65,536 CPU BF16
  values matched the pinned official FP4 reference bitwise, and 34,816
  values matched bitwise across CPU and gfx936. Hashes of the original
  checkpoint config and four installed SGLang sources agreed before and
  after. The initial cold Triton cache on the shared filesystem produced
  SIGBUS during HCU target discovery. The successful retry prewarmed
  `triton.runtime.driver.active.get_current_target()` in a local temporary
  cache before the TP8 launch. The server exited and all eight cards returned
  to idle. Logs and responses are in
  `monokernel_reports/qwen4_native_20261210_114521/`. Graph and MTP serving
  remain unverified.
- **Matched native TP4/TP8 quick benchmark (2026-12-10).** The Qwen4 launcher
  now defaults to TP4 on cards 0–3. Both runs use batch 1, Triton attention/MoE,
  BF16 weights and KV, 4096 context and KV slots, 1024-token prefill chunks,
  eager and MTP off. They use the same repository-code token IDs, two
  warmups, and three timed requests per shape with `ignore_eos`. In TP4/TP8
  order, 512→64 averages 0.860/0.843 s TTFT, 198.52/203.41 ms TPOT, and
  5.04/4.92 decode tok/s. 2304→64 averages 2.857/3.017 s, 198.97/205.32 ms,
  and 5.03/4.87 tok/s. All timed requests return 64 tokens with zero prefix
  hits and individual SSE arrival timestamps. Both TP sizes emit differing
  token IDs between some repeats. The TP4 weight load reports 26.61 GB per
  rank. Both services exit and all eight cards return to idle. Raw timings,
  input hashes and server configuration are in
  `bench_results/qwen4_native_tp4_eager_20261210_120242/` and
  `bench_results/qwen4_native_eager_20261210_115451/`.
- **gfx936 Monokernel HC bring-up (2026-12-10).** `bash launch_qwen4_mono.sh`
  enables the Qwen4 HC mix path at BF16 TP4, batch-1 text decode, eager and
  MTP off. The separate HIP build uses the Flash-Next normalization and
  split-K MMAC implementation at hidden 2048 / low-rank 256. A grid-stride
  assignment maps the 128 mix-up tiles over the 80 CUs. The serving path
  replaces 81 mixes per decode step (attention and MLP mixes in all 40
  layers plus the tail). Prefill, HC injection, attention, PLE, MoE and
  collectives run through SGLang. The compatibility hooks are process-local.
- All four TP ranks compare all 81 mixes against SGLang at startup and again
  on the first serving decode step using the actual mix inputs. The worst
  startup and serving NRMSE are 0.000404 and 0.000247. The standalone Qwen4 and
  Flash-Next checks each pass 88 real-weight cases, including 44 bitwise
  eager/replay comparisons. All five Flash-Next HIP libraries build and 107
  targeted CPU tests pass.
- Against the archived, matching TP4 native run, 512→64 mean TPOT is
  198.52→193.52 ms and decode is 5.04→5.17 tok/s. 2304→64 measures
  198.97→187.10 ms and 5.03→5.34 tok/s. Each workload has the same input IDs,
  two warmups and three timed requests. Each shape reports 15,309 completed
  HC kernels on rank 0 over 189 timed decode steps. Both baselines start
  with idle cards and the candidate releases all four GPUs after shutdown.
  Evidence is in `monokernel_reports/qwen4_hc_tp4_20261210/` and
  `bench_results/qwen4_hc_tp4_20261210_122247/`.
- **TP4 GDN, PLE and QSA validation (2026-12-10).** Qwen4 uses four
  local GDN key heads and eight value heads, four QSA query heads with
  one replicated KV head, and 16 PLE hash heads of width 128. The GDN
  component passes 80 real-weight eager and Graph replay cases with
  worst output/conv/SSM NRMSE of 0.002780/0.000028/0.000249. All four
  serving ranks pass the 30-layer GDN shadow against SGLang. The PLE
  service compares its output and short-convolution cache exactly on
  rank 0 and completes a 2312-token prompt across the four ranks. The
  QSA component passes 80 real-weight cases through 4096 tokens and
  matches the BF16 K/V values produced by the checkpoint's FP4 round-trip
  in every case. Worst QSA output NRMSE is 0.003674. The existing
  Flash-Next GDN suite passes 132 TP8 decode/verify cases, and all five
  Flash-Next HIP units build. Artifacts are under
  `monokernel_reports/qwen4_gdn_tp4_20261210/`,
  `monokernel_reports/qwen4_gdn_serving_20261210_123926/` and
  `monokernel_reports/qwen4_ple_serving_20261210_124439/`.
- **Full BF16 TP4 batch-1 Monokernel decode (2026-12-10).** The opt-in
  launcher uses 83 cooperative HIP launches per token step. These cover
  embedding and HC expansion, 30 GDN and 10 QSA layers, PLE, the 40
  post-attention blocks (including top-8 MoE and both TP reductions), and
  the final HC mix, BF16 LM head and vocabulary gather. Prefill and
  sampling use SGLang. The TP4 peer path uses BF16 round-to-nearest after
  FP32 accumulation. Reusing the TP8 truncation made layer 0 post output
  fail the serving shadow at 0.00787 NRMSE. The TP4 change reduces the
  worst rank-0 post output NRMSE across all 40 layers to 0.000633.
  All four ranks passed GDN, QSA, PLE, post-attention and decode IO
  first-step shadow. Rank-0 logits NRMSE is 0.0000503 with equal argmax.
  The final GDN/QSA builds pass 80 real-weight checks each. Flash-Next
  passes the existing 132-case GDN and 192-case QSA suites. CPU checks
  report 102 passed and 5 skipped. Installed SGLang and checkpoint hashes
  match the original source audit.
- The full candidate and archived TP4 native comparison use BF16,
  batch 1, 4096 context and KV slots, 1024-token prefill chunks, eager,
  MTP off and seed 42. The input IDs and hashes match. Each shape has
  two warmups and three timed 64-token requests. Mean decode throughput
  is 55.14 versus 5.04 tok/s at 512→64 (10.95×), and 51.38 versus
  5.03 tok/s at 2304→64 (10.22×). TPOT falls from 198.52 to 18.14 ms
  and from 198.97 to 19.46 ms, respectively. Rank 0 reports 31,374
  completed HIP launches over 378 timed decode steps with zero guard
  failures. All six requests have 64 distinct SSE arrivals and zero
  prefix cache hits. The 512-token workload diverges from the native
  sequence on the second output token, the same token choice seen in
  the earlier HC-only run. At 2304, a candidate repeat exactly matches
  two native repeats across all 64 output IDs. The short benchmark
  establishes serving and performance on these inputs. Graph/MTP
  serving and broader token-level agreement remain open. The service
  exited and all eight cards returned to idle. Raw timings, validation,
  output IDs, and configuration comparison are in
  `bench_results/qwen4_mono_tp4_eager_20261210_130254/`.

- **TP4 per-CU serving trace (2026-12-10).** BF16 batch-1 eager decode,
  MTP off, 512→64 with the same real code input IDs. After two warmup
  requests, the trace records the first two decode steps of the 64-token
  request. All four ranks passed serving shadow. Each sampled step has
  83 Mono launches on every rank and every launch occupies 80 distinct
  CUs. No capture records were dropped. Perfetto imports all 320 CU
  tracks with 814,720 compute, 716,160 grid wait and 52,800 idle gap
  spans without import errors. Cross-rank alignment uses 166 peer-wait
  releases with a max per-CU residual of 1.85 us. The trace, raw rank
  records, validation counts, and loaded HIP library hashes are under
  `profiles/qwen4_tp4_per_cu_20261210_142058/`. All GPUs returned to idle.
- **Qwen4 QSA stage 412 CU audit (2026-12-10).** The original stage
  arrival timestamp came from thread 0 before the block barrier and
  counted the other wave's computation on nine CUs as wait. A profiling
  build stamps QSA stage 412 after the existing block barrier. In all 80
  corrected windows, 36 of 80 CUs spend over 4 us on stage 412, compared
  with the 27 shown by the original trace. Four local QSA heads times
  nine 64-token splits produce 36 tasks at the captured lengths. Across
  windows, median first start to last arrival is 40.32 us, first start
  to last release is 43.68 us, and median CU wait is 40.00 us. The two
  runs return identical 64 output IDs and all four ranks pass shadow.
  The profiling build, window comparison, and wait-free trace are in
  `profiles/qwen4_tp4_qsa412_block_arrival_20261210_144420/`.
- **Qwen4 QSA short-context value tiling (2026-12-10).** At sequence
  lengths through 1024, the one-row TP4 path uses four 64-column tiles per
  value vector. It keeps 64-token splits, the BF16 probability rounding,
  and ordered FP32 accumulation. Stage 412 stamps arrival after the
  block barrier. Matched 512→64 captures on cards 1/3/4/6 show 36→80 CUs
  over 4 us in all 80 windows. Median CU wait is 40.00→7.68 us, and the
  whole-grid median is 40.32→32.00 us to arrival and 43.84→36.00 us
  through release. The median whole QSA launch is 220.80→215.04 us.
  Stages 409/410/411/413 through release are 13.60/8.48/35.36/14.08 us
  versus 13.60/8.96/38.24/14.88 us. The candidate keeps 119 VGPRs and
  zero private bytes in the QSA decode kernel.
  In the matched eager TP4 batch-1 bench with two warmups and six timed
  trials per shape, 512→64 TPOT is 18.31→18.62 ms and decode is
  54.61→53.73 tok/s. The 2304→64 control is 19.70→20.06 ms and
  50.76→49.87 tok/s. Per-trial TPOT ranges overlap for both shapes.
  The first baseline on cards 0–3 saw external activity and is excluded
  from the comparison. Sampled compute on the matched cards is zero
  between requests, and all cards return to idle.
  All four ranks pass serving shadow in both starts. All 512→64 timed
  output IDs agree. At 2304→64, the two runs each produce four distinct
  sequences over six trials and share two exact cross-run trial pairs.
  The real-weight A/B passes 384 eager/Graph cases and 4,608 bitwise
  tensor comparisons across both KV layouts and the tiling boundary.
  Worst output NRMSE versus native is 0.003712. The 121 targeted CPU
  tests pass. Flash-Next QSA HIP libraries match by SHA256. Artifacts and
  the validated wait-free trace are in
  `profiles/qwen4_tp4_qsa_balance_20261210_145519/`.
- **Qwen4 TP4 post CU distribution audit (2026-12-10).** In the same
  short-context trace, QSA post stage 40 has five CUs above 4 us in all
  80 windows. Four blocks run the 16 router GEMV waves at about 29 us
  per block. One block computes the shared gate at 16.16 us median.
  Four residual-gate blocks each run for 3.20 us median. Whole-grid
  stage 40 takes 29.92 us to arrival and 33.76 us through release, with a
  31.36 us median across per-window median CU waits. GDN post stage 49
  assigns 2048 reduction columns to eight 256-thread blocks. All 240
  windows have eight CUs above 4 us. Its arrival/release medians are
  13.76/17.60 us and its median CU wait is 15.04 us. QSA post stage 49
  and both layer types' attention reduce stage 13 show the same eight
  active blocks and median timings. The counts match the block mapping
  in the shared Qwen4 post kernel.
- **Qwen4 Post router tiles (2026-12-10).** Batch-1 TP4 assigns the 16
  router GEMV tiles to 16 CUs before the shared and residual gate blocks.
  Each tile keeps its FP32 accumulation and BF16 store. Stage 40 stamps
  CTA arrival after its existing block barrier. The matched 512→64
  QSA trace increases CUs over 4 us from 5 to 17 and cuts the median
  stage 40 release time from 33.76 to 20.48 us. QSA/GDN median complete
  post launches measure 248.56→237.60 and 248.24→237.36 us. The adjacent
  QSA stages 33/41/42 change by at most 0.32 us through release.
  The matched TP4 BF16 eager bench measures 53.73→56.29 tok/s at 512→64
  (18.62→17.77 ms TPOT) and 49.87→51.88 tok/s at 2304→64
  (20.06→19.27 ms TPOT). Each arm used cards 1/3/4/6, two warmups and
  six repeats, with zero sampled compute between timed requests. The
  512→64 output IDs match in every request. Both runs exhibit output
  variation across 2304→64 trials with four exact cross-run pairs.
  The TP4 real-weight A/B passes 384 eager and graph cases and 6,144
  bitwise tensor comparisons on layers 0/3/32/39. All four ranks pass
  serving shadow. CPU tests pass 132 checks. Flash-Next's TP8 post HIP
  library matches by SHA256. Evidence is in
  `profiles/qwen4_tp4_post_balance_20261210_151825/router/`.
- **Qwen4 Post MoE reduction (2026-12-10).** The TP4 MoE read phase
  assigns 16 columns and four peer ranks to each wave, distributing
  128 wave tasks over the 80 CUs. It retains the epoch checks, FP32
  rank-order sum and BF16 conversion. Stage 49 stamps arrival after
  the block barrier. Relative to the router build, active CUs over
  4 us go 8→80 in all 240 GDN and 80 QSA windows. Both layer types
  measure 13.76→8.16 us to arrival and 17.76→12.16 us through release.
  Median CU wait is 15.04→4.64 us. Stages 49–50 together measure
  27.36→21.44 us for GDN and 28.16→21.44 us for QSA. Median complete
  GDN/QSA post launches measure 237.36→232.00 and 237.60→232.56 us.
  Both layer types measure 17.76 us through stage 13 in both captures.
  The matched TP4 BF16 eager bench measures 56.29→55.60 tok/s at
  512→64 (17.77→17.99 ms TPOT, overlapping trial ranges) and
  51.88→52.60 tok/s at 2304→64 (19.27→19.01 ms TPOT). No target card
  showed compute activity between timed requests. The 512→64 IDs
  match in all trials. The two 2304→64 arms each have six distinct
  outputs with three exact cross-run pairs. The real-weight A/B
  passes 384 eager and Graph cases and 6,144 bitwise comparisons.
  All four ranks pass serving shadow and all GPUs return to idle.
  The 132 targeted CPU checks pass, and all three Flash-Next TP8
  post library hashes match. Evidence and the wait-free per-CU trace
  are in `profiles/qwen4_tp4_post_balance_20261210_151825/reduce/`.
  The final GDN stage-40 audit finds 17 CUs above 4 us in 238 of 240
  windows and 18 or 20 in the other two. Median release is 20.32 us.
  `qwen4_gdn_router.perfetto.json.gz` in the same directory isolates
  those windows and labels the router, shared-gate and residual-gate
  assignments by block.
- **Qwen4 trace and Flash-Next build isolation (2026-12-10).** The final
  TP4 gfx936 trace shows 80 CUs above 4 us in every one of 320 stage-49
  MoE reduction windows. Stage 13 attention reduction shows eight in
  every window. `qwen4_moe_reduce.perfetto.json.gz` in the same directory
  contains only stage 49 with all 320 CU tracks and no wait/gap spans.
  A fresh default Flash-Next gfx936 build before these Qwen4 optimizations
  (`63b52f4`) and a build from the working tree produce byte-identical
  `flash_next.so`, `gdn.so`, `qsa.so`, `ple.so`, and `io.so` with the same
  compiler and flags. Shared source edits invalidate the build cache.
  The five checked hashes and binary paths are recorded in
  `monokernel_reports/flash_next_qwen4_isolation_20261210_154106/binary-comparison.json`.
- **Qwen4 two-step capture command.** From the repository root, use
  `HIP_VISIBLE_DEVICES=0,1,2,3 python3 tools/profile_qwen4_serving.py --cu-stages --cu-steps 2`.
  The tool runs two four-token warmup requests and requests three output
  tokens from a 512-token prompt to capture exactly two eager TP4 decode
  steps. `--output-dir` selects a new output directory. The optional
  Qwen4 runtime hook captures device timestamps only during the requested
  steps. The output contains `qwen4_tp4_per_cu_compute.perfetto.json.gz`
  without wait/gap spans and `runtime/rank-*.pt` for the four ranks.
  The real-weight CLI run in `profiles/qwen4_cu2_cli_20261210_160029/`
  recorded steps 7 and 8 with 83 launches per rank per step. Perfetto
  imported all 320 CU tracks and 760,960 compute spans without errors.
- **Qwen4 Post overlaps the shared expert during the router stage (2026-12-10).**
  All 64 shared gate/up projection partials run in stage 40. They use 63
  blocks, including four residual-gate blocks, and keep the original
  quarter-K dots and scratch slots. The 16 router blocks and the shared
  gate block retain their own assignments. Stage 42 computes the routed
  slots. At 512→64, all 240 GDN and 80 QSA windows use 80 CUs above 4 us,
  up from 17 in the median window. Median stage-40 release is
  20.32→20.32 us for GDN and 20.32→20.48 us for QSA. Stages 40–42
  together measure 57.60→57.76 and 57.60→57.84 us. The median post
  launch measures 232.00→232.16 and 232.56→231.92 us, respectively.
  The matched same-card 512→64 decode bench measures 55.60→56.27
  tok/s and 2304→64 measures 52.60→51.75 tok/s, each with six repeats.
  All 512→64 output IDs match, and both arms have repeat-to-repeat
  output variation at 2304→64. Real TP4 weights on layers 0/3/32/39
  pass 384 eager/Graph cases with 6,144 bitwise tensor comparisons.
  All four serving ranks pass shadow, 110 CPU tests pass, and the
  Flash-Next TP8 post library is byte-identical. Artifacts are under
  `profiles/qwen4_tp4_shared_router_20261210_162034/`.
- **Qwen4 TP4 attention reduction and residual injection (2026-12-10).**
  Four groups of lanes read from the four peer ranks, sum in the original
  FP32 rank order, and retain the BF16 rounding before the residual add.
  The 128 reduction waves cover all 80 CUs and write the four residual
  branches in stage 13. The attention injection gates run before the
  publish barrier. The MoE publisher checks the consumed flags before
  reusing the mailbox, removing the separate attention peer wait and
  injection barriers (stages 14, 20 and 21).
  The two-step 512→64 serving trace changes 8→80 CUs above 4 us in all
  240 GDN and 80 QSA windows. Perfetto imports 709,760 compute spans
  across 320 tracks with zero wait/gap spans and zero import errors.
  Interleaved real-weight TP4 Post launches measure 42.48→16.16 us from
  attention publish release through injection release, and 204.56→178.96
  us for the whole Post kernel. MoE epoch advance stays at 8.48 us in
  the same replay. The 384 eager/Graph cases on layers
  0/3/32/39 pass 6,144 bitwise tensor comparisons, 110 CPU tests pass,
  and the Flash-Next TP8 post library is byte-identical. The 64 serving
  output IDs match. The first serving run experienced GPU contention.
  The same-card retry passed serving shadow but timed out waiting for
  an idle interval. Matched end-to-end throughput remains unmeasured.
  Artifacts are in `profiles/qwen4_tp4_attn_handoff_20261210_164705/`.
- **Qwen4 TP4 GDN recurrent CU coverage (2026-12-10).** Batch-1 decode
  splits each of the eight value heads into ten CU tiles of 12 or 13
  independent state rows. The previous four-way split assigned state
  updates to 32 CUs. The 32-lane reduction, FP32 state updates and BF16
  stores keep the original arithmetic. For an invalid slot each tile
  zeros its own output range. The two-step real 512→64 serving trace
  has 80 CUs above 4 us in all 240 stage-315 windows. Perfetto imports
  19,200 recurrent compute spans across all 320 CU tracks, with zero
  wait/gap spans and zero import errors. The 384 real-weight
  eager/Graph cases pass 3,456 bitwise comparisons across four checkpoint
  layers and all four TP shards, including int32/int64 and invalid slots.
  Across 256 interleaved launch pairs with GPU contention, the median
  paired difference is −1.92 us for stage 315 and −1.44 us for full GDN.
  All four serving ranks pass shadow, 140 CPU tests pass, and the TP8
  Flash-Next GDN library is byte-identical. The paired four-card serving
  captures return identical 64 output IDs. Stage 315 through release is
  35.84→43.12 us, with stages 310/311/312 also increasing under contention.
  Six-repeat 512→64 and 2304→64 throughput is 32.60→34.77 and
  30.35→30.24 tok/s. Every trial has nonzero external GPU activity in
  its occupancy samples, so these timings do not establish a clean
  serving performance delta. Artifacts are under
  `profiles/qwen4_tp4_gdn_recurrent_20261210_170219/`.
- **Qwen4 TP4 GDN output K2 tiles (2026-12-10).** The 128 output tiles
  each retain two 512-element FP32 dot chains and their original sum
  before the BF16 store. Adjacent waves on the same CU compute the two
  halves. All 80 CUs receive a tile, with 48 CUs processing a second
  tile. The halves combine through LDS in stage 318 (`output K2 + fold`),
  and kernel completion orders the output stores. Local folding removes
  the two output-stage grid barriers. All 256 clean interleaved component
  pairs have 64→80 CUs above 4 us. K2 through the final output store
  measures 18.40→11.20 us at the median and full GDN 110.56→101.44 us.
  The deployed Qwen4 binary passes 3,456 bitwise checks in 384 real-weight
  eager/Graph cases spanning four layers and all four TP weight shards.
  The two-step real 512→64 capture has 80 CUs above 4 us in every one of
  240 output windows. Perfetto imports 19,200 output spans across 320 CU
  tracks, with zero wait/gap spans and zero import errors. The relevant
  CPU suite passes 140 tests. The final Flash-Next TP8 GDN library has
  the same SHA256 as the baseline (`85b4b4835865...`).
  Both serving captures return the same 64 output IDs and pass shadow.
  The captured baseline has 64 CUs above 4 us in all 240 output windows
  and 19.68 us through fold. External activity was present at the start
  of the candidate capture, which measures 47.04 us through fold while
  neighboring GDN stages also take longer. Matched six-repeat TP4
  512→64 throughput is 57.34→56.37 tok/s, with quiet trial boundaries
  and overlapping TPOT ranges of 17.05–17.80 and 17.30–17.96 ms.
  The candidate's 2304→64 run encountered contention in four of six
  trials. The raw results are retained with the trial occupancy samples.
  Artifacts are under `profiles/qwen4_tp4_gdn_output_20261210_171516/`.
- **Qwen4 TP4 QSA score work distribution (2026-12-10).** At stage 411,
  each CU takes a token position for all four query heads. Its four waves
  reuse the same key through the cache and keep their scaled queries in
  registers across the token loop. Dot products visit only the selected
  prefix, with contiguous `-inf` stores for the score tail. Arrival is
  recorded after the block barrier so every wave's work is counted.
  The score arithmetic, FP32 reduction and output order are preserved.
  With both arms marking block arrival at the same point, interleaved
  515-token replay measures 38.72→17.04 us for stage 411, 3.84→1.76 us
  for the per-window P90–P10 spread across CUs, and 204.40→176.96 us
  for full QSA. At 2306 tokens, stage 411 measures 82.56→42.40 us and
  full QSA 343.20→294.88 us. Both arms use all 80 CUs above 4 us in
  these windows. The corrected A/B is in `block-arrival-ab.json`.
  Real-weight A/B passes 768 eager/Graph cases and 9,984 bitwise tensor
  comparisons including the full attention scores. The cases cover both
  KV layouts, layers 3 and 39, all four TP weight shards, and lengths
  through 8192 including the multi-chunk index path. Worst reference
  output NRMSE is 0.003967. The 140 CPU tests pass and the Flash-Next TP8
  QSA libraries match by SHA256 (`2295d4439afd...`).
  Matched two-step 512→64 serving captures have 80 stage-411 windows per
  arm, with work above 4 us on all 80 CUs. Stage 411 measures
  38.08→17.44 us through release, P90–P10 compute spread 3.68→1.76 us,
  median CU wait 8.00→5.12 us and full QSA 215.52→189.28 us. Stages
  410/412/413 measure 8.96/35.84/15.04→8.48/33.28/14.24 us. Both
  captures pass four-rank shadow and match all 64 output IDs. Selected
  cards are quiet at the capture boundaries. The six-repeat full-model
  benchmarks saw intermittent external GPU activity in both arms and
  do not establish a clean throughput delta. Perfetto imports all 6,400
  stage-411 spans across 320 CU tracks with zero wait/gap spans or import
  errors.
  Artifacts are under `profiles/qwen4_tp4_qsa_scores_20261210_173059/`.
- **Qwen4 TP4 router window balance (2026-12-10).** In the preceding
  two-step trace, the full-K shared scalar gate is last to arrive in
  every stage-40 window. Its median QSA compute span is 16.64 us, versus
  12.16 us for the 16 router blocks and 4.80 us for single-part shared
  expert blocks. Stage 40 now stages weight/input pairs in LDS for the
  scalar gate and for four logits per router CU. The 64 router CUs keep
  the original full-K MMAC chain. The 64 shared expert quarter-K parts
  use 22 waves on shared-only CUs, 38 spare router waves and four
  residual-gate CUs. The gate and shared parts keep their prior sums.
  Three initial mappings and three follow-up mappings were screened with
  real checkpoint weights. The final TP4 A/B passes 384 eager/Graph
  cases and 6,144 bitwise comparisons on layers 0/3/32/39, all four ranks.
  Across 256 paired launches, median stage 40 is 20.48→13.76 us, the
  per-window CU P90–P10 spread is 7.36→3.52 us and median CU wait is
  14.88→3.52 us. All 80 CUs exceed 4 us in every window. The 140 CPU
  tests pass and the Flash-Next TP8 Post library is byte-identical.
  In the real two-step trace, QSA stage 40 measures 20.48→14.24 us,
  compute P90–P10 spread 7.51→3.52 us and median CU wait 14.72→4.00 us.
  GDN stage 40 measures 20.40→14.08 us with spread 7.36→3.52 us. All
  80 QSA and 240 GDN windows retain work above 4 us on all 80 CUs.
  Both serving arms pass shadow and match the 64 capture output IDs.
  The whole QSA Post trace grows 201.28→210.80 us. The MoE epoch and
  peer-wait stage medians grow 11.20→19.92 and 10.56→15.52 us while
  stages 41 and 42 measure 15.04→14.72 and 21.20→20.96 us.
  The matched six-repeat 512→64 and 2304→64 eager serving benchmarks
  measure 59.47→60.16 and 55.91→55.74 tok/s with overlapping TPOT
  ranges. All selected cards report zero compute at trial boundaries.
  Perfetto imports all 6,400 QSA stage-40 spans with zero wait/gap
  spans and zero import errors.
  Artifacts are under `profiles/qwen4_tp4_router_balance_20261210_174630/`.
- **Qwen4 TP4 QKV and index projection balance (2026-12-10).** The old
  stage-419 mapping assigns four tiles to the first 20 CUs and two to
  the other 60. Their median compute spans in the preceding serving
  trace are 30.32 and 16.80 us. The 3,200 output rows now divide evenly
  over 80 CUs. Each of two wave pairs per CU owns 20 rows, with 16-row
  and 4-row accumulators sharing the same input loads. Each accumulator
  retains the two original K chains and their FP32 sum before the BF16
  store. Stage arrival is marked after all block writes. CU assignments
  keep QKV and index weights in separate blocks.
  In the 514-token component replay, stage 419 measures 35.36→26.72 us
  and the CU P90–P10 spread falls 13.60→0.48 us. The 10+10 candidate
  measures 27.20 us with 1.60 us spread. The selected library passes
  768 real-weight eager/Graph cases and 11,520 bitwise comparisons,
  including QKV and index projections, across two KV layouts, all four
  TP shards and lengths through 8192. The 140 CPU tests pass and the
  Flash-Next TP8 QSA library is byte-identical.
  On the same cards and prompts as the preceding build, the two-step
  serving trace has 80 QSA windows. Stage 419 is 36.16→27.20 us and
  CU compute P90–P10 is 13.76→0.48 us. Both former CU groups now measure
  21.76 us at the median, and median CU wait drops 18.56→4.80 us.
  Projection through Norm/RoPE measures 47.36→37.92 us and full QSA
  189.28→174.08 us. The 64 capture output IDs match, and the four ranks
  pass serving shadow. Six-repeat 512→64 and 2304→64 decode throughput
  is 60.16→59.95 and 55.74→56.04 tok/s. The TPOT ranges overlap, and
  selected cards report zero compute at trial boundaries in both runs.
  Perfetto imports all 6,400 projection spans with zero wait/gap spans
  and zero import errors.
  Artifacts are under `profiles/qwen4_tp4_qsa_projection_20261210_180328/`.
- **Qwen4 TP4 MoE epoch and local combine (2026-12-10).** In the
  preceding serving trace, the independent QSA MoE epoch barrier
  measures 19.36 us through release with a 10.05 us CU P90–P10 spread.
  Block 0 now checks the previous attention epoch and advances the
  mailbox epoch while the other CUs combine their local MoE columns.
  All 80 CUs own 25 or 26 columns. Stage 46 joins both operations
  before staging any new mailbox values, replacing the separate
  combine barrier. It records arrival after all waves finish. The
  GPU reuse guard, epoch-tagged values and FP32/BF16 arithmetic retain
  their prior ordering.
  The first candidate also merged combine and publish, but its earlier
  stages slowed and full QSA Post grew 205.84→219.20 us in serving.
  The selected variant keeps the original publish and reduction loops.
  Its interleaved four-card component replay measures 46.40→42.24 us
  from expert-down start through publish release and 199.04→197.12 us
  for the whole Post kernel. In 384 real-weight eager/Graph cases,
  6,144 tensors match bitwise with staggered rank submission. Each
  launch advances exactly two peer epochs and leaves zero barrier
  arrivals. The 140 CPU tests pass and the Flash-Next TP8 Post library
  is byte-identical. In the matched same-card serving trace, QSA stage
  46 measures 19.36→18.40 us with the local combine included. The CU
  P90–P10 spread measures 10.05→7.52 us and all 80 CUs exceed 4 us in
  every one of the 80 QSA and 240 GDN windows. QSA expert down through
  publish falls 52.16→44.24 us and full QSA Post 205.84→197.92 us.
  QSA stage 49 through 50 stays within 0.08 us. Both captures pass shadow
  and match all 64 output IDs. Six-repeat 512→64 and 2304→64 serving
  measures 59.95→60.38 and 56.04→56.43 tok/s with overlapping TPOT
  ranges. The selected cards report zero compute at trial boundaries.
  Perfetto imports 25,600 combined epoch spans, including 6,400 QSA
  spans. It reports zero standalone epoch spans, wait/gap spans or
  import errors.
  Artifacts are under
  `profiles/qwen4_tp4_moe_epoch_20261210_220101/`.
- **Qwen4 TP4 parallel top-8 selection (2026-12-10).** The previous
  GDN stage 41 runs on one CU in all 240 serving windows. Router tiles
  now publish packed BF16 score and expert-ID keys alongside their
  logits. Each wave ranks one of the 256 experts by counting larger
  keys using ballots. The wave-major mapping uses all 80 CUs. Stage 41
  publishes the eight IDs in rank order. Gate/up only needs the IDs,
  so one wave computes the weights while stage 42 projects the chosen
  experts. The weight sum preserves rank order, and extreme maxima
  retain the original exponentiation path.
  Interleaved real-weight TP4 replay measures stage 41 at 13.60→6.56 us,
  stages 40–42 at 46.24→39.52 us and Post at 195.36→190.72 us. The
  deployed library passes 384 eager/Graph cases and 6,144 bitwise
  comparisons. An additional 6,791 synthetic BF16 rows pass all 54,328
  ID and 54,328 weight bit comparisons, covering every BF16 bit pattern,
  ties, signed zeros, nonfinite scores and fewer than eight valid logits.
  The 140 CPU tests pass and the Flash-Next TP8 Post library is
  byte-identical. The matched two-step serving trace measures GDN
  stage 41 at 14.72→7.04 us, median CU wait at 12.48→4.00 us and stages
  40–42 at 48.48→41.44 us. Of 240 GDN windows, 239 have 80 CUs above
  2 us and one has 78. QSA stages 40–42 also fall 48.48→41.44 us.
  The whole marked GDN Post measures 197.60→197.92 us. Both captures
  match all 64 output IDs and pass serving shadow. Same-card six-repeat
  512→64 and 2304→64 throughput is 60.38→59.76 and 56.43→56.79 tok/s
  with overlapping TPOT ranges and quiet trial-boundary GPU samples.
  Perfetto imports all 19,200 GDN top-8 spans without wait/gap spans
  or import errors.
  Artifacts are under
  `profiles/qwen4_tp4_top8_20261210_222723/`.
- **Qwen4 TP4 routed expert gate/up CU balance (2026-12-10).**
  Stage 42 assigns 512 quarter-K tiles to 80 CUs. The previous
  block-major passes give 48 CUs eight tiles and 32 CUs four. Each CU
  now gets six or seven consecutive tiles. Its four waves start on
  different K quarters. Partial addresses and FP32 accumulation order
  are preserved. The stage arrival marker follows the block barrier.
  The initial wave-major variant put a CU's waves on the same K
  quarter and grew GDN stage 42 from 21.60 to 40.32 us in serving.
  In real-weight TP4 replay with identical arrival markers, the
  selected variant reduces CU P90–P10 from 7.52 to 1.76 us, stage 42
  from 20.96 to 20.00 us, and the whole Post from 193.92 to 188.24 us.
  The exact deployed build passes 384 eager/Graph cases and 6,528
  bitwise tensor comparisons, including the FP32 gate/up partials.
  The 140 CPU tests pass and the Flash-Next TP8 Post library matches
  byte for byte. In matched serving, all 240 GDN and 80 QSA windows
  have 80 CUs above 4 us. Both layer types reduce median CU P90–P10
  from 7.52 to 1.76 us and stage 42 through release from 21.60 to
  20.00 us. Median CU barrier wait moves from 4.64 to 5.12 us.
  Whole marked Post falls 197.92→193.76 us in GDN and 198.56→194.80 us
  in QSA. Both captures pass serving shadow and match 64 output IDs.
  Same-card six-repeat 512→64 throughput is 59.76→59.57 tok/s with
  overlapping TPOT ranges, and 2304→64 is 56.79→57.73 tok/s. The longer
  prompt produces multiple output sequences within each build's repeats.
  Trial-boundary compute samples are quiet, and all cards return to idle.
  Perfetto imports 19,200 GDN and 6,400 QSA gate/up spans across four
  ranks with zero wait/gap spans and zero import errors.
  Screening artifacts are under
  `profiles/qwen4_tp4_routed_gate_up_20261210_224426/`.
  Serving, trace, and correctness artifacts are under
  `profiles/qwen4_tp4_routed_gate_up_20261210_225106/`.
- **Qwen4 TP4 direct MoE combine and publish (2026-12-10).** In the
  latest preceding serving trace, GDN stage 46 spans 22.72 us through
  release with a 10.70 us CU P90–P10. Block 0, which guards the peer
  epoch, has a median compute span of 8.00 us, while the other CUs have
  a 10.80 us median. Four alternatives that changed local expert loads
  retain the tail in matched component replay.
  The selected build advances the MoE epoch after expert down on block
  0 and joins both operations at stage 44. Each CU then combines its
  local columns in the existing FP32 order and writes the BF16 values
  directly to both its diagnostic buffer and the existing epoch-tagged
  mailbox. The new stage 47 finishes the system-scope publication.
  Peer reads in rank order, consumed acknowledgements and epoch timeout
  conditions retain their behavior. The profiler labels stage 44 with
  the epoch guard and stage 47 with the combined publication.
  Four-card screening measures 43.84→37.28 us from expert-down start
  through publish and 188.00→183.60 us for the entire Post. The selected
  fused window has 0.46 us CU P90–P10 including publication.
  The deployed build passes 384 real-weight eager/Graph cases, 6,528
  bitwise tensor comparisons, and the exactly-two-epochs audit with
  staggered rank submissions. The 140 CPU tests pass. The Flash-Next
  TP8 Post binary is byte-identical.
  In two-step serving, GDN stage 44 grows 18.24→27.60 us with the
  epoch guard included. Stages 46–47 together fall 30.72→11.68 us.
  Expert-down start through publish falls 48.24→38.72 us, through peer
  acknowledgement falls 73.12→65.44 us, and whole Post falls
  193.76→186.40 us. QSA expert-down through publish falls 48.32→38.32 us
  and whole Post 194.80→186.48 us. All 80 CUs do more than 4 us in the
  fused publish in all 240 GDN and 80 QSA windows. GDN CU P90–P10 falls
  from 10.70 us in the old combine/epoch stage and 1.66 us in the old
  paired window to 0.48 us in the fused publish. Native shadow passes
  and the 64 trace output IDs match. Matched six-repeat 512→64 and
  2304→64 throughput measures 59.57→60.18 and 57.73→58.22 tok/s, with
  overlapping TPOT ranges and quiet GPU compute samples at trial
  boundaries. The longer prompt varies within repeats in both builds.
  Perfetto imports 19,200 GDN and 6,400 QSA fused publish spans with
  zero standalone epoch spans, wait/gap spans or import errors.
  Screening, serving, and correctness artifacts are under
  `profiles/qwen4_tp4_epoch_balance_20261210_225758/`.
- **Qwen4 TP4 HC mix.down CU balance (2026-12-10).** Batch-1 branch
  pipelining assigned a second tile to all four waves on CUs 0–47,
  giving 48 CUs eight tiles and 32 CUs four. The selected Qwen4
  partition gives each CU six or seven consecutive tiles from the 512
  split-K tasks. Each CU belongs to one residual branch, and its waves
  acquire that branch's existing normalization epoch. The 256-column
  FP32 chains, partial addresses, ordered fold and BF16 stores are
  preserved. Timing records arrival after the local block barrier.
  In real-weight GDN replay against the preceding mapping with the
  same arrival marker, the deployed variant reduces CU P90–P10 from
  4.16 to 1.42 us, mix.down through release from 18.24 to 15.20 us and
  normalize through down release from 20.32 to 19.36 us. The entire
  GDN window measures 103.68→101.92 us. All four checkpoint shards pass
  384 eager/Graph GDN cases and 4,992 bitwise tensor comparisons for
  the deployed library. Standalone HC passes 384 eager/Graph cases with
  1,920 bitwise comparisons, including FP32 split-K partials at 1/2/4/8
  rows for both attention and MLP weight families.
  TP4 Post passes 384 staggered eager/Graph cases and 6,528 bitwise
  comparisons. All 140 CPU tests pass. Flash-Next TP8 GDN and Post
  libraries are byte-identical to the preceding builds.
  In two-step serving, GDN stage 301 has all 80 CUs above 4 us in
  198→240 of 240 windows. CU P90–P10 falls 3.50→3.04 us, stage 301
  through release falls 19.36→17.92 us and norm/down 21.44→20.00 us.
  Entire GDN measures 108.64→108.80 us. GDN Post stage 31 falls
  17.60→15.84 us, CU P90–P10 4.32→1.28 us and whole Post
  186.40→181.92 us. QSA Post stage 31 also falls 17.60→15.84 us,
  with whole Post at 186.48→182.24 us. The prepared-normalization QSA
  attention path measures 15.20→15.04 us at stage 402.
  Matched four-card 512→64 and 2304→64 throughput is 60.18→60.67 and
  58.22→58.29 tok/s with overlapping six-repeat TPOT ranges. All 64
  profile output IDs match and serving shadow passes. The longer
  prompt varies within repeats in both builds. All card occupancy
  samples at trial boundaries have zero compute. Perfetto imports
  19,200 stage-301 and 19,200 GDN stage-31 spans with zero wait/gap
  spans and zero import errors. Artifacts are under
  `profiles/qwen4_tp4_mix_down_20261210_231949/`.
- **Qwen4 TP4 HC mix.up CU balance (2026-12-10).** The Qwen4 batch-1
  mapping previously assigned 48 CUs 32 output columns each and 32
  CUs 16. The balanced partition assigns 25 or 26 consecutive columns
  per CU. Its four waves each project the same column band for one
  residual branch. A full tile and a masked second tile use the
  existing load pipeline, keep the original FP32 MMAC chain and fold
  the four branches in LDS in their original order. The profile marker
  follows the existing local barrier, so the span covers all waves.
  Four real-weight GDN candidates pass 192 eager/Graph cases each in
  screening. With the same marker position, the selected variant
  reduces the stage P90–P10 from 4.48 to 0.46 us, up projection from
  12.48 to 9.92 us, up through branch release from 17.76 to 15.04 us,
  and the whole HC mix from 36.64 to 33.52 us.
  The deployed build passes 384 real-weight eager/Graph cases each
  for GDN, standalone HC, and staggered four-rank Post, with 4,992,
  1,920, and 6,528 bitwise tensor comparisons respectively. The 140 CPU
  tests pass and the Flash-Next TP8 GDN and Post libraries are
  byte-identical.
  The two-step TP4 serving trace measures GDN stage 302 at 12.32→9.76
  us, CU P90–P10 at 4.46→0.32 us and whole GDN at 108.80→105.68 us.
  GDN Post stage 32 measures 13.28→10.08 us with CU P90–P10
  4.78→0.32 us. QSA stage 403 measures 12.96→10.56 us, and tail stage
  642 measures 14.72→10.08 us. The QSA Post phase measures 13.28→10.08
  us as well. Post peer reduce through acknowledgement grows by about
  4–5 us in this capture, while whole GDN/QSA Post falls
  181.92→181.60 and 182.24→181.76 us. Both captures pass serving
  shadow and match all 64 output IDs. Perfetto imports all 51,840
  mix.up CU spans without wait/gap spans or import errors.
  The first matched 512→64 benchmark measures 60.67→59.44 tok/s
  with disjoint six-repeat TPOT ranges. A fresh same-card candidate
  start with the same binaries, prompt and run settings measures
  60.25 tok/s with TPOT repeats overlapping the baseline. All 18 short
  trials have identical output IDs and exact decode execution counts.
  The 2304→64 case measures 58.29→58.97 tok/s with overlapping ranges
  and output variation within each build's repeats. Trial-boundary
  compute samples are quiet and all cards are idle after the rerun.
  Evidence is under `profiles/qwen4_tp4_mix_up_20261210_233140/`.
- **Qwen4 TP4 QSA norm/RoPE/cache/compression tail (2026-12-11).**
  The stage-414 tail moves between two blocks. In the matched baseline
  serving trace, index-Q head 0 is the longest block in all 40 windows
  of the compression step, at 10.56 us. The K/V block is longest in all
  40 windows of the following step, at 7.04 us. The selected Qwen4 path
  assigns the index ring and its four-token compression to one free CU
  and the value-cache round trip and store to another. Both publish at
  the existing stage-414 barrier. At a complete group the compressor
  sums the three older ring keys followed by the newest BF16 projection.
  This retains the four-term addition order, oldest-token RoPE position,
  and all BF16/FP4 conversions.
  In real-weight component replay, stage 414 through release measures
  14.72→11.68 us with compression and 11.20→10.24 us without it.
  The longest CU measures 10.40→7.36 and 6.88→5.92 us respectively.
  A single-wave compression candidate passes the same bitwise checks
  and takes 13.12 us through release at a complete group.
  The deployed QSA binary passes 704 real-weight eager/Graph cases
  and 10,560 bitwise comparisons on all four checkpoint shards, with
  token-major single-axis and transposed three-axis caches. All native
  reference checks pass through 4096 tokens, with worst output NRMSE
  0.00389. The component medians on the deployed binary are 11.52 us
  at a complete group and 10.08/10.24 us in the other steps on those two
  layouts. The 140 CPU tests pass and the Flash-Next TP8 QSA library
  is byte-identical.
  A fresh same-card TP4 serving comparison captures steps 10 and 11
  on the 512→64 prompt, with one complete compression group and one
  ordinary step. In the compression window, median longest CU time
  falls 10.56→7.36 us, its gap to the second CU falls 3.52→1.28 us,
  stage 414 through release falls 14.88→11.52 us, and the whole QSA
  window falls 174.40→171.68 us. The independent compressor is the
  longest block in all 40 windows. On the ordinary step, the longest
  CU falls 7.04→6.08 us, stage 414 falls 11.36→10.40 us, and whole QSA
  falls 172.24→170.40 us. Stage 419 changes by at most 0.24 us.
  Both captures pass serving shadow and match all 64 output IDs.
  Same-card six-repeat decode throughput measures 57.87→57.63 tok/s
  at 512→64 and 57.00→56.71 at 2304→64 with overlapping TPOT ranges.
  The longer prompt varies within repeats in both builds. Trial-boundary
  compute samples are quiet, and all cards return to idle.
  Perfetto imports 6,400 stage-414 spans across 320 CU tracks with zero
  wait/gap spans and zero import errors.
  Artifacts are under `profiles/qwen4_tp4_rope_compress_20261211_081532/`.
- **Full Qwen4 TP4 per-CU audit of the same serving capture (2026-12-11).**
  This pass reads the four rank-local timer records for decode steps 10
  and 11 of the same 512→64 batch-1 workload. It covers 664 kernel
  launches, 8,344 rank/layer/step stage windows, and 75 stage/group
  pairs with separate GDN and QSA Post rows. Removing the six explicitly
  named wait pairs gives 69 rows and 7,992 windows. The 639,360 retained
  CU spans match all four Perfetto ranks, each with 80 CU tracks.
  Durations run from the block's preceding release or local mark to its
  next arrival or local mark. A window is flagged when fewer than 64
  CUs reach half the longest CU duration and longest-minus-median is
  at least 1.5 us, when P90–P10 is at least 4 us or is at least 2 us with
  P90 at least 1.15× P10, or when longest-minus-P90 is at least 4 us or
  is at least 2 us with longest at least 1.4× P90. Flagged windows in
  at least half of a row count as persistent. Among the 69 rows there
  are 34 persistent, 13 intermittent and 22 with zero threshold hits.
  Stage spans include memory stalls and polling inside the code region.
  Source mapping and the separate wait columns distinguish restricted
  workgroup ownership from timer spans of inactive or waiting CUs.
  - Entry 613 has eight peer readers and a 101.12 us median grid span.
    The longest CU in the capture is 658.40 us on rank 2, step 10,
    block 0. The aligned rank-3 entry start and stage-611 publication
    are about 659 us after rank 2. The old rank-order reader polls each
    peer's tag, so this outlier measures late arrival as well as reads.
  - PLE stage 520 takes 95.20 us and its CU P90–P10 is 55.70 us. The
    blocks with three, two and one projection tile measure roughly
    90, 62 and 35 us. Stage 525 takes 31.52 us with four norm/gate
    blocks near 27.20 us. The remaining convolution blocks can prework
    the historical taps. PLE 501/510/511/513/524 are also persistent.
  - Both Post variants have persistent flags at 10/11/40/44/52. At
    stage 44, CU P90–P10 is 7.38/7.14 us for GDN/QSA, while all 80
    CUs work. Expert slot partitioning gives 12 or 16 tiles per block,
    slot leaders also save diagnostics, and block 0 guards the epoch.
    GDN has persistent flags at 300/311/312/318. Stage 318 gives two
    output tiles to 48 CUs and one to 32, with 8.96/5.92 us median
    block spans. QSA has persistent flags at 402/414/409/410/412/413.
    Its stage 402 keeps the older prepared-norm down mapping. Stage
    410 is the single-block ordered expansion at this short length.
  - Tail 645 spans 425.76 us with CU P90–P10 about 51.5 us. The first
    10 CUs project 13 column groups at a 416.56 us median. The other
    70 project 12 at 363.84 us. In stage 646, the CU start skew is
    63.20 us and the grid span is 88.00 us. The first 10 CUs have a
    shorter local read span, 21.12 versus 55.92 us, after their later
    publication. Tail 640 and 641 also meet the threshold. The read
    skew and raw 647 wait should be analyzed with stage 645.
  - Mix.up stays narrow across GDN, both Post variants, QSA and tail,
    at 0.32–0.48 us CU P90–P10. The main GDN recurrent, QSA 419 fused
    projection, and both Post 47 fused publish rows have zero flagged
    windows. Full operator mapping, timing, hit counts and worst-CU
    locations are in `profiles/qwen4_tp4_rope_compress_20261211_081532/cu-audit/`.
- **Qwen4 TP4 PLE stage-520 CU balance (2026-12-11).** The batch-1
  kernel runs 640 key/value projection tiles as two passes. Each of
  the 80 CUs handles exactly eight 16-output tiles. The first pass
  issues four adjacent key tiles per block, and the second assigns
  the remaining key and value tiles wave-major. Each tile retains its
  original FP32 MMAC sequence and BF16 store. Query normalization uses
  the existing four blocks, and the profile marks stage-520 arrival
  after all waves in each block finish.
  With a matching marker, the original component measures 94.56 us
  through release and 55.18 us CU P90–P10. A contiguous two-pass
  mapping measures 88.32/2.03 us and an all-wave-major mapping measures
  78.24/8.38 us. In a follow-up interleaved replay, the selected mixed
  mapping measures 75.68/2.06 us. All screened schedules pass the
  respective real PLE projection/norm/convolution bitwise comparisons.
  The deployed build passes 384 TP4 eager/Graph cases and 3,840
  bitwise comparisons across rows 1/2/4/8, using real projection,
  norm, convolution, and multiplier weights with a compact sharded
  embedding table. Eager and graph calls both advance one peer epoch
  and cover active and padding convolution slots. In the final
  matched-marker component replay, stage 520 measures 94.56→69.92 us,
  CU P90–P10 measures 55.20→1.34 us, and projection start through short
  convolution release measures 132.00→102.08 us.
  The 140 CPU tests pass and the Flash-Next TP8 PLE binary is
  byte-identical. In the matched real serving capture of steps 10–11,
  stage 520 measures 95.20→79.12 us, CU P90–P10 is 55.83→5.03 us, and
  the number of CUs at or above half of the longest CU span goes
  48→80 in all eight windows. Stage 525 measures 31.52→27.20 us, stage
  524 stays at 8.00 us, and the whole PLE measures 191.04→170.88 us.
  Serving passes the PLE shadow on real model weights and the 64
  output IDs match. Same-card six-repeat 512→64 and 2304→64 decode
  measures 57.63→57.08 and 56.71→57.20 tok/s, with overlapping TPOT
  ranges and quiet trial-boundary compute. The longer prompt varies
  within repeats in both builds. All cards return to idle. Perfetto
  imports 640 stage-520 spans with zero wait/gap spans and zero import
  errors. Artifacts
  are under `profiles/qwen4_tp4_ple_balance_20261211_085158/`.
- **Qwen4 TP4 Tail stages 645–646 CU balance (2026-12-11).** Each
  batch-1 CU projects 776 contiguous vocabulary columns, or 194 per
  wave. Each pair of BF16 logits is stored in one system-scope atomic
  word in a separate IPC payload. The existing release/acquire ready
  flag and consumed epoch bound reads and reuse. Four waves gather
  the same columns from the four ranks. The multi-row gather uses the
  original tagged-byte mailbox.
  With the layout change alone, component replay CU P90–P10 dropped
  from 39.45 to 3.52 us, and whole Tail grew 510.08→513.68 us. Adding
  gather waves without packing also increased whole Tail. With the
  separate packed payload and four gather waves, the final binary's
  component replay measures 512.08→435.76 us and CU P90–P10
  33.24→2.08 us. It passes 384 TP4 eager/Graph cases and 2,688 bitwise
  comparisons across rows 1/2/4/8, including full checkpoint-weight
  logits. Forty additional full-logit comparisons pass on interleaved
  row counts with staggered rank submissions. All 140 CPU tests pass.
  The Flash-Next TP8 Post and IO binaries are byte-identical.
  Real serving steps 10 and 11 keep all 80 CUs busy with identical
  work per wave. Stage 645 measures 424.72→363.20 us and its CU
  P90–P10 is 51.62→2.31 us. Stage 646 is 91.12→19.12 us through
  release, and whole Tail is 508.72→433.76 us. The 64 output token IDs
  match. Same-card six-repeat decode is 57.08→55.91 tok/s at 512→64
  and 57.20→57.10 at 2304→64, with overlapping TPOT ranges. One
  short candidate trial has a non-idle pre-trial compute sample.
  All eight cards return to idle. Evidence and the compute-only
  Perfetto trace are in `profiles/qwen4_tp4_tail_balance_20261211_091544/`.
- **Qwen4 TP4 Post stage-44 layout screened and reverted (2026-12-11).**
  A linear tile assignment gives each CU 14 or 15 expert-down tiles,
  with at most two slots folded into LDS per block. The pipelined MMAC
  version passes 384 eager/Graph cases and 6,528 bitwise comparisons
  across four ranks and layers 0/3/32/39. A multi-library screening run
  hit a device exception on a later layer. The four deployed-binary
  checks in independent layer processes pass, as do all 140 CPU tests.
  The Flash-Next TP8 Post binary matches byte for byte. The pipelined
  candidate improves the interleaved component stage-44 median from
  29.92 to 27.44 us. In the real capture, GDN/QSA stage 44 grows from
  25.20/25.68 to 30.24/30.16 us and CU P90–P10 grows from 7.26/7.49
  to 12.62/12.66 us. The median number of CUs reaching half of the peak
  drops from 80 to 61 in both groups. Faster stage-50 release overlaps
  the longer projection. The full Post medians are 181.28/183.28→
  180.00/180.08 us. All 64 serving output IDs match. Same-card decode
  measures 55.91→55.26 tok/s at 512→64 and 57.10→54.71 at 2304→64.
  The trial ranges overlap and the preceding short run has a GPU
  activity sample. The active source keeps the original expert-down
  mapping. Artifacts are in `profiles/qwen4_tp4_post_down_20261211_092846/`.
- **Qwen4 TP4 GDN stage-318 output balance (2026-12-11).** Each
  CU owns 25 or 26 output columns, with one wave pair computing 16
  columns and the other computing 9 or 10. Each pair preserves both
  K halves and their FP32 addition before the BF16 store. The library
  tested and loaded by serving passes 384 eager/Graph cases and 4,992
  bitwise comparisons across four GDN layers, all four weight shards,
  both index dtypes and active/padding state slots. In the component
  replay, stage 318 is 11.20→10.72 us and CU P90–P10 3.20→0.48 us.
  All 140 CPU tests pass. The Flash-Next TP8 GDN binary is byte-identical.
  In the real TP4 capture, GDN stage 318 falls from 12.32 to 11.04 us
  over 240 rank/layer/step windows. CU P90–P10 is 3.36→0.48 us and the
  median number of CUs at 80% of the slowest CU is 48→80. Stage 312
  stays at 8.80 us and whole marked GDN is 105.76→104.32 us. Serving
  output IDs match for all 64 tokens. Matched six-repeat throughput is
  55.91→57.20 tok/s at 512→64 and 57.10→54.23 at 2304→64. Two long
  candidate trials observed GPU compute and memory above the idle
  service samples. The long measurement remains inconclusive. The
  compute-only trace and raw results are under
  `profiles/qwen4_tp4_gdn_output_20261211_093745/`.
- **Qwen4 TP4 Entry stage-613 parallel reads screened and reverted
  (2026-12-11).** The candidate reuses the rank-parallel Post reader
  for the batch-1 embedding reduction. It passes 1,024 TP4 eager/Graph
  cases and 3,072 bitwise comparisons on rows 1–8 and both token-ID
  dtypes, using all four checkpoint embedding shards. With aligned
  component launches, the number of CUs at half of the peak grows
  from 8 to 80 and stage 613 falls from 19.20 to 13.52 us. With rank
  submissions staggered, it measures 254.96→259.84 us.
  Real serving stage 613 grows from 36.64 to 140.80 us and whole Entry
  from 88.56 to 186.80 us. The low CU P90–P10 of 3.03 us accompanies
  a median CU span of 134.24 us that includes peer tag polling. All
  64 serving output IDs match. Six-repeat 512→64 decode measures
  57.20→54.51 tok/s with disjoint TPOT ranges and quiet trial-boundary
  samples. At 2304→64 it measures 54.23→53.44 tok/s, with two GPU
  activity samples in the preceding build. The candidate passes the
  140 CPU tests and the Flash-Next TP8 IO binary is byte-identical.
  The active source keeps the original Entry reader. Evidence is under
  `profiles/qwen4_tp4_entry_balance_20261211_094310/`.
  The active Tail + GDN capture's full audit has 31 persistent, 13
  intermittent and 25 zero-hit operator rows after removing the six
  named wait rows. GDN 318, Tail 645 and Tail 646 each have zero hits.
  The updated per-window statistics are in the GDN profile directory's
  `operator-stats.json`.
- **Qwen4 TP4 Entry packed embedding handoff (2026-12-11).** Batch-1
  Entry uses a dedicated packed BF16 IPC payload and a ready epoch per
  rank. Four lanes collect the contributors before 80 CUs read and
  expand disjoint pairs. The FP32 rank order, zero-shard additions and
  consumed protocol are preserved. Multi-row Entry still uses the
  generic tagged reduction. Perfetto identifies the publish wait at
  stage 612 and shows the actual reads and expansion at 613.
  The deployed IO binary passes 1,536 TP4 eager/Graph cases and 4,608
  bitwise comparisons for rows 1–8, both token-ID dtypes, all embedding
  shards, and differing token IDs across ranks. In interleaved component
  Graph replays the full Entry is 57.60→50.64 us with aligned launches
  and 295.44→288.08 us with staggered launches. The new read and expansion
  stage is 7.04 us in both, with 80 half-peak CUs and 0.32 us P90–P10.
  The 140 CPU tests pass. The Flash-Next TP8 HC and IO binaries are
  byte-identical before and after.
  Two real captures measure 8.48/8.56 us at stage 613, 80 half-peak CUs,
  and CU P90–P10 of 0.32 us. The old read window measures 85.20 us and
  includes peer polling. Real rank publication skew is larger in the new
  two-step samples. The full Entry median is 132.48 us old and
  487.68/975.84 us new. The new publish-wait windows account for
  448.16/936.64 us of those medians. The serving shadows and all 64
  output token IDs agree. The compute-only trace imports 640 stage-613
  spans, 320 CU tracks and zero wait/gap spans or import errors.
  The first old benchmark attempt reports an HSA exception after a
  complete capture. The successful same-card old/new/new-rerun
  512→64 means are 58.66/58.46/58.22 tok/s, with overlapping TPOT ranges.
  At 2304→64 the initial new run has one 7.27-second SSE gap. Its other
  five trial TPOTs are 16.96–17.30 ms. The complete old and new rerun
  measure 55.48/58.51 tok/s across six repeats with no endpoint GPU
  activity. Artifacts are under `profiles/qwen4_tp4_entry_ready_20261211_100117/`.
- **Qwen4 TP4 Post stage-44 same-expert candidates (2026-12-11).**
  Six screened variants and a follow-up prefetch use the original
  rank and expert slot ownership. Folding each channel once with one
  added grid barrier is slower through stage 44, even though the projection
  after that barrier is shorter. The first-tile prefetch and paired-dot
  approaches retain arithmetic and do not beat the local tile pipeline
  on the target stage across both screened layers. Slot-local pipelining
  passes 384 TP4 eager/Graph cases and 6,528 bitwise comparisons for the
  deployed binary on layers 0/3/32/39. The Flash-Next TP8 Post binary
  is byte-identical and all 140 CPU tests pass.
  In real GDN/QSA serving, the pipelined candidate changes stage 44
  from 27.60/27.44 to 29.76/29.60 us and its CU P90–P10 from
  8.70/8.72 to 11.33/11.10 us. Stage 50 is shorter and whole Post is
  180.80/181.92→179.68/181.44 us. The 64 output IDs match. Throughput
  measures 58.22→56.23 tok/s at 512→64 and 58.51→55.54 at 2304→64.
  Both sets of trial-boundary compute samples are quiet. The pipeline
  variant was reverted. Screens and real captures reside in
  `profiles/qwen4_tp4_post_slot_20261211_101700/`.
- **Qwen4 TP4 Post stage-44 tile redistribution alone (2026-12-11).**
  A CU keeps its original expert slot and MMAC implementation. Each
  routed CU gets 14 or 15 adjacent tiles and each shared CU gets 16.
  The deployed binary passes 288 TP4 eager/Graph cases and 4,896
  bitwise comparisons on layers 0/3/32/39. The 140 CPU tests pass and
  the Flash-Next TP8 Post binary matches byte for byte. The first
  real capture changes GDN/QSA stage 44 from 27.60/27.44 to
  24.32/24.48 us and CU P90–P10 from 8.70/8.72 to 5.10/4.88 us,
  with 80 half-peak CUs in both groups at the median. The repeat
  instead measures 34.32/34.24 us and 13.82/13.58 us P90–P10. In the
  repeat, block 0 is near the slowest CU at a median 29.76/29.52 us.
  The fresh old build measures 26.32/26.48 us at stage 44.
  Two same-card 512→64 means for the candidate are 58.78/56.36 tok/s
  against 58.22/58.42 for the matched old runs. At 2304→64 the means
  are 55.64/55.23 against 58.51/56.96. The final candidate long trial
  has non-idle GPU endpoint samples. The first comparison has quiet
  endpoints. All four serving captures have identical 64 output IDs.
  The tile-only schedule was reverted. Data and the filtered profile
  are under `profiles/qwen4_tp4_post_slot_local_20261211_103140/`.
- **Qwen4 TP4 Post epoch overlap screened and reverted (2026-12-11).**
  In the unconditional candidate, the last wave of block 0 waits for
  attention consumption and advances the epoch after its single
  gate/up tile. The original expert-down mapping stays in place. The
  deployed binary passes 320 TP4 eager/Graph cases and 5,440 bitwise
  comparisons on layers 0/3/32/39. All 140 CPU tests pass and the
  Flash-Next TP8 Post and IO binaries are byte-identical.
  Real GDN/QSA stage 44 measures 26.32/26.48→18.40/18.32 us over
  240/80 windows. CU P90–P10 is 7.56/7.75→3.59/3.49 us, with 80
  half-peak CUs at the median. Stage 42 grows from 20.16/20.16 to
  26.24/26.56 us, while the combined 42–44 window falls from
  45.92/46.00 to 43.84/44.16 us. Whole marked Post is 179.04/179.60→
  174.56/175.76 us. All 64 output token IDs match. The six-repeat
  throughput falls from 58.42 to 50.73 tok/s at 512→64 and from 56.96
  to 46.66 at 2304→64, with disjoint TPOT ranges and quiet endpoint
  compute samples. The timing cause beyond the target stage is
  unresolved. The source restores the original epoch guard. Evidence
  is under `profiles/qwen4_tp4_post_epoch_overlap_20261211_104230/`.
- **Qwen4 TP4 Post nonblocking early epoch check screened and reverted
  (2026-12-11).** The last wave of block 0 checks the consumed flags
  after its gate/up tile. All acknowledgements present allow an early
  increment. Otherwise the original post-down epoch guard runs.
  The deployed binary passes 288 TP4 eager/Graph cases and 4,896
  bitwise comparisons on layers 0/3/32/39. All 140 CPU tests pass,
  and Flash-Next TP8 Post and IO are byte-identical.
  Stage 42 stays within 0.48 us of the preceding real capture.
  GDN/QSA stage 44 is 26.32/26.48→18.24/18.08 us, with 80 half-peak
  CUs and CU P90–P10 of 7.56/7.75→3.50/3.34 us. Combined stages
  42–44 measure 45.92/46.00→37.44/37.12 us, and whole marked Post
  is 179.04/179.60→168.96/169.60 us. The 64 output IDs match.
  Six-repeat same-card decode measures 58.42→54.97 tok/s at
  512→64 and 56.96→54.54 tok/s at 2304→64. Short TPOT ranges are
  disjoint, with quiet trial-boundary compute in both arms. The code
  keeps the packed Entry change and the original Post schedule. The
  candidate trace has 25,600 stage-44 spans, 320 CU tracks and zero
  wait/gap spans or import errors. Evidence is under
  `profiles/qwen4_tp4_post_epoch_probe_20261211_105622/`.
- **Qwen4 TP4 profiling uses Full Decode Graph by default (2026-12-11).**
  `tools/profile_qwen4_serving.py` captures batch 1 with padding disabled,
  leaves prefill eager, and accepts `--no-decode-graph` for eager decode.
  The compatibility hook captures the Mono model forward through SGLang and
  restores the launch counters after its capture warmups. The profiler
  checks 83 device launches per serving step and the requested replay mode
  in all four per-rank captures. The first start exposed that the counter
  restore needs inference mode. The regression test uses inference tensors
  and passes, as do the 140 existing CPU cases. The finished TP4 run on
  cards 1/3/4/6 reports 69 Graph replays, zero eager decode steps and 5,727
  fused launches on the reporting rank. All four ranks captured replay
  steps 7 and 8. The 64 output IDs match the archived eager run
  `profiles/20261210_161027_qwen4_tp4_csteps2/` on identical 512 input IDs.
  Perfetto imported 639,360 compute spans on 320 CU tracks with zero
  wait/gap spans or import issues. All eight cards were idle after the
  server exited. Artifacts are in `profiles/qwen4_tp4_decode_graph_20261211_verified/`.
- **Qwen4 TP4 benchmark entry (2026-12-11).** `bench_flash_next.py --model
  qwen4` supports native and Mono autolaunch or attachment, with `--graph`
  selecting Full Decode Graph. Autolaunch checks the four selected cards
  and defaults to cards 0–3. The Mono path supports batch 1 and audits
  the decode count, 83 fused launches per step, and replay mode separately
  from prefill. The 70 related CPU tests passed. Matched 64→8 TP4 Graph
  smoke runs completed on cards 1/3/4/6 with one warmup and one measured
  request per mode. The measured Mono request had seven Graph replays,
  zero eager decode steps and 581 fused launches. Reports are under
  `bench_results/qwen4_model_option_20261211/{mono_graph,native_graph}/`.
- **Qwen4 unified API launch (2026-12-11).** `launch_api.sh --model qwen4`
  delegates to the existing Qwen4 launcher in either mode. It uses the
  Flash-Next API port 30160 by default, TP4, 4096 context, Full Decode Graph
  for batch 1, and MTP off. Startup samples the selected four cards. The 73
  API and benchmark unit tests pass, including default and overridden port
  forwarding. The real launcher resolved TP4 and port 30160, then stalled
  in Graph capture while an external job held memory on all eight cards.
  The smoke process exited and released the port. Its log is under
  `monokernel_reports/qwen4_api_30160_20261211/`.
- **Qwen4 QSA short index score and selection scheduling (2026-12-11).**
  For up to 2051 tokens all groups survive. Score waves are distributed
  across CUs and the ordered token list is written by all 80 blocks
  before the same grid barrier. At longer lengths the sort is retained.
  Separate short scoring and moving the decision into attention both
  slowed the softmax stage at longer lengths in component screening.
  The selected build passes 832 real-weight eager/Graph runs and 12,480
  bitwise tensor comparisons across both cache layouts and all four
  checkpoint shards. The 146 CPU tests pass and the Flash-Next QSA
  library is byte-identical. In 80 real Graph windows at 512 tokens,
  combined index scores/selection is 21.92→13.60 us, score compute
  P90–P10 is 4.144→0.640 us, and whole QSA is 167.36→159.52 us.
  The previous single-CU ordered list is now generated on all 80 CUs.
  All 64 serving output IDs match. Matched six-repeat TP4 benchmarks
  on cards 4–7 measure 80.02→81.73 tok/s at 512→64 and 72.99→73.73
  at 2304→64, with overlapping short and long repeat ranges. Perfetto
  imports the two Graph replay steps on 320 CU tracks with zero
  wait/gap spans or import issues. Artifacts are in
  `bench_results/qwen4_cu_followup_20261211/{baseline,qsa_ordered}/`.
- **Qwen4 GDN projection fold and convolution screened and reverted (2026-12-11).**
  Each CU folds 25 or 26 convolution channels and 12 or 13 Z columns.
  The same thread consumes the BF16-rounded projection in convolution.
  Both outputs are published at one grid barrier. The candidate HIP
  library passes 384 real-weight eager/Graph cases and 4,992 bitwise
  comparisons on four GDN layers and all four shards, with active and
  padding slots and both index dtypes. The Flash-Next GDN library is
  byte-identical and 146 CPU checks pass.
  In 240 real Graph windows, GDN stages 310–311 measure 14.40 us through
  release, while the combined stage 319 measures 8.32 us. The median
  half-peak CU count is 8→80 and compute P90–P10 is 1.168→0.320 us.
  Whole marked GDN is 105.92→99.84 us. The 64 output token IDs match
  and Perfetto imports 613,760 compute spans on 320 CU tracks with zero
  wait/gap spans or import errors. The 512→64 six-repeat benchmark
  moves from 81.73 to 82.88 tok/s on the same four cards. The initial
  2304→64 run records 55.24 tok/s with a 20.59-second decode gap in
  one repeat and a 0.76-second gap in another. The monitored recheck
  is interrupted during the fourth request after additional allocation
  and compute appear on all eight cards. The two long-only checks use
  a different prompt because the benchmark advances one RNG across
  input lengths. The final rerun restores the full input matrix and
  matches both original prompt hashes. It completes six repeats per
  shape with 378 Graph replays and zero eager steps per measured shape.
  It measures 80.51 tok/s at 512→64 and 70.42 tok/s at 2304→64, against
  the preceding QSA build's 81.73 and 73.73. The longest long-request
  token gap is 18.3 ms. All 93 GPU samples have zero VRAM use on the
  other four cards. The source restores the preceding GDN schedule.
  Results and telemetry are in
  `bench_results/qwen4_cu_followup_20261211/{gdn_fold_conv,gdn_long_recheck,gdn_long_clean,gdn_matched_recheck}/`.
- **Qwen4 MoE consumed acknowledgement deferral and local inject (2026-12-11).**
  The TP4 reduction wave applies the residual update using the same
  BF16-rounded sum it stores in `reduced_moe`. A single grid barrier
  closes the peer reads before Post sends the acknowledgement. The next
  producer checks remote acknowledgements before reusing the mailbox.
  The real-weight TP4 component check passes 384 eager/Graph cases
  and 6,528 bitwise comparisons on four layers. Another 384 cases and
  6,528 comparisons pass with an immediate generic collective and
  staggered ranks. The Flash-Next HC library is byte-identical and
  146 CPU tests pass. Deferral alone changes the component publish-to-end
  span from 30.16 to 17.92 us. Fusing inject as well brings it to 12.16 us.
  Across 240 GDN and 80 QSA real Graph windows, stage 50 disappears and
  the fused stage 55 covers all 80 CUs. Last visible CU work to the next
  work window changes 15.52→8.00 us on GDN and 16.08→7.84 us on QSA.
  MoE publish through the start of the next kernel falls 36.24→21.52
  and 35.36→18.24 us respectively. The next Post mailbox entry is 14.40 us
  in both builds, and PLE and Tail guards change by at most 0.16 us.
  The 64 serving output IDs match. Perfetto imports 25,600 fused stage
  spans and 320 CU tracks with zero wait/gap spans or import errors.
  Same-card six-repeat 512→64 and 2304→64 Graph benches with matching
  input IDs measure 80.35→82.99 and 71.51→74.41 tok/s. Each timed shape
  completes 378 Graph replays with zero eager steps. The initial candidate
  benchmark has slow requests while GPU allocations fluctuate. Its raw
  cases are kept alongside the matched recheck. Trace comparisons,
  component checks and GPU samples are under
  `bench_results/qwen4_moe_ack_20261211/`.
- **Qwen4 TP4 GDN gate/core channel distribution (2026-12-11).**
  Each of the eight local heads uses ten CUs. Each CU repeats the same
  64-lane FP32 RMS reduction and writes 12 or 13 disjoint gated
  channels. The original grid barriers and BF16 output rounding are
  used. Across 240 real batch-1 Graph windows, the number of CUs with
  compute time at least half of that window's maximum changes 8→80.
  The median gap between the slowest CU and the median CU drops
  3.04→0.48 us, and CU compute P90–P10 drops 2.32→0.32 us.
  Stage 312 through last release takes 8.80→8.00 us, and the whole
  marked GDN kernel takes 106.40→105.44 us. Convolution, recurrence
  and the output projection differ by at most 0.16 us at the median.
  All four ranks load the library that passes 384 real-weight
  eager/Graph cases and 4,992 bitwise tensor comparisons across four
  layers, including padding slots and both index dtypes. The 64 serving
  output IDs match. Flash-Next GDN builds are byte-identical and 146
  CPU tests pass. Perfetto imports 19,200 stage-312 compute spans on
  320 CU tracks, with zero wait/gap spans or import errors. On the same
  four cards with six requests per shape and matching input hashes,
  the serving pair measures 84.69→82.98 tok/s at 512→64 and
  76.02→75.08 tok/s at 2304→64. The benchmark-only rechecks measure
  82.49→83.31 and 70.79→60.83 tok/s in baseline/candidate order.
  Long prefill in the candidate recheck is 3.63 s versus 3.06 s in
  the first baseline and 3.16 s in the baseline recheck. The Qwen4
  GDN launch change applies to Mono decode. Each timed shape has 378
  Graph replays and zero eager steps. The retained change improves
  the stage and whole-GDN trace metrics. Long end-to-end throughput
  varies across restarts and the cause of the slow recheck is open.
  Artifacts are under `bench_results/qwen4_gdn_gate_core_20261211/`.

## Flash-Next regression check after the Qwen4 port (2026-12-10)

- Compared `53a2a66` with the working tree using isolated source snapshots,
  TP8 BF16, batch 1, full target decode Graph, 32768 context and KV slots,
  and matched real code prompts. Each case has two warmups and four
  timed requests. The installed DTK differs from the pinned Flash-Next
  versions and changes native AITER's rounding. The two snapshots pin the
  same installed versions and check the legacy rank-order FP32 sum with
  BF16 truncation via independent distributed reference code. This patch
  applies only to validation. The working tree launcher contracts and the
  installed packages retain their original files.
- The gfx936 Post/HC and GDN libraries have identical GPU text sections
  before and after. QSA, PLE and decode I/O have different compiled device
  text. The current Flash-Next CPU regression passes 100 checks with five
  skips. With MTP off, 512→64 measures 69.70→70.31 tok/s and
  8192→256 measures 61.48→61.80 tok/s. Mean 8192-token TTFT moves from
  10.62 to 11.78 s, with two candidate requests near 13 s and two within
  the baseline repeat range. Prefill follows the same native entry points.
  The 512-token output IDs match across all samples. Both arms show
  differing output sequences across repeats at 8192 tokens. All eight
  ranks pass startup real-weight checks and graph/eager bitwise equality.
  Both MTP-off full-model serving shadows pass.
- With EAGLE 3/1/4, the installed DTK captures target verify and runs
  draft decode/extend eagerly on HIP. The matched 512→64 result is
  41.56→41.55 tok/s at 57.97% draft acceptance on both sides. The
  8192→256 result is 44.77→45.06 tok/s. Mean target round time is
  66.61→67.57 ms and draft acceptance is 67.06→69.05%. The four decode
  throughput deltas range from −0.04% to +0.89%, with overlapping repeat
  ranges. Both MTP arms pass target graph/eager bitwise checks and
  record a non-reproducible native full-model shadow reference. All
  32 timed requests pass eight-rank counter audits, covering 2,544
  regular decode steps and 861 verify rounds, with zero eager target
  passes. The services exit and all cards return to idle. The raw runs,
  version audit, loaded binary manifests and comparison CSV are under
  `bench_results/qwen_qwen4_port_regression_20261210_134210/`.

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

## Qwen gfx936 native AITER replay (2026-12-14)

- The archived 12-05 BF16 real-input runs select Triton for target MoE.
  EAGLE runs specify AITER for the draft. The 8K inputs use a 32768-token
  short window and the two long cases and fixed-512-output sweep use a
  262144-token window. The replay covers both MTP settings, 186 cases and
  306 timed requests, with all 91 archived prompt files verified by hash.
- Use `--moe-runner-backend aiter` and `SGLANG_ROCM_USE_AITER_MOE=1` for
  HCU BF16 expert dispatch. The AITER W16A16 path selects BoltOps Triton
  kernels for the gfx936 TP8 expert shape (512 experts, width 80 per rank,
  hidden size 2560, top-10). The first 32768-token MTP-off start matches
  the 491 archived ServerArgs fields apart from the runner selections
  and port. The draft runner selection is inactive in this mode.
- The installed `g794ae0.dpsk` server rejects Flash-Next's archived
  `--language-model-only` flag before loading. The replay uses an
  isolated installation of the repository's pinned SGLang `g2b8d2b`,
  Torch `gf74cd7`, LightOp `g8cd3e1` and AITER `g0cb699`. The SGLang
  wheel matches all 41 file hashes in the Flash-Next native manifest.
  The original checkpoint and presharded TP8 cache are reused.
- The 16-case MTP-off short table completes all 40 timed requests with
  exact decode Graph counts. Decode throughput rises 50.0–55.2% across
  those cases, with a median gain of 51.0% and median P99 drop of 32.8%.
  The 512→64 case measures 22.55→34.97 tok/s and 45.68→29.69 ms P99.
- All 186 cases and 306 timed requests finish with 188,544 output IDs,
  zero prefix hits and 127,873 target Graph replays without eager steps.
  Both MTP starts capture target verify, draft decode and draft extend.
  The short 5×5 median throughput gains are 51.1% off and 39.1% on.
  The 16-case MTP-on short table gains 43.6% at the median. The fixed
  512-output sweep gains 48.3% off and 36.8% on at the median, with
  improvements at all 50 lengths in each mode. At 204800→512, Native
  Triton→AITER is 20.28→29.23 tok/s off and 42.92→55.59 tok/s on.
- At 262144 context, the 8192→16384 case measures 21.01→31.58 tok/s off
  and 54.77→82.28 tok/s on. On the common pre-EOS windows, it measures
  21.11→31.75 and 54.27→77.58 tok/s, respectively. At 204800→256,
  throughput is 20.58→30.34 tok/s off and 38.36→52.81 tok/s on.
  Eighteen paired requests produce identical generated IDs across the
  two backends. One warmup and one timed request with foreign GPU
  allocations are discarded and retried. All eight boards return to
  idle. Raw samples, `comparison.csv`, `context-sweep.csv`, the argument
  audit, and `validation.json` are under
  `bench_results/qwen_native_aiter_20261214_123907/`.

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
| `bench_flash_next.py` | Benchmark entry with `--model qwen`, `qwen4`, or `glm`, and `--mode native` or `mono`. Qwen defaults to Flash-Next TP8, Qwen4 uses TP4, and GLM attaches via `--url`. Qwen and GLM have Torch operator profiles. Qwen4 per-CU profiling uses `tools/profile_qwen4_serving.py`. |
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
