---
name: galaxyprof
description: Integrate or validate gfx936 per-CU profiling for HIP kernels and model runners, from device markers and launch plans to galaxyprof capture and Perfetto export.
---

# galaxyprof

Source links are relative to the repository. The installed guide includes `DESIGN.md` and `examples/check.hip` alongside this file. Public headers are under the installation prefix's `include/galaxyprof` directory.

## Check the target and build

1. Find the active kernel variants and their launch sites. Trace how the runner selects eager or Graph execution, passes tensors and streams, and assigns devices, ranks and request owners. Inspect the actual compiler inputs and cache key before adding markers.
2. Build and install using [DESIGN.md section 6](DESIGN.md#6-构建安装和使用). Run `galaxyprof check --device N` on an available gfx936 device. Run `galaxyprof example --run-dir NEW_DIRECTORY` for a generic capture and export. The example uses device 0 and requires both HIP and export support. Use `-DGALAXYPROF_SOURCES=/path/to/archives` for offline builds with the pinned files listed in [CMakeLists.txt](CMakeLists.txt). Use `-DGALAXYPROF_HIP=OFF` on an export-only host.
3. For a kernel without source access, report the HIP launch coverage available from hipprof. Physical CU attribution requires device markers and a verified architecture decoder. The current implementation captures one row per block and decodes gfx936. Supporting another architecture requires validating both the hardware ID read in [device.h](include/galaxyprof/device.h) and `cu_label` in [format.cpp](src/format.cpp). Wave-level capture requires a separate extension.

## Register the kernels and add markers

1. Implement `galaxyprof::Model::register_kernels`. Define a stage enum per kernel ending in `Count` and register the ordered labels with `KernelRegistry::add<Stage>`. Fill `Launch::stages` from the registry in the capture plan and validate the recorded stages against the same registry at export. Match enum ordinals to the timestamp slots written by the device and to any activity bits interpreted by the exporter. See [model.h](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/model.h) and [model.cpp](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/model.cpp).
2. Use `begin<Profile, Stages>`, `mark_end`, `mark_start` and `end` at the existing boundaries. Record stage end before a wait and the next stage start after release. Preserve the existing synchronization order. For conditional stages, fill skipped slots with zero-duration timestamps, using `skip_stages` for an intermediate range whose next stage exists. Use `set_flags` for model activity or layout bits and document how to decode them. Close the last slot on every profiled path that produces a record. Keep the unprofiled launch on its original path with no capture buffer or clock reads.
3. Pass the header through the real build and include it in compilation cache inputs. In monokernel, [hip_ext.py](../sgl_amd_mono/common/hip_ext.py) adds the shared header when the supplied `device.h` contains `#include "galaxyprof/device.h"`. Confirm that each affected launch variant uses the rebuilt binary.

## Derive the launch plan from the runtime

- Record the actual three-dimensional grid and block dimensions. The row count is the product of the grid dimensions and the row width is `1 + 2 * stage_count`. Use `Launch::words()` for each launch. A frame uses the sum of those words, with separate slices for launches sharing it. Estimate device memory for all live frames and pinned host memory for all saved snapshots before increasing the capture window.
- Query the active device and architecture. Use `multiProcessorCount` when the kernel deliberately sizes a grid by CU count, as in [check.hip](examples/check.hip). The capture library reads the wall-clock rate and samples clock anchors per session. Attribute each block to its recorded hardware ID on each launch. Multiple blocks can use the same CU. Enable `Adapter::exclusive` only for a path that guarantees one block per CU, stable CU coverage and nonoverlapping target launches.
- Take rank membership, request owners, layer order, number of local rows, launch variants, stream and the skip/count window from the actual runner and capture configuration. Include conditional launches and zero-row peers that still run kernels. DeepSeek's 80 blocks, 40 layers and eight ranks describe its adapter, so derive the corresponding expectations for each new model.

## Connect capture to execution

**Existing monokernel runner.** Reuse the existing service hooks if they already expose the target kernel, selected step and replay boundaries. Adapt the device markers, registry, actual launch sequence and offline schedule. Add a runner hook where an execution path lacks a boundary or a way to pass the timestamp buffer.

**New Python runner.** Reuse [sgl_amd_mono/common/galaxyprof.py](../sgl_amd_mono/common/galaxyprof.py) for DLPack views, snapshots and file I/O. Link the adapter with `galaxyprof::galaxyprof_capture`. With the current Python wrapper, install `libgalaxyprof_<model>.so` under `$GALAXYPROF_PREFIX/lib`, with the same `<model>` name passed to the wrapper. Implement `gp_start` to construct a `bridge::Capture` subclass and `gp_frame` to construct a `bridge::Frame` containing the actual ordered launches. Check that the runner can express its launch plan with the current factory arguments. If it needs more context than rows and the peer flag, extend the model's factory and binding together. See [bridge.h](include/galaxyprof/bridge.h) and the [DeepSeek adapter](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/bridge.cpp).

1. Arm before serving the test request. Pass a unique session ID, participating ranks, request owners, forward mode configuration and the step window. Collect acknowledgment from each participating worker. See the `arm.json`, status query and `stop` flow in [the DeepSeek driver](../tools/profile_deepseek_v41_serving.py) and [serving hooks](../sgl_amd_mono/deepseek_v41/gfx936/serving_profile.py).
2. Wrap target and draft forward boundaries when CPU tracks are needed. At each eligible step, pass the actual per-rank row counts to `Session.begin`. In C++, `select_rows` returns an empty optional for an excluded step or zero for an idle rank that still launches kernels. The Python `Session.begin` result is the selected step number, with zero meaning no capture. Bind `Frame.timeline` views in launch order using the registered kernel name, layer and actual tensor rows.
3. In eager mode, allocate a frame for the selected launches and snapshot after their writes. In Graph mode, allocate the frame before capture and keep its addresses valid for the lifetime of the graph. Bind the views while recording nodes. Submit a snapshot after each selected replay and before its next write. The current bridge snapshots one frame on one stream. Keep writes on that stream or establish event dependencies and separate in-flight storage before reusing any address across streams. See [serving_graph.py](../sgl_amd_mono/deepseek_v41/gfx936/serving_graph.py).
4. Collect client request start/end times on the same host monotonic clock as the server capture, plus the request's rank. Save `runtime/requests.gprof` with the session ID used by all rank files. Stop and finalize every worker to publish `runtime/rank-<rank>.gprof`. Confirm the selected steps match across participating ranks before exporting.

**Pure C++ runner.** Follow [check.hip](examples/check.hip) for the complete path. Set the current HIP device, construct `Session` with `Record` metadata, allocate `Buffer`, set `Launch::stream` to the actual HIP stream and bind the device pointer to the instrumented kernel. Use `begin_forward` and `end_forward` for CPU intervals and `snapshot` for selected launches. Call `finish` and `save_requests` using the same paths and session ID as above. The C++ runner chooses the step window and can pass a byte budget to `Session`.

## Export the capture

- For a standalone kernel example, use the generic phase view. The built-in `galaxyprof merge --run-dir DIR` expects captures with adapter ID `generic`. It exports the recorded phase boundaries without model-specific task or HIP mapping.
- For a model, link an exporter to `galaxyprof::galaxyprof_export` and call `export_trace` with an [Adapter](include/galaxyprof/export.h) whose name matches the adapter ID in the rank records. Check expected rank files and implement `validate` to check layer and step order, stage layout and launch context. Implement `schedule` to label each stage and block with its task and distinguish work, polling, waits and synchronization. Use the actual launch flags and context. Follow the [DeepSeek exporter](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/main.cpp) and its [schedule](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/schedule.cpp).
- For a joint CPU, HIP and per-CU view, run hipprof around the request, include the worker processes and flush `serving.db`. Use `match_hip` to map operations to the relevant launches and replay windows, and match clock anchors in rank-local order. Check that hipprof device IDs map to the intended ranks. The current exporter uses schedule category `k1` to collect device-side anchors and expects corresponding `Operation::anchor` entries from the HIP matcher. Verify the anchor counts and residuals. For a model with different anchor semantics, adapt that convention explicitly before enabling joint export. See [the matcher](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/hip.cpp) and [the exporter](src/export.cpp). Use device-only export for a capture without a HIP database.

## Run and validate

The [DeepSeek walkthrough](DESIGN.md#6-构建安装和使用) builds and installs both components, then runs:

```bash
python3 -m tools.profile_deepseek_v41_serving serving \
  --input-tokens 128 --output-tokens 16 --context-length 4096 --mem-fraction-static 0.90 \
  --cu-skip 0 --cu-steps 2 --warmup 0
```

Add `--graph` for the supported BS1 layer Graph path. With routed expert TP8, start a fresh process for each case and use zero warmups. Run `galaxyprof-deepseek merge --run-dir DIRECTORY` to re-export `.gprof` captures. Pass `--no-hipprof` to both commands for device-only capture and export. Read historical `rank-*.pt` files with `python3 -m tools.merge_deepseek_v41_serving_profile --run-dir DIRECTORY`.

1. Start with one device and a small kernel case. Check grid and block dimensions, populated monotonic stage timestamps, the activity mask and the CU placements against the actual launch. For missing marks or an unexpected kernel sequence, check the active binary, launch variants, frame order, and stage enum before changing the exporter.
2. Capture a short selected window on every participating rank. Verify the requested skip/count, layer and kernel coverage, and zero-row peers. For Graph, use different inputs or marker values on consecutive replays and verify that each stored snapshot retains its own timestamps or markers. For missing ranks or incomplete steps, verify request routing, eligible modes, arm/stop acknowledgments and that the workload reaches the capture window.
3. Compare the same inputs, seed and runtime settings with profiling off and on. Compare output token IDs and record any additional numerical checks separately. Exercise eager and Graph, decode and verify, or other execution modes that the new model actually supports.
4. Check `cu-stages.csv.gz`, `grid-stages.csv`, the `.pftrace` and `trace-summary.json`. Cross-check sample rows with the raw marks, launch placement and timestamps. Load the trace in Perfetto and check complete slices on CPU, kernel and CU tracks. With hipprof enabled, check the matching counts, offset/residual and selected replay windows against `serving.db`. With it disabled, check `hip_capture: not_collected`. Re-export the same raw data to confirm reproducibility.
5. Report tested and unverified paths, device and topology, input/output lengths, batch, Graph and MTP settings, capture window, hipprof setting and artifact paths. If measuring overhead, compare matched runs with capture off and on, recording request timing separately from offline export time.
