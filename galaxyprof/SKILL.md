---
name: galaxyprof
description: Add or validate per-CU timing for HIP kernels on gfx936, including DeepSeek V4.1 service profiles in monokernel.
---

# galaxyprof

Inspect the actual launch path, stream, device architecture and compilation cache before editing. Use the public HIP header and the C++ example in `examples/check.hip`. Check section 6 of `DESIGN.md` for the CMake commands and installation prefix.

1. Build the library with CMake and run `galaxyprof check --device 0` on an available gfx936 device. Use `-DGALAXYPROF_SOURCES=/path/to/archives` for offline builds. The CMake files list the required filenames and checksums.
2. For a model adapter, derive from `galaxyprof::Model` and override `register_kernels`. Define one stage enum per kernel ending in `Count`. Use `registry.add<Stage>(name, title, category, {{Stage::Load, "Load"}, {Stage::Store, "Store"}})` and fill `Launch::stages` from `registry.at(name).stages`. Keep enum ordinals consistent with the device row. Provide the actual grid and block dimensions, allocate `Launch::words()` 64-bit words and include the HIP header in the build cache inputs.
3. Use `galaxyprof::begin<Profile, Stages>`, `mark_end`, `mark_start` and `end` at the existing boundaries. Keep the existing synchronization and default launch behavior. Use the same stream for the launch and the snapshot.
4. For a Python runner, link the adapter to `galaxyprof::galaxyprof_capture` and use `galaxyprof/bridge.h`. Implement `gp_start` with a `bridge::Capture` subclass that overrides `select_rows`. Return an empty optional to skip a step and zero for a participating idle peer. Implement `gp_frame` with a `bridge::Frame` containing the ordered launches. Reuse the common DLPack, snapshot and file APIs. Keep graph buffers valid for the lifetime of the graph and snapshot selected replays before the next write.
5. Run `galaxyprof example --run-dir NEW_DIRECTORY` to check generic export. For DeepSeek, build the adapter in `sgl_amd_mono/deepseek_v41/gfx936/profile_adapter` against the installed library. Set `GALAXYPROF_PREFIX` to the installation root and add its `bin` directory to `PATH`. Run `python3 tools/profile_deepseek_v41_serving.py serving --input-tokens 128 --output-tokens 16 --cu-skip 0 --cu-steps 2 --warmup 0`. Add `--graph` for graph replay. The offline command for `.gprof` is `galaxyprof-deepseek merge --run-dir DIRECTORY`. For historical DeepSeek `rank-*.pt` files use `python3 -m tools.merge_deepseek_v41_serving_profile --run-dir DIRECTORY`. Pass `--no-hipprof` to both commands for a capture without a HIP database.
6. Check the captured steps, launch order, CU placement, phase labels and clock alignment in the summary, CSV files and Perfetto trace. Compare outputs with profiling disabled. Report the tested configuration, artifact paths and unverified cases.

For unsupported hardware, stop physical CU attribution until the hardware ID decoder is verified. For kernels with missing source, report the available HIP launch coverage.
