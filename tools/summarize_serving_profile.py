import argparse
import hashlib
import json
from pathlib import Path

from sgl_amd_mono.common.profile_trace import merge_profiles


def main():
    parser = argparse.ArgumentParser(description="Rebuild full inference traces and operator tables from saved per-rank profiles")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("qwen", "glm"), help="default: infer from the saved capture")
    parser.add_argument("--keep-python-functions", action="store_true")
    parser.add_argument("--mono-only", action="store_true", help="rebuild the merged trace with only Monokernel-related events (fused kernels, device stages, inference/ step markers); host/frontend/client events are dropped")
    arguments = parser.parse_args()
    root = arguments.run_dir.resolve()
    directories = [root] if (root / "capture.json").exists() else [root / mode for mode in ("native", "monokernel") if (root / mode / "capture.json").exists()]
    if not directories:
        parser.error("No captured profile found")
    for directory in directories:
        capture = json.loads((directory / "capture.json").read_text())
        client_path = directory / "host/client.json"
        if not client_path.exists():
            raise FileNotFoundError(f"Missing original client timeline: {client_path}")
        clients = json.loads(client_path.read_text())
        batch_size = len(capture["inputs"])
        summary_path = directory / "summary.json"
        previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        detected = "glm" if any("amd_glm53_flash_gfx936" in state for state in capture.get("server_info_before", {}).get("internal_states", [])) else "qwen"
        model = capture.get("model", previous.get("model", detected))
        if arguments.model and arguments.model != model:
            parser.error(f"Saved profile is {model}, not --model {arguments.model}")
        if model == "glm" and arguments.mono_only:
            parser.error("--mono-only is Qwen-specific; GLM needs its full operator profile")
        trace_name = "inference.mono_only.json.gz" if arguments.mono_only else "inference.perfetto.json.gz"
        summary = merge_profiles(list((directory / "ranks").glob("*TP-*.trace.json.gz")), directory / trace_name, directory / "host", clients, expected_decode_steps=capture["output_tokens"] - 1 if batch_size == 1 else None, include_python_functions=arguments.keep_python_functions, expected_decode_token_rows=batch_size * (capture["output_tokens"] - 1), mono_only=arguments.mono_only,
                                 operator_model="glm" if model == "glm" else None,
                                 expected_token_steps=len(capture["inputs"][0]["input_ids"]) + capture["output_tokens"] - 1 if model == "glm" else None,
                                 graph_template_directory=capture.get("postprocess_graph_operator_directory") or previous.get("graph_template_directory") or next((state.get("amd_profile_ranges", {}).get("graph_operator_directory") for state in capture.get("server_info_before", {}).get("internal_states", []) if state.get("amd_profile_ranges", {}).get("graph_operator_directory")), None),
                                 progress=lambda message: print(message, flush=True))
        for key in ("shadow_state_before", "shadow_state_after", "profile_is_accuracy_acceptance", "prompt_tokens", "output_tokens", "batch_size", "model", "capture_window", "mono_audit"):
            if key in previous:
                summary[key] = previous[key]
        if capture.get("capture_window_absolute_us"):
            absolute = capture["capture_window_absolute_us"]
            summary["capture_window"] = {key: absolute[key] - summary["base_time_ns"] / 1000 for key in ("start_us", "end_us")}
        summary.update(prompt_tokens=len(capture["inputs"][0]["input_ids"]), output_tokens=capture["output_tokens"], batch_size=batch_size, profile_is_accuracy_acceptance=False)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        source = Path(__file__).resolve().parents[1] / "sgl_amd_mono/common/profile_trace.py"
        operator_source = source.with_name("operator_profile.py")
        manifest = root / "manifest.json" if (root / "manifest.json").exists() else root.parent / "manifest.json"
        (directory / "postprocess.json").write_text(json.dumps({"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "operator_source_sha256": hashlib.sha256(operator_source.read_bytes()).hexdigest(), "graph_operator_source_sha256": hashlib.sha256(source.with_name("operator_graph_profile.py").read_bytes()).hexdigest(), "model": model, "include_python_functions": arguments.keep_python_functions, "mono_only": arguments.mono_only, "capture_source_manifest": str(manifest)}, indent=2) + "\n")
        print(f"{directory.name}: {summary['total_events']} events -> {summary['trace']}", flush=True)


if __name__ == "__main__":
    main()
