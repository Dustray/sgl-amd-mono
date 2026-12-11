"""Select and validate SGLang's TP8 presharded Qwen checkpoint in /dev/shm.

The model path remains the original checkpoint.  SGLang's presharded loader
stores post-load, rank-local tensors under the two cache roots below.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


DEFAULT_ROOT = Path("/dev/shm/monokernel-qwen38-flash-next-tp8")
MARKER = "cache-manifest.json"
BUILD_SOURCE = "build-source.json"
SOURCE_FILES = ("config.json", "model.safetensors.index.json")


def source_identity(model_path):
    model_path = Path(model_path).resolve(strict=True)
    files = {}
    for name in SOURCE_FILES:
        digest = hashlib.sha256()
        with (model_path / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        files[name] = digest.hexdigest()
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    shards = {}
    for name in sorted(set(index["weight_map"].values())):
        if Path(name).name != name:
            raise ValueError(f"invalid source shard name: {name}")
        stat = (model_path / name).stat()
        shards[name] = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
    return {"model_path": str(model_path), "files": files, "shards": shards}


def loader_config(root):
    root = Path(root).resolve()
    return {
        "enable_multithread_load": True,
        "num_threads": 8,
        "presharded_path": str(root / "target"),
        "draft_presharded_path": str(root / "draft"),
        "max_file_bytes": 4 * 1024**3,
        "hash_num_threads": 2,
    }


def inspect_checkpoint(directory):
    directory = Path(directory)
    if not (directory / "READY").is_file():
        raise ValueError(f"missing READY: {directory}")
    ready = json.loads((directory / "READY").read_text())
    plan = json.loads((directory / "checksum.json").read_text())
    if ready.get("world_size") != 8 or plan.get("world_size") != 8:
        raise ValueError(f"expected eight ranks: {directory}")
    if plan.get("shard_config", {}).get("tp") != 8:
        raise ValueError(f"not a TP8 checkpoint: {directory}")
    files = []
    for entry in plan.get("files", []):
        name = entry["filename"]
        if Path(name).name != name or not name.endswith(".safetensor"):
            raise ValueError(f"invalid cache filename: {name}")
        path = directory / name
        size = path.stat().st_size
        if size < 8:
            raise ValueError(f"empty cache file: {path}")
        files.append({"name": name, "size": size})
    if not files or set(plan.get("rank_to_reads", {})) != set(map(str, range(8))):
        raise ValueError(f"incomplete cache plan: {directory}")
    has_vision = any(read["name"].startswith("visual.")
                     for reads in plan["rank_to_reads"].values() for read in reads)
    return {"directory": str(directory), "files": files, "text_only": not has_vision,
            "ready": ready, "plan_sha256": hashlib.sha256((directory / "checksum.json").read_bytes()).hexdigest()}


def scan_root(root, kind):
    directories = sorted((Path(root) / kind).glob("TP-8-sig-*/READY"))
    return [inspect_checkpoint(path.parent) for path in directories]


def build_manifest(model_path, root, require_draft):
    checkpoints = {"target": scan_root(root, "target"), "draft": scan_root(root, "draft")}
    if not checkpoints["target"] or (require_draft and not checkpoints["draft"]):
        raise ValueError("expected a complete TP8 target and, with MTP, a draft checkpoint")
    return {"version": 1, "source": source_identity(model_path),
            "loader_config": loader_config(root), "checkpoints": checkpoints,
            "has_draft": bool(checkpoints["draft"])}


def cache_ready(model_path, root, require_draft, text_only=False):
    try:
        marker = json.loads((Path(root) / MARKER).read_text())
        if marker.get("version") != 1 or marker.get("source") != source_identity(model_path):
            return False
        if marker.get("loader_config") != loader_config(root):
            return False
        if require_draft and not marker.get("has_draft"):
            return False
        for kind, checkpoints in marker["checkpoints"].items():
            for saved in checkpoints:
                current = inspect_checkpoint(saved["directory"])
                if current != saved:
                    return False
        return any(item["text_only"] == text_only for item in marker["checkpoints"]["target"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def finalize(model_path, root, require_draft):
    build_source = Path(root) / BUILD_SOURCE
    if build_source.exists() and json.loads(build_source.read_text()) != source_identity(model_path):
        raise ValueError("source checkpoint changed since TP8 cache build began")
    manifest = build_manifest(model_path, root, require_draft)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / (MARKER + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, root / MARKER)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "finalize", "status"))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--require-draft", action="store_true")
    parser.add_argument("--text-only", action="store_true", help="require a language-model-only target cache")
    parser.add_argument("--force-build", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        selected = args.force_build or cache_ready(args.model_path, args.root, args.require_draft, args.text_only)
        print("presharded" if selected else "original")
        print(json.dumps(loader_config(args.root), separators=(",", ":")))
    elif args.action == "finalize":
        print(json.dumps(finalize(args.model_path, args.root, args.require_draft), indent=2))
    else:
        print("ready" if cache_ready(args.model_path, args.root, args.require_draft, args.text_only) else "missing")


if __name__ == "__main__":
    main()
