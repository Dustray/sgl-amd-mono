"""Share a full Qwen TP8 cache's tensor files with its text-only model variant.

The text-only checksum plan must come from SGLang's own first-time dump of the
same checkpoint.  No weights are copied: the derived cache hard-links full-model
files and selects only the text model's tensors when loading.
"""

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path


def derive(full_dir, text_plan_path, destination):
    full_dir = Path(full_dir).resolve(strict=True)
    destination = Path(destination)
    full = json.loads((full_dir / "checksum.json").read_text())
    text = json.loads(Path(text_plan_path).read_text())
    if destination.exists():
        raise ValueError(f"destination already exists: {destination}")
    if full.get("version") != 1 or text.get("version") != 1:
        raise ValueError("unsupported presharded plan version")
    if full.get("world_size") != 8 or text.get("world_size") != 8:
        raise ValueError("both plans must have eight ranks")
    if not (full_dir / "READY").exists():
        raise ValueError("full-model cache is not ready")
    full_config = dict(full["shard_config"])
    text_config = dict(text["shard_config"])
    full_config.pop("structural_signature")
    text_config.pop("structural_signature")
    if full_config != text_config or full["shard_config"] == text["shard_config"]:
        raise ValueError("model variants do not share TP8 loader geometry")
    signature = hashlib.sha1(json.dumps(text["shard_config"], sort_keys=True).encode()).hexdigest()[:16]
    if destination.name != f"TP-8-sig-{signature}":
        raise ValueError("destination does not match SGLang's text-model signature")
    if set(full["rank_to_reads"]) != set(text["rank_to_reads"]) or set(text["rank_to_reads"]) != set(map(str, range(8))):
        raise ValueError("rank plan is incomplete")

    result = copy.deepcopy(text)
    needed = set()
    visual_count = 0
    for rank in map(str, range(8)):
        full_reads = {read["name"]: read for read in full["rank_to_reads"][rank]}
        text_reads = result["rank_to_reads"][rank]
        text_names = set()
        for read in text_reads:
            name = read["name"]
            if name in text_names or name.startswith("visual."):
                raise ValueError(f"invalid text tensor {rank}:{name}")
            text_names.add(name)
            source = full_reads.get(name)
            if source is None or (source["stored_key"], source["is_extra"]) != (read["stored_key"], read["is_extra"]):
                raise ValueError(f"tensor content differs: {rank}:{name}")
            read["filename"] = source["filename"]
            needed.add(source["filename"])
        full_extra = set(full_reads) - text_names
        if not full_extra or not all(name.startswith("visual.") for name in full_extra):
            raise ValueError(f"unexpected full-model-only tensors on rank {rank}")
        visual_count += len(full_extra)

    by_name = {item["filename"]: item for item in full["files"]}
    if len(by_name) != len(full["files"]) or not needed <= set(by_name):
        raise ValueError("full-model file index is inconsistent")
    result["files"] = [by_name[name] for name in sorted(needed)]
    destination.mkdir(parents=True)
    try:
        for name in sorted(needed):
            if Path(name).name != name or not name.endswith(".safetensor"):
                raise ValueError(f"invalid cache filename: {name}")
            os.link(full_dir / name, destination / name)
        (destination / "checksum.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        (destination / "READY").write_text(json.dumps({"plan_version": 1, "world_size": 8,
                                                       "created_at": time.time()}) + "\n")
    except Exception:
        for path in destination.iterdir():
            path.unlink()
        destination.rmdir()
        raise
    return {"files": len(needed), "visual_tensors_excluded": visual_count,
            "text_tensor_reads": sum(map(len, result["rank_to_reads"].values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--text-plan", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(derive(args.full_dir, args.text_plan, args.destination), indent=2))


if __name__ == "__main__":
    main()
