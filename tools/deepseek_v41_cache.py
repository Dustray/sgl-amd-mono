# SPDX-License-Identifier: Apache-2.0
"""Build the gfx936 DeepSeek V4.1 TP8/EP8/DP8 rank cache from the original checkpoint."""

import argparse
import json
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sgl_amd_mono.deepseek_v41.gfx936.rank_cache import MARKER, MODEL, RANKS
from tools.qwen_tp8_cache import source_identity


DEFAULT_ROOT = Path("/dev/shm/monokernel-dsv41-flash-ep8")
EXPERT = re.compile(r"\.ffn\.experts\.(\d+)\.")


def _parts(name, tensor, experts):
    role = "draft" if name.startswith("mtp.") else "target"
    match = EXPERT.search(name)
    if match:
        expert = int(match[1])
        if not 0 <= expert < experts[role]:
            raise ValueError(f"Invalid expert in {name}")
        yield role, str(expert // (experts[role] // RANKS)), tensor
    elif ".engram.embed." in name:
        rows = tensor.shape[0]
        for rank in range(RANKS):
            yield role, str(rank), tensor[rows * rank // RANKS:rows * (rank + 1) // RANKS]
    else:
        yield role, "common", tensor


def _split_file(path, directory, keys, experts):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    groups = defaultdict(dict)
    with safe_open(path, framework="pt", device="cpu") as source:
        if set(source.keys()) != keys:
            raise ValueError(f"Index disagrees with {path}")
        for name in source.offset_keys():
            for role, owner, part in _parts(name, source.get_tensor(name), experts):
                groups[role, owner][name] = part
        for (role, owner), tensors in groups.items():
            output = directory / role / owner / path.name
            save_file(tensors, output)
            with safe_open(output, framework="pt", device="cpu") as cached:
                for name, value in tensors.items():
                    actual = cached.get_tensor(name)
                    if (actual.dtype != value.dtype or actual.shape != value.shape
                            or not torch.equal(actual.reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8))):
                        raise ValueError(f"Cache data mismatch in {output}: {name}")


def _files(root):
    files = {}
    for role in ("target", "draft"):
        for owner in ("common", *map(str, range(RANKS))):
            paths = sorted((root / role / owner).glob("*.safetensors"))
            if not paths:
                raise ValueError(f"Missing {role}/{owner} in {root}")
            for path in paths:
                st = path.stat()
                files[str(path.relative_to(root))] = [st.st_ino, st.st_size, st.st_mtime_ns]
    return files


def check_cache(model_path, root):
    manifest = json.loads((root / MARKER).read_text())
    if manifest != {"version": 1, "source": source_identity(model_path), "files": _files(root)}:
        raise ValueError(f"DeepSeek cache or checkpoint changed: {root}")


def _expert_counts(model_path):
    config = json.loads((model_path / "config.json").read_text())["text_config"]
    counts = {"target": config["n_routed_experts"], "draft": config["dspark_n_routed_experts"]}
    if (config["model_type"] != "deepseek_v41_text" or config["num_hidden_layers"] != 40
            or counts["target"] != 384 or counts["draft"] <= 0 or counts["draft"] % RANKS):
        raise ValueError("Expected DeepSeek V4.1 Flash and an EP8 DSpark draft")
    return counts


def build(model_path, root, workers):
    source = source_identity(model_path)
    experts = _expert_counts(model_path)
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = defaultdict(set)
    for name, filename in index.items():
        by_file[filename].add(name)
    root.parent.mkdir(parents=True, exist_ok=True)
    required = sum(stat[1] for stat in source["shards"].values())
    if shutil.disk_usage(root.parent).free < required:
        raise RuntimeError(f"Need {required / 2**30:.2f} GiB free under {root.parent}")
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=root.name + ".") as tmp:
        directory = Path(tmp)
        for role in ("target", "draft"):
            for owner in ("common", *map(str, range(RANKS))):
                (directory / role / owner).mkdir(parents=True)
        # Start the two large host-table shards early, alongside EP files.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            names = sorted(by_file, key=lambda f: -source["shards"][f][1])
            jobs = {pool.submit(_split_file, model_path / f, directory, by_file[f], experts): f for f in names}
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                print(f"{i}/{len(jobs)} verified {jobs[job]}", flush=True)
        if source_identity(model_path) != source:
            raise RuntimeError("Source changed during cache build")
        manifest = {"version": 1, "source": source, "files": _files(directory)}
        (directory / MARKER).write_text(json.dumps(manifest) + "\n")
        directory.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.root.exists():
        build(args.model_path, args.root, args.workers)
    check_cache(args.model_path, args.root)
    print(f"Verified DeepSeek TP8/EP8/DP8 cache: {args.root}")


if __name__ == "__main__":
    main()
