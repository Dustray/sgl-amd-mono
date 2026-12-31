# SPDX-License-Identifier: Apache-2.0
"""Build DeepSeek V4.1 rank files with K2-ready TP8 target experts and native EP8 DSpark."""

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sgl_amd_mono.deepseek_v41.gfx936.rank_cache import MARKER, MODEL, RANKS, ROUTED_ENV, TP8_VERSION
from tools.qwen_tp8_cache import source_identity


DEFAULT_ROOT = Path("/dev/shm/monokernel-dsv41-flash-tp8")
EP8_ROOT = Path("/dev/shm/monokernel-dsv41-flash-ep8")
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


def _pack_k2(words):
    import torch

    # K2 reads the first four signed INT4 values from the high nibbles
    # and the next four from the low nibbles of each little-endian word.
    src = words.view(torch.uint8).view(*words.shape, 4)
    lo, hi = src.chunk(2, -1)
    packed = torch.empty_like(src)
    packed[..., ::2] = (lo << 4) | (hi & 15)
    packed[..., 1::2] = (lo & 240) | (hi >> 4)
    return packed.bitwise_xor_(0x88).view(torch.int32).view(words.shape)


def _save_checked(tensors, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    save_file(tensors, output)
    with safe_open(output, framework="pt", device="cpu") as cached:
        for name, value in tensors.items():
            actual = cached.get_tensor(name)
            if (actual.dtype != value.dtype or actual.shape != value.shape
                    or not torch.equal(actual.reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8))):
                raise ValueError(f"Cache data mismatch in {output}: {name}")


def _write_routed(directory, layer, tensors):
    import torch

    if len(tensors) != 384 * 3 * 3:
        raise ValueError(f"Expected 384 complete W4A8 experts in layer {layer}")
    projections = {}
    for index, rows, width in ((1, 2304, 5120), (3, 2304, 5120), (2, 5120, 2304)):
        weights, scales = [], []
        for expert in range(384):
            key = f"layers.{layer}.ffn.experts.{expert}.w{index}.weight_"
            weight, scale = tensors[key + "packed"], tensors[key + "scale"]
            if (weight.shape != (rows, width // 8) or weight.dtype != torch.int32
                    or scale.shape != (rows, 1) or scale.dtype != torch.bfloat16
                    or tensors[key + "shape"].tolist() != [rows, width]):
                raise ValueError(f"Invalid channel W4A8 projection {key}")
            weights.append(weight)
            scales.append(scale[:, 0])
        projections[index] = weights, scales
    for rank in range(RANKS):
        shard = {}
        for index, (weights, scales) in projections.items():
            # Both projections are sharded on output rows, including Down.
            n = weights[0].size(0) // RANKS
            part = slice(rank * n, (rank + 1) * n)
            shard[f"w{index}"] = _pack_k2(torch.stack([w[part] for w in weights]))
            shard[f"s{index}"] = torch.stack([s[part] for s in scales])
        _save_checked(shard, directory / "routed" / str(rank) / f"{layer}.safetensors")


def _split_file(path, directory, keys, experts, tp8):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    groups = defaultdict(dict)
    routed = defaultdict(dict)
    with safe_open(path, framework="pt", device="cpu") as source:
        if set(source.keys()) != keys:
            raise ValueError(f"Index disagrees with {path}")
        for name in source.offset_keys():
            if tp8 and name.startswith("layers.") and EXPERT.search(name):
                routed[int(name.split(".")[1])][name] = source.get_tensor(name)
                continue
            for role, owner, part in _parts(name, source.get_tensor(name), experts):
                groups[role, owner][name] = part
        for layer, tensors in routed.items():
            _write_routed(directory, layer, tensors)
        for (role, owner), tensors in groups.items():
            _save_checked(tensors, directory / role / owner / path.name)


def _files(root, tp8=False):
    files = {}
    for role in ("target", "draft"):
        for owner in ("common", *map(str, range(RANKS))):
            paths = sorted((root / role / owner).glob("*.safetensors"))
            if not paths:
                raise ValueError(f"Missing {role}/{owner} in {root}")
            for path in paths:
                st = path.stat()
                files[str(path.relative_to(root))] = [st.st_ino, st.st_size, st.st_mtime_ns]
    if tp8:
        for rank in range(RANKS):
            for layer in range(40):
                name = f"routed/{rank}/{layer}.safetensors"
                st = (root / name).stat()
                files[name] = [st.st_ino, st.st_size, st.st_mtime_ns]
    return files


def check_cache(model_path, root, *, tp8=None):
    manifest = json.loads((root / MARKER).read_text())
    version = manifest["version"]
    direct = version == TP8_VERSION
    if version not in (1, TP8_VERSION) or (tp8 is not None and direct != tp8):
        raise ValueError(f"DeepSeek cache layout does not match the requested expert mode: {root}")
    if manifest != {"version": version, "source": source_identity(model_path), "files": _files(root, direct)}:
        raise ValueError(f"DeepSeek cache or checkpoint changed: {root}")


def resolve_cache(model_path, root):
    tp8 = os.environ.get(ROUTED_ENV) == "1"
    if root is None:
        root = DEFAULT_ROOT if tp8 else EP8_ROOT
        if model_path.resolve() != MODEL.resolve() or not root.is_dir():
            return ""
    check_cache(model_path, root, tp8=tp8)
    return str(root.resolve())


def _expert_counts(model_path):
    config = json.loads((model_path / "config.json").read_text())["text_config"]
    counts = {"target": config["n_routed_experts"], "draft": config["dspark_n_routed_experts"]}
    if (config["model_type"] != "deepseek_v41_text" or config["num_hidden_layers"] != 40
            or counts["target"] != 384 or counts["draft"] <= 0 or counts["draft"] % RANKS):
        raise ValueError("Expected DeepSeek V4.1 Flash and an EP8 DSpark draft")
    return counts


def build(model_path, root, workers, *, tp8=True):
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
        if tp8:
            for rank in range(RANKS):
                (directory / "routed" / str(rank)).mkdir(parents=True)
        # Start the two large host-table shards early, alongside expert files.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            names = sorted(by_file, key=lambda f: -source["shards"][f][1])
            jobs = {pool.submit(_split_file, model_path / f, directory, by_file[f], experts, tp8): f for f in names}
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                print(f"{i}/{len(jobs)} verified {jobs[job]}", flush=True)
        if source_identity(model_path) != source:
            raise RuntimeError("Source changed during cache build")
        manifest = {"version": TP8_VERSION if tp8 else 1, "source": source, "files": _files(directory, tp8)}
        (directory / MARKER).write_text(json.dumps(manifest) + "\n")
        directory.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--ep8", action="store_true", help="keep target experts in native EP8 format")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root or (EP8_ROOT if args.ep8 else DEFAULT_ROOT)
    if not root.exists():
        build(args.model_path, root, args.workers, tp8=not args.ep8)
    check_cache(args.model_path, root, tp8=not args.ep8)
    print(f"Verified DeepSeek {'EP8' if args.ep8 else 'TP8'} cache: {root}")


if __name__ == "__main__":
    main()
