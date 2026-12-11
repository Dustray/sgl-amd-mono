"""Read only a TP rank's safetensors slices, retaining block-FP8 weights.

weight_scale_inv is the checkpoint's *dequantization multiplier*. Despite its
name it must be multiplied, not inverted. Slice its block grid with the weight.
No SGLang packed/shuffled layout is assumed.
"""

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from .contract import GEOMETRY, ContractError

PREFIX = "model.language_model."


@dataclass(frozen=True)
class LinearWeight:
    weight: torch.Tensor
    scale: torch.Tensor | None = None

    def dequantize(self):
        w = self.weight.float()
        if self.scale is None:
            return w
        n, k = w.shape
        scale = self.scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return w * scale[:n, :k]


def pack_output_projections(weights):
    """Concatenate independent output projections without changing block scales.

    Returned views replace the original tensors, so model construction retains
    one resident weight allocation. FP8 block boundaries must remain aligned.
    """
    if not weights:
        raise ContractError("Projection packing requires at least one weight")
    first = weights[0]
    if first.weight.ndim != 2:
        raise ContractError("Projection packing requires two-dimensional weights")
    k = first.weight.shape[1]
    quantized = first.scale is not None
    for value in weights:
        if (
            value.weight.ndim != 2
            or value.weight.shape[1] != k
            or value.weight.dtype != first.weight.dtype
            or value.weight.device != first.weight.device
            or (value.scale is not None) != quantized
        ):
            raise ContractError(
                "Packed projections must share input size, dtype, device and quantization"
            )
        if quantized and (
            value.weight.dtype != torch.float8_e4m3fn
            or value.weight.shape[0] % 128
            or k % 128
            or value.scale.shape != (value.weight.shape[0] // 128, k // 128)
            or value.scale.dtype != torch.float32
            or value.scale.device != value.weight.device
        ):
            raise ContractError(
                "Packed FP8 projections require aligned 128x128 scale blocks"
            )
    if quantized:
        matrix = torch.cat(
            [value.weight.view(torch.uint8) for value in weights], dim=0
        ).view(first.weight.dtype)
        scales = torch.cat([value.scale for value in weights], dim=0)
    else:
        matrix = torch.cat([value.weight for value in weights], dim=0)
        scales = None
    packed, views, offset = LinearWeight(matrix, scales), [], 0
    for value in weights:
        n = value.weight.shape[0]
        scale = None if scales is None else scales[offset // 128 : (offset + n) // 128]
        views.append(LinearWeight(matrix[offset : offset + n], scale))
        offset += n
    return packed, tuple(views)


class Checkpoint:
    def __init__(self, path, rank=0, tp=8, cache_readers=False, read_backend="torch"):
        if tp != 8 or not 0 <= rank < tp:
            raise ContractError(
                "GLM gfx936 checkpoint loader requires rank 0..7 and TP8"
            )
        self.path = Path(path).resolve()
        self.rank, self.tp = rank, tp
        self.index = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )
        self.weight_map = self.index["weight_map"]
        self._headers = {}
        self._data_starts = {}
        self._paths = {}
        self.cache_readers = cache_readers
        self._readers = {}
        if read_backend not in ("torch", "numpy"):
            raise ContractError("Checkpoint reader must be torch or numpy")
        self.read_backend = read_backend
        self._maps = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        for reader in self._readers.values():
            reader.__exit__(None, None, None)
        self._readers.clear()
        for mapping in self._maps.values():
            mapping.close()
        self._maps.clear()

    def _file(self, name):
        try:
            filename = self.weight_map[name]
        except KeyError as error:
            raise ContractError(f"Missing checkpoint tensor {name}") from error
        if filename in self._paths:
            return self._paths[filename]
        path = (self.path / filename).resolve()
        if path.parent != self.path:
            raise ContractError(f"Shard outside checkpoint directory: {path}")
        self._paths[filename] = path
        return path

    def metadata(self, name):
        path = self._file(name)
        if path not in self._headers:
            with path.open("rb") as handle:
                raw = handle.read(8)
                if len(raw) != 8:
                    raise ContractError(f"Truncated safetensors header: {path}")
                size = struct.unpack("<Q", raw)[0]
                if size > 100_000_000:
                    raise ContractError(f"Invalid safetensors header size: {path}")
                self._headers[path] = json.loads(handle.read(size))
                self._data_starts[path] = 8 + size
        return self._headers[path][name]

    def tensor(self, name, axis=None, device="cpu"):
        shape = self.metadata(name)["shape"]
        slices = [slice(None)] * len(shape)
        if axis is not None:
            if not 0 <= axis < len(shape) or shape[axis] % self.tp:
                raise ContractError(f"Cannot shard {name} {shape} along axis {axis}")
            width = shape[axis] // self.tp
            slices[axis] = slice(self.rank * width, (self.rank + 1) * width)
        path = self._file(name)
        if self.read_backend == "numpy":
            import numpy as np

            if path not in self._maps:
                with path.open("rb") as handle:
                    self._maps[path] = mmap.mmap(
                        handle.fileno(), 0, access=mmap.ACCESS_READ
                    )
            info = self.metadata(name)
            types = {
                "F8_E4M3": (np.uint8, torch.float8_e4m3fn),
                "BF16": (np.uint16, torch.bfloat16),
                "F32": (np.float32, torch.float32),
            }
            if info["dtype"] not in types:
                raise ContractError(f"Unsupported raw checkpoint dtype {info['dtype']}")
            storage_dtype, dtype = types[info["dtype"]]
            array = np.ndarray(
                tuple(shape),
                dtype=storage_dtype,
                buffer=self._maps[path],
                offset=self._data_starts[path] + info["data_offsets"][0],
            )
            # Always own the copy, so closing the mmap cannot invalidate returned
            # tensors. NumPy handles strided byte slices without Torch's CPU
            # TensorIterator/FP8 conversion or per-tensor storage-file copies.
            owned = np.array(array[tuple(slices)], copy=True, order="C")
            return torch.from_numpy(owned).view(dtype).to(device=device)
        if self.cache_readers:
            if path not in self._readers:
                self._readers[path] = safe_open(path, framework="pt", device="cpu")
            value = self._readers[path].get_slice(name)[tuple(slices)]
        else:
            with safe_open(path, framework="pt", device="cpu") as handle:
                value = handle.get_slice(name)[tuple(slices)]
        # DTK's typed CPU FP8 copy can scalar-convert every element. Copying the
        # payload as bytes is faster and preserves NaN payloads and signed zero.
        if value.dtype == torch.float8_e4m3fn:
            return (
                value.view(torch.uint8).contiguous().to(device=device).view(value.dtype)
            )
        return value.contiguous().to(device=device)

    def linear(self, name, axis=None, device="cpu"):
        key = name + ".weight"
        info = self.metadata(key)
        if len(info["shape"]) != 2:
            raise ContractError(f"Expected a matrix: {key}")
        quantized = info["dtype"] == "F8_E4M3"
        if info["dtype"] not in ("F8_E4M3", "BF16", "F32"):
            raise ContractError(f"Unsupported weight dtype: {key} {info['dtype']}")
        if quantized:
            n, k = info["shape"]
            skey = name + ".weight_scale_inv"
            smeta = self.metadata(skey)
            if (
                smeta["shape"] != [(n + 127) // 128, (k + 127) // 128]
                or smeta["dtype"] != "F32"
            ):
                raise ContractError(f"Invalid FP8 block scales for {key}: {smeta}")
            if axis is not None and info["shape"][axis] % (self.tp * 128):
                raise ContractError(
                    f"FP8 TP slice must align to 128-element blocks: {key}"
                )
            scale = self.tensor(skey, axis, device)
        else:
            scale = None
        return LinearWeight(self.tensor(key, axis, device), scale)

    def layer(self, layer_id):
        if not 0 <= layer_id < GEOMETRY.layers:
            raise ContractError(
                "Only target layers 0..44 are supported; MTP layer 45 is separate"
            )
        return f"{PREFIX}layers.{layer_id}."

    def hc(self, layer_id, kind="attn", device="cpu"):
        if kind not in ("attn", "ffn"):
            raise ContractError("mHC kind must be attn or ffn")
        prefix = self.layer(layer_id)
        return tuple(
            self.tensor(prefix + f"hc_{kind}_{part}", device=device)
            for part in ("fn", "scale", "base")
        )

    def dense(self, layer_id, device="cpu"):
        if layer_id not in (0, 1, 2):
            raise ContractError("Dense MLP weights exist only on layers 0..2")
        prefix = self.layer(layer_id) + "mlp."
        return tuple(
            self.linear(prefix + part + "_proj", axis, device)
            for part, axis in (("gate", 0), ("up", 0), ("down", 1))
        )

    def expert(self, layer_id, expert_id, device="cpu"):
        if layer_id < 3 or not 0 <= expert_id <= GEOMETRY.experts:
            raise ContractError("Requires a MoE layer and expert 0..288 (288 = shared)")
        prefix = self.layer(layer_id) + "mlp."
        prefix += (
            "shared_experts."
            if expert_id == GEOMETRY.experts
            else f"experts.{expert_id}."
        )
        return tuple(
            self.linear(prefix + part + "_proj", axis, device)
            for part, axis in (("gate", 0), ("up", 0), ("down", 1))
        )

    def kda(self, layer_id, device="cpu"):
        if layer_id % 4 == 3:
            raise ContractError("KDA weights requested from a DSA layer")
        prefix = self.layer(layer_id) + "self_attn."
        axes = {
            "q_proj.weight": 0,
            "k_proj.weight": 0,
            "v_proj.weight": 0,
            "b_proj.weight": 0,
            "f_a_proj.weight": None,
            "f_b_proj.weight": 0,
            "g_a_proj.weight": None,
            "g_b_proj.weight": 0,
            "o_proj.weight": 1,
            "q_conv1d.weight": 0,
            "k_conv1d.weight": 0,
            "v_conv1d.weight": 0,
            "A_log": 0,
            "dt_bias": 0,
            "o_norm.weight": None,
        }
        return {
            key: self.tensor(prefix + key, axis, device) for key, axis in axes.items()
        }

    def dsa(self, layer_id, device="cpu"):
        if layer_id % 4 != 3:
            raise ContractError("DSA weights requested from a KDA layer")
        p = self.layer(layer_id) + "self_attn."
        result = {
            name: self.linear(p + name, axis, device)
            for name, axis in (
                ("q_a_proj", None),
                ("kv_a_proj_with_mqa", None),
                ("q_b_proj", 0),
                ("kv_b_proj", 0),
                ("o_proj", 1),
                ("indexer.wk", None),
                ("indexer.wq_b", None),
                ("indexer.weights_proj", None),
            )
        }
        names = (
            "q_a_layernorm.weight",
            "kv_a_layernorm.weight",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.index_kpool_compress_gate",
            "indexer.index_kpool_compress_ape",
        )
        result.update({name: self.tensor(p + name, device=device) for name in names})
        return result

    def audit(self):
        """Check every target tensor's shape/dtype/scale using headers, not payloads.

        Vision and MTP tensors remain on disk. The memory estimate is weights only,
        before allocator, runtime, KV cache and activation workspace overheads.
        """
        checked, rank_bytes = 0, 0

        def need(name, shape, dtype, axis=None):
            nonlocal checked, rank_bytes
            info = self.metadata(name)
            if info["shape"] != list(shape) or info["dtype"] != dtype:
                raise ContractError(
                    f"Unexpected checkpoint tensor {name}: {info['shape']} {info['dtype']}; "
                    f"expected {shape} {dtype}"
                )
            begin, end = info["data_offsets"]
            size = 1
            for dim in shape:
                size *= dim
            size *= {"F32": 4, "BF16": 2, "F8_E4M3": 1}[dtype]
            if end - begin != size:
                raise ContractError(f"Incorrect tensor byte extent: {name}")
            if axis is not None and shape[axis] % self.tp:
                raise ContractError(f"Non-divisible TP tensor: {name}")
            checked += 1
            rank_bytes += size if axis is None else size // self.tp

        def matrix(name, shape, dtype="BF16", axis=None):
            need(name + ".weight", shape, dtype, axis)
            if dtype == "F8_E4M3":
                if axis is not None and shape[axis] % (self.tp * 128):
                    raise ContractError(f"Non-aligned FP8 TP tensor: {name}")
                need(
                    name + ".weight_scale_inv",
                    tuple((d + 127) // 128 for d in shape),
                    "F32",
                    axis,
                )

        matrix(PREFIX + "embed_tokens", (154880, 4096), axis=0)
        matrix("lm_head", (154880, 4096), axis=0)
        need(PREFIX + "norm.weight", (4096,), "BF16")
        for layer_id in range(45):
            p = self.layer(layer_id)
            for kind in ("attn", "ffn"):
                for part, shape, dtype in (
                    ("fn", (24, 16384), "BF16"),
                    ("scale", (3,), "F32"),
                    ("base", (24,), "F32"),
                ):
                    need(p + f"hc_{kind}_{part}", shape, dtype)
            for norm in ("input_layernorm", "post_attention_layernorm"):
                matrix(p + norm, (4096,))
            if layer_id < 3:
                mlps = [(p + "mlp.", 12288)]
            else:
                matrix(p + "mlp.gate", (288, 4096))
                need(p + "mlp.gate.e_score_correction_bias", (288,), "F32")
                mlps = [(p + f"mlp.experts.{i}.", 2048) for i in range(288)]
                mlps.append((p + "mlp.shared_experts.", 2048))
            for prefix, inter in mlps:
                matrix(prefix + "gate_proj", (inter, 4096), "F8_E4M3", 0)
                matrix(prefix + "up_proj", (inter, 4096), "F8_E4M3", 0)
                matrix(prefix + "down_proj", (4096, inter), "F8_E4M3", 1)
            a = p + "self_attn."
            if layer_id % 4 != 3:
                for projection in ("q", "k", "v"):
                    matrix(a + projection + "_proj", (8192, 4096), axis=0)
                    need(a + projection + "_conv1d.weight", (8192, 1, 4), "BF16", 0)
                for kind in ("f", "g"):
                    matrix(a + kind + "_a_proj", (128, 4096))
                    matrix(a + kind + "_b_proj", (8192, 128), axis=0)
                matrix(a + "b_proj", (64, 4096), axis=0)
                matrix(a + "o_proj", (4096, 8192), axis=1)
                matrix(a + "o_norm", (128,))
                need(a + "A_log", (64,), "F32", 0)
                need(a + "dt_bias", (8192,), "F32", 0)
            else:
                matrix(a + "q_a_proj", (1536, 4096), "F8_E4M3")
                matrix(a + "kv_a_proj_with_mqa", (512, 4096), "F8_E4M3")
                matrix(a + "q_b_proj", (16384, 1536), "F8_E4M3", 0)
                matrix(a + "kv_b_proj", (32768, 512), axis=0)
                matrix(a + "o_proj", (4096, 16384), "F8_E4M3", 1)
                matrix(a + "q_a_layernorm", (1536,))
                matrix(a + "kv_a_layernorm", (512,))
                idx = a + "indexer."
                matrix(idx + "wk", (128, 4096))
                matrix(idx + "wq_b", (4096, 1536))
                matrix(idx + "weights_proj", (32, 4096))
                matrix(idx + "k_norm", (128,))
                need(idx + "k_norm.bias", (128,), "BF16")
                need(idx + "index_kpool_compress_gate", (128, 4096), "BF16")
                need(idx + "index_kpool_compress_ape", (4, 128), "BF16")
        return {
            "target_tensors_checked": checked,
            "header_shards_read": len(self._headers),
            "target_weight_bytes_per_rank": rank_bytes,
            "target_weight_gib_per_rank": rank_bytes / 2**30,
            "excluded": ["vision tower", "MTP layer 45"],
            "payload_hashes_verified": False,
        }
