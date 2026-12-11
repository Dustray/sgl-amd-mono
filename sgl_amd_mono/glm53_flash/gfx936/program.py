"""Lazy HIP compilation and checked component launches; compile-only needs no GPU."""

import ctypes
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from .contract import ContractError


class KDAArguments(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "qkv",
            "beta",
            "forget",
            "gate",
            "conv_weight",
            "a_log",
            "dt_bias",
            "norm_weight",
            "conv",
            "state",
            "output",
        )
    ] + [("heads", ctypes.c_int)]


def build(cache_dir=None, unit="kernel.cpp"):
    if unit not in ("kernel.cpp", "dsa.cpp"):
        raise ContractError("Unknown GLM gfx936 translation unit")
    directory = Path(__file__).parent
    sources = {
        name: (directory / name).read_bytes()
        for name in (
            ("kernel.cpp",) if unit == "kernel.cpp" else ("kernel.cpp", "dsa.cpp")
        )
    }
    compiler = "/opt/dtk/bin/hipcc"
    version = subprocess.check_output([compiler, "--version"], text=True)
    flags = [
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "--offload-arch=gfx936",
        "-ffp-contract=off",
    ]
    contents = b"".join(sources.values())
    digest = hashlib.sha256(
        unit.encode() + contents + version.encode() + json.dumps(flags).encode()
    ).hexdigest()
    root = Path(
        cache_dir
        or os.environ.get(
            "SGLANG_AMD_GLM53_FLASH_REPORT_DIR", "monokernel_reports/glm53_flash_gfx936"
        )
    )
    cache = root.resolve() / "codegen" / digest[:24]
    cache.mkdir(parents=True, exist_ok=True)
    binary, manifest_path = cache / "glm53_flash.so", cache / "manifest.json"
    with (cache / "compile.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest_path.is_file():
            for name, content in sources.items():
                (cache / name).write_bytes(content)
            frozen = cache / unit
            command = [compiler, *flags, str(frozen), "-o", str(binary)]
            with (cache / "compile.log").open("w") as log:
                result = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=240
                )
            if result.returncode:
                raise ContractError(
                    f"GLM gfx936 HIP compilation failed: {cache / 'compile.log'}"
                )
            manifest = {
                "source_sha256": hashlib.sha256(contents).hexdigest(),
                "sources_sha256": {
                    name: hashlib.sha256(content).hexdigest()
                    for name, content in sources.items()
                },
                "compiler_version": version,
                "command": command,
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            }
            temporary = manifest_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if (
            not binary.is_file()
            or hashlib.sha256(binary.read_bytes()).hexdigest()
            != manifest["binary_sha256"]
        ):
            raise ContractError(f"GLM gfx936 cached binary hash mismatch: {binary}")
    return binary, manifest


def check_fp8_codec(binary):
    """Exhaustive host-only codec check, including E4M3FN subnormals/NaNs/-0."""
    library = ctypes.CDLL(str(binary))
    library.glm_fp8_decode_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    library.glm_fp8_decode_host.restype = None
    values = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    expected = values.view(torch.float8_e4m3fn).float()
    actual = torch.empty(256, dtype=torch.float32)
    library.glm_fp8_decode_host(values.data_ptr(), actual.data_ptr(), 256)
    finite = ~torch.isnan(expected)
    if (
        not torch.equal(torch.isnan(actual), torch.isnan(expected))
        or not torch.equal(actual[finite], expected[finite])
        or not torch.equal(
            torch.signbit(actual[finite]), torch.signbit(expected[finite])
        )
    ):
        raise ContractError("GLM gfx936 E4M3FN codec differs from PyTorch")
    # Every rounding midpoint, its float32 neighbours, signed zeros, subnormals,
    # and random values. Clamp before PyTorch's non-saturating cast, as the kernel does.
    positive = expected[:127]
    midpoint = (positive[:-1] + positive[1:]) * 0.5
    probes = torch.cat(
        (
            positive,
            midpoint,
            torch.nextafter(midpoint, torch.full_like(midpoint, -torch.inf)),
            torch.nextafter(midpoint, torch.full_like(midpoint, torch.inf)),
        )
    )
    probes = torch.cat((probes, -probes, torch.linspace(-500, 500, 10001))).contiguous()
    encoded = torch.empty(probes.numel(), dtype=torch.uint8)
    library.glm_fp8_encode_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    library.glm_fp8_encode_host.restype = None
    library.glm_fp8_encode_host(probes.data_ptr(), encoded.data_ptr(), probes.numel())
    if not torch.equal(
        encoded, probes.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    ):
        raise ContractError(
            "GLM gfx936 E4M3FN encoder differs from PyTorch at a rounding boundary"
        )
    return {
        "byte_patterns_checked": 256,
        "finite_values_bit_equal": True,
        "nan_masks_equal": True,
        "signed_zero_preserved": True,
        "encode_probes_checked": probes.numel(),
    }


class Program:
    def __init__(
        self, device, cache_dir=None, unit="kernel.cpp", activation_quantization="bf16"
    ):
        if activation_quantization not in ("bf16", "fp8"):
            raise ContractError("Activation quantization must be bf16 or fp8")
        self.activation_quantization = activation_quantization
        policy = os.environ.get("SGLANG_AMD_GLM53_KERNEL_POLICY", "optimized")
        if policy not in ("reference", "optimized"):
            raise ContractError("GLM kernel policy must be reference or optimized")
        self.optimized = policy == "optimized"
        self.kda_split_tile = int(
            os.environ.get("SGLANG_AMD_GLM53_KDA_VALUE_TILE", "0")
        )
        if self.kda_split_tile not in (0, 4, 8, 16):
            raise ContractError("GLM KDA value tile must be 0, 4, 8 or 16")
        self.hc_prefetch = int(os.environ.get("SGLANG_AMD_GLM53_HC_PREFETCH", "16"))
        if self.hc_prefetch not in (8, 16, 32, 64):
            raise ContractError("GLM HC prefetch must be 8, 16, 32 or 64")
        self.moe_packed_weights = (
            self.optimized
            and os.environ.get("SGLANG_AMD_GLM53_PACK_MOE_WEIGHTS", "0") == "1"
        )
        self.router_fused_bias = (
            self.optimized
            and os.environ.get("SGLANG_AMD_GLM53_ROUTER_FUSED_BIAS", "0") == "1"
        )
        self.router_fused_sigmoid = (
            self.optimized
            and os.environ.get("SGLANG_AMD_GLM53_ROUTER_FUSED_SIGMOID", "0") == "1"
        )
        self.fused_rms = os.environ.get("SGLANG_AMD_GLM53_FUSED_RMS", "1") == "1"
        self.fused_swiglu = os.environ.get("SGLANG_AMD_GLM53_FUSED_SWIGLU", "1") == "1"
        self.verify_fusions = (
            os.environ.get("SGLANG_AMD_GLM53_VERIFY_FUSIONS", "0") == "1"
        )
        self.fp8_output_tile = int(
            os.environ.get("SGLANG_AMD_GLM53_FP8_OUTPUT_TILE", "4")
        )
        if self.fp8_output_tile not in (1, 4):
            raise ContractError("GLM FP8 output tile must be 1 or 4")
        self.moe_fp8_lut = os.environ.get("SGLANG_AMD_GLM53_MOE_FP8_LUT", "1") == "1"
        self.moe_tile = int(os.environ.get("SGLANG_AMD_GLM53_MOE_TILE", "4"))
        if self.moe_tile not in (1, 4):
            raise ContractError("GLM expert output tile must be 1 or 4")
        device = torch.device(device)
        if device.type != "cuda":
            raise ContractError("GLM HIP components require a gfx936 GPU")
        self.device = torch.device(
            "cuda",
            torch.cuda.current_device() if device.index is None else device.index,
        )
        properties = torch.cuda.get_device_properties(self.device)
        if (
            properties.gcnArchName.split(":")[0] != "gfx936"
            or properties.multi_processor_count != 80
        ):
            raise ContractError("GLM gfx936 components require gfx936 with 80 CUs")
        binary, self.manifest = build(cache_dir, unit)
        self.library = ctypes.CDLL(str(binary))
        self.swiglu_table = None
        if self.optimized and self.fused_swiglu:
            # All BF16 gate bit patterns have a fixed float32 SILU result.
            codes = (
                torch.arange(65536, device=self.device, dtype=torch.int32)
                .to(torch.int16)
                .view(torch.bfloat16)
            )
            self.swiglu_table = torch.nn.functional.silu(codes.float().clamp(max=10.0))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        signatures = {
            "glm_linear": [ptr] * 4 + [integer] * 3 + [ptr],
            "glm_quantize_activation": [ptr] * 3 + [integer] * 2 + [ptr],
            "glm_linear_fp8_input": [ptr] * 5 + [integer] * 3 + [ptr],
            "glm_linear_fp8_input_tiled": [ptr] * 5 + [integer] * 3 + [ptr],
            "glm_hc_pre": [ptr] * 7 + [integer, ptr],
            "glm_hc_post": [ptr] * 5 + [integer, ptr],
            "glm_hc_pre_fast": [ptr] * 8 + [integer, ptr],
            "glm_hc_pre_exact": [ptr] * 8 + [integer, ptr],
            "glm_hc_pre_prefetch": [ptr] * 8 + [integer] * 2 + [ptr],
            "glm_hc_post_fast": [ptr] * 5 + [integer, ptr],
            "glm_kda": [ctypes.POINTER(KDAArguments), integer, ptr],
            "glm_kda_split": [
                ctypes.POINTER(KDAArguments),
                ptr,
                ptr,
                integer,
                integer,
                ptr,
            ],
            "glm_moe_gate_up": [ptr] * 9 + [integer, ptr],
            "glm_moe_down": [ptr] * 7 + [integer, ptr],
            "glm_moe_gate_up_lut": [ptr] * 9 + [integer, ptr],
            "glm_moe_down_lut": [ptr] * 7 + [integer, ptr],
            "glm_moe_gate_up_packed": [ptr] * 10,
            "glm_moe_down_packed": [ptr] * 8,
            "glm_moe_combine": [ptr] * 4,
            "glm_top8": [ptr] * 2 + [integer, ptr],
            "glm_top8_biased": [ptr] * 3 + [integer, ptr],
            "glm_top8_logits_biased": [ptr] * 3 + [integer, ptr],
            "glm_routing_weights": [ptr] * 3 + [integer, ptr],
            "glm_routing_weights_logits": [ptr] * 3 + [integer, ptr],
            "glm_rms_norm_exact": [ptr] * 3 + [integer, ptr],
            "glm_swiglu_exact": [ptr] * 3 + [integer, ptr],
            "glm_swiglu_lookup": [ptr] * 4 + [integer, ptr],
        }
        for name, signature in signatures.items():
            function = getattr(self.library, name)
            function.argtypes, function.restype = signature, integer
        self.library.glm_kda_abi_bytes.argtypes = []
        self.library.glm_kda_abi_bytes.restype = integer
        if self.library.glm_kda_abi_bytes() != ctypes.sizeof(KDAArguments):
            raise ContractError("GLM gfx936 KDA argument ABI mismatch")

    def _need(self, tensor, shape, dtype=torch.bfloat16):
        if (
            tensor.device != self.device
            or tensor.dtype != dtype
            or tuple(tensor.shape) != tuple(shape)
            or not tensor.is_contiguous()
        ):
            raise ContractError(
                f"Expected contiguous {self.device} {dtype} {tuple(shape)}, "
                f"got {tensor.device} {tensor.dtype} {tuple(tensor.shape)}"
            )

    @staticmethod
    def _rows(rows):
        if not 1 <= rows <= 8:
            raise ContractError("GLM gfx936 component launches support 1..8 rows")

    def _call(self, function, *args):
        with torch.cuda.device(self.device):
            status = function(*args, torch.cuda.current_stream(self.device).cuda_stream)
        if status:
            raise ContractError(
                f"GLM gfx936 HIP status={status}; stateful launches cannot fall back"
            )

    def quantize_activation(self, x):
        if x.ndim != 2 or x.shape[1] < 128 or x.shape[1] % 128:
            raise ContractError(
                "FP8 activations require [rows,k] with k divisible by 128"
            )
        rows, k = x.shape
        self._rows(rows)
        self._need(x, (rows, k))
        quantized = torch.empty((rows, k), dtype=torch.uint8, device=self.device)
        scales = torch.empty((rows, k // 128), dtype=torch.float32, device=self.device)
        self._call(
            self.library.glm_quantize_activation,
            x.data_ptr(),
            quantized.data_ptr(),
            scales.data_ptr(),
            rows,
            k,
        )
        return quantized, scales

    def linear(self, x, weight):
        if x.ndim != 2 or weight.weight.ndim != 2:
            raise ContractError("Linear requires 2-D activations and weights")
        rows, k = x.shape
        n, wk = weight.weight.shape
        self._rows(rows)
        if wk != k or n < 1 or k < 1:
            raise ContractError("Linear input and weight dimensions differ")
        self._need(x, (rows, k))
        if weight.scale is None:
            self._need(weight.weight, (n, k))
        else:
            self._need(weight.weight, (n, k), torch.float8_e4m3fn)
            self._need(
                weight.scale, ((n + 127) // 128, (k + 127) // 128), torch.float32
            )
        output = torch.empty((rows, n), dtype=x.dtype, device=self.device)
        if weight.scale is not None and self.activation_quantization == "fp8":
            quantized, scales = self.quantize_activation(x)
            self._call(
                (
                    self.library.glm_linear_fp8_input_tiled
                    if self.optimized
                    and self.fp8_output_tile == 4
                    and n >= 1024
                    and n % 4 == 0
                    and (rows * n >= 4096 or k <= 512)
                    else self.library.glm_linear_fp8_input
                ),
                quantized.data_ptr(),
                scales.data_ptr(),
                weight.weight.data_ptr(),
                weight.scale.data_ptr(),
                output.data_ptr(),
                rows,
                n,
                k,
            )
            return output
        self._call(
            self.library.glm_linear,
            x.data_ptr(),
            weight.weight.data_ptr(),
            None if weight.scale is None else weight.scale.data_ptr(),
            output.data_ptr(),
            rows,
            n,
            k,
        )
        return output

    def top8(self, scores):
        rows = scores.shape[0]
        self._rows(rows)
        self._need(scores, (rows, 288), torch.float32)
        selected = torch.empty((rows, 8), dtype=torch.int64, device=self.device)
        self._call(self.library.glm_top8, scores.data_ptr(), selected.data_ptr(), rows)
        return selected

    def top8_biased(self, probabilities, bias):
        rows = probabilities.shape[0]
        self._rows(rows)
        self._need(probabilities, (rows, 288), torch.float32)
        self._need(bias, (288,), torch.float32)
        selected = torch.empty((rows, 8), dtype=torch.int64, device=self.device)
        self._call(
            self.library.glm_top8_biased,
            probabilities.data_ptr(),
            bias.data_ptr(),
            selected.data_ptr(),
            rows,
        )
        return selected

    def top8_logits_biased(self, logits, bias):
        rows = logits.shape[0]
        self._rows(rows)
        self._need(logits, (rows, 288), torch.float32)
        self._need(bias, (288,), torch.float32)
        selected = torch.empty((rows, 8), dtype=torch.int64, device=self.device)
        self._call(
            self.library.glm_top8_logits_biased,
            logits.data_ptr(),
            bias.data_ptr(),
            selected.data_ptr(),
            rows,
        )
        return selected

    def rms_norm(self, x, weight):
        from .reference import rms_norm

        if (
            not self.optimized
            or not self.fused_rms
            or x.shape[0] != 1
            or x.shape[1] not in (128, 512, 1536, 4096)
        ):
            return rms_norm(x, weight)
        width = x.shape[1]
        self._need(x, (1, width))
        self._need(weight, (width,))
        output = torch.empty_like(x)
        self._call(
            self.library.glm_rms_norm_exact,
            x.data_ptr(),
            weight.data_ptr(),
            output.data_ptr(),
            width,
        )
        self._check_fusion("rms", output, rms_norm, x, weight)
        return output

    def routing_weights(self, probabilities, indices):
        rows = probabilities.shape[0]
        self._rows(rows)
        self._need(probabilities, (rows, 288), torch.float32)
        self._need(indices, (rows, 8), torch.int64)
        output = torch.empty((rows, 8), dtype=torch.float32, device=self.device)
        self._call(
            self.library.glm_routing_weights,
            probabilities.data_ptr(),
            indices.data_ptr(),
            output.data_ptr(),
            rows,
        )
        return output

    def routing_weights_logits(self, logits, indices):
        rows = logits.shape[0]
        self._rows(rows)
        self._need(logits, (rows, 288), torch.float32)
        self._need(indices, (rows, 8), torch.int64)
        output = torch.empty((rows, 8), dtype=torch.float32, device=self.device)
        self._call(
            self.library.glm_routing_weights_logits,
            logits.data_ptr(),
            indices.data_ptr(),
            output.data_ptr(),
            rows,
        )
        return output

    def swiglu(self, gate, up):
        from .reference import swiglu

        if not self.optimized or not self.fused_swiglu:
            return swiglu(gate, up)
        self._need(gate, gate.shape)
        self._need(up, gate.shape)
        output = torch.empty_like(gate)
        self._call(
            self.library.glm_swiglu_lookup,
            gate.data_ptr(),
            up.data_ptr(),
            output.data_ptr(),
            self.swiglu_table.data_ptr(),
            gate.numel(),
        )
        self._check_fusion("swiglu", output, swiglu, gate, up)
        return output

    def _check_fusion(self, name, actual, reference, *inputs):
        if (
            not self.verify_fusions
            or torch.cuda.is_current_stream_capturing()
            or getattr(self, "profile_capture_active", False)
        ):
            return
        expected = reference(*inputs)
        if not torch.equal(actual, expected):
            directory = Path(self.manifest["command"][-1]).parents[2]
            path = directory / f"failed-fusion-{name}-{self.device.index}.pt"
            torch.save(
                {
                    "inputs": [x.cpu() for x in inputs],
                    "actual": actual.cpu(),
                    "expected": expected.cpu(),
                },
                path,
            )
            raise ContractError(f"Fused {name} differs from torch; saved {path}")

    def grouped_moe(
        self,
        x,
        weights,
        scales,
        indices,
        routing_weights,
        return_details=False,
        packed_weights=False,
    ):
        from .profiling import scope

        if self.activation_quantization != "fp8":
            raise ContractError("Grouped GLM experts require dynamic FP8 activations")
        self._need(x, (1, 4096))
        self._need(indices, (1, 8), torch.int64)
        self._need(routing_weights, (1, 8), torch.float32)
        if len(weights) != 3 or len(scales) != 3:
            raise ContractError(
                "Grouped GLM experts require gate/up/down weights and scales"
            )
        for w, s, shape in zip(
            weights, scales, ((289, 256, 4096), (289, 256, 4096), (289, 4096, 256))
        ):
            self._need(w, shape, torch.float8_e4m3fn)
            self._need(s, (shape[0], shape[1] // 128, shape[2] // 128), torch.float32)
        quantized, quant_scales = self.quantize_activation(x)
        gates = torch.empty((9, 256), dtype=x.dtype, device=self.device)
        ups = torch.empty_like(gates)
        with scope(self, "glm/moe/gate_up"):
            self._call(
                self.library.glm_moe_gate_up_packed
                if packed_weights
                else self.library.glm_moe_gate_up_lut
                if self.moe_fp8_lut
                else self.library.glm_moe_gate_up,
                *(
                    t.data_ptr()
                    for t in (
                        quantized,
                        quant_scales,
                        weights[0],
                        scales[0],
                        weights[1],
                        scales[1],
                        indices,
                        gates,
                        ups,
                    )
                ),
                *(() if packed_weights else (self.moe_tile,)),
            )
        with scope(self, "glm/moe/swiglu"):
            activated = self.swiglu(gates, ups)
        down = torch.empty((9, 4096), dtype=x.dtype, device=self.device)
        down_quant = torch.empty((9, 256), dtype=torch.uint8, device=self.device)
        down_scales = torch.empty((9, 2), dtype=torch.float32, device=self.device)
        with scope(self, "glm/moe/down"):
            self._call(
                self.library.glm_moe_down_packed
                if packed_weights
                else self.library.glm_moe_down_lut
                if self.moe_fp8_lut
                else self.library.glm_moe_down,
                *(
                    t.data_ptr()
                    for t in (
                        activated,
                        weights[2],
                        scales[2],
                        indices,
                        down,
                        down_quant,
                        down_scales,
                    )
                ),
                *(() if packed_weights else (self.moe_tile,)),
            )
        result = torch.empty_like(x)
        with scope(self, "glm/moe/combine"):
            self._call(
                self.library.glm_moe_combine,
                down.data_ptr(),
                routing_weights.data_ptr(),
                result.data_ptr(),
            )
        if return_details:
            return result, {
                "gate": gates,
                "up": ups,
                "activated": activated,
                "down": down,
                "down_quantized": down_quant,
                "down_scales": down_scales,
            }
        return result

    def hc_pre(self, x, fn, scale, base):
        rows = x.shape[0]
        self._rows(rows)
        for tensor, shape, dtype in (
            (x, (rows, 4, 4096), torch.bfloat16),
            (fn, (24, 16384), torch.bfloat16),
            (scale, (3,), torch.float32),
            (base, (24,), torch.float32),
        ):
            self._need(tensor, shape, dtype)
        mixed = torch.empty((rows, 4096), dtype=x.dtype, device=self.device)
        post = torch.empty((rows, 4), dtype=torch.float32, device=self.device)
        comb = torch.empty((rows, 4, 4), dtype=torch.float32, device=self.device)
        pointers = [t.data_ptr() for t in (x, fn, scale, base, mixed, post, comb)]
        if self.optimized:
            scratch = torch.empty((rows, 104), dtype=torch.float32, device=self.device)
            self._call(
                self.library.glm_hc_pre_prefetch,
                *pointers,
                scratch.data_ptr(),
                rows,
                self.hc_prefetch,
            )
        else:
            self._call(self.library.glm_hc_pre, *pointers, rows)
        return mixed, post, comb

    def hc_post(self, y, residual, post, comb):
        rows = y.shape[0]
        self._rows(rows)
        for tensor, shape, dtype in (
            (y, (rows, 4096), torch.bfloat16),
            (residual, (rows, 4, 4096), torch.bfloat16),
            (post, (rows, 4), torch.float32),
            (comb, (rows, 4, 4), torch.float32),
        ):
            self._need(tensor, shape, dtype)
        output = torch.empty_like(residual)
        self._call(
            self.library.glm_hc_post_fast
            if self.optimized
            else self.library.glm_hc_post,
            *(t.data_ptr() for t in (y, residual, post, comb, output)),
            rows,
        )
        return output

    def kda_step(
        self,
        qkv,
        beta,
        forget,
        gate,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        conv,
        state,
    ):
        rows, heads = qkv.shape[0], 8
        self._rows(rows)
        tensors = (
            qkv,
            beta,
            forget,
            gate,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            conv,
            state,
        )
        shapes = (
            (rows, 3, heads, 128),
            (rows, heads),
            (rows, heads, 128),
            (rows, heads, 128),
            (3, heads, 128, 4),
            (heads,),
            (heads, 128),
            (128,),
            (rows, 3, heads, 128, 3),
            (rows, heads, 128, 128),
        )
        for i, (tensor, shape) in enumerate(zip(tensors, shapes)):
            self._need(
                tensor, shape, torch.float32 if i in (5, 6, 9) else torch.bfloat16
            )
        output = torch.empty_like(gate)
        arguments = KDAArguments(*(t.data_ptr() for t in (*tensors, output)), heads)
        if self.optimized and self.kda_split_tile:
            prepared = torch.empty(
                (rows, heads, 513), dtype=torch.float32, device=self.device
            )
            core = torch.empty(
                (rows, heads, 128), dtype=torch.float32, device=self.device
            )
            self._call(
                self.library.glm_kda_split,
                ctypes.byref(arguments),
                prepared.data_ptr(),
                core.data_ptr(),
                rows,
                self.kda_split_tile,
            )
        else:
            self._call(self.library.glm_kda, ctypes.byref(arguments), rows)
        return output
