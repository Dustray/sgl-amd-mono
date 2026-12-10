from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import time

import torch

from .geometry import MAX_ROWS


logger = logging.getLogger(__name__)

_HIP_LIBRARIES = {
    "kernel.cpp": ("", "flash_next.so", "HIP"),
    "gdn.cpp": ("gdn-", "gdn.so", "GDN"),
    "ple.cpp": ("ple-", "ple.so", "PLE"),
    "qsa.cpp": ("qsa-", "qsa.so", "QSA"),
    "decode_io.cpp": ("io-", "io.so", "Decode IO"),
}


class FlashContractError(RuntimeError):
    pass


class SyncArguments(ctypes.Structure):
    _fields_ = [("peers", ctypes.c_void_p * 8), ("state", ctypes.c_void_p), ("rank", ctypes.c_int64), ("timeout_ticks", ctypes.c_int64)]


class MixArguments(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "input", "norm_weight", "down_weight", "up_weight", "normalized", "lowrank", "gates", "partials", "output", "synchronization", "executions",
    )] + [("rows", ctypes.c_int64), ("timeout_ticks", ctypes.c_int64)]


class PostArguments(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "attention", "residual", "normalized_residual", "attention_inject", "norm_weight", "mix_down", "mix_up", "mlp_inject", "router_weight", "shared_gate_weight", "expert_gate_up", "expert_down", "shared_gate_up", "shared_down", "reduced_attention", "post_attention", "normalized", "lowrank", "gates", "partials", "mixed", "router_logits", "top_ids", "top_weights", "inject_gates", "projected", "activated", "expert_output", "local_moe", "reduced_moe", "output", "executions",
    )] + [("sync", SyncArguments), ("rows", ctypes.c_int64)]


def require_tensor(tensor, shape, dtype=torch.bfloat16, device=None):
    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype or tensor.device.type != "cuda" or not tensor.is_contiguous():
        raise FlashContractError(f"Expected contiguous GPU {dtype} tensor {shape}, got {tensor.shape} {tensor.dtype} {tensor.device} strides={tensor.stride()}")
    if device is not None and tensor.device != device:
        raise FlashContractError(f"Tensor device {tensor.device} differs from {device}")


def extra_hipcc_flags():
    """Extra hipcc flags for every kernel build, from SGLANG_AMD_FLASH_HIPCC_FLAGS.

    For A/B-ing a rounding switch across a serving run without editing source, e.g.
    ``-DFLASH_NORMALIZE_FOLDED`` or ``-DFLASH_ROUTER_GUARD_DISABLE``. Every program must apply
    these and fold them into its cache digest: ``gdn.cpp``/``qsa.cpp``/``ple.cpp``/``decode_io.cpp``
    each ``#include`` kernel.cpp, so a flag that changes a shared device function (normalize is in
    all five) would otherwise take effect in only one of the five .so files and produce a build that
    matches no real configuration.
    """
    return shlex.split(os.environ.get("SGLANG_AMD_FLASH_HIPCC_FLAGS", ""))


def compile_hip_library(compiler, source, binary, extra_flags, *, name):
    command = [
        compiler, "-O3", "-std=c++17", "-fPIC", "-shared", "--offload-arch=gfx936",
        "-ffp-contract=off", *extra_flags, str(source), "-o", str(binary),
    ]
    log_path = binary.with_name("compile.log")
    logger.info("AMD_FLASH_TP8 Compiling %s -> %s", source.name, binary.name)
    start = time.monotonic()
    with log_path.open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
    if result.returncode:
        raise FlashContractError(f"{name} compilation failed: {log_path}")
    logger.info("AMD_FLASH_TP8 Compiled %s in %.2f s", binary.name, time.monotonic() - start)
    return command


def build_hip_library(unit, *, qwen4_hc=False):
    prefix, binary_name, name = _HIP_LIBRARIES[unit]
    source_names = (unit, "kernel.cpp") if prefix else (unit,)
    sources = {source: Path(__file__).with_name(source).read_bytes() for source in source_names}
    compiler = "/opt/dtk/bin/hipcc"
    version = subprocess.check_output([compiler, "--version"], text=True)
    extra_flags = extra_hipcc_flags()
    if qwen4_hc:
        component = {"kernel.cpp": "hc", "gdn.cpp": "gdn", "ple.cpp": "ple", "qsa.cpp": "qsa", "decode_io.cpp": "io"}[unit]
        prefix, binary_name, name = f"qwen4-{component}-", f"qwen4_{component}.so", f"Qwen4 {component.upper()}"
        extra_flags.append("-DFLASH_QWEN4_HC")
    digest = hashlib.sha256(
        b"".join(sources.values()) + version.encode() + torch.__version__.encode() + " ".join(extra_flags).encode()
    ).hexdigest()
    root = Path(os.environ.get("SGLANG_AMD_FLASH_REPORT_DIR", "monokernel_reports/flash_next_tp8")).resolve()
    cache = root / "codegen" / (prefix + digest[:24])
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / binary_name
    manifest_path = cache / "manifest.json"
    with (cache / "compile.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest_path.exists():
            for source, content in sources.items():
                (cache / source).write_bytes(content)
            command = compile_hip_library(compiler, cache / unit, binary, extra_flags, name=name)
            source_hashes = {source: hashlib.sha256(content).hexdigest() for source, content in sources.items()}
            manifest = {
                "source_sha256": source_hashes if prefix else source_hashes[unit],
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "command": command,
            }
            if unit == "kernel.cpp":
                manifest.update(torch=torch.__version__, compiler=version, blocks=80, threads=256, cooperative=True)
            temporary = manifest_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if not binary.is_file() or hashlib.sha256(binary.read_bytes()).hexdigest() != manifest["binary_sha256"]:
        raise FlashContractError(f"{name} binary hash mismatch: {binary}")
    return binary, manifest


def build_hip_libraries():
    workers = min(len(_HIP_LIBRARIES), len(os.sched_getaffinity(0)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        builds = [pool.submit(build_hip_library, unit) for unit in _HIP_LIBRARIES]
        for build in builds:
            build.result()


class HIPProgram:
    _instances = {}

    @classmethod
    def get(cls, device, *, qwen4_hc=False):
        device = torch.device(device)
        key = (device, qwen4_hc)
        if key not in cls._instances:
            cls._instances[key] = cls(device, qwen4_hc=qwen4_hc)
        return cls._instances[key]

    def __init__(self, device, *, qwen4_hc=False):
        self.device = device
        properties = torch.cuda.get_device_properties(device)
        if properties.gcnArchName.split(":")[0] != "gfx936" or properties.multi_processor_count != 80:
            raise FlashContractError("Flash-Next backend requires gfx936 with 80 CUs")
        binary, self.manifest = build_hip_library("kernel.cpp", qwen4_hc=qwen4_hc)
        self.cache = binary.parent
        self.library = ctypes.CDLL(str(binary))
        self.library.flash_info.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        self.library.flash_mix.argtypes = [ctypes.POINTER(MixArguments), ctypes.c_void_p]
        self.library.flash_allocate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.library.flash_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.library.flash_close.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.library.flash_snapshot.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        self.library.flash_reduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(SyncArguments), ctypes.c_void_p]
        self.library.flash_post.argtypes = [ctypes.POINTER(PostArguments), ctypes.c_void_p]
        if not qwen4_hc:
            self.library.flash_reduce_pair.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(SyncArguments), ctypes.c_void_p]
            self.library.flash_router_guard_counters.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
        information = (ctypes.c_int64 * 9)()
        with torch.cuda.device(device):
            self.check(self.library.flash_info(information))
        self.information = dict(zip(("mix_abi_bytes", "post_abi_bytes", "sync_abi_bytes", "peer_bytes", "cooperative", "compute_units", "mix_occupancy", "post_occupancy", "clock_khz"), information))
        if list(information[:3]) != [ctypes.sizeof(MixArguments), ctypes.sizeof(PostArguments), ctypes.sizeof(SyncArguments)]:
            raise FlashContractError(f"Flash-Next C ABI mismatch: {self.information}")
        if information[4] != 1 or information[5] != 80 or min(information[6:]) < 1:
            raise FlashContractError(f"Flash-Next cooperative occupancy unavailable: {self.information}")
        self.timeout_ticks = information[8] * 1000 * 60

    def router_guard_counters(self, reset=False):
        """Router tie guard totals: rows checked, experts recomputed, logits corrected, unflagged changes.

        `unflagged` is only ever nonzero in a -DFLASH_ROUTER_GUARD_VALIDATE build, where it counts a
        logit that the split changed but the midpoint test did not flag; it must stay 0. `corrected`
        is the one to watch in serving: it is how often the K-split router would have picked a
        different expert than the one-pass router. Uses a blocking memcpy from a device symbol, so
        call it between batches, never inside a graph capture.
        """
        values = (ctypes.c_uint64 * 4)()
        if torch.cuda.is_current_stream_capturing():
            return None  # a blocking symbol copy would break the capture
        with torch.cuda.device(self.device):
            self.check(self.library.flash_router_guard_counters(values, 1 if reset else 0))
        return dict(zip(("rows", "recomputed", "corrected", "unflagged"), (int(value) for value in values)))

    @staticmethod
    def check(status):
        if status:
            raise FlashContractError(f"Flash-Next HIP status={status}; a failed stateful launch cannot fall back")


class PeerGroup:
    def __init__(self, device, rank, cpu_group, *, qwen4=False):
        import torch.distributed as distributed

        self.ranks = 4 if qwen4 else 8
        if distributed.get_world_size(cpu_group) != self.ranks or not 0 <= rank < self.ranks:
            raise FlashContractError(f"Peer group requires exactly {self.ranks} local ranks")
        self.program = HIPProgram.get(device, qwen4_hc=qwen4)
        self.device = torch.device(device)
        self.rank = rank
        self.transport = "hip_ipc_uncached_atomic32_tagged_bytes"
        self.state = torch.zeros(16, dtype=torch.int32, device=device)
        self.pointers = []
        self.closed = False
        pointer = ctypes.c_void_p()
        handle = (ctypes.c_byte * 64)()
        with torch.cuda.device(device):
            self.program.check(self.program.library.flash_allocate(ctypes.byref(pointer), handle))
            handles = [None] * self.ranks
            distributed.all_gather_object(handles, bytes(handle), group=cpu_group)
            for peer, peer_handle in enumerate(handles):
                if peer == rank:
                    self.pointers.append(pointer.value)
                else:
                    remote = ctypes.c_void_p()
                    buffer = ctypes.create_string_buffer(peer_handle, 64)
                    self.program.check(self.program.library.flash_open(ctypes.byref(remote), buffer))
                    self.pointers.append(remote.value)
            torch.cuda.synchronize(device)
            distributed.barrier(group=cpu_group)

    def arguments(self):
        if self.closed:
            raise FlashContractError("Flash-Next peer group is closed")
        return SyncArguments((ctypes.c_void_p * 8)(*self.pointers), self.state.data_ptr(), self.rank, self.program.timeout_ticks)

    def reduce(self, tensor, output=None):
        if tensor.numel() > 20480 or tensor.numel() < 1:
            raise FlashContractError("Flash-Next reduction exceeds its validated capacity")
        require_tensor(tensor, tensor.shape, device=self.device)
        output = torch.empty_like(tensor) if output is None else output
        require_tensor(output, tensor.shape, device=self.device)
        sync = self.arguments()
        with torch.cuda.device(self.device):
            self.program.check(self.program.library.flash_reduce(tensor.data_ptr(), output.data_ptr(), tensor.numel(), ctypes.byref(sync), torch.cuda.current_stream(self.device).cuda_stream))
        return output

    def check(self):
        values = self.state.cpu().tolist()
        if values[2]:
            raise FlashContractError(f"Flash-Next device synchronization failed at stage {values[2]} on rank {self.rank}")
        return {"barrier_arrivals": values[0], "barrier_epoch": values[1], "failure_stage": values[2], "collective_epoch": values[3]}

    def reduce_pair(self, first, second, outputs):
        for tensor in (first, second, *outputs):
            require_tensor(tensor, first.shape, device=self.device)
        if first.numel() < 1 or first.numel() > 20480:
            raise FlashContractError("Flash-Next reduction exceeds its validated capacity")
        sync = self.arguments()
        with torch.cuda.device(self.device):
            self.program.check(self.program.library.flash_reduce_pair(first.data_ptr(), second.data_ptr(), outputs[0].data_ptr(), outputs[1].data_ptr(), first.numel(), ctypes.byref(sync), torch.cuda.current_stream(self.device).cuda_stream))
        return outputs

    def snapshot(self):
        peers = []
        for pointer in self.pointers:
            values = (ctypes.c_uint * 18)()
            self.program.check(self.program.library.flash_snapshot(pointer, values))
            peers.append(list(values))
        return {"state": self.state.cpu().tolist(), "peers": peers}

    def close(self, cpu_group):
        import torch.distributed as distributed

        if self.closed:
            return
        torch.cuda.synchronize(self.device)
        distributed.barrier(group=cpu_group)
        with torch.cuda.device(self.device):
            for peer, pointer in enumerate(self.pointers):
                if peer != self.rank:
                    self.program.check(self.program.library.flash_close(pointer, 0))
            distributed.barrier(group=cpu_group)
            self.program.check(self.program.library.flash_close(self.pointers[self.rank], 1))
        self.closed = True


class HCMix:
    def __init__(self, norm_weight, down, up, *, qwen4_hc=False):
        self.device = norm_weight.device
        self.hidden = 2048 if qwen4_hc else 2560
        self.hyper = self.hidden * 4
        lowrank = 256 if qwen4_hc else 320
        for tensor, shape in ((norm_weight, (self.hyper,)), (down, (lowrank, self.hyper)), (up, (self.hyper, lowrank))):
            require_tensor(tensor, shape, device=self.device)
        self.weights = (norm_weight, down, up)
        self.program = HIPProgram.get(self.device, qwen4_hc=qwen4_hc)
        self.normalized = torch.empty((MAX_ROWS, self.hyper), dtype=torch.bfloat16, device=self.device)
        self.lowrank = torch.empty((MAX_ROWS, lowrank), dtype=torch.bfloat16, device=self.device)
        self.gates = torch.empty((MAX_ROWS, self.hyper), dtype=torch.float32, device=self.device)
        self.partials = torch.empty((MAX_ROWS, self.hyper // 256, lowrank), dtype=torch.float32, device=self.device)
        # Four branch-ready epochs at indices 8 through 11 follow the grid state.
        self.state = torch.zeros(12, dtype=torch.int32, device=self.device)
        self.executions = torch.zeros(1, dtype=torch.int32, device=self.device)

    def __call__(self, hidden):
        rows = hidden.shape[0]
        if not 1 <= rows <= MAX_ROWS:
            raise FlashContractError("Flash-Next HC mix supports up to MAX_ROWS decode or verify rows")
        require_tensor(hidden, (rows, self.hyper), device=self.device)
        output = torch.empty((rows, self.hidden), dtype=torch.bfloat16, device=self.device)
        tensors = (hidden, *self.weights, self.normalized, self.lowrank, self.gates, self.partials, output, self.state, self.executions)
        arguments = MixArguments(*(tensor.data_ptr() for tensor in tensors), rows, self.program.timeout_ticks)
        with torch.cuda.device(self.device):
            self.program.check(self.program.library.flash_mix(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return output, (hidden, self.normalized[:rows])


class PostAttention:
    def __init__(self, layer, peers):
        self.peers = peers
        self.program = peers.program
        self.device = peers.device
        self.hidden, lowrank, experts, topk, intermediate = (2048, 256, 256, 8, 128) if peers.ranks == 4 else (2560, 320, 512, 10, 80)
        self.hyper = self.hidden * 4
        self.max_rows = 1 if peers.ranks == 4 else MAX_ROWS
        attention_hc = layer.attn_hyper_connection
        mlp_hc = layer.mlp_hyper_connection
        mlp = layer.mlp
        if mlp.shared_expert is None or mlp.num_fused_shared_experts != 0:
            raise FlashContractError("BF16 Flash-Next requires separate shared expert weights")
        self.weights = (
            attention_hc.block_inject_weight.weight,
            mlp_hc.hc_norm.weight,
            mlp_hc.input_mix_weight_down.weight,
            mlp_hc.input_mix_weight_up.weight,
            mlp_hc.block_inject_weight.weight,
            mlp.gate.weight,
            mlp.shared_expert_gate.weight,
            mlp.experts.w13_weight,
            mlp.experts.w2_weight,
            mlp.shared_expert.gate_up_proj.weight,
            mlp.shared_expert.down_proj.weight,
        )
        hidden, hyper = self.hidden, self.hyper
        shapes = ((4, hyper), (hyper,), (lowrank, hyper), (hyper, lowrank), (4, hyper), (experts, hidden),
                  (1, hidden), (experts, 2 * intermediate, hidden), (experts, hidden, intermediate),
                  (2 * intermediate, hidden), (hidden, intermediate))
        for tensor, shape in zip(self.weights, shapes):
            require_tensor(tensor, shape, device=self.device)
        specifications = (
            ("reduced_attention", (MAX_ROWS, hidden), torch.bfloat16),
            ("post_attention", (MAX_ROWS, hyper), torch.bfloat16),
            ("normalized", (MAX_ROWS, hyper), torch.bfloat16),
            ("lowrank", (MAX_ROWS, lowrank), torch.bfloat16),
            ("gates", (MAX_ROWS, hyper), torch.float32),
            ("partials", (MAX_ROWS, hyper // 256, lowrank), torch.float32),
            ("mixed", (MAX_ROWS, hidden), torch.bfloat16),
            ("router_logits", (MAX_ROWS, experts), torch.bfloat16),
            ("top_ids", (MAX_ROWS, topk), torch.int32),
            ("top_weights", (MAX_ROWS, topk), torch.float32),
            ("inject_gates", (MAX_ROWS, 5), torch.float32),
            ("projected", (MAX_ROWS, topk + 1, 2 * intermediate), torch.bfloat16),
            ("activated", (MAX_ROWS, topk + 1, intermediate), torch.bfloat16),
            ("expert_output", (MAX_ROWS, topk + 1, hidden), torch.bfloat16),
            ("local_moe", (MAX_ROWS, hidden), torch.bfloat16),
            ("reduced_moe", (MAX_ROWS, hidden), torch.bfloat16),
        )
        self.buffers = []
        for name, shape, dtype in specifications:
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            setattr(self, name, tensor)
            self.buffers.append(tensor)
        self.executions = torch.zeros(1, dtype=torch.int32, device=self.device)

    @property
    def attention_gate(self):
        return self.weights[0], self.inject_gates

    def __call__(self, attention, residuals, *, attention_gate_ready=False):
        hidden, normalized = residuals
        rows = attention.shape[0]
        if not 1 <= rows <= self.max_rows or (self.peers.ranks == 4 and attention_gate_ready):
            raise FlashContractError("Unsupported post-attention launch layout")
        for tensor, shape in ((attention, (rows, self.hidden)), (hidden, (rows, self.hyper)), (normalized, (rows, self.hyper))):
            require_tensor(tensor, shape, device=self.device)
        output = torch.empty((rows, self.hyper), dtype=torch.bfloat16, device=self.device)
        attention_inject, *weights = self.weights
        tensors = (attention, hidden, normalized, None if attention_gate_ready else attention_inject,
                   *weights, *self.buffers, output, self.executions)
        arguments = PostArguments(*(tensor.data_ptr() if tensor is not None else None for tensor in tensors),
                                  self.peers.arguments(), rows)
        with torch.cuda.device(self.device):
            self.program.check(self.program.library.flash_post(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return output
