import ctypes

import torch
from torch.nn import functional

from .geometry import DRAFT_TOKENS, MAX_REQUESTS, MAX_ROWS
from .program import FlashContractError, HIPProgram, MixArguments, build_hip_library, require_tensor


class GDNArguments(ctypes.Structure):
    _fields_ = [("mix", MixArguments)] + [(name, ctypes.c_void_p) for name in (
        "qkvz_weight", "ba_weight", "conv_weight", "gated_weight", "a_log", "dt_bias", "output_weight",
        "conv_state", "ssm_state", "indices", "projected", "projected_ba", "convolved", "recurrent", "core", "output", "executions",
        "conv_window", "intermediate_ssm", "scratch_rows",
    )] + [(name, ctypes.c_int64) for name in (
        "conv_slot_stride", "conv_channel_stride", "conv_history_stride", "ssm_slot_stride", "index_bytes", "slot_count",
        # Fused MTP verify: per-request scratch rows into the interleaved window/ssm snapshots.
        # requests > 0 selects the verify branch (rows = requests * steps).
        "window_slot_stride", "window_step_stride", "window_dim_stride", "window_win_stride",
        "intermediate_slot_stride", "intermediate_step_stride", "steps", "requests", "scratch_slots",
    )] + [("attention_inject", ctypes.c_void_p), ("inject_gates", ctypes.c_void_p)]


class GDNProgram:
    _instances = {}

    @classmethod
    def get(cls, device, *, qwen4):
        key = (torch.device(device), qwen4)
        if key not in cls._instances:
            cls._instances[key] = cls(*key)
        return cls._instances[key]

    def __init__(self, device, qwen4):
        self.base = HIPProgram.get(device, qwen4_hc=qwen4)
        binary, self.manifest = build_hip_library("gdn.cpp", qwen4_hc=qwen4)
        self.library = ctypes.CDLL(str(binary))
        self.library.flash_gdn_info.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        self.library.flash_gdn.argtypes = [ctypes.POINTER(GDNArguments), ctypes.c_void_p]
        information = (ctypes.c_int64 * 2)()
        with torch.cuda.device(device):
            self.base.check(self.library.flash_gdn_info(information))
        if information[0] != ctypes.sizeof(GDNArguments) or information[1] < 1:
            raise FlashContractError(f"GDN ABI or cooperative residency check failed: {list(information)}")
        self.information = {"abi_bytes": information[0], "blocks_per_cu": information[1]}


class GDNAttention:
    def __init__(self, attention, mixer):
        self.mixer = mixer
        self.device = mixer.device
        self.qwen4 = mixer.hidden == 2048
        key_heads, self.value_heads = (4, 8) if self.qwen4 else (2, 6)
        self.head_dim = 128
        self.core_width = self.value_heads * self.head_dim
        self.conv_width = 2 * key_heads * self.head_dim + self.core_width
        projection_width = self.conv_width + self.core_width
        ba_width = 2 * self.value_heads
        self.program = GDNProgram.get(self.device, qwen4=self.qwen4)
        self.weights = (attention.in_proj_qkvz.weight, attention.in_proj_ba.weight, attention.conv1d.weight, attention.norm.weight, attention.A_log, attention.dt_bias, attention.out_proj.weight)
        shapes = ((projection_width, mixer.hidden), (ba_width, mixer.hidden), (self.conv_width, 1, 4),
                  (self.head_dim,), (self.value_heads,), (self.value_heads,), (mixer.hidden, self.core_width))
        for index, (tensor, shape) in enumerate(zip(self.weights, shapes)):
            require_tensor(tensor, shape, torch.float32 if index == 4 else torch.bfloat16, self.device)
        self.max_rows = 1 if self.qwen4 else MAX_ROWS
        self.projected = torch.empty((self.max_rows, projection_width), device=self.device, dtype=torch.bfloat16)
        self.projected_ba = torch.empty((self.max_rows, ba_width), device=self.device, dtype=torch.bfloat16)
        self.convolved = torch.empty((self.max_rows, self.conv_width), device=self.device, dtype=torch.bfloat16)
        self.recurrent = torch.empty((self.max_rows, self.core_width), device=self.device, dtype=torch.bfloat16)
        self.core = torch.empty_like(self.recurrent)
        self.mixed = torch.empty((self.max_rows, mixer.hidden), device=self.device, dtype=torch.bfloat16)
        self.executions = torch.zeros(1, device=self.device, dtype=torch.int32)

    def __call__(self, hidden, conv_state, ssm_state, indices, *, attention_gate=None):
        rows = hidden.shape[0]
        require_tensor(hidden, (rows, self.mixer.hyper), device=self.device)
        if not 1 <= rows <= self.max_rows or indices.shape != (rows,) or indices.dtype not in (torch.int32, torch.int64) or indices.device != self.device or not indices.is_contiguous():
            raise FlashContractError("GDN decode rows or cache indices are unsupported")
        if conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (self.conv_width, 3) or conv_state.dtype != torch.bfloat16 or conv_state.device != self.device:
            raise FlashContractError("GDN convolution state layout differs")
        require_tensor(ssm_state, (conv_state.shape[0], self.value_heads, self.head_dim, self.head_dim), torch.float32, self.device)
        if attention_gate is not None and (self.qwen4 or rows != 1):
            raise FlashContractError("Fused GDN attention gates require Flash-Next batch-1 decode")
        mixed = self.mixed[:rows]
        output = torch.empty_like(mixed)
        mix_tensors = (hidden, *self.mixer.weights, self.mixer.normalized, self.mixer.lowrank, self.mixer.gates, self.mixer.partials, mixed, self.mixer.state, self.mixer.executions)
        mix = MixArguments(*(tensor.data_ptr() for tensor in mix_tensors), rows, self.mixer.program.timeout_ticks)
        tensors = (*self.weights, conv_state, ssm_state, indices, self.projected, self.projected_ba, self.convolved, self.recurrent, self.core, output, self.executions)
        # Keywords for the scalars: the verify-only pointer fields sit between the tensor
        # pointers and the strides, so positional strides would shift into them. Unset
        # verify fields stay zero (requests == 0 selects the decode branch).
        conv_slot_stride, conv_channel_stride, conv_history_stride = conv_state.stride()
        arguments = GDNArguments(mix, *(tensor.data_ptr() for tensor in tensors),
                                 conv_slot_stride=conv_slot_stride, conv_channel_stride=conv_channel_stride, conv_history_stride=conv_history_stride,
                                 ssm_slot_stride=ssm_state.stride(0), index_bytes=indices.element_size(), slot_count=conv_state.shape[0])
        if attention_gate is not None:
            arguments.attention_inject, arguments.inject_gates = (tensor.data_ptr() for tensor in attention_gate)
        with torch.cuda.device(self.device):
            self.program.base.check(self.program.library.flash_gdn(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return output, (hidden, self.mixer.normalized[:rows])

    def verify(self, hidden, conv_state, ssm_state, working_indices, scratch_rows, conv_window, intermediate_ssm, requests):
        """One fused launch for a TARGET_VERIFY batch: requests * DRAFT_TOKENS rows, four draft
        steps replayed per request against register-resident state with per-step snapshots into
        the speculative scratch, matching native causal_conv1d/fused_sigmoid_gating verify."""
        if self.qwen4:
            raise FlashContractError("Fused GDN verify requires Flash-Next")
        rows = hidden.shape[0]
        require_tensor(hidden, (rows, 10240), device=self.device)
        if not 1 <= requests <= MAX_REQUESTS or rows != requests * DRAFT_TOKENS:
            raise FlashContractError("GDN verify rows must be DRAFT_TOKENS per request")
        working = working_indices[:requests]
        scratch = scratch_rows[:requests]
        # The kernel reads scratch_rows as int32 (SGLang's build_verify_intermediate_state_indices).
        if working.dtype not in (torch.int32, torch.int64) or not working.is_contiguous() or scratch.dtype != torch.int32 or not scratch.is_contiguous():
            raise FlashContractError("GDN verify needs contiguous integer cache indices and int32 scratch rows")
        if conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (1280, 3) or conv_state.dtype != torch.bfloat16 or conv_state.device != self.device:
            raise FlashContractError("GDN convolution state layout differs")
        require_tensor(ssm_state, (conv_state.shape[0], 6, 128, 128), torch.float32, self.device)
        # intermediate_conv_window[0] view: [slots, steps, dim, window], overlapping dedup layout
        # (the same strided view the native causal_conv1d verify kernel stores through).
        if intermediate_ssm is None or conv_window is None:
            raise FlashContractError("GDN verify needs the per-draft scratch (disabled by --enable-linear-replayssm-spec)")
        if conv_window.ndim != 4 or tuple(conv_window.shape[1:3]) != (DRAFT_TOKENS, 1280) or conv_window.stride(3) != 1:
            raise FlashContractError(f"GDN verify conv window layout differs: {tuple(conv_window.shape)} {conv_window.stride()}")
        # The kernel addresses one step as a dense [6, 128, 128] block (value_head * 128 * 128 + ...).
        if intermediate_ssm.ndim != 5 or tuple(intermediate_ssm.shape[1:]) != (DRAFT_TOKENS, 6, 128, 128) or intermediate_ssm.dtype != torch.float32 or intermediate_ssm.stride()[2:] != (128 * 128, 128, 1) or intermediate_ssm.device != self.device:
            raise FlashContractError(f"GDN verify ssm snapshot layout differs: {tuple(intermediate_ssm.shape)} {intermediate_ssm.stride()}")
        if conv_window.shape[0] < scratch_rows.shape[0] or intermediate_ssm.shape[0] < scratch_rows.shape[0]:
            raise FlashContractError("GDN verify scratch rows exceed the pool")
        mixed = self.mixed[:rows]
        output = torch.empty_like(mixed)
        mix_tensors = (hidden, *self.mixer.weights, self.mixer.normalized, self.mixer.lowrank, self.mixer.gates, self.mixer.partials, mixed, self.mixer.state, self.mixer.executions)
        mix = MixArguments(*(tensor.data_ptr() for tensor in mix_tensors), rows, self.mixer.program.timeout_ticks)
        tensors = (*self.weights, conv_state, ssm_state, working, self.projected, self.projected_ba, self.convolved, self.recurrent, self.core, output, self.executions, conv_window, intermediate_ssm, scratch)
        arguments = GDNArguments(mix, *(tensor.data_ptr() for tensor in tensors),
                                 *conv_state.stride(), ssm_state.stride(0), working.element_size(), conv_state.shape[0],
                                 *conv_window.stride(),
                                 intermediate_ssm.stride(0), intermediate_ssm.stride(1),
                                 DRAFT_TOKENS, requests, min(conv_window.shape[0], intermediate_ssm.shape[0]))
        with torch.cuda.device(self.device):
            self.program.base.check(self.program.library.flash_gdn(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return output, (hidden, self.mixer.normalized[:rows])

    def native(self, mixed, conv_state, ssm_state, indices):
        from causal_conv1d.causal_conv1d_interface import causal_conv1d_update
        from sglang.kernels.ops.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_packed_decode
        from sglang.kernels.ops.attention.fla.layernorm_gated import layernorm_fn

        qkvz, ba, conv_weight, norm, a_log, dt_bias, output_weight = self.weights
        projected = functional.linear(mixed, qkvz)
        projected_ba = functional.linear(mixed, ba)
        qkv, z = projected.split((self.conv_width, self.core_width), dim=-1)
        b, a = projected_ba.chunk(2, dim=-1)
        convolved = causal_conv1d_update(qkv.contiguous(), conv_state, conv_weight.view(self.conv_width, 4), activation="silu", conv_state_indices=indices.to(torch.int32))
        recurrent = torch.empty((mixed.shape[0], 1, self.value_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
        fused_recurrent_gated_delta_rule_packed_decode(convolved, a.contiguous(), b.contiguous(), a_log, dt_bias, self.head_dim ** -0.5, ssm_state, recurrent, indices, use_qk_l2norm_in_kernel=True)
        core = layernorm_fn(recurrent.reshape(-1, self.head_dim), norm, None, z=z.contiguous().reshape(-1, self.head_dim), eps=1e-6, is_rms_norm=True, activation="sigmoid").reshape(mixed.shape[0], self.core_width)
        return functional.linear(core, output_weight)
