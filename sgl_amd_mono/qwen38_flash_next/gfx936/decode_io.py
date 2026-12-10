import ctypes

import torch

from .geometry import MAX_ROWS
from .program import (
    FlashContractError, HIPProgram, MixArguments, SyncArguments, build_hip_library, require_tensor,
)


class EntryArguments(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("input_ids", "weight", "local", "reduced", "output", "executions")] + [("sync", SyncArguments)] + [(name, ctypes.c_int64) for name in ("rows", "index_bytes", "vocab_start")]


class TailArguments(ctypes.Structure):
    _fields_ = [("mix", MixArguments)] + [(name, ctypes.c_void_p) for name in ("weight", "local", "logits", "executions")] + [("sync", SyncArguments)]


class IOProgram:
    _instances = {}

    @classmethod
    def get(cls, device, qwen4):
        key = (torch.device(device), qwen4)
        if key not in cls._instances:
            cls._instances[key] = cls(*key)
        return cls._instances[key]

    def __init__(self, device, qwen4):
        self.base = HIPProgram.get(device, qwen4_hc=qwen4)
        binary, self.manifest = build_hip_library("decode_io.cpp", qwen4_hc=qwen4)
        self.library = ctypes.CDLL(str(binary))
        self.library.flash_io_info.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        self.library.flash_entry.argtypes = [ctypes.POINTER(EntryArguments), ctypes.c_void_p]
        self.library.flash_tail.argtypes = [ctypes.POINTER(TailArguments), ctypes.c_void_p]
        information = (ctypes.c_int64 * 4)()
        with torch.cuda.device(device):
            self.base.check(self.library.flash_io_info(information))
        if list(information[:2]) != [ctypes.sizeof(EntryArguments), ctypes.sizeof(TailArguments)] or min(information[2:]) < 1:
            raise FlashContractError(f"Decode IO ABI or residency differs: {list(information)}")
        self.information = {"entry_abi_bytes": information[0], "tail_abi_bytes": information[1], "entry_blocks_per_cu": information[2], "tail_blocks_per_cu": information[3]}


class DecodeIO:
    def __init__(self, model, mixer, peers):
        self.device = peers.device
        self.peers = peers
        self.mixer = mixer
        self.program = IOProgram.get(self.device, peers.ranks == 4)
        self.local_vocab = 248320 // peers.ranks
        self.vocab_start = peers.rank * self.local_vocab
        self.embedding = model.model.embed_tokens.weight
        self.head = model.lm_head.weight
        require_tensor(self.embedding, (self.local_vocab, mixer.hidden), device=self.device)
        require_tensor(self.head, (self.local_vocab, mixer.hidden), device=self.device)
        for module in (model.model.embed_tokens, model.lm_head):
            if module.shard_indices.org_vocab_start_index != self.vocab_start or module.shard_indices.org_vocab_end_index != self.vocab_start + self.local_vocab:
                raise FlashContractError("Decode IO requires contiguous equal vocabulary shards")
        processor = model.logits_processor
        if processor.use_fp32_lm_head or processor.vocab_size != 248320 or not processor.do_tensor_parallel_all_gather or processor.logit_scale is not None or processor.final_logit_softcapping:
            raise FlashContractError("Decode IO requires the native BF16 logits contract without scaling")
        self.local_embedding = torch.empty((MAX_ROWS, mixer.hidden), dtype=torch.bfloat16, device=self.device)
        self.reduced_embedding = torch.empty_like(self.local_embedding)
        self.local_logits = torch.empty((MAX_ROWS, self.local_vocab), dtype=torch.bfloat16, device=self.device)
        self.entry_executions = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.tail_executions = torch.zeros_like(self.entry_executions)

    def entry(self, input_ids):
        rows = input_ids.numel()
        if not 1 <= rows <= MAX_ROWS or input_ids.dtype not in (torch.int32, torch.int64):
            raise FlashContractError("Decode embedding requires up to MAX_ROWS integer token IDs")
        require_tensor(input_ids, (rows,), input_ids.dtype, self.device)
        output = torch.empty((rows, self.mixer.hyper), dtype=torch.bfloat16, device=self.device)
        tensors = (input_ids, self.embedding, self.local_embedding, self.reduced_embedding, output, self.entry_executions)
        arguments = EntryArguments(*(tensor.data_ptr() for tensor in tensors), self.peers.arguments(), rows, input_ids.element_size(), self.vocab_start)
        with torch.cuda.device(self.device):
            self.program.base.check(self.program.library.flash_entry(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return output

    def tail(self, hidden):
        rows = hidden.shape[0]
        require_tensor(hidden, (rows, self.mixer.hyper), device=self.device)
        if not 1 <= rows <= MAX_ROWS:
            raise FlashContractError(f"Decode tail requires up to {MAX_ROWS} rows")
        mixed = torch.empty((rows, self.mixer.hidden), dtype=torch.bfloat16, device=self.device)
        logits = torch.empty((rows, 248320), dtype=torch.bfloat16, device=self.device)
        mix_tensors = (hidden, *self.mixer.weights, self.mixer.normalized, self.mixer.lowrank, self.mixer.gates, self.mixer.partials, mixed, self.mixer.state, self.mixer.executions)
        mix = MixArguments(*(tensor.data_ptr() for tensor in mix_tensors), rows, self.mixer.program.timeout_ticks)
        arguments = TailArguments(mix, self.head.data_ptr(), self.local_logits.data_ptr(), logits.data_ptr(), self.tail_executions.data_ptr(), self.peers.arguments())
        with torch.cuda.device(self.device):
            self.program.base.check(self.program.library.flash_tail(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return logits, mixed
