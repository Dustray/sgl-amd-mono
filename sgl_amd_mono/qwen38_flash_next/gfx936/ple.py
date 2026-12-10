import ctypes

import torch

from .geometry import MAX_ROWS
from .program import FlashContractError, HIPProgram, SyncArguments, build_hip_library, require_tensor


class PLEArguments(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "input", "contexts", "multipliers", "vocab_sizes", "offsets", "embedding_weight", "key_weight", "value_weight", "key_norm_weight", "query_norm_weight", "conv_norm_weight", "conv_weight", "state_indices", "conv_state", "local_embedding", "embedding", "key", "value", "normalized_key", "normalized_query", "gated", "normalized_gated", "output", "executions",
    )] + [("sync", SyncArguments)] + [(name, ctypes.c_int64) for name in ("rows", "vocab_start", "vocab_end", "eos_token", "state_slots")]


class PLEProgram:
    _instances = {}

    @classmethod
    def get(cls, device, qwen4):
        key = (torch.device(device), qwen4)
        if key not in cls._instances:
            cls._instances[key] = cls(*key)
        return cls._instances[key]

    def __init__(self, device, qwen4):
        self.base = HIPProgram.get(device, qwen4_hc=qwen4)
        binary, self.manifest = build_hip_library("ple.cpp", qwen4_hc=qwen4)
        self.library = ctypes.CDLL(str(binary))
        self.library.flash_ple_info.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        self.library.flash_ple.argtypes = [ctypes.POINTER(PLEArguments), ctypes.c_void_p]
        information = (ctypes.c_int64 * 2)()
        with torch.cuda.device(device):
            self.base.check(self.library.flash_ple_info(information))
        if information[0] != ctypes.sizeof(PLEArguments) or information[1] < 1:
            raise FlashContractError(f"PLE ABI or cooperative residency check failed: {list(information)}")
        self.information = {"abi_bytes": information[0], "blocks_per_cu": information[1]}


class PLE:
    def __init__(self, layer, peers):
        self.device = peers.device
        self.peers = peers
        qwen4 = peers.ranks == 4
        hidden = 2048 if qwen4 else 2560
        self.hyper = hidden * 4
        self.program = PLEProgram.get(self.device, qwen4)
        embedding = layer.ple_embedding
        table = embedding.ngram_embedding
        self.weights = (embedding.layer_multipliers, embedding.ngram_heads_vocab_sizes, embedding.ngram_heads_offsets, table.weight, layer.key_proj.weight, layer.value_proj.weight, layer.norm_key.weight, layer.norm_query.weight, layer.norm_conv.weight, layer.conv1d.weight)
        self.vocab_start = table.shard_indices.org_vocab_start_index
        self.vocab_end = table.shard_indices.org_vocab_end_index
        self.eos_token = embedding.eos_token_id
        shapes = ((3,), (16,), (16,), (table.weight.shape[0], hidden // 16), (self.hyper, hidden),
                  (hidden, hidden), (self.hyper,), (self.hyper,), (self.hyper,), (self.hyper, 1, 4))
        for index, (tensor, shape) in enumerate(zip(self.weights, shapes)):
            require_tensor(tensor, shape, torch.int64 if index < 3 else torch.bfloat16, self.device)
        if embedding.ngram_size != 3 or embedding.heads_per_ngram != 8 or layer.short_conv_dilation != 3 or layer.short_conv_state_len != 9 or embedding.gather_dp_tokens:
            raise FlashContractError("PLE hash, state, or parallel layout differs")
        self.local_embedding = torch.empty((MAX_ROWS, hidden), dtype=torch.bfloat16, device=self.device)
        self.embedding = torch.empty_like(self.local_embedding)
        self.key = torch.empty((MAX_ROWS, self.hyper), dtype=torch.bfloat16, device=self.device)
        self.value = torch.empty_like(self.embedding)
        self.normalized_key = torch.empty_like(self.key)
        self.normalized_query = torch.empty_like(self.key)
        self.gated = torch.empty_like(self.key)
        self.normalized_gated = torch.empty_like(self.key)
        self.executions = torch.zeros(1, dtype=torch.int32, device=self.device)

    def __call__(self, hidden, contexts, state_indices, conv_state):
        rows = hidden.shape[0]
        if not 1 <= rows <= MAX_ROWS:
            raise FlashContractError(f"PLE decode supports up to {MAX_ROWS} rows")
        require_tensor(hidden, (rows, self.hyper), device=self.device)
        require_tensor(contexts, (rows, 3), torch.int64, self.device)
        require_tensor(state_indices, (rows,), torch.int64, self.device)
        require_tensor(conv_state, (conv_state.shape[0], self.hyper, 9), device=self.device)
        output = torch.empty_like(hidden)
        tensors = (hidden, contexts, *self.weights, state_indices, conv_state, self.local_embedding, self.embedding, self.key, self.value, self.normalized_key, self.normalized_query, self.gated, self.normalized_gated, output, self.executions)
        arguments = PLEArguments(*(tensor.data_ptr() for tensor in tensors), self.peers.arguments(), rows, self.vocab_start, self.vocab_end, self.eos_token, conv_state.shape[0])
        with torch.cuda.device(self.device):
            self.program.base.check(self.program.library.flash_ple(ctypes.byref(arguments), torch.cuda.current_stream(self.device).cuda_stream))
        return output
