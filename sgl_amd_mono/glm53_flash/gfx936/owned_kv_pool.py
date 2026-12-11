"""Logical SGLang KV slots for the GLM decoder's separately owned DSA cache."""

import torch

from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool


class OwnedNoOpMLAPool(MLATokenToKVPool):
    """Keep allocator capacity without duplicating the model's real KV history."""

    def _create_buffers(self):
        self.kv_buffer = [
            torch.zeros(
                (self.page_size, 1, self.kv_cache_dim),
                dtype=self.store_dtype,
                device=self.device,
            )
            for _ in range(self.layer_num)
        ]

    def set_kv_buffer(self, *args, **kwargs):
        raise RuntimeError("GLM owned-cache attention must not write SGLang KV")

    def set_mla_kv_buffer(self, *args, **kwargs):
        raise RuntimeError("GLM owned-cache attention must not write SGLang KV")
