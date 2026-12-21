"""Architecture-aware KV cache for ET-MoE GPT inference (smear, key_offset, sliding window, paired-head)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class LayerKVCache:
    """Pre-allocated KV tensors and key_offset boundary state for one attention layer."""

    k: Tensor
    v: Tensor
    is_paired_head: bool = False
    prev_k_raw: Tensor | None = None

    def reset(self) -> None:
        self.prev_k_raw = None


class KVCache:
    """Static-capacity KV + smear + key_offset cache for single-sequence (B=1) autoregressive decoding."""

    def __init__(
        self,
        *,
        max_seq_len: int,
        layers: list[LayerKVCache | None],
    ) -> None:
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        self.max_seq_len = int(max_seq_len)
        self.layers = layers
        self.seq_len: int = 0
        self.prev_embed: Tensor | None = None

    @classmethod
    def allocate(
        cls,
        model,
        *,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device | None = None,
    ) -> KVCache:
        if device is None:
            device = next(model.parameters()).device
        device = torch.device(device)
        if max_seq_len is None:
            max_seq_len = int(model.max_seq_len)

        layers: list[LayerKVCache | None] = []
        for block in model.blocks:
            attn = block.attn
            if attn is None:
                layers.append(None)
                continue

            attn_inner = getattr(attn, "_orig_mod", attn)
            is_paired = attn_inner.__class__.__name__ == "PairedHeadCausalSelfAttention"
            kv_heads = attn.num_heads // 2 if is_paired else attn.num_heads
            slot_cap = max_seq_len * 2 if is_paired else max_seq_len
            k = torch.empty((1, slot_cap, kv_heads, attn.head_dim), dtype=dtype, device=device)
            v = torch.empty((1, slot_cap, kv_heads, attn.head_dim), dtype=dtype, device=device)
            layers.append(LayerKVCache(k=k, v=v, is_paired_head=is_paired))

        return cls(max_seq_len=max_seq_len, layers=layers)

    def reset(self) -> None:
        self.seq_len = 0
        self.prev_embed = None
        for layer in self.layers:
            if layer is not None:
                layer.reset()

    def advance(self, num_tokens: int) -> None:
        next_len = self.seq_len + num_tokens
        if next_len > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: seq_len={self.seq_len} + {num_tokens} > max_seq_len={self.max_seq_len}"
            )
        self.seq_len = next_len
