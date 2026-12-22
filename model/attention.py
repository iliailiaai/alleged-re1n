"""Causal self-attention with FlashAttention (FA3/FA4) and naive varlen fallback."""

from __future__ import annotations

import math
import os
import types
import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from model.kv_cache import LayerKVCache
from model.layers import norm
from model.rope import Yarn
from training.runtime import print0


@dataclass
class AttnArgs:
    ve: torch.Tensor
    sa_lambdas: torch.Tensor
    seqlens: torch.Tensor
    bm_size: int
    yarn: Yarn
    key_offset: bool
    attn_gate_w: torch.Tensor
    ve_gate_w: torch.Tensor
    pos: torch.Tensor | None = None
    kv_cache: LayerKVCache | None = None
    cache_pos: int = 0
    rotary_f1: torch.Tensor | None = None
    rotary_f2: torch.Tensor | None = None


# Select the fastest available attention backend for the current GPU family.
def _naive_flash_attn_varlen(
    q0,
    k0,
    v0,
    causal=True,
    softmax_scale=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    window_size=(-1, -1),
    query_chunk_size=256,
    **_kwargs,
):
    """Small, chunked reference fallback for FlashAttention varlen calls."""
    if q0.ndim != 3 or k0.ndim != 3 or v0.ndim != 3:
        raise ValueError("q, k and v must have shape (total_tokens, heads, head_dim)")
    if k0.shape != v0.shape:
        raise ValueError(f"k and v shapes differ: {k0.shape} vs {v0.shape}")
    if q0.shape[1:] != k0.shape[1:]:
        raise ValueError(f"q and k head shapes differ: {q0.shape[1:]} vs {k0.shape[1:]}")
    if query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be positive")

    _, nheads, head_dim = q0.shape
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)

    def sequence_bounds(cu_seqlens, total_tokens):
        if cu_seqlens is None:
            return [(0, total_tokens)]
        values = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
        if len(values) < 2 or values[0] != 0 or values[-1] != total_tokens:
            raise ValueError(f"invalid cu_seqlens={values} for total_tokens={total_tokens}")
        if any(right < left for left, right in zip(values, values[1:])):
            raise ValueError(f"cu_seqlens must be nondecreasing, got {values}")
        return list(zip(values, values[1:]))

    q_bounds = sequence_bounds(cu_seqlens_q, q0.shape[0])
    k_bounds = sequence_bounds(cu_seqlens_k, k0.shape[0])
    if len(q_bounds) != len(k_bounds):
        raise ValueError("cu_seqlens_q and cu_seqlens_k describe different batch sizes")

    if window_size is None:
        window_left, window_right = -1, -1
    else:
        window_left, window_right = window_size
        window_left = -1 if window_left is None else int(window_left)
        window_right = -1 if window_right is None else int(window_right)

    output = torch.empty_like(q0)
    for (q_begin, q_end), (k_begin, k_end) in zip(q_bounds, k_bounds):
        q_len = q_end - q_begin
        k_len = k_end - k_begin
        if q_len == 0:
            continue
        if k_len == 0:
            output[q_begin:q_end].zero_()
            continue

        # FlashAttention aligns unequal causal sequences to the bottom right.
        causal_offset = k_len - q_len
        for q_local_begin in range(0, q_len, query_chunk_size):
            q_local_end = min(q_len, q_local_begin + query_chunk_size)
            min_center = q_local_begin + causal_offset
            max_center = q_local_end - 1 + causal_offset
            k_local_begin = 0 if window_left < 0 else max(0, min_center - window_left)
            upper_limits = []
            if causal:
                upper_limits.append(max_center)
            if window_right >= 0:
                upper_limits.append(max_center + window_right)
            k_local_end = k_len if not upper_limits else min(k_len, min(upper_limits) + 1)

            if k_local_begin >= k_local_end:
                output[q_begin + q_local_begin:q_begin + q_local_end].zero_()
                continue

            q_chunk = q0[q_begin + q_local_begin:q_begin + q_local_end]
            k_chunk = k0[k_begin + k_local_begin:k_begin + k_local_end]
            v_chunk = v0[k_begin + k_local_begin:k_begin + k_local_end]
            scores = torch.einsum("thd,shd->ths", q_chunk, k_chunk) * scale

            q_positions = torch.arange(
                q_local_begin, q_local_end, device=scores.device
            ).unsqueeze(1)
            k_positions = torch.arange(
                k_local_begin, k_local_end, device=scores.device
            ).unsqueeze(0)
            centers = q_positions + causal_offset
            allowed = torch.ones(
                (q_local_end - q_local_begin, k_local_end - k_local_begin),
                dtype=torch.bool,
                device=scores.device,
            )
            if causal:
                allowed &= k_positions <= centers
            if window_left >= 0:
                allowed &= k_positions >= centers - window_left
            if window_right >= 0:
                allowed &= k_positions <= centers + window_right

            scores = scores.masked_fill(~allowed.unsqueeze(1), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            output[q_begin + q_local_begin:q_begin + q_local_end] = torch.einsum(
                "ths,shd->thd", probs.to(v_chunk.dtype), v_chunk
            )
    return output.contiguous()


def _cuda_capability_major(device=0):
    if not torch.cuda.is_available():
        return 0
    major, _ = torch.cuda.get_device_capability(device)
    return major


def _wrap_naive_flash_attn_interface():
    return types.SimpleNamespace(
        is_naive=True,
        flash_attn_varlen_func=lambda q, k, v, **kwargs: _naive_flash_attn_varlen(
            q,
            k,
            v,
            causal=kwargs.get("causal", True),
            softmax_scale=kwargs.get("softmax_scale", None),
            cu_seqlens_q=kwargs.get("cu_seqlens_q"),
            cu_seqlens_k=kwargs.get("cu_seqlens_k"),
            window_size=kwargs.get("window_size", (-1, -1)),
        ),
    )


def _flash_attn_output(result):
    return result[0] if isinstance(result, tuple) else result


def _load_flash_attn_interface():
    backend = os.environ.get("FLASH_ATTN_BACKEND", "auto").strip().lower()
    if backend not in {"auto", "naive", "fa3", "flash3", "flash-attn-3", "fa4", "flash4", "flash-attn-4"}:
        raise ValueError(
            "FLASH_ATTN_BACKEND must be one of auto/naive/fa3/fa4, "
            f"got {backend!r}"
        )

    if backend == "naive":
        print0("Using naive attention backend (FLASH_ATTN_BACKEND=naive)")
        return _wrap_naive_flash_attn_interface()

    major = _cuda_capability_major()
    prefer_fa4 = backend in {"fa4", "flash4", "flash-attn-4"} or (
        backend == "auto" and major >= 10
    )
    if prefer_fa4:
        try:
            from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

            @torch.library.custom_op("mx_re1n::fa4_varlen_fwd", mutates_args=())
            def _fa4_varlen_fwd_op(
                q: Tensor,
                k: Tensor,
                v: Tensor,
                cu_seqlens_q: Tensor,
                cu_seqlens_k: Tensor,
                max_seqlen_q: int,
                max_seqlen_k: int,
                softmax_scale: float,
                causal: bool,
                window_left: int,
                window_right: int,
            ) -> tuple[Tensor, Tensor]:
                wl = None if window_left < 0 else window_left
                wr = None if window_right < 0 else window_right
                out, lse, _, _ = _flash_attn_fwd(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size_left=wl,
                    window_size_right=wr,
                    return_lse=True,
                )
                return out, lse

            @_fa4_varlen_fwd_op.register_fake
            def _(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                softmax_scale,
                causal,
                window_left,
                window_right,
            ):
                out = torch.empty_like(q)
                lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
                return out, lse

            @torch.library.custom_op("mx_re1n::fa4_varlen_bwd", mutates_args=())
            def _fa4_varlen_bwd_op(
                q: Tensor,
                k: Tensor,
                v: Tensor,
                out: Tensor,
                dout: Tensor,
                lse: Tensor,
                cu_seqlens_q: Tensor,
                cu_seqlens_k: Tensor,
                max_seqlen_q: int,
                max_seqlen_k: int,
                softmax_scale: float,
                causal: bool,
                window_left: int,
                window_right: int,
            ) -> tuple[Tensor, Tensor, Tensor]:
                if dout.stride(-1) != 1:
                    dout = dout.contiguous()
                wl = None if window_left < 0 else window_left
                wr = None if window_right < 0 else window_right
                dq, dk, dv = _flash_attn_bwd(
                    q,
                    k,
                    v,
                    out,
                    dout,
                    lse,
                    softmax_scale,
                    causal,
                    0.0,
                    window_size_left=wl,
                    window_size_right=wr,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                )
                return dq, dk, dv

            @_fa4_varlen_bwd_op.register_fake
            def _(
                q,
                k,
                v,
                out,
                dout,
                lse,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                softmax_scale,
                causal,
                window_left,
                window_right,
            ):
                return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

            def _fa4_setup_context(ctx, inputs, output):
                q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, wl, wr = inputs
                out, lse = output
                ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
                ctx.meta = (max_q, max_k, scale, causal, wl, wr)

            def _fa4_backward(ctx, dout, _dlse):
                q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
                max_q, max_k, scale, causal, wl, wr = ctx.meta
                if dout is None:
                    dout = torch.zeros_like(out)
                dq, dk, dv = _fa4_varlen_bwd_op(
                    q, k, v, out, dout, lse, cu_q, cu_k, max_q, max_k, scale, causal, wl, wr
                )
                return dq, dk, dv, None, None, None, None, None, None, None, None

            _fa4_varlen_fwd_op.register_autograd(_fa4_backward, setup_context=_fa4_setup_context)

            def _fa4_varlen_func(
                q,
                k,
                v,
                *,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                causal=True,
                softmax_scale=None,
                window_size=(-1, -1),
            ):
                if not q.is_cuda:
                    return _naive_flash_attn_varlen(
                        q,
                        k,
                        v,
                        causal=causal,
                        softmax_scale=softmax_scale,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_k=cu_seqlens_k,
                        window_size=window_size,
                    )
                scale = float(softmax_scale) if softmax_scale is not None else float(q.shape[-1] ** -0.5)
                wl = -1 if window_size[0] is None else int(window_size[0])
                wr = -1 if window_size[1] is None else int(window_size[1])
                out, _lse = _fa4_varlen_fwd_op(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    int(max_seqlen_q),
                    int(max_seqlen_k),
                    scale,
                    bool(causal),
                    wl,
                    wr,
                )
                return out

            print0("Using FlashAttention-4 cute backend (custom_op fullgraph)")
            return types.SimpleNamespace(flash_attn_varlen_func=_fa4_varlen_func)
        except Exception as exc:
            if backend != "auto":
                raise RuntimeError(
                    "FlashAttention-4 backend was selected but could not be imported. "
                    "Install it with: pip install --pre \"flash-attn-4[cu13]\""
                ) from exc
            warnings.warn(
                f"FlashAttention-4 is unavailable ({exc!r}); using naive attention"
            )
            return _wrap_naive_flash_attn_interface()

    if backend == "auto" and major < 9:
        print0("Using naive attention backend")
        return _wrap_naive_flash_attn_interface()

    try:
        from kernels import get_kernel

        print0("Using varunneal/flash-attention-3 backend")
        return get_kernel("varunneal/flash-attention-3").flash_attn_interface
    except Exception as exc:
        if backend != "auto":
            raise RuntimeError(
                "FlashAttention-3 backend was selected but could not be loaded"
            ) from exc
        warnings.warn(
            f"FlashAttention-3 is unavailable ({exc!r}); using naive attention"
        )
        return _wrap_naive_flash_attn_interface()


flash_attn_interface = _load_flash_attn_interface()
_IS_NAIVE_FLASH_ATTN = bool(getattr(flash_attn_interface, "is_naive", False))


def _cached_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    cache_pos: int,
    q_len: int,
    bm_size: int | None,
    softmax_scale: float,
) -> Tensor:
    """Run exact causal sliding-window attention against pre-allocated KV buffers."""
    total_k = cache_pos + q_len
    win_start = 0 if (bm_size is None or bm_size < 0) else max(0, cache_pos - bm_size)
    k_win = k_cache[:, win_start:total_k]
    v_win = v_cache[:, win_start:total_k]
    k_len = total_k - win_start

    # Single-token decode: every cached key in [win_start, cache_pos] is valid -> unmasked SDPA.
    if q_len == 1:
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k_win.transpose(1, 2),
            v_win.transpose(1, 2),
            scale=softmax_scale,
            is_causal=False,
        )
        return y.transpose(1, 2)

    # Multi-token prefill / chunked prefill.
    if not _IS_NAIVE_FLASH_ATTN:
        cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=q.device)
        cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=q.device)
        win_left = -1 if bm_size is None else int(bm_size)
        y0 = _flash_attn_output(
            flash_attn_interface.flash_attn_varlen_func(
                q[0],
                k_win[0],
                v_win[0],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=q_len,
                max_seqlen_k=k_len,
                causal=True,
                softmax_scale=softmax_scale,
                window_size=(win_left, 0),
            )
        )
        return y0.unsqueeze(0)

    # Pure causal fast path (no window truncation needed): dispatches to fused Flash SDPA on CUDA.
    if cache_pos == 0 and (bm_size is None or bm_size < 0 or q_len - 1 <= bm_size):
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k_win.transpose(1, 2),
            v_win.transpose(1, 2),
            scale=softmax_scale,
            is_causal=True,
        )
        return y.transpose(1, 2)

    q_positions = torch.arange(cache_pos, total_k, device=q.device).unsqueeze(1)
    k_positions = torch.arange(win_start, total_k, device=q.device).unsqueeze(0)
    mask = k_positions <= q_positions
    if bm_size is not None and bm_size >= 0:
        mask = mask & (k_positions >= q_positions - bm_size)

    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k_win.transpose(1, 2),
        v_win.transpose(1, 2),
        attn_mask=mask,
        scale=softmax_scale,
        is_causal=False,
    )
    return y.transpose(1, 2)



class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int, seq_len: int, max_seq_len: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.hdim = num_heads * head_dim
        self.seq_len = seq_len
        self.max_seq_len = max_seq_len

        assert self.hdim == self.dim, "num_heads * head_dim must equal model_dim"
        std = self.dim ** -0.5
        bound = (3 ** 0.5) * std # improved init scale by @YouJiacheng
        # merged QKVO weights: suggested by many, implemented by @fernbear.bsky.social, and further improved by @YouJiacheng
        # https://x.com/hi_tysam/status/1879699187107033311
        # Simplified layout by @chrisjmccormick
        self.qkvo_w = nn.Parameter(torch.empty(self.dim * 4, self.hdim, dtype=torch.bfloat16))
        # label all modules for explicit optimizer grouping
        self.qkvo_w.label = 'attn'

        with torch.no_grad():
            self.qkvo_w[:self.dim * 3].uniform_(-bound, bound)  # init QKV weights
            self.qkvo_w[self.dim * 3:].zero_()  # init O weights to zero

    def forward(self, x: Tensor, attn_args: AttnArgs):
        B, T = x.size(0), x.size(1) # batch size, sequence length
        assert B == 1, "varlen sequences requires B == 1"
        layer_cache = attn_args.kv_cache
        if layer_cache is None and self.training:
            assert T % 16 == 0
        # unpack attention args
        yarn = attn_args.yarn
        ve, sa_lambdas, key_offset = attn_args.ve, attn_args.sa_lambdas, attn_args.key_offset
        seqlens, bm_size = attn_args.seqlens, attn_args.bm_size
        # sparse gated attention to enable context based no-op by @classiclarryd
        # only include gates on layers with value embeds used on forward pass
        attn_gate_w, ve_gate_w = attn_args.attn_gate_w, attn_args.ve_gate_w

        q, k, v = F.linear(x, sa_lambdas[0] * self.qkvo_w[:self.dim * 3].type_as(x)).view(B, T, 3 * self.num_heads, self.head_dim).chunk(3, dim=-2)
        q, k = norm(q), norm(k) # QK norm @Grad62304977
        if attn_args.rotary_f1 is not None and attn_args.rotary_f2 is not None:
            q = yarn.rotary_with_factors(q, attn_args.rotary_f1, attn_args.rotary_f2)
            k = yarn.rotary_with_factors(k, attn_args.rotary_f1, attn_args.rotary_f2)
        else:
            q, k = yarn.rotary(q, attn_args.pos), yarn.rotary(k, attn_args.pos)

        if key_offset:
            sl1 = slice(self.head_dim // 4, self.head_dim // 2)
            sl2 = slice(3 * self.head_dim // 4, None)
            if layer_cache is not None:
                cache_pos = attn_args.cache_pos
                new_prev_k_raw = k[:, -1:, :, :].detach().clone()
                if cache_pos == 0:
                    if T > 1:
                        k[:, 1:, :, sl1] = k[:, :-1, :, sl1].clone()
                        k[:, 1:, :, sl2] = k[:, :-1, :, sl2].clone()
                else:
                    prev_k = layer_cache.prev_k_raw
                    if prev_k is None:
                        raise RuntimeError("Missing prev_k_raw in LayerKVCache for key_offset layer")
                    if T == 1:
                        k[:, :, :, sl1] = prev_k[:, :, :, sl1]
                        k[:, :, :, sl2] = prev_k[:, :, :, sl2]
                    else:
                        src = torch.cat([prev_k, k[:, :-1, :, :]], dim=1)
                        k[:, :, :, sl1] = src[:, :, :, sl1]
                        k[:, :, :, sl2] = src[:, :, :, sl2]
                layer_cache.prev_k_raw = new_prev_k_raw
            elif T > 1:
                # Static functional shift: zero CPU-GPU sync, zero aten.nonzero, Inductor-fusable.
                k0, k1, k2, k3 = k.chunk(4, dim=-1)
                if attn_args.pos is not None:
                    keep_own = (attn_args.pos[1:] == 0).view(1, T - 1, 1, 1)
                    k1_shifted = torch.where(keep_own, k1[:, 1:], k1[:, :-1])
                    k3_shifted = torch.where(keep_own, k3[:, 1:], k3[:, :-1])
                else:
                    k1_shifted = k1[:, :-1]
                    k3_shifted = k3[:, :-1]
                k1 = torch.cat([k1[:, :1], k1_shifted], dim=1)
                k3 = torch.cat([k3[:, :1], k3_shifted], dim=1)
                k = torch.cat([k0, k1, k2, k3], dim=-1)

        if ve is not None:
            # 0.0131 * (2 * sigmoid(x)) = 0.0262 * sigmoid(x), scaled to match original init
            ve_gate_out = 2 * torch.sigmoid(F.linear(x[..., :12], ve_gate_w)).view(B, T, self.num_heads, 1)
            v = v + ve_gate_out * ve.view_as(v)

        if layer_cache is not None:
            cache_pos = attn_args.cache_pos
            layer_cache.k[:, cache_pos:cache_pos + T].copy_(k.to(layer_cache.k.dtype))
            layer_cache.v[:, cache_pos:cache_pos + T].copy_(v.to(layer_cache.v.dtype))
            y = _cached_attention(
                q.to(layer_cache.k.dtype),
                layer_cache.k,
                layer_cache.v,
                cache_pos=cache_pos,
                q_len=T,
                bm_size=bm_size,
                softmax_scale=yarn.attn_scale,
            ).to(x.dtype)
        else:
            max_len = self.seq_len if self.training else self.max_seq_len
            y = _flash_attn_output(
                flash_attn_interface.flash_attn_varlen_func(q[0], k[0], v[0], cu_seqlens_q=seqlens, cu_seqlens_k=seqlens,
                                                            max_seqlen_q=max_len, max_seqlen_k=max_len,
                                                            causal=True, softmax_scale=yarn.attn_scale, window_size=(bm_size, 0))
            )
            y = y.view(B, T, self.num_heads, self.head_dim)
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w)).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim) # re-assemble all head outputs side by side
        y = F.linear(y, sa_lambdas[1] * self.qkvo_w[self.dim * 3:].type_as(y))  # sa_lambdas[1] pre-multiplied to O @shenberg
        return y



class PairedHeadCausalSelfAttention(nn.Module):
    """
    Pairs up attention heads such that queries from head 1 can attend to keys in head 2, and vice-versa.
    Implemented by interleaving the k, q, and v for pairs of heads to form twice as long sequences
    EG [k1_h1, k2_h1, k3_h1], [k1_h2, k2_h2, k3_h2] -> [k1_h1, k1_h2, k2_h1, k2_h2, k3_h1, k3_h2], repeat for q and v
    """
    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int, seq_len: int, max_seq_len: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = dim
        self.hdim = num_heads * head_dim
        self.seq_len = seq_len
        self.max_seq_len = max_seq_len

        print0(f"Paired Head, layer {layer_idx}")
        assert self.hdim == self.dim, "num_heads * head_dim must equal model_dim"
        std = self.dim ** -0.5
        bound = (3 ** 0.5) * std
        self.qkvo_w = nn.Parameter(torch.empty(self.dim * 4, self.hdim, dtype=torch.bfloat16))
        self.qkvo_w.label = 'attn'

        with torch.no_grad():
            self.qkvo_w[:self.dim * 3].uniform_(-bound, bound)
            self.qkvo_w[self.dim * 3:].zero_()

    def forward(self, x: Tensor, attn_args: AttnArgs):
        B, T = x.size(0), x.size(1) # batch size, sequence length
        assert B == 1, "varlen sequences requires B == 1"
        layer_cache = attn_args.kv_cache
        if layer_cache is None and self.training:
            assert T % 16 == 0
        # unpack attention args
        yarn = attn_args.yarn
        ve, sa_lambdas = attn_args.ve, attn_args.sa_lambdas
        seqlens, bm_size = attn_args.seqlens, attn_args.bm_size
        attn_gate_w, ve_gate_w = attn_args.attn_gate_w, attn_args.ve_gate_w

        q, k, v = F.linear(x, sa_lambdas[0] * self.qkvo_w[:self.dim * 3].type_as(x)).view(B, T, 3 * self.num_heads, self.head_dim).chunk(3, dim=-2)
        q, k = norm(q), norm(k)

        # BUG (deferred): YarnPairedHead rotates even/odd heads as (2t, 2t+1) while view(B, T*2, H//2, D) pairs (h, h + H//2).
        # delay q,k reshape until rotary makes data contiguous, to enable view (non-copy)
        q = q.view(B, T, self.num_heads // 2, self.head_dim * 2)
        k = k.view(B, T, self.num_heads // 2, self.head_dim * 2)
        v = v.reshape(B, T*2, self.num_heads//2, self.head_dim)

        if attn_args.rotary_f1 is not None and attn_args.rotary_f2 is not None:
            q = yarn.rotary_with_factors(q, attn_args.rotary_f1, attn_args.rotary_f2)
            k = yarn.rotary_with_factors(k, attn_args.rotary_f1, attn_args.rotary_f2)
        else:
            q, k = yarn.rotary(q, attn_args.pos), yarn.rotary(k, attn_args.pos)

        q = q.view(B, T*2, self.num_heads//2, self.head_dim)
        k = k.view(B, T*2, self.num_heads//2, self.head_dim)

        if ve is not None:
            ve_gate_out = 2 * torch.sigmoid(F.linear(x[..., :12], ve_gate_w)).view(B, T*2, self.num_heads//2, 1)
            v = v + ve_gate_out * ve.view_as(v)

        if layer_cache is not None:
            slot_pos = 2 * attn_args.cache_pos
            slot_len = 2 * T
            layer_cache.k[:, slot_pos:slot_pos + slot_len].copy_(k.to(layer_cache.k.dtype))
            layer_cache.v[:, slot_pos:slot_pos + slot_len].copy_(v.to(layer_cache.v.dtype))
            y = _cached_attention(
                q.to(layer_cache.k.dtype),
                layer_cache.k,
                layer_cache.v,
                cache_pos=slot_pos,
                q_len=slot_len,
                bm_size=bm_size,
                softmax_scale=yarn.attn_scale,
            ).to(x.dtype)
            y = y.reshape(B, T, self.num_heads, self.head_dim)
        else:
            max_len = self.seq_len if self.training else self.max_seq_len

            # paired head correction
            seqlens = 2 * seqlens
            max_len = 2 * max_len

            y = _flash_attn_output(
                flash_attn_interface.flash_attn_varlen_func(q[0], k[0], v[0], cu_seqlens_q=seqlens, cu_seqlens_k=seqlens,
                                                            max_seqlen_q=max_len, max_seqlen_k=max_len,
                                                            causal=True, softmax_scale=yarn.attn_scale, window_size=(bm_size, 0))
            )

            y = y.view(B, T, self.num_heads, self.head_dim)
        y = y * torch.sigmoid(F.linear(x[..., :12], attn_gate_w)).view(B, T, self.num_heads, 1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = F.linear(y, sa_lambdas[1] * self.qkvo_w[self.dim * 3:].type_as(y))
        return y 

