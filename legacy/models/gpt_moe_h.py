import torch.nn.functional as F
import math
import torch
from torch import Tensor, nn
from dataclasses import dataclass
import os
import warnings, types
from typing import Callable, List

from training.schedulers import ForwardScheduleConfig
from training.runtime import print0
# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the model


def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))

class CastedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, use_fp8=False, x_s=1.0, w_s=1.0, grad_s=1.0):
        super().__init__(in_features, out_features, bias=False)
        self.use_fp8 = use_fp8
        self.x_s = x_s
        self.w_s = w_s
        self.grad_s = grad_s

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.zero_()  # @Grad62304977 and others

    def forward(self, x: Tensor):
        if self.use_fp8 and self.training:
            _x = x.flatten(0, -2)
            out: Tensor = torch.ops.nanogpt.mm(_x, self.weight, x_s=self.x_s, w_s=self.w_s, grad_s=self.grad_s)[0]
            return out.reshape(*x.shape[:-1], -1)
        else:
            return F.linear(x, self.weight.type_as(x))


# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the model

class Yarn(nn.Module):
    def __init__(self, head_dim, max_seq_len, block_size, device):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.device = device
        self.reset()

    def rotary(self, x_BTHD, pos: torch.Tensor | None = None):
        if pos is None:
            assert self.factor1.size(0) >= x_BTHD.size(-3)
            factor1, factor2 = (
                self.factor1[None, : x_BTHD.size(-3), None, :],
                self.factor2[None, : x_BTHD.size(-3), None, :],
            )
        else:
            factor1, factor2 = self.factor1[pos], self.factor2[pos]
            factor1, factor2 = factor1[None, :, None, :], factor2[None, :, None, :]
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return factor1 * x_BTHD + factor2 * x_flip

    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=self.head_dim//4, dtype=torch.float32, device=self.device)
        angular_freq = angular_freq.repeat_interleave(2)
        # half-truncate RoPE by @YouJiacheng (w/ base freq tuning)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(self.head_dim//2)])
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.device)
        theta = torch.outer(t, angular_freq)
        self.factor1 = nn.Buffer(
            theta.cos().to(torch.bfloat16), persistent=False
        )
        self.factor2 = nn.Buffer(
            theta.sin().to(torch.bfloat16), persistent=False
        )
        self.factor2[..., 1::2] *= -1
        self.angular_freq = angular_freq
        # start with 0.1, inspired by 0.12 from @leloykun and learnable scalars used by @brendanh0gan https://x.com/hi_tysam/status/1879693583898591283
        self.attn_scale = 0.1

    def apply(self, old_window: int, new_window: int, alpha: int=1, beta: int=32):
        rotations = self.block_size * old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.angular_freq.device)
        theta = torch.outer(t, self.angular_freq)
        self.factor1.copy_(theta.cos())
        self.factor2.copy_(theta.sin())
        self.factor2[..., 1::2] *= -1
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1

class YarnPairedHead(nn.Module):
    def __init__(self, head_dim, max_seq_len, block_size, device):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.device = device
        self.reset()

    def rotary(self, x_BTHD, pos: torch.Tensor | None = None):
        if pos is None:
            assert self.factor1.size(0) >= x_BTHD.size(-3)
            factor1, factor2 = (
                self.factor1[None, : x_BTHD.size(-3), None, :],
                self.factor2[None, : x_BTHD.size(-3), None, :],
            )
        else:
            factor1, factor2 = self.factor1[pos], self.factor2[pos]
            factor1, factor2 = factor1[None, :, None, :], factor2[None, :, None, :]
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return factor1 * x_BTHD + factor2 * x_flip

    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=self.head_dim//4, dtype=torch.float32, device=self.device)
        angular_freq = angular_freq.repeat_interleave(2)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(self.head_dim//2)])
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.device)
        t_even = 2 * t
        t_odd = 2 * t + 1
        theta1 = torch.outer(t_even, angular_freq)
        theta2 = torch.outer(t_odd, angular_freq)
        self.factor1 = nn.Buffer(
            torch.cat((theta1.cos(),theta2.cos()), dim=-1).to(torch.bfloat16), 
            persistent=False
        )
        self.factor2 = nn.Buffer(
            torch.cat((theta1.sin(),theta2.sin()), dim=-1).to(torch.bfloat16), 
            persistent=False
        )
        self.factor2[..., 1::2] *= -1
        self.angular_freq = angular_freq
        # start with 0.1, inspired by 0.12 from @leloykun and learnable scalars used by @brendanh0gan https://x.com/hi_tysam/status/1879693583898591283
        self.attn_scale = 0.1

    def apply(self, old_window: int, new_window: int, alpha: int=1, beta: int=32):
        rotations = self.block_size * old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.angular_freq.device)
        t_even = 2 * t
        t_odd = 2 * t + 1
        theta1 = torch.outer(t_even, self.angular_freq)
        theta2 = torch.outer(t_odd, self.angular_freq)
        self.factor1.copy_(torch.cat((theta1.cos(),theta2.cos()), dim=-1))
        self.factor2.copy_( torch.cat((theta1.sin(),theta2.sin()), dim=-1))
        self.factor2[..., 1::2] *= -1
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1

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
        flash_attn_varlen_func=lambda q, k, v, **kwargs: _naive_flash_attn_varlen(
            q,
            k,
            v,
            causal=kwargs.get("causal", True),
            softmax_scale=kwargs.get("softmax_scale", None),
            cu_seqlens_q=kwargs.get("cu_seqlens_q"),
            cu_seqlens_k=kwargs.get("cu_seqlens_k"),
            window_size=kwargs.get("window_size", (-1, -1)),
        )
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
            from flash_attn.cute import flash_attn_varlen_func

            print0("Using FlashAttention-4 cute backend")
            return types.SimpleNamespace(flash_attn_varlen_func=flash_attn_varlen_func)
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
        q, k = yarn.rotary(q, attn_args.pos), yarn.rotary(k, attn_args.pos)

        if key_offset:
            # shift keys forward for the stationary head dims. Enables 1-layer induction.
            if attn_args.pos is not None:
                # segment starts must keep their own keys (no key from the previous segment)
                b_mask = attn_args.pos[1:] == 0
                if b_mask.any():
                    saved = [
                        k[:, 1:, :, sl][:, b_mask].clone()
                        for sl in (slice(self.head_dim // 4, self.head_dim // 2), slice(3 * self.head_dim // 4, None))
                    ]
                    k[:, 1:, :, self.head_dim // 4:self.head_dim // 2] = k[:, :-1, :, self.head_dim // 4:self.head_dim // 2]
                    k[:, 1:, :, 3 * self.head_dim // 4:] = k[:, :-1, :, 3 * self.head_dim // 4:]
                    for sl, sv in zip(
                        (slice(self.head_dim // 4, self.head_dim // 2), slice(3 * self.head_dim // 4, None)),
                        saved,
                    ):
                        k[:, 1:, :, sl][:, b_mask] = sv
                else:
                    k[:, 1:, :, self.head_dim // 4:self.head_dim // 2] = k[:, :-1, :, self.head_dim // 4:self.head_dim // 2]
                    k[:, 1:, :, 3 * self.head_dim // 4:] = k[:, :-1, :, 3 * self.head_dim // 4:]
            else:
                k[:, 1:, :, self.head_dim // 4:self.head_dim // 2] = k[:, :-1, :, self.head_dim // 4:self.head_dim // 2]
                k[:, 1:, :, 3 * self.head_dim // 4:] = k[:, :-1, :, 3 * self.head_dim // 4:]
        
        if ve is not None:
            ve_gate_out = 2 * torch.sigmoid(F.linear(x[..., :12], ve_gate_w)).view(B, T, self.num_heads, 1)
            v = v + ve_gate_out * ve.view_as(v) # @ KoszarskyB & @Grad62304977

        max_len = self.seq_len if self.training else self.max_seq_len

        # use flash_attn over flex_attn @varunneal. flash_attn_varlen suggested by @YouJiacheng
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
        assert T % 16 == 0
        # unpack attention args
        yarn = attn_args.yarn
        ve, sa_lambdas = attn_args.ve, attn_args.sa_lambdas
        seqlens, bm_size = attn_args.seqlens, attn_args.bm_size
        attn_gate_w, ve_gate_w = attn_args.attn_gate_w, attn_args.ve_gate_w

        q, k, v = F.linear(x, sa_lambdas[0] * self.qkvo_w[:self.dim * 3].type_as(x)).view(B, T, 3 * self.num_heads, self.head_dim).chunk(3, dim=-2)        
        q, k = norm(q), norm(k)

        # delay q,k reshape until rotary makes data contiguous, to enable view (non-copy)
        q = q.view(B, T, self.num_heads // 2, self.head_dim * 2)
        k = k.view(B, T, self.num_heads // 2, self.head_dim * 2)
        v = v.reshape(B, T*2, self.num_heads//2, self.head_dim)

        q, k = yarn.rotary(q, attn_args.pos), yarn.rotary(k, attn_args.pos)

        q = q.view(B, T*2, self.num_heads//2, self.head_dim)
        k = k.view(B, T*2, self.num_heads//2, self.head_dim)

        if ve is not None:
            ve_gate_out = 2 * torch.sigmoid(F.linear(x[..., :12], ve_gate_w)).view(B, T*2, self.num_heads//2, 1)
            v = v + ve_gate_out * ve.view_as(v)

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


class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int):
        super().__init__()
        # Transposed layout to match attention weights
        self.c_fc = nn.Parameter(torch.empty(hdim, dim, dtype=torch.bfloat16))
        self.c_proj = nn.Parameter(torch.empty(hdim, dim, dtype=torch.bfloat16))
        # label all modules for explicit optimizer grouping
        self.c_fc.label = 'mlp'
        self.c_proj.label = 'mlp'
        self.c_proj.lr_mul = 2.

        std = 0.5 * (dim ** -0.5)
        bound = (3 ** 0.5) * std # improved init scale by @YouJiacheng
        with torch.no_grad():
            self.c_fc.uniform_(-bound, bound)
            self.c_proj.zero_() # zero init suggested by @Grad62304977

    def forward(self, x: Tensor):
        x = F.linear(x, self.c_fc.type_as(x))
        x = F.relu(x).square() # https://arxiv.org/abs/2109.08668v2; ~1-2% better than GELU; suggested by @SKYLINEZ007 and @Grad62304977
        x = F.linear(x, self.c_proj.T.type_as(x))
        return x

# Moe 
class MoeLayer(nn.Module):
    def __init__(self, experts: List[nn.Module], gate: nn.Module, config):
        super().__init__()
        assert len(experts) > 0
        self.experts = nn.ModuleList(experts)
        self.gate = gate
        self.gate.weight.label = "moe_gate"
        self.num_experts_per_tok = config.num_experts_per_tok
        self.config = config
        self.num_experts = len(experts)

        max_tokens = getattr(config, "moe_max_tokens", config.seq_len)
        cap_factor = getattr(config, "moe_capacity_factor", 1.25)
        self.expert_capacity = math.ceil(
            cap_factor * max_tokens * self.num_experts_per_tok / self.num_experts
        )

        if config.use_shared_expert:
            self.shared_expert = MLP(config.hidden_size, config.moe_intermediate_size)
            self.shared_expert_gate = nn.Linear(
                config.hidden_size, 1, bias=False, dtype=torch.bfloat16
            )
            self.shared_expert_gate.weight.label = "moe_shared_gate"

        self.register_buffer("trace_cum", torch.zeros(len(experts), dtype=torch.long))

    def _stack_expert_weights(self, dtype):
        # c_fc: [E, H, D]
        fc_w = torch.stack([e.c_fc for e in self.experts], dim=0).to(dtype)
        # c_proj: [E, H, D]
        proj_w = torch.stack([e.c_proj for e in self.experts], dim=0).to(dtype)
        return fc_w, proj_w

    def forward(self, inputs: torch.Tensor):
        inputs_squashed = inputs.view(-1, inputs.shape[-1])   # [T, D]
        T, D = inputs_squashed.shape
        E = self.num_experts
        K = self.num_experts_per_tok
        C = self.expert_capacity

        gate_logits = self.gate(inputs_squashed)              # [T, E]
        topk_vals, topk_idx = torch.topk(gate_logits, K, dim=-1)   # [T, K], [T, K]
        weights = F.softmax(topk_vals, dim=-1, dtype=torch.float).to(inputs_squashed.dtype)

        flat_experts = topk_idx.reshape(-1)                   # [T*K]
        flat_weights = weights.reshape(-1)                    # [T*K]
        flat_tokens = (
            torch.arange(T, device=inputs_squashed.device)
            .unsqueeze(1)
            .expand(T, K)
            .reshape(-1)
        )                                                     # [T*K]

        with torch.no_grad():
            self.trace_cum += torch.bincount(flat_experts, minlength=E)

        # sort assignments by expert
        order = torch.argsort(flat_experts)
        sorted_experts = flat_experts[order]                  # [T*K]
        sorted_tokens = flat_tokens[order]                    # [T*K]
        sorted_weights = flat_weights[order]                  # [T*K]

        # counts per expert
        counts = torch.bincount(sorted_experts, minlength=E)  # [E]
        starts = counts.cumsum(0) - counts                    # [E]

        # slot inside each expert buffer
        pos = torch.arange(sorted_experts.numel(), device=inputs_squashed.device)
        slot = pos - torch.repeat_interleave(starts, counts)  # [T*K]

        # fixed-capacity packing for compile-friendly shapes
        valid = slot < C

        packed_x = torch.zeros(
            (E, C, D),
            device=inputs_squashed.device,
            dtype=inputs_squashed.dtype,
        )

        packed_x.index_put_(
            (sorted_experts[valid], slot[valid]),
            inputs_squashed[sorted_tokens[valid]],
            accumulate=False,
        )

        fc_w, proj_w = self._stack_expert_weights(inputs_squashed.dtype)
        # fc_w:   [E, H, D]
        # proj_w: [E, H, D]

        # [E, C, D] x [E, D, H] -> [E, C, H]
        hidden = torch.bmm(packed_x, fc_w.transpose(1, 2))
        hidden = F.relu(hidden).square()

        # [E, C, H] x [E, H, D] -> [E, C, D]
        packed_out = torch.bmm(hidden, proj_w)

        gathered_out = packed_out[sorted_experts[valid], slot[valid]]   # [N_valid, D]
        gathered_out = gathered_out * sorted_weights[valid].unsqueeze(-1)

        results = torch.zeros_like(inputs_squashed)
        results.index_add_(0, sorted_tokens[valid], gathered_out)

        if self.config.use_shared_expert:
            shared_expert_output = self.shared_expert(inputs_squashed)
            shared_gate_out = self.shared_expert_gate(inputs_squashed)
            final_shared_expert_output = torch.sigmoid(torch.sigmoid(shared_gate_out)) * shared_expert_output
            results += final_shared_expert_output

        return results.view_as(inputs), gate_logits


class Block(nn.Module): 
    def __init__(self, dim: int, 
                 num_experts: int, 
                 num_experts_per_tok: int, 
                 head_dim: int, 
                 num_heads: int, 
                 layer_idx: int, 
                 use_paired_head: bool, 
                 seq_len: int, 
                 max_seq_len: int,
                 config):
        
        super().__init__()
        # skip attention of blocks.6 (the 7th layer) by @YouJiacheng
        if use_paired_head:
            self.attn = PairedHeadCausalSelfAttention(dim, head_dim, num_heads, layer_idx, seq_len, max_seq_len)
        else: 
            self.attn = CausalSelfAttention(dim, head_dim, num_heads, layer_idx, seq_len, max_seq_len) if layer_idx != 6 else None
        # skip MLP blocks for first MLP layer by @EmelyanenkoK
        # self.mlp = MLP(dim) 

        # Вместо feed_forward - moe 
        self.moe = MoeLayer( 
            experts=[MLP(config.hidden_size, config.moe_intermediate_size) for _ in range(num_experts)],
            gate=nn.Linear(dim, num_experts, bias=False),
            config=config
        ) 
    '''
    def forward(self, x: Tensor, attn_args: AttnArgs):
        if self.attn is not None:
            x = x + self.attn(norm(x), attn_args)
        if self.moe is not None:
            x = x + self.moe(norm(x))
        return x
    '''
    def forward(self, x: Tensor, attn_args: AttnArgs):
        layer_gate_logits = None

        if self.attn is not None:
            x = x + self.attn(norm(x), attn_args)
        if self.moe is not None:
            expert_out, layer_gate_logits = self.moe(norm(x))
            x = x + expert_out

        return x, layer_gate_logits


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2, 
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.
    """

    # accept only tensor gate_logits (either shape (L, T, E) or (L*T, E)) ===
    if gate_logits is None:
        return 0

    # now require tensor input (no tuples/lists). give clear error if wrong type.
    if not isinstance(gate_logits, torch.Tensor):
        raise ValueError(
            "load_balancing_loss_func now accepts only a tensor 'gate_logits' "
            "of shape (L, T, E) or (L*T, E). Please pass a single tensor, not a tuple/list."
        )
    compute_device = gate_logits.device

    # normalize to concatenated 2D tensor of shape (L*T, E)
    if gate_logits.dim() == 3:
        # (L, T, E) -> (L*T, E)
        concatenated_gate_logits = gate_logits.reshape(-1, gate_logits.size(-1)).to(compute_device)
    elif gate_logits.dim() == 2:
        # already (L*T, E)
        concatenated_gate_logits = gate_logits.to(compute_device)
    else:
        raise ValueError("gate_logits tensor must be 2D (L*T, E) or 3D (L, T, E)")

    routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)

        # Compute the mask that masks all padding tokens as 0 with the same shape of expert_mask
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )
        # Compute the mask that masks all padding tokens as 0 with the same shape of tokens_per_expert
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )
        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )
    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


# -----------------------------------------------------------------------------
# The main model

def next_multiple_of_n(v: float | int, *, n: int):
    return next(x for x in range(n, int(v) + 1 + n, n) if x >= v)


class GPT(nn.Module):
    def __init__(self, vocab_size: int, 
                    num_layers: int, 
                    num_heads: int, 
                    num_experts: int, 
                    num_experts_per_tok: int, 
                    head_dim: int, 
                    model_dim: int, 
                    seq_len: int, 
                    max_seq_len: int, 
                    use_paired_head: bool, 
                    block_size: int, 
                    world_size: int, 
                    device: str, 
                    config,
                    ws: tuple | None = None):
        super().__init__()
        self.num_layers = num_layers
        self.block_size = block_size
        self.ws = ws
        self.device = device
        self.config = config
        vocab_size = next_multiple_of_n(vocab_size, n=128)

        self.smear_gate = CastedLinear(12, 1)
        self.smear_gate.weight.label = 'smear_gate'
        self.smear_gate.weight.lr_mul = 0.01
        self.smear_gate.weight.wd_mul = 0.0

        self.skip_gate = CastedLinear(12, 1)
        self.skip_gate.weight.label = 'skip_gate'
        self.skip_gate.weight.lr_mul = 0.05
        self.skip_gate.weight.wd_mul = 0.0

        # token value embeddings by @KoszarskyB - inspired by @Grad62304977's value residual implementation following https://arxiv.org/abs/2410.17897
        # value embedding code simplification inspired by @ragulpr https://github.com/KellerJordan/modded-nanogpt/pull/78
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        for embed in self.value_embeds:
            nn.init.zeros_(embed.weight)
        for ve in self.value_embeds:
            ve.weight.label = 'value_embed'
        
        # parameter banks for attention and value embedding gate weights
        self.attn_gate_bank = nn.Parameter(torch.zeros(num_layers-1, num_heads, 12)) # (layers - 1)
        self.attn_gate_bank.label = 'attn_gate_bank'
        self.ve_gate_bank = nn.Parameter(torch.zeros((num_layers-1)//2, num_heads, 12)) # (layers - 1) / 2
        self.ve_gate_bank.label = 've_gate_bank'

        self.paired_head_layers = [0, 2, 5, 9] if use_paired_head else []
        if use_paired_head:
            print0(f"Paired Head On")
        else:
            print0(f"Paired Head Off")

        self.blocks = nn.ModuleList([Block(model_dim, num_experts, num_experts_per_tok, head_dim, num_heads, i, i in self.paired_head_layers, seq_len, max_seq_len, config) for i in range(num_layers)])
        self.yarn = Yarn(head_dim, max_seq_len, block_size, device)
        self.yarn_paired_head = YarnPairedHead(head_dim, max_seq_len, block_size, device)
        # there are only 50257 unique GPT-2 tokens; we extend to nearest multiple of 128 for efficiency.
        # suggested to me by @Grad62304977. this originates from Karpathy's experiments.
        use_fp8 = not os.environ.get("DISABLE_FP8", False)

        self.lm_head = CastedLinear(model_dim, vocab_size, use_fp8=use_fp8, x_s=100/448, w_s=1.6/448, grad_s=0.75/448)
        nn.init.normal_(self.lm_head.weight, mean=0, std=0.005)
        self.lm_head.weight.label = 'lm_head'

        self.embed = nn.Embedding(vocab_size, model_dim)
        self.embed.weight.label = 'embed'

        # x0_lambdas separated out for different optimizer treatment (no beta smoothing)
        self.x0_lambdas = nn.Parameter(torch.zeros(num_layers))
        self.x0_lambdas.label = 'x0_lambdas'
        self.x0_lambdas.lr_mul = 5.0
        self.x0_lambdas.wd_mul = 0.0

        pad = (-num_layers * 3 - 3) % world_size  # updated: 3*num_layers instead of 4*
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    1.1 * torch.ones(num_layers),  # resid lambdas. 1.1 init such that layer i weight is i^(num_layers-i).
                    *[torch.tensor([0.5, 1.0]) for _ in range(num_layers)],  # SA lambdas
                    torch.zeros(1), # smear_lambda
                    0.5*torch.ones(1), # backout_lambda
                    -1.5 * torch.ones(1),  # skip_lambda -> σ(-1.5) ≈ 0.18
                    torch.ones(pad),
                ]
            )
        )

        self.scalars.label = 'scalars'
        # set learning rates
        for param in self.value_embeds.parameters():
            param.lr_mul = 75.
            param.wd_mul = 5.
        for param in self.embed.parameters():
            param.wd_mul = 150.
        for param in self.lm_head.parameters():
            param.wd_mul = 150.
        self.scalars.lr_mul = 5.0
        self.scalars.wd_mul = 0.0

        self.split_embed = False

    def forward(self, input_seq: Tensor, target_seq: Tensor = None, 
                seqlens: Tensor = None, schedule_cfg: ForwardScheduleConfig = None, step: int = None,
                pos: Tensor = None):
        assert input_seq.ndim == 1

        # unpack schedule_cfg
        if schedule_cfg:
            mtp_weights, ws_short, ws_long = schedule_cfg.mtp_weights, schedule_cfg.ws_short, schedule_cfg.ws_long
            n_predict = mtp_weights.size(0) if mtp_weights is not None else 1
        else:
            ws_short, ws_long = self.ws # correct ws init for generate
            n_predict = 1

        # set configs
        skip_connections = []
        skip_in = [3] # long attention window on layer 3
        skip_out = [6] # no attn op on layer 6
        x_backout = None
        backout_layer = 7

        # set lambdas
        resid_lambdas = self.scalars[: 1 * self.num_layers]
        x0_lambdas = self.x0_lambdas
        sa_lambdas = self.scalars[1 * self.num_layers: 3 * self.num_layers].view(-1, 2)
        smear_lambda = self.scalars[3 * self.num_layers]
        backout_lambda = self.scalars[3 * self.num_layers+1]
        skip_lambda = self.scalars[3 * self.num_layers+2]

        # set block masks and key shift
        short_bm = ws_short * self.block_size
        long_bm = ws_long * self.block_size
        #bm_sizes = [short_bm, short_bm, short_bm, long_bm, short_bm, short_bm, None, short_bm, short_bm, short_bm, long_bm]
        bm_sizes = [short_bm] * (self.num_layers-1)
        for i_in in skip_in:
            bm_sizes[i_in] = long_bm
        for i_out in skip_out:
            bm_sizes[i_out] = None
        bm_sizes += [long_bm] 

        assert len(bm_sizes) == self.num_layers
        key_offset = [b==long_bm for b in bm_sizes] # apply partial key offset to long windows

        # weight-tied: use lm_head.weight for embedding lookup (or separate embed after split)
        if self.split_embed:
            x = self.embed(input_seq)
        else:
            x = F.embedding(input_seq, self.lm_head.weight)
        ve = [value_embed(input_seq) for value_embed in self.value_embeds]
        # 012 ... 012 structure on token value embeddings by @YouJiacheng, improved on @leloykun's U-net structure
        # dropping first layer updates this to .12 ... 012
        ve = [ve[1], ve[2]] + [None] * (self.num_layers - 5) + [ve[0], ve[1], ve[2]]
        assert len(ve) == self.num_layers

        # smear token embed forward 1 position @classiclarryd
        smear_gate_out = smear_lambda * torch.sigmoid(self.smear_gate(x[1:, :self.smear_gate.weight.size(-1)]))
        if pos is not None:
            # do not smear across varlen segment boundaries (segment starts keep their own position 0)
            smear_gate_out = smear_gate_out * (pos[1:] != 0).to(x.dtype)[:, None]
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        # unbind gate banks to avoid select_backwards kernel
        ag = [w.bfloat16() for w in self.attn_gate_bank.unbind(0)] 
        veg = [w.bfloat16() for w in self.ve_gate_bank.unbind(0)]
        attn_gates = ag[:6] + [None] + ag[6:]
        ve_gates = [veg[0], veg[1]] + [None] * (self.num_layers - 5) + [veg[2], veg[3], veg[4]]
        assert len(attn_gates) == self.num_layers
        assert len(ve_gates) == self.num_layers

        # moe: create tensor for tracking aux loss 
        batch_size, sequence_length, _ = x.shape
        T = batch_size * sequence_length
        # Сколько MoE-слоёв в модели (те блоки, у которых есть .moe)
        num_moe_layers = sum(1 for b in self.blocks if getattr(b, "moe", None) is not None)
        if num_moe_layers > 0:
            num_experts = self.config.num_experts
            # используем float32 для логитов для стабильности
            gate_logits_tensor = torch.zeros((num_moe_layers, T, num_experts), device=x.device, dtype=torch.float32)
            _moe_write_idx = 0

        for i in range(self.num_layers):
            yarn = self.yarn_paired_head if i in self.paired_head_layers else self.yarn
            attn_args = AttnArgs(
                ve=ve[i],
                sa_lambdas=sa_lambdas[i],
                seqlens=seqlens,
                bm_size=bm_sizes[i],
                yarn=yarn,
                key_offset=key_offset[i],
                attn_gate_w=attn_gates[i],
                ve_gate_w=ve_gates[i],
                pos=pos,
            )
            if i in skip_out:
                skip_gate_out = torch.sigmoid(skip_lambda) * 2 * torch.sigmoid(self.skip_gate(x0[..., :self.skip_gate.weight.size(-1)]))
                x = x + skip_gate_out * skip_connections.pop()
            if i == 0:
                x = (resid_lambdas[0] + x0_lambdas[0]) * x
            else:
                x = resid_lambdas[i] * x + x0_lambdas[i] * x0

            # Blocks 
            x, layer_gate_logits = self.blocks[i](x, attn_args)

            # writes gate logits 
            if layer_gate_logits is not None:
                # shape (T, num_experts)
                assert layer_gate_logits.dim() == 2 and layer_gate_logits.size(0) == T, (
                    f"Expected layer_gate_logits shape (T, E) with T={T}, got {tuple(layer_gate_logits.shape)}"
                )
                gate_logits_tensor[_moe_write_idx].copy_(layer_gate_logits.to(torch.float32))
                _moe_write_idx += 1

            if i in skip_in:
                skip_connections.append(x)
            if i == backout_layer:
                x_backout = x

        # back out contributions from first 7 layers that are only required for downstream context and not direct prediction
        x -= backout_lambda * x_backout
        x = norm(x)
        logits = self.lm_head(x)
        # @Grad62304977 added tanh softcapping following Gemma 2 paper, @KoszarskyB reduced it from 30 to 15
        # @YouJiacheng shifted it by +15 (2*sigmoid(2*x)=tanh(x)+1). @classiclarryd updated to 23*sigmoid((logits+5)/7.5)
        logits = 23 * torch.sigmoid((logits + 5) / 7.5)
        logits_for_loss = logits.float() if not self.training else logits

        if self.training and n_predict > 1:
            # Multi-token prediction: take loss of the weighted average of next n_predict tokens
            logits_flat = logits_for_loss.view(-1, logits_for_loss.size(-1))
            idx = F.pad(target_seq, (0, n_predict - 1)).unfold(0, n_predict, 1)  # [T, n_predict] of shifted targets
            target_logits = logits_flat.gather(1, idx)
            cross_entropy = torch.logsumexp(logits_flat, dim=-1).unsqueeze(1) - target_logits
            for k in range(1, n_predict):  # zero out preds past end of sequence
                cross_entropy[-k:, k] = 0
            loss = (cross_entropy * mtp_weights).sum()
        elif self.training:
            loss = F.cross_entropy(logits_for_loss.view(-1, logits_for_loss.size(-1)), target_seq, reduction="sum")
        elif target_seq is None:
            return logits
        else:
            loss = F.cross_entropy(logits_for_loss.view(-1, logits_for_loss.size(-1)), target_seq, reduction="mean")
        
        aux_loss = 0 
        if self.training and self.config.use_aux_loss == True:
            assert gate_logits_tensor is not None and _moe_write_idx > 0
            # если записали меньше, чем ожидали — обрежем
            if _moe_write_idx != gate_logits_tensor.size(0):
                gate_logits_tensor = gate_logits_tensor[:_moe_write_idx]

            # Передаём тензор формы (L, T, E) прямо в функцию
            aux_loss = load_balancing_loss_func(
                gate_logits=gate_logits_tensor,  # shape (L, T, E)
                num_experts=self.config.num_experts,
                top_k=self.config.num_experts_per_tok,
            )

            aux_loss = self.config.router_aux_loss_coef * aux_loss
            loss = loss + aux_loss

        return loss, aux_loss


    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        eos_token_id: int = 50256,
        pad_token_id: int = 0,
        do_sample: bool = False,
        device: str | torch.device | None = None,
        logit_bias: dict[int, float] | None = None,
        min_new_tokens: int = 0,
        logit_bias_after_tokens: list[int] | None = None,
        token_callback: Callable[[int], bool | None] | None = None,
    ) -> torch.LongTensor:
        """
        Simple generation loop for the GPT model (B==1).
        Returns the full sequence (initial + generated).
        Notes:
         - The model requires sequence length T to be multiple of 16, so we left-pad input to that.
         - Works with B==1 only (model attention asserts that).
        """
        # device
        if device is None:
            device = next(self.parameters()).device
        device = torch.device(device)

        # prepare input
        if isinstance(input_ids, (list, tuple)):
            input_ids = torch.tensor(input_ids, dtype=torch.long, device=device)
        else:
            input_ids = input_ids.to(device).long()

        if input_ids.ndim != 1:
            raise ValueError("generate() expects 1D input_ids (sequence)")

        if input_ids.size(0) == 0:
            raise ValueError("input_ids must contain at least one token")

        # model expects B==1
        # keep original training state and temporarily eval() for generation
        prev_training = self.training
        self.eval()

        seq = input_ids.clone()

        def left_pad_to_multiple(t: torch.LongTensor, multiple: int, pad_id: int):
            L = t.size(0)
            pad_len = (multiple - (L % multiple)) % multiple
            if pad_len == 0:
                return t, 0
            pad = torch.full((pad_len,), pad_id, dtype=t.dtype, device=t.device)
            return torch.cat([pad, t], dim=0), pad_len

        def top_k_top_p_filtering(logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0):
            # logits: 1D tensor (vocab,)
            logits = logits.clone()
            if top_k > 0:
                # keep top_k
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                min_topk = topk_vals[-1]
                logits[logits < min_topk] = -float("Inf")
            if top_p > 0.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                # remove tokens with cumulative prob above top_p
                cutoff = cumulative_probs > top_p
                # keep at least first token
                cutoff[0] = False
                if cutoff.any():
                    # set those logits to -inf
                    indices_to_remove = sorted_indices[cutoff]
                    logits[indices_to_remove] = -float("Inf")
            return logits

        try:
            for _ in range(max_new_tokens):
                # prepare padded input for model (left-pad to multiple of 16)
                input_for_model, pad_len = left_pad_to_multiple(seq, 16, pad_token_id)
                T = input_for_model.size(0)
                # seqlens for single sequence concatenation expected by flash_attn_varlen: [0, T]
                seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)

                # forward -- returns logits (B, T, V)
                logits = self.forward(input_for_model, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                # logits has shape (1, T, V) as in forward
                if logits.ndim == 3:
                    last_logits = logits[0, -1, :]  # last position logits
                elif logits.ndim == 2:
                    last_logits = logits[-1, :]
                else:
                    raise RuntimeError("Unexpected logits shape from forward(): %s" % (str(logits.shape),))

                # apply per-token logit bias (e.g. EOS boosting) before temperature,
                # only after the minimum number of new tokens has been generated
                # and optionally only when the last generated token is a "boundary" token.
                generated_len = len(seq) - input_ids.size(0)
                can_bias = (
                    logit_bias
                    and generated_len >= min_new_tokens
                    and (
                        logit_bias_after_tokens is None
                        or (generated_len > 0 and int(seq[-1].item()) in logit_bias_after_tokens)
                    )
                )
                if can_bias:
                    for token_id, bias in logit_bias.items():
                        if 0 <= token_id < last_logits.size(0):
                            last_logits[token_id] += bias

                # apply temperature
                if temperature != 1.0:
                    last_logits = last_logits / max(temperature, 1e-8)

                if repetition_penalty is not None and repetition_penalty != 1.0:
                    # unique previous tokens (seq contains only "real" tokens)
                    # skip the current position (we only consider tokens already in seq)
                    # seq is 1D long tensor on correct device
                    prev_tokens = torch.unique(seq)
                    if prev_tokens.numel() > 0:
                        # ensure indices are valid for vocab size
                        vocab_size = last_logits.size(0)
                        # mask tokens that are in-range (just in case)
                        in_range_mask = prev_tokens < vocab_size
                        if in_range_mask.any():
                            prev_tokens = prev_tokens[in_range_mask]
                            # fancy indexing and conditional scaling:
                            # if logit > 0 -> /= penalty, else *= penalty (same logic as HF)
                            logits_at_prev = last_logits[prev_tokens]
                            # create tensors for two branches
                            pos_mask = logits_at_prev > 0
                            if pos_mask.any():
                                last_logits[prev_tokens[pos_mask]] = logits_at_prev[pos_mask] / repetition_penalty
                            if (~pos_mask).any():
                                last_logits[prev_tokens[~pos_mask]] = logits_at_prev[~pos_mask] * repetition_penalty

                # apply top_k / top_p filtering
                if (top_k and top_k > 0) or (top_p and top_p > 0.0):
                    filtered_logits = top_k_top_p_filtering(last_logits, top_k=top_k, top_p=top_p)
                else:
                    filtered_logits = last_logits

                # sample or greedy
                if do_sample:
                    probs = torch.softmax(filtered_logits, dim=-1)
                    # if all -inf (happens if filtering removed everything), fallback to softmax(original)
                    if torch.isinf(probs).all() or torch.isnan(probs).any() or probs.sum() == 0:
                        probs = torch.softmax(last_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).to(device)
                    next_token_id = int(next_token.item())
                else:
                    # greedy
                    next_token_id = int(torch.argmax(filtered_logits).item())

                # append token (no padding in sequence tensor; seq holds "real" tokens)
                seq = torch.cat([seq, torch.tensor([next_token_id], dtype=torch.long, device=device)], dim=0)

                callback_requested_stop = (
                    bool(token_callback(next_token_id)) if token_callback else False
                )

                if (
                    (eos_token_id is not None and next_token_id == eos_token_id)
                    or callback_requested_stop
                ):
                    break
        finally:
            # restore training state
            if prev_training:
                self.train()
            else:
                self.eval()

        return seq
