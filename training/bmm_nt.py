"""Bit-exact batched matmul x @ w.transpose(1, 2) with direct contiguous [E, H, D] dw backward.

Eliminates PyTorch's 20x/microbatch out-of-place transpose aten::copy_ ([32, 1664, 3328].T -> [32, 3328, 1664]),
saving ~50 ms/step on 8B MoE-ET with identical math.
"""
from __future__ import annotations
import torch
from torch import Tensor


@torch.library.custom_op("mx_re1n::bmm_nt_fwd", mutates_args=())
def _bmm_nt_fwd(x: Tensor, w: Tensor) -> Tensor:
    return torch.bmm(x, w.transpose(1, 2))


@_bmm_nt_fwd.register_fake
def _(x: Tensor, w: Tensor) -> Tensor:
    return torch.empty((x.shape[0], x.shape[1], w.shape[1]), device=x.device, dtype=x.dtype)


@torch.library.custom_op("mx_re1n::bmm_nt_bwd", mutates_args=())
def _bmm_nt_bwd(dout: Tensor, x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    dx = torch.bmm(dout, w)
    dw = torch.bmm(dout.transpose(1, 2), x)
    return dx, dw


@_bmm_nt_bwd.register_fake
def _(dout: Tensor, x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    return torch.empty_like(x), torch.empty_like(w)


def _setup_bmm_nt(ctx, inputs, output):
    x, w = inputs
    ctx.save_for_backward(x, w)


def _backward_bmm_nt(ctx, dout: Tensor):
    x, w = ctx.saved_tensors
    dx, dw = _bmm_nt_bwd(dout, x, w)
    return dx, dw


_bmm_nt_fwd.register_autograd(_backward_bmm_nt, setup_context=_setup_bmm_nt)


def bmm_nt(x: Tensor, w: Tensor) -> Tensor:
    return _bmm_nt_fwd(x, w)
