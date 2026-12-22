"""Vectorized Triton RMSNorm custom op (fullgraph torch.compile compatible, CPU fallback)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


def _pick_bd(d_dim: int) -> tuple[int, int]:
    bd = triton.next_power_of_2(d_dim)
    if bd < 128:
        bd = 128
    nw = 4 if bd <= 2048 else 8
    return bd, nw


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    y_ptr,
    rstd_ptr,
    D: tl.constexpr,
    BD: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD)
    m = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / D)
    rstd = tl.math.rsqrt(var + EPS)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * D + offs, (x * rstd).to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _rmsnorm_bwd_kernel(
    x_ptr,
    g_ptr,
    rstd_ptr,
    dx_ptr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD)
    m = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dot = tl.sum(g * x, axis=0) * (rstd * rstd * (1.0 / D))
    dx = (g - x * dot) * rstd
    tl.store(dx_ptr + row * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)


@torch.library.custom_op("mx_re1n::triton_rms_norm_fwd", mutates_args=())
def _rms_norm_fwd_op(x: Tensor) -> tuple[Tensor, Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    orig_shape = x.shape
    d_dim = orig_shape[-1]
    x_2d = x.view(-1, d_dim)
    n_rows = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)
    rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    bd, nw = _pick_bd(d_dim)
    eps = torch.finfo(x.dtype).eps
    _rmsnorm_fwd_kernel[(n_rows,)](x_2d, y_2d, rstd, D=d_dim, BD=bd, EPS=eps, num_warps=nw)
    return y_2d.view(orig_shape), rstd


@_rms_norm_fwd_op.register_fake
def _(x: Tensor) -> tuple[Tensor, Tensor]:
    n_rows = x.numel() // x.shape[-1]
    return torch.empty_like(x), torch.empty((n_rows,), device=x.device, dtype=torch.float32)


@torch.library.custom_op("mx_re1n::triton_rms_norm_bwd", mutates_args=())
def _rms_norm_bwd_op(x: Tensor, grad_y: Tensor, rstd: Tensor) -> Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not grad_y.is_contiguous():
        grad_y = grad_y.contiguous()
    orig_shape = x.shape
    d_dim = orig_shape[-1]
    x_2d = x.view(-1, d_dim)
    g_2d = grad_y.view(-1, d_dim)
    n_rows = x_2d.shape[0]
    dx_2d = torch.empty_like(x_2d)
    bd, nw = _pick_bd(d_dim)
    _rmsnorm_bwd_kernel[(n_rows,)](x_2d, g_2d, rstd, dx_2d, D=d_dim, BD=bd, num_warps=nw)
    return dx_2d.view(orig_shape)


@_rms_norm_bwd_op.register_fake
def _(x: Tensor, grad_y: Tensor, rstd: Tensor) -> Tensor:
    return torch.empty_like(x)


def _rms_norm_setup(ctx, inputs, output):
    (x,) = inputs
    _, rstd = output
    ctx.save_for_backward(x, rstd)


def _rms_norm_bwd(ctx, grad_y: Tensor, _grad_rstd: Tensor):
    x, rstd = ctx.saved_tensors
    if grad_y is None:
        return (None,)
    return (_rms_norm_bwd_op(x, grad_y, rstd),)


_rms_norm_fwd_op.register_autograd(_rms_norm_bwd, setup_context=_rms_norm_setup)


def triton_rms_norm(x: Tensor) -> Tensor:
    d_dim = x.size(-1)
    if not x.is_cuda or d_dim > 4096 or x.numel() == 0:
        return F.rms_norm(x, (d_dim,))
    return _rms_norm_fwd_op(x)[0]
