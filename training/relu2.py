"""Memory-efficient ReLU^2 activation that saves only output h = relu(z)^2 for backward.

Because h = relu(z)^2 >= 0 everywhere, relu(z) = sqrt(h) identically and
dL/dz = dL/dh * 2 * sqrt(h). Saving h (already retained by the downstream W2 GEMM)
instead of both z and h eliminates ~25 GiB of activation HBM on 8B models,
unlocking act_mem_budget=1.0 (zero activation recomputation) on 1x and 2x B300.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _relu2_fwd_kernel(Z_ptr, H_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        z = tl.load(Z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(z, 0.0)
        h = r * r
        tl.store(H_ptr + offs, h.to(H_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _relu2_bwd_kernel(H_ptr, DH_ptr, DZ_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dh = tl.load(DH_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dz = dh * (2.0 * tl.sqrt(tl.maximum(h, 0.0)))
        tl.store(DZ_ptr + offs, dz.to(DZ_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op("mx_re1n::relu2_fwd", mutates_args=())
def _relu2_fwd_op(z: Tensor) -> Tensor:
    z_c = z.contiguous()
    h = torch.empty_like(z_c)
    if _HAS_TRITON and z_c.is_cuda and z_c.numel() > 0:
        n = z_c.numel()
        BLOCK = 4096
        _relu2_fwd_kernel[(triton.cdiv(n, BLOCK),)](z_c, h, n, BLOCK=BLOCK, num_warps=8)
        return h
    return F.relu(z_c).square()


@_relu2_fwd_op.register_fake
def _(z: Tensor) -> Tensor:
    return torch.empty_like(z)


@torch.library.custom_op("mx_re1n::relu2_bwd", mutates_args=())
def _relu2_bwd_op(h: Tensor, dh: Tensor) -> Tensor:
    h_c = h.contiguous()
    dh_c = dh.contiguous()
    dz = torch.empty_like(h_c)
    if _HAS_TRITON and h_c.is_cuda and h_c.numel() > 0:
        n = h_c.numel()
        BLOCK = 4096
        _relu2_bwd_kernel[(triton.cdiv(n, BLOCK),)](h_c, dh_c, dz, n, BLOCK=BLOCK, num_warps=8)
        return dz
    return (dh_c.float() * (2.0 * h_c.float().clamp_min(0.0).sqrt())).to(h_c.dtype)


@_relu2_bwd_op.register_fake
def _(h: Tensor, dh: Tensor) -> Tensor:
    return torch.empty_like(h)


def _relu2_setup(ctx, inputs, output):
    ctx.save_for_backward(output)


def _relu2_backward(ctx, dh: Tensor):
    (h,) = ctx.saved_tensors
    if dh is None:
        return None
    return _relu2_bwd_op(h, dh)


_relu2_fwd_op.register_autograd(_relu2_backward, setup_context=_relu2_setup)


def relu2(z: Tensor) -> Tensor:
    if os.environ.get("USE_SAVE_H_RELU2", "1") == "1" and z.is_cuda and torch.is_grad_enabled():
        return _relu2_fwd_op(z)
    return F.relu(z).square()
