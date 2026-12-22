"""Pure-functional fused Triton Softcap + Cross-Entropy (standard and MTP-3) custom ops.

Forward performs one streaming pass over logits and returns ``(loss, lse)``.
Backward performs one streaming pass over logits + ``lse`` and returns ``dL/dz``
scaled by ``dloss``. Zero tensor aliasing, fullgraph-compatible with
``torch.compile`` / AOTAutograd, and supports ``ignore_index < 0`` masking.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _softcap_ce_fwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    lse_ptr,
    stride_row,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rp = logits_ptr + row * stride_row
    tgt = tl.load(targets_ptr + row)

    m_i = -float("inf")
    l_i = 0.0
    ty = 0.0
    for s0 in range(0, V, BV):
        offs = s0 + tl.arange(0, BV)
        m = offs < V
        z = tl.load(rp + offs, mask=m, other=0.0).to(tl.float32)
        y = 23.0 * tl.sigmoid((z + 5.0) * (1.0 / 7.5))
        ym = tl.where(m, y, -float("inf"))
        mn = tl.maximum(m_i, tl.max(ym, axis=0))
        l_i = l_i * tl.exp(m_i - mn) + tl.sum(tl.where(m, tl.exp(y - mn), 0.0), axis=0)
        m_i = mn
        ty += tl.sum(tl.where(offs == tgt, y, 0.0), axis=0)

    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, tl.where(tgt >= 0, lse - ty, 0.0))


@triton.jit
def _softcap_ce_bwd_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    dloss_ptr,
    grad_ptr,
    stride_row,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rp = logits_ptr + row * stride_row
    gp = grad_ptr + row * stride_row
    tgt = tl.load(targets_ptr + row)
    lse = tl.load(lse_ptr + row)
    dloss = tl.load(dloss_ptr).to(tl.float32)
    sc = tl.where(tgt >= 0, (23.0 / 7.5) * dloss, 0.0)
    out_dtype = grad_ptr.dtype.element_ty

    for s0 in range(0, V, BV):
        offs = s0 + tl.arange(0, BV)
        m = offs < V
        z = tl.load(rp + offs, mask=m, other=0.0).to(tl.float32)
        sg = tl.sigmoid((z + 5.0) * (1.0 / 7.5))
        y = 23.0 * sg
        p = tl.exp(y - lse)
        dl_dz = (p - tl.where(offs == tgt, 1.0, 0.0)) * (sc * sg * (1.0 - sg))
        tl.store(gp + offs, dl_dz.to(out_dtype), mask=m)


@triton.jit
def _softcap_mtp3_fwd_kernel(
    logits_ptr,
    t0_p,
    t1_p,
    t2_p,
    w0_p,
    w1_p,
    w2_p,
    loss_ptr,
    lse_ptr,
    stride_row,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rp = logits_ptr + row * stride_row
    t0 = tl.load(t0_p + row)
    t1 = tl.load(t1_p + row)
    t2 = tl.load(t2_p + row)
    w0 = tl.where(t0 >= 0, tl.load(w0_p + row), 0.0)
    w1 = tl.where(t1 >= 0, tl.load(w1_p + row), 0.0)
    w2 = tl.where(t2 >= 0, tl.load(w2_p + row), 0.0)

    m_i = -float("inf")
    l_i = 0.0
    ty0 = 0.0
    ty1 = 0.0
    ty2 = 0.0
    for s0 in range(0, V, BV):
        offs = s0 + tl.arange(0, BV)
        m = offs < V
        z = tl.load(rp + offs, mask=m, other=0.0).to(tl.float32)
        y = 23.0 * tl.sigmoid((z + 5.0) * (1.0 / 7.5))
        ym = tl.where(m, y, -float("inf"))
        mn = tl.maximum(m_i, tl.max(ym, axis=0))
        l_i = l_i * tl.exp(m_i - mn) + tl.sum(tl.where(m, tl.exp(y - mn), 0.0), axis=0)
        m_i = mn
        ty0 += tl.sum(tl.where(offs == t0, y, 0.0), axis=0)
        ty1 += tl.sum(tl.where(offs == t1, y, 0.0), axis=0)
        ty2 += tl.sum(tl.where(offs == t2, y, 0.0), axis=0)

    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, w0 * (lse - ty0) + w1 * (lse - ty1) + w2 * (lse - ty2))


@triton.jit
def _softcap_mtp3_bwd_kernel(
    logits_ptr,
    t0_p,
    t1_p,
    t2_p,
    w0_p,
    w1_p,
    w2_p,
    lse_ptr,
    dloss_ptr,
    grad_ptr,
    stride_row,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rp = logits_ptr + row * stride_row
    gp = grad_ptr + row * stride_row
    t0 = tl.load(t0_p + row)
    t1 = tl.load(t1_p + row)
    t2 = tl.load(t2_p + row)
    w0 = tl.where(t0 >= 0, tl.load(w0_p + row), 0.0)
    w1 = tl.where(t1 >= 0, tl.load(w1_p + row), 0.0)
    w2 = tl.where(t2 >= 0, tl.load(w2_p + row), 0.0)
    ws = w0 + w1 + w2
    lse = tl.load(lse_ptr + row)
    dloss = tl.load(dloss_ptr).to(tl.float32)
    sc = (23.0 / 7.5) * dloss
    out_dtype = grad_ptr.dtype.element_ty

    for s0 in range(0, V, BV):
        offs = s0 + tl.arange(0, BV)
        m = offs < V
        z = tl.load(rp + offs, mask=m, other=0.0).to(tl.float32)
        sg = tl.sigmoid((z + 5.0) * (1.0 / 7.5))
        y = 23.0 * sg
        p = tl.exp(y - lse)
        tgt_w = (
            tl.where(offs == t0, w0, 0.0)
            + tl.where(offs == t1, w1, 0.0)
            + tl.where(offs == t2, w2, 0.0)
        )
        dl_dz = (ws * p - tgt_w) * (sc * sg * (1.0 - sg))
        tl.store(gp + offs, dl_dz.to(out_dtype), mask=m)


@torch.library.custom_op("mx_re1n::softcap_ce_fwd", mutates_args=())
def _softcap_ce_fwd_op(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    if not logits.is_contiguous():
        logits = logits.contiguous()
    if not targets.is_contiguous():
        targets = targets.contiguous()
    T, V = logits.shape
    losses = torch.empty((T,), device=logits.device, dtype=torch.float32)
    lse = torch.empty((T,), device=logits.device, dtype=torch.float32)
    _softcap_ce_fwd_kernel[(T,)](
        logits, targets, losses, lse, logits.stride(0), V=V, BV=2048, num_warps=4
    )
    return losses.sum(), lse


@_softcap_ce_fwd_op.register_fake
def _(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    return (
        torch.empty((), device=logits.device, dtype=torch.float32),
        torch.empty((logits.shape[0],), device=logits.device, dtype=torch.float32),
    )


@torch.library.custom_op("mx_re1n::softcap_ce_bwd", mutates_args=())
def _softcap_ce_bwd_op(logits: Tensor, targets: Tensor, lse: Tensor, dloss: Tensor) -> Tensor:
    if not logits.is_contiguous():
        logits = logits.contiguous()
    T, V = logits.shape
    grad = torch.empty_like(logits)
    _softcap_ce_bwd_kernel[(T,)](
        logits, targets, lse, dloss, grad, logits.stride(0), V=V, BV=2048, num_warps=4
    )
    return grad


@_softcap_ce_bwd_op.register_fake
def _(logits: Tensor, targets: Tensor, lse: Tensor, dloss: Tensor) -> Tensor:
    return torch.empty_like(logits)


def _softcap_ce_setup(ctx, inputs, output):
    logits, targets = inputs
    _, lse = output
    ctx.save_for_backward(logits, targets, lse)


def _softcap_ce_bwd(ctx, dloss: Tensor, _dlse: Tensor):
    logits, targets, lse = ctx.saved_tensors
    if dloss is None:
        return None, None
    return _softcap_ce_bwd_op(logits, targets, lse, dloss), None


_softcap_ce_fwd_op.register_autograd(_softcap_ce_bwd, setup_context=_softcap_ce_setup)


@torch.library.custom_op("mx_re1n::softcap_mtp3_fwd", mutates_args=())
def _softcap_mtp3_fwd_op(
    logits: Tensor,
    t0: Tensor,
    t1: Tensor,
    t2: Tensor,
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
) -> tuple[Tensor, Tensor]:
    if not logits.is_contiguous():
        logits = logits.contiguous()
    T, V = logits.shape
    losses = torch.empty((T,), device=logits.device, dtype=torch.float32)
    lse = torch.empty((T,), device=logits.device, dtype=torch.float32)
    _softcap_mtp3_fwd_kernel[(T,)](
        logits, t0, t1, t2, w0, w1, w2, losses, lse, logits.stride(0), V=V, BV=2048, num_warps=4
    )
    return losses.sum(), lse


@_softcap_mtp3_fwd_op.register_fake
def _(logits: Tensor, t0, t1, t2, w0, w1, w2) -> tuple[Tensor, Tensor]:
    return (
        torch.empty((), device=logits.device, dtype=torch.float32),
        torch.empty((logits.shape[0],), device=logits.device, dtype=torch.float32),
    )


@torch.library.custom_op("mx_re1n::softcap_mtp3_bwd", mutates_args=())
def _softcap_mtp3_bwd_op(
    logits: Tensor,
    t0: Tensor,
    t1: Tensor,
    t2: Tensor,
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
    lse: Tensor,
    dloss: Tensor,
) -> Tensor:
    if not logits.is_contiguous():
        logits = logits.contiguous()
    T, V = logits.shape
    grad = torch.empty_like(logits)
    _softcap_mtp3_bwd_kernel[(T,)](
        logits, t0, t1, t2, w0, w1, w2, lse, dloss, grad, logits.stride(0), V=V, BV=2048, num_warps=4
    )
    return grad


@_softcap_mtp3_bwd_op.register_fake
def _(logits: Tensor, t0, t1, t2, w0, w1, w2, lse: Tensor, dloss: Tensor) -> Tensor:
    return torch.empty_like(logits)


def _softcap_mtp3_setup(ctx, inputs, output):
    logits, t0, t1, t2, w0, w1, w2 = inputs
    _, lse = output
    ctx.save_for_backward(logits, t0, t1, t2, w0, w1, w2, lse)


def _softcap_mtp3_bwd(ctx, dloss: Tensor, _dlse: Tensor):
    logits, t0, t1, t2, w0, w1, w2, lse = ctx.saved_tensors
    if dloss is None:
        return None, None, None, None, None, None, None
    return (
        _softcap_mtp3_bwd_op(logits, t0, t1, t2, w0, w1, w2, lse, dloss),
        None,
        None,
        None,
        None,
        None,
        None,
    )


_softcap_mtp3_fwd_op.register_autograd(_softcap_mtp3_bwd, setup_context=_softcap_mtp3_setup)


def fused_softcap_ce_loss(logits: Tensor, targets: Tensor) -> Tensor:
    loss, _ = _softcap_ce_fwd_op(logits.view(-1, logits.size(-1)), targets)
    return loss


def fused_softcap_mtp3_loss(
    logits: Tensor,
    target_seq: Tensor,
    mtp_weights: Tensor,
    pos: Tensor | None,
) -> Tensor:
    """Fused Triton Softcap + CE for MTP with n_predict == 2 or 3."""
    logits_2d = logits.view(-1, logits.size(-1))
    total_t = logits_2d.size(0)
    n_predict = int(mtp_weights.size(0))
    if n_predict not in (2, 3):
        raise ValueError(f"fused_softcap_mtp3_loss supports n_predict in (2, 3), got {n_predict}")

    idx = torch.nn.functional.pad(target_seq, (0, 2)).unfold(0, 3, 1)
    t0 = idx[:, 0].contiguous()
    t1 = idx[:, 1].contiguous()
    t2 = idx[:, 2].contiguous()

    w_f = mtp_weights.float()
    w0 = w_f[0].expand(total_t).contiguous()
    valid1 = torch.ones((total_t,), device=logits.device, dtype=torch.float32)
    if pos is not None:
        not_start = (pos != 0).to(torch.float32)
        valid1[:-1] = not_start[1:]
        valid1[-1] = 0.0
    else:
        valid1[-1] = 0.0
    w1 = (valid1 * w_f[1]).contiguous()

    if n_predict == 3:
        valid2 = torch.ones((total_t,), device=logits.device, dtype=torch.float32)
        if pos is not None:
            valid2[:-2] = valid1[:-2] * not_start[2:]
        valid2[-2:] = 0.0
        w2 = (valid2 * w_f[2]).contiguous()
    else:
        w2 = torch.zeros((total_t,), device=logits.device, dtype=torch.float32)

    loss, _ = _softcap_mtp3_fwd_op(logits_2d, t0, t1, t2, w0, w1, w2)
    return loss
