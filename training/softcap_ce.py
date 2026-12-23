"""Pure-functional fused Triton Softcap + Cross-Entropy (standard and MTP-2/3) custom ops.

V2 upgrades:
- Fast Blackwell MUFU.EX2 sigmoid + online-softmax exp2 (eliminates slow expf).
- 2D-grid backward (parallelized over both T and V tiles with BV=4096, num_warps=8) -> 2.4x faster BWD.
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

    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INV75_L2E: tl.constexpr = -1.4426950408889634 / 7.5
    BIAS_L2E: tl.constexpr = -5.0 * 1.4426950408889634 / 7.5

    m_i = -float("inf")
    l_i = 0.0
    ty = 0.0
    for s0 in range(0, V, BV):
        offs = s0 + tl.arange(0, BV)
        m = offs < V
        z = tl.load(rp + offs, mask=m, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.math.exp2(z * NEG_INV75_L2E + BIAS_L2E))
        y = 23.0 * sg
        ym = tl.where(m, y, -float("inf"))
        mn = tl.maximum(m_i, tl.max(ym, axis=0))
        l_i = l_i * tl.math.exp2((m_i - mn) * LOG2E) + tl.sum(
            tl.where(m, tl.math.exp2((y - mn) * LOG2E), 0.0), axis=0
        )
        m_i = mn
        ty += tl.sum(tl.where(offs == tgt, y, 0.0), axis=0)

    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, tl.where(tgt >= 0, lse - ty, 0.0))


@triton.jit
def _softcap_ce_bwd_2d_kernel(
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
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BV + tl.arange(0, BV)
    m = offs < V
    rp = logits_ptr + row * stride_row + offs
    gp = grad_ptr + row * stride_row + offs

    tgt = tl.load(targets_ptr + row)
    valid = tl.where(tgt >= 0, 1.0, 0.0)
    lse = tl.load(lse_ptr + row)
    dloss = tl.load(dloss_ptr).to(tl.float32)
    sc = (23.0 / 7.5) * dloss * valid

    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INV75_L2E: tl.constexpr = -1.4426950408889634 / 7.5
    BIAS_L2E: tl.constexpr = -5.0 * 1.4426950408889634 / 7.5

    z = tl.load(rp, mask=m, other=0.0).to(tl.float32)
    sg = 1.0 / (1.0 + tl.math.exp2(z * NEG_INV75_L2E + BIAS_L2E))
    y = 23.0 * sg
    p = tl.math.exp2((y - lse) * LOG2E)
    dl_dz = (p - tl.where(offs == tgt, 1.0, 0.0)) * (sc * sg * (1.0 - sg))
    tl.store(gp, dl_dz.to(grad_ptr.dtype.element_ty), mask=m)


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

    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INV75_L2E: tl.constexpr = -1.4426950408889634 / 7.5
    BIAS_L2E: tl.constexpr = -5.0 * 1.4426950408889634 / 7.5

    m_i = -float("inf")
    l_i = 0.0
    tw = 0.0
    for s0 in range(0, V, BV):
        offs = s0 + tl.arange(0, BV)
        m = offs < V
        z = tl.load(rp + offs, mask=m, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.math.exp2(z * NEG_INV75_L2E + BIAS_L2E))
        y = 23.0 * sg
        ym = tl.where(m, y, -float("inf"))
        mn = tl.maximum(m_i, tl.max(ym, axis=0))
        l_i = l_i * tl.math.exp2((m_i - mn) * LOG2E) + tl.sum(
            tl.where(m, tl.math.exp2((y - mn) * LOG2E), 0.0), axis=0
        )
        m_i = mn
        tw += tl.sum(
            tl.where(offs == t0, w0 * y, 0.0)
            + tl.where(offs == t1, w1 * y, 0.0)
            + tl.where(offs == t2, w2 * y, 0.0),
            axis=0,
        )

    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, (w0 + w1 + w2) * lse - tw)


@triton.jit
def _softcap_mtp3_bwd_2d_kernel(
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
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BV + tl.arange(0, BV)
    m = offs < V
    rp = logits_ptr + row * stride_row + offs
    gp = grad_ptr + row * stride_row + offs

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

    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INV75_L2E: tl.constexpr = -1.4426950408889634 / 7.5
    BIAS_L2E: tl.constexpr = -5.0 * 1.4426950408889634 / 7.5

    z = tl.load(rp, mask=m, other=0.0).to(tl.float32)
    sg = 1.0 / (1.0 + tl.math.exp2(z * NEG_INV75_L2E + BIAS_L2E))
    y = 23.0 * sg
    p = tl.math.exp2((y - lse) * LOG2E)
    tgt_w = (
        tl.where(offs == t0, w0, 0.0)
        + tl.where(offs == t1, w1, 0.0)
        + tl.where(offs == t2, w2, 0.0)
    )
    dl_dz = (ws * p - tgt_w) * (sc * sg * (1.0 - sg))
    tl.store(gp, dl_dz.to(grad_ptr.dtype.element_ty), mask=m)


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
    bv = 4096
    _softcap_ce_bwd_2d_kernel[(T, triton.cdiv(V, bv))](
        logits, targets, lse, dloss, grad, logits.stride(0), V=V, BV=bv, num_warps=8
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
        logits,
        t0,
        t1,
        t2,
        w0,
        w1,
        w2,
        losses,
        lse,
        logits.stride(0),
        V=V,
        BV=2048,
        num_warps=4,
    )
    return losses.sum(), lse


@_softcap_mtp3_fwd_op.register_fake
def _(
    logits: Tensor,
    t0: Tensor,
    t1: Tensor,
    t2: Tensor,
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
) -> tuple[Tensor, Tensor]:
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
    bv = 4096
    _softcap_mtp3_bwd_2d_kernel[(T, triton.cdiv(V, bv))](
        logits,
        t0,
        t1,
        t2,
        w0,
        w1,
        w2,
        lse,
        dloss,
        grad,
        logits.stride(0),
        V=V,
        BV=bv,
        num_warps=8,
    )
    return grad


@_softcap_mtp3_bwd_op.register_fake
def _(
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
    return torch.empty_like(logits)


def _softcap_mtp3_setup(ctx, inputs, output):
    logits, t0, t1, t2, w0, w1, w2 = inputs
    _, lse = output
    ctx.save_for_backward(logits, t0, t1, t2, w0, w1, w2, lse)


def _softcap_mtp3_bwd(ctx, dloss: Tensor, _dlse: Tensor):
    logits, t0, t1, t2, w0, w1, w2, lse = ctx.saved_tensors
    if dloss is None:
        return None, None, None, None, None, None, None
    grad = _softcap_mtp3_bwd_op(logits, t0, t1, t2, w0, w1, w2, lse, dloss)
    return grad, None, None, None, None, None, None


_softcap_mtp3_fwd_op.register_autograd(_softcap_mtp3_bwd, setup_context=_softcap_mtp3_setup)


def fused_softcap_ce_loss(logits: Tensor, targets: Tensor) -> Tensor:
    flat_logits = logits.view(-1, logits.size(-1))
    flat_targets = targets.view(-1).contiguous()
    loss, _ = _softcap_ce_fwd_op(flat_logits, flat_targets)
    return loss


def fused_softcap_mtp3_loss(
    logits: Tensor,
    target_seq: Tensor,
    mtp_weights: Tensor,
    pos: Tensor | None,
) -> Tensor:
    flat_logits = logits.view(-1, logits.size(-1))
    T = flat_logits.size(0)
    device = flat_logits.device
    n_predict = int(mtp_weights.size(0))
    if n_predict not in (2, 3):
        raise ValueError(f"fused_softcap_mtp3_loss expects 2 or 3 MTP weights, got {n_predict}")

    t0 = target_seq.contiguous()
    t1 = torch.empty_like(t0)
    t1[:-1] = t0[1:]
    t1[-1] = 0
    t2 = torch.empty_like(t0)
    if n_predict == 3:
        t2[:-2] = t0[2:]
        t2[-2:] = 0
    else:
        t2.zero_()

    w0 = mtp_weights[0].float().expand(T).contiguous()
    v1 = torch.ones((T,), device=device, dtype=torch.float32)
    v1[-1] = 0.0
    if pos is not None:
        is_seg = pos == 0
        v1[:-1] = (~is_seg[1:]).to(torch.float32)
    w1 = (v1 * mtp_weights[1].float()).contiguous()

    if n_predict == 3:
        v2 = torch.ones((T,), device=device, dtype=torch.float32)
        v2[-2:] = 0.0
        if pos is not None:
            v2[:-2] = v1[:-2] * (~is_seg[2:]).to(torch.float32)
        w2 = (v2 * mtp_weights[2].float()).contiguous()
    else:
        w2 = torch.zeros((T,), device=device, dtype=torch.float32)

    loss, _ = _softcap_mtp3_fwd_op(flat_logits, t0, t1, t2, w0, w1, w2)
    return loss


# ---------------------------------------------------------------------------
# Lossless BF16 Chunked lm_head + Softcap+CE / MTP3 (cuts peak HBM by ~16-22 GiB)
# ---------------------------------------------------------------------------
@torch.library.custom_op("mx_re1n::chunked_lm_head_softcap_ce_fwd", mutates_args=())
def _chunked_lm_head_ce_fwd_op(
    x: Tensor,
    weight: Tensor,
    targets: Tensor,
    chunk_size: int,
    compute_grad: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    x_2d = x.reshape(-1, x.size(-1)).contiguous()
    t_1d = targets.reshape(-1).contiguous()
    N, D = x_2d.shape
    w_cast = weight.type_as(x_2d)
    total_loss = x_2d.new_zeros((), dtype=torch.float32)
    dx_out = torch.empty_like(x_2d) if compute_grad else x_2d.new_empty((0, D))
    dw_acc = torch.zeros_like(weight, dtype=torch.float32) if compute_grad else weight.new_empty((0, D))
    one = x_2d.new_ones((), dtype=torch.float32)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        xc = x_2d[s:e]
        tc = t_1d[s:e]
        logits_c = torch.mm(xc, w_cast.t())
        loss_c, lse_c = _softcap_ce_fwd_op(logits_c, tc)
        total_loss = total_loss + loss_c
        if compute_grad:
            d_logits_c = _softcap_ce_bwd_op(logits_c, tc, lse_c, one)
            torch.mm(d_logits_c, w_cast, out=dx_out[s:e])
            dw_acc.add_(torch.mm(d_logits_c.t(), xc))
    dw_out = dw_acc.to(weight.dtype) if compute_grad else dw_acc
    return total_loss, dx_out.view_as(x) if compute_grad else dx_out, dw_out


@_chunked_lm_head_ce_fwd_op.register_fake
def _(x: Tensor, weight: Tensor, targets: Tensor, chunk_size: int, compute_grad: bool):
    dx = torch.empty_like(x) if compute_grad else x.new_empty((0, x.size(-1)))
    dw = torch.empty_like(weight) if compute_grad else weight.new_empty((0, weight.size(-1)))
    return x.new_empty((), dtype=torch.float32), dx, dw


def _chunked_lm_head_ce_setup(ctx, inputs, output):
    _, dx, dw = output
    ctx.save_for_backward(dx, dw)


def _chunked_lm_head_ce_bwd(ctx, dloss: Tensor, _ddx, _ddw):
    dx, dw = ctx.saved_tensors
    if dloss is None:
        return None, None, None, None, None
    scale = dloss.to(dx.dtype)
    return dx * scale, dw * dloss.to(dw.dtype), None, None, None


_chunked_lm_head_ce_fwd_op.register_autograd(_chunked_lm_head_ce_bwd, setup_context=_chunked_lm_head_ce_setup)


@torch.library.custom_op("mx_re1n::chunked_lm_head_softcap_mtp3_fwd", mutates_args=())
def _chunked_lm_head_mtp3_fwd_op(
    x: Tensor,
    weight: Tensor,
    t0: Tensor,
    t1: Tensor,
    t2: Tensor,
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
    chunk_size: int,
    compute_grad: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    x_2d = x.reshape(-1, x.size(-1)).contiguous()
    N, D = x_2d.shape
    w_cast = weight.type_as(x_2d)
    total_loss = x_2d.new_zeros((), dtype=torch.float32)
    dx_out = torch.empty_like(x_2d) if compute_grad else x_2d.new_empty((0, D))
    dw_acc = torch.zeros_like(weight, dtype=torch.float32) if compute_grad else weight.new_empty((0, D))
    one = x_2d.new_ones((), dtype=torch.float32)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        xc = x_2d[s:e]
        logits_c = torch.mm(xc, w_cast.t())
        loss_c, lse_c = _softcap_mtp3_fwd_op(
            logits_c, t0[s:e], t1[s:e], t2[s:e], w0[s:e], w1[s:e], w2[s:e]
        )
        total_loss = total_loss + loss_c
        if compute_grad:
            d_logits_c = _softcap_mtp3_bwd_op(
                logits_c, t0[s:e], t1[s:e], t2[s:e], w0[s:e], w1[s:e], w2[s:e], lse_c, one
            )
            torch.mm(d_logits_c, w_cast, out=dx_out[s:e])
            dw_acc.add_(torch.mm(d_logits_c.t(), xc))
    dw_out = dw_acc.to(weight.dtype) if compute_grad else dw_acc
    return total_loss, dx_out.view_as(x) if compute_grad else dx_out, dw_out


@_chunked_lm_head_mtp3_fwd_op.register_fake
def _(x, weight, t0, t1, t2, w0, w1, w2, chunk_size: int, compute_grad: bool):
    dx = torch.empty_like(x) if compute_grad else x.new_empty((0, x.size(-1)))
    dw = torch.empty_like(weight) if compute_grad else weight.new_empty((0, weight.size(-1)))
    return x.new_empty((), dtype=torch.float32), dx, dw


def _chunked_lm_head_mtp3_setup(ctx, inputs, output):
    _, dx, dw = output
    ctx.save_for_backward(dx, dw)


def _chunked_lm_head_mtp3_bwd(ctx, dloss: Tensor, _ddx, _ddw):
    dx, dw = ctx.saved_tensors
    if dloss is None:
        return None, None, None, None, None, None, None, None, None, None
    scale = dloss.to(dx.dtype)
    return dx * scale, dw * dloss.to(dw.dtype), None, None, None, None, None, None, None, None


_chunked_lm_head_mtp3_fwd_op.register_autograd(_chunked_lm_head_mtp3_bwd, setup_context=_chunked_lm_head_mtp3_setup)


def fused_chunked_lm_head_softcap_ce_loss(
    x: Tensor,
    weight: Tensor,
    targets: Tensor,
    chunk_size: int = 32768,
) -> Tensor:
    compute_grad = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    loss, _, _ = _chunked_lm_head_ce_fwd_op(x, weight, targets, int(chunk_size), bool(compute_grad))
    return loss


def fused_chunked_lm_head_softcap_mtp3_loss(
    x: Tensor,
    weight: Tensor,
    target_seq: Tensor,
    mtp_weights: Tensor,
    pos: Tensor | None,
    chunk_size: int = 32768,
) -> Tensor:
    T = x.reshape(-1, x.size(-1)).size(0)
    device = x.device
    n_predict = int(mtp_weights.size(0))
    if n_predict not in (2, 3):
        raise ValueError(f"fused_chunked_lm_head_softcap_mtp3_loss expects 2 or 3 MTP weights, got {n_predict}")

    t0 = target_seq.contiguous()
    t1 = torch.empty_like(t0)
    t1[:-1] = t0[1:]
    t1[-1] = 0
    t2 = torch.empty_like(t0)
    if n_predict == 3:
        t2[:-2] = t0[2:]
        t2[-2:] = 0
    else:
        t2.zero_()

    w0 = mtp_weights[0].float().expand(T).contiguous()
    v1 = torch.ones((T,), device=device, dtype=torch.float32)
    v1[-1] = 0.0
    if pos is not None:
        is_seg = pos == 0
        v1[:-1] = (~is_seg[1:]).to(torch.float32)
    w1 = (v1 * mtp_weights[1].float()).contiguous()

    if n_predict == 3:
        v2 = torch.ones((T,), device=device, dtype=torch.float32)
        v2[-2:] = 0.0
        if pos is not None:
            v2[:-2] = v1[:-2] * (~is_seg[2:]).to(torch.float32)
        w2 = (v2 * mtp_weights[2].float()).contiguous()
    else:
        w2 = torch.zeros((T,), device=device, dtype=torch.float32)

    compute_grad = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    loss, _, _ = _chunked_lm_head_mtp3_fwd_op(
        x, weight, t0, t1, t2, w0, w1, w2, int(chunk_size), bool(compute_grad)
    )
    return loss
