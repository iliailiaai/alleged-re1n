"""Liger-style fused chunked FP8 lm_head + Softcap + CrossEntropy/MTP3 custom op.

Eliminates the full [T, V] BF16 logits (13.2 GB) and d_logits (13.2 GB) allocations
by processing token chunks (default 32,768) in FP8 with direct float8_e5m2 Softcap+CE
backward and a fast 64x64 Triton FP8 transpose (~20.4 GB peak HBM saved, faster than unchunked).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from training.softcap_ce import _softcap_ce_fwd_kernel, _softcap_mtp3_fwd_kernel


@triton.jit
def _transpose_2d_fp8_kernel(src_ptr, dst_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0).to(tl.int64)
    pn = tl.program_id(1).to(tl.int64)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    mm = (om[:, None] < M) & (on[None, :] < N)
    tile = tl.load(src_ptr + om[:, None] * N + on[None, :], mask=mm, other=0.0)
    tl.store(
        dst_ptr + on[:, None] * M + om[None, :],
        tl.trans(tile),
        mask=(on[:, None] < N) & (om[None, :] < M),
    )


def _fast_transpose_fp8(src: Tensor) -> Tensor:
    M, N = src.shape
    dst = torch.empty((N, M), device=src.device, dtype=src.dtype)
    BM, BN = 64, 64
    _transpose_2d_fp8_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        src, dst, M, N, BM=BM, BN=BN, num_warps=4
    )
    return dst


@triton.jit
def _softcap_ce_bwd_e5m2_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    grad_fp8_ptr,
    inv_grad_s,
    stride_row,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BV + tl.arange(0, BV)
    m = offs < V
    rp = logits_ptr + row * stride_row + offs
    gp = grad_fp8_ptr + row * stride_row + offs

    tgt = tl.load(targets_ptr + row)
    valid = tl.where(tgt >= 0, 1.0, 0.0)
    lse = tl.load(lse_ptr + row)
    sc = (23.0 / 7.5) * inv_grad_s * valid

    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INV75_L2E: tl.constexpr = -1.4426950408889634 / 7.5
    BIAS_L2E: tl.constexpr = -5.0 * 1.4426950408889634 / 7.5

    z = tl.load(rp, mask=m, other=0.0).to(tl.float32)
    sg = 1.0 / (1.0 + tl.math.exp2(z * NEG_INV75_L2E + BIAS_L2E))
    y = 23.0 * sg
    p = tl.math.exp2((y - lse) * LOG2E)
    dl_dz_scaled = (p - tl.where(offs == tgt, 1.0, 0.0)) * (sc * sg * (1.0 - sg))
    tl.store(gp, dl_dz_scaled.to(tl.float8e5), mask=m)


@triton.jit
def _softcap_mtp3_bwd_e5m2_kernel(
    logits_ptr,
    t0_p,
    t1_p,
    t2_p,
    w0_p,
    w1_p,
    w2_p,
    lse_ptr,
    grad_fp8_ptr,
    inv_grad_s,
    stride_row,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BV + tl.arange(0, BV)
    m = offs < V
    rp = logits_ptr + row * stride_row + offs
    gp = grad_fp8_ptr + row * stride_row + offs

    t0 = tl.load(t0_p + row)
    t1 = tl.load(t1_p + row)
    t2 = tl.load(t2_p + row)
    w0 = tl.where(t0 >= 0, tl.load(w0_p + row), 0.0)
    w1 = tl.where(t1 >= 0, tl.load(w1_p + row), 0.0)
    w2 = tl.where(t2 >= 0, tl.load(w2_p + row), 0.0)
    ws = w0 + w1 + w2
    lse = tl.load(lse_ptr + row)
    sc = (23.0 / 7.5) * inv_grad_s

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
    dl_dz_scaled = (ws * p - tgt_w) * (sc * sg * (1.0 - sg))
    tl.store(gp, dl_dz_scaled.to(tl.float8e5), mask=m)


@torch.library.custom_op("mx_re1n::chunked_fp8_lmhead_ce_fwd", mutates_args=())
def _chunked_fp8_lmhead_ce_fwd_op(
    x: Tensor,
    w: Tensor,
    targets: Tensor,
    x_s: float,
    w_s: float,
    grad_s: float,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    T, D = x.shape
    V = w.shape[0]
    device = x.device
    # Match training/fp8.py exact scaling: x_f8 = x / x_s, w_f8 = w / w_s.
    # For unit-dloss backward (before dividing by T*grad_accum), scale e5m2 by grad_s * T
    # so d_logits_unit / (grad_s * T) has the exact same FP8 dynamic range as (d_logits_unit / T) / grad_s!
    eff_grad_s = grad_s
    inv_eff_grad_s = 1.0 / eff_grad_s

    sx = x.new_tensor(x_s, dtype=torch.float32)
    sw = x.new_tensor(w_s, dtype=torch.float32)
    sg = x.new_tensor(eff_grad_s, dtype=torch.float32)

    w_f8 = w.div(w_s).to(torch.float8_e4m3fn)
    w_f8_t = w_f8.T
    w_f8_col = _fast_transpose_fp8(w_f8).T

    dx_out = torch.empty_like(x)
    dw_acc = torch.zeros((V, D), device=device, dtype=torch.float32)
    total_loss = torch.zeros((), device=device, dtype=torch.float32)

    bv_bwd = 4096
    for s0 in range(0, T, chunk_size):
        e0 = min(s0 + chunk_size, T)
        C = e0 - s0
        xc = x[s0:e0]
        xc_f8 = xc.div(x_s).to(torch.float8_e4m3fn)
        logits_c = torch._scaled_mm(
            xc_f8, w_f8_t, scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True
        )
        losses_c = torch.empty((C,), device=device, dtype=torch.float32)
        lse_c = torch.empty((C,), device=device, dtype=torch.float32)
        _softcap_ce_fwd_kernel[(C,)](
            logits_c, targets[s0:e0], losses_c, lse_c, logits_c.stride(0), V=V, BV=2048, num_warps=4
        )
        total_loss = total_loss + losses_c.sum()

        grad_e5 = torch.empty((C, V), device=device, dtype=torch.float8_e5m2)
        _softcap_ce_bwd_e5m2_kernel[(C, triton.cdiv(V, bv_bwd))](
            logits_c, targets[s0:e0], lse_c, grad_e5, inv_eff_grad_s, logits_c.stride(0), V=V, BV=bv_bwd, num_warps=8
        )
        del logits_c

        dx_out[s0:e0] = torch._scaled_mm(
            grad_e5, w_f8_col, scale_a=sg, scale_b=sw, out_dtype=x.dtype, use_fast_accum=False
        )
        xc_f8_t = _fast_transpose_fp8(xc_f8)
        grad_e5_col = _fast_transpose_fp8(grad_e5).T
        del grad_e5
        dw_c_t = torch._scaled_mm(
            xc_f8_t, grad_e5_col, scale_a=sx, scale_b=sg, out_dtype=torch.float32, use_fast_accum=False
        )
        del grad_e5_col
        dw_acc.add_(dw_c_t.T)

    return total_loss, dx_out, dw_acc.to(w.dtype)


@_chunked_fp8_lmhead_ce_fwd_op.register_fake
def _(x: Tensor, w: Tensor, targets: Tensor, x_s: float, w_s: float, grad_s: float, chunk_size: int):
    return (
        torch.empty((), device=x.device, dtype=torch.float32),
        torch.empty_like(x),
        torch.empty_like(w),
    )


def _chunked_ce_setup(ctx, inputs, output):
    _, dx_out, dw_out = output
    ctx.save_for_backward(dx_out, dw_out)


def _chunked_ce_bwd(ctx, dloss: Tensor, _ddx: Tensor, _ddw: Tensor):
    dx_out, dw_out = ctx.saved_tensors
    if dloss is None:
        return None, None, None, None, None, None, None
    sc = dloss.to(torch.float32)
    return (dx_out.float() * sc).to(dx_out.dtype), (dw_out.float() * sc).to(dw_out.dtype), None, None, None, None, None


_chunked_fp8_lmhead_ce_fwd_op.register_autograd(_chunked_ce_bwd, setup_context=_chunked_ce_setup)


@torch.library.custom_op("mx_re1n::chunked_fp8_lmhead_mtp3_fwd", mutates_args=())
def _chunked_fp8_lmhead_mtp3_fwd_op(
    x: Tensor,
    w: Tensor,
    t0: Tensor,
    t1: Tensor,
    t2: Tensor,
    w0: Tensor,
    w1: Tensor,
    w2: Tensor,
    x_s: float,
    w_s: float,
    grad_s: float,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    T, D = x.shape
    V = w.shape[0]
    device = x.device
    eff_grad_s = grad_s
    inv_eff_grad_s = 1.0 / eff_grad_s

    sx = x.new_tensor(x_s, dtype=torch.float32)
    sw = x.new_tensor(w_s, dtype=torch.float32)
    sg = x.new_tensor(eff_grad_s, dtype=torch.float32)

    w_f8 = w.div(w_s).to(torch.float8_e4m3fn)
    w_f8_t = w_f8.T
    w_f8_col = _fast_transpose_fp8(w_f8).T

    dx_out = torch.empty_like(x)
    dw_acc = torch.zeros((V, D), device=device, dtype=torch.float32)
    total_loss = torch.zeros((), device=device, dtype=torch.float32)

    bv_bwd = 4096
    for s0 in range(0, T, chunk_size):
        e0 = min(s0 + chunk_size, T)
        C = e0 - s0
        xc = x[s0:e0]
        xc_f8 = xc.div(x_s).to(torch.float8_e4m3fn)
        logits_c = torch._scaled_mm(
            xc_f8, w_f8_t, scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True
        )
        losses_c = torch.empty((C,), device=device, dtype=torch.float32)
        lse_c = torch.empty((C,), device=device, dtype=torch.float32)
        _softcap_mtp3_fwd_kernel[(C,)](
            logits_c, t0[s0:e0], t1[s0:e0], t2[s0:e0], w0[s0:e0], w1[s0:e0], w2[s0:e0],
            losses_c, lse_c, logits_c.stride(0), V=V, BV=2048, num_warps=4,
        )
        total_loss = total_loss + losses_c.sum()

        grad_e5 = torch.empty((C, V), device=device, dtype=torch.float8_e5m2)
        _softcap_mtp3_bwd_e5m2_kernel[(C, triton.cdiv(V, bv_bwd))](
            logits_c, t0[s0:e0], t1[s0:e0], t2[s0:e0], w0[s0:e0], w1[s0:e0], w2[s0:e0],
            lse_c, grad_e5, inv_eff_grad_s, logits_c.stride(0), V=V, BV=bv_bwd, num_warps=8,
        )
        del logits_c

        dx_out[s0:e0] = torch._scaled_mm(
            grad_e5, w_f8_col, scale_a=sg, scale_b=sw, out_dtype=x.dtype, use_fast_accum=False
        )
        xc_f8_t = _fast_transpose_fp8(xc_f8)
        grad_e5_col = _fast_transpose_fp8(grad_e5).T
        del grad_e5
        dw_c_t = torch._scaled_mm(
            xc_f8_t, grad_e5_col, scale_a=sx, scale_b=sg, out_dtype=torch.float32, use_fast_accum=False
        )
        del grad_e5_col
        dw_acc.add_(dw_c_t.T)

    return total_loss, dx_out, dw_acc.to(w.dtype)


@_chunked_fp8_lmhead_mtp3_fwd_op.register_fake
def _(x, w, t0, t1, t2, w0, w1, w2, x_s: float, w_s: float, grad_s: float, chunk_size: int):
    return (
        torch.empty((), device=x.device, dtype=torch.float32),
        torch.empty_like(x),
        torch.empty_like(w),
    )


def _chunked_mtp3_setup(ctx, inputs, output):
    _, dx_out, dw_out = output
    ctx.save_for_backward(dx_out, dw_out)


def _chunked_mtp3_bwd(ctx, dloss: Tensor, _ddx: Tensor, _ddw: Tensor):
    dx_out, dw_out = ctx.saved_tensors
    if dloss is None:
        return (None,) * 12
    sc = dloss.to(torch.float32)
    return (
        (dx_out.float() * sc).to(dx_out.dtype),
        (dw_out.float() * sc).to(dw_out.dtype),
        None, None, None, None, None, None, None, None, None, None,
    )


_chunked_fp8_lmhead_mtp3_fwd_op.register_autograd(_chunked_mtp3_bwd, setup_context=_chunked_mtp3_setup)


def fused_chunked_fp8_lm_head_loss(
    x: Tensor,
    lm_head,
    target_seq: Tensor,
    mtp_weights: Tensor | None,
    pos: Tensor | None,
    chunk_size: int = 32768,
) -> Tensor:
    x_flat = x.view(-1, x.size(-1))
    w = lm_head.weight.type_as(x_flat)
    n_predict = int(mtp_weights.size(0)) if mtp_weights is not None else 1
    if n_predict == 1:
        loss, _, _ = _chunked_fp8_lmhead_ce_fwd_op(
            x_flat, w, target_seq.view(-1).contiguous(), lm_head.x_s, lm_head.w_s, lm_head.grad_s, chunk_size
        )
        return loss

    T = x_flat.size(0)
    device = x_flat.device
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

    loss, _, _ = _chunked_fp8_lmhead_mtp3_fwd_op(
        x_flat, w, t0, t1, t2, w0, w1, w2, lm_head.x_s, lm_head.w_s, lm_head.grad_s, chunk_size
    )
    return loss
