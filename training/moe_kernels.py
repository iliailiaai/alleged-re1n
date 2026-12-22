"""Zero-atomic deterministic Triton CSR kernels for ET-MoE gather and weighted scatter-add."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


def _pick_block_d(d_dim: int) -> tuple[int, int]:
    bd = triton.next_power_of_2(d_dim)
    if bd > 2048:
        bd = 2048
    elif bd < 128:
        bd = 128
    num_warps = 8 if bd >= 1024 else 4
    return bd, num_warps


@triton.jit
def _moe_csr_unweighted_gather_kernel(
    src_ptr,
    perm_ptr,
    offs_ptr,
    dst_ptr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    start = tl.load(offs_ptr + tok)
    end = tl.load(offs_ptr + tok + 1)
    offs = col_blk * BD + tl.arange(0, BD)
    m = offs < D
    acc = tl.zeros((BD,), dtype=tl.float32)
    for p in range(start, end):
        r = tl.load(perm_ptr + p).to(tl.int64)
        acc += tl.load(src_ptr + r * D + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(dst_ptr + tok * D + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)


@triton.jit
def _moe_csr_weighted_gather_kernel(
    out_ptr,
    w_ptr,
    perm_ptr,
    offs_ptr,
    shared_ptr,
    res_ptr,
    HAS_SHARED: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    start = tl.load(offs_ptr + tok)
    end = tl.load(offs_ptr + tok + 1)
    offs = col_blk * BD + tl.arange(0, BD)
    m = offs < D
    if HAS_SHARED:
        acc = tl.load(shared_ptr + tok * D + offs, mask=m, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros((BD,), dtype=tl.float32)
    for p in range(start, end):
        r = tl.load(perm_ptr + p).to(tl.int64)
        w = tl.load(w_ptr + r).to(tl.float32)
        v = tl.load(out_ptr + r * D + offs, mask=m, other=0.0).to(tl.float32)
        acc += v * w
    tl.store(res_ptr + tok * D + offs, acc.to(res_ptr.dtype.element_ty), mask=m)


@triton.jit
def _moe_weighted_scatter_bwd_kernel(
    grad_res_ptr,
    out_ptr,
    w_ptr,
    idx_ptr,
    dout_ptr,
    dw_ptr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(idx_ptr + row).to(tl.int64)
    w = tl.load(w_ptr + row).to(tl.float32)
    acc = 0.0
    for s0 in range(0, D, BD):
        offs = s0 + tl.arange(0, BD)
        m = offs < D
        g = tl.load(grad_res_ptr + tok * D + offs, mask=m, other=0.0).to(tl.float32)
        o = tl.load(out_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(g * o, axis=0)
        tl.store(dout_ptr + row * D + offs, (g * w).to(dout_ptr.dtype.element_ty), mask=m)
    tl.store(dw_ptr + row, acc.to(dw_ptr.dtype.element_ty))


@torch.library.custom_op("mx_re1n::moe_build_csr", mutates_args=())
def _moe_build_csr_op(flat_indices: Tensor, token_count: int) -> tuple[Tensor, Tensor]:
    idx32 = flat_indices.to(torch.int32)
    sorted_tok, perm = torch.sort(idx32)
    counts = torch.bincount(sorted_tok, minlength=token_count)
    offs = torch.zeros(token_count + 1, device=flat_indices.device, dtype=torch.int32)
    torch.cumsum(counts, dim=0, out=offs[1:])
    return perm.to(torch.int32), offs


@_moe_build_csr_op.register_fake
def _(flat_indices: Tensor, token_count: int) -> tuple[Tensor, Tensor]:
    return (
        torch.empty((flat_indices.shape[0],), device=flat_indices.device, dtype=torch.int32),
        torch.empty((token_count + 1,), device=flat_indices.device, dtype=torch.int32),
    )


@torch.library.custom_op("mx_re1n::moe_gather_bwd", mutates_args=())
def _moe_gather_bwd_op(
    grad_x_chunk: Tensor,
    perm: Tensor,
    offs: Tensor,
    token_count: int,
) -> Tensor:
    if not grad_x_chunk.is_contiguous():
        grad_x_chunk = grad_x_chunk.contiguous()
    d_dim = grad_x_chunk.shape[-1]
    grad_2d = grad_x_chunk.view(-1, d_dim)
    if not grad_x_chunk.is_cuda:
        dx = torch.zeros((token_count, d_dim), device=grad_x_chunk.device, dtype=torch.float32)
        for tok in range(token_count):
            s = int(offs[tok].item())
            e = int(offs[tok + 1].item())
            if e > s:
                dx[tok] = grad_2d[perm[s:e].long()].float().sum(dim=0)
        return dx.to(grad_x_chunk.dtype)

    dx = torch.empty((token_count, d_dim), device=grad_x_chunk.device, dtype=grad_x_chunk.dtype)
    bd, num_warps = _pick_block_d(d_dim)
    grid = (token_count, triton.cdiv(d_dim, bd))
    _moe_csr_unweighted_gather_kernel[grid](
        grad_2d, perm, offs, dx, D=d_dim, BD=bd, num_warps=num_warps
    )
    return dx


@_moe_gather_bwd_op.register_fake
def _(grad_x_chunk: Tensor, perm: Tensor, offs: Tensor, token_count: int) -> Tensor:
    return torch.empty((token_count, grad_x_chunk.shape[-1]), device=grad_x_chunk.device, dtype=grad_x_chunk.dtype)


@torch.library.custom_op("mx_re1n::moe_gather", mutates_args=())
def _moe_gather_op(
    x_flat: Tensor,
    flat_indices: Tensor,
    perm: Tensor,
    offs: Tensor,
) -> Tensor:
    return x_flat.index_select(0, flat_indices)


@_moe_gather_op.register_fake
def _(x_flat: Tensor, flat_indices: Tensor, perm: Tensor, offs: Tensor) -> Tensor:
    return torch.empty((flat_indices.shape[0], x_flat.shape[-1]), device=x_flat.device, dtype=x_flat.dtype)


def _moe_gather_setup(ctx, inputs, output):
    x_flat, _flat_indices, perm, offs = inputs
    ctx.save_for_backward(perm, offs)
    ctx.token_count = x_flat.shape[0]


def _moe_gather_bwd(ctx, grad_out: Tensor):
    perm, offs = ctx.saved_tensors
    if grad_out is None:
        return None, None, None, None
    dx = _moe_gather_bwd_op(grad_out, perm, offs, ctx.token_count)
    return dx, None, None, None


_moe_gather_op.register_autograd(_moe_gather_bwd, setup_context=_moe_gather_setup)


@torch.library.custom_op("mx_re1n::moe_weighted_scatter_bwd", mutates_args=())
def _moe_weighted_scatter_bwd_op(
    grad_res: Tensor,
    out_chunk: Tensor,
    weights: Tensor,
    flat_indices: Tensor,
) -> tuple[Tensor, Tensor]:
    if not grad_res.is_contiguous():
        grad_res = grad_res.contiguous()
    if not out_chunk.is_contiguous():
        out_chunk = out_chunk.contiguous()
    if not weights.is_contiguous():
        weights = weights.contiguous()
    if not flat_indices.is_contiguous():
        flat_indices = flat_indices.contiguous()

    n_rows, d_dim = out_chunk.shape
    if not grad_res.is_cuda:
        g = grad_res.index_select(0, flat_indices).float()
        dw = (g * out_chunk.float()).sum(dim=-1).to(weights.dtype)
        dout = (g * weights.float().unsqueeze(-1)).to(out_chunk.dtype)
        return dout, dw

    dout = torch.empty_like(out_chunk)
    dw = torch.empty_like(weights)
    bd, num_warps = _pick_block_d(d_dim)
    _moe_weighted_scatter_bwd_kernel[(n_rows,)](
        grad_res, out_chunk, weights, flat_indices, dout, dw, D=d_dim, BD=bd, num_warps=num_warps
    )
    return dout, dw


@_moe_weighted_scatter_bwd_op.register_fake
def _(grad_res: Tensor, out_chunk: Tensor, weights: Tensor, flat_indices: Tensor) -> tuple[Tensor, Tensor]:
    return torch.empty_like(out_chunk), torch.empty_like(weights)


@torch.library.custom_op("mx_re1n::moe_weighted_scatter", mutates_args=())
def _moe_weighted_scatter_op(
    out_chunk: Tensor,
    weights: Tensor,
    flat_indices: Tensor,
    perm: Tensor,
    offs: Tensor,
    shared_out: Tensor | None,
    token_count: int,
    out_bf16: bool,
) -> Tensor:
    if not out_chunk.is_contiguous():
        out_chunk = out_chunk.contiguous()
    if not weights.is_contiguous():
        weights = weights.contiguous()
    has_shared = shared_out is not None
    if has_shared and not shared_out.is_contiguous():
        shared_out = shared_out.contiguous()

    d_dim = out_chunk.shape[-1]
    res_dtype = out_chunk.dtype if out_bf16 else torch.float32
    if not out_chunk.is_cuda:
        res = (
            shared_out.float().clone()
            if has_shared
            else torch.zeros((token_count, d_dim), device=out_chunk.device, dtype=torch.float32)
        )
        res.index_add_(0, flat_indices, out_chunk.float() * weights.float().unsqueeze(-1))
        return res.to(res_dtype)

    res = torch.empty((token_count, d_dim), device=out_chunk.device, dtype=res_dtype)
    bd, num_warps = _pick_block_d(d_dim)
    grid = (token_count, triton.cdiv(d_dim, bd))
    shared_arg = shared_out if has_shared else out_chunk
    _moe_csr_weighted_gather_kernel[grid](
        out_chunk,
        weights,
        perm,
        offs,
        shared_arg,
        res,
        HAS_SHARED=has_shared,
        D=d_dim,
        BD=bd,
        num_warps=num_warps,
    )
    return res


@_moe_weighted_scatter_op.register_fake
def _(
    out_chunk: Tensor,
    weights: Tensor,
    flat_indices: Tensor,
    perm: Tensor,
    offs: Tensor,
    shared_out: Tensor | None,
    token_count: int,
    out_bf16: bool,
) -> Tensor:
    res_dtype = out_chunk.dtype if out_bf16 else torch.float32
    return torch.empty((token_count, out_chunk.shape[-1]), device=out_chunk.device, dtype=res_dtype)


def _moe_weighted_scatter_setup(ctx, inputs, output):
    out_chunk, weights, flat_indices, _perm, _offs, shared_out, _token_count, _out_bf16 = inputs
    ctx.save_for_backward(out_chunk, weights, flat_indices)
    ctx.has_shared = shared_out is not None
    ctx.shared_dtype = shared_out.dtype if shared_out is not None else None


def _moe_weighted_scatter_bwd(ctx, grad_res: Tensor):
    out_chunk, weights, flat_indices = ctx.saved_tensors
    if grad_res is None:
        return None, None, None, None, None, None, None, None
    dout, dw = _moe_weighted_scatter_bwd_op(grad_res, out_chunk, weights, flat_indices)
    dshared = None
    if ctx.has_shared:
        dshared = grad_res if grad_res.dtype == ctx.shared_dtype else grad_res.to(ctx.shared_dtype)
    return dout, dw, None, None, None, dshared, None, None


_moe_weighted_scatter_op.register_autograd(_moe_weighted_scatter_bwd, setup_context=_moe_weighted_scatter_setup)


def moe_build_csr(flat_indices: Tensor, token_count: int) -> tuple[Tensor, Tensor]:
    return _moe_build_csr_op(flat_indices, token_count)


def moe_gather_csr(x_flat: Tensor, flat_indices: Tensor, perm: Tensor, offs: Tensor) -> Tensor:
    return _moe_gather_op(x_flat, flat_indices, perm, offs)


def moe_weighted_scatter_csr(
    out_chunk: Tensor,
    weights: Tensor,
    flat_indices: Tensor,
    perm: Tensor,
    offs: Tensor,
    token_count: int,
    *,
    shared_out: Tensor | None = None,
    out_bf16: bool = False,
) -> Tensor:
    return _moe_weighted_scatter_op(
        out_chunk,
        weights,
        flat_indices,
        perm,
        offs,
        shared_out,
        token_count,
        out_bf16,
    )

