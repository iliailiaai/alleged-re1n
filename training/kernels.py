"""Triton and compiled CUDA kernels for Polar Express and NorMuon updates."""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch import Tensor

compile_dynamic = False



def _get_autotune_configs():
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": 8,
                "LOWER_UPPER": 1,
            },
            num_stages=stages,
            num_warps=warps,
        )
        for bm in [64, 128]
        for bn in [64, 128, 256]
        for bk in [64, 128]
        for stages, warps in [(3, 4), (3, 8), (4, 4)]
        # BUG (deferred): rectangular tiles (bm != bn) can write-write race across CTAs on mirrored blocks.
    if bm // bn <= 2 and bn // bm <= 2
    ]

@triton.jit
def _pid_to_block(
    pid,
    M,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # Split output matrix into blocks of size (BLOCK_SIZE_M, BLOCK_SIZE_N)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(M, BLOCK_SIZE_N)

    # Map PID to a single matrix in batch
    batch_idx = pid // (num_pid_m * num_pid_n)
    pid = pid % (num_pid_m * num_pid_n)

    # Map PID to 2D grid of blocks
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)

    m_idx = pid_m * BLOCK_SIZE_M
    n_idx = pid_n * BLOCK_SIZE_N
    return batch_idx, m_idx, n_idx

@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M", "K", "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
)
@triton.jit
def XXT_kernel(
    A_ptr, C_ptr,
    M, K,
    a_stride_b, a_stride_r, a_stride_c,
    c_stride_b, c_stride_r, c_stride_c,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    LOWER_UPPER: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    batch_idx, m_idx, n_idx = _pid_to_block(
        pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
    )

    # Skip blocks that don't need to be computed
    skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
    skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
    if skip_block_below_diag or skip_block_above_diag:
        return

    # Index into one matrix of batch
    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    # Create pointer arrays for A and A.T
    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Accumulate over blocks of K
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, at, accumulator)
        a_ptrs += BLOCK_SIZE_K * a_stride_c
        at_ptrs += BLOCK_SIZE_K * a_stride_c

    out_dtype = C_ptr.dtype.element_ty
    output = accumulator.to(out_dtype)

    # Store block of C
    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, output, mask=c_mask)

    # Store block of C mirrored across the diagonal
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
    tl.store(c_ptrs_t, output.T, mask=c_mask_t)

def XXT(A: torch.Tensor, out: torch.Tensor):
    """
    Launch Triton kernel to compute C = A @ A.T
    """
    assert A.ndim == 2 or A.ndim == 3
    M, K = A.shape[-2:]
    assert out.size(-2) == M, "Output matrix has incorrect shape"
    assert out.size(-1) == M, "Output matrix has incorrect shape"

    batch_size = A.size(0) if A.ndim == 3 else 1
    input_batch_stride = A.stride(0) if A.ndim == 3 else 0
    output_batch_stride = out.stride(0) if out.ndim == 3 else 0

    grid = lambda meta: (
        batch_size * triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
    )
    XXT_kernel[grid](
        A_ptr=A,
        C_ptr=out,
        M=M,
        K=K,
        a_stride_b=input_batch_stride,
        a_stride_r=A.stride(-2),
        a_stride_c=A.stride(-1),
        c_stride_b=output_batch_stride,
        c_stride_r=out.stride(-2),
        c_stride_c=out.stride(-1),
    )
    return out

@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M", "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
)
@triton.jit
def ba_plus_cAA_kernel(
    A_ptr, C_ptr,
    M,
    a_stride_b, a_stride_r, a_stride_c,
    c_stride_b, c_stride_r, c_stride_c,
    alpha, beta,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    LOWER_UPPER: tl.constexpr,
):
    # This is mostly duplicated from XXT_kernel, but also loads and adds a block of A
    # Performance is slightly slower than XXT_kernel, so we use two separate kernels
    pid = tl.program_id(axis=0)
    batch_idx, m_idx, n_idx = _pid_to_block(
        pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
    )

    # Skip blocks that don't need to be computed
    skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
    skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
    if skip_block_below_diag or skip_block_above_diag:
        return

    # Index into one matrix of batch
    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    # Create pointer arrays for A and A.T
    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Accumulate over blocks of K
    for k in tl.range(0, tl.cdiv(M, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < M - k * BLOCK_SIZE_K, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[:, None] < M - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, at, accumulator)
        a_ptrs += BLOCK_SIZE_K * a_stride_c
        at_ptrs += BLOCK_SIZE_K * a_stride_c

    # Load block of A to add (corresponds to the current block of C)
    offs_am = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_an = n_idx + tl.arange(0, BLOCK_SIZE_N)
    a_add_ptrs = A_ptr + (offs_am[:, None] * a_stride_r + offs_an[None, :] * a_stride_c)
    a_add_mask = (offs_am[:, None] < M) & (offs_an[None, :] < M)
    a_add = tl.load(a_add_ptrs, mask=a_add_mask, other=0.0).to(tl.float32)

    # Apply alpha and beta
    accumulator *= alpha
    accumulator += a_add * beta

    out_dtype = C_ptr.dtype.element_ty
    output = accumulator.to(out_dtype)

    # Store block of C
    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, output, mask=c_mask)

    # Store block of C mirrored across the diagonal
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
    tl.store(c_ptrs_t, output.T, mask=c_mask_t)

def ba_plus_cAA(A: torch.Tensor, alpha: float, beta: float, out: torch.Tensor):
    """
    Launch Triton kernel to compute C = alpha * A @ A.T + beta * A
    """
    assert A.ndim == 2 or A.ndim == 3
    M, K = A.shape[-2:]
    assert M == K, "Input matrix must be square"
    assert out.size(-2) == M
    assert out.size(-1) == M

    batch_size = A.size(0) if A.ndim == 3 else 1
    input_batch_stride = A.stride(0) if A.ndim == 3 else 0
    output_batch_stride = out.stride(0) if out.ndim == 3 else 0

    grid = lambda meta: (
        batch_size * triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
    )
    ba_plus_cAA_kernel[grid](
        A_ptr=A,
        C_ptr=out,
        M=M,
        a_stride_b=input_batch_stride,
        a_stride_r=A.stride(-2),
        a_stride_c=A.stride(-1),
        c_stride_b=output_batch_stride,
        c_stride_r=out.stride(-2),
        c_stride_c=out.stride(-1),
        alpha=alpha,
        beta=beta,
    )
    return out

# Computed for num_iters=5, safety_factor=2e-2, cushion=2
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)
]

@torch.library.custom_op("nanogpt::normuon_matrix_norm", mutates_args=())
def normuon_matrix_norm(x: Tensor) -> Tensor:
    # Keep the BF16 norm materialized. Inductor's independently tuned reduction
    # changes the FP32 summation order between devices; Polar Express amplifies
    # the rounding difference and makes replicated optimizer states diverge.
    return torch.linalg.vector_norm(x, ord=2, dim=(-2, -1), keepdim=True)


@normuon_matrix_norm.register_fake
def normuon_matrix_norm_fake(x: Tensor) -> Tensor:
    return x.new_empty((*x.shape[:-2], 1, 1))


@torch.compile(dynamic=compile_dynamic, fullgraph=True) # Must use dynamic=False or else it's much slower
def polar_express(G: torch.Tensor, split_baddbmm: bool = False):
    """
    Polar Express Sign Method: https://arxiv.org/pdf/2505.16932
    by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.
    """
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (normuon_matrix_norm(X) * (1 + 2e-2) + 1e-6)

    # Allocate buffers
    X = X.contiguous()
    A = torch.empty((*X.shape[:-1], X.size(-2)), device=X.device, dtype=X.dtype)
    B = torch.empty_like(A)
    C = torch.empty_like(X)

    # Select batched vs unbatched
    if split_baddbmm:
        BX_matmul = torch.bmm if X.ndim > 2 else torch.mm
    else:
        aX_plus_BX = torch.baddbmm if X.ndim > 2 else torch.addmm

    # Perform the iterations
    for a, b, c in polar_express_coeffs:
        XXT(X, out=A)  # A = X @ X.mT
        ba_plus_cAA(A, alpha=c, beta=b, out=B)  # B = b * A + c * A @ A

        # Referencing X twice causes pytorch to make a defensive copy,
        # resulting in a cudaMemcpyAsync in baddbmm.
        # For large matrices (i.e., the mlp weights), it's faster to split
        # the operation into two kernels to avoid this.
        if split_baddbmm:
            BX_matmul(B, X, out=C)  # C = B @ X
            C.add_(X, alpha=a)      # C = C + a*X  (in-place, X only read)
        else:
            aX_plus_BX(X, B, X, beta=a, out=C)  # C = a * X + B @ X

        X, C = C, X  # Swap references to avoid unnecessary copies

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


# -----------------------------------------------------------------------------
# Compiled helpers for NorMuon by @chrisjmccormick

@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def cautious_wd_and_update_inplace(p, mantissa, grad, wd_tensor, lr_tensor):
    """
    Cautious weight decay + parameter update. wd_tensor and lr_tensor are 0-D CPU tensors.
    Mantissa is tracked to enable higher precision updates on bfloat16 parameters.
    bfloat16 format: 1 sign bit + 8 exponent bits + 7 mantissa bits = 16 bits total
    float32 format: 1 sign bit + 8 exponent bits + 23 mantissa bits = 32 bits total
    """
    assert p.dtype == mantissa.dtype == torch.uint16
    grad = grad.float()
    wd_factor = wd_tensor.to(torch.float32)
    lr_factor = lr_tensor.to(torch.float32)
    p_precise_raw = (p.to(torch.uint32) << 16) | mantissa.to(torch.uint32)
    p_precise = p_precise_raw.view(torch.float32)
    mask = (grad * p_precise) >= 0
    p_precise.copy_(p_precise - (p_precise * mask * wd_factor * lr_factor) - (grad * lr_factor))
    p.copy_((p_precise_raw >> 16).to(torch.uint16))
    mantissa.copy_(p_precise_raw.to(torch.uint16))

# Independently tuned Inductor reductions can change FP32 optimizer state
# between devices. Keep these reductions in the common eager CUDA kernels.
@torch.compiler.disable
def apply_normuon_variance_reduction(v_chunk, second_momentum_buffer, beta2, red_dim):
    """NorMuon variance reduction. Algebraically fuses the normalization steps to minimize memory ops."""
    v_mean = v_chunk.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = v_chunk.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True).mul_(red_dim_size)
    v_norm = v_norm_sq.sqrt_()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt_()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt_()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min_(1e-10))
    return v_chunk.mul_(final_scale.type_as(v_chunk))





@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def cautious_wd_and_update_inplace_batched(p, mantissa, grad, wd_tensor, lr_tensor):
    assert p.dtype == mantissa.dtype == torch.uint16
    grad = grad.float()
    wd_factor = wd_tensor.to(torch.float32)
    lr_factor = lr_tensor.to(torch.float32)
    p_precise_raw = (p.to(torch.uint32) << 16) | mantissa.to(torch.uint32)
    p_precise = p_precise_raw.view(torch.float32)
    mask = (grad * p_precise) >= 0
    p_precise.copy_(p_precise - (p_precise * mask * wd_factor * lr_factor) - (grad * lr_factor))
    p.copy_((p_precise_raw >> 16).to(torch.uint16))
    mantissa.copy_(p_precise_raw.to(torch.uint16))


@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def fused_momentum_lerp(grad_bf16: Tensor, momentum_buffer: Tensor, beta_tensor: Tensor) -> Tensor:
    g = grad_bf16.float()
    beta = beta_tensor.to(torch.float32)
    momentum_buffer.lerp_(g, 1.0 - beta)
    return g.lerp(momentum_buffer, beta).bfloat16()


@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def polar_express_hybrid(G: torch.Tensor, split_baddbmm: bool = False):
    """Blackwell-optimized Polar Express: Triton XXT + cuBLAS baddbmm(A@A) + cuBLAS bmm(B@X)."""
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (normuon_matrix_norm(X) * (1 + 2e-2) + 1e-6)
    X = X.contiguous()
    A = torch.empty((*X.shape[:-1], X.size(-2)), device=X.device, dtype=X.dtype)
    is_batched = X.ndim > 2
    n_iters = len(polar_express_coeffs)
    for idx, (a, b, c) in enumerate(polar_express_coeffs):
        if X.is_cuda:
            XXT(X, out=A)
        elif is_batched:
            torch.bmm(X, X.mT, out=A)
        else:
            torch.mm(X, X.mT, out=A)
        is_last_transposed = transposed and (idx == n_iters - 1)
        if is_batched:
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
            if is_last_transposed:
                # B is symmetric (B == B.mT), so (B @ X).mT == X.mT @ B directly into contiguous [B, M, N].
                Xt = X.mT
                C = torch.bmm(Xt, B)
                C.add_(Xt, alpha=a)
                return C
            C = torch.bmm(B, X)
            C.add_(X, alpha=a)
        else:
            B = torch.addmm(A, A, A, beta=b, alpha=c)
            if is_last_transposed:
                Xt = X.mT
                C = torch.mm(Xt, B)
                C.add_(Xt, alpha=a)
                return C
            C = torch.mm(B, X)
            C.add_(X, alpha=a)
        X = C
    if transposed:
        X = X.mT
    return X


@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def apply_normuon_variance_reduction_compiled(
    v_chunk: Tensor,
    second_momentum_buffer: Tensor,
    beta2_tensor: Tensor,
    red_dim: int,
) -> Tensor:
    v_mean = v_chunk.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = v_chunk.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    beta2 = beta2_tensor.to(dtype=second_momentum_buffer.dtype)
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1.0 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    return v_chunk * final_scale.type_as(v_chunk)


@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def fused_var_red_and_cautious_update_inplace(
    p: Tensor,
    mantissa: Tensor,
    v_chunk: Tensor,
    second_momentum_buffer: Tensor,
    beta2_tensor: Tensor,
    red_dim: int,
    wd_tensor: Tensor,
    lr_tensor: Tensor,
) -> None:
    """Single-pass fused NorMuon variance reduction + cautious weight decay + uint16 mantissa update."""
    assert p.dtype == mantissa.dtype == torch.uint16
    v_mean = v_chunk.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = v_chunk.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    beta2 = beta2_tensor.to(dtype=second_momentum_buffer.dtype)
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1.0 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_dim_size) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    grad = (v_chunk * final_scale.type_as(v_chunk)).float()

    wd_factor = wd_tensor.to(torch.float32)
    lr_factor = lr_tensor.to(torch.float32)
    p_precise_raw = (p.to(torch.uint32) << 16) | mantissa.to(torch.uint32)
    p_precise = p_precise_raw.view(torch.float32)
    mask = (grad * p_precise) >= 0
    p_precise.copy_(p_precise - (p_precise * mask * wd_factor * lr_factor) - (grad * lr_factor))
    p.copy_((p_precise_raw >> 16).to(torch.uint16))
    mantissa.copy_(p_precise_raw.to(torch.uint16))



@triton.jit
def _sym_xxt_bw_kernel(
    A_ptr, C_ptr, M, K, sb_a, sr_a, sb_c, sr_c,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(M, BN)
    b = pid // (num_m * num_n)
    rem = pid % (num_m * num_n)
    pm = rem // num_n
    pn = rem % num_n
    pm, pn = tl.swizzle2d(pm, pn, num_m, num_n, GM)
    m0 = pm * BM
    n0 = pn * BN
    if m0 + BM <= n0:
        return
    A_ptr += b * sb_a
    C_ptr += b * sb_c
    om = m0 + tl.arange(0, BM)
    on = n0 + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        mk = (k0 + ok) < K
        a = tl.load(A_ptr + om[:, None] * sr_a + (k0 + ok)[None, :], mask=(om[:, None] < M) & mk[None, :], other=0.0)
        at = tl.load(A_ptr + on[None, :] * sr_a + (k0 + ok)[:, None], mask=(on[None, :] < M) & mk[:, None], other=0.0)
        acc = tl.dot(a, at, acc)
    out = acc.to(C_ptr.dtype.element_ty)
    mm = (om[:, None] < M) & (on[None, :] < M)
    tl.store(C_ptr + om[:, None] * sr_c + on[None, :], out, mask=mm)
    if m0 >= n0 + BN:
        tl.store(C_ptr + on[:, None] * sr_c + om[None, :], out.T, mask=(on[:, None] < M) & (om[None, :] < M))
    elif m0 > n0:
        strict_lower = (om[:, None] > on[None, :]) & mm
        tl.store(C_ptr + on[None, :] * sr_c + om[:, None], out, mask=strict_lower)


@triton.jit
def _sym_poly_bw_kernel(
    A_ptr, B_ptr, M, a_diag, beta, alpha, sb_a, sr_a, sb_b, sr_b,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(M, BN)
    b = pid // (num_m * num_n)
    rem = pid % (num_m * num_n)
    pm = rem // num_n
    pn = rem % num_n
    pm, pn = tl.swizzle2d(pm, pn, num_m, num_n, GM)
    m0 = pm * BM
    n0 = pn * BN
    if m0 + BM <= n0:
        return
    A_ptr += b * sb_a
    B_ptr += b * sb_b
    om = m0 + tl.arange(0, BM)
    on = n0 + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, M, BK):
        mk = (k0 + ok) < M
        a = tl.load(A_ptr + om[:, None] * sr_a + (k0 + ok)[None, :], mask=(om[:, None] < M) & mk[None, :], other=0.0)
        at = tl.load(A_ptr + on[None, :] * sr_a + (k0 + ok)[:, None], mask=(on[None, :] < M) & mk[:, None], other=0.0)
        acc = tl.dot(a, at, acc)
    mm = (om[:, None] < M) & (on[None, :] < M)
    a_tile = tl.load(A_ptr + om[:, None] * sr_a + on[None, :], mask=mm, other=0.0).to(tl.float32)
    val = beta * a_tile + alpha * acc
    if m0 < n0 + BN and n0 < m0 + BM:
        val = val + tl.where(om[:, None] == on[None, :], a_diag, 0.0)
    out = val.to(B_ptr.dtype.element_ty)
    tl.store(B_ptr + om[:, None] * sr_b + on[None, :], out, mask=mm)
    if m0 >= n0 + BN:
        tl.store(B_ptr + on[:, None] * sr_b + om[None, :], out.T, mask=(on[:, None] < M) & (om[None, :] < M))
    elif m0 > n0:
        strict_lower = (om[:, None] > on[None, :]) & mm
        tl.store(B_ptr + on[None, :] * sr_b + om[:, None], out, mask=strict_lower)


@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def _prep_pe_norm_t(G: Tensor) -> Tensor:
    X = G.bfloat16().mT
    return (X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)).contiguous()


_PE_V4_SCRATCH: dict[tuple, tuple[Tensor, Tensor, Tensor]] = {}


def polar_express_v4(G: Tensor, split_baddbmm: bool = False) -> Tensor:
    if (
        os.environ.get("USE_PE_V4", "1") != "1"
        or not G.is_cuda
        or G.ndim != 3
        or min(G.size(-2), G.size(-1)) < 512
        or G.size(0) < 8
    ):
        return polar_express_hybrid(G, split_baddbmm=split_baddbmm)

    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = _prep_pe_norm_t(G)
    else:
        X = G.bfloat16()
        X = (X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)).contiguous()
    B_, M, K = X.shape
    key = (X.device, X.dtype, B_, M, K)
    bufs = _PE_V4_SCRATCH.get(key)
    if bufs is None:
        bufs = (
            torch.empty((B_, M, M), device=X.device, dtype=X.dtype),
            torch.empty((B_, M, M), device=X.device, dtype=X.dtype),
            torch.empty((B_, M, K), device=X.device, dtype=X.dtype),
        )
        _PE_V4_SCRATCH[key] = bufs
    A, B_mat, C = bufs
    grid_xxt = (B_ * triton.cdiv(M, 128) * triton.cdiv(M, 256),)
    grid_poly = (B_ * triton.cdiv(M, 128) * triton.cdiv(M, 128),)
    n_iters = len(polar_express_coeffs)
    for idx, (a, b, c) in enumerate(polar_express_coeffs):
        _sym_xxt_bw_kernel[grid_xxt](
            X, A, M, K, X.stride(0), X.stride(1), A.stride(0), A.stride(1),
            BM=128, BN=256, BK=64, GM=8, num_warps=8, num_stages=4,
        )
        _sym_poly_bw_kernel[grid_poly](
            A, B_mat, M, float(a), float(b), float(c),
            A.stride(0), A.stride(1), B_mat.stride(0), B_mat.stride(1),
            BM=128, BN=128, BK=64, GM=8, num_warps=4, num_stages=3,
        )
        if transposed and idx == n_iters - 1:
            return torch.bmm(X.mT, B_mat)
        torch.bmm(B_mat, X, out=C)
        X, C = C, X
    return X.clone()




@triton.jit
def _pe_sqsum_2d_kernel(X_ptr, out_ptr, N_per_b, stride_b, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_per_b
    x = tl.load(X_ptr + b * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(x * x, axis=0)
    tl.atomic_add(out_ptr + b, s)


@triton.jit
def _pe_scale_transpose_kernel(
    X_ptr, Y_ptr, inv_norm_ptr,
    R, C, sx_b, sx_r, sy_b, sy_r,
    BR: tl.constexpr, BC: tl.constexpr,
):
    b = tl.program_id(2)
    r0 = tl.program_id(0) * BR
    c0 = tl.program_id(1) * BC
    inv_n = tl.load(inv_norm_ptr + b)
    or_ = r0 + tl.arange(0, BR)
    oc_ = c0 + tl.arange(0, BC)
    mask = (or_[:, None] < R) & (oc_[None, :] < C)
    x = tl.load(X_ptr + b * sx_b + or_[:, None] * sx_r + oc_[None, :], mask=mask, other=0.0).to(tl.float32)
    y = (x * inv_n).to(tl.bfloat16)
    tl.store(
        Y_ptr + b * sy_b + oc_[:, None] * sy_r + or_[None, :],
        tl.trans(y),
        mask=(oc_[:, None] < C) & (or_[None, :] < R),
    )


@triton.jit
def _pe_scale_copy_kernel(X_ptr, Y_ptr, inv_norm_ptr, N_per_b, stride_b, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    inv_n = tl.load(inv_norm_ptr + b)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_per_b
    x = tl.load(X_ptr + b * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y_ptr + b * stride_b + offs, (x * inv_n).to(tl.bfloat16), mask=mask)


@triton.jit
def _sym_xxt_v5_kernel(
    A_ptr, C_ptr, M, K, sb_a, sr_a, sb_c, sr_c,
    tri_m_ptr, tri_n_ptr, n_tri,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // n_tri
    t = pid % n_tri
    pm = tl.load(tri_m_ptr + t)
    pn = tl.load(tri_n_ptr + t)
    m0 = pm * BM
    n0 = pn * BN
    A_ptr += b * sb_a
    C_ptr += b * sb_c
    om = m0 + tl.arange(0, BM)
    on = n0 + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        mk = (k0 + ok) < K
        a = tl.load(A_ptr + om[:, None] * sr_a + (k0 + ok)[None, :], mask=(om[:, None] < M) & mk[None, :], other=0.0)
        at = tl.load(A_ptr + on[None, :] * sr_a + (k0 + ok)[:, None], mask=(on[None, :] < M) & mk[:, None], other=0.0)
        acc = tl.dot(a, at, acc)
    out = acc.to(C_ptr.dtype.element_ty)
    mm = (om[:, None] < M) & (on[None, :] < M)
    tl.store(C_ptr + om[:, None] * sr_c + on[None, :], out, mask=mm)
    if m0 >= n0 + BN:
        tl.store(C_ptr + on[:, None] * sr_c + om[None, :], out.T, mask=(on[:, None] < M) & (om[None, :] < M))
    elif m0 > n0:
        strict_lower = (om[:, None] > on[None, :]) & mm
        tl.store(C_ptr + on[:, None] * sr_c + om[None, :], out.T, mask=strict_lower.T)


@triton.jit
def _sym_poly_v5_kernel(
    A_ptr, B_ptr, M, a_diag, beta, alpha, sb_a, sr_a, sb_b, sr_b,
    tri_m_ptr, tri_n_ptr, n_tri,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // n_tri
    t = pid % n_tri
    pm = tl.load(tri_m_ptr + t)
    pn = tl.load(tri_n_ptr + t)
    m0 = pm * BM
    n0 = pn * BN
    A_ptr += b * sb_a
    B_ptr += b * sb_b
    om = m0 + tl.arange(0, BM)
    on = n0 + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, M, BK):
        mk = (k0 + ok) < M
        a = tl.load(A_ptr + om[:, None] * sr_a + (k0 + ok)[None, :], mask=(om[:, None] < M) & mk[None, :], other=0.0)
        at = tl.load(A_ptr + on[None, :] * sr_a + (k0 + ok)[:, None], mask=(on[None, :] < M) & mk[:, None], other=0.0)
        acc = tl.dot(a, at, acc)
    mm = (om[:, None] < M) & (on[None, :] < M)
    a_tile = tl.load(A_ptr + om[:, None] * sr_a + on[None, :], mask=mm, other=0.0).to(tl.float32)
    val = beta * a_tile + alpha * acc
    if m0 < n0 + BN and n0 < m0 + BM:
        val = val + tl.where(om[:, None] == on[None, :], a_diag, 0.0)
    out = val.to(B_ptr.dtype.element_ty)
    tl.store(B_ptr + om[:, None] * sr_b + on[None, :], out, mask=mm)
    if m0 >= n0 + BN:
        tl.store(B_ptr + on[:, None] * sr_b + om[None, :], out.T, mask=(on[:, None] < M) & (om[None, :] < M))
    elif m0 > n0:
        strict_lower = (om[:, None] > on[None, :]) & mm
        tl.store(B_ptr + on[:, None] * sr_b + om[None, :], out.T, mask=strict_lower.T)


_PE_TRI_TABLES: dict[tuple, tuple[Tensor, Tensor]] = {}
_PE_V5_SCRATCH: dict[tuple, tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = {}


def _get_pe_tri_table(M: int, BM: int, BN: int, device: torch.device) -> tuple[Tensor, Tensor]:
    key = (M, BM, BN, device)
    tbl = _PE_TRI_TABLES.get(key)
    if tbl is None:
        nm = triton.cdiv(M, BM)
        nn = triton.cdiv(M, BN)
        ms, ns = [], []
        for pm in range(nm):
            for pn in range(nn):
                if pm * BM + BM > pn * BN:
                    ms.append(pm)
                    ns.append(pn)
        tbl = (
            torch.tensor(ms, dtype=torch.int32, device=device),
            torch.tensor(ns, dtype=torch.int32, device=device),
        )
        _PE_TRI_TABLES[key] = tbl
    return tbl


def polar_express_v5(G: Tensor, split_baddbmm: bool = False) -> Tensor:
    if (
        os.environ.get("USE_PE_V5", "1") != "1"
        or os.environ.get("USE_PE_V4", "1") != "1"
        or not G.is_cuda
        or G.ndim != 3
        or min(G.size(-2), G.size(-1)) < 512
        or G.size(0) < 8
    ):
        return polar_express_v4(G, split_baddbmm=split_baddbmm)

    G_bf16 = G.bfloat16() if G.dtype != torch.bfloat16 else G
    if not G_bf16.is_contiguous():
        G_bf16 = G_bf16.contiguous()
    B_, R, C_in = G_bf16.shape
    transposed = R > C_in
    M, K = (C_in, R) if transposed else (R, C_in)

    key = (G_bf16.device, G_bf16.dtype, B_, M, K)
    bufs = _PE_V5_SCRATCH.get(key)
    if bufs is None:
        bufs = (
            torch.empty((B_, M, K), device=G_bf16.device, dtype=G_bf16.dtype),
            torch.empty((B_, M, M), device=G_bf16.device, dtype=G_bf16.dtype),
            torch.empty((B_, M, M), device=G_bf16.device, dtype=G_bf16.dtype),
            torch.empty((B_, M, K), device=G_bf16.device, dtype=G_bf16.dtype),
            torch.empty((B_,), device=G_bf16.device, dtype=torch.float32),
        )
        _PE_V5_SCRATCH[key] = bufs
    X, A, B_mat, C_buf, sq_buf = bufs

    N = R * C_in
    sq_buf.zero_()
    BLOCK = 4096
    _pe_sqsum_2d_kernel[(triton.cdiv(N, BLOCK), B_)](
        G_bf16, sq_buf, N, G_bf16.stride(0), BLOCK=BLOCK, num_warps=8
    )
    inv_norm = 1.0 / (sq_buf.sqrt() * 1.02 + 1e-6)
    if transposed:
        _pe_scale_transpose_kernel[(triton.cdiv(R, 64), triton.cdiv(C_in, 64), B_)](
            G_bf16, X, inv_norm, R, C_in,
            G_bf16.stride(0), G_bf16.stride(1), X.stride(0), X.stride(1),
            BR=64, BC=64, num_warps=4, num_stages=2,
        )
    else:
        _pe_scale_copy_kernel[(triton.cdiv(N, BLOCK), B_)](
            G_bf16, X, inv_norm, N, G_bf16.stride(0), BLOCK=BLOCK, num_warps=8
        )

    tm, tn = _get_pe_tri_table(M, 128, 256, G_bf16.device)
    nt = tm.numel()
    grid_tri = (B_ * nt,)
    n_iters = len(polar_express_coeffs)
    for idx, (a, b, c) in enumerate(polar_express_coeffs):
        _sym_xxt_v5_kernel[grid_tri](
            X, A, M, K, X.stride(0), X.stride(1), A.stride(0), A.stride(1),
            tm, tn, nt, BM=128, BN=256, BK=64, num_warps=8, num_stages=4,
        )
        _sym_poly_v5_kernel[grid_tri](
            A, B_mat, M, float(a), float(b), float(c),
            A.stride(0), A.stride(1), B_mat.stride(0), B_mat.stride(1),
            tm, tn, nt, BM=128, BN=256, BK=64, num_warps=8, num_stages=4,
        )
        if idx == n_iters - 1:
            if transposed:
                return torch.bmm(X.mT, B_mat)
            return torch.bmm(B_mat, X)
        torch.bmm(B_mat, X, out=C_buf)
        X, C_buf = C_buf, X
    return X


def default_muon_kernels() -> SimpleNamespace:
    return SimpleNamespace(
        polar_express=polar_express_v5,
        variance_reduction=apply_normuon_variance_reduction_compiled,
        cautious_update=cautious_wd_and_update_inplace,
        cautious_update_batched=cautious_wd_and_update_inplace_batched,
        fused_momentum=fused_momentum_lerp,
        fused_var_red_cautious=fused_var_red_and_cautious_update_inplace,
    )
