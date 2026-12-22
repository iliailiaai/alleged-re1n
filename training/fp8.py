"""Custom FP8 linear operators for the language modeling head."""

from __future__ import annotations

import torch
from torch import Tensor


@torch.compile(dynamic=False, fullgraph=True)
def _mm_fwd_impl(x: Tensor, w: Tensor, x_s: float, w_s: float) -> tuple[Tensor, Tensor, Tensor]:
    assert x.is_contiguous() and w.is_contiguous()
    x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
    w_f8 = w.div(w_s).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(
        x_f8,
        w_f8.T,
        out_dtype=torch.bfloat16,
        scale_a=x.new_tensor(x_s, dtype=torch.float32),
        scale_b=x.new_tensor(w_s, dtype=torch.float32),
        use_fast_accum=True,
    )
    return out, x_f8, w_f8


@torch.compile(dynamic=False, fullgraph=True)
def _mm_bwd_impl(
    grad: Tensor,
    x_f8: Tensor,
    w_f8: Tensor,
    x_s: float,
    w_s: float,
    grad_s: float,
) -> tuple[Tensor, Tensor]:
    assert grad.is_contiguous()
    x_inv_s = grad.new_tensor(x_s, dtype=torch.float32)
    w_inv_s = grad.new_tensor(w_s, dtype=torch.float32)
    grad_inv_s = grad.new_tensor(grad_s, dtype=torch.float32)
    grad_f8 = grad.div(grad_s).to(torch.float8_e5m2)
    grad_x = torch._scaled_mm(
        grad_f8,
        w_f8.T.contiguous().T,
        out_dtype=torch.bfloat16,
        scale_a=grad_inv_s,
        scale_b=w_inv_s,
        use_fast_accum=False,
    )
    grad_w = torch._scaled_mm(
        x_f8.T.contiguous(),
        grad_f8.T.contiguous().T,
        out_dtype=torch.float32,
        scale_a=x_inv_s,
        scale_b=grad_inv_s,
        use_fast_accum=False,
    ).T
    return grad_x, grad_w


@torch.library.custom_op("nanogpt::mm", mutates_args=())
def mm_op(x: Tensor, w: Tensor, x_s: float, w_s: float, grad_s: float) -> tuple[Tensor, Tensor, Tensor]:
    return _mm_fwd_impl(x, w, x_s, w_s)


@mm_op.register_fake
def _(x: Tensor, w: Tensor, *_):
    assert x.ndim == w.ndim == 2
    assert x.shape[1] == w.shape[1]
    assert x.device == w.device
    assert x.is_contiguous() and w.is_contiguous()
    return x @ w.T, x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)


@torch.library.custom_op("nanogpt::mm_backward", mutates_args=())
def mm_backward_op(g: Tensor, x_f8: Tensor, w_f8: Tensor, x_s: float, w_s: float, grad_s: float) -> tuple[Tensor, Tensor]:
    return _mm_bwd_impl(g, x_f8, w_f8, x_s, w_s, grad_s)


@mm_backward_op.register_fake
def _(g: Tensor, x_f8: Tensor, w_f8: Tensor, *_):
    return x_f8.to(torch.bfloat16), w_f8.T.contiguous().T.to(torch.float32)


def backward(ctx, grad_out: Tensor, *_):
    x_f8, w_f8 = ctx.saved_tensors
    x_s, w_s, grad_s = ctx.scales
    grad_x, grad_w = torch.ops.nanogpt.mm_backward(
        grad_out, x_f8, w_f8, x_s, w_s, grad_s
    )
    return grad_x, grad_w, None, None, None


def setup_context(ctx: torch.autograd.function.FunctionCtx, inputs, output):
    *_, x_s, w_s, grad_s = inputs
    _, x_f8, w_f8 = output
    ctx.save_for_backward(x_f8, w_f8)
    ctx.scales = x_s, w_s, grad_s
    ctx.set_materialize_grads(False)


mm_op.register_autograd(backward, setup_context=setup_context)
