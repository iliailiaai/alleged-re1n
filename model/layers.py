"""Core neural network layers and helpers shared across MoE-ET blocks."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from training.rmsnorm import triton_rms_norm


def norm(x: Tensor):
    if os.environ.get('USE_TRITON_RMSNORM', '0') == '1' and x.is_cuda:
        return triton_rms_norm(x)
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


def next_multiple_of_n(v: float | int, *, n: int):
    return next(x for x in range(n, int(v) + 1 + n, n) if x >= v)


def _repo_matrix_std(fan_out: int, fan_in: int) -> float:
    return (1.0 / math.sqrt(fan_in)) * min(1.0, math.sqrt(fan_out / fan_in))


class ExpertMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.weight1 = nn.Parameter(torch.empty(hidden_dim, dim, dtype=torch.bfloat16))
        self.weight2 = nn.Parameter(torch.empty(hidden_dim, dim, dtype=torch.bfloat16))
        self.weight1.label = "mlp"
        self.weight2.label = "mlp"
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = _repo_matrix_std(self.weight1.shape[0], self.weight1.shape[1])
        with torch.no_grad():
            self.weight1.normal_(mean=0.0, std=std)
            self.weight2.zero_()

    def forward(self, x: Tensor) -> Tensor:
        z = F.linear(x, self.weight1.type_as(x))
        if os.environ.get('USE_SINGLE_TENSOR_RELUSQ', '0') == '1':
            return _ReluSqLinearFn.apply(z, self.weight2)
        h = F.relu(z).square()
        return F.linear(h, self.weight2.T.type_as(h))


class DenseMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight1 = nn.Parameter(torch.empty(4 * dim, dim, dtype=torch.bfloat16))
        self.weight2 = nn.Parameter(torch.empty(4 * dim, dim, dtype=torch.bfloat16))
        self.weight1.label = "mlp"
        self.weight2.label = "mlp"
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = _repo_matrix_std(self.weight1.shape[0], self.weight1.shape[1])
        with torch.no_grad():
            self.weight1.normal_(mean=0.0, std=std)
            self.weight2.zero_()

    def forward(self, x: Tensor) -> Tensor:
        z = F.linear(x, self.weight1.type_as(x))
        if os.environ.get('USE_SINGLE_TENSOR_RELUSQ', '0') == '1':
            return _ReluSqLinearFn.apply(z, self.weight2)
        h = F.relu(z).square()
        return F.linear(h, self.weight2.T.type_as(h))




class _ReluSqLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, w2: Tensor) -> Tensor:
        h = F.relu(z).square()
        out = F.linear(h, w2.T.type_as(h))
        ctx.save_for_backward(z, w2)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        z, w2 = ctx.saved_tensors
        r = F.relu(z)
        h = r.square()
        w2_cast = w2.type_as(grad_out)
        dh = F.linear(grad_out, w2_cast)
        dw2 = torch.matmul(h.reshape(-1, h.shape[-1]).T, grad_out.reshape(-1, grad_out.shape[-1])).to(w2.dtype)
        dz = (2.0 * r) * dh
        return dz, dw2


class _ReluSqBmmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: Tensor, w2: Tensor) -> Tensor:
        h = F.relu(z).square()
        out = torch.bmm(h, w2)
        ctx.save_for_backward(z, w2)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        z, w2 = ctx.saved_tensors
        r = F.relu(z)
        h = r.square()
        dh = torch.bmm(grad_out, w2.transpose(1, 2))
        dw2 = torch.bmm(h.transpose(1, 2), grad_out)
        dz = (2.0 * r) * dh
        return dz, dw2


def relu_sq_bmm(z: Tensor, w2: Tensor) -> Tensor:
    if os.environ.get("USE_SINGLE_TENSOR_RELUSQ", "0") == "1":
        return _ReluSqBmmFn.apply(z, w2)
    return torch.bmm(F.relu(z).square(), w2)
