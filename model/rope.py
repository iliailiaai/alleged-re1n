"""YaRN rotary position embeddings (standard and paired-head variants)."""

from __future__ import annotations

import math

import torch
from torch import nn


class Yarn(nn.Module):
    def __init__(self, head_dim, max_seq_len, block_size, device, init_attn_scale: float = 0.1):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.device = device
        self.init_attn_scale = float(init_attn_scale)
        self.reset()

    def gather_factors(self, seq_len: int, pos: torch.Tensor | None = None):
        if pos is None:
            assert self.factor1.size(0) >= seq_len
            return (
                self.factor1[None, :seq_len, None, :],
                self.factor2[None, :seq_len, None, :],
            )
        return self.factor1[pos][None, :, None, :], self.factor2[pos][None, :, None, :]

    @staticmethod
    def rotary_with_factors(x_BTHD, factor1, factor2):
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return factor1 * x_BTHD + factor2 * x_flip

    def rotary(self, x_BTHD, pos: torch.Tensor | None = None):
        if pos is None:
            assert self.factor1.size(0) >= x_BTHD.size(-3)
            factor1, factor2 = (
                self.factor1[None, : x_BTHD.size(-3), None, :],
                self.factor2[None, : x_BTHD.size(-3), None, :],
            )
        else:
            factor1, factor2 = self.factor1[pos], self.factor2[pos]
            factor1, factor2 = factor1[None, :, None, :], factor2[None, :, None, :]
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return factor1 * x_BTHD + factor2 * x_flip

    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=self.head_dim//4, dtype=torch.float32, device=self.device)
        angular_freq = angular_freq.repeat_interleave(2)
        # half-truncate RoPE by @YouJiacheng (w/ base freq tuning)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(self.head_dim//2)])
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.device)
        theta = torch.outer(t, angular_freq)
        self.factor1 = nn.Buffer(
            theta.cos().to(torch.bfloat16), persistent=False
        )
        self.factor2 = nn.Buffer(
            theta.sin().to(torch.bfloat16), persistent=False
        )
        self.factor2[..., 1::2] *= -1
        self.angular_freq = angular_freq
        # start with 0.1, inspired by 0.12 from @leloykun and learnable scalars used by @brendanh0gan https://x.com/hi_tysam/status/1879693583898591283
        self.attn_scale = self.init_attn_scale

    def apply(self, old_window: int, new_window: int, alpha: int=1, beta: int=32):
        rotations = self.block_size * old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.angular_freq.device)
        theta = torch.outer(t, self.angular_freq)
        self.factor1.copy_(theta.cos())
        self.factor2.copy_(theta.sin())
        self.factor2[..., 1::2] *= -1
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1

class YarnPairedHead(nn.Module):
    def __init__(self, head_dim, max_seq_len, block_size, device, init_attn_scale: float = 0.1):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.device = device
        self.init_attn_scale = float(init_attn_scale)
        self.reset()

    def gather_factors(self, seq_len: int, pos: torch.Tensor | None = None):
        if pos is None:
            assert self.factor1.size(0) >= seq_len
            return (
                self.factor1[None, :seq_len, None, :],
                self.factor2[None, :seq_len, None, :],
            )
        return self.factor1[pos][None, :, None, :], self.factor2[pos][None, :, None, :]

    @staticmethod
    def rotary_with_factors(x_BTHD, factor1, factor2):
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return factor1 * x_BTHD + factor2 * x_flip

    def rotary(self, x_BTHD, pos: torch.Tensor | None = None):
        if pos is None:
            assert self.factor1.size(0) >= x_BTHD.size(-3)
            factor1, factor2 = (
                self.factor1[None, : x_BTHD.size(-3), None, :],
                self.factor2[None, : x_BTHD.size(-3), None, :],
            )
        else:
            factor1, factor2 = self.factor1[pos], self.factor2[pos]
            factor1, factor2 = factor1[None, :, None, :], factor2[None, :, None, :]
        x_flip = x_BTHD.view(*x_BTHD.shape[:-1], x_BTHD.shape[-1] // 2, 2).flip(-1).view(x_BTHD.shape)
        return factor1 * x_BTHD + factor2 * x_flip

    def reset(self):
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=self.head_dim//4, dtype=torch.float32, device=self.device)
        angular_freq = angular_freq.repeat_interleave(2)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(self.head_dim//2)])
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.device)
        t_even = 2 * t
        t_odd = 2 * t + 1
        theta1 = torch.outer(t_even, angular_freq)
        theta2 = torch.outer(t_odd, angular_freq)
        self.factor1 = nn.Buffer(
            torch.cat((theta1.cos(),theta2.cos()), dim=-1).to(torch.bfloat16), 
            persistent=False
        )
        self.factor2 = nn.Buffer(
            torch.cat((theta1.sin(),theta2.sin()), dim=-1).to(torch.bfloat16), 
            persistent=False
        )
        self.factor2[..., 1::2] *= -1
        self.angular_freq = angular_freq
        # start with 0.1, inspired by 0.12 from @leloykun and learnable scalars used by @brendanh0gan https://x.com/hi_tysam/status/1879693583898591283
        self.attn_scale = self.init_attn_scale

    def apply(self, old_window: int, new_window: int, alpha: int=1, beta: int=32):
        rotations = self.block_size * old_window * self.angular_freq / (2 * torch.pi)
        scaling_factor = old_window / new_window
        interpolation_weight = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)
        self.angular_freq *= scaling_factor + interpolation_weight * (1 - scaling_factor)
        t = torch.arange(2*self.max_seq_len, dtype=torch.float32, device=self.angular_freq.device)
        t_even = 2 * t
        t_odd = 2 * t + 1
        theta1 = torch.outer(t_even, self.angular_freq)
        theta2 = torch.outer(t_odd, self.angular_freq)
        self.factor1.copy_(torch.cat((theta1.cos(),theta2.cos()), dim=-1))
        self.factor2.copy_( torch.cat((theta1.sin(),theta2.sin()), dim=-1))
        self.factor2[..., 1::2] *= -1
        self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1

