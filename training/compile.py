"""Torch compilation and boolean CLI parsing helpers shared across training stages."""

from __future__ import annotations

import argparse
import os

import torch
from torch import nn

compile_dynamic = False


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value from {value!r}")


def derive_et_low_level(model_dim: int, et_granularity: int, et_expansion: int, use_shared_expert: bool) -> dict[str, int]:
    if et_granularity <= 0 or (et_granularity & (et_granularity - 1)) != 0:
        raise ValueError(f"et_granularity must be a positive power of two, got {et_granularity}")
    if et_expansion <= 0:
        raise ValueError(f"et_expansion must be positive, got {et_expansion}")

    dense_intermediate = 4 * model_dim
    if dense_intermediate % et_granularity != 0:
        raise ValueError(
            f"4 * model_dim must be divisible by et_granularity, got 4*{model_dim} and G={et_granularity}"
        )

    moe_intermediate_size = dense_intermediate // et_granularity
    routed_experts = et_granularity * et_expansion
    total_experts = routed_experts + (1 if use_shared_expert else 0)
    avg_routed_per_token = (et_granularity - 1) if use_shared_expert else et_granularity
    return {
        "moe_intermediate_size": moe_intermediate_size,
        "num_experts": total_experts,
        "num_routed_experts": routed_experts,
        "num_experts_per_tok": avg_routed_per_token,
    }


def selected_flash_backend_is_fa4() -> bool:
    backend = os.environ.get("FLASH_ATTN_BACKEND", "auto").strip().lower()
    if backend in {"fa4", "flash4", "flash-attn-4"}:
        return True
    if backend == "auto" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 10:
            return True
    return False


def should_compile_model_fullgraph() -> bool:
    env_value = os.environ.get("TORCH_COMPILE_FULLGRAPH")
    if env_value is not None:
        return str2bool(env_value)

    if selected_flash_backend_is_fa4():
        return False
    return True


def get_compile_scope() -> str:
    env_value = os.environ.get("TORCH_COMPILE_SCOPE")
    if env_value is None:
        return "non_attn" if selected_flash_backend_is_fa4() else "model"

    scope = env_value.strip().lower().replace("-", "_")
    aliases = {
        "1": "model",
        "true": "model",
        "yes": "model",
        "full": "model",
        "top": "model",
        "all": "model",
        "none": "off",
        "0": "off",
        "false": "off",
        "no": "off",
        "moe": "non_attn",
        "moe_only": "non_attn",
        "non_attention": "non_attn",
    }
    scope = aliases.get(scope, scope)
    if scope not in {"model", "non_attn", "off"}:
        raise ValueError(
            "TORCH_COMPILE_SCOPE must be one of model/non_attn/off, "
            f"got {env_value!r}"
        )
    return scope


def compile_non_attention_modules(model: nn.Module) -> int:
    compiled = 0
    for block in getattr(model, "blocks", []):
        moe = getattr(block, "moe", None)
        if moe is not None:
            moe.forward = torch.compile(moe.forward, dynamic=compile_dynamic, fullgraph=True)
            compiled += 1

        mlp = getattr(block, "mlp", None)
        if mlp is not None:
            mlp.forward = torch.compile(mlp.forward, dynamic=compile_dynamic, fullgraph=True)
            compiled += 1
    return compiled


