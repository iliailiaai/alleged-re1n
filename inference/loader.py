from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model.gpt import GPT
from training.runtime import get_base_dir, replay_yarn_to_final
from training.schedulers import get_final_ws


def _checkpoint_dir(dirname: str | Path) -> Path:
    path = Path(dirname).expanduser()
    if path.is_absolute():
        return path
    return Path(get_base_dir()) / "base_checkpoints" / path


def _torch_load(path: Path, *, device: torch.device, mmap: bool = False):
    kwargs = {"map_location": device, "weights_only": False}
    if mmap:
        kwargs["mmap"] = True
    try:
        return torch.load(path, **kwargs)
    except TypeError:
        kwargs.pop("mmap", None)
        return torch.load(path, **kwargs)


def is_posttrain_meta(meta_data: dict[str, Any]) -> bool:
    """Return True for SFT/alignment checkpoints (always initialized from a finished pretrain)."""
    user_config = meta_data.get("user_config")
    if isinstance(user_config, dict) and (
        "src_tag" in user_config or "po_mode" in user_config or "po_base_tag" in user_config
    ):
        return True
    ws_schedule = tuple(meta_data.get("ws_schedule") or ())
    ws_final = int(meta_data.get("ws_final", 13))
    return len(ws_schedule) == 1 and int(ws_schedule[0]) == ws_final


def resolve_split_embed(meta_data: dict[str, Any]) -> bool:
    """Determine whether ``embed.weight`` was untied from ``lm_head.weight`` for this checkpoint."""
    explicit = meta_data.get("split_embed")
    if explicit is not None:
        return bool(explicit)
    if is_posttrain_meta(meta_data):
        return True

    user_config = meta_data.get("user_config")
    cfg = meta_data.get("model_config")
    untie_step = -1
    if isinstance(user_config, dict) and "untie_step" in user_config:
        untie_step = int(user_config["untie_step"])
    elif cfg is not None and hasattr(cfg, "et_untie_step"):
        untie_step = int(cfg.et_untie_step)

    if untie_step >= 0:
        split_step = untie_step
    else:
        num_scheduled = int(meta_data.get("num_scheduled", 0))
        if num_scheduled <= 0:
            return False
        split_step = math.ceil((2 / 3) * num_scheduled) | 1
    return int(meta_data.get("step", 0)) >= split_step


def resolve_inference_ws(
    meta_data: dict[str, Any],
    ws_override: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve inference/eval attention windows matching the checkpoint stage and config."""
    if ws_override is not None:
        return (int(ws_override[0]), int(ws_override[1]))

    cfg = meta_data.get("model_config")
    ws_schedule = tuple(meta_data["ws_schedule"])
    ws_final = int(meta_data["ws_final"])
    if bool(getattr(cfg, "et_disable_ws_schedule", False)):
        ws_long = int(ws_schedule[0])
        return (max(1, ws_long // 2), ws_long)
    if is_posttrain_meta(meta_data):
        return (max(1, ws_final // 2), 20)
    return get_final_ws(
        meta_data["step"],
        meta_data["num_scheduled"],
        ws_schedule,
        ws_final,
    )


def replay_yarn_for_checkpoint(model: GPT, meta_data: dict[str, Any]) -> None:
    """Replay only the YaRN window-schedule transitions actually reached by this checkpoint."""
    cfg = meta_data.get("model_config")
    if bool(getattr(cfg, "et_disable_ws_schedule", False)) or str(getattr(cfg, "attn_pattern", "default")) == "4:1":
        return
    if is_posttrain_meta(meta_data):
        pretrain_ws = meta_data.get("pretrain_ws_schedule")
        if pretrain_ws is None:
            replay_yarn_to_final(model)
            return
        ws_schedule = tuple(int(v) for v in pretrain_ws)
        ws_final = int(meta_data.get("ws_final", 13))
        model.yarn.reset()
        model.yarn_paired_head.reset()
        transitions = list(ws_schedule) + [ws_final]
        for old_ws, new_ws in zip(transitions, transitions[1:]):
            if new_ws != old_ws:
                model.yarn.apply(old_ws, new_ws)
                model.yarn_paired_head.apply(old_ws, new_ws)
        return

    ws_schedule = tuple(int(v) for v in meta_data["ws_schedule"])
    ws_final = int(meta_data["ws_final"])
    step = int(meta_data["step"])
    num_scheduled = int(meta_data["num_scheduled"])

    target_ws_long = min(
        ws_final,
        get_final_ws(step, num_scheduled, ws_schedule, ws_final)[1],
    )
    model.yarn.reset()
    model.yarn_paired_head.reset()
    transitions = list(ws_schedule) + [ws_final]
    for old_ws, new_ws in zip(transitions, transitions[1:]):
        if new_ws > target_ws_long:
            break
        if new_ws != old_ws:
            model.yarn.apply(old_ws, new_ws)
            model.yarn_paired_head.apply(old_ws, new_ws)


def load_model(
    step: int,
    dirname: str | Path,
    *,
    device: str | torch.device = "cuda:0",
    max_context: int | None = None,
    ws: tuple[int, int] | None = None,
) -> GPT:
    """Load an ET checkpoint with bounded inference-only rotary buffers.

    ``max_context`` only controls non-persistent YaRN buffers. It does not alter
    checkpoint weights. Loading the state dict through a CPU mmap avoids keeping
    a second full copy of the model in VRAM during startup.
    """
    checkpoint_dir = _checkpoint_dir(dirname)
    model_path = checkpoint_dir / f"model_{step:06d}.pt"
    meta_path = checkpoint_dir / f"meta_{step:06d}.pt"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {target_device} was requested, but CUDA is unavailable")

    print(f"Load checkpoint {step} from {checkpoint_dir}")
    meta_data = _torch_load(meta_path, device=torch.device("cpu"))
    cfg = meta_data["model_config"]

    checkpoint_max_seq_len = int(cfg.max_seq_len)
    if max_context is None:
        model_max_seq_len = checkpoint_max_seq_len
    else:
        if max_context <= 0:
            raise ValueError("max_context must be positive")
        if max_context > checkpoint_max_seq_len:
            raise ValueError(
                f"max_context={max_context} exceeds checkpoint max_seq_len={checkpoint_max_seq_len}"
            )
        model_max_seq_len = int(max_context)

    ws = resolve_inference_ws(meta_data, ws)
    if ws[0] <= 0 or ws[1] <= 0:
        raise ValueError(f"attention windows must be positive, got {ws}")

    # Build on meta, then allocate one set of model storages on the target.
    with torch.device("meta"):
        model: GPT = GPT(
            vocab_size=cfg.vocab_size,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            model_dim=cfg.hidden_size,
            use_paired_head=bool(getattr(cfg, "use_paired_head", False)),
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            seq_len=cfg.seq_len,
            max_seq_len=model_max_seq_len,
            block_size=cfg.block_size,
            world_size=1,
            device="meta",
            ws=ws,
        )
    model.to_empty(device=target_device)
    model.device = str(target_device)
    model.yarn.device = str(target_device)
    model.yarn_paired_head.device = str(target_device)

    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.Linear)):
            module.weight.data = module.weight.data.bfloat16()
    model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
    model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()

    model_data = _torch_load(model_path, device=torch.device("cpu"), mmap=True)
    if any(k.startswith("_orig_mod.") for k in model_data):
        model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    if "scalars" in model_data and model_data["scalars"].numel() > model.scalars.numel():
        model_data["scalars"] = model_data["scalars"][: model.scalars.numel()]
    model.load_state_dict(model_data, strict=True)
    del model_data
    gc.collect()

    replay_yarn_for_checkpoint(model, meta_data)
    model.split_embed = resolve_split_embed(meta_data)
    model.ws = ws
    model.eval()
    return model
