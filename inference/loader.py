from __future__ import annotations

import gc
from pathlib import Path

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

    if ws is None:
        ws = get_final_ws(
            meta_data["step"],
            meta_data["num_scheduled"],
            meta_data["ws_schedule"],
            meta_data["ws_final"],
        )
    ws = (int(ws[0]), int(ws[1]))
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
    model.load_state_dict(model_data, strict=True)
    del model_data
    gc.collect()

    replay_yarn_to_final(model)
    model.ws = ws
    model.eval()
    return model
