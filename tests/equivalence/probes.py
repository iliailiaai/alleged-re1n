"""Deterministic subprocess probes for A/B equivalence across all ML stages.

Each probe imports modules through ``_import_first`` so the exact same probe
runs identically against both the untouched flat-root archive and the
refactored flat-layout package structure (``model/``, ``training/``, ``sft/``,
``alignment/``, ``inference/``, ``data/``, ``tokenizer/``).
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F


def _import_first(*module_names: str):
    last_err: Exception | None = None
    for name in module_names:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name == name or name.startswith(f"{exc.name}."):
                last_err = exc
                continue
            raise

    raise ModuleNotFoundError(
        f"None of {module_names} could be imported"
    ) from last_err


def _tiny_moe_et_config(
    *,
    num_layers: int = 11,
    width: int = 128,
    num_heads: int = 1,
    et_expansion: int = 2,
    routing_mode: str = "topk",
) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=width,
        num_layers=num_layers,
        num_experts=2 * et_expansion + 1,
        num_experts_per_tok=1,
        moe_intermediate_size=2 * width,
        use_shared_expert=True,
        first_layer_dense=True,
        et_granularity=2,
        et_expansion=et_expansion,
        et_selection_policy=routing_mode,
        et_router_activation="sigmoid",
        et_cutoff_ema_alpha=0.99,
        et_capacity_factor=0.5,
        et_disable_diag_metrics=False,
        et_disable_mtp=True,
        et_disable_keyoffset=True,
        et_sync_cutoff_state=True,
        macro_blocks=num_layers // 11,
        macro_block_size=11,
        num_heads=num_heads,
        router_aux_loss_coef=0.001,
        use_aux_loss=False,
    )


def _cast_model_like_trainer(model: torch.nn.Module, device: str) -> torch.nn.Module:
    model = model.to(device)
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.weight.data = module.weight.data.bfloat16()

    model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
    model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()
    return model


def _build_tiny_gpt(
    *,
    device: str = "cpu",
    routing_mode: str = "topk",
    macro_blocks: int = 1,
    vocab_size: int = 128,
    seq_len: int = 32,
    max_seq_len: int = 128,
    seed: int = 12345,
):
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    gpt_mod = _import_first("model.gpt", "gpt_moe_et")
    num_layers = 11 * macro_blocks
    cfg = _tiny_moe_et_config(
        num_layers=num_layers,
        width=128,
        num_heads=1,
        et_expansion=2,
        routing_mode=routing_mode,
    )

    model = gpt_mod.GPT(
        vocab_size=vocab_size,
        num_layers=num_layers,
        num_heads=1,
        num_experts=cfg.num_experts,
        num_experts_per_tok=1,
        head_dim=128,
        model_dim=128,
        seq_len=seq_len,
        max_seq_len=max_seq_len,
        use_paired_head=False,
        block_size=128,
        world_size=1,
        device=device,
        config=cfg,
        ws=(1, 3),
    )

    return _cast_model_like_trainer(model, device), cfg


def _load_cpu_optimizer_kernels(repo_root: Path) -> SimpleNamespace:
    try:
        opt_mod = importlib.import_module("training.optimizers")
        if hasattr(opt_mod, "cpu_kernel_references"):
            return opt_mod.cpu_kernel_references()
    except ModuleNotFoundError:
        pass

    candidate_sources = [
        repo_root / "training" / "kernels.py",
        repo_root / "pretrain" / "train.py",
        repo_root / "train_gpt_moe_et.py",
    ]
    source = next(p for p in candidate_sources if p.is_file())
    tree = ast.parse(source.read_text(encoding="utf-8"))

    target_funcs = {
        "polar_express",
        "apply_normuon_variance_reduction",
        "normuon_matrix_norm",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "polar_express_coeffs"
            for t in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in target_funcs:
            node.decorator_list = []
            nodes.append(node)

    def xxt(x: torch.Tensor, out: torch.Tensor) -> None:
        torch.matmul(x, x.mT, out=out)

    def ba(a: torch.Tensor, alpha: float, beta: float, out: torch.Tensor) -> None:
        torch.baddbmm(a, a, a, beta=beta, alpha=alpha, out=out)

    scope: dict[str, Any] = {
        "torch": torch,
        "Tensor": torch.Tensor,
        "XXT": xxt,
        "ba_plus_cAA": ba,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)  # noqa: S102

    def cautious_update(
        p: torch.Tensor,
        mantissa: torch.Tensor,
        grad: torch.Tensor,
        wd: float | torch.Tensor,
        lr: float | torch.Tensor,
    ) -> None:
        raw = ((p.to(torch.int64) << 16) | mantissa.to(torch.int64)).to(torch.int32)
        precise = raw.view(torch.float32)
        mask = grad.float() * precise >= 0
        precise.copy_(precise - precise * mask * wd * lr - grad.float() * lr)
        bits = raw.to(torch.int64) & 0xFFFFFFFF
        p.copy_((bits >> 16).to(torch.uint16))
        mantissa.copy_((bits & 0xFFFF).to(torch.uint16))

    return SimpleNamespace(
        polar_express=scope["polar_express"],
        variance_reduction=scope["apply_normuon_variance_reduction"],
        cautious_update=cautious_update,
    )


def _load_cuda_optimizer_kernels(repo_root: Path) -> SimpleNamespace:
    try:
        opt_mod = importlib.import_module("training.optimizers")
        if hasattr(opt_mod, "polar_express"):
            return SimpleNamespace(
                polar_express=opt_mod.polar_express,
                variance_reduction=opt_mod.apply_normuon_variance_reduction,
                cautious_update=opt_mod.cautious_wd_and_update_inplace,
            )
    except ModuleNotFoundError:
        pass

    import triton
    import triton.language as tl

    candidate_sources = [
        repo_root / "training" / "kernels.py",
        repo_root / "pretrain" / "train.py",
        repo_root / "train_gpt_moe_et.py",
    ]
    source = next(p for p in candidate_sources if p.is_file())
    tree = ast.parse(source.read_text(encoding="utf-8"))

    target_funcs = {
        "_get_autotune_configs",
        "_pid_to_block",
        "XXT_kernel",
        "XXT",
        "ba_plus_cAA_kernel",
        "ba_plus_cAA",
        "polar_express",
        "cautious_wd_and_update_inplace",
        "apply_normuon_variance_reduction",
        "normuon_matrix_norm",
        "normuon_matrix_norm_fake",
    }
    nodes = []
    for node in tree.body:
        is_coeffs = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "polar_express_coeffs"
            for t in node.targets
        )
        is_target_fn = isinstance(node, ast.FunctionDef) and node.name in target_funcs
        if is_coeffs or is_target_fn:
            nodes.append(node)

    scope: dict[str, Any] = {
        "torch": torch,
        "Tensor": torch.Tensor,
        "triton": triton,
        "tl": tl,
        "compile_dynamic": False,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)  # noqa: S102

    return SimpleNamespace(
        polar_express=scope["polar_express"],
        variance_reduction=scope["apply_normuon_variance_reduction"],
        cautious_update=scope["cautious_wd_and_update_inplace"],
    )


def _build_optimizers(
    model: torch.nn.Module,
    repo_root: Path,
    *,
    device: str,
):
    opt_mod = _import_first("training.optimizers", "et_optimizers")

    adam_betas_map = {
        "lm_head": [0.5, 0.95],
        "smear_gate": [0.9, 0.99],
        "attn_gate_bank": [0.9, 0.99],
        "ve_gate_bank": [0.9, 0.99],
        "skip_gate": [0.9, 0.99],
        "x0_lambdas": [0.65, 0.95],
        "scalars": [0.9, 0.99],
        "embed": [0.5, 0.95],
        "value_embed": [0.75, 0.95],
    }
    adam_labels = list(adam_betas_map.keys())
    adam_betas = list(adam_betas_map.values())
    muon_labels = ["attn", "mlp", "moe_gate"]

    adam_params = [p for p in model.parameters() if getattr(p, "label", None) in adam_labels]
    muon_params = [p for p in model.parameters() if getattr(p, "label", None) in muon_labels]

    present_labels = {getattr(p, "label", None) for p in model.parameters()}
    expected_labels = set(adam_labels + muon_labels)
    if present_labels != expected_labels:
        raise AssertionError(
            f"Unexpected parameter labels: {present_labels ^ expected_labels}"
        )

    adam_opt = opt_mod.DistAdam(
        adam_params,
        adam_labels,
        adam_betas,
        lr=0.0045,
        eps=1e-10,
        weight_decay=0.005,
        replicated=True,
    )

    kernels = _load_cpu_optimizer_kernels(repo_root)

    muon_opt = opt_mod.NorMuon(
        muon_params,
        lr=0.023,
        momentum=0.95,
        beta2=0.95,
        weight_decay=1.2,
        custom_sizing=False,
        replicated=True,
        kernels=kernels,
    )

    for opt in (adam_opt, muon_opt):
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    return adam_opt, muon_opt


def _cpu_clone_state(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_clone_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone_state(v) for v in obj)
    return obj


def _load_sft_helpers(repo_root: Path):
    try:
        align_mod = importlib.import_module("alignment.hypo")
        sft_mod = importlib.import_module("sft.train")
        return sft_mod.get_sft_lrm, align_mod._per_seq_response_log_probs, align_mod.hypo_loss
    except ModuleNotFoundError:
        pass

    source = repo_root / "train_sft_et.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    target_funcs = {"get_sft_lrm", "_per_seq_response_log_probs", "hypo_loss"}
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in target_funcs
    ]

    scope: dict[str, Any] = {
        "math": __import__("math"),
        "torch": torch,
        "F": F,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)  # noqa: S102

    return (
        scope["get_sft_lrm"],
        scope["_per_seq_response_log_probs"],
        scope["hypo_loss"],
    )


def probe_model_forward_backward(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    device = payload.get("device", "cpu")
    routing_mode = payload.get("routing_mode", "topk")
    macro_blocks = int(payload.get("macro_blocks", 1))
    seq_len = int(payload.get("seq_len", 32))

    sched_mod = _import_first("training.schedulers", "training_schedulers")
    model, _ = _build_tiny_gpt(
        device=device,
        routing_mode=routing_mode,
        macro_blocks=macro_blocks,
        seq_len=seq_len,
    )

    gen = torch.Generator(device="cpu").manual_seed(777)
    x = torch.randint(0, 128, (seq_len,), generator=gen).to(device)
    y = torch.randint(0, 128, (seq_len,), generator=gen).to(device)
    seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    sched = sched_mod.ForwardScheduleConfig(torch.tensor([1.0], device=device), 1, 3)

    activations: dict[str, torch.Tensor] = {}
    handles = []

    def _capture(name: str):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor, torch.Tensor):
                activations[name] = tensor.detach().float().cpu().clone()

        return _hook

    for idx, block in enumerate(model.blocks):
        if block.attn is not None:
            handles.append(block.attn.register_forward_hook(_capture(f"block_{idx}.attn")))
        handles.append(block.moe.register_forward_hook(_capture(f"block_{idx}.mlp")))
        handles.append(block.register_forward_hook(_capture(f"block_{idx}.out")))

    loss, _ = model(x, y, seqlens, sched)
    loss.backward()

    for h in handles:
        h.remove()

    moe_routing: dict[str, torch.Tensor] = {}
    for idx, block in enumerate(model.blocks):
        if getattr(block.moe, "is_routed_moe", False):
            moe_routing[f"block_{idx}.trace_cum"] = block.moe.trace_cum.detach().cpu().clone()
            moe_routing[f"block_{idx}.cutoff_ema_raw"] = (
                block.moe.cutoff_ema_raw.detach().float().cpu().clone()
            )

    grads = {
        name: p.grad.detach().float().cpu().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    with torch.no_grad():
        logits = model(x, None, seqlens, sched).detach().float().cpu().clone()

    return {
        "block_activations": activations,
        "moe_routing": moe_routing,
        "final_logits": logits,
        "training_loss": float(loss.detach().float().cpu().item()),
        "gradients": grads,
    }


def probe_pretrain_steps(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    device = payload.get("device", "cpu")
    num_steps = int(payload.get("num_steps", 10))
    routing_mode = payload.get("routing_mode", "topk")

    sched_mod = _import_first("training.schedulers", "training_schedulers")
    model, _ = _build_tiny_gpt(device=device, routing_mode=routing_mode, seq_len=32)
    adam_opt, muon_opt = _build_optimizers(model, repo_root, device=device)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    seqlens = torch.tensor([0, 32], dtype=torch.int32, device=device)

    step_losses: list[float] = []
    step_grad_norms: list[float] = []
    step_lrms: list[float] = []
    step_momentums: list[float] = []

    for step in range(num_steps):
        x = torch.randint(0, 128, (32,), generator=gen).to(device)
        y = torch.randint(0, 128, (32,), generator=gen).to(device)

        ws_short, ws_long = sched_mod.get_ws(step, 100, (1, 3, 5, 6), 6)
        sched = sched_mod.ForwardScheduleConfig(
            torch.tensor([1.0], device=device), ws_short, ws_long
        )

        loss, _ = model(x, y, seqlens, sched)
        loss.backward()

        total_sq = sum(
            p.grad.detach().float().square().sum().item()
            for p in model.parameters()
            if p.grad is not None
        )
        grad_norm = float(total_sq ** 0.5)

        lrm = float(sched_mod.get_lrm(step, 100, 10, 0.5))
        momentum = float(sched_mod.get_muon_momentum(step, 10))

        for group in adam_opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in muon_opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            group["momentum"] = momentum

        adam_opt.step(muon_opt)
        model.zero_grad(set_to_none=True)
        model.step_complete(step, ema_start_steps=0, threshold_warmup_steps=5)

        step_losses.append(float(loss.detach().float().cpu().item()))
        step_grad_norms.append(grad_norm)
        step_lrms.append(lrm)
        step_momentums.append(momentum)

    cutoffs = {
        f"block_{i}.cutoff_ema_raw": b.moe.cutoff_ema_raw.detach().float().cpu().clone()
        for i, b in enumerate(model.blocks)
        if getattr(b.moe, "is_routed_moe", False)
    }

    weights = {
        name: p.detach().float().cpu().clone()
        for name, p in model.named_parameters()
    }

    return {
        "step_losses": torch.tensor(step_losses, dtype=torch.float64),
        "step_grad_norms": torch.tensor(step_grad_norms, dtype=torch.float64),
        "step_lrms": torch.tensor(step_lrms, dtype=torch.float64),
        "step_momentums": torch.tensor(step_momentums, dtype=torch.float64),
        "cutoff_states": cutoffs,
        "adam_state": _cpu_clone_state(adam_opt.state_dict()),
        "muon_state": _cpu_clone_state(muon_opt.state_dict()),
        "updated_weights": weights,
    }


def probe_checkpoint_resume(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    device = payload.get("device", "cpu")
    phase = payload["phase"]
    total_steps = int(payload.get("total_steps", 10))
    split_step = int(payload.get("split_step", 5))
    ckpt_dir = Path(payload["checkpoint_dir"])

    sched_mod = _import_first("training.schedulers", "training_schedulers")
    ckpt_mod = _import_first("training.checkpointing", "checkpoint_manager")

    model, _ = _build_tiny_gpt(device=device, routing_mode="topk", seq_len=32)
    adam_opt, muon_opt = _build_optimizers(model, repo_root, device=device)

    gen = torch.Generator(device="cpu").manual_seed(4242)
    all_batches = [
        (
            torch.randint(0, 128, (32,), generator=gen),
            torch.randint(0, 128, (32,), generator=gen),
        )
        for _ in range(total_steps)
    ]
    seqlens = torch.tensor([0, 32], dtype=torch.int32, device=device)

    start_step = 0
    end_step = total_steps

    if phase == "save":
        end_step = split_step
    elif phase == "resume":
        model_data, opt_data, _meta = ckpt_mod.load_checkpoint(
            str(ckpt_dir),
            split_step,
            torch.device(device),
            load_optimizer=True,
            rank=0,
            replicated_optimizer=True,
        )
        model.load_state_dict(model_data, strict=True)
        adam_opt.load_state_dict(opt_data["adam"])
        muon_opt.load_state_dict(opt_data["muon"])
        start_step = split_step

    losses: list[float] = []
    for step in range(start_step, end_step):
        x, y = all_batches[step]
        x = x.to(device)
        y = y.to(device)
        sched = sched_mod.ForwardScheduleConfig(torch.tensor([1.0], device=device), 1, 3)

        loss, _ = model(x, y, seqlens, sched)
        loss.backward()
        adam_opt.step(muon_opt)
        model.zero_grad(set_to_none=True)
        model.step_complete(step, ema_start_steps=0, threshold_warmup_steps=100)
        losses.append(float(loss.detach().float().cpu().item()))

    if phase == "save":
        ckpt_mod.save_checkpoint(
            str(ckpt_dir),
            split_step,
            model.state_dict(),
            {"adam": adam_opt.state_dict(), "muon": muon_opt.state_dict()},
            {"step": split_step, "optimizer_layout": "replicated"},
            rank=0,
            replicated_optimizer=True,
        )

    weights = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}
    cutoffs = {
        f"block_{i}.cutoff_ema_raw": b.moe.cutoff_ema_raw.detach().float().cpu().clone()
        for i, b in enumerate(model.blocks)
        if getattr(b.moe, "is_routed_moe", False)
    }

    return {
        "losses": torch.tensor(losses, dtype=torch.float64),
        "cutoff_states": cutoffs,
        "adam_state": _cpu_clone_state(adam_opt.state_dict()),
        "muon_state": _cpu_clone_state(muon_opt.state_dict()),
        "updated_weights": weights,
    }


def probe_historical_1b_checkpoint(
    repo_root: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    loader_mod = _import_first("inference.loader", "model.loader", "load_moe_et")
    ckpt_dir = Path(payload["checkpoint_dir"])
    step = int(payload["step"])
    device = payload.get("device", "cuda:0")
    max_new_tokens = int(payload.get("max_new_tokens", 8))

    model = loader_mod.load_model(step, ckpt_dir, device=device, max_context=512)
    prompt_ids = torch.arange(100, 116, dtype=torch.long, device=device)
    seqlens = torch.tensor([0, 16], dtype=torch.int32, device=device)

    import inspect

    gen_kwargs = {"max_new_tokens": max_new_tokens, "temperature": 0.0}
    if "use_cache" in inspect.signature(model.generate).parameters:
        gen_kwargs["use_cache"] = False
    with torch.no_grad():
        logits = model(prompt_ids, target_seq=None, seqlens=seqlens).detach().float().cpu()
        generated = model.generate(prompt_ids, **gen_kwargs).detach().cpu()

    top10 = logits[0, -1].topk(10).indices.tolist()
    cutoffs = {
        f"block_{i}.cutoff_ema_raw": b.moe.cutoff_ema_raw.detach().float().cpu().clone()
        for i, b in enumerate(model.blocks)
        if getattr(b.moe, "is_routed_moe", False)
    }
    param_count = int(sum(p.numel() for p in model.parameters()))

    return {
        "param_count": param_count,
        "logits": logits,
        "top10_next": top10,
        "generated_ids": generated,
        "cutoff_states": cutoffs,
    }


def probe_sft_pipeline(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    device = payload.get("device", "cpu")
    sft_dl_mod = _import_first("sft.dataloader", "sft_dataloader")
    sched_mod = _import_first("training.schedulers", "training_schedulers")
    get_sft_lrm, _, _ = _load_sft_helpers(repo_root)

    with tempfile.TemporaryDirectory(prefix="eq_sft_") as tmp:
        tmp_path = Path(tmp)
        shard_dir = tmp_path / "base_data" / "sft_tokenized" / "synth_ds" / "train"
        shard_dir.mkdir(parents=True)

        # Build 6 deterministic synthetic conversations with varied prompt/assistant masks
        rng = np.random.default_rng(1337)
        docs_ids, docs_mask, docs_lens, docs_cat = [], [], [], []
        for idx in range(6):
            length = 24 + idx * 7
            ids = rng.integers(1, 120, size=length, dtype=np.int32)
            mask = np.zeros(length, dtype=np.int8)
            mask[length // 2 :] = 1
            docs_ids.append(ids)
            docs_mask.append(mask)
            docs_lens.append(length)
            docs_cat.append(idx % 3)

        np.savez(
            shard_dir / "shard_00000.npz",
            ids=np.concatenate(docs_ids),
            lens=np.asarray(docs_lens, dtype=np.int32),
            mask=np.concatenate(docs_mask),
            cat=np.asarray(docs_cat, dtype=np.int8),
        )

        orig_get_base = sft_dl_mod.get_base_dir
        sft_dl_mod.get_base_dir = lambda: tmp_path
        try:
            ds = sft_dl_mod.SFTDataset(datasets=("synth_ds",), split="train")
            ds.make_epoch(seed=42, tokens_per_step=512)
            batches = [ds.materialize(b, device=device) for b in ds.batches]
        finally:
            sft_dl_mod.get_base_dir = orig_get_base

    model, _ = _build_tiny_gpt(
        device=device,
        routing_mode="threshold",
        seq_len=256,
        max_seq_len=512,
    )
    adam_opt, muon_opt = _build_optimizers(model, repo_root, device=device)
    sched = sched_mod.ForwardScheduleConfig(torch.tensor([1.0], device=device), 1, 3)

    step_losses: list[float] = []
    step_lrms: list[float] = []
    first_step_grads: dict[str, torch.Tensor] = {}

    num_steps = int(payload.get("num_steps", 3 if device == "cpu" else 1))
    for step in range(num_steps):
        batch = batches[step % len(batches)]
        loss_sum, _ = model(
            batch["inputs"],
            batch["targets"],
            batch["cum_seqlens"],
            sched,
        )
        loss_mean = loss_sum / batch["n_supervised"]
        loss_mean.backward()

        if step == 0:
            first_step_grads = {
                n: p.grad.detach().float().cpu().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }

        lrm = float(get_sft_lrm(step, total_steps=10, warmup_steps=2, peak=0.04))
        for group in adam_opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in muon_opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm

        adam_opt.step(muon_opt)
        model.zero_grad(set_to_none=True)

        step_losses.append(float(loss_mean.detach().float().cpu().item()))
        step_lrms.append(lrm)

    b0 = batches[0]
    weights = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}

    return {
        "epoch_batches": ds.batches,
        "batch0_inputs": b0["inputs"].detach().cpu(),
        "batch0_targets": b0["targets"].detach().cpu(),
        "batch0_seqlens": b0["cum_seqlens"].detach().cpu(),
        "batch0_n_supervised": int(b0["n_supervised"]),
        "step_lrms": torch.tensor(step_lrms, dtype=torch.float64),
        "step_losses": torch.tensor(step_losses, dtype=torch.float64),
        "first_step_grads": first_step_grads,
        "updated_weights": weights,
    }


def probe_alignment_hypo(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    device = payload.get("device", "cpu")
    po_dl_mod = _import_first("alignment.dataloader", "po_dataloader")
    _, per_seq_logps_fn, hypo_loss_fn = _load_sft_helpers(repo_root)

    with tempfile.TemporaryDirectory(prefix="eq_po_") as tmp:
        tmp_path = Path(tmp)
        shard_dir = tmp_path / "base_data" / "po" / "synth_po" / "train"
        shard_dir.mkdir(parents=True)

        rows = [
            {
                "chosen": [
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "2 + 2 equals 4."},
                ],
                "rejected": [
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "Maybe 5 or something."},
                ],
            },
            {
                "chosen": [
                    {"role": "user", "content": "Name one planet."},
                    {"role": "assistant", "content": "Mars is a rocky planet."},
                ],
                "rejected": [
                    {"role": "user", "content": "Name one planet."},
                    {"role": "assistant", "content": "Banana."},
                ],
            },
            {
                "chosen": [
                    {"role": "user", "content": "Say hello cleanly."},
                    {"role": "assistant", "content": "Hello! How can I help you today?"},
                ],
                "rejected": [
                    {"role": "user", "content": "Say hello cleanly."},
                    {"role": "assistant", "content": "no"},
                ],
            },
        ]
        pd.DataFrame(rows).to_parquet(shard_dir / "shard_00000.parquet")

        orig_get_base = po_dl_mod.get_base_dir
        po_dl_mod.get_base_dir = lambda: tmp_path
        try:
            ds = po_dl_mod.PODataset(split="train", dataset_dir="base_data/po/synth_po")
            ds.make_epoch(seed=99, tokens_per_step=1024)
            batches = [ds.materialize(p, device=device) for p in ds.batches]
        finally:
            po_dl_mod.get_base_dir = orig_get_base

    # Vocab must cover pretrained GPT-2 tokenizer IDs (50257 -> padded 50304);
    # clamp synthetic token IDs modulo 128 for fast tiny-model forward/backward,
    # while still comparing the exact real tokenized batch tensors before clamping!
    b0_real = batches[0]
    real_batch_snapshot = {
        "chosen_inputs": b0_real["chosen"]["inputs"].detach().cpu(),
        "chosen_targets": b0_real["chosen"]["targets"].detach().cpu(),
        "chosen_seqlens": b0_real["chosen"]["cum_seqlens"].detach().cpu(),
        "chosen_mask": b0_real["chosen"]["response_mask"].detach().cpu(),
        "rejected_inputs": b0_real["rejected"]["inputs"].detach().cpu(),
        "rejected_targets": b0_real["rejected"]["targets"].detach().cpu(),
        "rejected_seqlens": b0_real["rejected"]["cum_seqlens"].detach().cpu(),
        "rejected_mask": b0_real["rejected"]["response_mask"].detach().cpu(),
    }

    def _remap_for_tiny_vocab(side: dict[str, Any]) -> dict[str, Any]:
        inp = side["inputs"] % 128
        tgt = torch.where(side["targets"] >= 0, side["targets"] % 128, side["targets"])
        return {
            "inputs": inp,
            "targets": tgt,
            "cum_seqlens": side["cum_seqlens"],
            "response_mask": side["response_mask"],
        }

    c = _remap_for_tiny_vocab(b0_real["chosen"])
    r = _remap_for_tiny_vocab(b0_real["rejected"])

    policy, _ = _build_tiny_gpt(
        device=device,
        routing_mode="threshold",
        seq_len=256,
        max_seq_len=1024,
    )
    ref_model = copy.deepcopy(policy)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_initial = {n: p.detach().cpu().clone() for n, p in ref_model.named_parameters()}

    adam_opt, muon_opt = _build_optimizers(policy, repo_root, device=device)

    step_losses: list[float] = []
    first_step_grads: dict[str, torch.Tensor] = {}
    first_logps: dict[str, torch.Tensor] = {}
    hypo_by_beta: dict[str, torch.Tensor] = {}

    num_steps = int(payload.get("num_steps", 3 if device == "cpu" else 1))
    for step in range(num_steps):
        policy_logps_c = per_seq_logps_fn(
            policy, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"]
        )
        policy_logps_r = per_seq_logps_fn(
            policy, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"]
        )
        with torch.no_grad():
            ref_logps_c = per_seq_logps_fn(
                ref_model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"]
            )
            ref_logps_r = per_seq_logps_fn(
                ref_model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"]
            )

        if step == 0:
            first_logps = {
                "policy_c": policy_logps_c.detach().float().cpu().clone(),
                "policy_r": policy_logps_r.detach().float().cpu().clone(),
                "ref_c": ref_logps_c.detach().float().cpu().clone(),
                "ref_r": ref_logps_r.detach().float().cpu().clone(),
            }
            for beta in (0.1, 0.5, 1.0):
                bloss, d_theta, d_ref = hypo_loss_fn(
                    policy_logps_c.detach(),
                    policy_logps_r.detach(),
                    ref_logps_c,
                    ref_logps_r,
                    beta,
                )
                hypo_by_beta[f"beta_{beta}_loss"] = bloss.float().cpu()
                hypo_by_beta[f"beta_{beta}_d_theta"] = d_theta.float().cpu()
                hypo_by_beta[f"beta_{beta}_d_ref"] = d_ref.float().cpu()

        loss_vec, _, _ = hypo_loss_fn(
            policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, 0.5
        )
        loss = loss_vec.mean()
        loss.backward()

        if step == 0:
            first_step_grads = {
                n: p.grad.detach().float().cpu().clone()
                for n, p in policy.named_parameters()
                if p.grad is not None
            }

        adam_opt.step(muon_opt)
        policy.zero_grad(set_to_none=True)
        step_losses.append(float(loss.detach().float().cpu().item()))

    ref_had_grad = any(p.grad is not None for p in ref_model.parameters())
    ref_drift = max(
        float((ref_initial[n].float() - p.detach().cpu().float()).abs().max().item())
        for n, p in ref_model.named_parameters()
    )
    policy_weights = {
        n: p.detach().float().cpu().clone() for n, p in policy.named_parameters()
    }

    return {
        "real_po_batch": real_batch_snapshot,
        "first_step_logps": first_logps,
        "hypo_losses_by_beta": hypo_by_beta,
        "step_losses": torch.tensor(step_losses, dtype=torch.float64),
        "first_step_policy_grads": first_step_grads,
        "updated_policy_weights": policy_weights,
        "ref_weights_max_drift": ref_drift,
        "ref_had_any_grad": ref_had_grad,
    }


def probe_inference_engine(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    device = payload.get("device", "cpu")
    engine_mod = _import_first("inference.engine", "engine")

    model, _ = _build_tiny_gpt(device=device, routing_mode="threshold", seq_len=32, max_seq_len=128)
    model.eval()

    class _SynthEncoding:

        def decode_bytes(self, token_ids: list[int]) -> bytes:
            return "".join(chr(65 + (int(t) % 26)) for t in token_ids).encode("utf-8")

    class _SynthTokenizer:

        enc = _SynthEncoding()
        _special: ClassVar[dict[str, int]] = {
            "<|assistant_end|>": 120,
            "<|user_start|>": 121,
            "<|system_start|>": 122,
            "<|endoftext|>": 123,
        }

        def get_vocab_size(self) -> int:
            return 124

        def encode_special(self, token: str) -> int:
            return self._special[token]

        def encode(self, text: str) -> list[int]:
            return [(ord(ch) % 100) + 1 for ch in text[:20]]

        def decode(self, token_ids: list[int]) -> str:
            return self.enc.decode_bytes(token_ids).decode("utf-8")

    tok = _SynthTokenizer()
    defaults = engine_mod.GenerationDefaults(
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        max_tokens=10,
        repetition_penalty=1.1,
        assistant_end_bias=2.0,
    )
    sc_kwargs = dict(
        model_name="synth-et",
        context_length=128,
        system_prompt="You are helpful.",
    )
    if hasattr(engine_mod.ServerConfig, "use_kv_cache"):
        sc_kwargs["use_kv_cache"] = False
    server_cfg = engine_mod.ServerConfig(**sc_kwargs)
    eng = engine_mod.Engine(model, tok, config=server_cfg, defaults=defaults, device=device)

    messages = [engine_mod.ChatMessage(role="user", content="Hello world!")]
    rendered_text, rendered_ids = eng.render_prompt(messages)

    padded_ids = eng._left_pad_to_multiple(
        torch.tensor([1, 2, 3, 4, 5], dtype=torch.long, device=device), 16, 0
    )
    test_logits = torch.linspace(-2.0, 2.0, 128, device=device)
    filtered = eng._filter_logits(test_logits.clone(), top_k=10, top_p=0.9).float().cpu()

    req_greedy = engine_mod.ChatCompletionRequest(
        model="synth-et",
        messages=messages,
        max_tokens=10,
        temperature=0.0,
    )
    params_greedy = eng.resolve_params(req_greedy)
    greedy_events = [
        (ev.text, ev.completion_tokens, ev.finish_reason)
        for ev in eng.stream_generate(rendered_ids, params_greedy)
    ]

    torch.manual_seed(77)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(77)
    req_sample = engine_mod.ChatCompletionRequest(
        model="synth-et",
        messages=messages,
        max_tokens=8,
        temperature=0.8,
        top_k=12,
        top_p=0.9,
        seed=77,
    )
    params_sample = eng.resolve_params(req_sample)
    sample_events = [
        (ev.text, ev.completion_tokens, ev.finish_reason)
        for ev in eng.stream_generate(rendered_ids, params_sample)
    ]

    prompt_t = torch.arange(1, 17, dtype=torch.long, device=device)
    with torch.no_grad():
        gen_kw = dict(max_new_tokens=8, temperature=0.0)
        if "use_cache" in model.generate.__code__.co_varnames:
            gen_kw["use_cache"] = False
        legacy_gen = model.generate(prompt_t, **gen_kw).cpu()

    return {
        "rendered_text": rendered_text,
        "rendered_ids": rendered_ids,
        "padded_ids": padded_ids.cpu(),
        "filtered_logits": filtered,
        "greedy_events": greedy_events,
        "sample_events": sample_events,
        "legacy_generate_ids": legacy_gen,
    }


def probe_tokenizer_data_schedulers(
    repo_root: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    tok_mod = _import_first("tokenizer.tokenizer", "tokenizer")
    chat_mod = _import_first("tokenizer.chat_template", "chat_template")
    sched_mod = _import_first("training.schedulers", "training_schedulers")
    dl_mod = _import_first("data.dataloader", "dataloader")
    gdl_mod = _import_first("data.global_dataloader", "global_dataloader")
    rope_mod = _import_first("model.rope", "gpt_moe_h")

    tok_gpt2 = tok_mod.get_tokenizer("pretrained")
    sample_text = "Hello world! 2 + 2 = 4. Special math: α² + β² = γ²."
    gpt2_ids = tok_gpt2.encode(sample_text)
    gpt2_decoded = tok_gpt2.decode(gpt2_ids)

    conv = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Explain gravity."},
            {"role": "assistant", "content": "Gravity attracts mass."},
        ]
    }
    conv_ids, conv_mask = tok_gpt2.render_conversation(conv)
    chat_str = chat_mod.render_chat(conv["messages"])

    # Schedulers across full 195k training horizon
    sample_steps = [0, 1, 250, 500, 1000, 4000, 49000, 98000, 147000, 194999]
    sched_ws = [sched_mod.get_ws(s, 195000, (1, 3, 5, 6), 6) for s in sample_steps]
    sched_lrm = [sched_mod.get_lrm(s, 195000, 500, 0.997) for s in sample_steps]
    sched_mom = [sched_mod.get_muon_momentum(s, 300) for s in sample_steps]
    sched_final_ws = sched_mod.get_final_ws(195000, 195000, (1, 3, 5, 6), 6)

    # YaRN transitions
    yarn = rope_mod.Yarn(128, 4096, 128, "cpu")
    for prev_w, next_w in [(3, 7), (7, 11), (11, 13), (13, 20)]:
        yarn.apply(prev_w, next_w)

    # Pretrain dataloader (both row_groups and global_microbatches) on synthetic parquet
    class _FakeTok:

        def get_bos_token_id(self):
            return 0

        def encode(self, docs, prepend, num_threads):
            return [[prepend] + [int(x) for x in doc.split()] for doc in docs]

    with tempfile.TemporaryDirectory(prefix="eq_dl_") as tmp:
        tmp_path = Path(tmp)
        sources = []
        for idx, (name, rows, rg_size) in enumerate([("small", 4, 2), ("other", 6, 3)]):
            fpath = tmp_path / f"{name}.parquet"
            docs = [
                " ".join(str(100 * idx + 10 * i + j + 1) for j in range(i % 4 + 3))
                for i in range(rows)
            ]
            pq.write_table(pa.table({"text": docs}), fpath, row_group_size=rg_size)
            sources.append(
                SimpleNamespace(
                    name=name,
                    ratio=idx + 1,
                    text_column="text",
                    parquet_paths=(str(fpath),),
                )
            )

        orig_env = {k: os.environ.get(k) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TRAIN_CORPUS_MIX_WEIGHTS")}
        orig_funcs = {}
        for mod in (dl_mod, gdl_mod):
            orig_funcs[mod] = (
                getattr(mod, "get_corpus_specs", None),
                getattr(mod, "get_weighted_corpus_sources", None),
                getattr(mod, "get_tokenizer", None),
            )
            if hasattr(mod, "get_corpus_specs"):
                mod.get_corpus_specs = lambda: sources
            if hasattr(mod, "get_weighted_corpus_sources"):
                mod.get_weighted_corpus_sources = lambda *a, **kw: sources
            if hasattr(mod, "get_tokenizer"):
                mod.get_tokenizer = lambda *a: _FakeTok()

        try:
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            os.environ["TRAIN_CORPUS_MIX_WEIGHTS"] = "small=1,other=2"

            gen_rg = dl_mod.tokenizing_distributed_data_loader_with_state(
                2, 4, "train", "fake", tokenizer_batch_size=2, device="cpu", distributed_layout="row_groups"
            )
            gen_gm = dl_mod.tokenizing_distributed_data_loader_with_state(
                2, 4, "train", "fake", tokenizer_batch_size=2, device="cpu", distributed_layout="global_microbatches"
            )
            rg_batches = [(b[0].clone(), b[1].clone()) for b in [next(gen_rg) for _ in range(6)]]
            gm_batches = [(b[0].clone(), b[1].clone()) for b in [next(gen_gm) for _ in range(6)]]
        finally:
            for mod, (f1, f2, f3) in orig_funcs.items():
                if f1 is not None:
                    mod.get_corpus_specs = f1
                if f2 is not None:
                    mod.get_weighted_corpus_sources = f2
                if f3 is not None:
                    mod.get_tokenizer = f3
            for k, v in orig_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    return {
        "gpt2_ids": gpt2_ids,
        "gpt2_decoded": gpt2_decoded,
        "conv_ids": conv_ids,
        "conv_mask": conv_mask,
        "chat_str": chat_str,
        "sched_ws": sched_ws,
        "sched_lrm": torch.tensor(sched_lrm, dtype=torch.float64),
        "sched_mom": torch.tensor(sched_mom, dtype=torch.float64),
        "sched_final_ws": sched_final_ws,
        "yarn_factor1": yarn.factor1.detach().float().cpu(),
        "yarn_factor2": yarn.factor2.detach().float().cpu(),
        "yarn_attn_scale": float(yarn.attn_scale),
        "dl_row_groups_x": torch.stack([b[0] for b in rg_batches]),
        "dl_row_groups_y": torch.stack([b[1] for b in rg_batches]),
        "dl_global_x": torch.stack([b[0] for b in gm_batches]),
        "dl_global_y": torch.stack([b[1] for b in gm_batches]),
    }




def probe_cuda_triton_kernels(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    import triton
    import triton.language as tl

    candidate_sources = [
        repo_root / "training" / "kernels.py",
        repo_root / "training" / "optimizers.py",
        repo_root / "train_gpt_moe_et.py",
    ]
    source = next(p for p in candidate_sources if p.is_file())
    tree = ast.parse(source.read_text(encoding="utf-8"))

    target_funcs = {
        "_pid_to_block",
        "XXT_kernel",
        "XXT",
        "ba_plus_cAA_kernel",
        "ba_plus_cAA",
        "polar_express",
        "cautious_wd_and_update_inplace",
        "apply_normuon_variance_reduction",
        "normuon_matrix_norm",
        "normuon_matrix_norm_fake",
    }
    nodes = []
    for node in tree.body:
        is_coeffs = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "polar_express_coeffs"
            for t in node.targets
        )
        is_target_fn = isinstance(node, ast.FunctionDef) and node.name in target_funcs
        if is_coeffs or is_target_fn:
            if isinstance(node, ast.FunctionDef) and node.name in {
                "polar_express",
                "cautious_wd_and_update_inplace",
                "apply_normuon_variance_reduction",
            }:
                node.decorator_list = []
            nodes.append(node)

    def _single_autotune_config():
        return [
            triton.Config(
                {
                    "BLOCK_SIZE_M": 64,
                    "BLOCK_SIZE_N": 64,
                    "BLOCK_SIZE_K": 64,
                    "GROUP_SIZE_M": 8,
                    "LOWER_UPPER": 1,
                },
                num_stages=3,
                num_warps=4,
            )
        ]

    import types

    mod_name = "_eq_triton_kernels_tmp"
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(source)
    sys.modules[mod_name] = mod
    scope = mod.__dict__
    scope.update(
        {
            "torch": torch,
            "Tensor": torch.Tensor,
            "triton": triton,
            "tl": tl,
            "compile_dynamic": False,
            "_get_autotune_configs": _single_autotune_config,
        }
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)  # noqa: S102

    device = torch.device("cuda:0")
    torch.manual_seed(4242)
    torch.cuda.manual_seed_all(4242)

    x = torch.randn((4, 128, 128), device=device, dtype=torch.float32)
    xxt_out = torch.empty((4, 128, 128), device=device, dtype=torch.bfloat16)
    scope["XXT"](x.bfloat16(), xxt_out)

    ba_out = torch.empty_like(xxt_out)
    scope["ba_plus_cAA"](xxt_out, alpha=0.5, beta=1.5, out=ba_out)

    pe_out = scope["polar_express"](x, split_baddbmm=False)
    second = torch.zeros((4, 128, 1), device=device, dtype=torch.float32)
    var_out = scope["apply_normuon_variance_reduction"](pe_out.clone(), second, 0.95, -1)

    return {
        "xxt_out": xxt_out.float().cpu(),
        "ba_out": ba_out.float().cpu(),
        "polar_express_out": pe_out.float().cpu(),
        "variance_out": var_out.float().cpu(),
        "second_momentum": second.float().cpu(),
    }


PROBES = {
    "model_forward_backward": probe_model_forward_backward,
    "pretrain_steps": probe_pretrain_steps,
    "checkpoint_resume": probe_checkpoint_resume,
    "historical_1b_checkpoint": probe_historical_1b_checkpoint,
    "sft_pipeline": probe_sft_pipeline,
    "alignment_hypo": probe_alignment_hypo,
    "inference_engine": probe_inference_engine,
    "tokenizer_data_schedulers": probe_tokenizer_data_schedulers,
    "cuda_triton_kernels": probe_cuda_triton_kernels,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--probe", required=True, choices=sorted(PROBES))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    torch.use_deterministic_algorithms(True, warn_only=True)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = PROBES[args.probe](repo_root, payload)
    torch.save(result, args.output)


if __name__ == "__main__":
    main()
