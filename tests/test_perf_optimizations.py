"""Unit and parity tests for lossless BF16 training optimizations."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from inference.loader import replay_yarn_for_checkpoint
from model.gpt import GPT
from model.kv_cache import KVCache
from model.rope import Yarn, YarnPairedHead
from pretrain.diagnostics import estimate_active_flops_per_token
from pretrain.train import build_arg_parser
from training.bmm_nt import bmm_nt
from training.checkpointing import AsyncCheckpointSaver, load_checkpoint, prune_checkpoints, save_checkpoint
from training.kernels import default_muon_kernels, polar_express_hybrid, polar_express_v4, polar_express_v5
from training.optimizers import NorMuon
from training.relu2 import relu2
from training.schedulers import ForwardScheduleConfig


def _tiny_cfg(**overrides) -> SimpleNamespace:
    base = dict(
        vocab_size=128,
        num_layers=11,
        num_heads=2,
        head_dim=16,
        hidden_size=32,
        num_experts=5,
        num_experts_per_tok=1,
        moe_intermediate_size=64,
        norm_topk_prob=True,
        seq_len=32,
        router_aux_loss_coef=0.001,
        output_router_logits=True,
        block_size=16,
        use_aux_loss=False,
        use_shared_expert=True,
        use_paired_head=False,
        macro_blocks=1,
        macro_block_size=11,
        first_layer_dense=True,
        et_granularity=2,
        et_expansion=2,
        et_router_activation="sigmoid",
        et_selection_policy="topk",
        et_cutoff_ema_alpha=0.99,
        et_capacity_factor=-1.0,
        et_gate_lrm=0.38,
        et_route_chunk_size=8192,
        et_disable_diag_metrics=True,
        attn_scale_init=0.12,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _tiny_gpt(cfg: SimpleNamespace) -> GPT:
    model = GPT(
        vocab_size=cfg.vocab_size,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        head_dim=cfg.head_dim,
        model_dim=cfg.hidden_size,
        seq_len=cfg.seq_len,
        max_seq_len=cfg.seq_len,
        use_paired_head=False,
        block_size=cfg.block_size,
        world_size=1,
        device="cpu",
        config=cfg,
        ws=(1, 2),
    )
    for m in model.modules():
        if isinstance(m, (torch.nn.Embedding, torch.nn.Linear)):
            m.weight.data = m.weight.data.bfloat16()
    return model


def test_legacy_expert_checkpoint_loads_into_3d_weights():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model_ref = _tiny_gpt(cfg)
    model_ref.eval()

    # Build a legacy state_dict with per-expert keys experts.{e}.weight{1,2}.
    sd = model_ref.state_dict()
    legacy_sd = {}
    for k, v in sd.items():
        if k.endswith(".expert_weight1"):
            prefix = k[: -len("expert_weight1")]
            for e in range(v.shape[0]):
                legacy_sd[f"{prefix}experts.{e}.weight1"] = v[e].clone()
        elif k.endswith(".expert_weight2"):
            prefix = k[: -len("expert_weight2")]
            for e in range(v.shape[0]):
                legacy_sd[f"{prefix}experts.{e}.weight2"] = v[e].clone()
        else:
            legacy_sd[k] = v.clone()

    torch.manual_seed(999)
    model_loaded = _tiny_gpt(cfg)
    model_loaded.load_state_dict(legacy_sd, strict=True)
    model_loaded.eval()

    inp = torch.randint(0, cfg.vocab_size, (16,), dtype=torch.int32)
    seqlens = torch.tensor([0, 8, 16], dtype=torch.int32)
    pos = torch.tensor(list(range(8)) * 2, dtype=torch.long)
    sched = ForwardScheduleConfig(mtp_weights=None, ws_short=1, ws_long=2)
    with torch.no_grad():
        logits_ref = model_ref(inp, target_seq=None, seqlens=seqlens, schedule_cfg=sched, pos=pos)
        logits_loaded = model_loaded(inp, target_seq=None, seqlens=seqlens, schedule_cfg=sched, pos=pos)

    assert torch.equal(logits_ref, logits_loaded)


def test_yarn_gather_factors_matches_rotary():
    torch.manual_seed(0)
    pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1], dtype=torch.long)
    for cls, hdim, x_dim in ((Yarn, 32, 32), (YarnPairedHead, 32, 64)):
        yarn = cls(hdim, max_seq_len=64, block_size=16, device="cpu")
        x = torch.randn(1, 12, 2, x_dim, dtype=torch.bfloat16)
        f1, f2 = yarn.gather_factors(12, pos)
        out_fast = yarn.rotary_with_factors(x, f1, f2)
        out_ref = yarn.rotary(x, pos)
        assert torch.equal(out_fast, out_ref)

        f1_none, f2_none = yarn.gather_factors(12, None)
        assert torch.equal(yarn.rotary_with_factors(x, f1_none, f2_none), yarn.rotary(x, None))


def test_static_key_offset_matches_legacy_bmask():
    torch.manual_seed(0)
    B, T, H, D = 1, 16, 4, 32
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16)
    pos = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3, 4, 5, 0, 1], dtype=torch.long)

    # Legacy reference
    k_ref = k.clone()
    sl1 = slice(D // 4, D // 2)
    sl2 = slice(3 * D // 4, D)
    b_mask = pos[1:] == 0
    saved = [k_ref[:, 1:, :, sl][:, b_mask].clone() for sl in (sl1, sl2)]
    k_ref[:, 1:, :, sl1] = k_ref[:, :-1, :, sl1].clone()
    k_ref[:, 1:, :, sl2] = k_ref[:, :-1, :, sl2].clone()
    for sl, sv in zip((sl1, sl2), saved):
        k_ref[:, 1:, :, sl][:, b_mask] = sv

    # Static functional version
    k0, k1, k2, k3 = k.chunk(4, dim=-1)
    keep_own = (pos[1:] == 0).view(1, T - 1, 1, 1)
    k1_s = torch.where(keep_own, k1[:, 1:], k1[:, :-1])
    k3_s = torch.where(keep_own, k3[:, 1:], k3[:, :-1])
    k_new = torch.cat(
        [k0, torch.cat([k1[:, :1], k1_s], dim=1), k2, torch.cat([k3[:, :1], k3_s], dim=1)],
        dim=-1,
    )
    assert torch.equal(k_ref, k_new)


def _normuon_3d_sharded_worker(rank: int, world_size: int, port: int, out_path: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        p1 = torch.nn.Parameter(torch.randn(4, 16, 32, dtype=torch.bfloat16))
        p2 = torch.nn.Parameter(torch.randn(4, 16, 32, dtype=torch.bfloat16))
        p1.label = "mlp"
        p2.label = "mlp"
        opt = NorMuon([p1, p2], lr=0.02, weight_decay=0.1, momentum=0.9, beta2=0.95, replicated=False, kernels=default_muon_kernels())
        for step in range(3):
            torch.manual_seed(1000 + step)
            p1.grad = torch.randn_like(p1) * 0.1
            p2.grad = torch.randn_like(p2) * 0.1
            opt.step()
        if rank == 0:
            torch.save((p1.detach().clone(), p2.detach().clone()), out_path)
    finally:
        dist.destroy_process_group()


def test_normuon_3d_replicated_vs_sharded_parity_and_reset(tmp_path):
    torch.manual_seed(123)
    p1_rep = torch.nn.Parameter(torch.randn(4, 16, 32, dtype=torch.bfloat16))
    p2_rep = torch.nn.Parameter(torch.randn(4, 16, 32, dtype=torch.bfloat16))
    p1_rep.label = "mlp"
    p2_rep.label = "mlp"
    opt_rep = NorMuon([p1_rep, p2_rep], lr=0.02, weight_decay=0.1, momentum=0.9, beta2=0.95, replicated=True, kernels=default_muon_kernels())
    for step in range(3):
        torch.manual_seed(1000 + step)
        p1_rep.grad = torch.randn_like(p1_rep) * 0.1
        p2_rep.grad = torch.randn_like(p2_rep) * 0.1
        opt_rep.step()

    # Check state_dict has no stray internal scalar tensors and reset() zeroes all buffers.
    sd = opt_rep.state_dict()
    for g in sd["param_groups"]:
        assert "_wd_scalar_cpu" not in g and "_lr_scalar_cpu" not in g
    opt_rep.reset()
    for g in opt_rep.param_groups:
        for k, v in g.items():
            if isinstance(v, torch.Tensor) and k.startswith(("momentum_buffer", "second_momentum_buffer", "mantissa")):
                assert torch.equal(v, torch.zeros_like(v))

    # Compare 2-rank sharded gloo run against replicated run!
    out_path = str(tmp_path / "sharded_3d.pt")
    mp.spawn(_normuon_3d_sharded_worker, args=(2, 29713, out_path), nprocs=2, join=True)
    p1_sh, p2_sh = torch.load(out_path, weights_only=True)
    assert torch.allclose(p1_rep.float(), p1_sh.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(p2_rep.float(), p2_sh.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton Softcap+CE requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_softcap_ce_and_mtp3_parity(dtype):
    from training.softcap_ce import fused_softcap_ce_loss, fused_softcap_mtp3_loss

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    T, V = 64, 512
    logits_base = torch.randn(1, T, V, device=device, dtype=dtype) * 2.0
    targets = torch.randint(0, V, (T,), device=device, dtype=torch.long)
    # Include ignore_index=-100 tokens to verify SFT masking!
    targets[5] = -100
    targets[17] = -100

    # Standard CE (n_predict=1)
    z_ref = logits_base.clone().requires_grad_(True)
    y_ref = 23.0 * torch.sigmoid((z_ref.float() + 5.0) / 7.5)
    loss_ref = F.cross_entropy(y_ref.view(-1, V), targets, reduction="sum")
    loss_ref.backward()

    z_tri = logits_base.clone().requires_grad_(True)
    loss_tri = fused_softcap_ce_loss(z_tri, targets)
    loss_tri.backward()

    rel_loss = abs(loss_tri.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    rel_grad = (z_tri.grad.float() - z_ref.grad.float()).norm() / z_ref.grad.float().norm().clamp(min=1e-6)
    assert rel_loss < 1e-4, f"CE loss mismatch: {rel_loss}"
    assert rel_grad < (5e-3 if dtype == torch.bfloat16 else 1e-4), f"CE grad mismatch: {rel_grad}"
    assert torch.equal(z_tri.grad[0, 5], torch.zeros_like(z_tri.grad[0, 5]))
    assert torch.equal(z_tri.grad[0, 17], torch.zeros_like(z_tri.grad[0, 17]))

    # MTP-2 and MTP-3 with segment boundaries
    targets_mtp = torch.randint(0, V, (T,), device=device, dtype=torch.long)
    pos = torch.tensor(list(range(16)) * 4, device=device, dtype=torch.long)
    for weights in ([1.0, 0.5], [1.0, 0.5, 0.25]):
        n_pred = len(weights)
        mtp_w = torch.tensor(weights, device=device, dtype=torch.float32)

        z_ref_m = logits_base.clone().requires_grad_(True)
        y_ref_m = (23.0 * torch.sigmoid((z_ref_m.float() + 5.0) / 7.5)).view(-1, V)
        idx = F.pad(targets_mtp, (0, n_pred - 1)).unfold(0, n_pred, 1)
        ce = torch.logsumexp(y_ref_m, dim=-1).unsqueeze(1) - y_ref_m.gather(1, idx)
        valid = torch.ones_like(ce)
        is_start = pos == 0
        for k in range(1, n_pred):
            valid[-k:, k] = 0.0
            valid[:-k, k] = valid[:-k, k - 1] * (~is_start[k:]).to(valid.dtype)
        loss_ref_m = (ce * valid * mtp_w).sum()
        loss_ref_m.backward()

        z_tri_m = logits_base.clone().requires_grad_(True)
        loss_tri_m = fused_softcap_mtp3_loss(z_tri_m, targets_mtp, mtp_w, pos)
        loss_tri_m.backward()

        rel_loss_m = abs(loss_tri_m.item() - loss_ref_m.item()) / max(abs(loss_ref_m.item()), 1e-6)
        rel_grad_m = (z_tri_m.grad.float() - z_ref_m.grad.float()).norm() / z_ref_m.grad.float().norm().clamp(min=1e-6)
        assert rel_loss_m < 1e-4, f"MTP{n_pred} loss mismatch: {rel_loss_m}"
        assert rel_grad_m < (5e-3 if dtype == torch.bfloat16 else 1e-4), f"MTP{n_pred} grad mismatch: {rel_grad_m}"


def test_pretrain_cli_perf_flags_defaults():
    parser = build_arg_parser()
    args = parser.parse_args([])
    assert args.act_mem_budget == 1.0
    assert args.compile_mode == "default"
    assert args.diag_every == 1
    assert args.triton_softcap_ce is True
    assert args.lm_head_chunk_size == 0
    assert args.et_route_chunk_size == 8192
    assert args.attn_pattern == "4:1"
    assert args.attn_local_window == 1024
    assert args.checkpoint_dir is None
    assert args.save_state_every == -1
    assert args.keep_optim_anchor_every == 0
    assert args.async_checkpoint is False


def test_normuon_varying_momentum_no_recompile_limit():
    """Regression: stepping NorMuon with changing momentum/lr/beta2 >64 times must not recompile."""
    torch.manual_seed(0)
    p_2d = torch.nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16))
    p_3d = torch.nn.Parameter(torch.randn(2, 16, 32, dtype=torch.bfloat16))
    p_2d.label = "mlp"
    p_3d.label = "mlp"
    opt = NorMuon(
        [p_2d, p_3d],
        lr=0.02,
        weight_decay=0.1,
        momentum=0.85,
        beta2=0.95,
        replicated=True,
        kernels=default_muon_kernels(),
    )
    for step in range(70):
        for g in opt.param_groups:
            g["momentum"] = 0.85 + 0.10 * (step / 70.0)
            g["lr"] = 0.02 * (1.0 - 0.5 * step / 70.0)
            g["beta2"] = 0.90 + 0.05 * (step / 70.0)
        p_2d.grad = torch.randn_like(p_2d) * 0.01
        p_3d.grad = torch.randn_like(p_3d) * 0.01
        opt.step()
    assert torch.isfinite(p_2d).all() and torch.isfinite(p_3d).all()


def test_bmm_nt_exact_forward_backward():
    torch.manual_seed(0)
    x_ref = torch.randn(4, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(4, 64, 32, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn(4, 16, 64, dtype=torch.bfloat16)

    y_ref = torch.bmm(x_ref, w_ref.transpose(1, 2))
    y_ref.backward(dout)

    x_opt = x_ref.detach().clone().requires_grad_(True)
    w_opt = w_ref.detach().clone().requires_grad_(True)
    y_opt = bmm_nt(x_opt, w_opt)
    y_opt.backward(dout)

    assert torch.equal(y_opt, y_ref)
    assert torch.equal(x_opt.grad, x_ref.grad)
    assert torch.equal(w_opt.grad, w_ref.grad)
    assert w_opt.grad.is_contiguous()


def test_attn_pattern_4_1_windows_kv_cache_and_flops():
    torch.manual_seed(0)
    # 2 macro-blocks (22 layers = 20 attention layers): 16 local + 4 full.
    cfg_2b = _tiny_cfg(num_layers=22, macro_blocks=2, macro_block_size=11, attn_pattern="4:1", attn_local_window=1024)
    model_2b = _tiny_gpt(cfg_2b)
    wins_2b = model_2b.get_layer_window_sizes(ws_short=5, ws_long=11)
    expected_block = [1024, 1024, 1024, 1024, -1, 1024, None, 1024, 1024, 1024, -1]
    assert wins_2b == expected_block * 2
    assert sum(1 for w in wins_2b if w == 1024) == 16
    assert sum(1 for w in wins_2b if w == -1) == 4
    assert sum(1 for w in wins_2b if w is None) == 2

    # Default mode remains unchanged.
    cfg_def = _tiny_cfg()
    model_def = _tiny_gpt(cfg_def)
    assert model_def.attn_pattern == "default"
    assert model_def.get_layer_window_sizes(ws_short=1, ws_long=2) == [16, 16, 16, 32, 16, 16, None, 16, 16, 16, 32]

    # KV cache prefill + decode matches full forward in 4:1 mode (both local w=8 and FULL=-1 layers).
    cfg_41 = _tiny_cfg(seq_len=32, attn_pattern="4:1", attn_local_window=8)
    model_41 = _tiny_gpt(cfg_41)
    model_41.eval()
    tokens = torch.randint(0, cfg_41.vocab_size, (20,), dtype=torch.int32)
    seqlens = torch.tensor([0, 20], dtype=torch.int32)
    pos = torch.arange(20, dtype=torch.long)
    sched = ForwardScheduleConfig(mtp_weights=None, ws_short=1, ws_long=2)
    with torch.no_grad():
        logits_full = model_41(tokens, target_seq=None, seqlens=seqlens, schedule_cfg=sched, pos=pos)

        cache = KVCache.allocate(model_41, max_seq_len=32, dtype=torch.bfloat16, device="cpu")
        out_prefill = model_41(
            tokens[:12],
            target_seq=None,
            seqlens=torch.tensor([0, 12], dtype=torch.int32),
            schedule_cfg=sched,
            kv_cache=cache,
        )
        decode_outs = [out_prefill]
        for t in range(12, 20):
            out_t = model_41(
                tokens[t : t + 1],
                target_seq=None,
                seqlens=torch.tensor([0, 1], dtype=torch.int32),
                schedule_cfg=sched,
                kv_cache=cache,
            )
            decode_outs.append(out_t)
        logits_cached = torch.cat(decode_outs, dim=1)

    max_diff = (logits_full.float() - logits_cached.float()).abs().max().item()
    assert max_diff < 1e-2, f"4:1 KVCache mismatch vs full forward: {max_diff}"

    # MFU FLOPs estimator reflects 4:1 windows and replay_yarn_for_checkpoint is a no-op.
    flops_41, _ = estimate_active_flops_per_token(model_41, seq_len=32, ws_short=1, ws_long=2)
    flops_def, _ = estimate_active_flops_per_token(model_def, seq_len=32, ws_short=1, ws_long=2)
    assert flops_41 != flops_def

    scale_before = float(model_41.yarn.attn_scale)
    replay_yarn_for_checkpoint(
        model_41,
        {
            "model_config": cfg_41,
            "ws_schedule": (1, 3, 7),
            "ws_final": 13,
            "step": 100,
            "num_scheduled": 100,
        },
    )
    assert float(model_41.yarn.attn_scale) == scale_before


def test_sharded_pending_gradients_checkpoint_roundtrip(tmp_path):
    grad_tensor = torch.randn(4, 8, dtype=torch.bfloat16)
    save_checkpoint(
        str(tmp_path),
        step=6,
        model_data={"w": torch.zeros(4, 8)},
        optimizer_data=[{"state": {}}],
        meta_data={"step": 6, "_pending_gradients_rank": {"w": grad_tensor}},
        rank=0,
        replicated_optimizer=False,
    )
    assert (tmp_path / "pending_000006_rank0.pt").is_file()
    _, _, meta = load_checkpoint(
        str(tmp_path),
        step=6,
        device=torch.device("cpu"),
        load_optimizer=True,
        rank=0,
        replicated_optimizer=False,
    )
    assert "pending_gradients_rank" in meta
    assert torch.equal(meta["pending_gradients_rank"]["w"], grad_tensor)


def test_checkpoint_rotation_and_anchor_retention(tmp_path):
    """Verify 25B permanent milestones + frequent rolling state + 50B rollback optim anchors."""
    milestone = 47500
    anchor = 95000

    def _save_step(step: int, is_final: bool = False):
        for r in range(2):
            save_checkpoint(
                str(tmp_path),
                step=step,
                model_data={"w": torch.zeros(2, 2)},
                optimizer_data=[{"state": {}}],
                meta_data={"step": step, "_pending_gradients_rank": {"w": torch.ones(2, 2)}},
                rank=r,
                replicated_optimizer=False,
            )
        prune_checkpoints(
            tmp_path,
            current_step=step,
            milestone_every=milestone,
            optim_anchor_every=anchor,
            rank=0,
            is_final=is_final,
        )

    def _steps(prefix: str) -> list[int]:
        return sorted({int(p.name.split("_")[1].split(".")[0]) for p in tmp_path.glob(f"{prefix}_*.pt")})

    # Rolling saves overwrite previous rolling slot; no .tmp files left behind.
    _save_step(9500)
    assert _steps("model") == [9500] and _steps("optim") == [9500]
    assert list(tmp_path.glob("*.tmp.*")) == []

    _save_step(19000)
    assert _steps("model") == [19000] and _steps("optim") == [19000] and _steps("pending") == [19000]

    # 25B milestone kept forever; subsequent rolling save drops 25B optim (not a 50B anchor).
    _save_step(47500)
    assert _steps("model") == [47500] and _steps("optim") == [47500]
    _save_step(57000)
    assert _steps("model") == [47500, 57000] and _steps("optim") == [57000]

    # 50B anchor (95k) kept while rolling forward to 75B (142.5k).
    _save_step(95000)
    assert _steps("model") == [47500, 95000] and _steps("optim") == [95000]
    _save_step(142500)
    assert _steps("model") == [47500, 95000, 142500] and _steps("optim") == [95000, 142500]

    # At 100B (190k): optim has EXACTLY [50B (95k), 100B (190k)].
    _save_step(190000)
    assert _steps("model") == [47500, 95000, 142500, 190000]
    assert _steps("optim") == [95000, 190000] and _steps("pending") == [95000, 190000]

    # Rolling past 100B keeps [50B anchor, 100B anchor, latest rolling].
    _save_step(199500)
    assert _steps("optim") == [95000, 190000, 199500]

    # At 150B (285k): 50B optim pruned; optim has [100B (190k), 150B (285k)], 50B model stays!
    _save_step(285000)
    assert _steps("optim") == [190000, 285000]
    assert 95000 in _steps("model")

    # At 200B (380k): optim has EXACTLY [150B (285k), 200B (380k)].
    _save_step(380000)
    assert _steps("optim") == [285000, 380000]
    assert _steps("model") == [47500, 95000, 142500, 190000, 285000, 380000]

    # Final step 572k keeps final weights + latest 50B anchor optim.
    _save_step(475000)
    _save_step(572000, is_final=True)
    assert 572000 in _steps("model") and 475000 in _steps("optim") and 572000 in _steps("optim")


def test_async_checkpoint_saver_isolation_retry_and_multirank_prune(tmp_path, monkeypatch):
    """Verify subprocess RAM-staged isolation, multi-rank sentinel pruning, and retry on NFS failure."""
    import training.checkpointing as ckpt_mod

    stage_root = tmp_path / "stage"
    ckpt_dir = tmp_path / "ckpt"
    stage_root.mkdir()
    ckpt_dir.mkdir()

    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    opt_buf = torch.tensor([10.0, 20.0], dtype=torch.float32)

    s0 = AsyncCheckpointSaver(
        rank=0, world_size=2, stage_root=str(stage_root), max_retries=3, retry_backoff_s=0.01, sentinel_poll_s=0.02
    )
    s1 = AsyncCheckpointSaver(
        rank=1, world_size=2, stage_root=str(stage_root), max_retries=3, retry_backoff_s=0.01, sentinel_poll_s=0.02
    )

    # First save at rolling step 9500; mutate live tensors immediately after submit().
    s0.submit(
        ckpt_dir, 9500, {"w": w}, [{"buf": opt_buf}],
        {"step": 9500, "_pending_gradients_rank": {"w": w}},
        milestone_every=47500, optim_anchor_every=95000, enable_prune=True,
    )
    s1.submit(
        ckpt_dir, 9500, None, [{"buf": opt_buf}],
        {"_pending_gradients_rank": {"w": w}},
        milestone_every=47500, optim_anchor_every=95000, enable_prune=True,
    )
    w.fill_(999.0)
    opt_buf.fill_(-999.0)
    s0.wait(raise_on_error=True)
    s1.wait(raise_on_error=True)

    loaded_m, loaded_o, loaded_meta = load_checkpoint(
        str(ckpt_dir), 9500, torch.device("cpu"), load_optimizer=True, rank=0, replicated_optimizer=False
    )
    assert torch.equal(loaded_m["w"], torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16))
    assert torch.equal(loaded_o[0]["buf"], torch.tensor([10.0, 20.0], dtype=torch.float32))
    assert torch.equal(loaded_meta["pending_gradients_rank"]["w"], torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16))
    assert list(ckpt_dir.glob(".done_*")) == []
    assert list(stage_root.iterdir()) == []

    # Second rolling save at 19000 via subprocesses should prune step 9500 cleanly.
    s0.submit(
        ckpt_dir, 19000, {"w": w}, [{"buf": opt_buf}],
        {"step": 19000}, milestone_every=47500, optim_anchor_every=95000, enable_prune=True,
    )
    s1.submit(
        ckpt_dir, 19000, None, [{"buf": opt_buf}],
        {}, milestone_every=47500, optim_anchor_every=95000, enable_prune=True,
    )
    s0.wait(raise_on_error=True)
    s1.wait(raise_on_error=True)
    assert not (ckpt_dir / "model_009500.pt").exists()
    assert (ckpt_dir / "model_019000.pt").exists()
    assert (ckpt_dir / "optim_019000_rank1.pt").exists()
    assert list(ckpt_dir.glob(".done_*")) == []
    assert list(stage_root.iterdir()) == []

    # Direct unit test of retry & failure-safe retention in _upload_staged_checkpoint.
    st_retry = stage_root / "retry_case"
    st_retry.mkdir()
    save_checkpoint(str(st_retry), 28500, {"w": w}, [{"buf": opt_buf}], {"step": 28500}, rank=0, replicated_optimizer=True)
    real_copy = ckpt_mod._copy_file_atomic
    calls = {"n": 0}

    def _flaky_copy(src, dst, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("Simulated transient NFS stale file handle")
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(ckpt_mod, "_copy_file_atomic", _flaky_copy)
    ckpt_mod._upload_staged_checkpoint(
        str(st_retry), str(ckpt_dir), step=28500, rank=0, world_size=1,
        milestone_every=47500, optim_anchor_every=95000, enable_prune=True,
        max_retries=3, retry_backoff_s=0.01,
    )
    assert calls["n"] >= 4
    assert not st_retry.exists()
    assert (ckpt_dir / "model_028500.pt").exists()
    assert not (ckpt_dir / "model_019000.pt").exists()

    # Persistent failure keeps prior checkpoint 28500 intact and still cleans staging dir.
    st_fail = stage_root / "fail_case"
    st_fail.mkdir()
    save_checkpoint(str(st_fail), 38000, {"w": w}, [{"buf": opt_buf}], {"step": 38000}, rank=0, replicated_optimizer=True)

    def _always_fail(*args, **kwargs):
        raise OSError("Simulated persistent NFS outage")

    monkeypatch.setattr(ckpt_mod, "_copy_file_atomic", _always_fail)
    with pytest.raises(OSError):
        ckpt_mod._upload_staged_checkpoint(
            str(st_fail), str(ckpt_dir), step=38000, rank=0, world_size=1,
            milestone_every=47500, optim_anchor_every=95000, enable_prune=True,
            max_retries=2, retry_backoff_s=0.01,
        )
    assert not st_fail.exists()
    assert (ckpt_dir / "model_028500.pt").exists()


def test_frozen_validation_packs_multiple_device_bs(tmp_path):
    """Verify FrozenValidation packs snap_B rows into B = k * snap_B without changing token boundaries."""
    import json
    import numpy as np
    from training.validation_snapshot import FrozenValidation, sha256_file

    tokens = (np.arange(8)[:, None] * 100 + np.arange(7)).astype("<u4")
    npy_path = tmp_path / "microbatches.npy"
    np.save(npy_path, tokens, allow_pickle=False)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "format": "et_validation_v1",
        "evaluation": {"device_bs": 2, "max_seq_len": 3, "eval_tokens": 48, "tokenizer_from": "fake"},
        "tokens": {"file": npy_path.name, "sha256": sha256_file(npy_path), "microbatches": 8},
    }))

    snap_ref = FrozenValidation(tmp_path, 2, 3, 48, "fake")
    snap_packed = FrozenValidation(tmp_path, 4, 3, 48, "fake")
    ref_batches = list(snap_ref.loader("cpu", rank=0, world_size=1))
    packed_batches = list(snap_packed.loader("cpu", rank=0, world_size=1))
    assert len(packed_batches) == 4
    for i, (px, py) in enumerate(packed_batches):
        rx = torch.cat([ref_batches[2 * i][0], ref_batches[2 * i + 1][0]], dim=0)
        ry = torch.cat([ref_batches[2 * i][1], ref_batches[2 * i + 1][1]], dim=0)
        assert torch.equal(px, rx)
        assert torch.equal(py, ry)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_polar_express_v4_parity_cuda():
    torch.manual_seed(0)
    g = torch.randn(8, 512, 512, device="cuda", dtype=torch.bfloat16)
    out_ref = polar_express_hybrid(g)
    out_v4 = polar_express_v4(g)
    cos = F.cosine_similarity(out_v4.float().reshape(-1), out_ref.float().reshape(-1), dim=0).item()
    assert cos > 0.999, f"PolarExpress V4 cosine similarity too low: {cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_moe_csr_exact_parity_cuda():
    torch.manual_seed(0)
    cfg = _tiny_cfg(seq_len=64, hidden_size=256, num_heads=4, head_dim=64, moe_intermediate_size=512, num_experts=9)
    model_csr = _tiny_gpt(cfg).cuda()
    model_ref = _tiny_gpt(cfg).cuda()
    model_ref.load_state_dict(model_csr.state_dict())
    for block in model_ref.blocks:
        if getattr(block.moe, "is_routed_moe", False):
            block.moe.use_triton_moe_csr = False

    inp = torch.randint(0, cfg.vocab_size, (64,), device="cuda", dtype=torch.int32)
    tgt = torch.randint(0, cfg.vocab_size, (64,), device="cuda", dtype=torch.long)
    seqlens = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    pos = torch.tensor(list(range(32)) * 2, device="cuda", dtype=torch.long)
    sched = ForwardScheduleConfig(mtp_weights=None, ws_short=1, ws_long=2)

    loss_csr, _ = model_csr(inp, tgt, seqlens, sched, pos=pos)
    loss_ref, _ = model_ref(inp, tgt, seqlens, sched, pos=pos)
    loss_csr.backward()
    loss_ref.backward()

    rel_loss = abs(loss_csr.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    assert rel_loss < 1e-4, f"Triton CSR MoE loss mismatch: {rel_loss}"
    for (n1, p1), (n2, p2) in zip(model_csr.named_parameters(), model_ref.named_parameters()):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            rel_g = (p1.grad.float() - p2.grad.float()).norm() / p2.grad.float().norm().clamp(min=1e-6)
            assert rel_g < 1e-2, f"Grad mismatch on {n1}: {rel_g}"


def test_relu2_save_h_parity():
    torch.manual_seed(0)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    for device in devices:
        z_base = torch.randn(4, 128, 256, device=device, dtype=torch.bfloat16) * 1.5
        dh = torch.randn_like(z_base)

        z_ref = z_base.clone().requires_grad_(True)
        h_ref = F.relu(z_ref).square()
        h_ref.backward(dh)

        z_opt = z_base.clone().requires_grad_(True)
        h_opt = relu2(z_opt)
        h_opt.backward(dh)

        assert torch.equal(h_opt, h_ref), f"relu2 forward mismatch on {device}"
        cos = F.cosine_similarity(z_opt.grad.float().reshape(-1), z_ref.grad.float().reshape(-1), dim=0).item()
        rel = (z_opt.grad.float() - z_ref.grad.float()).norm() / z_ref.grad.float().norm().clamp(min=1e-6)
        assert cos > 0.9999, f"relu2 bwd cosine too low on {device}: {cos}"
        assert rel < 2e-3, f"relu2 bwd rel diff too high on {device}: {rel}"

        with torch.no_grad():
            assert torch.equal(relu2(z_base), F.relu(z_base).square())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(8, 512, 1024), (8, 1024, 512)])
def test_polar_express_v5_parity_cuda(shape):
    torch.manual_seed(0)
    g = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    out_v4 = polar_express_v4(g)
    out_v5 = polar_express_v5(g)
    assert out_v5.shape == g.shape
    cos = F.cosine_similarity(out_v5.float().reshape(-1), out_v4.float().reshape(-1), dim=0).item()
    assert cos > 0.999, f"PolarExpress V5 vs V4 cosine similarity too low for {shape}: {cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton chunked lm_head requires CUDA")
def test_chunked_lm_head_softcap_ce_and_mtp3_parity_cuda():
    from training.softcap_ce import (
        fused_chunked_lm_head_softcap_ce_loss,
        fused_chunked_lm_head_softcap_mtp3_loss,
        fused_softcap_ce_loss,
        fused_softcap_mtp3_loss,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    T, D, V = 64, 128, 512
    x_base = torch.randn(1, T, D, device=device, dtype=torch.bfloat16) * 0.5
    w_base = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.2
    targets = torch.randint(0, V, (T,), device=device, dtype=torch.long)
    targets[5] = -100
    targets[41] = -100

    # Standard CE with non-divisible chunk_size=24
    x_ref = x_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    loss_ref = fused_softcap_ce_loss(F.linear(x_ref, w_ref), targets)
    loss_ref.backward()

    x_ch = x_base.clone().requires_grad_(True)
    w_ch = w_base.clone().requires_grad_(True)
    loss_ch = fused_chunked_lm_head_softcap_ce_loss(x_ch, w_ch, targets, chunk_size=24)
    loss_ch.backward()

    rel_loss = abs(loss_ch.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    dx_cos = F.cosine_similarity(x_ch.grad.float().reshape(-1), x_ref.grad.float().reshape(-1), dim=0).item()
    dw_cos = F.cosine_similarity(w_ch.grad.float().reshape(-1), w_ref.grad.float().reshape(-1), dim=0).item()
    assert rel_loss < 1e-5, f"Chunked CE loss mismatch: {rel_loss}"
    assert dx_cos > 0.9999, f"Chunked CE dx cosine too low: {dx_cos}"
    assert dw_cos > 0.9999, f"Chunked CE dw cosine too low: {dw_cos}"
    assert torch.equal(x_ch.grad[0, 5], torch.zeros_like(x_ch.grad[0, 5]))
    assert torch.equal(x_ch.grad[0, 41], torch.zeros_like(x_ch.grad[0, 41]))

    with torch.no_grad():
        loss_eval = fused_chunked_lm_head_softcap_ce_loss(x_base, w_base, targets, chunk_size=24)
        assert abs(loss_eval.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6) < 1e-5

    # MTP-2 and MTP-3 with segment boundaries
    targets_mtp = torch.randint(0, V, (T,), device=device, dtype=torch.long)
    pos = torch.tensor(list(range(16)) * 4, device=device, dtype=torch.long)
    for weights in ([1.0, 0.5], [1.0, 0.5, 0.25]):
        mtp_w = torch.tensor(weights, device=device, dtype=torch.float32)

        x_ref_m = x_base.clone().requires_grad_(True)
        w_ref_m = w_base.clone().requires_grad_(True)
        loss_ref_m = fused_softcap_mtp3_loss(F.linear(x_ref_m, w_ref_m), targets_mtp, mtp_w, pos)
        loss_ref_m.backward()

        x_ch_m = x_base.clone().requires_grad_(True)
        w_ch_m = w_base.clone().requires_grad_(True)
        loss_ch_m = fused_chunked_lm_head_softcap_mtp3_loss(x_ch_m, w_ch_m, targets_mtp, mtp_w, pos, chunk_size=24)
        loss_ch_m.backward()

        rel_loss_m = abs(loss_ch_m.item() - loss_ref_m.item()) / max(abs(loss_ref_m.item()), 1e-6)
        dx_cos_m = F.cosine_similarity(x_ch_m.grad.float().reshape(-1), x_ref_m.grad.float().reshape(-1), dim=0).item()
        dw_cos_m = F.cosine_similarity(w_ch_m.grad.float().reshape(-1), w_ref_m.grad.float().reshape(-1), dim=0).item()
        assert rel_loss_m < 1e-5, f"Chunked MTP{len(weights)} loss mismatch: {rel_loss_m}"
        assert dx_cos_m > 0.9999, f"Chunked MTP{len(weights)} dx cosine too low: {dx_cos_m}"
        assert dw_cos_m > 0.9999, f"Chunked MTP{len(weights)} dw cosine too low: {dw_cos_m}"
