"""Unit and parity tests for lossless BF16 training optimizations."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from model.gpt import GPT
from model.rope import Yarn, YarnPairedHead
from pretrain.train import build_arg_parser
from training.kernels import default_muon_kernels
from training.optimizers import NorMuon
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
