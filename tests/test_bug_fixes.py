"""Regression tests for the 3 post-refactor runtime bug fixes (docs/known_bugs.md)."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import torch

from pretrain.train import TrainingManager
from sft.train import SFTTrainingManager, grad_norm
from training.optimizers import DistAdam, NorMuon

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_distadam_load_state_dict_preserves_exact_float32_moments_on_bf16_params() -> None:
    """Bug #1: DistAdam.load_state_dict must not round float32 moments through bfloat16."""

    p1 = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p1.label = "value_embed"
    opt1 = DistAdam([p1], ["value_embed"], [[0.75, 0.95]], lr=1e-3, replicated=True)

    # Populate float32 moments with precision that bfloat16 would destroy.
    exact_m = torch.full((16, 16), 1.2345678e-4, dtype=torch.float32)
    exact_v = torch.full((16, 16), 9.8765432e-9, dtype=torch.float32)
    opt1.state[p1]["step"] = 7
    opt1.state[p1]["exp_avg"].copy_(exact_m)
    opt1.state[p1]["exp_avg_sq"].copy_(exact_v)

    saved = copy.deepcopy(opt1.state_dict())

    p2 = torch.nn.Parameter(p1.detach().clone())
    p2.label = "value_embed"
    opt2 = DistAdam([p2], ["value_embed"], [[0.75, 0.95]], lr=1e-3, replicated=True)
    opt2.load_state_dict(saved)

    assert opt2.state[p2]["step"] == 7
    assert opt2.state[p2]["exp_avg"].dtype == torch.float32
    assert opt2.state[p2]["exp_avg_sq"].dtype == torch.float32
    assert torch.equal(opt2.state[p2]["exp_avg"], exact_m)
    assert torch.equal(opt2.state[p2]["exp_avg_sq"], exact_v)


def test_training_manager_reset_preserves_muon_buffers_when_state_provided() -> None:
    """Bug #2: reset(state=saved) must restore NorMuon buffers instead of zeroing them."""

    class _DummyYarn:
        attn_scale = 0.1

        def reset(self):
            pass

        def apply(self, old_ws, new_ws):
            pass

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w_attn = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
            self.w_attn.label = "attn"
            self.embed = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
            self.embed.label = "embed"
            self.split_embed = False
            self.yarn = _DummyYarn()
            self.yarn_paired_head = _DummyYarn()

    model = _DummyModel()
    dummy_kernels = SimpleNamespace(
        polar_express=lambda g, split_baddbmm=False: g,
        variance_reduction=lambda v, buf, beta2, red_dim: v,
        cautious_update=lambda p, m, g, wd, lr: None,
    )
    muon = NorMuon([model.w_attn], replicated=True, custom_sizing=False, kernels=dummy_kernels)
    adam = DistAdam([model.embed], ["embed"], [[0.5, 0.95]], replicated=True)

    # Set non-zero NorMuon buffers
    for group in muon.param_groups:
        group["momentum_buffer"] = torch.full((1, 8, 8), 0.375, dtype=torch.bfloat16)
        group["second_momentum_buffer"] = torch.full((1, 8, 1), 0.125, dtype=torch.float32)
        group["mantissa"] = torch.full((1, 8, 8), 42, dtype=torch.uint16)

    saved = [copy.deepcopy(adam.state_dict()), copy.deepcopy(muon.state_dict())]

    # Test Pretrain TrainingManager.reset
    tm = TrainingManager.__new__(TrainingManager)
    tm.model = model
    tm.adam_opt = adam
    tm.muon_opt = muon
    tm.optimizers = [adam, muon]
    tm.split_step = 10
    tm.main_args = SimpleNamespace(resume_from_step=-1)
    tm.args = SimpleNamespace(
        num_scheduled_iterations=100,
        ws_schedule=(3, 7, 11),
        ws_final=13,
        dynamic_batch=False,
        train_bs_extension=0,
        train_bs_schedule=1024,
    )
    tm.print_fn = lambda *a, **k: None

    # reset(state=None) must zero NorMuon buffers
    tm.reset(state=None)
    for group in muon.param_groups:
        assert torch.all(group["momentum_buffer"] == 0)
        assert torch.all(group["second_momentum_buffer"] == 0)
        assert torch.all(group["mantissa"] == 0)

    # reset(state=saved) must restore them intact
    tm.reset(state=saved)
    for group in muon.param_groups:
        assert torch.all(group["momentum_buffer"] == 0.375)
        assert torch.all(group["second_momentum_buffer"] == 0.125)
        assert torch.all(group["mantissa"] == 42)

    # Also verify SFTTrainingManager.reset
    stm = SFTTrainingManager.__new__(SFTTrainingManager)
    stm.model = model
    stm.adam_opt = adam
    stm.muon_opt = muon
    stm.optimizers = [adam, muon]
    stm.tokens_per_step = 1024

    stm.reset(state=None)
    assert torch.all(muon.param_groups[0]["momentum_buffer"] == 0)

    stm.reset(state=saved)
    assert torch.all(muon.param_groups[0]["momentum_buffer"] == 0.375)


def test_sft_and_alignment_do_not_shadow_grad_norm_when_clipping() -> None:
    """Bug #3: grad_clip > 0 must not shadow grad_norm() in sft/train.py or alignment/train.py."""

    for rel in ("sft/train.py", "alignment/train.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                assigned = {
                    target.id
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Assign)
                    for target in sub.targets
                    if isinstance(target, ast.Name)
                }
                assert "grad_norm" not in assigned, f"{rel} main() assigns to grad_norm"
                assert "clipped_grad_norm" in assigned, f"{rel} main() missing clipped_grad_norm"

    # Exercise clip_grad_norm_ followed by grad_norm(params) directly
    p = torch.nn.Parameter(torch.ones(4, 4))
    p.grad = torch.full((4, 4), 2.0)
    clipped = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0).item()
    assert clipped > 1.0
    after = grad_norm([p]).item()
    assert abs(after - 1.0) < 1e-5
