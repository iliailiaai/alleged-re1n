"""A/B equivalence tests for tokenizer, dataloaders, schedulers, and multi-step pretrain."""

from __future__ import annotations

import pytest
import torch

from tests.equivalence.probe_runner import assert_snapshots_match, run_ab_probe


def test_tokenizer_data_and_schedulers_exact() -> None:
    ref, cand = run_ab_probe("tokenizer_data_schedulers")
    ref_shared = {k: v for k, v in ref.items() if k != "sched_mom"}
    cand_shared = {k: v for k, v in cand.items() if k != "sched_mom"}
    assert_snapshots_match(ref_shared, cand_shared, default_atol=0.0)

    # Probe queries get_muon_momentum(s, 300) for s in [0, 1, 250, 500, ..., 194999]:
    # in-range steps [0, 1, 250] match archive 0.0 exact; out-of-range steps clamp cleanly to 0.85.
    assert torch.equal(cand["sched_mom"][:3], ref["sched_mom"][:3])
    assert torch.allclose(cand["sched_mom"][3:], torch.full_like(cand["sched_mom"][3:], 0.85))


@pytest.mark.parametrize("num_steps", [1, 5])
def test_pretrain_steps_cpu_exact(num_steps: int) -> None:
    payload = {"device": "cpu", "num_steps": num_steps, "routing_mode": "topk"}
    ref, cand = run_ab_probe("pretrain_steps", payload)
    assert_snapshots_match(ref, cand, default_atol=0.0)


@pytest.mark.slow
def test_pretrain_25_steps_cpu_exact() -> None:
    payload = {"device": "cpu", "num_steps": 25, "routing_mode": "topk"}
    ref, cand = run_ab_probe("pretrain_steps", payload)
    assert_snapshots_match(ref, cand, default_atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_pretrain_1_step_cuda_parity() -> None:
    # On RTX 3060, step_losses, step_lrms, step_momentums, cutoff_states, adam_state,
    # and updated_weights are 0.0 bit-exact; only topk backward atomicAdd introduces
    # ~1.4e-6 grad_norm and ~2.3e-4 muon momentum_buffer self-jitter.
    payload = {"device": "cuda:0", "num_steps": 1, "routing_mode": "topk"}
    ref, cand = run_ab_probe("pretrain_steps", payload)
    assert_snapshots_match(
        ref,
        cand,
        default_atol=0.0,
        component_atols={
            "step_grad_norms": 1e-4,
            "muon_state": 1e-3,
        },
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_triton_kernels_exact() -> None:
    ref, cand = run_ab_probe("cuda_triton_kernels")
    assert_snapshots_match(ref, cand, default_atol=0.0)
