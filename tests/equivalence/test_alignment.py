"""A/B equivalence tests for Alignment / HyPO dataloader, logprobs, loss, and frozen reference."""

from __future__ import annotations

import pytest
import torch

from tests.equivalence.probe_runner import assert_snapshots_match, run_ab_probe


def test_alignment_hypo_cpu_exact() -> None:

    ref, cand = run_ab_probe("alignment_hypo", {"device": "cpu", "num_steps": 3})
    assert_snapshots_match(ref, cand, default_atol=0.0)
    assert cand["ref_had_any_grad"] is False
    assert cand["ref_weights_max_drift"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_alignment_hypo_cuda_step_parity() -> None:

    # Forward batches, per-seq logprobs, HyPO losses, step loss, and frozen ref are 0.0 exact;
    # CUDA scatter_add_ backward introduces ~3e-6 grad jitter (~6e-10 mean), which NorMuon
    # polar_express amplifies to ~8.8e-3 max (~1.8e-6 mean) on 1 BF16 weight matrix.
    ref, cand = run_ab_probe("alignment_hypo", {"device": "cuda:0", "num_steps": 1})
    assert_snapshots_match(
        ref,
        cand,
        default_atol=0.0,
        component_atols={
            "first_step_policy_grads": 1e-4,
            "updated_policy_weights": 2e-2,
        },
    )
    assert cand["ref_had_any_grad"] is False
    assert cand["ref_weights_max_drift"] == 0.0
