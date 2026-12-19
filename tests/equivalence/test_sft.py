"""A/B equivalence tests for SFT dataset packing, loss masking, and multi-step updates."""

from __future__ import annotations

import pytest
import torch

from tests.equivalence.probe_runner import assert_snapshots_match, run_ab_probe


def test_sft_pipeline_cpu_exact() -> None:

    ref, cand = run_ab_probe("sft_pipeline", {"device": "cpu", "num_steps": 3})
    assert_snapshots_match(ref, cand, default_atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_sft_pipeline_cuda_step_parity() -> None:

    # Batches, masks, LR, loss, and updated weights are 0.0 bit-exact;
    # CUDA MoE threshold backward atomicAdd introduces ~2.3e-5 max (~5e-9 mean) grad jitter.
    ref, cand = run_ab_probe("sft_pipeline", {"device": "cuda:0", "num_steps": 1})
    assert_snapshots_match(
        ref,
        cand,
        default_atol=0.0,
        component_atols={"first_step_grads": 1e-4},
    )
