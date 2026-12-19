"""A/B equivalence tests for model architecture, MoE routing, logits, and gradients."""

from __future__ import annotations

import pytest
import torch

from tests.equivalence.probe_runner import assert_snapshots_match, run_ab_probe


@pytest.mark.parametrize("routing_mode", ["topk", "threshold"])
@pytest.mark.parametrize("macro_blocks", [1, 2])
def test_model_forward_backward_cpu_exact(routing_mode: str, macro_blocks: int) -> None:

    payload = {
        "device": "cpu",
        "routing_mode": routing_mode,
        "macro_blocks": macro_blocks,
        "seq_len": 32,
    }
    ref, cand = run_ab_probe("model_forward_backward", payload)
    assert_snapshots_match(ref, cand, default_atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("routing_mode", ["topk", "threshold"])
def test_model_forward_backward_cuda_parity(routing_mode: str) -> None:

    # Measured archive-vs-archive self-determinism on RTX 3060:
    # forward activations, MoE routing, logits, and loss are 0.0 bit-exact;
    # CUDA backward atomicAdd introduces ~7e-4..1.5e-3 max (~2e-7 mean) BF16 jitter.
    payload = {
        "device": "cuda:0",
        "routing_mode": routing_mode,
        "macro_blocks": 1,
        "seq_len": 32,
    }
    ref, cand = run_ab_probe("model_forward_backward", payload)
    assert_snapshots_match(
        ref,
        cand,
        default_atol=0.0,
        component_atols={"gradients": 5e-3},
    )
