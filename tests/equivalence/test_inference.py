"""A/B equivalence tests for inference engine, prompt padding, logit filtering, and decoding."""

from __future__ import annotations

import pytest
import torch

from tests.equivalence.probe_runner import assert_snapshots_match, run_ab_probe


def _assert_inference_parity_with_top_p_fix(ref: dict, cand: dict) -> None:
    ref_shared = {k: v for k, v in ref.items() if k != "filtered_logits"}
    cand_shared = {k: v for k, v in cand.items() if k != "filtered_logits"}
    assert_snapshots_match(ref_shared, cand_shared, default_atol=0.0)

    # Candidate keeps the threshold-crossing token dropped by archive's off-by-one top_p bug.
    ref_finite = torch.isfinite(ref["filtered_logits"])
    cand_finite = torch.isfinite(cand["filtered_logits"])
    assert int(cand_finite.sum().item()) == int(ref_finite.sum().item()) + 1
    assert torch.equal(cand["filtered_logits"][ref_finite], ref["filtered_logits"][ref_finite])


def test_inference_engine_cpu_exact() -> None:
    ref, cand = run_ab_probe("inference_engine", {"device": "cpu"})
    _assert_inference_parity_with_top_p_fix(ref, cand)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_inference_engine_cuda_exact() -> None:
    ref, cand = run_ab_probe("inference_engine", {"device": "cuda:0"})
    _assert_inference_parity_with_top_p_fix(ref, cand)
