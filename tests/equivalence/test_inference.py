"""A/B equivalence tests for inference engine, prompt padding, logit filtering, and decoding."""

from __future__ import annotations

import pytest
import torch

from tests.equivalence.probe_runner import assert_snapshots_match, run_ab_probe


def test_inference_engine_cpu_exact() -> None:

    ref, cand = run_ab_probe("inference_engine", {"device": "cpu"})
    assert_snapshots_match(ref, cand, default_atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_inference_engine_cuda_exact() -> None:

    ref, cand = run_ab_probe("inference_engine", {"device": "cuda:0"})
    assert_snapshots_match(ref, cand, default_atol=0.0)
