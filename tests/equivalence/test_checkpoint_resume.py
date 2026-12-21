"""A/B equivalence tests for checkpoint save/load/resume and real 1B historical checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.equivalence.probe_runner import (
    CANDIDATE_ROOT,
    assert_snapshots_match,
    get_archive_root,
    run_ab_probe,
    run_probe_in_repo,
)


def test_checkpoint_resume_scenarios_abc_cpu(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "resume_ckpt"
    base_payload = {
        "device": "cpu",
        "total_steps": 4,
        "split_step": 2,
        "checkpoint_dir": str(ckpt_dir),
    }

    # Scenario A vs B: continuous 4-step runs match 0.0 bit-exact
    scen_a = run_probe_in_repo(
        get_archive_root(),
        "checkpoint_resume",
        {**base_payload, "phase": "continuous"},
    )
    scen_b = run_probe_in_repo(
        CANDIDATE_ROOT,
        "checkpoint_resume",
        {**base_payload, "phase": "continuous"},
    )
    assert_snapshots_match(scen_a, scen_b, default_atol=0.0)

    # Scenario C: archive saves at step 2 -> candidate resumes for 2 more steps.
    # With Bug #1 fixed in DistAdam.load_state_dict, candidate resumed from an archive
    # checkpoint matches uninterrupted Scenario A/B bit-exact (0.0) with float32 moments intact.
    run_probe_in_repo(
        get_archive_root(),
        "checkpoint_resume",
        {**base_payload, "phase": "save"},
    )
    c_cand = run_probe_in_repo(
        CANDIDATE_ROOT,
        "checkpoint_resume",
        {**base_payload, "phase": "resume"},
    )
    scen_a_tail = {**scen_a, "losses": scen_a["losses"][base_payload["split_step"]:]}
    assert_snapshots_match(scen_a_tail, c_cand, default_atol=0.0)

    state_dtypes = {
        s["exp_avg"].dtype
        for s in c_cand["adam_state"]["state"].values()
        if "exp_avg" in s
    }
    assert state_dtypes == {torch.float32}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize(
    ("subdir", "step"),
    [
        ("d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100", 195000),
        ("d11-et32-instruct-pr", 6965),
        ("d11-et32-instruct-pr-po-b0.1", 2439),
    ],
)
def test_historical_1b_checkpoint_forward_and_greedy_parity(
    subdir: str,
    step: int,
) -> None:
    ckpt_dir = get_archive_root() / "base_checkpoints" / subdir
    if not (ckpt_dir / f"model_{step:06d}.pt").is_file():
        pytest.skip(f"Historical checkpoint missing: {ckpt_dir}")

    payload = {
        "checkpoint_dir": str(ckpt_dir),
        "step": step,
        "device": "cuda:0",
        "max_new_tokens": 8,
    }
    ref, cand = run_ab_probe("historical_1b_checkpoint", payload)
    # Candidate intentionally diverges from archive logits on post-split 1B checkpoints
    # because it fixes split_embed=True, ws=(6, 20), and eager key_offset .clone().
    shared_keys = ("param_count", "cutoff_states")
    assert_snapshots_match(
        {k: ref[k] for k in shared_keys},
        {k: cand[k] for k in shared_keys},
        default_atol=0.0,
    )
    assert torch.isfinite(cand["logits"]).all()
    assert cand["generated_ids"].shape == ref["generated_ids"].shape


def test_historical_195k_meta_and_optimizer_checkpoint_readable() -> None:
    ckpt_dir = (
        get_archive_root()
        / "base_checkpoints"
        / "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100"
    )
    meta_path = ckpt_dir / "meta_195000.pt"
    optim_path = ckpt_dir / "optim_195000_rank0.pt"
    if not meta_path.is_file() or not optim_path.is_file():
        pytest.skip("Historical 195k meta/optim files not present")

    meta = torch.load(meta_path, map_location="cpu", weights_only=False)
    assert meta["step"] == 195000
    assert meta["model_config"].num_layers == 11
    assert meta["model_config"].hidden_size == 768
    assert optim_path.stat().st_size > 1_000_000_000
