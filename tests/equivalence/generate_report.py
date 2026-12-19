"""Run all A/B equivalence probes and emit a Markdown comparison report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.equivalence.probe_runner import (
    compare_snapshots,
    format_diff_table,
    get_archive_root,
    run_ab_probe,
)


def main() -> None:

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sections: list[tuple[str, str, dict, dict[str, float]]] = [
        ("Tokenizer, Dataloaders & Schedulers (CPU)", "tokenizer_data_schedulers", {}, {}),
        ("Model Forward/Backward — topk (CPU)", "model_forward_backward", {"device": "cpu", "routing_mode": "topk"}, {}),
        ("Model Forward/Backward — threshold (CPU)", "model_forward_backward", {"device": "cpu", "routing_mode": "threshold"}, {}),
        ("Pretrain 5 Steps (CPU)", "pretrain_steps", {"device": "cpu", "num_steps": 5}, {}),
        ("SFT Pipeline 3 Steps (CPU)", "sft_pipeline", {"device": "cpu", "num_steps": 3}, {}),
        ("Alignment / HyPO 3 Steps (CPU)", "alignment_hypo", {"device": "cpu", "num_steps": 3}, {}),
        ("Inference Engine (CPU)", "inference_engine", {"device": "cpu"}, {}),
    ]

    if torch.cuda.is_available():
        sections.extend(
            [
                (
                    "Model Forward/Backward — topk (CUDA RTX 3060)",
                    "model_forward_backward",
                    {"device": "cuda:0", "routing_mode": "topk"},
                    {"gradients": 5e-3},
                ),
                (
                    "Pretrain 1 Step (CUDA RTX 3060)",
                    "pretrain_steps",
                    {"device": "cuda:0", "num_steps": 1},
                    {"step_grad_norms": 1e-4, "muon_state": 1e-3},
                ),
                (
                    "Triton Polar Express & Variance Kernels (CUDA RTX 3060)",
                    "cuda_triton_kernels",
                    {},
                    {},
                ),
                (
                    "SFT Pipeline 1 Step (CUDA RTX 3060)",
                    "sft_pipeline",
                    {"device": "cuda:0", "num_steps": 1},
                    {"first_step_grads": 1e-4},
                ),
                (
                    "Alignment / HyPO 1 Step (CUDA RTX 3060)",
                    "alignment_hypo",
                    {"device": "cuda:0", "num_steps": 1},
                    {"first_step_policy_grads": 1e-4, "updated_policy_weights": 2e-2},
                ),
                (
                    "Inference Engine (CUDA RTX 3060)",
                    "inference_engine",
                    {"device": "cuda:0"},
                    {},
                ),
            ]
        )

        ckpt_195k = (
            get_archive_root()
            / "base_checkpoints"
            / "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100"
        )
        if (ckpt_195k / "model_195000.pt").is_file():
            sections.append(
                (
                    "Real 1B 195k Checkpoint Forward + Greedy (CUDA RTX 3060)",
                    "historical_1b_checkpoint",
                    {
                        "checkpoint_dir": str(ckpt_195k),
                        "step": 195000,
                        "device": "cuda:0",
                        "max_new_tokens": 8,
                    },
                    {},
                )
            )

    lines = ["# A/B Equivalence Report (Archive Reference vs Candidate)\n"]
    all_passed = True

    for title, probe_name, payload, atols in sections:
        ref, cand = run_ab_probe(probe_name, payload)
        diffs = compare_snapshots(ref, cand, default_atol=0.0, component_atols=atols)
        all_passed = all_passed and all(d.passed for d in diffs)
        lines.append(f"## {title}\n")
        lines.append(format_diff_table(diffs))
        lines.append("")

    report = "\n".join(lines)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report)

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
