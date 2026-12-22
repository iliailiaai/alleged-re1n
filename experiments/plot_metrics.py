"""Generate all publication-style training and benchmark plots under experiments/.

Reads only the CSV and JSON files committed in `experiments/` so every plot is
100% reproducible without access to the raw archive.

Usage:
    python experiments/plot_metrics.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent

PALETTE = {
    "blue": "#2563EB",
    "orange": "#EA580C",
    "green": "#16A34A",
    "purple": "#7C3AED",
    "red": "#DC2626",
    "teal": "#0D9488",
    "amber": "#D97706",
    "slate": "#475569",
    "pink": "#DB2777",
    "gray": "#94A3B8",
}

COLOR_CYCLE = [
    PALETTE["blue"],
    PALETTE["orange"],
    PALETTE["green"],
    PALETTE["purple"],
    PALETTE["teal"],
    PALETTE["red"],
    PALETTE["amber"],
    PALETTE["pink"],
    PALETTE["slate"],
]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#E2E8F0",
        "lines.linewidth": 1.8,
    })


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(rows: list[dict[str, str]], key: str) -> np.ndarray:
    out = []
    for r in rows:
        v = r.get(key, "")
        out.append(float(v) if v not in ("", None) else np.nan)

    return np.array(out, dtype=float)


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_100b_run(run_dir: Path, title_prefix: str, color: str) -> None:
    plots = run_dir / "plots"
    metrics = read_csv_rows(run_dir / "metrics.csv")
    vals = read_csv_rows(run_dir / "val_metrics.csv")

    steps = to_float(metrics, "step")
    tokens = to_float(metrics, "tokens_b")
    train_loss = to_float(metrics, "train_loss")
    lrm = to_float(metrics, "lrm")
    tok_s = to_float(metrics, "tok_per_sec")
    step_ms = to_float(metrics, "step_avg_ms")

    val_steps = to_float(vals, "step")
    val_tokens = to_float(vals, "tokens_b")
    val_loss = to_float(vals, "val_loss")

    switch_tok = 193_000 * 524_288 / 1e9

    # 1. Val loss (train_loss.png omitted: historical runs had a --disable_mtp logging-denominator bug)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    mask = val_steps > 0
    ax.plot(val_tokens[mask], val_loss[mask], color=color, label=f"Validation loss (final: {val_loss[-1]:.4f})")
    ax.axvline(switch_tok, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="Threshold switch (193k)")
    ax.scatter([val_tokens[-1]], [val_loss[-1]], color=PALETTE["red"], zorder=5, s=36)
    ax.annotate(
        f"{val_loss[-1]:.4f}",
        xy=(val_tokens[-1], val_loss[-1]),
        xytext=(-48, 12),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=PALETTE["red"],
    )
    ax.set_title(f"{title_prefix} — Validation Loss (391 points)")
    ax.set_xlabel("Tokens Seen (Billions)")
    ax.set_ylabel("Validation Loss (nats)")
    ax.legend()
    save_fig(fig, plots / "val_loss.png")

    # 3. Learning rate multiplier
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(steps / 1000.0, lrm, color=PALETTE["purple"])
    ax.set_title(f"{title_prefix} — Learning Rate Multiplier Schedule")
    ax.set_xlabel("Step (Thousands)")
    ax.set_ylabel("LR Multiplier")
    save_fig(fig, plots / "learning_rate.png")

    # 4. Throughput
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    valid_t = steps >= 500
    ax1.plot(steps[valid_t] / 1000.0, tok_s[valid_t] / 1000.0, color=PALETTE["teal"], linewidth=1.3)
    ax1.set_title("Throughput (k tok/s)")
    ax1.set_xlabel("Step (Thousands)")
    ax1.set_ylabel("k tokens / sec")

    ax2.plot(steps[valid_t] / 1000.0, step_ms[valid_t], color=PALETTE["orange"], linewidth=1.3)
    ax2.set_title("Running Average Step Time (ms)")
    ax2.set_xlabel("Step (Thousands)")
    ax2.set_ylabel("ms / step")
    fig.suptitle(f"{title_prefix} — Training Speed", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, plots / "throughput.png")

    # 5. Expert load & routing shares
    r_min = to_float(metrics, "routed_use_min_pct")
    r_mean = to_float(metrics, "routed_use_mean_pct")
    r_max = to_float(metrics, "routed_use_max_pct")
    no_exp = to_float(metrics, "no_exp")
    one_exp = to_float(metrics, "one_exp")
    two_exp = to_float(metrics, "two_plus_exp")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    v = np.isfinite(r_mean) & (steps >= 100)
    ax1.fill_between(steps[v] / 1000.0, r_min[v], r_max[v], color=color, alpha=0.22, label="Routed expert min–max %")
    ax1.plot(steps[v] / 1000.0, r_mean[v], color=color, label="Routed expert mean %")
    ax1.axvline(193.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2)
    ax1.set_title("Routed Expert Usage (20-step window)")
    ax1.set_xlabel("Step (Thousands)")
    ax1.set_ylabel("Usage Share (%)")
    ax1.legend(fontsize=8.5)

    v2 = np.isfinite(no_exp) & (steps >= 100)
    ax2.plot(steps[v2] / 1000.0, no_exp[v2], color=PALETTE["orange"], label="0 routed experts")
    ax2.plot(steps[v2] / 1000.0, one_exp[v2], color=PALETTE["blue"], label="1 routed expert")
    ax2.plot(steps[v2] / 1000.0, two_exp[v2], color=PALETTE["green"], label="2+ routed experts")
    ax2.axvline(193.0, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="Threshold switch")
    ax2.set_title("Tokens by Routed Expert Count")
    ax2.set_xlabel("Step (Thousands)")
    ax2.set_ylabel("Fraction of Tokens")
    ax2.legend(fontsize=8.5)
    fig.suptitle(f"{title_prefix} — MoE Expert Load Balance", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, plots / "expert_load.png")

    # 6. ET diagnostics
    cutoff_dev = to_float(metrics, "cutoff_dev")
    router_std = to_float(metrics, "router_std")
    gate_std = to_float(metrics, "gate_std")
    starv = to_float(metrics, "starvation")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8), sharex=True)
    v3 = np.isfinite(router_std) & (steps >= 100)
    axes[0, 0].plot(steps[v3] / 1000.0, cutoff_dev[v3], color=PALETTE["blue"])
    axes[0, 0].set_title("Cutoff Abs Deviation")
    axes[0, 1].plot(steps[v3] / 1000.0, router_std[v3], color=PALETTE["orange"])
    axes[0, 1].set_title("Router Logits Std")
    axes[1, 0].plot(steps[v3] / 1000.0, gate_std[v3], color=PALETTE["green"])
    axes[1, 0].set_title("Gate Activation Std")
    axes[1, 0].set_xlabel("Step (Thousands)")
    axes[1, 1].plot(steps[v3] / 1000.0, starv[v3], color=PALETTE["red"])
    axes[1, 1].set_title("Expert Starvation Rate")
    axes[1, 1].set_xlabel("Step (Thousands)")
    for ax in axes.flat:
        ax.axvline(193.0, color=PALETTE["slate"], linestyle=":", linewidth=1.1)
    fig.suptitle(f"{title_prefix} — ET Routing Diagnostics", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, plots / "et_diagnostics.png")


def plot_1b_benchmark_progression() -> None:
    res = json.loads((EXP_DIR / "pretrain/1b-100b/results.json").read_text(encoding="utf-8"))
    benches = res["benchmarks"]
    keys = ["49k", "98k", "147k", "195k"]
    x = [49, 98, 147, 195]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for metric, label, color in [
        ("all_base", "Core 5 Base Avg", PALETTE["blue"]),
        ("all_ll", "All Likelihood Avg", PALETTE["green"]),
        ("avg_all", "Overall Avg (13 tasks)", PALETTE["orange"]),
    ]:
        y = [benches[k][metric] for k in keys if k in benches]
        ax.plot(x[: len(y)], y, marker="o", color=color, label=label)
        for xi, yi in zip(x[: len(y)], y):
            ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    for task, label, color in [
        ("hellaswag", "HellaSwag", PALETTE["purple"]),
        ("arc_easy", "ARC-Easy", PALETTE["teal"]),
    ]:
        y = [benches[k]["tasks"][task] for k in keys if k in benches]
        ax.plot(x[: len(y)], y, marker="s", linestyle="--", alpha=0.8, color=color, label=label)

    ax.set_title("1B-100B — Benchmark Progression Across Checkpoints")
    ax.set_xlabel("Training Step (Thousands)")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(["49k\n(25.7B)", "98k\n(51.4B)", "147k\n(77.1B)", "195k\n(102.2B)"])
    ax.legend(ncol=2, fontsize=8.5)
    save_fig(fig, EXP_DIR / "pretrain/1b-100b/plots/benchmark_progression.png")


def plot_master_comparisons() -> None:
    # 1. 1B vs 8B Val Loss
    v1 = read_csv_rows(EXP_DIR / "pretrain/1b-100b/val_metrics.csv")
    v8 = read_csv_rows(EXP_DIR / "pretrain/8b-100b/val_metrics.csv")

    t1, l1 = to_float(v1, "tokens_b"), to_float(v1, "val_loss")
    t8, l8 = to_float(v8, "tokens_b"), to_float(v8, "val_loss")

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.plot(t1[t1 > 0], l1[t1 > 0], color=PALETTE["blue"], label=f"1B ET-MoE (d11, w768) — final {l1[-1]:.4f}")
    ax.plot(t8[t8 > 0], l8[t8 > 0], color=PALETTE["orange"], label=f"8B ET-MoE (d22, w1664) — final {l8[-1]:.4f}")
    switch_tok = 193_000 * 524_288 / 1e9
    ax.axvline(switch_tok, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="Threshold switch (193k steps)")
    ax.set_title("Pretraining Scaling: 1B vs 8B ET-MoE over 102.2B Tokens")
    ax.set_xlabel("Tokens Seen (Billions)")
    ax.set_ylabel("Validation Loss (nats)")
    ax.set_ylim(2.0, 3.3)
    ax.legend()
    save_fig(fig, EXP_DIR / "plots/1b_vs_8b_val_loss.png")

    # 2. Benchmarks vs 14 HF Baselines — minimalist 1x2: Left = A80M-1B, Right = A0.7B-8B (All 12 benchmarks)
    from matplotlib.patches import Patch

    benches = json.loads((EXP_DIR / "baselines/benchmarks.json").read_text(encoding="utf-8"))
    by_key: dict[str, float] = {}
    for row in benches:
        name = row["checkpoint"]
        if "7k" in name or row["avg_all"] is None:
            continue
        if name == "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100":
            if row["source_file"].startswith("20260808_"):
                by_key["1b_pre"] = row["avg_all"]
        elif name == "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100_lm_head_fix":
            by_key["1b_post"] = row["avg_all"]
        elif name == "d22_w1664_v2":
            by_key["8b_pre"] = row["avg_all"]
        else:
            by_key[name.split("/")[-1]] = row["avg_all"]

    # Relative gain on A80M-1B after fixing split_embed (lm_head.weight vs embed.weight) + eval bugs.
    rel_ratio = by_key["1b_post"] / by_key["1b_pre"]
    rel_pct = (rel_ratio - 1.0) * 100.0
    proj_8b = by_key["8b_pre"] * rel_ratio

    base_color = "#CBD5E1"
    pre_color = "#FB923C"
    fix_color = "#C2410C"
    est_face = "#FFF7ED"
    text_dark = "#0F172A"
    text_muted = "#64748B"
    text_ours = "#C2410C"

    left_entries = [
        ("TinyLlama-1.1B (105B)", by_key["TinyLlama-1.1B-step-50K-105b"], by_key["TinyLlama-1.1B-step-50K-105b"], "base"),
        ("SmolLM-135M", by_key["SmolLM-135M"], by_key["SmolLM-135M"], "base"),
        ("SmolLM2-135M", by_key["SmolLM2-135M"], by_key["SmolLM2-135M"], "base"),
        ("gemma-3-270m", by_key["gemma-3-270m"], by_key["gemma-3-270m"], "base"),
        ("SmolLM-360M", by_key["SmolLM-360M"], by_key["SmolLM-360M"], "base"),
        ("Qwen1.5-0.5B", by_key["Qwen1.5-0.5B"], by_key["Qwen1.5-0.5B"], "base"),
        ("LFM2.5-230M-Base", by_key["LFM2.5-230M-Base"], by_key["LFM2.5-230M-Base"], "base"),
        ("SmolLM2-360M", by_key["SmolLM2-360M"], by_key["SmolLM2-360M"], "base"),
        ("A80M-1B", by_key["1b_pre"], by_key["1b_post"], "ours_1b"),
    ]

    right_entries = [
        ("Qwen2-0.5B", by_key["Qwen2-0.5B"], by_key["Qwen2-0.5B"], "base"),
        ("SmolLM-1.7B", by_key["SmolLM-1.7B"], by_key["SmolLM-1.7B"], "base"),
        ("falcon-h1-0.5b-base", by_key["falcon-h1-0.5b-base"], by_key["falcon-h1-0.5b-base"], "base"),
        ("SmolLM2-1.7B", by_key["SmolLM2-1.7B"], by_key["SmolLM2-1.7B"], "base"),
        ("JetMoE-8B (A2.2B)", by_key["JetMoE-8B"], by_key["JetMoE-8B"], "base"),
        ("gemma-2-2b", by_key["gemma-2-2b"], by_key["gemma-2-2b"], "base"),
        ("A0.7B-8B", by_key["8b_pre"], proj_8b, "ours_8b"),
    ]

    def _draw_panel(ax: plt.Axes, entries: list[tuple], xmax: float, xticks: list[float]) -> None:
        ordered = sorted(entries, key=lambda item: item[2])
        y_pos = np.arange(len(ordered))
        bar_h = 0.60

        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#E2E8F0", linestyle="-", linewidth=0.7)
        ax.yaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.tick_params(axis="x", colors=text_muted, length=0, labelsize=9)
        ax.tick_params(axis="y", length=0, pad=8)

        for i, (_label, v_pre, v_tot, kind) in enumerate(ordered):
            if kind == "base":
                ax.barh(i, v_tot, height=bar_h, color=base_color, edgecolor="none")
                ax.text(v_tot + xmax * 0.015, i, f"{v_tot:.3f}", va="center", fontsize=9.2, color=text_muted)
            elif kind == "ours_1b":
                ax.barh(i, v_pre, height=bar_h, color=pre_color, edgecolor="none")
                ax.barh(i, v_tot - v_pre, left=v_pre, height=bar_h, color=fix_color, edgecolor="none")
                ax.vlines(v_pre, i - bar_h / 2, i + bar_h / 2, colors="white", linewidth=1.2)
                ax.text(v_tot + xmax * 0.015, i, f"{v_tot:.3f}", va="center", fontsize=9.5, fontweight="bold", color=text_ours)
                ax.text(v_tot + xmax * 0.105, i, f"(+{rel_pct:.1f}%)", va="center", fontsize=8.6, color=text_muted)
            else:  # ours_8b
                ax.barh(i, v_pre, height=bar_h, color=pre_color, edgecolor="none")
                ax.barh(
                    i,
                    v_tot - v_pre,
                    left=v_pre,
                    height=bar_h,
                    color=est_face,
                    edgecolor=fix_color,
                    linewidth=1.4,
                    linestyle="--",
                )
                ax.text(v_tot + xmax * 0.015, i, f"~{v_tot:.3f}", va="center", fontsize=9.5, fontweight="bold", color=text_ours)
                ax.text(v_tot + xmax * 0.115, i, f"(+{rel_pct:.1f}% est.)", va="center", fontsize=8.6, color=text_muted)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([item[0] for item in ordered], fontsize=10)
        for tick, item in zip(ax.get_yticklabels(), ordered):
            if item[3] != "base":
                tick.set_fontweight("bold")
                tick.set_color(text_ours)
            else:
                tick.set_color(text_dark)
        ax.set_xlim(0, xmax)
        ax.set_xticks(xticks)
        ax.set_xlabel("Avg across 12 benchmarks", fontsize=9.3, color=text_muted, labelpad=8)

    with plt.rc_context({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"wspace": 0.34})
        fig.patch.set_facecolor("white")
        _draw_panel(ax_l, left_entries, xmax=0.47, xticks=[0.0, 0.1, 0.2, 0.3, 0.4])
        _draw_panel(ax_r, right_entries, xmax=0.64, xticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

        legend_handles = [
            Patch(facecolor=base_color, label="HF baselines"),
            Patch(facecolor=pre_color, label="Ours (pre-fix)"),
            Patch(facecolor=fix_color, label=f"Post-lm_head fix (+{rel_pct:.1f}%)"),
            Patch(facecolor=est_face, edgecolor=fix_color, linewidth=1.4, linestyle="--", label=f"Projected (+{rel_pct:.1f}%)"),
        ]
        fig.suptitle(
            "Base Model Evaluation: A80M-1B & A0.7B-8B vs HF Baselines",
            fontsize=13.5,
            fontweight="bold",
            color=text_dark,
            y=0.99,
        )
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.915),
            ncol=4,
            fontsize=9.1,
            frameon=False,
            handlelength=1.4,
            columnspacing=1.8,
            labelcolor=text_dark,
        )
        fig.text(
            0.5,
            0.01,
            "Initial 102B evals ran with split_embed=False (embedding via lm_head.weight instead of embed.weight).\n"
            f"Fixing eval on A80M-1B (no retraining) lifted score from 0.317 to 0.350 (+{rel_pct:.1f}%); dashed A0.7B-8B projects +{rel_pct:.1f}% (0.395 to ~{proj_8b:.3f}).",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=text_muted,
            linespacing=1.45,
        )
        fig.subplots_adjust(left=0.14, right=0.97, top=0.81, bottom=0.20)
        fig.savefig(EXP_DIR / "plots/benchmarks_vs_hf.png", dpi=200)
        plt.close(fig)


def plot_corpus_mix_7k() -> None:
    from matplotlib.patches import FancyBboxPatch, Rectangle

    dir_7k = EXP_DIR / "pretrain/corpus-mix-7k"
    plots = dir_7k / "plots"

    # 1. Visual corpus-mix & benchmark heatmap table across all 9 7k runs
    res = json.loads((dir_7k / "results.json").read_text(encoding="utf-8"))
    by_ckpt = {r["checkpoint"]: r for r in res if r["all_base"] is not None}

    src_colors = {
        "dclm": ("#2563EB", "DCLM-Edu"),
        "fph": ("#0F766E", "FinePhrase"),
        "crane": ("#C2410C", "CraneCode"),
        "nemath": ("#7C3AED", "Nemotron Math 4+"),
        "mind": ("#BE185D", "Nemotron Math 4+ MIND"),
        "cosmo": ("#CA8A04", "Cosmopedia v2"),
        "fw_ru": ("#6488A5", "FineWeb2 RU"),
        "smol": ("#334155", "SmolTalk2"),
    }

    row_specs = [
        ("d11_et32_r50k_dclm100_7k", "DCLM-Edu", [("dclm", 100)], "100", "", "50k", False),
        ("d11_et32_r50k_finephraseFaq30_dclm70_7k", "DCLM-Edu / FinePhrase FAQ", [("dclm", 70), ("fph", 30)], "70/30", "", "50k", False),
        (
            "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_7k",
            "DCLM-Edu / FinePhrase FAQ\nCraneCode / Nemotron Math 4+",
            [("dclm", 70), ("fph", 25), ("crane", 4), ("nemath", 1)],
            "70/25/4/1",
            "Final",
            "50k",
            True,
        ),
        ("d11_et32_r50k_cosmopedia30_dclm70_7k", "DCLM-Edu / Cosmopedia v2", [("dclm", 70), ("cosmo", 30)], "70/30", "", "50k", False),
        (
            "d11_et32_r50k_finephrase50_dclm50_7k",
            "DCLM-Edu / FinePhrase\nFAQ / Math / Table / Tutorial (12.5% ea.)",
            [("dclm", 50), ("fph", 50)],
            "50/50",
            "",
            "50k",
            False,
        ),
        (
            "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_tok32k_wup5k_7k",
            "DCLM-Edu / FinePhrase FAQ\nCraneCode / Nemotron Math 4+",
            [("dclm", 70), ("fph", 25), ("crane", 4), ("nemath", 1)],
            "70/25/4/1",
            "Warmup 5k",
            "32k",
            False,
        ),
        (
            "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_tok32k_7k",
            "DCLM-Edu / FinePhrase FAQ\nCraneCode / Nemotron Math 4+",
            [("dclm", 70), ("fph", 25), ("crane", 4), ("nemath", 1)],
            "70/25/4/1",
            "",
            "32k",
            False,
        ),
        (
            "d11_et32_r50k_finephrase46_dclm46_nemotron4_mind4_7k",
            "DCLM-Edu / FinePhrase (11.5% ea.)\nNemotron Math 4+ / 4+ MIND",
            [("dclm", 46), ("fph", 46), ("nemath", 4), ("mind", 4)],
            "46/46/4/4",
            "",
            "50k",
            False,
        ),
        (
            "d11_et32_offmtp_mg1_7k_tok32k_mixcor",
            "11-source mixed corpus",
            [("dclm", 29), ("fph", 45), ("crane", 10), ("nemath", 4), ("mind", 4), ("fw_ru", 1), ("smol", 7)],
            "29/45/10/4/4/1/7",
            "",
            "32k",
            False,
        ),
    ]

    task_cols = [
        ("hellaswag", "HellaSwag"),
        ("winogrande", "WinoGrande"),
        ("piqa", "PIQA"),
        ("boolq", "BoolQ"),
        ("arc_easy", "ARC-Easy"),
        ("mmlu", "MMLU"),
    ]

    table_rows = []
    for ckpt, src_lbl, segs, ratio_txt, tag_txt, vocab, is_final in row_specs:
        if ckpt not in by_ckpt:
            continue
        t = by_ckpt[ckpt]["tasks"]
        scores = [t[k] * 100.0 for k, _ in task_cols]
        avg6 = sum(scores) / len(scores)
        table_rows.append((src_lbl, segs, ratio_txt, tag_txt, vocab, is_final, avg6, scores))
    table_rows.sort(key=lambda r: r[6], reverse=True)

    # Per-column min/max for subtle mint/teal heatmap tint
    avg_vals = [r[6] for r in table_rows]
    col_mins = [min(r[7][c] for r in table_rows) for c in range(len(task_cols))]
    col_maxs = [max(r[7][c] for r in table_rows) for c in range(len(task_cols))]

    def _lerp_hex(c1: tuple[int, int, int], c2: tuple[int, int, int], t_val: float) -> str:
        t_val = max(0.0, min(1.0, t_val))
        r = int(round(c1[0] + (c2[0] - c1[0]) * t_val))
        g = int(round(c1[1] + (c2[1] - c1[1]) * t_val))
        b = int(round(c1[2] + (c2[2] - c1[2]) * t_val))
        return f"#{r:02x}{g:02x}{b:02x}"

    c_dark = "#0F172A"
    c_muted = "#64748B"

    with plt.rc_context({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
        n_rows = len(table_rows)
        fig, ax = plt.subplots(figsize=(15.4, 7.6))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, n_rows + 2.35)
        ax.axis("off")

        # Title
        ax.text(
            0.8,
            n_rows + 2.08,
            "7k-Step Corpus Mix & Tokenizer Ablations (A80M-1B, 3.7B Tokens)",
            fontsize=13.5,
            fontweight="bold",
            color=c_dark,
            va="center",
        )

        # Top source legend strip
        lx = 0.8
        ly = n_rows + 1.48
        for key in ["dclm", "fph", "crane", "nemath", "mind", "cosmo", "fw_ru", "smol"]:
            col, name = src_colors[key]
            ax.add_patch(Rectangle((lx, ly - 0.11), 0.95, 0.22, facecolor=col, edgecolor="none"))
            ax.text(lx + 1.25, ly, name, fontsize=8.8, color="#334155", va="center")
            lx += 1.85 + len(name) * 0.56 + 1.25

        # Column positions (0..100 coordinate grid)
        x_src = 0.8
        x_bar = 22.8
        w_bar = 14.5
        x_ratio = 38.2
        x_vocab = 49.0
        x_avg = 55.2
        task_xs = [62.2, 68.7, 75.2, 81.7, 88.2, 94.7]
        cell_w = 5.6
        cell_h = 0.64

        # Header row
        hy = n_rows + 0.72
        ax.text(x_src, hy, "Sources", fontsize=9.4, fontweight="bold", color=c_dark, va="center")
        ax.text(x_bar, hy, "Mix, %", fontsize=9.4, fontweight="bold", color=c_dark, va="center")
        ax.text(x_vocab, hy, "Vocab", fontsize=9.4, fontweight="bold", color=c_dark, va="center", ha="center")
        ax.text(x_avg, hy, "Avg", fontsize=9.4, fontweight="bold", color=c_dark, va="center", ha="center")
        for x_t, (_, hdr) in zip(task_xs, task_cols):
            ax.text(x_t, hy, hdr, fontsize=9.2, fontweight="bold", color=c_dark, va="center", ha="center")
        ax.plot([0.5, 99.2], [hy - 0.36, hy - 0.36], color="#CBD5E1", linewidth=0.9)

        # Data rows
        for row_idx, (src_lbl, segs, ratio_txt, tag_txt, vocab, is_final, avg6, scores) in enumerate(table_rows):
            y = n_rows - 0.15 - row_idx

            if is_final:
                ax.add_patch(
                    FancyBboxPatch(
                        (0.3, y - 0.44),
                        99.1,
                        0.88,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        facecolor="#FFF7ED",
                        edgecolor="#FDBA74",
                        linewidth=0.9,
                        zorder=0,
                    )
                )
            elif row_idx < n_rows - 1:
                ax.plot([0.5, 99.2], [y - 0.49, y - 0.49], color="#F1F5F9", linewidth=0.8)

            # 1. Source text
            ax.text(
                x_src,
                y,
                src_lbl,
                fontsize=8.6,
                fontweight="bold" if is_final else "normal",
                color=c_dark,
                va="center",
                linespacing=1.28,
            )

            # 2. Stacked composition bar
            cur_x = x_bar
            bh = 0.38
            for seg_key, pct in segs:
                sw = w_bar * (pct / 100.0)
                seg_col = src_colors[seg_key][0]
                ax.add_patch(Rectangle((cur_x, y - bh / 2), sw, bh, facecolor=seg_col, edgecolor="none", zorder=2))
                if pct >= 15:
                    ax.text(
                        cur_x + sw / 2,
                        y,
                        f"{pct}",
                        fontsize=8.2,
                        fontweight="bold",
                        color="white",
                        va="center",
                        ha="center",
                        zorder=3,
                    )
                cur_x += sw

            # Ratio + optional badge
            if tag_txt == "Final":
                ax.text(x_ratio, y, ratio_txt, fontsize=8.4, color=c_dark, fontweight="bold", va="center")
                ax.add_patch(
                    FancyBboxPatch(
                        (x_ratio + 5.1, y - 0.16),
                        3.4,
                        0.32,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        facecolor=c_dark,
                        edgecolor="none",
                        zorder=3,
                    )
                )
                ax.text(x_ratio + 6.8, y, "Final", fontsize=7.6, fontweight="bold", color="white", va="center", ha="center", zorder=4)
            elif tag_txt:
                ax.text(x_ratio, y + 0.13, ratio_txt, fontsize=8.2, color="#334155", va="center")
                ax.text(x_ratio, y - 0.16, tag_txt, fontsize=7.5, color=c_muted, va="center")
            else:
                ax.text(x_ratio, y, ratio_txt, fontsize=8.2, color="#334155", va="center")

            # 3. Vocab
            ax.text(x_vocab, y, vocab, fontsize=8.8, fontweight="bold" if is_final else "normal", color="#334155", va="center", ha="center")

            # 4. Avg pill (grayscale gradient; #1 dark slate, Final burnt orange)
            if is_final:
                avg_bg, avg_fg = "#C2410C", "white"
            elif row_idx == 0:
                avg_bg, avg_fg = "#334155", "white"
            else:
                norm_a = (avg6 - min(avg_vals)) / max(max(avg_vals) - min(avg_vals), 1e-6)
                avg_bg = _lerp_hex((248, 250, 252), (218, 224, 232), norm_a)
                avg_fg = c_dark
            ax.add_patch(
                FancyBboxPatch(
                    (x_avg - cell_w / 2, y - cell_h / 2),
                    cell_w,
                    cell_h,
                    boxstyle="round,pad=0.02,rounding_size=0.10",
                    facecolor=avg_bg,
                    edgecolor="none",
                    zorder=2,
                )
            )
            ax.text(x_avg, y, f"{avg6:.2f}", fontsize=9.2, fontweight="bold", color=avg_fg, va="center", ha="center", zorder=3)

            # 5. Per-task subtle grayscale heatmap cells
            for c_idx, (x_t, val) in enumerate(zip(task_xs, scores)):
                norm_c = (val - col_mins[c_idx]) / max(col_maxs[c_idx] - col_mins[c_idx], 1e-6)
                c_bg = _lerp_hex((248, 250, 252), (222, 228, 236), norm_c)
                ax.add_patch(
                    FancyBboxPatch(
                        (x_t - cell_w / 2, y - cell_h / 2),
                        cell_w,
                        cell_h,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        facecolor=c_bg,
                        edgecolor="none",
                        zorder=2,
                    )
                )
                ax.text(
                    x_t,
                    y,
                    f"{val:.1f}",
                    fontsize=8.8,
                    fontweight="bold" if is_final else "normal",
                    color=c_dark,
                    va="center",
                    ha="center",
                    zorder=3,
                )

        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02)
        fig.savefig(plots / "benchmark_comparison.png", dpi=200)
        plt.close(fig)

    # 2. Val loss for 7k mixes + scaling probes
    rows = read_csv_rows(dir_7k / "val_metrics.csv")
    by_run: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        by_run.setdefault(r["run"], []).append((float(r["step"]), float(r["val_loss"])))

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for i, run_name in enumerate([
        "dclm70_fph25_cranecode4_nemath1_r50k",
        "dclm70_fph25_cranecode4_nemath1_tok32k",
        "dclm70_fph25_cranecode4_nemath1_tok32k_wup5k",
    ]):
        if run_name not in by_run:
            continue
        pts = [(s, v) for s, v in by_run[run_name] if s > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR_CYCLE[i], label=f"{run_name} ({pts[-1][1]:.4f})")
    ax.set_title("7k Corpus Mix — Tokenizer & Warmup Validation Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Validation Loss (nats)")
    ax.legend(fontsize=8.5)
    save_fig(fig, plots / "val_loss_comparison.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for i, run_name in enumerate([
        "scale_d11_w1536",
        "scale_d22_w1024",
        "scale_d11_w2304",
        "scale_d44_et32",
        "scale_d22_w1664_early",
    ]):
        if run_name not in by_run:
            continue
        pts = [(s, v) for s, v in by_run[run_name] if s > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=3, color=COLOR_CYCLE[i], label=f"{run_name} ({pts[-1][1]:.4f})")
    ax.set_title("Width / Depth Scaling Probes (Pre-8B Selection)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Validation Loss (nats)")
    ax.legend(fontsize=8.5)
    save_fig(fig, plots / "scaling_probes_val_loss.png")


def plot_architecture_ablations() -> None:
    dir_nb = EXP_DIR / "pretrain/architecture-ablations"
    plots = dir_nb / "plots"
    rows = read_csv_rows(dir_nb / "val_metrics.csv")

    by_run: dict[str, list[tuple[float, float | None, float]]] = {}
    for r in rows:
        t_raw = r.get("total_time_min", "")
        t_val = float(t_raw) if t_raw not in ("", None) else None
        by_run.setdefault(r["run_id"], []).append((float(r["step"]), t_val, float(r["val_loss"])))

    # 1. MoE architecture comparison at 2100 steps (Paired Head Off for all runs): By Step & By Wall-Clock Time
    progression = [
        ("train_moes_cell06", "MoE-H 2×8 + shared", "#94A3B8", 1.9),
        ("train_moes_cell05", "MoE-H 2×36 + shared", "#64748B", 1.9),
        ("train_moe_et_cell05", "MoE-ET 16 experts", "#FB923C", 2.1),
        ("train_moe_et_cell03", "MoE-ET 32 experts", "#C2410C", 2.5),
    ]
    c_dark = "#0F172A"
    c_muted = "#64748B"

    best_loss = min(
        v
        for rid, _, _, _ in progression
        if rid in by_run
        for s, _t, v in by_run[rid]
        if 100 <= s <= 2100
    )

    with plt.rc_context({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
        fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(13.6, 4.8), sharey=True, gridspec_kw={"wspace": 0.10})
        fig.patch.set_facecolor("white")

        for ax in (ax_s, ax_t):
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color="#E2E8F0", linestyle="-", linewidth=0.7)
            ax.xaxis.grid(True, color="#F1F5F9", linestyle="-", linewidth=0.6)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#CBD5E1")
            ax.spines["bottom"].set_color("#CBD5E1")
            ax.tick_params(colors=c_muted, length=0, labelsize=9.2, pad=6)
            ax.axhline(best_loss, color="#C2410C", linestyle="--", linewidth=1.1, alpha=0.65, zorder=2)

        handles = []
        for rid, label, col, lw in progression:
            if rid not in by_run:
                continue
            pts = [(s, t, v) for s, t, v in by_run[rid] if 100 <= s <= 2100]
            final_v = pts[-1][2]
            final_t = pts[-1][1]
            lbl = f"{label} ({final_v:.4f}, {final_t:.0f}m)" if final_t is not None else f"{label} ({final_v:.4f})"
            is_best = rid == "train_moe_et_cell03"
            (ln,) = ax_s.plot(
                [p[0] for p in pts],
                [p[2] for p in pts],
                marker="o",
                markersize=3.8 if is_best else 3.0,
                color=col,
                linewidth=lw,
                zorder=5 if is_best else 3,
                label=lbl,
            )
            handles.append(ln)
            pts_t = [p for p in pts if p[1] is not None]
            ax_t.plot(
                [p[1] for p in pts_t],
                [p[2] for p in pts_t],
                marker="o",
                markersize=3.8 if is_best else 3.0,
                color=col,
                linewidth=lw,
                zorder=5 if is_best else 3,
            )

        ax_s.text(120, best_loss - 0.035, f"Best: {best_loss:.4f}", fontsize=8.5, fontweight="bold", color="#C2410C", va="top")
        ax_t.text(82.0, best_loss - 0.035, f"Best: {best_loss:.4f}", fontsize=8.5, fontweight="bold", color="#C2410C", va="top", ha="right")

        ax_s.set_xlabel("Training Step", fontsize=9.5, color=c_muted, labelpad=8)
        ax_t.set_xlabel("Training Time (min)", fontsize=9.5, color=c_muted, labelpad=8)
        ax_s.set_ylabel("Validation Loss (nats)", fontsize=9.5, color=c_muted, labelpad=8)
        ax_s.set_title("By Step", fontsize=10.5, fontweight="bold", color=c_dark, pad=8)
        ax_t.set_title("By Wall-Clock Time", fontsize=10.5, fontweight="bold", color=c_dark, pad=8)
        ax_s.set_ylim(2.82, 4.48)
        ax_t.set_xlim(0, 86)

        fig.suptitle(
            "MoE Architecture Progression (2.1k Steps, Paired Head Off): MoE-H vs MoE-ET",
            fontsize=12.6,
            fontweight="bold",
            color=c_dark,
            y=0.985,
        )
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.922),
            ncol=2,
            fontsize=8.9,
            frameon=False,
            columnspacing=2.0,
            handlelength=1.8,
            labelcolor=c_dark,
        )
        fig.subplots_adjust(left=0.065, right=0.98, top=0.74, bottom=0.14)
        fig.savefig(plots / "arch_progression_2100.png", dpi=200)
        plt.close(fig)

    # 2. Controlled Iso-Time Dense vs MoE-ET Comparison at 4k Steps (both Paired Head Off, MTP Off)
    dense_pts = [(s, t, v) for s, t, v in by_run.get("a_train_base_cell01", []) if 125 <= s <= 4000]
    et16_pts = [(s, t, v) for s, t, v in by_run.get("train_moe_et_cell04", []) if 125 <= s <= 4000]
    if dense_pts and et16_pts:
        with plt.rc_context({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
            fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(13.2, 4.7), sharey=True, gridspec_kw={"wspace": 0.10})
            fig.patch.set_facecolor("white")

            for ax in (ax_s, ax_t):
                ax.set_axisbelow(True)
                ax.yaxis.grid(True, color="#E2E8F0", linestyle="-", linewidth=0.7)
                ax.xaxis.grid(True, color="#F1F5F9", linestyle="-", linewidth=0.6)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color("#CBD5E1")
                ax.spines["bottom"].set_color("#CBD5E1")
                ax.tick_params(colors=c_muted, length=0, labelsize=9.2, pad=6)
                ax.set_yscale("log")
                ax.set_yticks([2.8, 3.0, 3.2, 3.5, 4.0, 4.2])
                ax.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.axhline(et16_pts[-1][2], color="#C2410C", linestyle="--", linewidth=1.0, alpha=0.55, zorder=2)

            d_end_v, d_end_t = dense_pts[-1][2], dense_pts[-1][1] or 84.0
            e_end_v, e_end_t = et16_pts[-1][2], et16_pts[-1][1] or 82.0

            (l1,) = ax_s.plot(
                [p[0] for p in dense_pts], [p[2] for p in dense_pts],
                color="#64748B", linewidth=2.1,
                label=f"D13 Dense · 13×896 · 347M params ({d_end_v:.4f}, {d_end_t:.1f}m)",
            )
            (l2,) = ax_s.plot(
                [p[0] for p in et16_pts], [p[2] for p in et16_pts],
                color="#C2410C", linewidth=2.4,
                label=f"D11 ET-16 · 11×768 · 623M total (16R+1S) ({e_end_v:.4f}, {e_end_t:.1f}m)",
            )
            ax_s.axvline(2200, color="#CBD5E1", linestyle="-", linewidth=1.1, zorder=1)
            ax_s.text(2260, 4.08, "Step 2,200: ET-16 threshold switch", fontsize=8.4, fontweight="bold", color=c_muted, va="top")

            ax_s.text(4060, d_end_v + 0.015, f"{d_end_v:.4f}", fontsize=9.0, fontweight="bold", color="#475569", va="bottom")
            ax_s.text(4060, e_end_v - 0.012, f"{e_end_v:.4f}", fontsize=9.2, fontweight="bold", color="#C2410C", va="top")

            ax_t.plot([p[1] for p in dense_pts if p[1] is not None], [p[2] for p in dense_pts if p[1] is not None], color="#64748B", linewidth=2.1)
            ax_t.plot([p[1] for p in et16_pts if p[1] is not None], [p[2] for p in et16_pts if p[1] is not None], color="#C2410C", linewidth=2.4)
            t_switch = next((p[1] for p in et16_pts if p[0] >= 2200 and p[1] is not None), 44.5)
            ax_t.axvline(t_switch, color="#CBD5E1", linestyle="-", linewidth=1.1, zorder=1)
            ax_t.text(t_switch + 1.5, 4.08, f"~{t_switch:.0f}m: threshold switch", fontsize=8.4, fontweight="bold", color=c_muted, va="top")

            ax_t.text(d_end_t + 1.4, d_end_v + 0.015, f"{d_end_v:.4f}", fontsize=9.0, fontweight="bold", color="#475569", va="bottom")
            ax_t.text(e_end_t + 1.4, e_end_v - 0.012, f"{e_end_v:.4f}", fontsize=9.2, fontweight="bold", color="#C2410C", va="top")

            ax_s.set_xlim(0, 4550)
            ax_t.set_xlim(0, 96)
            ax_s.set_ylim(2.78, 4.25)
            ax_s.set_xlabel("Training Step", fontsize=9.5, color=c_muted, labelpad=8)
            ax_t.set_xlabel("Training Time (min)", fontsize=9.5, color=c_muted, labelpad=8)
            ax_s.set_ylabel("Validation Loss (nats, log scale)", fontsize=9.5, color=c_muted, labelpad=8)
            ax_s.set_title("By Step", fontsize=10.5, fontweight="bold", color=c_dark, pad=8)
            ax_t.set_title("By Wall-Clock Time", fontsize=10.5, fontweight="bold", color=c_dark, pad=8)

            fig.suptitle(
                "Controlled Iso-Time Comparison (4k Steps · 2.10B Tokens): D13 Dense vs D11 ET-16",
                fontsize=12.4,
                fontweight="bold",
                color=c_dark,
                y=0.985,
            )
            fig.legend(
                handles=[l1, l2],
                loc="upper center",
                bbox_to_anchor=(0.5, 0.915),
                ncol=2,
                fontsize=8.9,
                frameon=False,
                columnspacing=2.0,
                handlelength=1.8,
                labelcolor=c_dark,
            )
            fig.subplots_adjust(left=0.07, right=0.98, top=0.77, bottom=0.14)
            fig.savefig(plots / "dense_vs_et_4k.png", dpi=200)
            plt.close(fig)

    # 3. Longer ET ablations up to 7k steps (clean labels, minimalist style)
    et_runs = [
        ("a_train_base_cell01", "Dense d13 (4k)", "#94A3B8", 1.9),
        ("train_moe_et_cell13", "ET-16 baseline (4k)", "#64748B", 1.9),
        ("train_moe_et_cell04", "ET-16 tuned gate (4k)", "#FB923C", 2.1),
        ("train_moe_et_cell02", "ET-32 (7k)", "#C2410C", 2.4),
    ]
    with plt.rc_context({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
        fig, ax = plt.subplots(figsize=(9.6, 4.6))
        fig.patch.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E2E8F0", linestyle="-", linewidth=0.7)
        ax.xaxis.grid(True, color="#F1F5F9", linestyle="-", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(colors=c_muted, length=0, labelsize=9.2, pad=6)

        handles_et = []
        best_et = None
        for rid, label, col, lw in et_runs:
            if rid not in by_run:
                continue
            pts = [(s, v) for s, _t, v in by_run[rid] if s >= 125]
            final_v = pts[-1][1]
            best_et = final_v if best_et is None else min(best_et, final_v)
            (ln,) = ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=col,
                linewidth=lw,
                label=f"{label} ({final_v:.4f})",
            )
            handles_et.append(ln)

        if best_et is not None:
            ax.axhline(best_et, color="#C2410C", linestyle="--", linewidth=1.0, alpha=0.55, zorder=2)
            ax.text(180, best_et - 0.03, f"Best: {best_et:.4f}", fontsize=8.5, fontweight="bold", color="#C2410C", va="top")

        ax.set_ylim(2.68, 4.30)
        ax.set_xlabel("Training Step", fontsize=9.5, color=c_muted, labelpad=8)
        ax.set_ylabel("Validation Loss (nats)", fontsize=9.5, color=c_muted, labelpad=8)
        fig.suptitle(
            "Expert-Thresholding (ET) Ablations (up to 7k Steps)",
            fontsize=12.4,
            fontweight="bold",
            color=c_dark,
            y=0.98,
        )
        fig.legend(
            handles=handles_et,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.91),
            ncol=2,
            fontsize=8.9,
            frameon=False,
            columnspacing=2.0,
            handlelength=1.8,
            labelcolor=c_dark,
        )
        fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.14)
        fig.savefig(plots / "et_ablations.png", dpi=200)
        plt.close(fig)


def plot_sft() -> None:
    dir_sft = EXP_DIR / "sft"
    plots = dir_sft / "plots"
    vals = read_csv_rows(dir_sft / "val_metrics.csv")

    by_run: dict[str, list[dict[str, str]]] = {}
    for r in vals:
        by_run.setdefault(r["run"], []).append(r)

    # 1. Main runs: SFT val loss & Pretrain forgetting
    main_runs = [
        ("instruct-pr-lr0.04", "LR 0.04 + Pretrain Replay (main)", PALETTE["blue"]),
        ("instruct-pr-lr0.09", "LR 0.09 + Pretrain Replay", PALETTE["orange"]),
        ("instruct-npr-lr0.04", "LR 0.04, No Replay", PALETTE["red"]),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for rname, label, color in main_runs:
        if rname not in by_run:
            continue
        rows = by_run[rname]
        st = to_float(rows, "step")
        vl = to_float(rows, "val_loss")
        pt = to_float(rows, "pretrain_val")
        ax1.plot(st, vl, color=color, label=f"{label} ({vl[-1]:.4f})")
        ax2.plot(st, pt, color=color, label=f"{label} ({pt[-1]:.4f})")

    ax1.set_title("SFT Validation Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("SFT Val Loss (nats)")
    ax1.legend(fontsize=8.2)

    ax2.axhline(2.4022, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="Base 1B pretrain val (2.4022)")
    ax2.set_title("Catastrophic Forgetting (Pretrain Val Loss)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Pretrain Val Loss (nats)")
    ax2.legend(fontsize=8.2)
    fig.suptitle("SFT Stage — Validation Loss vs Pretrain Forgetting", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, plots / "sft_val_and_forgetting.png")

    # 2. Per-category val losses for main run
    if "instruct-pr-lr0.04" in by_run:
        rows = by_run["instruct-pr-lr0.04"]
        st = to_float(rows, "step")
        fig, ax = plt.subplots(figsize=(8.8, 4.6))
        for i, cat in enumerate(["general", "code", "constraints", "rewrite", "summarize", "openhermes"]):
            y = to_float(rows, cat)
            ax.plot(st, y, color=COLOR_CYCLE[i], label=f"{cat} ({y[-1]:.3f})")
        ax.set_title("SFT (instruct-pr-lr0.04) — Validation Loss by Category")
        ax.set_xlabel("Step")
        ax.set_ylabel("Validation Loss (nats)")
        ax.legend(ncol=2, fontsize=8.5)
        save_fig(fig, plots / "sft_categories.png")

    # 3. LR sweep comparison
    sweep_runs = [
        "instruct-npr-lr0.01",
        "instruct-npr-lr0.04",
        "instruct-npr-lr0.08",
        "instruct-npr-lr0.09",
        "instruct-npr-lr0.4",
    ]
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for i, rname in enumerate(sweep_runs):
        if rname not in by_run:
            continue
        rows = by_run[rname]
        st = to_float(rows, "step")
        vl = to_float(rows, "val_loss")
        ax.plot(st, vl, color=COLOR_CYCLE[i], label=f"{rname} (min {np.nanmin(vl):.4f})")
    ax.set_title("SFT Learning Rate Sweep (No Replay)")
    ax.set_xlabel("Step")
    ax.set_ylabel("SFT Val Loss (nats)")
    ax.set_xlim(0, 2200)
    ax.legend(fontsize=8.5)
    save_fig(fig, plots / "sft_lr_sweep.png")


def plot_alignment() -> None:
    dir_po = EXP_DIR / "alignment"
    plots = dir_po / "plots"
    vals = read_csv_rows(dir_po / "val_metrics.csv")

    by_run: dict[str, list[dict[str, str]]] = {}
    for r in vals:
        by_run.setdefault(r["run"], []).append(r)

    main_po = [
        ("pr-po-b0.5-lr1.3e-4", "beta=0.5, lr=1.3e-4", PALETTE["blue"]),
        ("pr-po-b0.1-lr1.3e-4", "beta=0.1, lr=1.3e-4 (main)", PALETTE["orange"]),
        ("pr-po-b0.1-lr5e-4", "beta=0.1, lr=5e-4", PALETTE["green"]),
        ("pr-po-b0.1-lr1e-3", "beta=0.1, lr=1e-3", PALETTE["purple"]),
    ]

    # 1. HyPO loss and PO accuracy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for rname, label, color in main_po:
        if rname not in by_run:
            continue
        rows = by_run[rname]
        st = to_float(rows, "step")
        hl = to_float(rows, "hypo_loss")
        acc = to_float(rows, "po_acc")
        ax1.plot(st, hl, color=color, label=f"{label} ({hl[-1]:.4f})")
        ax2.plot(st, acc * 100.0, color=color, label=f"{label} ({acc[-1]*100:.1f}%)")

    ax1.set_title("Validation HyPO Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("HyPO Loss")
    ax1.legend(fontsize=8.2)

    ax2.set_title("Preference Pair Accuracy (%)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(fontsize=8.2)
    fig.suptitle("HyPO Alignment — Objective & Preference Accuracy", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, plots / "hypo_loss_and_accuracy.png")

    # 2. Reward margin & forgetting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for rname, label, color in main_po:
        if rname not in by_run:
            continue
        rows = by_run[rname]
        st = to_float(rows, "step")
        margin = to_float(rows, "margin")
        sft_v = to_float(rows, "sft_val")
        ax1.plot(st, margin, color=color, label=f"{label} ({margin[-1]:.3f})")
        ax2.plot(st, sft_v, color=color, label=f"{label} ({sft_v[-1]:.4f})")

    ax1.set_title("Chosen − Rejected Log-Prob Margin")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Margin (nats/tok)")
    ax1.legend(fontsize=8.2)

    ax2.set_title("SFT Val Loss During HyPO (Forgetting Check)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("SFT Val Loss (nats)")
    ax2.legend(fontsize=8.2)
    fig.suptitle("HyPO Alignment — Margin Growth vs SFT Retention", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, plots / "hypo_margins_and_forgetting.png")


def plot_training_efficiency() -> None:
    """Minimalist 1x3 summary of 1x B300 MFU/speed, DDP scaling (DP2/DP4), and 102B wall-clock time."""
    eff = json.loads((EXP_DIR / "baselines/training_efficiency.json").read_text(encoding="utf-8"))
    sg = eff["single_gpu"]
    ddp8 = eff["ddp_8b"]
    ddp1 = eff["ddp_1b"]

    c_base = "#CBD5E1"
    c_mid = "#94A3B8"
    c_warm = "#FB923C"
    c_accent = "#C2410C"
    c_dark = "#0F172A"
    c_muted = "#64748B"

    def _clean_ax(ax: plt.Axes) -> None:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E2E8F0", linestyle="-", linewidth=0.7)
        ax.xaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="y", colors=c_muted, length=0, labelsize=9)
        ax.tick_params(axis="x", colors=c_dark, length=0, pad=7, labelsize=9.3)

    with plt.rc_context({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]}):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.3), gridspec_kw={"wspace": 0.28})
        fig.patch.set_facecolor("white")

        # Panel 1: 1x B300 MFU & Throughput (Baseline vs Optimized main)
        models = ["A80M-1B", "A0.7B-8B"]
        x = np.arange(len(models))
        w = 0.34
        base_mfu = [sg[m]["baseline_mfu"] for m in models]
        opt_mfu = [sg[m]["optimized_mfu"] for m in models]
        base_tok = [sg[m]["baseline_tok_s"] for m in models]
        opt_tok = [sg[m]["optimized_tok_s"] for m in models]

        _clean_ax(ax1)
        ax1.bar(x - w / 2, base_mfu, width=w, color=c_base, edgecolor="none", label="100B last run")
        ax1.bar(x + w / 2, opt_mfu, width=w, color=c_accent, edgecolor="none", label="Current speed")

        for i in range(len(models)):
            bt_str = f"{base_tok[i] / 1e3:.0f}k" if base_tok[i] < 1e6 else f"{base_tok[i] / 1e6:.2f}M"
            ot_str = f"{opt_tok[i] / 1e3:.0f}k" if opt_tok[i] < 1e6 else f"{opt_tok[i] / 1e6:.2f}M"
            spd = opt_tok[i] / base_tok[i]
            ax1.text(x[i] - w / 2, base_mfu[i] + 1.0, f"{base_mfu[i]:.1f}%\n{bt_str}", ha="center", va="bottom", fontsize=8.4, color=c_muted)
            ax1.text(x[i] + w / 2, opt_mfu[i] + 1.0, f"{opt_mfu[i]:.1f}% ({spd:.2f}×)\n{ot_str} tok/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_accent)

        ax1.set_xticks(x)
        ax1.set_xticklabels(models, fontsize=10, fontweight="bold", color=c_dark)
        ax1.set_ylabel("BF16 MFU (%)", fontsize=9.2, color=c_muted)
        ax1.set_ylim(0, 52)
        ax1.set_yticks([0, 10, 20, 30, 40])
        ax1.set_title("1× B300 Speed & MFU", fontsize=10.5, fontweight="bold", color=c_dark, pad=10)
        ax1.legend(loc="upper left", fontsize=8.5, frameon=False, labelcolor=c_dark)

        # Panel 2: Multi-GPU DDP Scaling (A0.7B-8B: 1x / 2x / 4x B300)
        _clean_ax(ax2)
        gpus = ddp8["gpus"]
        ax2.plot(gpus, gpus, linestyle="--", color=c_base, linewidth=1.4, label="Ideal linear")
        ax2.plot(gpus, ddp8["replicated_scaling"], marker="o", markersize=6.0, color=c_mid, linewidth=2.0, label="DDP replicated")
        ax2.plot(gpus, ddp8["sharded_scaling"], marker="s", markersize=6.5, color=c_accent, linewidth=2.3, label="DDP sharded (main)")

        for g, sc, eff_p, tok in zip(gpus[1:], ddp8["sharded_scaling"][1:], ddp8["sharded_eff_pct"][1:], ddp8["sharded_tok_s"][1:]):
            if g == 2:
                xytext, ha = (-8, 12), "right"
            else:
                xytext, ha = (0, -34), "center"
            ax2.annotate(
                f"{sc:.2f}× ({eff_p:.0f}%)\n{tok / 1e3:.0f}k tok/s",
                xy=(g, sc),
                xytext=xytext,
                textcoords="offset points",
                ha=ha,
                fontsize=8.4,
                fontweight="bold",
                color=c_accent,
            )
        for g, sc, eff_p in zip(gpus[1:], ddp8["replicated_scaling"][1:], ddp8["replicated_eff_pct"][1:]):
            ax2.annotate(
                f"{sc:.2f}× ({eff_p:.0f}%)",
                xy=(g, sc),
                xytext=(6 if g == 2 else 0, -16),
                textcoords="offset points",
                ha="left" if g == 2 else "center",
                fontsize=8.2,
                color=c_muted,
            )

        ax2.set_xticks(gpus)
        ax2.set_xticklabels(["1× B300", "2× B300\n(DP2)", "4× B300\n(DP4)"], fontsize=9.2, color=c_dark)
        ax2.set_ylabel("Speedup vs 1× B300", fontsize=9.2, color=c_muted)
        ax2.set_ylim(0.7, 4.45)
        ax2.set_yticks([1, 2, 3, 4])
        ax2.set_xlim(0.75, 4.55)
        ax2.set_title("A0.7B-8B Multi-GPU DDP Scaling", fontsize=10.5, fontweight="bold", color=c_dark, pad=10)
        ax2.legend(loc="upper left", fontsize=8.4, frameon=False, labelcolor=c_dark)

        # Panel 3: Wall-Clock Time for 102.2B Tokens on 1x B300 (100B last run vs Current speed)
        _clean_ax(ax3)
        configs = ["100B last run\n(1× B300)", "Current speed\n(1× B300)"]
        days_8b = [sg["A0.7B-8B"]["baseline_days"], sg["A0.7B-8B"]["optimized_days"]]
        days_1b = [sg["A80M-1B"]["baseline_days"], sg["A80M-1B"]["optimized_days"]]
        xc = np.arange(len(configs))
        w3 = 0.34

        ax3.bar(xc - w3 / 2, days_1b, width=w3, color=c_warm, edgecolor="none", label="A80M-1B")
        ax3.bar(xc + w3 / 2, days_8b, width=w3, color=c_accent, edgecolor="none", label="A0.7B-8B")

        for i in range(len(configs)):
            ax3.text(xc[i] - w3 / 2, days_1b[i] + 0.25, f"{days_1b[i]:.1f}d", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#EA580C")
            ax3.text(xc[i] + w3 / 2, days_8b[i] + 0.25, f"{days_8b[i]:.1f}d", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=c_accent)

        ax3.set_xticks(xc)
        ax3.set_xticklabels(configs, fontsize=9.3, color=c_dark)
        ax3.set_ylabel("Wall-Clock Time (Days)", fontsize=9.2, color=c_muted)
        ax3.set_ylim(0, 14.2)
        ax3.set_yticks([0, 3, 6, 9, 12])
        ax3.set_xlim(-0.55, 1.55)
        ax3.set_title("102.2B Pretrain Wall-Clock (1× B300)", fontsize=10.5, fontweight="bold", color=c_dark, pad=10)
        ax3.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=c_dark)

        fig.suptitle("Training Efficiency on NVIDIA B300 (524k tok/step, Lossless BF16)", fontsize=12.8, fontweight="bold", color=c_dark, y=0.99)
        fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.16)
        fig.savefig(EXP_DIR / "plots/training_efficiency.png", dpi=200)
        plt.close(fig)


def main() -> None:
    setup_style()
    plot_100b_run(EXP_DIR / "pretrain/1b-100b", "1B ET-MoE (102B tokens)", PALETTE["blue"])
    plot_1b_benchmark_progression()
    plot_100b_run(EXP_DIR / "pretrain/8b-100b", "8B ET-MoE (102B tokens)", PALETTE["orange"])
    plot_master_comparisons()
    plot_training_efficiency()
    plot_corpus_mix_7k()
    plot_architecture_ablations()
    plot_sft()
    plot_alignment()

    pngs = sorted(EXP_DIR.rglob("*.png"))
    print(f"Generated {len(pngs)} plots under {EXP_DIR}:")
    for p in pngs:
        print(f"  {p.relative_to(EXP_DIR)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
