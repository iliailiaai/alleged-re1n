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

    # 1. Train loss
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(tokens, train_loss, color=color, label="EMA train loss")
    ax.axvline(switch_tok, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="Threshold switch (193k)")
    ax.set_title(f"{title_prefix} — Training Loss")
    ax.set_xlabel("Tokens Seen (Billions)")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_ylim(bottom=max(1.8, float(np.nanmin(train_loss)) - 0.15), top=min(4.2, float(np.nanpercentile(train_loss, 98)) + 0.3))
    ax.legend()
    save_fig(fig, plots / "train_loss.png")

    # 2. Val loss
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

    # 2. Benchmarks vs 14 HF Baselines — split Left: A80M-1B vs small baselines, Right: A0.7B-8B vs mid/large baselines
    from matplotlib.patches import Patch

    benches = json.loads((EXP_DIR / "baselines/benchmarks.json").read_text(encoding="utf-8"))
    by_key: dict[str, tuple[float, float]] = {}
    for row in benches:
        name = row["checkpoint"]
        if "7k" in name or row["avg_all"] is None:
            continue
        if name == "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100":
            if row["source_file"].startswith("20260808_"):
                by_key["1b_pre"] = (row["avg_all"], row["all_base"])
        elif name == "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100_lm_head_fix":
            by_key["1b_post"] = (row["avg_all"], row["all_base"])
        elif name == "d22_w1664_v2":
            by_key["8b_pre"] = (row["avg_all"], row["all_base"])
        else:
            short = name.split("/")[-1]
            by_key[short] = (row["avg_all"], row["all_base"])

    # Observed additive lift on A80M-1B after fixing the split_embed (lm_head.weight vs embed.weight) + eval bugs.
    d_avg = by_key["1b_post"][0] - by_key["1b_pre"][0]
    d_base = by_key["1b_post"][1] - by_key["1b_pre"][1]
    proj_8b = (by_key["8b_pre"][0] + d_avg, by_key["8b_pre"][1] + d_base)

    # Left group: A80M-1B (80M active / 1B total) + small HF competitors
    left_entries = [
        ("TinyLlama-1.1B (105B)", *by_key["TinyLlama-1.1B-step-50K-105b"], "baseline", ""),
        ("SmolLM-135M", *by_key["SmolLM-135M"], "baseline", ""),
        ("SmolLM2-135M", *by_key["SmolLM2-135M"], "baseline", ""),
        ("gemma-3-270m", *by_key["gemma-3-270m"], "baseline", ""),
        ("SmolLM-360M", *by_key["SmolLM-360M"], "baseline", ""),
        ("Qwen1.5-0.5B", *by_key["Qwen1.5-0.5B"], "baseline", ""),
        ("LFM2.5-230M-Base", *by_key["LFM2.5-230M-Base"], "baseline", ""),
        ("SmolLM2-360M", *by_key["SmolLM2-360M"], "baseline", ""),
        ("Ours: A80M-1B (pre-fix, lm_head bug)", *by_key["1b_pre"], "ours_pre", ""),
        ("Ours: A80M-1B (post-lm_head fix)", *by_key["1b_post"], "ours_post", f"+{d_avg:.3f}"),
    ]

    # Right group: A0.7B-8B (0.7B active / 8B total) + mid/large HF competitors
    right_entries = [
        ("Qwen2-0.5B", *by_key["Qwen2-0.5B"], "baseline", ""),
        ("SmolLM-1.7B", *by_key["SmolLM-1.7B"], "baseline", ""),
        ("falcon-h1-0.5b-base", *by_key["falcon-h1-0.5b-base"], "baseline", ""),
        ("SmolLM2-1.7B", *by_key["SmolLM2-1.7B"], "baseline", ""),
        ("JetMoE-8B (A2.2B)", *by_key["JetMoE-8B"], "baseline", ""),
        ("gemma-2-2b", *by_key["gemma-2-2b"], "baseline", ""),
        ("Ours: A0.7B-8B (pre-fix, lm_head bug)", *by_key["8b_pre"], "ours_pre", ""),
        ("Ours: A0.7B-8B (est. post-lm_head fix)", *proj_8b, "ours_proj", f"+{d_avg:.3f} est."),
    ]

    def _draw_panel(ax: plt.Axes, entries: list[tuple], metric_idx: int, title: str, xlabel: str, xmax: float) -> None:
        delta_val = d_avg if metric_idx == 1 else d_base
        ordered = sorted(entries, key=lambda item: item[metric_idx])
        y_pos = np.arange(len(ordered))
        for i, item in enumerate(ordered):
            label, v_avg, v_base, kind, _ = item
            val = v_avg if metric_idx == 1 else v_base
            if kind == "baseline":
                ax.barh(i, val, height=0.68, color=PALETTE["blue"], alpha=0.86, edgecolor="none")
                txt = f"{val:.3f}"
                txt_color, weight = "#1E293B", "normal"
            elif kind == "ours_pre":
                ax.barh(i, val, height=0.68, color="#FDBA74", edgecolor=PALETTE["orange"], linewidth=1.1, alpha=0.95)
                txt = f"{val:.3f}"
                txt_color, weight = "#9A3412", "normal"
            elif kind == "ours_post":
                ax.barh(i, val, height=0.68, color=PALETTE["orange"], edgecolor="#9A3412", linewidth=1.1, alpha=0.96)
                txt = f"{val:.3f} (+{delta_val:.3f})"
                txt_color, weight = "#9A3412", "bold"
            else:  # ours_proj (hypothetical dashed)
                ax.barh(
                    i,
                    val,
                    height=0.68,
                    color="#FFEDD5",
                    edgecolor=PALETTE["orange"],
                    linewidth=1.8,
                    linestyle="--",
                    hatch="///",
                    alpha=0.95,
                )
                txt = f"~{val:.3f} (+{delta_val:.3f} est.)"
                txt_color, weight = "#C2410C", "bold"

            ax.text(val + xmax * 0.012, i, txt, va="center", fontsize=8.8, color=txt_color, fontweight=weight)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([item[0] for item in ordered], fontsize=9.2)
        for tick, item in zip(ax.get_yticklabels(), ordered):
            if item[3] in ("ours_post", "ours_proj"):
                tick.set_fontweight("bold")
                tick.set_color("#9A3412")
            elif item[3] == "ours_pre":
                tick.set_color("#9A3412")
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6))
    _draw_panel(
        axes[0, 0],
        left_entries,
        metric_idx=1,
        title="A80M-1B (80M active / 1B total) vs Small Baselines — All 12 Benchmarks",
        xlabel="Overall Avg (avg_all)",
        xmax=0.47,
    )
    _draw_panel(
        axes[0, 1],
        right_entries,
        metric_idx=1,
        title="A0.7B-8B (0.7B active / 8B total) vs Mid/Large Baselines — All 12 Benchmarks",
        xlabel="Overall Avg (avg_all)",
        xmax=0.63,
    )
    _draw_panel(
        axes[1, 0],
        left_entries,
        metric_idx=2,
        title="A80M-1B vs Small Baselines — Core 5 Base Benchmarks",
        xlabel="Core 5 Base Avg (all_base)",
        xmax=0.78,
    )
    _draw_panel(
        axes[1, 1],
        right_entries,
        metric_idx=2,
        title="A0.7B-8B vs Mid/Large Baselines — Core 5 Base Benchmarks",
        xlabel="Core 5 Base Avg (all_base)",
        xmax=0.92,
    )

    legend_handles = [
        Patch(facecolor=PALETTE["blue"], alpha=0.86, label="HF Baselines"),
        Patch(facecolor="#FDBA74", edgecolor=PALETTE["orange"], linewidth=1.1, label="Ours (102B tok, pre-fix: lm_head / split_embed bug)"),
        Patch(facecolor=PALETTE["orange"], edgecolor="#9A3412", linewidth=1.1, label="Ours A80M-1B (102B tok, measured after lm_head fix, no retraining)"),
        Patch(facecolor="#FFEDD5", edgecolor=PALETTE["orange"], linewidth=1.8, linestyle="--", hatch="///", label="Ours A0.7B-8B (hypothetical post-lm_head fix, +Δ from A80M-1B)"),
    ]
    fig.suptitle(
        "Base Model Evaluation: A80M-1B & A0.7B-8B (ET-MoE, 102B tok) vs HF Baselines",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.948),
        ncol=2,
        fontsize=9.2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )
    fig.text(
        0.5,
        0.008,
        "Note: Original 102B evals ran with split_embed=False (embedding input tokens with lm_head.weight instead of trained embed.weight) + left_pad.\n"
        f"Re-evaluating A80M-1B (100% full, no retraining) after fixing eval/inference gained +{d_avg:.3f} avg_all and +{d_base:.3f} all_base; "
        f"dashed A0.7B-8B bars project the same additive delta (+{d_avg:.3f} / +{d_base:.3f}).",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.895])
    save_fig(fig, EXP_DIR / "plots/benchmarks_vs_hf.png")


def plot_corpus_mix_7k() -> None:
    dir_7k = EXP_DIR / "pretrain/corpus-mix-7k"
    plots = dir_7k / "plots"

    # 1. Benchmark comparison bar chart across all 9 7k runs
    res = json.loads((dir_7k / "results.json").read_text(encoding="utf-8"))
    res = [r for r in res if r["all_base"] is not None]
    res.sort(key=lambda r: r["all_base"])

    labels = [r["checkpoint"].replace("d11_et32_", "") for r in res]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.barh(y - 0.18, [r["all_base"] for r in res], height=0.35, color=PALETTE["blue"], label="Core 5 Base (all_base)")
    ax.barh(y + 0.18, [r["all_ll"] for r in res], height=0.35, color=PALETTE["teal"], label="All Likelihood (all_ll)")
    for i, r in enumerate(res):
        ax.text(r["all_base"] + 0.006, i - 0.18, f"{r['all_base']:.3f}", va="center", fontsize=8)
        ax.text(r["all_ll"] + 0.006, i + 0.18, f"{r['all_ll']:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Benchmark Score")
    ax.set_xlim(0, 0.65)
    ax.set_title("7k-Step Corpus Mix & Tokenizer Ablations — Benchmarks")
    ax.legend()
    save_fig(fig, plots / "benchmark_comparison.png")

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

    by_run: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        by_run.setdefault(r["run_id"], []).append((float(r["step"]), float(r["val_loss"])))

    # 1. Core architecture progression at 2100 steps
    progression = [
        ("a_train_base_cell02", "Dense GPT d11 (baseline)"),
        ("train_moes_cell06", "MoE-H 2x8 + shared"),
        ("train_moes_cell05", "MoE-H 2x36 + shared"),
        ("train_moe_et_cell05", "MoE-ET 16 experts"),
        ("train_moe_et_cell03", "MoE-ET 32 experts (no MTP)"),
    ]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for i, (rid, label) in enumerate(progression):
        if rid not in by_run:
            continue
        pts = [(s, v) for s, v in by_run[rid] if 100 <= s <= 2100]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=3.5, color=COLOR_CYCLE[i], label=f"{label} ({pts[-1][1]:.4f})")
    ax.set_title("Architecture Progression (Extracted from Training Notebooks, 2.1k steps)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Validation Loss (nats)")
    ax.legend(fontsize=8.8)
    save_fig(fig, plots / "arch_progression_2100.png")

    # 2. Longer ET ablations up to 7k steps
    et_runs = [
        ("a_train_base_cell01", "Dense d13 (4k)"),
        ("train_moe_et_cell13", "ET-16 baseline (4k)"),
        ("train_moe_et_cell08", "ET-16 off3 (3.5k)"),
        ("train_moe_et_cell04", "ET-16 tuned gate (4k)"),
        ("train_moe_et_cell02", "ET-32 off-MTP mg1 (7k)"),
    ]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for i, (rid, label) in enumerate(et_runs):
        if rid not in by_run:
            continue
        pts = [(s, v) for s, v in by_run[rid] if s >= 125]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR_CYCLE[i], label=f"{label} ({pts[-1][1]:.4f})")
    ax.set_title("Expert-Thresholding (ET) Ablations (Notebook Runs, up to 7k steps)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Validation Loss (nats)")
    ax.legend(fontsize=8.8)
    save_fig(fig, plots / "et_ablations.png")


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


def main() -> None:
    setup_style()
    plot_100b_run(EXP_DIR / "pretrain/1b-100b", "1B ET-MoE (102B tokens)", PALETTE["blue"])
    plot_1b_benchmark_progression()
    plot_100b_run(EXP_DIR / "pretrain/8b-100b", "8B ET-MoE (102B tokens)", PALETTE["orange"])
    plot_master_comparisons()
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
