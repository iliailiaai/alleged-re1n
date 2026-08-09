#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path


MATH_SUBJECTS = ["mmlu_elementary_mathematics", "mmlu_high_school_mathematics", "mmlu_college_mathematics"]
BASE_TASKS = ["hellaswag", "winogrande", "piqa", "boolq", "arc_easy"]
GENERATE_TASKS = ["drop", "squadv2", "triviaqa", "humaneval"]
SFT_TASKS = ["ifeval", "mtbench", "alpaca_eval_2"]
METRIC_OVERRIDE = {
    "hellaswag": "acc_norm",
    "openbookqa": "acc_norm",
    "drop": "f1",
    "squadv2": "f1",
    "triviaqa": "exact_match",
    "humaneval": "pass@1",
    "ifeval": "prompt_level_strict_acc",
    "mtbench": "score",
    "alpaca_eval_2": "lc_win_rate",
}
# Приводим все generative-метрики к шкале [0, 1]:
#   drop f1 / triviaqa exact_match / humaneval pass@1  — уже [0, 1]
#   squadv2 f1                                        — проценты [0, 100] -> делим на 100
GENERATE_DIVISOR = {"squadv2": 100.0}
# sft-бенчи на разных шкалах: mtbench score [0,10] -> /10 для среднего (all_sft)
SFT_DIVISOR = {"mtbench": 10.0}
AGG_COLS = {"all_base", "all_ll", "all_g", "all_sft", "avg_all"}
AGG_TASKS = BASE_TASKS + ["openbookqa", "commonsense_qa", "mmlu", "mmlu_mathematics"] + GENERATE_TASKS + SFT_TASKS
EXTRA_LL = [t for t in AGG_TASKS if t not in BASE_TASKS and t not in GENERATE_TASKS and t not in SFT_TASKS]

HARDCODED: dict[str, dict[str, float]] = {
    "d11_et32_offmtp_mg1_7k": {
        "hellaswag": 0.371539533957379, "winogrande": 0.48461, "piqa": 0.64635,
        "boolq": 0.57462, "arc_easy": 0.54419,
    },
}


def extract_results(payload, seen=None):
    if seen is None:
        seen = set()
    if isinstance(payload, dict):
        for k, v in payload.items():
            if k == "results" and isinstance(v, dict):
                return v
            if k not in seen:
                seen.add(k)
                r = extract_results(v, seen)
                if r is not None:
                    return r
    return None


def extract_checkpoint_name(payload):
    ep = payload.get("_entrypoint", {})
    ckpt_dir = ep.get("checkpoint_dir", "")
    if ckpt_dir:
        return Path(ckpt_dir).name
    if ep.get("mode") == "hf":
        model_args = ep.get("model_args", "")
        for part in str(model_args).split(","):
            if part.startswith("pretrained="):
                return part.split("=", 1)[1]
        meta_args = ep.get("args", {})
        if isinstance(meta_args, dict) and meta_args.get("pretrained"):
            return meta_args["pretrained"]
    return ep.get("run_id", "?")


def extract_checkpoint_step(payload):
    """Extract the checkpoint step (in training steps) from _entrypoint argv or checkpoint_meta."""
    ep = payload.get("_entrypoint", {})
    argv = ep.get("argv", [])
    if "--step" in argv:
        try:
            return int(argv[argv.index("--step") + 1])
        except (ValueError, IndexError):
            return None
    meta = ep.get("checkpoint_meta")
    if isinstance(meta, dict) and meta.get("step") is not None:
        try:
            return int(meta["step"])
        except (ValueError, TypeError):
            return None
    return None


def get_metric(results: dict, task: str, metric: str):
    task_res = results.get(task, {})
    for candidate in (METRIC_OVERRIDE.get(task), metric):
        if candidate is None:
            continue
        prefix = f"{candidate},"
        for key, val in task_res.items():
            if key.startswith(prefix):
                val = float(val)
                if task in GENERATE_DIVISOR:
                    val /= GENERATE_DIVISOR[task]
                return val
    return None


def norm_sft(task, val):
    if task in SFT_DIVISOR:
        return val / SFT_DIVISOR[task]
    return val


def compute_aggregates(mv: dict) -> dict:
    """Compute aggregate columns in-place from per-task metrics.

    Collapses mmlu math subjects into a single mmlu_mathematics value and
    adds all_base / all_ll / all_g / all_sft / avg_all where enough data exists.
    """
    math_vals = [mv.pop(t, None) for t in MATH_SUBJECTS]
    math_vals = [v for v in math_vals if v is not None]
    if math_vals:
        mv["mmlu_mathematics"] = sum(math_vals) / len(math_vals)

    base_vals = [mv.get(t) for t in BASE_TASKS if mv.get(t) is not None]
    if base_vals:
        mv["all_base"] = sum(base_vals) / len(base_vals)

    ll_vals = [mv.get(t) for t in BASE_TASKS + EXTRA_LL if mv.get(t) is not None]
    g_vals = [mv.get(t) for t in GENERATE_TASKS if mv.get(t) is not None]
    if ll_vals and any(t in mv for t in EXTRA_LL):
        mv["all_ll"] = sum(ll_vals) / len(ll_vals)
    if g_vals:
        mv["all_g"] = sum(g_vals) / len(g_vals)

    sft_vals = [norm_sft(t, mv[t]) for t in SFT_TASKS if mv.get(t) is not None]
    if sft_vals:
        mv["all_sft"] = sum(sft_vals) / len(sft_vals)

    metrics = [norm_sft(t, mv[t]) for t in AGG_TASKS if mv.get(t) is not None]
    if metrics and any(t in mv for t in EXTRA_LL + GENERATE_TASKS + SFT_TASKS):
        mv["avg_all"] = sum(metrics) / len(metrics)
    return mv


def main():
    parser = argparse.ArgumentParser(description="Print a table of eval results across checkpoints.")
    parser.add_argument("--dir", default=None, help="Directory with eval JSON files (default: project_dir/eval_results)")
    parser.add_argument("--sft", action="store_true", help="Read from eval_results/sft (instruct eval results).")
    parser.add_argument("--tasks", default=None, help="Comma-separated tasks to show (default: all)")
    parser.add_argument("--metric", default="acc", help="Metric key (default: acc, or exact_match for generative tasks)")
    parser.add_argument("--digits", type=int, default=2)
    parser.add_argument("--all", action="store_true", help="Show every task column including individual mmlu subjects.")
    args = parser.parse_args()

    if args.dir:
        eval_dir = Path(args.dir).expanduser().resolve()
    else:
        project_dir = Path(__file__).resolve().parent.parent
        eval_dir = project_dir / "eval_results" / ("sft" if args.sft else "")

    if not eval_dir.is_dir():
        print(f"Directory not found: {eval_dir}", file=sys.stderr)
        sys.exit(1)

    json_files = sorted(eval_dir.glob("*.json"))

    rows = []

    for path in json_files:
        payload = json.loads(path.read_text("utf-8"))
        results = extract_results(payload)
        if results is None:
            continue
        name = extract_checkpoint_name(payload)
        step = extract_checkpoint_step(payload)
        metric_vals = {}
        for task in sorted(results.keys()):
            val = get_metric(results, task, args.metric)
            if val is not None:
                metric_vals[task] = val
        rows.append((name, step, metric_vals))

    for name, base_res in HARDCODED.items():
        if not any(r[0] == name for r in rows):
            rows.append((name, None, dict(base_res)))

    if not rows:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    for name, step, mv in rows:
        compute_aggregates(mv)

    def col_sort_key(t):
        order = {"avg_all": 0, "all_sft": 1, "all_ll": 2, "all_base": 3, "all_g": 4}
        if t in order:
            return (order[t], "")
        return (5, t)

    available = set()
    for name, step, mv in rows:
        available.update(mv.keys())

    if args.tasks:
        req = {t.strip() for t in args.tasks.split(",")}
        req = {
            "mmlu_mathematics"
            if t in MATH_SUBJECTS and "mmlu_mathematics" in available
            else t
            for t in req
        }
        show = {t for t in req if t in available}
    else:
        show = set(available)
        if not args.all:
            show = {t for t in show if not (t.startswith("mmlu_") and t != "mmlu_mathematics")}
    all_tasks = sorted(show | {t for t in AGG_COLS if t in available}, key=col_sort_key)

    name_w = max(42, max(len(name) for name, _, _ in rows))
    k_w = max(4, len("k") + 1)
    col_w = {t: max(len(t) + 1, 8) for t in all_tasks}
    header = f"{'checkpoint':<{name_w}}" + f"{'k':>{k_w}}" + "".join(f"{t:>{col_w[t]}}" for t in all_tasks)
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)
    for name, step, mv in rows:
        k = f"{step / 1000:g}k" if step is not None else "-"
        vals = "".join(
            f"{mv[t]:>{col_w[t]}.{args.digits}f}" if t in mv else f"{'-':>{col_w[t]}}"
            for t in all_tasks
        )
        print(f"{name:<{name_w}}{k:>{k_w}}{vals}")
    print(sep)


if __name__ == "__main__":
    main()
