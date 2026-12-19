#!/usr/bin/env python3
import argparse
import contextlib
import io
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
HARNESS_DIR = PROJECT_DIR / "lm-evaluation-harness"
DEFAULT_TASKS = "hellaswag,winogrande,piqa,boolq,arc_easy"
EXPANDED_TASKS = "hellaswag,winogrande,piqa,boolq,arc_easy,drop,openbookqa,commonsense_qa,squadv2,triviaqa,mmlu,humaneval"
INSTRUCT_TASKS = EXPANDED_TASKS + ",ifeval"

if HARNESS_DIR.exists():
    sys.path.insert(0, str(HARNESS_DIR))


def parse_tasks(tasks: str | list[str]) -> list[str]:
    if isinstance(tasks, list):
        return tasks
    return [task.strip() for task in tasks.split(",") if task.strip()]


def none_or_int(value: str | None) -> int | None:
    if value is None or value.lower() == "none":
        return None
    return int(value)


def none_or_limit(value: str | None) -> int | float | None:
    if value is None or value.lower() == "none":
        return None
    if "." in value:
        return float(value)
    return int(value)


def json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, SimpleNamespace):
        return vars(value)
    return str(value)


def sanitize_json(value: Any):
    return json.loads(json.dumps(value, default=json_default, ensure_ascii=False))


def output_path(args: argparse.Namespace, suffix: str) -> Path:
    if getattr(args, "output", None):
        return Path(args.output).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{args.run_id}{suffix}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(sanitize_json(payload), f, ensure_ascii=False, indent=2)
        f.write("\n")


def common_metadata(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cwd": os.getcwd(),
        "python": sys.executable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "argv": sys.argv,
        "args": vars(args),
    }


def eval_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "tasks": parse_tasks(args.tasks),
        "num_fewshot": args.num_fewshot,
        "batch_size": args.batch_size,
        "max_batch_size": args.max_batch_size,
        "device": args.device,
        "limit": args.limit,
        "bootstrap_iters": args.bootstrap_iters,
        "log_samples": args.log_samples,
        "use_cache": args.use_cache,
        "cache_requests": args.cache_requests,
        "rewrite_requests_cache": args.rewrite_requests_cache,
        "delete_requests_cache": args.delete_requests_cache,
        "confirm_run_unsafe_code": args.confirm_run_unsafe_code,
        "apply_chat_template": args.apply_chat_template,
    }


def run_hf(args: argparse.Namespace) -> Path:
    import lm_eval

    if args.model_args:
        model_args = args.model_args
    else:
        parts = [f"pretrained={args.pretrained}"]
        if args.revision:
            parts.append(f"revision={args.revision}")
        if args.trust_remote_code:
            parts.append("trust_remote_code=True")
        model_args = ",".join(parts)

    print(f"Running HF eval: model_args={model_args}")
    print(f"Tasks: {parse_tasks(args.tasks)}")
    results = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        **eval_kwargs(args),
    )
    if results is None:
        raise RuntimeError("lm_eval.simple_evaluate returned None")

    payload = dict(results)
    payload["_entrypoint"] = common_metadata(args, "hf")
    payload["_entrypoint"]["model_args"] = model_args

    path = output_path(args, ".json")
    write_json(path, payload)
    print(f"Saved eval results: {path}")
    return path


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def checkpoint_dir_from_args(args: argparse.Namespace) -> Path:
    if args.checkpoint_dir:
        return Path(args.checkpoint_dir).expanduser().resolve()

    if args.checkpoint_name is None:
        raise ValueError("--checkpoint-name is required when --checkpoint-dir is not set")

    if args.checkpoint_root:
        root = Path(args.checkpoint_root).expanduser().resolve()
    else:
        from training.runtime import get_base_dir

        root = Path(get_base_dir()).resolve() / "base_checkpoints"
    return root / args.checkpoint_name


def load_checkpoint_model(args: argparse.Namespace):
    from torch import nn

    from training.checkpointing import load_checkpoint
    from training.runtime import replay_yarn_to_final
    from training.schedulers import get_final_ws

    checkpoint_dir = checkpoint_dir_from_args(args)
    print(f"Loading {args.kind} checkpoint from {checkpoint_dir}, step={args.step}")
    model_data, _, meta_data = load_checkpoint(
        str(checkpoint_dir),
        args.step,
        args.device,
        load_optimizer=False,
        rank=0,
    )

    if args.strip_orig_mod:
        model_data = {key.removeprefix("_orig_mod."): value for key, value in model_data.items()}

    cfg = meta_data["model_config"]
    ws = get_final_ws(meta_data["step"], meta_data["num_scheduled"], meta_data["ws_schedule"], meta_data["ws_final"])
    model_seq_len = args.model_seq_len or cfg_get(cfg, "seq_len", args.max_seq_len)
    model_max_seq_len = cfg_get(cfg, "max_seq_len", args.max_seq_len)
    block_size = cfg_get(cfg, "block_size", 128)
    model_dim = cfg_get(cfg, "hidden_size", cfg_get(cfg, "model_dim"))
    use_paired_head = bool(cfg_get(cfg, "use_paired_head", False))

    if args.kind == "base":
        from legacy.models.gpt_new import GPT

        model = GPT(
            vocab_size=cfg_get(cfg, "vocab_size"),
            num_layers=cfg_get(cfg, "num_layers"),
            num_heads=cfg_get(cfg, "num_heads"),
            head_dim=cfg_get(cfg, "head_dim"),
            model_dim=model_dim,
            seq_len=model_seq_len,
            max_seq_len=model_max_seq_len,
            use_paired_head=use_paired_head,
            block_size=block_size,
            world_size=1,
            device=args.device,
            ws=ws,
        ).to(args.device)
    elif args.kind in {"et", "moe_et"}:
        from model.gpt import GPT

        model = GPT(
            vocab_size=cfg_get(cfg, "vocab_size"),
            num_layers=cfg_get(cfg, "num_layers"),
            num_heads=cfg_get(cfg, "num_heads"),
            num_experts=cfg_get(cfg, "num_experts"),
            num_experts_per_tok=cfg_get(cfg, "num_experts_per_tok"),
            head_dim=cfg_get(cfg, "head_dim"),
            model_dim=model_dim,
            seq_len=model_seq_len,
            max_seq_len=model_max_seq_len,
            use_paired_head=use_paired_head,
            block_size=block_size,
            world_size=1,
            device=args.device,
            config=cfg,
            ws=ws,
        ).to(args.device)
    elif args.kind in {"h", "moe_h"}:
        from legacy.models.gpt_moe_h import GPT

        model = GPT(
            vocab_size=cfg_get(cfg, "vocab_size"),
            num_layers=cfg_get(cfg, "num_layers"),
            num_heads=cfg_get(cfg, "num_heads"),
            num_experts=cfg_get(cfg, "num_experts"),
            num_experts_per_tok=cfg_get(cfg, "num_experts_per_tok"),
            head_dim=cfg_get(cfg, "head_dim"),
            model_dim=model_dim,
            seq_len=model_seq_len,
            max_seq_len=model_max_seq_len,
            use_paired_head=use_paired_head,
            block_size=block_size,
            world_size=1,
            device=args.device,
            config=cfg,
            ws=ws,
        ).to(args.device)
    else:
        raise ValueError(f"Unsupported checkpoint kind: {args.kind}")

    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.Linear)):
            module.weight.data = module.weight.data.bfloat16()
    for attr in ("attn_gate_bank", "ve_gate_bank"):
        if hasattr(model, attr):
            getattr(model, attr).data = getattr(model, attr).data.bfloat16()

    missing, unexpected = model.load_state_dict(model_data, strict=not args.non_strict)
    if args.non_strict:
        print(f"Non-strict load: missing={missing}, unexpected={unexpected}")
    replay_yarn_to_final(model)
    model.eval()
    return model, meta_data


def run_checkpoint(args: argparse.Namespace) -> Path:
    import lm_eval

    from evaluation.wrapper import EvalLM
    from tokenizer import get_tokenizer

    model, meta_data = load_checkpoint_model(args)
    tokenizer = get_tokenizer(args.tokenizer_from)
    lm = EvalLM(
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        max_seq_len=args.max_seq_len,
    )

    print(f"Running checkpoint eval: kind={args.kind}, step={args.step}")
    print(f"Tasks: {parse_tasks(args.tasks)}")
    results = lm_eval.simple_evaluate(
        model=lm,
        **eval_kwargs(args),
    )
    if results is None:
        raise RuntimeError("lm_eval.simple_evaluate returned None")

    payload = dict(results)
    payload["_entrypoint"] = common_metadata(args, "checkpoint")
    payload["_entrypoint"]["checkpoint_dir"] = str(checkpoint_dir_from_args(args))
    payload["_entrypoint"]["checkpoint_meta"] = sanitize_json(meta_data)

    path = output_path(args, ".json")
    write_json(path, payload)
    print(f"Saved eval results: {path}")
    return path


def load_results(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return load_results_from_payload(payload)


def looks_like_task_results(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    for value in payload.values():
        if not isinstance(value, dict):
            continue
        if any(isinstance(key, str) and key.endswith(",none") for key in value):
            return True
    return False


def load_results_from_payload(payload: Any) -> dict[str, Any]:
    if looks_like_task_results(payload):
        return payload
    if isinstance(payload, dict) and "lm_eval" in payload:
        return load_results_from_payload(payload["lm_eval"])
    if isinstance(payload, dict) and "results" in payload and isinstance(payload["results"], dict):
        return load_results_from_payload(payload["results"])
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Cannot extract lm_eval results from {type(payload)}")


def compare_lm_eval(name_a, res_a, name_b, res_b, digits=4):
    rows = []

    for task in sorted(set(res_a) & set(res_b)):
        metric_keys = sorted(
            k for k in res_a[task]
            if k.endswith(",none") and not k.endswith("_stderr,none")
        )

        for key in metric_keys:
            stderr_key = key.replace(",none", "_stderr,none")

            if key not in res_b[task]:
                continue
            if stderr_key not in res_a[task] or stderr_key not in res_b[task]:
                continue

            a = res_a[task][key]
            b = res_b[task][key]
            se_a = res_a[task][stderr_key]
            se_b = res_b[task][stderr_key]

            diff = a - b
            combined_se = math.sqrt(se_a ** 2 + se_b ** 2)
            z = diff / combined_se if combined_se > 0 else float("nan")

            if diff > 0:
                winner = name_a
            elif diff < 0:
                winner = name_b
            else:
                winner = "equal"

            metric = key.replace(",none", "")
            rows.append((task, metric, a, b, diff, z, winner))

    print()
    print(f"A = {name_a}")
    print(f"B = {name_b}")
    print()

    header = f"{'task':<12} {'metric':<9} {'A':>8} {'B':>8} {'diff':>9} {'z':>7}  winner"
    print(header)
    print("-" * len(header))

    for task, metric, a, b, diff, z, winner in rows:
        print(
            f"{task:<12} "
            f"{metric:<9} "
            f"{a:>{8}.{digits}f} "
            f"{b:>{8}.{digits}f} "
            f"{diff:>{+9}.{digits}f} "
            f"{z:>{+7}.2f}  "
            f"{winner}"
        )
    print('avg')


def run_compare(args: argparse.Namespace) -> Path:
    res_a = load_results(args.a)
    res_b = load_results(args.b)

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        compare_lm_eval(args.name_a, res_a, args.name_b, res_b, args.digits)
    text = buffer.getvalue()
    print(text, end="")

    path = output_path(args, "_compare.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Saved comparison: {path}")
    return path


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tasks", default=DEFAULT_TASKS, help="Comma-separated lm-eval task names.")
    parser.add_argument("--device", default="cuda:0", help="Torch device inside the current CUDA_VISIBLE_DEVICES mask.")
    parser.add_argument("--batch-size", default=None, help="lm-eval batch_size, e.g. auto, 1, 4.")
    parser.add_argument("--max-batch-size", type=none_or_int, default=None)
    parser.add_argument("--num-fewshot", type=none_or_int, default=None)
    parser.add_argument("--limit", type=none_or_limit, default=None)
    parser.add_argument("--bootstrap-iters", type=int, default=100000)
    parser.add_argument("--use-cache", default=None)
    parser.add_argument("--cache-requests", action="store_true")
    parser.add_argument("--rewrite-requests-cache", action="store_true")
    parser.add_argument("--delete-requests-cache", action="store_true")
    parser.add_argument("--log-samples", action="store_true")
    parser.add_argument("--confirm-run-unsafe-code", action="store_true")
    parser.add_argument("--apply-chat-template", action="store_true",
                        help="Format prompts with the tokenizer chat template (instruct eval).")
    parser.add_argument("--output-dir", default=os.environ.get("OUT_DIR", str(PROJECT_DIR / "eval_results")))
    parser.add_argument("--output", default=None)
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stable entrypoints for local lm-evaluation-harness runs.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    hf = subparsers.add_parser("hf", help="Evaluate a Hugging Face model through lm-eval model=hf.")
    add_eval_args(hf)
    hf.add_argument("--pretrained", default="gpt2-medium")
    hf.add_argument("--revision", default=None)
    hf.add_argument("--trust-remote-code", action="store_true")
    hf.add_argument("--model-args", default=None, help="Raw lm-eval model_args string. Overrides --pretrained/--revision.")
    hf.set_defaults(func=run_hf)

    ckpt = subparsers.add_parser("checkpoint", help="Evaluate a local base/MoE checkpoint through EvalLM.")
    add_eval_args(ckpt)
    ckpt.add_argument("--kind", choices=["base", "h", "moe_h", "et", "moe_et"], default="et")
    ckpt.add_argument("--step", type=int, required=True)
    ckpt.add_argument("--checkpoint-name", default=None, help="Directory name under base_checkpoints.")
    ckpt.add_argument("--checkpoint-dir", default=None, help="Direct checkpoint directory containing model_*.pt/meta_*.pt.")
    ckpt.add_argument("--checkpoint-root", default=None, help="Root that contains checkpoint-name; defaults to ./base_checkpoints.")
    ckpt.add_argument("--tokenizer-from", default="pretrained")
    ckpt.add_argument("--max-seq-len", type=int, default=2048)
    ckpt.add_argument("--model-seq-len", type=int, default=None)
    ckpt.add_argument("--non-strict", action="store_true")
    ckpt.add_argument("--no-strip-orig-mod", dest="strip_orig_mod", action="store_false")
    ckpt.set_defaults(func=run_checkpoint, strip_orig_mod=True)

    expanded = subparsers.add_parser("expanded", help="Evaluate checkpoint on the expanded task set (DROP, OpenbookQA, squadV2, TriviaQA, MMLU, HumanEval).")
    add_eval_args(expanded)
    expanded.add_argument("--kind", choices=["base", "h", "moe_h", "et", "moe_et"], default="et")
    expanded.add_argument("--step", type=int, required=True)
    expanded.add_argument("--checkpoint-name", default=None, help="Directory name under base_checkpoints.")
    expanded.add_argument("--checkpoint-dir", default=None, help="Direct checkpoint directory containing model_*.pt/meta_*.pt.")
    expanded.add_argument("--checkpoint-root", default=None, help="Root that contains checkpoint-name; defaults to ./base_checkpoints.")
    expanded.add_argument("--tokenizer-from", default="pretrained")
    expanded.add_argument("--max-seq-len", type=int, default=2048)
    expanded.add_argument("--model-seq-len", type=int, default=None)
    expanded.add_argument("--non-strict", action="store_true")
    expanded.add_argument("--no-strip-orig-mod", dest="strip_orig_mod", action="store_false")
    expanded.set_defaults(tasks=EXPANDED_TASKS, func=run_checkpoint, strip_orig_mod=True, confirm_run_unsafe_code=True)

    cmp_parser = subparsers.add_parser("compare", help="Compare two saved lm-eval JSON files.")
    cmp_parser.add_argument("--a", required=True)
    cmp_parser.add_argument("--b", required=True)
    cmp_parser.add_argument("--name-a", default="A")
    cmp_parser.add_argument("--name-b", default="B")
    cmp_parser.add_argument("--digits", type=int, default=4)
    cmp_parser.add_argument("--output-dir", default=os.environ.get("OUT_DIR", str(PROJECT_DIR / "eval_results")))
    cmp_parser.add_argument("--output", default=None)
    cmp_parser.add_argument("--run-id", default=os.environ.get("RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S"))
    cmp_parser.set_defaults(func=run_compare)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
