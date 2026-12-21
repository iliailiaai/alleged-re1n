#!/usr/bin/env python3
"""SFT (instruct-model) evaluation protocol.

Evaluates a list of instruct models (HF repos and/or local SFT checkpoints) on:
  1. lm-evaluation-harness tasks with the tokenizer chat template (incl. ifeval),
  2. MT-Bench (2-turn answers judged through OpenRouter),
  3. AlpacaEval 2 (outputs judged through OpenRouter).

Results land in eval_results/sft/<run_id>_<tag>.json; see scripts/eval_print_all.py --sft.

Model list: base_data/bench_data/instruct_models.yaml (or --config).

Judge: OpenRouter API (OPENROUTER_API_KEY) with JUDGE_MODEL (default
nvidia/nemotron-3-ultra). OpenRouter is flaky, so all judge calls retry hard.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a .env file (does not override existing env vars)."""
    env_path = path or (PROJECT_DIR / ".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv()

HARNESS_DIR = PROJECT_DIR / "lm-evaluation-harness"
BENCH_DATA_DIR = PROJECT_DIR / "base_data" / "bench_data"
ALPACA_JUDGE_PROMPT = BENCH_DATA_DIR / "alpaca_judge" / "prompt.txt"
DEFAULT_MODELS_CONFIG = BENCH_DATA_DIR / "instruct_models.yaml"

OPENROUTER_BASE = os.environ.get("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
DEFAULT_JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "nvidia/nemotron-3-ultra")

MT_BENCH_QUESTIONS_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
MT_BENCH_JUDGE_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/judge_prompts.jsonl"
ALPACA_EVAL_URL = "https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/alpaca_eval/alpaca_eval_data/alpaca_eval.json"
ALPACA_BASELINE_URL = "https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/alpaca_eval/alpaca_eval_data/alpaca_gpt4_baseline.json"

INSTRUCT_TASKS = "hellaswag,winogrande,piqa,boolq,arc_easy,drop,openbookqa,commonsense_qa,squadv2,triviaqa,mmlu,humaneval,ifeval"

if HARNESS_DIR.exists():
    sys.path.insert(0, str(HARNESS_DIR))
sys.path.insert(0, str(PROJECT_DIR))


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
    return str(value)


def sanitize_json(value: Any):
    return json.loads(json.dumps(value, default=json_default, ensure_ascii=False))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(sanitize_json(payload), f, ensure_ascii=False, indent=2)
        f.write("\n")


def download_file(url: str, dest: Path) -> None:
    import urllib.request

    print(f"Downloading {url} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_bench_data() -> None:
    jobs = [
        (MT_BENCH_QUESTIONS_URL, BENCH_DATA_DIR / "mt_bench_question.jsonl"),
        (MT_BENCH_JUDGE_URL, BENCH_DATA_DIR / "mt_bench_judge_prompts.jsonl"),
        (ALPACA_EVAL_URL, BENCH_DATA_DIR / "alpaca_eval.json"),
        (ALPACA_BASELINE_URL, BENCH_DATA_DIR / "alpaca_gpt4_baseline.json"),
    ]
    for url, dest in jobs:
        if not dest.exists():
            download_file(url, dest)


def load_instruct_models(config_path: Path) -> list[dict[str, Any]]:
    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    models = data.get("models") or []
    if not models:
        raise ValueError(f"No models found in config: {config_path}")
    return models


def model_tag(entry: dict[str, Any]) -> str:
    if entry.get("name"):
        return str(entry["name"])
    if entry.get("hf"):
        return str(entry["hf"]).replace("/", "_")
    ckpt = entry.get("checkpoint") or {}
    if ckpt.get("name"):
        return str(ckpt["name"])
    raise ValueError(f"Cannot derive tag for model entry: {entry}")


def model_type(entry: dict[str, Any]) -> str:
    if entry.get("hf"):
        return "hf"
    if entry.get("checkpoint"):
        return "checkpoint"
    raise ValueError(f"Entry must have 'hf' or 'checkpoint': {entry}")


def build_hf_lm(entry: dict[str, Any], args: argparse.Namespace):
    import torch
    from lm_eval.models.huggingface import HFLM

    model_id = entry["hf"]
    revision = entry.get("revision")
    trust_remote_code = bool(entry.get("trust_remote_code", args.trust_remote_code))

    dtype = entry.get("dtype") or args.dtype
    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = "auto"

    kwargs: dict[str, Any] = dict(pretrained=model_id, device=args.device)
    if revision:
        kwargs["revision"] = revision
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    if args.batch_size:
        kwargs["batch_size"] = args.batch_size
    if args.max_batch_size:
        kwargs["max_batch_size"] = args.max_batch_size
    kwargs["dtype"] = torch_dtype

    print(f"Loading HF instruct model: {model_id} (dtype={torch_dtype}, device={args.device})")
    lm = HFLM(**kwargs)
    return lm


def build_checkpoint_lm(entry: dict[str, Any], args: argparse.Namespace):
    from evaluation import harness as eval_harness_entry
    from evaluation.wrapper import EvalLM
    from tokenizer import get_tokenizer

    ckpt = entry["checkpoint"]
    step = ckpt.get("step") or getattr(args, "step", None)
    if not step:
        from training.checkpointing import find_last_step

        ckpt_dir = eval_harness_entry.checkpoint_dir_from_args(
            argparse.Namespace(
                checkpoint_name=ckpt.get("name"),
                checkpoint_dir=ckpt.get("dir"),
                checkpoint_root=ckpt.get("root") or getattr(args, "checkpoint_root", None),
            )
        )
        step = find_last_step(ckpt_dir)
        print(f"Using last available step: {step}")

    ckpt_args = argparse.Namespace(
        checkpoint_name=ckpt.get("name"),
        checkpoint_dir=ckpt.get("dir"),
        checkpoint_root=ckpt.get("root") or getattr(args, "checkpoint_root", None),
        step=step,
        kind=ckpt.get("kind", getattr(args, "kind", "et")),
        device=args.device,
        tokenizer_from=ckpt.get("tokenizer_from", getattr(args, "tokenizer_from", "pretrained")),
        max_seq_len=ckpt.get("max_seq_len", getattr(args, "max_seq_len", 2048)),
        model_seq_len=ckpt.get("model_seq_len", None),
        non_strict=bool(ckpt.get("non_strict", getattr(args, "non_strict", False))),
        strip_orig_mod=bool(ckpt.get("strip_orig_mod", getattr(args, "strip_orig_mod", True))),
    )
    model, meta_data = eval_harness_entry.load_checkpoint_model(ckpt_args)
    tokenizer = get_tokenizer(ckpt_args.tokenizer_from)
    lm = EvalLM(
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        max_seq_len=ckpt_args.max_seq_len,
    )
    return lm, meta_data


def build_lm(entry: dict[str, Any], args: argparse.Namespace):
    if model_type(entry) == "hf":
        return build_hf_lm(entry, args), None
    return build_checkpoint_lm(entry, args)


# ---------------------------------------------------------------------------
# generation helpers
# ---------------------------------------------------------------------------

def generate_chat(
    lm,
    prompts: list[str],
    *,
    max_new_tokens: int = 768,
    temperature: float = 0.7,
    top_p: float = 0.9,
    until: list[str] | None = None,
    eos_token_id: int | None = None,
    batch_size: int = 16,
) -> list[str]:
    """Generate continuations for already-rendered chat prompts via lm.generate_until."""
    from lm_eval.api.instance import Instance

    is_custom = type(lm).__name__ == "EvalLM"
    gen_kwargs: dict[str, Any] = {
        "max_gen_toks": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": True,
        "until": until or [],
    }
    ae_str = ""
    if eos_token_id is None and is_custom:
        tok = lm.tokenizer
        eos_token_id = tok.encode_special("<|assistant_end|>")
        if eos_token_id is None:
            eos_token_id = tok.get_bos_token_id()
        # Boost the assistant-end logit so the model actually stops there.
        if eos_token_id is not None:
            gen_kwargs["logit_bias"] = {eos_token_id: 5.0}
            ae_str = tok.decode([eos_token_id])
    if eos_token_id is not None:
        gen_kwargs["eos_token_id"] = eos_token_id

    requests = [
        Instance("generate_until", doc={}, arguments=(prompt, dict(gen_kwargs)), idx=i)
        for i, prompt in enumerate(prompts)
    ]
    outputs = lm.generate_until(requests, disable_tqdm=False)

    cleaned = []
    for text in outputs:
        text = (text or "").strip()
        if ae_str and text.endswith(ae_str):
            text = text[: -len(ae_str)].rstrip()
        for stop in until or []:
            if stop and text.endswith(stop):
                text = text[: -len(stop)].rstrip()
        cleaned.append(text)
    return cleaned


def render_messages(instruction: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": instruction}]


# ---------------------------------------------------------------------------
# lm-eval harness
# ---------------------------------------------------------------------------

def run_harness(lm, args: argparse.Namespace) -> dict[str, Any]:
    import lm_eval

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"Running harness (chat template) on tasks: {tasks}")
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        device=args.device,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=args.log_samples,
        use_cache=args.use_cache,
        cache_requests=args.cache_requests,
        rewrite_requests_cache=args.rewrite_requests_cache,
        delete_requests_cache=args.delete_requests_cache,
        confirm_run_unsafe_code=args.confirm_run_unsafe_code,
        apply_chat_template=True,
    )
    if results is None:
        raise RuntimeError("lm_eval.simple_evaluate returned None")
    return dict(results["results"])


# ---------------------------------------------------------------------------
# OpenRouter judge
# ---------------------------------------------------------------------------

def judge_model_name(args: argparse.Namespace) -> str:
    return args.judge_model or DEFAULT_JUDGE_MODEL


def get_judge_client(args: argparse.Namespace):
    import openai

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set; required for MT-Bench / AlpacaEval judging.")
    client = openai.OpenAI(
        api_key=api_key,
        base_url=args.judge_base or OPENROUTER_BASE,
        max_retries=0,
    )
    return client


def judge_chat(
    client,
    system_prompt: str,
    user_prompt: str,
    model: str,
    *,
    max_tokens: int = 512,
    temperature: float = 0,
    n_retries: int = 30,
) -> str:
    """Call the judge model with hard retries; OpenRouter can be flaky."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    delay = 2.0
    last_exc: Exception | None = None
    for attempt in range(n_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            sleep = delay * (attempt + 1) * random.uniform(0.7, 1.3)
            print(f"  judge retry {attempt + 1}/{n_retries} after {sleep:.1f}s: {type(exc).__name__}: {exc}")
            time.sleep(sleep)
    raise RuntimeError(f"Judge call failed after {n_retries} retries: {last_exc}")


# ---------------------------------------------------------------------------
# MT-Bench
# ---------------------------------------------------------------------------

def load_mtbench_questions() -> list[dict[str, Any]]:
    questions = []
    with (BENCH_DATA_DIR / "mt_bench_question.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def gen_mtbench(lm, args: argparse.Namespace) -> dict[str, Any]:
    questions = load_mtbench_questions()
    if args.n_answers:
        questions = questions[: args.n_answers]

    rows = [
        {
            "question_id": q["question_id"],
            "category": q["category"],
            "turns": list(q["turns"]),
            "answers": [""] * len(q["turns"]),
        }
        for q in questions
    ]
    max_turns = max((len(q["turns"]) for q in questions), default=0)

    for ti in range(max_turns):
        turn_indices: list[int] = []
        turn_prompts: list[str] = []
        for qi, q in enumerate(questions):
            if ti >= len(q["turns"]):
                continue
            messages: list[dict[str, str]] = []
            for prev_ti in range(ti):
                messages.append({"role": "user", "content": q["turns"][prev_ti]})
                messages.append({"role": "assistant", "content": rows[qi]["answers"][prev_ti]})
            messages.append({"role": "user", "content": q["turns"][ti]})
            turn_prompts.append(lm.apply_chat_template(messages, add_generation_prompt=True))
            turn_indices.append(qi)

        outputs = generate_chat(
            lm,
            turn_prompts,
            max_new_tokens=args.mtbench_max_new_tokens,
            temperature=0.7,
            top_p=0.9,
        )
        for qi, text in zip(turn_indices, outputs):
            rows[qi]["answers"][ti] = text
    return {"questions": rows}


def load_mtbench_judge_prompt(name: str) -> dict[str, Any]:
    with (BENCH_DATA_DIR / "mt_bench_judge_prompts.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                if d["name"] == name:
                    return d
    raise ValueError(f"Judge prompt not found: {name}")


def judge_mtbench(gen_data: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    import openai  # noqa: F401  (ensures the SDK is installed)

    client = get_judge_client(args)
    model = judge_model_name(args)

    single = load_mtbench_judge_prompt("single-v1")
    multi = load_mtbench_judge_prompt("single-v1-multi-turn")

    ratings: list[int] = []
    n_judged = 0
    for q in gen_data["questions"]:
        for ti, answer in enumerate(q["answers"]):
            if not answer:
                continue
            if ti == 0:
                system_prompt = single["system_prompt"]
                user_prompt = single["prompt_template"].replace("{question}", q["turns"][ti]).replace("{answer}", answer)
            else:
                system_prompt = multi["system_prompt"]
                user_prompt = (
                    multi["prompt_template"]
                    .replace("{question_1}", q["turns"][0])
                    .replace("{answer_1}", q["answers"][0] or "")
                    .replace("{question_2}", q["turns"][ti])
                    .replace("{answer_2}", answer)
                )
            content = judge_chat(client, system_prompt, user_prompt, model, max_tokens=args.judge_max_tokens)
            m = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", content or "")
            if m:
                rating = float(m.group(1))
                ratings.append(max(1.0, min(10.0, rating)))
                n_judged += 1
            else:
                print(f"  no [[rating]] found for question {q['question_id']} turn {ti}; reply: {str(content)[:120]!r}")

    if not ratings:
        raise RuntimeError("No MT-Bench ratings could be parsed from judge output.")
    score = sum(ratings) / len(ratings)
    print(f"MT-Bench judged {n_judged} turns, avg score = {score:.4f}")
    return {"score,none": score, "n_judged,none": n_judged}


# ---------------------------------------------------------------------------
# AlpacaEval 2
# ---------------------------------------------------------------------------

def load_alpaca_data() -> list[dict[str, Any]]:
    with (BENCH_DATA_DIR / "alpaca_eval.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def gen_alpaca(lm, args: argparse.Namespace) -> dict[str, Any]:
    data = load_alpaca_data()
    if args.max_instances:
        data = data[: args.max_instances]

    rows = []
    prompts = []
    for d in data:
        instruction = d["instruction"]
        if d.get("input"):
            instruction = f"{instruction}\n\n{d['input']}"
        prompt = lm.apply_chat_template(render_messages(instruction), add_generation_prompt=True)
        prompts.append(prompt)
        rows.append({"instruction": instruction, "output": ""})

    outputs = generate_chat(lm, prompts, max_new_tokens=args.alpaca_max_new_tokens, temperature=0.7, top_p=0.9)
    for row, text in zip(rows, outputs):
        row["output"] = text
    return {"instances": rows}


def build_alpaca_annotator_config(judge_model: str, config_dir: Path) -> Path:
    """Write an alpaca_eval annotator config dir and return its path.

    alpaca_eval requires ``annotators_config`` to be a path to a directory
    containing ``configs.yaml`` (a raw dict is not accepted by this version).
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "nemotron_openrouter": {
            "prompt_template": str(ALPACA_JUDGE_PROMPT.resolve()),
            "fn_completions": "openai_completions",
            "completions_kwargs": {
                "model_name": judge_model,
                "max_tokens": 1024,
                "temperature": 0,
            },
            "fn_completion_parser": "regex_parser",
            "completion_parser_kwargs": {
                "outputs_to_match": {
                    1: r"(?:^|\n) ?Output \(a\)",
                    2: r"(?:^|\n) ?Output \(b\)",
                }
            },
            "batch_size": 1,
        }
    }
    import yaml

    with (config_dir / "configs.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return config_dir


def patch_alpaca_eval_pandas3() -> None:
    """Make alpaca_eval's length-controlled winrate work under pandas >= 2.1.

    ``make_dmatrix_for_model`` assigns the label column back to a patsy design
    matrix whose row index is positional; under pandas >= 2.1 this raises
    "cannot reindex on an axis with duplicate labels" because the input index
    is not unique. Resetting the index first fixes it.
    """
    from alpaca_eval.metrics import glm_winrate

    if getattr(glm_winrate, "_eval_instruct_patched", False):
        return
    _orig = glm_winrate.make_dmatrix_for_model

    def _patched(df_train, df_test, formula, col_y_true="preference"):
        return _orig(
            df_train.reset_index(drop=True),
            df_test.reset_index(drop=True),
            formula,
            col_y_true,
        )

    glm_winrate.make_dmatrix_for_model = _patched
    glm_winrate._eval_instruct_patched = True
    import alpaca_eval.metrics as metrics

    metrics.make_dmatrix_for_model = _patched


def judge_alpaca(gen_data: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    import pandas as pd
    from alpaca_eval.annotators.pairwise_evaluator import PairwiseAnnotator
    from alpaca_eval.metrics.glm_winrate import (
        get_length_controlled_winrate,
        get_winrate,
    )

    patch_alpaca_eval_pandas3()

    os.environ["OPENAI_API_BASE"] = args.judge_base or OPENROUTER_BASE
    if "OPENROUTER_API_KEY" in os.environ:
        os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    os.environ.setdefault("OPENAI_MAX_CONCURRENCY", "2")

    with (BENCH_DATA_DIR / "alpaca_gpt4_baseline.json").open("r", encoding="utf-8") as f:
        baseline = json.load(f)

    baseline_name = "gpt4_baseline"
    model_df = [
        {"generator": args.tag, "instruction": r["instruction"], "output": r["output"]}
        for r in gen_data["instances"]
    ]
    ref_df = [
        {"generator": baseline_name, "instruction": r["instruction"], "output": r["output"]}
        for r in baseline
    ]

    judge_model = judge_model_name(args)
    att_dir = Path(getattr(args, "attachments_dir", None) or PROJECT_DIR).expanduser().resolve()
    config_dir = build_alpaca_annotator_config(judge_model, att_dir / "alpaca_judge")

    annotations = None
    for attempt in range(4):
        annotator = PairwiseAnnotator(annotators_config=config_dir)
        annotations = pd.DataFrame(
            annotator.annotate_head2head(
                outputs_1=ref_df,
                outputs_2=model_df,
                keys_to_merge=["instruction"],
            )
        )
        n_missing = int(annotations["preference"].isna().sum())
        print(f"AlpacaEval judge attempt {attempt}: {len(annotations)} pairs, {n_missing} missing")
        if n_missing == 0:
            break
        time.sleep(3 * (attempt + 1))

    annotations = annotations[annotations["preference"].notna()].copy()
    if annotations.empty:
        raise RuntimeError("No AlpacaEval annotations could be parsed from judge output.")

    try:
        metrics = get_length_controlled_winrate(annotations, save_weights_dir=None)
        win_rate = float(metrics["win_rate"]) / 100.0
        lc_win_rate = float(metrics["length_controlled_winrate"]) / 100.0
        n_total = int(metrics["n_total"])
        print(f"AlpacaEval2: win_rate={win_rate:.4f} lc_win_rate={lc_win_rate:.4f} n={n_total}")
        return {
            "win_rate,none": win_rate,
            "lc_win_rate,none": lc_win_rate,
            "n_total,none": n_total,
        }
    except Exception as exc:
        # Length-controlled winrate uses a precomputed regularization dataset
        # (df_gamed.csv) and can fail with tiny smoke samples (<~10 instances)
        # due to dimension mismatches in the design matrix. Fall back to raw winrate.
        print(f"  length-controlled winrate failed ({type(exc).__name__}: {exc}); falling back to raw winrate")
        metrics = get_winrate(annotations)
        win_rate = float(metrics["win_rate"]) / 100.0
        n_total = int(metrics["n_total"])
        print(f"AlpacaEval2: win_rate={win_rate:.4f} n={n_total} (no LC fallback)")
        return {
            "win_rate,none": win_rate,
            "lc_win_rate,none": None,
            "n_total,none": n_total,
        }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

def entrypoint_metadata(args: argparse.Namespace, tag: str, mtype: str) -> dict[str, Any]:
    return {
        "mode": mtype,
        "tag": tag,
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cwd": os.getcwd(),
        "python": sys.executable,
        "argv": sys.argv,
        "args": vars(args),
        "judge_model": judge_model_name(args),
        "judge_base": args.judge_base or OPENROUTER_BASE,
        "meta": {
            "harness": args.harness,
            "mtbench": args.mtbench,
            "alpaca": args.alpaca,
        },
    }


def load_partial(partial_dir: Path, tag: str, step: str) -> dict[str, Any] | None:
    path = partial_dir / f"{tag}_{step}.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_partial(partial_dir: Path, tag: str, step: str, payload: dict[str, Any]) -> None:
    write_json(partial_dir / f"{tag}_{step}.json", payload)


def evaluate_one(entry: dict[str, Any], args: argparse.Namespace) -> Path | None:
    tag = model_tag(entry)
    mtype = model_type(entry)
    args.tag = tag
    sft_dir = Path(getattr(args, "sft_dir", None) or args.output_dir).expanduser().resolve()
    sft_dir.mkdir(parents=True, exist_ok=True)
    combined = sft_dir / f"{args.run_id}_{tag}.json"
    if args.skip_existing and combined.exists():
        print(f"Skipping {tag}: {combined} already exists")
        return combined

    partial_dir = sft_dir / ".partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    if args.harness:
        steps.append("harness")
    if args.mtbench:
        steps.append("mtbench")
    if args.alpaca:
        steps.append("alpaca")

    results: dict[str, Any] = {}

    lm, meta_data = None, None
    if args.redo or any(load_partial(partial_dir, tag, s) is None for s in steps):
        print(f"Building model for {tag} ...")
        lm, meta_data = build_lm(entry, args)

    for step in steps:
        partial = load_partial(partial_dir, tag, step)
        if partial is not None and not args.redo:
            print(f"[{tag}] reusing cached {step} results")
            results.update(partial["results"])
            continue

        print(f"[{tag}] running {step} ...")
        if step == "harness":
            task_results = run_harness(lm, args)
            payload = {"results": task_results}
        elif step == "mtbench":
            gen = gen_mtbench(lm, args)
            gen_path = partial_dir / f"{tag}_mtbench_gen.json"
            write_json(gen_path, gen)
            payload = {"results": {"mtbench": judge_mtbench(gen, args)}}
        elif step == "alpaca":
            gen = gen_alpaca(lm, args)
            gen_path = partial_dir / f"{tag}_alpaca_gen.json"
            write_json(gen_path, gen)
            payload = {"results": {"alpaca_eval_2": judge_alpaca(gen, args)}}
        else:
            raise ValueError(f"Unknown step: {step}")

        save_partial(partial_dir, tag, step, payload)
        results.update(payload["results"])

    payload = {"results": dict(results)}
    payload["_entrypoint"] = entrypoint_metadata(args, tag, mtype)
    if meta_data is not None:
        payload["_entrypoint"]["checkpoint_meta"] = sanitize_json(meta_data)

    write_json(combined, payload)
    print(f"[{tag}] saved: {combined}")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT (instruct-model) evaluation protocol.")
    parser.add_argument("--config", default=str(DEFAULT_MODELS_CONFIG))
    parser.add_argument("--model", default=None, help="Comma-separated subset of model names/tags to evaluate.")

    parser.add_argument("--tasks", default=INSTRUCT_TASKS, help="Comma-separated lm-eval task names.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", default=None)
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

    parser.add_argument("--harness", action="store_true")
    parser.add_argument("--mtbench", action="store_true")
    parser.add_argument("--alpaca", action="store_true")
    parser.add_argument("--no-harness", dest="harness", action="store_false")
    parser.add_argument("--no-mtbench", dest="mtbench", action="store_false")
    parser.add_argument("--no-alpaca", dest="alpaca", action="store_false")

    parser.add_argument("--n-answers", type=none_or_int, default=None, help="MT-Bench questions to evaluate (default: all 80).")
    parser.add_argument("--max-instances", type=none_or_int, default=None, help="AlpacaEval instances (default: all 805).")
    parser.add_argument("--mtbench-max-new-tokens", type=int, default=1024)
    parser.add_argument("--alpaca-max-new-tokens", type=int, default=512)
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-base", default=None)

    parser.add_argument("--checkpoint-root", default=None)
    parser.add_argument("--tokenizer-from", default="pretrained")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--kind", default="et")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--non-strict", action="store_true")
    parser.add_argument("--strip-orig-mod", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16"])

    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "eval_results" / "sft"))
    parser.add_argument("--attachments-dir", default=None)
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--redo", action="store_true", help="Recompute steps even if a cached partial exists.")

    args = parser.parse_args()

    if not (args.harness or args.mtbench or args.alpaca):
        args.harness = True
        args.mtbench = True
        args.alpaca = True

    args.sft_dir = Path(args.output_dir).expanduser().resolve()
    args.sft_dir.mkdir(parents=True, exist_ok=True)

    if args.attachments_dir:
        args.attachments_dir = Path(args.attachments_dir).expanduser().resolve()
    else:
        args.attachments_dir = PROJECT_DIR / "eval_results" / "sft_attachments" / args.run_id
    args.attachments_dir.mkdir(parents=True, exist_ok=True)

    ensure_bench_data()
    config_path = Path(args.config).expanduser().resolve()
    models = load_instruct_models(config_path)
    if args.model:
        wanted = {t.strip() for t in args.model.split(",") if t.strip()}
        models = [m for m in models if model_tag(m) in wanted]
        if not models:
            raise ValueError(f"No configured models matched --model {args.model!r}")

    for entry in models:
        args.tag = model_tag(entry)
        try:
            evaluate_one(entry, args)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"ERROR evaluating {model_tag(entry)}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
