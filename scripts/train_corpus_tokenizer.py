#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from dataset import DATA_DIR, TEXT_COLUMN, get_corpus_specs
from dataset import _split_parquet_paths
from tokenizer import REQUIRED_SPECIAL_TOKENS, SPECIAL_TOKENS, RustBPETokenizer


GB = 10**9
UTF8_TRUNCATION_TOLERANCE_BYTES = 4
DEFAULT_GROUP_BUDGETS = (
    ("fineweb2_hq_rus_Cyrl", ("fineweb2_hq_rus_Cyrl",), 1 * GB),
    ("dolmino_cranecode", ("dolmino_cranecode",), 5 * GB),
    ("nemotron_math", ("nemotron_cc_math_4plus", "nemotron_cc_math_4plus_MIND"), 2 * GB),
    ("finephrase", ("finephrase_",), 4 * GB),
    ("dclm_edu_score3", ("dclm_edu_score3",), 4 * GB),
    ("smoltalk_sft", ("smoltalk2_sft_no_openthoughts3_think",), 1 * GB),
    ("smoltalk_mid", ("smoltalk2_mid_",), 2 * GB),
)

SPECIAL_LITERAL_RE = re.compile(
    "|".join(re.escape(token) for token in sorted(REQUIRED_SPECIAL_TOKENS, key=len, reverse=True))
    + r"|<\|reserved_special_\d+\|>"
)


@dataclass(frozen=True)
class SourceBudget:
    group: str
    corpus: str
    bytes: int


def format_bytes(num_bytes: int) -> str:
    for suffix, multiplier in (("T", 10**12), ("G", 10**9), ("M", 10**6), ("K", 10**3)):
        if num_bytes >= multiplier and num_bytes % multiplier == 0:
            return f"{num_bytes // multiplier}{suffix}"
    return str(num_bytes)


def truncate_utf8(text: str, max_bytes: int) -> str:
    data = text.encode("utf-8")[:max_bytes]
    while data:
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            data = data[:exc.start]
    return ""


def clean_special_literals(text: str) -> str:
    return SPECIAL_LITERAL_RE.sub(" ", text)


def resolve_group_members(spec_names: set[str], patterns: tuple[str, ...]) -> list[str]:
    members: list[str] = []
    for pattern in patterns:
        if pattern in spec_names:
            members.append(pattern)
            continue

        prefix_members = sorted(name for name in spec_names if name.startswith(pattern))
        if prefix_members:
            members.extend(prefix_members)
            continue

        raise KeyError(f"Could not resolve corpus pattern {pattern!r}")

    seen = set()
    deduped = []
    for name in members:
        if name not in seen:
            seen.add(name)
            deduped.append(name)
    return deduped


def build_default_source_budgets() -> list[SourceBudget]:
    specs = get_corpus_specs()
    spec_names = {spec.name for spec in specs}
    budgets: list[SourceBudget] = []

    for group_name, patterns, group_budget in DEFAULT_GROUP_BUDGETS:
        members = resolve_group_members(spec_names, patterns)
        base = group_budget // len(members)
        remainder = group_budget % len(members)
        for idx, corpus in enumerate(members):
            budgets.append(
                SourceBudget(
                    group=group_name,
                    corpus=corpus,
                    bytes=base + (1 if idx < remainder else 0),
                )
            )
    return budgets


def iter_parquet_texts(paths: tuple[str, ...], text_column: str):
    for path in paths:
        pf = pq.ParquetFile(path)
        for row_group_idx in range(pf.num_row_groups):
            table = pf.read_row_group(row_group_idx, columns=[text_column])
            for text in table.column(text_column).to_pylist():
                if text:
                    yield str(text)


def iter_budgeted_texts(data_dir: Path, split: str, text_column: str, strip_special_literals: bool):
    spec_by_name = {spec.name: spec for spec in get_corpus_specs()}
    budgets = build_default_source_budgets()
    total_target = sum(item.bytes for item in budgets)
    total_seen = 0

    for item in budgets:
        spec = spec_by_name[item.corpus]
        paths = _split_parquet_paths(data_dir / spec.local_subdir, split)
        if not paths:
            raise FileNotFoundError(f"Missing {split} parquet files for {item.corpus}: {data_dir / spec.local_subdir}")

        started = time.monotonic()
        source_seen = 0
        docs = 0
        print(
            f"[{item.group}/{item.corpus}] target_bytes={item.bytes:,} "
            f"parquets={len(paths)}",
            flush=True,
        )

        for text in iter_parquet_texts(paths, text_column):
            if strip_special_literals:
                text = clean_special_literals(text)
            if not text:
                continue

            encoded_len = len(text.encode("utf-8"))
            remaining = item.bytes - source_seen
            if encoded_len > remaining:
                text = truncate_utf8(text, remaining)
                if text:
                    emitted = len(text.encode("utf-8"))
                    source_seen += emitted
                    total_seen += emitted
                    docs += 1
                    yield text
                break

            source_seen += encoded_len
            total_seen += encoded_len
            docs += 1
            yield text

            if docs % 10_000 == 0:
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"[{item.group}/{item.corpus}] docs={docs:,} "
                    f"bytes={source_seen:,}/{item.bytes:,} "
                    f"total={total_seen:,}/{total_target:,} "
                    f"MB/s={source_seen / elapsed / 1e6:,.1f}",
                    flush=True,
                )

            if source_seen >= item.bytes:
                break

        elapsed = max(time.monotonic() - started, 1e-6)
        if source_seen + UTF8_TRUNCATION_TOLERANCE_BYTES < item.bytes:
            raise RuntimeError(
                f"{item.corpus} only provided {source_seen:,} bytes for requested {item.bytes:,}"
            )
        print(
            f"[{item.group}/{item.corpus}] done docs={docs:,} "
            f"bytes={source_seen:,} MB/s={source_seen / elapsed / 1e6:,.1f}",
            flush=True,
        )


def write_metadata(output_dir: Path, args: argparse.Namespace, elapsed: float):
    budgets = build_default_source_budgets()
    meta = {
        "vocab_size": args.vocab_size,
        "base_merge_vocab_size": args.vocab_size - len(SPECIAL_TOKENS),
        "special_tokens": SPECIAL_TOKENS,
        "required_special_tokens": REQUIRED_SPECIAL_TOKENS,
        "special_token_count": len(SPECIAL_TOKENS),
        "strip_special_literals": not args.keep_special_token_literals,
        "data_dir": str(Path(args.data_dir).expanduser()),
        "split": args.split,
        "text_column": args.text_column,
        "total_train_bytes": sum(item.bytes for item in budgets),
        "elapsed_seconds": elapsed,
        "source_budgets": [
            {
                "group": item.group,
                "corpus": item.corpus,
                "bytes": item.bytes,
                "human": format_bytes(item.bytes),
            }
            for item in budgets
        ],
    }
    with open(output_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Train a RustBPE/tiktoken tokenizer from the prepared corpus mix.")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--text-column", default=TEXT_COLUMN)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "tokenizer_json" / "corpus_mix_19G_vocab32768",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-special-token-literals",
        action="store_true",
        help="Keep literal strings such as <think> in training text instead of stripping them before BPE training.",
    )
    args = parser.parse_args()

    if args.vocab_size <= len(SPECIAL_TOKENS) + 256:
        raise ValueError(
            f"--vocab-size must leave at least 256 ordinary byte tokens after {len(SPECIAL_TOKENS)} specials"
        )

    output_dir = args.output_dir.expanduser()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir).expanduser()
    budgets = build_default_source_budgets()
    print(f"data_dir: {data_dir}")
    print(f"split: {args.split}")
    print(f"output_dir: {output_dir}")
    print(f"vocab_size: {args.vocab_size:,}")
    print(f"required_special_tokens: {len(REQUIRED_SPECIAL_TOKENS)}")
    print(f"padded_special_tokens: {len(SPECIAL_TOKENS)}")
    print(f"ordinary_vocab_trained_by_rustbpe: {args.vocab_size - len(SPECIAL_TOKENS):,}")
    print(f"strip_special_literals: {not args.keep_special_token_literals}")
    print(f"total_train_bytes: {sum(item.bytes for item in budgets):,}")
    for item in budgets:
        print(f"  {item.group}/{item.corpus}: {item.bytes:,} bytes")

    started = time.monotonic()
    text_iter = iter_budgeted_texts(
        data_dir=data_dir,
        split=args.split,
        text_column=args.text_column,
        strip_special_literals=not args.keep_special_token_literals,
    )
    tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != args.vocab_size:
        raise RuntimeError(f"Tokenizer vocab_size={vocab_size:,}, expected {args.vocab_size:,}")

    tokenizer.save(output_dir)
    elapsed = time.monotonic() - started
    write_metadata(output_dir, args, elapsed)
    print(f"done: {output_dir}")
    print(f"elapsed_seconds: {elapsed:.1f}")
    print(f"vocab_size: {vocab_size:,}")


if __name__ == "__main__":
    main()
