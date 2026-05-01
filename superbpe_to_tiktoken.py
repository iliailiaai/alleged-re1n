#!/usr/bin/env python3
"""
Convert a HuggingFace tokenizers ByteLevel BPE tokenizer.json to a tiktoken
Encoding pickle compatible with this repo's RustBPETokenizer.from_directory().

The script is intentionally conservative: it only writes tokenizer.pkl after
parity checks pass.

superbpe/.venv/bin/python superbpe_to_tiktoken.py \
  --tokenizer-dir tokenizer_json/superbpe_olmo2_p99_truncate_5G__extend_ \
  --parquet-path base_data/shard_00000.parquet \
  --parquet-rows 53248 \
  --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Iterable

import tiktoken
from tokenizers import Tokenizer


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-to-unicode map used by ByteLevel BPE tokenizers."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, (chr(n) for n in cs)))


BYTE_DECODER = {v: k for k, v in bytes_to_unicode().items()}


def bytelevel_token_to_bytes(token: str) -> bytes:
    """Decode a ByteLevel vocab token string like 'Ġhello' to b' hello'."""
    try:
        return bytes(BYTE_DECODER[c] for c in token)
    except KeyError as exc:
        bad = exc.args[0]
        raise ValueError(
            f"Token {token!r} contains {bad!r}, which is not in the GPT-2 "
            "ByteLevel alphabet. This tokenizer may not be convertible to tiktoken."
        ) from exc


def find_default_tokenizer_dir(root: Path) -> Path:
    tokenizer_root = root / "tokenizer_json"
    candidates = sorted(p for p in tokenizer_root.glob("*/tokenizer.json") if p.is_file())
    if not candidates:
        raise FileNotFoundError(f"No tokenizer.json found under {tokenizer_root}")
    if len(candidates) > 1:
        formatted = "\n".join(f"  - {p.parent}" for p in candidates)
        raise ValueError(
            "Multiple tokenizer dirs found; pass --tokenizer-dir explicitly:\n"
            f"{formatted}"
        )
    return candidates[0].parent


def find_split_pre_tokenizer(tokenizer_json: dict) -> dict:
    pre_tokenizer = tokenizer_json.get("pre_tokenizer")
    if not pre_tokenizer:
        raise ValueError("tokenizer.json has no pre_tokenizer")

    if pre_tokenizer.get("type") == "Split":
        split = pre_tokenizer
    else:
        split = next(
            (
                p
                for p in pre_tokenizer.get("pretokenizers", [])
                if p.get("type") == "Split"
            ),
            None,
        )
    if split is None:
        raise ValueError("Could not find Split pre-tokenizer regex in tokenizer.json")
    return split


def extract_split_regex(tokenizer_json: dict) -> str:
    split = find_split_pre_tokenizer(tokenizer_json)
    pattern = split.get("pattern")
    if isinstance(pattern, dict) and "Regex" in pattern:
        return pattern["Regex"]
    if isinstance(pattern, str):
        return pattern
    raise ValueError(f"Unsupported Split pattern format: {pattern!r}")


def build_tiktoken_pat_str(tokenizer_json: dict) -> str:
    """Build a tiktoken regex equivalent to the HF Split pre-tokenizer.

    HF Split(behavior="Isolated") keeps both regex matches and unmatched spans.
    tiktoken only encodes regex matches, so for isolated splits we add a
    fallback branch that consumes maximal spans that do not start with the
    Split regex.
    """
    split = find_split_pre_tokenizer(tokenizer_json)
    split_regex = extract_split_regex(tokenizer_json)
    behavior = str(split.get("behavior", "")).lower()
    invert = bool(split.get("invert", False))
    if behavior == "isolated" and not invert:
        return rf"{split_regex}|(?s:(?:(?!{split_regex}).)+)"
    return split_regex


def build_encoding(
    tokenizer_json: dict,
    name: str,
    pat_str: str | None,
    required_special_tokens: list[str] | None = None,
) -> tiktoken.Encoding:
    model = tokenizer_json.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(f"Only BPE tokenizers are supported, got {model.get('type')!r}")

    added_tokens = tokenizer_json.get("added_tokens", [])
    special_tokens = {
        item["content"]: int(item["id"])
        for item in added_tokens
        if "content" in item and "id" in item
    }
    special_contents = set(special_tokens)

    mergeable_ranks: dict[bytes, int] = {}
    skipped_added_in_vocab = []
    for token, token_id in model["vocab"].items():
        if token in special_contents and special_tokens[token] == int(token_id):
            skipped_added_in_vocab.append(token)
            continue
        token_bytes = bytelevel_token_to_bytes(token)
        existing = mergeable_ranks.get(token_bytes)
        if existing is not None and existing != int(token_id):
            raise ValueError(
                f"Duplicate byte token for {token!r}: ids {existing} and {token_id}"
            )
        mergeable_ranks[token_bytes] = int(token_id)

    if required_special_tokens:
        next_id = (
            max(
                [-1]
                + list(mergeable_ranks.values())
                + list(special_tokens.values())
            )
            + 1
        )
        for token in required_special_tokens:
            if token not in special_tokens:
                special_tokens[token] = next_id
                next_id += 1

    if pat_str is None:
        pat_str = build_tiktoken_pat_str(tokenizer_json)

    enc = tiktoken.Encoding(
        name=name,
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )
    return enc


def manual_parity_strings() -> list[str]:
    return [
        "Hello world, this is a small English sentence.",
        "    leading spaces and a tab\tbefore words",
        "line one\nline two\n\nline four",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "Unicode: Привет мир, こんにちは世界, مرحبا بالعالم",
        "Emoji: hello 👋🌍🔥 — math: ∑ᵢ xᵢ² ≈ 3.14159",
        "Punctuation!!! [brackets], {braces}; colon: slash/path -- ok?",
        (
            "A long multiword phrase with repeated structure and enough spaces "
            "to exercise SuperBPE-style multi word merges across ordinary text."
        ),
        "Temperature is 23°C; email placeholder |||EMAIL_ADDRESS|||; IP |||IP_ADDRESS|||",
    ]


def iter_parquet_texts(path: Path, max_rows: int) -> Iterable[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for --parquet-path checks") from exc

    parquet_files: list[Path]
    if path.is_dir():
        parquet_files = sorted(path.glob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No .parquet files found in {path}")
    else:
        parquet_files = [path]

    yielded = 0
    for parquet_file in parquet_files[:1]:
        pf = pq.ParquetFile(parquet_file)
        for row_group in range(pf.num_row_groups):
            table = pf.read_row_group(row_group, columns=["text"])
            for text in table.column("text").to_pylist():
                if text is not None:
                    yield str(text)
                    yielded += 1
                    if yielded >= max_rows:
                        return


def check_parity(
    hf_tokenizer: Tokenizer,
    enc: tiktoken.Encoding,
    samples: Iterable[str],
    label: str,
) -> tuple[int, int]:
    checked = 0
    for checked, text in enumerate(samples, start=1):
        hf_ids = hf_tokenizer.encode(text, add_special_tokens=False).ids
        tk_ids = enc.encode_ordinary(text)
        if hf_ids != tk_ids:
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(hf_ids, tk_ids)) if a != b),
                min(len(hf_ids), len(tk_ids)),
            )
            context_start = max(first_diff - 8, 0)
            context_end = first_diff + 8
            raise AssertionError(
                f"{label} parity failed on sample {checked}\n"
                f"text: {text[:500]!r}\n"
                f"hf len={len(hf_ids)} tk len={len(tk_ids)} first_diff={first_diff}\n"
                f"hf ids[{context_start}:{context_end}]={hf_ids[context_start:context_end]}\n"
                f"tk ids[{context_start}:{context_end}]={tk_ids[context_start:context_end]}"
            )

        decoded = enc.decode(tk_ids)
        if decoded != text:
            raise AssertionError(
                f"{label} tiktoken roundtrip failed on sample {checked}\n"
                f"text:    {text[:500]!r}\n"
                f"decoded: {decoded[:500]!r}"
            )
    return checked, checked


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Directory containing tokenizer.json. Defaults to the only tokenizer_json/*/tokenizer.json.",
    )
    parser.add_argument(
        "--tokenizer-json",
        type=Path,
        default=None,
        help="Explicit tokenizer.json path. Overrides --tokenizer-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output tokenizer.pkl path. Defaults to <tokenizer-dir>/tokenizer.pkl.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="tiktoken encoding name. Defaults to tokenizer directory name.",
    )
    parser.add_argument(
        "--pat-str",
        type=str,
        default=None,
        help="Override tiktoken regex. Defaults to the Split regex in tokenizer.json.",
    )
    parser.add_argument(
        "--parquet-path",
        type=Path,
        default=None,
        help="Optional parquet file or directory for extra parity checks.",
    )
    parser.add_argument(
        "--parquet-rows",
        type=int,
        default=256,
        help="Number of parquet text rows to check when --parquet-path is set.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tokenizer.pkl.",
    )
    parser.add_argument(
        "--required-special-token",
        action="append",
        default=["<|bos|>"],
        help=(
            "Special token to add if missing. Can be passed multiple times. "
            "Defaults to <|bos|> for compatibility with RustBPETokenizer."
        ),
    )
    parser.set_defaults(root=root)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root: Path = args.root

    if args.tokenizer_json is not None:
        tokenizer_json_path = args.tokenizer_json.resolve()
        tokenizer_dir = tokenizer_json_path.parent
    else:
        tokenizer_dir = (
            args.tokenizer_dir.resolve()
            if args.tokenizer_dir is not None
            else find_default_tokenizer_dir(root).resolve()
        )
        tokenizer_json_path = tokenizer_dir / "tokenizer.json"

    if not tokenizer_json_path.exists():
        raise FileNotFoundError(tokenizer_json_path)

    output_path = (
        args.output.resolve()
        if args.output is not None
        else tokenizer_dir / "tokenizer.pkl"
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")

    with tokenizer_json_path.open("r", encoding="utf-8") as f:
        tokenizer_json = json.load(f)

    name = args.name or tokenizer_dir.name
    split_regex = extract_split_regex(tokenizer_json)
    pat_str = args.pat_str or build_tiktoken_pat_str(tokenizer_json)
    print(f"tokenizer_json: {tokenizer_json_path}")
    print(f"output:         {output_path}")
    print(f"encoding name:  {name}")
    print(f"split regex:    {split_regex}")
    print(f"tiktoken regex: {pat_str}")

    hf_tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
    enc = build_encoding(
        tokenizer_json,
        name=name,
        pat_str=pat_str,
        required_special_tokens=args.required_special_token,
    )

    checked, _ = check_parity(hf_tokenizer, enc, manual_parity_strings(), "manual")
    print(f"manual parity:  {checked} samples OK")

    if args.parquet_path is not None:
        parquet_samples = iter_parquet_texts(args.parquet_path.resolve(), args.parquet_rows)
        checked, _ = check_parity(hf_tokenizer, enc, parquet_samples, "parquet")
        print(f"parquet parity: {checked} rows OK")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(enc, f)
    print(f"saved:          {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
