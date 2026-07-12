#!/usr/bin/env python3
import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from dataset import DATA_DIR, TEXT_COLUMN, get_corpus_specs
from dataset import _split_parquet_paths
from tokenizer import get_tokenizer


def count_paths(paths, tokenizer, text_column, batch_size, threads, prepend_bos, progress_prefix):
    bos = tokenizer.get_bos_token_id() if prepend_bos else None
    docs = 0
    tokens = 0
    row_groups = 0
    started = time.monotonic()

    for path_idx, path in enumerate(paths, start=1):
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            row_groups += 1
            table = pf.read_row_group(rg_idx, columns=[text_column])
            texts = table.column(text_column).to_pylist()
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                token_lists = tokenizer.encode(batch, prepend=bos, num_threads=threads)
                docs += len(token_lists)
                tokens += sum(len(ids) for ids in token_lists)

        elapsed = max(time.monotonic() - started, 1e-6)
        print(
            f"{progress_prefix} file {path_idx}/{len(paths)} "
            f"docs={docs:,} tokens={tokens:,} tok/s={tokens / elapsed:,.0f}",
            file=sys.stderr,
        )

    return {"docs": docs, "tokens": tokens, "row_groups": row_groups}


def main():
    parser = argparse.ArgumentParser(
        description="Count tokens in prepared corpus parquet files using the training tokenizer path."
    )
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--paths", nargs="*", help="Optional explicit parquet files to count instead of corpus layout.")
    parser.add_argument("--text-column", default=TEXT_COLUMN)
    parser.add_argument("--tokenizer-from", default="pretrained")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--no-bos", action="store_true", help="Do not prepend BOS per document.")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    tokenizer = get_tokenizer(args.tokenizer_from)
    prepend_bos = not args.no_bos

    rows = []
    total_docs = 0
    total_tokens = 0
    total_row_groups = 0

    if args.paths:
        explicit_paths = [str(Path(path).expanduser()) for path in args.paths]
        stats = count_paths(
            paths=explicit_paths,
            tokenizer=tokenizer,
            text_column=args.text_column,
            batch_size=args.batch_size,
            threads=args.threads,
            prepend_bos=prepend_bos,
            progress_prefix="explicit",
        )
        rows.append(
            {
                "corpus": "explicit_paths",
                "ratio": 100.0,
                "parquets": len(explicit_paths),
                **stats,
            }
        )
        total_docs += stats["docs"]
        total_tokens += stats["tokens"]
        total_row_groups += stats["row_groups"]

    for spec in (() if args.paths else get_corpus_specs()):
        root_dir = data_dir / spec.local_subdir
        paths = _split_parquet_paths(root_dir, args.split)
        if not paths:
            if args.allow_missing:
                print(f"{spec.name}: missing {root_dir}", file=sys.stderr)
                continue
            raise FileNotFoundError(f"Missing {args.split} parquet files for {spec.name}: {root_dir}")

        stats = count_paths(
            paths=paths,
            tokenizer=tokenizer,
            text_column=args.text_column,
            batch_size=args.batch_size,
            threads=args.threads,
            prepend_bos=prepend_bos,
            progress_prefix=spec.name,
        )
        row = {
            "corpus": spec.name,
            "ratio": spec.ratio,
            "parquets": len(paths),
            **stats,
        }
        rows.append(row)
        total_docs += stats["docs"]
        total_tokens += stats["tokens"]
        total_row_groups += stats["row_groups"]

    for row in rows:
        row["token_share_pct"] = 100.0 * row["tokens"] / total_tokens if total_tokens else 0.0
        row["avg_tokens_per_doc"] = row["tokens"] / row["docs"] if row["docs"] else 0.0

    result = {
        "data_dir": str(data_dir),
        "split": args.split,
        "tokenizer_from": args.tokenizer_from,
        "prepend_bos": prepend_bos,
        "total_docs": total_docs,
        "total_tokens": total_tokens,
        "total_row_groups": total_row_groups,
        "corpora": rows,
    }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"data_dir: {data_dir}")
    print(f"split: {args.split}")
    print(f"tokenizer_from: {args.tokenizer_from}")
    print(f"prepend_bos: {prepend_bos}")
    print(f"total_docs: {total_docs:,}")
    print(f"total_tokens: {total_tokens:,}")
    print()
    for row in rows:
        print(
            f"{row['corpus']:48} "
            f"docs={row['docs']:10,} "
            f"tokens={row['tokens']:14,} "
            f"share={row['token_share_pct']:6.2f}% "
            f"avg_doc={row['avg_tokens_per_doc']:8.1f} "
            f"parquets={row['parquets']}"
        )


if __name__ == "__main__":
    main()
