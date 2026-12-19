#!/usr/bin/env python3
"""
Download SFT + preference (DPO) corpora into local parquet files.

Layout (under BASE_DATA_DIR, i.e. ./base_data by default):

    base_data/sft/smol_smoltalk/            HuggingFaceTB/smol-smoltalk (train/test)
        rows whose `source` column contains "openhermes-50k" are dropped,
        since that subset is re-downloaded separately below.
    base_data/sft/smoltalk_openhermes_100k/ HuggingFaceTB/smoltalk / openhermes-100k subset only
    base_data/po/ultramix_dpo_annotated/    aladinDJ/ultramix-DPO-annotated (prompt/chosen/rejected)

Original columns are preserved as-is in the parquet shards.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from data.dataset import DATA_DIR

for logger_name in ("httpx", "httpcore", "huggingface_hub", "datasets"):
    import logging

    logging.getLogger(logger_name).setLevel(logging.WARNING)

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except AttributeError:
    pass


CORPORA = (
    {
        "name": "sft/smol_smoltalk",
        "repo": "HuggingFaceTB/smol-smoltalk",
        "config": None,
        "splits": {"train": "train", "test": "val"},
        "exclude_source": "openhermes-50k",
        "note": (
            "HuggingFaceTB/smol-smoltalk, all splits; rows whose source "
            "column contains 'openhermes-50k' dropped (re-downloaded as "
            "smoltalk/openhermes-100k separately)."
        ),
    },
    {
        "name": "sft/smoltalk_openhermes_100k",
        "repo": "HuggingFaceTB/smoltalk",
        "config": "openhermes-100k",
        "splits": {"train": "train", "test": "val"},
        "note": "HuggingFaceTB/smoltalk, only the openhermes-100k subset.",
    },
    {
        "name": "po/ultramix_dpo_annotated",
        "repo": "aladinDJ/ultramix-DPO-annotated",
        "config": None,
        "splits": {"train": "train"},
        "val_holdout": 2048,
        "note": "aladinDJ/ultramix-DPO-annotated (prompt/chosen/rejected).",
    },
)


def get_hf_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return token.strip() if token else None


def load_dataset_with_optional_token(load_dataset, repo, config, **kwargs):
    hf_token = get_hf_token()
    if hf_token:
        kwargs["token"] = hf_token
    try:
        if config is None:
            return load_dataset(repo, **kwargs)
        return load_dataset(repo, config, **kwargs)
    except TypeError as exc:
        if "token" not in kwargs or "token" not in str(exc):
            raise
        token = kwargs.pop("token")
        kwargs["use_auth_token"] = token
        if config is None:
            return load_dataset(repo, **kwargs)
        return load_dataset(repo, config, **kwargs)


def clean_output_dir(path):
    import shutil

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_shard(path, rows, row_group_size, compression):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, tmp_path, row_group_size=row_group_size, compression=compression)
    tmp_path.replace(path)


def prepare_one(spec, args):
    from datasets import load_dataset

    out_root = Path(args.data_dir) / spec["name"]
    if args.overwrite:
        clean_output_dir(out_root)
    elif out_root.exists() and any(out_root.rglob("*.parquet")):
        raise FileExistsError(
            f"{out_root} already contains parquet files. Pass --overwrite to replace it."
        )

    print(f"Preparing {spec['name']}: {spec['repo']}"
          f"{'/' + spec['config'] if spec['config'] else ''} -> {out_root}")

    start_time = time.monotonic()
    val_holdout = spec.get("val_holdout", 0)
    written = {"train": 0, "val": 0}
    skipped = 0

    def flush_buffers(buffers, counters, shards):
        for target, buffer in buffers.items():
            if not buffer:
                continue
            path = out_root / target / f"shard_{shards[target]:05d}.parquet"
            num = len(buffer)
            write_shard(path, buffer, args.row_group_size, args.compression)
            counters[target] += num
            shards[target] += 1
            print(
                f"[{spec['name']}] wrote {target} {path.name}: docs={num} "
                f"total_{target}_docs={counters[target]}"
            )
            buffer.clear()

    for hf_split, out_split in spec["splits"].items():
        print(f"[{spec['name']}] streaming HF split {hf_split} -> {out_split}/")
        dataset = load_dataset_with_optional_token(
            load_dataset,
            spec["repo"],
            spec["config"],
            split=hf_split,
            streaming=True,
        )

        buffers = {"train": [], "val": []}
        counters = {"train": 0, "val": 0}
        shards = {"train": 0, "val": 0}
        holdout_used = 0
        input_rows = 0

        for row in dataset:
            input_rows += 1
            if args.max_rows is not None and counters["train"] + counters["val"] >= args.max_rows:
                break
            if spec.get("exclude_source") and isinstance(row.get("source"), str) \
                    and spec["exclude_source"] in row["source"]:
                skipped += 1
                continue

            # hold out the first val_holdout valid rows of the train split as val
            target = out_split
            if val_holdout and out_split == "train" and holdout_used < val_holdout:
                target = "val"
                holdout_used += 1

            buffers[target].append(row)
            if len(buffers[target]) >= args.docs_per_shard:
                flush_buffers(buffers, counters, shards)
            if input_rows % 25_000 == 0:
                print(
                    f"[{spec['name']}] progress: input_rows={input_rows} "
                    f"train_docs={counters['train'] + len(buffers['train'])} "
                    f"val_docs={counters['val'] + len(buffers['val'])} "
                    f"skipped={skipped}"
                )
        flush_buffers(buffers, counters, shards)
        for target in ("train", "val"):
            written[target] += counters[target]

    elapsed = max(time.monotonic() - start_time, 1e-6)
    meta = {
        "name": spec["name"],
        "repo": spec["repo"],
        "config": spec["config"],
        "splits": dict(spec["splits"]),
        "val_holdout": val_holdout,
        "exclude_source": spec.get("exclude_source"),
        "note": spec["note"],
        "num_docs": written,
        "skipped_rows": skipped,
        "docs_per_shard": args.docs_per_shard,
        "row_group_size": args.row_group_size,
        "compression": args.compression,
        "elapsed_sec": round(elapsed, 1),
    }
    with open(out_root / "prepare_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Done {spec['name']}: docs={written} skipped={skipped} in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", default=DATA_DIR,
        help="Output base_data directory. Defaults to BASE_DATA_DIR or ./base_data.",
    )
    parser.add_argument(
        "--corpus", action="append", default=None,
        help="Corpus to prepare by name (e.g. sft/smol_smoltalk). Repeatable. Default: all.",
    )
    parser.add_argument("--docs-per-shard", type=int, default=8192)
    parser.add_argument("--row-group-size", type=int, default=1024)
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="Debug cap: stop after this many accepted docs per split.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing corpus output directory.")
    args = parser.parse_args()

    if args.compression.lower() == "none":
        args.compression = None

    by_name = {spec["name"]: spec for spec in CORPORA}
    selected = by_name if args.corpus is None else {n: by_name[n] for n in args.corpus}
    missing = [n for n in (args.corpus or []) if n not in by_name]
    if missing:
        raise SystemExit(f"Unknown corpus names: {missing}; known: {sorted(by_name)}")

    for spec in selected.values():
        prepare_one(spec, args)


if __name__ == "__main__":
    main()
