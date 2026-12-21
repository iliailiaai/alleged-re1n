"""
Pre-tokenization for the SFT stage.

Reads chat parquet shards from base_data/sft/<ds>/<split>/shard_*.parquet and
writes tokenized npz shards to base_data/sft_tokenized/<ds>/<split>/shard_*.npz.

Each npz contains:
- ids:  flat int32 array of all document tokens concatenated
- lens: int32 array of per-document lengths (len == n_docs)
- mask: flat int8 array, 1 = assistant tokens to train on (aligned with ids)
- cat:  int16 array of per-document category ids (see CATEGORY_NAMES)

Also writes a manifest.json with document/token/category totals.

Run:  python sft_data.py --dataset all --split all
"""
import argparse
import concurrent.futures
import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.runtime import get_base_dir

SFT_DIR = "base_data/sft"
OUT_DIR = "base_data/sft_tokenized"
MAX_TOKENS = 4096

CATEGORY_NAMES = ["general", "code", "constraints", "rewrite", "summarize", "openhermes"]
CAT_ID = {name: i for i, name in enumerate(CATEGORY_NAMES)}

# smol_smoltalk source -> category
SMOL_CAT = {
    "smol-magpie-ultra-short": "general",
    "everyday-conversations": "general",
    "longalign": "general",
    "self-oss-instruct": "code",
    "smol-contraints": "constraints",
    "smollm-rewrite-30k": "rewrite",
    "explore-instruct-rewrite": "rewrite",
    "smol-summarize-20k": "summarize",
    "smol-summarize-5k": "summarize",
}
DEFAULT_SMOL_CAT = "general"


def _tokenize_shard(ds, split, shard_idx, max_tokens):
    from tokenizer import get_tokenizer

    # BUG (deferred): hardcoded get_tokenizer("pretrained") assumes r50k_base vocab.
    tokenizer = get_tokenizer("pretrained")
    base_dir = get_base_dir()
    shard = base_dir / SFT_DIR / ds / split / f"shard_{shard_idx:05d}.parquet"
    out_path = base_dir / OUT_DIR / ds / split / f"shard_{shard_idx:05d}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return shard_idx, "exists"

    df = pd.read_parquet(shard)
    has_source = "source" in df.columns
    messages = df["messages"]
    source = df["source"] if has_source else None

    ids_list, lens_list, mask_list, cat_list = [], [], [], []
    n_skipped = 0
    for i in range(len(df)):
        conv = {"messages": messages.iloc[i]}
        if has_source:
            cat = SMOL_CAT.get(source.iloc[i], DEFAULT_SMOL_CAT)
        else:
            cat = "openhermes"
        try:
            ids, mask = tokenizer.render_conversation(conv, max_tokens=max_tokens)
        except Exception:
            n_skipped += 1
            continue
        if not ids:
            n_skipped += 1
            continue
        ids_list.append(np.asarray(ids, dtype=np.int32))
        mask_list.append(np.asarray(mask, dtype=np.int8))
        lens_list.append(len(ids))
        cat_list.append(CAT_ID[cat])

    if ids_list:
        ids_arr = np.concatenate(ids_list)
        mask_arr = np.concatenate(mask_list)
    else:
        ids_arr = np.zeros(0, dtype=np.int32)
        mask_arr = np.zeros(0, dtype=np.int8)
    lens_arr = np.asarray(lens_list, dtype=np.int32)
    cat_arr = np.asarray(cat_list, dtype=np.int16)

    np.savez(out_path, ids=ids_arr, lens=lens_arr, mask=mask_arr, cat=cat_arr)
    return shard_idx, f"n_docs={len(lens_list)} n_skip={n_skipped}"


def tokenize_ds_split(ds, split, max_tokens=MAX_TOKENS, workers=8):
    base_dir = get_base_dir()
    src_dir = base_dir / SFT_DIR / ds / split
    dst_dir = base_dir / OUT_DIR / ds / split
    dst_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(Path(src_dir).glob("shard_*.parquet"))
    print(f"[sft_data] {ds}/{split}: {len(shards)} parquet shards -> {dst_dir}")

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_tokenize_shard, ds, split, i, max_tokens): i
            for i in range(len(shards))
        }
        for fut in concurrent.futures.as_completed(futs):
            i, msg = fut.result()
            print(f"[sft_data] {ds}/{split} shard {i:05d}: {msg}", flush=True)

    total_docs = 0
    total_tokens = 0
    cat_docs = {c: 0 for c in CATEGORY_NAMES}
    cat_tokens = {c: 0 for c in CATEGORY_NAMES}
    for p in sorted(dst_dir.glob("shard_*.npz")):
        z = np.load(p)
        lens = z["lens"]
        cat = z["cat"]
        cat_ids, counts = np.unique(cat, return_counts=True)
        total_docs += len(lens)
        total_tokens += int(z["ids"].size)
        for cid, cnt in zip(cat_ids, counts):
            cat_docs[CATEGORY_NAMES[int(cid)]] += int(cnt)
        for cid in cat_ids:
            sel = cat == cid
            cat_tokens[CATEGORY_NAMES[int(cid)]] += int(lens[sel].sum())

    manifest = {
        "ds": ds,
        "split": split,
        "max_tokens": max_tokens,
        "num_docs": total_docs,
        "total_tokens": total_tokens,
        "cat_docs": cat_docs,
        "cat_tokens": cat_tokens,
    }
    with open(dst_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[sft_data] {ds}/{split}: {total_docs} docs, {total_tokens:,} tokens, cats={cat_tokens}")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["all", "smol_smoltalk", "smoltalk_openhermes_100k"])
    parser.add_argument("--split", default="all", choices=["all", "train", "val"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    datasets = ["smol_smoltalk", "smoltalk_openhermes_100k"] if args.dataset == "all" else [args.dataset]
    splits = ["train", "val"] if args.split == "all" else [args.split]
    for ds in datasets:
        for split in splits:
            tokenize_ds_split(ds, split, workers=args.workers)


if __name__ == "__main__":
    main()
