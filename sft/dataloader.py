"""
Dataloader for the SFT stage.

Loads pre-tokenized npz shards (see sft_data.py) and produces varlen flash-attn
batches of ~TOKENS_PER_STEP tokens each:

- inputs:      flat int64 tensor (all doc tokens concatenated + pad)
- targets:     flat int64 tensor, -100 on prompt/pad positions, next-token id on
               assistant positions (last token of each doc is always -100)
- cum_seqlens: int32 tensor of sequence boundaries for flash_attn_varlen

Batching strategy (train):
  - per epoch, shuffle all docs with a seed, sort by length descending
  - greedily pack docs into batches with total length <= TOKENS_PER_STEP
  - pad each batch to a multiple of 16 (T % 16 == 0 is required by the model)
  - shuffle batch order (and docs within each batch)

Validation:
  - stratified subsample proportional to per-category token share up to VAL_TOKENS
  - one packed batch per category, deterministic (fixed seed)
"""
import random
from pathlib import Path

import numpy as np
import torch

from sft.data import CAT_ID, CATEGORY_NAMES
from training.runtime import get_base_dir

TOKENIZED_DIR = "base_data/sft_tokenized"
MAX_DOCS_PER_BATCH = 2048
# Pad every document to a multiple of this length before concatenation.
# The model's FlashAttention-4 varlen backend appears to mis-handle
# segments whose length is not aligned with its 128-token tile/window size
# (causing flaky NaN gradients in the backward), whereas pretraining always
# uses uniform 4096-token segments. Padding per document keeps doc boundaries
# intact while aligning every segment to the attention tile size.
DOC_PAD = 128


def _doc_padded_len(L):
    return ((int(L) + DOC_PAD - 1) // DOC_PAD) * DOC_PAD


def _load_shard(path):
    z = np.load(path)
    return z["ids"], z["lens"], z["mask"], z["cat"]


class SFTDataset:
    def __init__(self, datasets=("smol_smoltalk", "smoltalk_openhermes_100k"), split="train"):
        ids_parts, lens_parts, mask_parts, cat_parts = [], [], [], []
        for ds in datasets:
            d = get_base_dir() / TOKENIZED_DIR / ds / split
            for p in sorted(Path(d).glob("shard_*.npz")):
                ids, lens, mask, cat = _load_shard(p)
                ids_parts.append(ids)
                lens_parts.append(lens)
                mask_parts.append(mask)
                cat_parts.append(cat)
        self.ids = np.concatenate(ids_parts)
        self.lens = np.concatenate(lens_parts).astype(np.int64)
        self.mask = np.concatenate(mask_parts)
        self.cat = np.concatenate(cat_parts)
        self.n_docs = len(self.lens)
        self.total_tokens = int(self.ids.size)
        self.offsets = np.zeros(self.n_docs + 1, dtype=np.int64)
        np.cumsum(self.lens, out=self.offsets[1:])
        self.batches = []
        self.num_batches = 0

    def make_epoch(self, seed, tokens_per_step):
        rng = random.Random(seed)
        order = list(range(self.n_docs))
        rng.shuffle(order)
        order.sort(key=lambda i: int(self.lens[i]), reverse=True)

        batches = []
        cur_docs, cur_tokens = [], 0
        for i in order:
            L = int(self.lens[i])
            L_pad = _doc_padded_len(L)
            if cur_docs and cur_tokens + L_pad > tokens_per_step:
                batches.append(cur_docs)
                cur_docs, cur_tokens = [], 0
            if len(cur_docs) < MAX_DOCS_PER_BATCH:
                cur_docs.append(i)
                cur_tokens += L_pad
            else:
                batches.append(cur_docs)
                cur_docs, cur_tokens = [i], L_pad
        if cur_docs:
            batches.append(cur_docs)

        rng.shuffle(batches)
        for b in batches:
            rng.shuffle(b)
        self.batches = batches
        self.num_batches = len(batches)
        return self.num_batches

    def materialize(self, docs, device="cpu"):
        lens = [int(self.lens[i]) for i in docs]
        padded_lens = [_doc_padded_len(L) for L in lens]
        total = sum(padded_lens)
        pad = (16 - total % 16) % 16
        n = total + pad
        ids_buf = np.zeros(n, dtype=np.int64)
        tgt_buf = np.full(n, -100, dtype=np.int64)
        pos_buf = np.zeros(n, dtype=np.int64)
        cum = np.zeros(len(docs) + 1, dtype=np.int32)
        pos = 0
        for k, i in enumerate(docs):
            o0 = int(self.offsets[i])
            L = lens[k]
            L_pad = padded_lens[k]
            seg_ids = self.ids[o0:o0 + L].astype(np.int64)
            seg_mask = self.mask[o0:o0 + L]
            ids_buf[pos:pos + L] = seg_ids
            pos_buf[pos:pos + L_pad] = np.arange(L_pad, dtype=np.int64)
            sup = np.nonzero(seg_mask)[0]
            sup = sup[sup >= 1]
            if sup.size:
                tgt_buf[pos + sup - 1] = seg_ids[sup]
            pos += L_pad
            cum[k + 1] = pos

        inputs = torch.from_numpy(ids_buf)
        targets = torch.from_numpy(tgt_buf)
        cum_seqlens = torch.from_numpy(cum)
        positions = torch.from_numpy(pos_buf)
        if device != "cpu":
            inputs = inputs.to(device)
            targets = targets.to(device)
            cum_seqlens = cum_seqlens.to(device)
            positions = positions.to(device)
        return {
            "inputs": inputs,
            "targets": targets,
            "cum_seqlens": cum_seqlens,
            "pos": positions,
            "n_supervised": int((tgt_buf != -100).sum()),
            "n_tokens": n,
            "n_pad": pad,
            "n_docs": len(docs),
            "seq_len_mean": sum(lens) / len(docs),
            "seq_len_max": max(lens),
        }


class ValSubset:
    """Stratified val subset (proportional to category token share) packed into
    multiple batches of at most val_batch_tokens each (keeps the LM-head logits
    matrix small enough to fit in memory)."""

    def __init__(self, datasets=("smol_smoltalk", "smoltalk_openhermes_100k"), val_tokens=2_097_152, seed=42, device="cpu", val_batch_tokens=65_536):
        self.ds = SFTDataset(datasets, split="val")
        cat_tokens = {}
        for name in CATEGORY_NAMES:
            cid = CAT_ID[name]
            sel = self.ds.cat == cid
            cat_tokens[name] = int(self.ds.lens[sel].sum())
        total = sum(cat_tokens.values())

        rng = random.Random(seed)
        self.batches = {}
        self.cat_supervised = {}
        self.cat_tokens = {}
        for name in CATEGORY_NAMES:
            budget = round(val_tokens * cat_tokens[name] / total) if total else 0
            cid = CAT_ID[name]
            idx = np.nonzero(self.ds.cat == cid)[0]
            if len(idx) == 0 or budget <= 0:
                continue
            order = list(idx)
            rng.shuffle(order)
            chosen, tot = [], 0
            for i in order:
                L = int(self.ds.lens[i])
                if chosen and tot + L > budget:
                    break
                chosen.append(i)
                tot += L
            if not chosen:
                chosen, tot = [order[0]], int(self.ds.lens[order[0]])

            chosen.sort(key=lambda i: int(self.ds.lens[i]), reverse=True)
            cat_batches = []
            cur, cur_tok = [], 0
            for i in chosen:
                L_pad = _doc_padded_len(int(self.ds.lens[i]))
                if cur and cur_tok + L_pad > val_batch_tokens:
                    cat_batches.append(cur)
                    cur, cur_tok = [], 0
                cur.append(i)
                cur_tok += L_pad
            if cur:
                cat_batches.append(cur)

            self.batches[name] = [self.ds.materialize(b, device=device) for b in cat_batches]
            self.cat_supervised[name] = sum(b["n_supervised"] for b in self.batches[name])
            self.cat_tokens[name] = sum(b["n_tokens"] - b["n_pad"] for b in self.batches[name])

    def names(self):
        return list(self.batches.keys())

    def iter_categories(self):
        for name, batches in self.batches.items():
            yield name, batches

    def overall(self, losses):
        num = sum(self.cat_supervised[c] * losses[c] for c in losses)
        den = sum(self.cat_supervised[c] for c in losses)
        return num / den if den else 0.0
