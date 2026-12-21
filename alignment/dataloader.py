"""
Dataloader for Preference Optimization (PO / HyPO).

Reads parquet shards with chosen/rejected conversation pairs and produces varlen
flash-attn batches.  Each training batch contains the same set of pairs for both
chosen and rejected sides so that per-pair policy/reference log-prob ratios can
be computed.

For each sequence we return:
  - inputs:      flat token ids (padded)
  - targets:     flat next-token ids, -100 on prompt/pad positions
  - cum_seqlens: sequence boundaries for flash_attn_varlen
  - response_mask: 1 on positions where the next token is an assistant token
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tokenizer import get_tokenizer
from training.runtime import get_base_dir

PO_DIR = "base_data/po/ultramix_dpo_annotated"
MAX_PAIRS_PER_BATCH = 512
# Pad every document to a multiple of this length before concatenation.
# Mirrors sft_dataloader.py: keeps doc boundaries intact while aligning segments
# to the attention tile size used by the FlashAttention-4 varlen backend.
DOC_PAD = 128
MAX_TOKENS = 4096


def _doc_padded_len(L):
    return ((int(L) + DOC_PAD - 1) // DOC_PAD) * DOC_PAD


def _to_message_list(obj):
    """Convert a parquet row (list or ndarray of dicts) into a plain list."""
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    return list(obj)


class PODataset:
    def __init__(self, split="train", dataset_dir=None, max_tokens=MAX_TOKENS):
        self.split = split
        self.max_tokens = max_tokens
        base_dir = get_base_dir()
        d = base_dir / (dataset_dir or PO_DIR) / split
        shards = sorted(Path(d).glob("shard_*.parquet"))
        if not shards:
            raise ValueError(f"[PO] no parquet shards found in {d}")

        chosen_ids_parts, chosen_mask_parts = [], []
        rejected_ids_parts, rejected_mask_parts = [], []
        chosen_lens, rejected_lens = [], []
        n_skipped = 0
        # BUG (deferred): hardcoded get_tokenizer("pretrained") assumes r50k_base vocab.
        tokenizer = get_tokenizer("pretrained")
        assistant_start_id = tokenizer.encode_special("<|assistant_start|>")

        def _mask_final_assistant_turn(messages, ids, mask):
            if not messages or messages[-1].get("role") != "assistant":
                return None
            expected_turns = sum(1 for m in messages if m.get("role") == "assistant")
            starts = [idx for idx, tok in enumerate(ids) if tok == assistant_start_id]
            if len(starts) < expected_turns:
                return None
            final_start = starts[expected_turns - 1]
            out = list(mask)
            for idx in range(final_start + 1):
                out[idx] = 0
            if sum(out[1:]) == 0:
                return None
            return out

        for p in shards:
            df = pd.read_parquet(p)
            for i in range(len(df)):
                try:
                    chosen_msgs = _to_message_list(df["chosen"].iloc[i])
                    rejected_msgs = _to_message_list(df["rejected"].iloc[i])
                    chosen_conv = {"messages": chosen_msgs}
                    rejected_conv = {"messages": rejected_msgs}
                    c_ids, c_mask = tokenizer.render_conversation(chosen_conv, max_tokens=max_tokens)
                    r_ids, r_mask = tokenizer.render_conversation(rejected_conv, max_tokens=max_tokens)
                except Exception:
                    n_skipped += 1
                    continue
                if not c_ids or not r_ids:
                    n_skipped += 1
                    continue
                c_mask = _mask_final_assistant_turn(chosen_msgs, c_ids, c_mask)
                r_mask = _mask_final_assistant_turn(rejected_msgs, r_ids, r_mask)
                if c_mask is None or r_mask is None:
                    n_skipped += 1
                    continue
                chosen_ids_parts.append(np.asarray(c_ids, dtype=np.int32))
                chosen_mask_parts.append(np.asarray(c_mask, dtype=np.int8))
                chosen_lens.append(len(c_ids))
                rejected_ids_parts.append(np.asarray(r_ids, dtype=np.int32))
                rejected_mask_parts.append(np.asarray(r_mask, dtype=np.int8))
                rejected_lens.append(len(r_ids))

        self.chosen_ids = np.concatenate(chosen_ids_parts)
        self.chosen_mask = np.concatenate(chosen_mask_parts)
        self.chosen_lens = np.asarray(chosen_lens, dtype=np.int64)
        self.rejected_ids = np.concatenate(rejected_ids_parts)
        self.rejected_mask = np.concatenate(rejected_mask_parts)
        self.rejected_lens = np.asarray(rejected_lens, dtype=np.int64)
        self.n_pairs = len(self.chosen_lens)
        self.total_tokens = int(self.chosen_ids.size + self.rejected_ids.size)

        self.chosen_offsets = np.zeros(self.n_pairs + 1, dtype=np.int64)
        self.rejected_offsets = np.zeros(self.n_pairs + 1, dtype=np.int64)
        np.cumsum(self.chosen_lens, out=self.chosen_offsets[1:])
        np.cumsum(self.rejected_lens, out=self.rejected_offsets[1:])
        self.batches = []
        self.num_batches = 0
        print(f"[PO] {split}: loaded {self.n_pairs:,} pairs, {self.total_tokens:,} tokens, skipped {n_skipped}")

    def make_epoch(self, seed, tokens_per_step):
        rng = random.Random(seed)
        order = list(range(self.n_pairs))
        rng.shuffle(order)
        # Sort by the longer side so that greedy packing wastes less space.
        order.sort(key=lambda i: int(max(self.chosen_lens[i], self.rejected_lens[i])), reverse=True)

        batches = []
        cur_pairs, cur_tokens = [], 0
        for i in order:
            L_c = int(self.chosen_lens[i])
            L_r = int(self.rejected_lens[i])
            L_pad = _doc_padded_len(L_c) + _doc_padded_len(L_r)
            if cur_pairs and cur_tokens + L_pad > tokens_per_step:
                batches.append(cur_pairs)
                cur_pairs, cur_tokens = [], 0
            if len(cur_pairs) < MAX_PAIRS_PER_BATCH:
                cur_pairs.append(i)
                cur_tokens += L_pad
            else:
                batches.append(cur_pairs)
                cur_pairs, cur_tokens = [i], L_pad
        if cur_pairs:
            batches.append(cur_pairs)

        rng.shuffle(batches)
        self.batches = batches
        self.num_batches = len(batches)
        return self.num_batches

    def _materialize_side(self, side, pairs, device):
        ids_arr = self.chosen_ids if side == "chosen" else self.rejected_ids
        mask_arr = self.chosen_mask if side == "chosen" else self.rejected_mask
        offsets = self.chosen_offsets if side == "chosen" else self.rejected_offsets
        lens = self.chosen_lens if side == "chosen" else self.rejected_lens

        pair_lens = [int(lens[i]) for i in pairs]
        padded_lens = [_doc_padded_len(L) for L in pair_lens]
        total = sum(padded_lens)
        pad = (16 - total % 16) % 16
        n = total + pad

        ids_buf = np.zeros(n, dtype=np.int64)
        tgt_buf = np.full(n, -100, dtype=np.int64)
        pos_buf = np.zeros(n, dtype=np.int64)
        resp_mask_buf = np.zeros(n, dtype=np.int8)
        cum = np.zeros(len(pairs) + 1, dtype=np.int32)
        pos = 0
        for k, i in enumerate(pairs):
            o0 = int(offsets[i])
            L = pair_lens[k]
            L_pad = padded_lens[k]
            seg_ids = ids_arr[o0:o0 + L].astype(np.int64)
            seg_mask = mask_arr[o0:o0 + L]
            ids_buf[pos:pos + L] = seg_ids
            pos_buf[pos:pos + L_pad] = np.arange(L_pad, dtype=np.int64)
            # Response mask positions: predict token t from position t-1 when token t
            # is an assistant token (seg_mask[t] == 1). This mirrors SFT target construction.
            sup = np.nonzero(seg_mask)[0]
            sup = sup[sup >= 1]
            if sup.size:
                tgt_buf[pos + sup - 1] = seg_ids[sup]
                resp_mask_buf[pos + sup - 1] = 1
            pos += L_pad
            cum[k + 1] = pos

        inputs = torch.from_numpy(ids_buf)
        targets = torch.from_numpy(tgt_buf)
        cum_seqlens = torch.from_numpy(cum)
        positions = torch.from_numpy(pos_buf)
        response_mask = torch.from_numpy(resp_mask_buf)
        if device != "cpu":
            inputs = inputs.to(device)
            targets = targets.to(device)
            cum_seqlens = cum_seqlens.to(device)
            positions = positions.to(device)
            response_mask = response_mask.to(device)
        return {
            "inputs": inputs,
            "targets": targets,
            "cum_seqlens": cum_seqlens,
            "pos": positions,
            "response_mask": response_mask,
            "n_response_tokens": int(resp_mask_buf.sum()),
            "n_tokens": n,
            "n_pad": pad,
            "n_pairs": len(pairs),
            "seq_len_mean": sum(pair_lens) / len(pairs),
            "seq_len_max": max(pair_lens),
        }

    def materialize(self, pairs, device="cpu"):
        chosen = self._materialize_side("chosen", pairs, device)
        rejected = self._materialize_side("rejected", pairs, device)
        return {
            "chosen": chosen,
            "rejected": rejected,
            "n_pairs": len(pairs),
            "n_tokens": chosen["n_tokens"] + rejected["n_tokens"],
        }


class POValSubset:
    """Deterministic val subset: sample pairs up to val_tokens and pack into batches."""

    def __init__(self, dataset_dir=None, val_tokens=2_097_152, seed=42, device="cpu", val_batch_tokens=65_536):
        self.ds = PODataset(split="val", dataset_dir=dataset_dir)
        rng = random.Random(seed)

        order = list(range(self.ds.n_pairs))
        rng.shuffle(order)
        chosen_pairs, tot = [], 0
        for i in order:
            L = int(self.ds.chosen_lens[i] + self.ds.rejected_lens[i])
            if chosen_pairs and tot + L > val_tokens:
                break
            chosen_pairs.append(i)
            tot += L
        if not chosen_pairs:
            chosen_pairs = [order[0]]

        # Pack into batches bounded by val_batch_tokens (padded lengths).
        chosen_pairs.sort(key=lambda i: int(max(self.ds.chosen_lens[i], self.ds.rejected_lens[i])), reverse=True)
        batches = []
        cur, cur_tok = [], 0
        for i in chosen_pairs:
            L = _doc_padded_len(self.ds.chosen_lens[i]) + _doc_padded_len(self.ds.rejected_lens[i])
            if cur and cur_tok + L > val_batch_tokens:
                batches.append(cur)
                cur, cur_tok = [], 0
            cur.append(i)
            cur_tok += L
        if cur:
            batches.append(cur)

        self.batches = [self.ds.materialize(b, device=device) for b in batches]
        self.n_pairs = sum(b["n_pairs"] for b in self.batches)

    def iter_batches(self):
        for b in self.batches:
            yield b
