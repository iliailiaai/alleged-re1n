"""The same serial token stream at every WORLD_SIZE, partitioned by microbatch.

Each rank tokenizes the serial stream on CPU, then keeps one microbatch from each
WORLD_SIZE-sized group. This deliberately favors equivalence over CPU/I/O savings.
The snapshot at the end of a group is identical on every rank and resumes exactly.
"""
import copy
import random
from collections import deque

import pyarrow.parquet as pq
import torch

from data.dataset import get_corpus_specs, get_weighted_corpus_sources
from tokenizer import get_tokenizer
from training.runtime import get_dist_info, print0


class DocumentSource:
    def __init__(self, source, batch_size, state=None):
        self.source = source
        self.batch_size = batch_size
        self.cursor = dict(state or {"pq_idx": 0, "rg_idx": 0, "row_offset": 0})
        self.cached_key = None
        self.rows = None
        self.file_index = None
        self.parquet_file = None
        if not source.parquet_paths:
            raise ValueError(f"No parquet files for {source.name}")
        # Fail instead of an infinite loop on an entirely empty source.
        if not any(pq.read_metadata(p).num_rows for p in source.parquet_paths):
            raise ValueError(f"Empty parquet source: {source.name}")

    def next_batch(self):
        paths = self.source.parquet_paths
        while True:
            c = self.cursor
            if c["pq_idx"] >= len(paths):
                c.update(pq_idx=0, rg_idx=0, row_offset=0)
            if self.file_index != c["pq_idx"]:
                self.parquet_file = pq.ParquetFile(paths[c["pq_idx"]])
                self.file_index = c["pq_idx"]
            pf = self.parquet_file
            if c["rg_idx"] >= pf.num_row_groups:
                c.update(pq_idx=c["pq_idx"] + 1, rg_idx=0, row_offset=0)
                continue
            key = (c["pq_idx"], c["rg_idx"])
            if key != self.cached_key:
                self.rows = pf.read_row_group(c["rg_idx"], columns=[self.source.text_column]).column(0).to_pylist()
                self.cached_key = key
            if c["row_offset"] >= len(self.rows):
                c.update(rg_idx=c["rg_idx"] + 1, row_offset=0)
                continue
            start = c["row_offset"]
            batch = self.rows[start:start + self.batch_size]
            c["row_offset"] += len(batch)
            return batch


def global_microbatch_loader(B, T, split, tokenizer_from, tokenizer_threads=4,
                             tokenizer_batch_size=128, device="cuda",
                             resume_state_dict=None, mix_seed=1337, prefetch_batches=None):
    from data.dataloader import _mix_weights, _val_tokenizer_batch_size, wrap_cpu_batch_stream
    if split not in {"train", "val"}:
        raise ValueError(f"Invalid split: {split}")
    _, rank, _, replicas = get_dist_info()
    specs = get_corpus_specs()
    weights, mode = _mix_weights(split, specs)
    weight_map = {spec.name: w for spec, w in zip(specs, weights) if w > 0}
    sources = get_weighted_corpus_sources(split, required_names=set(weight_map))
    sources = [s for s in sources if s.name in weight_map]
    order = [s.name for s in sources]
    if not order:
        raise ValueError("No active corpus sources")
    batch_size = _val_tokenizer_batch_size(tokenizer_batch_size) if split == "val" else tokenizer_batch_size
    signature = dict(B=B, T=T, split=split, tokenizer_from=str(tokenizer_from),
                     tokenizer_batch_size=batch_size, source_order=order,
                     mix_weights=[weight_map[name] for name in order], mix_seed=mix_seed)
    saved = resume_state_dict
    if saved is not None:
        if saved.get("layout") != "global_microbatches_v1":
            raise ValueError("Legacy row-group checkpoints need explicit conversion before exact DP resume")
        if saved["signature"] != signature:
            raise ValueError("Dataloader configuration differs from the checkpoint")
        if saved["microbatches_consumed"] % replicas:
            raise ValueError("Checkpoint cursor is not aligned to WORLD_SIZE")
    rng = random.Random(mix_seed)
    if saved is not None:
        rng.setstate(saved["rng_state"])
    counts = dict(saved["mix_token_counts"]) if saved else {name: 0 for name in order}
    buffer = deque(saved["token_buffer"] if saved else [])
    consumed = saved["microbatches_consumed"] if saved else 0
    streams = {s.name: DocumentSource(s, batch_size, saved["source_states"][s.name] if saved else None) for s in sources}
    tokenizer = get_tokenizer(tokenizer_from)
    bos = tokenizer.get_bos_token_id()
    needed = B * T + 1  # Preserve the historical packing boundary, including its +1 consumption.
    print0(f"{split} global microbatch stream ({mode}, doc_batch={batch_size}), WORLD_SIZE={replicas}")

    def next_tokens():
        while len(buffer) < needed:
            if sum(counts.values()) == 0:
                source = rng.choices(sources, weights=[weight_map[s.name] for s in sources], k=1)[0]
            else:
                minimum = min(counts[s.name] / weight_map[s.name] for s in sources)
                source = rng.choice([s for s in sources if counts[s.name] / weight_map[s.name] == minimum])
            docs = streams[source.name].next_batch()
            encoded = tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads)
            counts[source.name] += sum(len(x) for x in encoded)
            for tokens in encoded:
                buffer.extend(tokens)
        return [buffer.popleft() for _ in range(needed)]

    cuda = torch.device(device).type == "cuda"

    def _cpu_batches():
        nonlocal consumed
        while True:
            selected = None
            for owner in range(replicas):
                tokens = next_tokens()
                if owner == rank:
                    selected = tokens
            consumed += replicas
            state = dict(layout="global_microbatches_v1", signature=copy.deepcopy(signature),
                         microbatches_consumed=consumed, token_buffer=list(buffer),
                         mix_token_counts=dict(counts), rng_state=rng.getstate(),
                         source_states={name: dict(stream.cursor) for name, stream in streams.items()})
            scratch = torch.tensor(selected, dtype=torch.long, pin_memory=cuda)
            inputs_cpu = scratch[:-1].view(B, T)
            targets_cpu = scratch[1:].view(B, T)
            yield inputs_cpu, targets_cpu, state

    return wrap_cpu_batch_stream(_cpu_batches(), device=device, split=split, prefetch_batches=prefetch_batches)
