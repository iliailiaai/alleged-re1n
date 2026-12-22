import os
import queue
import random
import threading
from collections import deque

import pyarrow.parquet as pq
import torch

from data.dataset import get_corpus_specs, get_weighted_corpus_sources
from tokenizer import get_tokenizer
from training.runtime import get_dist_info, print0

_PREFETCH_ITEM = 0
_PREFETCH_DONE = 1
_PREFETCH_ERROR = 2


def resolve_prefetch_batches(split: str, prefetch_batches: int | None) -> int:
    """Resolve effective prefetch queue depth (0 disables background prefetch)."""
    if prefetch_batches is not None and prefetch_batches >= 0:
        return int(prefetch_batches)
    env_val = os.environ.get("DATALOADER_PREFETCH")
    if env_val is not None:
        return max(0, int(env_val))
    return 2 if split == "train" else 0


class PrefetchBatchIterator:
    """Background CPU tokenization/pinning prefetch with exact per-batch state_dict.

    Producer thread runs CPU Parquet reading, tokenization, and pinned-memory tensor
    assembly ahead by up to `prefetch_batches` microbatches. The main thread performs
    all GPU H2D transfers and receives the exact `state_dict` belonging to each
    consumed microbatch (no checkpoint cursor drift).
    """

    def __init__(self, cpu_iter, device, prefetch_batches: int):
        self._cpu_iter = cpu_iter
        self._device = device
        self._use_cuda = torch.device(device).type == "cuda"
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch_batches)))
        self._stop = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._worker,
            name="dataloader-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _put_interruptible(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        try:
            for batch in self._cpu_iter:
                if self._stop.is_set():
                    return
                if not self._put_interruptible((_PREFETCH_ITEM, batch)):
                    return
            self._put_interruptible((_PREFETCH_DONE, None))
        except BaseException as exc:
            self._put_interruptible((_PREFETCH_ERROR, exc))

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        kind, payload = self._queue.get()
        if kind == _PREFETCH_DONE:
            self.close()
            raise StopIteration
        if kind == _PREFETCH_ERROR:
            self.close()
            raise payload
        inputs_cpu, targets_cpu, state_dict = payload
        inputs = inputs_cpu.to(device=self._device, non_blocking=self._use_cuda)
        targets = targets_cpu.to(device=self._device, non_blocking=self._use_cuda)
        return inputs, targets, state_dict

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def wrap_cpu_batch_stream(cpu_iter, device, split: str, prefetch_batches: int | None = None):
    """Wrap a CPU `(inputs_cpu, targets_cpu, state)` stream with optional prefetch + H2D transfer."""
    depth = resolve_prefetch_batches(split, prefetch_batches)
    if depth > 0:
        return PrefetchBatchIterator(cpu_iter, device=device, prefetch_batches=depth)

    use_cuda = torch.device(device).type == "cuda"

    def _direct():
        for inputs_cpu, targets_cpu, state_dict in cpu_iter:
            inputs = inputs_cpu.to(device=device, non_blocking=use_cuda)
            targets = targets_cpu.to(device=device, non_blocking=use_cuda)
            yield inputs, targets, state_dict

    return _direct()


def _val_tokenizer_batch_size(default):
    value = os.environ.get("VAL_TOKENIZER_BATCH_SIZE")
    if value is None:
        return 1
    size = int(value)
    if size <= 0:
        raise ValueError(f"VAL_TOKENIZER_BATCH_SIZE must be positive, got {value!r}")
    return size

def _parse_corpus_mix_weights(value, sources):
    source_names = [source.name for source in sources]
    weights = {name: 0.0 for name in source_names}

    for raw_item in value.replace(";", ",").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                "Corpus mix override items must look like name=weight, "
                f"got {item!r} in {value!r}"
            )
        raw_name, raw_weight = item.split("=", 1)
        name = raw_name.strip()
        weight = float(raw_weight.strip())
        if weight < 0:
            raise ValueError(f"Corpus mix weight must be non-negative, got {item!r}")

        if name.endswith("*"):
            prefix = name[:-1]
            matches = [source_name for source_name in source_names if source_name.startswith(prefix)]
        elif name in weights:
            matches = [name]
        else:
            # Group shorthand, e.g. "finephrase=50" expands over finephrase_faq/math/table/tutorial.
            prefix = f"{name}_"
            matches = [source_name for source_name in source_names if source_name.startswith(prefix)]

        if not matches:
            raise ValueError(
                f"Corpus mix override {name!r} did not match any source. "
                f"Available sources: {', '.join(source_names)}"
            )

        per_source_weight = weight / len(matches)
        for match in matches:
            weights[match] += per_source_weight

    ordered_weights = [weights[source.name] for source in sources]
    if sum(ordered_weights) <= 0:
        raise ValueError(f"Corpus mix override has no positive weights: {value!r}")
    return ordered_weights

def _mix_weights(split, sources):
    env_name = f"{split.upper()}_CORPUS_MIX_WEIGHTS"
    override = os.environ.get(env_name)
    if override:
        return _parse_corpus_mix_weights(override, sources), env_name

    if split != "val":
        return [source.ratio for source in sources], "ratio"

    mode = os.environ.get("VAL_MIX_MODE", "equal").strip().lower()
    if mode in {"equal", "balanced", "uniform"}:
        return [1.0 for _ in sources], "equal"
    if mode in {"ratio", "train"}:
        return [source.ratio for source in sources], "ratio"
    raise ValueError(f"VAL_MIX_MODE must be equal or ratio, got {mode!r}")

def _source_document_batches(source, ddp_rank, ddp_world_size, tokenizer_batch_size, resume_state=None):
    parquet_paths = source.parquet_paths
    assert len(parquet_paths) != 0, f"No parquet files for source {source.name}"
    resume_pq_idx = resume_state["pq_idx"] if resume_state is not None else 0
    resume_rg_idx = resume_state["rg_idx"] if resume_state is not None else None
    first_pass = True
    while True: # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        yielded_in_pass = False
        while pq_idx < len(parquet_paths): # iterate over all parquet files
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            # Start from resume point if resuming on same file, otherwise from DDP rank.
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size # in units of ddp_world_size
                base_idx += 1 # advance by 1 so that we definitely don't repeat data after resuming
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None # set to None as we only want to do this a single time
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                rg = pf.read_row_group(rg_idx, columns=[source.text_column])
                batch = rg.column(source.text_column).to_pylist() # each batch is a parquet group, e.g. 1024 rows
                # the tokenizer encode might want to go in even smaller batches, e.g. 128 rows
                for i in range(0, len(batch), tokenizer_batch_size):
                    yielded_in_pass = True
                    yield batch[i:i+tokenizer_batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx}
                rg_idx += ddp_world_size # advance to the next row group (in DDP)
            pq_idx += 1 # advance to the next parquet file
        if not yielded_in_pass and not first_pass:
            raise RuntimeError(
                f"Source {source.name!r} has no row groups for rank {ddp_rank}/{ddp_world_size}; "
                "use --data_layout global_microbatches or add more row groups"
            )
        first_pass = False

def tokenizing_distributed_data_loader_with_state(B, T, split, tokenizer_from, tokenizer_threads=4, tokenizer_batch_size=128, device="cuda", resume_state_dict=None, mix_seed=1337, distributed_layout="row_groups", prefetch_batches=None):
    """
    Stream pretraining text from parquet files, tokenize, yield training batches.

    This implementation became a bit more complex because we wish to support approximate resume training.
    Instead of turning this into a Class, we opt to return the state_dict with every batch,
    and then the caller can pass in a state_dict to resume training from a desired point.
    Note that this resumption is atm only *approximate* for simplicity.
    We won't repeat the same documents but we might skip a few.
    The state_dict that is returned can be later passed into this function via `resume_state_dict` to approximately resume.

    Perfect state resumption is possible but would be a lot more bloated, probably not worth it atm.
    """
    if distributed_layout == "global_microbatches":
        from data.global_dataloader import global_microbatch_loader
        return global_microbatch_loader(
            B, T, split, tokenizer_from, tokenizer_threads,
            tokenizer_batch_size, device, resume_state_dict, mix_seed,
            prefetch_batches=prefetch_batches,
        )
    if distributed_layout != "row_groups":
        raise ValueError(f"Unknown distributed layout: {distributed_layout}")
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    # infinite iterator over document batches (list of text strings)
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    mix_token_counts = dict(resume_state_dict.get("mix_token_counts", {})) if resume_state_dict is not None else {}

    def document_batches():
        all_specs = get_corpus_specs()
        weights, mix_mode = _mix_weights(split, all_specs)
        required_names = {spec.name for spec, weight in zip(all_specs, weights) if weight > 0}
        sources = get_weighted_corpus_sources(split, required_names=required_names)
        assert len(sources) != 0, "No dataset parquet files found, did you prepare the corpus mix?"
        name_to_weight = {spec.name: weight for spec, weight in zip(all_specs, weights)}
        sources_and_weights = [
            (source, name_to_weight[source.name])
            for source in sources
            if name_to_weight[source.name] > 0
        ]
        if not sources_and_weights:
            raise ValueError(f"{split} corpus mix has no positive-weight sources")
        sources = [source for source, _ in sources_and_weights]
        weights = [weight for _, weight in sources_and_weights]
        total_weight = sum(weights)
        printable_mix = ", ".join(
            f"{source.name}={100 * weight / total_weight:.2f}%"
            for source, weight in zip(sources, weights)
        )
        source_tokenizer_batch_size = (
            _val_tokenizer_batch_size(tokenizer_batch_size)
            if split == "val"
            else tokenizer_batch_size
        )
        print0(
            f"{split} corpus mix ({mix_mode}, doc_batch={source_tokenizer_batch_size}): "
            f"{printable_mix}"
        )
        for source in sources:
            mix_token_counts.setdefault(source.name, 0)

        source_order = [source.name for source in sources]
        if resume_state_dict is not None:
            resume_world_size = resume_state_dict.get("ddp_world_size")
            if resume_world_size is not None and resume_world_size != ddp_world_size:
                raise ValueError(
                    f"Cannot resume dataloader with WORLD_SIZE={ddp_world_size}; "
                    f"checkpoint was written with WORLD_SIZE={resume_world_size}"
                )
            resume_source_order = resume_state_dict.get("source_order")
            if resume_source_order is not None and resume_source_order != source_order:
                raise ValueError(
                    "Cannot resume dataloader because corpus source order changed: "
                    f"checkpoint={resume_source_order}, current={source_order}"
                )

        source_resume_states = {}
        rng_state = None
        if resume_state_dict is not None:
            source_resume_states = resume_state_dict.get("source_states", {})
            rng_state = resume_state_dict.get("rng_state")
            # Compatibility with older single-corpus checkpoints.
            if not source_resume_states and "pq_idx" in resume_state_dict:
                source_resume_states = {sources[0].name: resume_state_dict}

        rng = random.Random(mix_seed)
        if rng_state is not None:
            rng.setstate(rng_state)

        source_iters = {
            source.name: _source_document_batches(
                source,
                ddp_rank,
                ddp_world_size,
                source_tokenizer_batch_size,
                resume_state=source_resume_states.get(source.name),
            )
            for source in sources
        }
        latest_source_states = {
            name: dict(state) for name, state in source_resume_states.items()
        }
        source_weights = dict(zip(source_order, weights))

        def choose_source():
            total_seen = sum(mix_token_counts.get(source.name, 0) for source in sources)
            if total_seen == 0:
                return rng.choices(sources, weights=weights, k=1)[0]
            min_score = min(
                mix_token_counts.get(source.name, 0) / source_weights[source.name]
                for source in sources
            )
            candidates = [
                source for source in sources
                if mix_token_counts.get(source.name, 0) / source_weights[source.name] == min_score
            ]
            return rng.choice(candidates)

        while True:
            source = choose_source()
            batch, source_state = next(source_iters[source.name])
            latest_source_states[source.name] = source_state
            state_dict = {
                "source": source.name,
                "source_order": source_order,
                "ddp_world_size": ddp_world_size,
                "source_states": {name: dict(state) for name, state in latest_source_states.items()},
                "mix_token_counts": dict(mix_token_counts),
                "rng_state": rng.getstate(),
            }
            yield batch, state_dict
    batches = document_batches()

    use_cuda_optimizations = torch.device(device).type == "cuda"

    def _cpu_batches():
        needed_tokens = B * T + 1 # +1 is because we also need the target at the last token
        tokenizer = get_tokenizer(tokenizer_from)
        bos_token = tokenizer.get_bos_token_id()
        token_buffer = deque() # we stream tokens on the right and pop from the left
        while True:
            while len(token_buffer) < needed_tokens:
                doc_batch, dataloader_state = next(batches)
                token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
                source_name = dataloader_state["source"]
                mix_token_counts[source_name] = mix_token_counts.get(source_name, 0) + sum(len(tokens) for tokens in token_lists)
                dataloader_state["mix_token_counts"] = dict(mix_token_counts)
                for tokens in token_lists:
                    token_buffer.extend(tokens)
            tokens = [token_buffer.popleft() for _ in range(needed_tokens)]
            scratch = torch.tensor(tokens, dtype=torch.long, pin_memory=use_cuda_optimizations)
            inputs_cpu = scratch[:-1].view(B, T)
            targets_cpu = scratch[1:].view(B, T)
            yield inputs_cpu, targets_cpu, dataloader_state

    return wrap_cpu_batch_stream(_cpu_batches(), device=device, split=split, prefetch_batches=prefetch_batches)

def tokenizing_distributed_data_loader(*args, **kwargs):
    # helper function that only emits the inputs/targets and not the state_dict
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state(*args, **kwargs):
        yield inputs, targets
