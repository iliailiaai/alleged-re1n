"""
Download/prepare the configured pretraining corpus mix into local parquet files.

This script is intended to run on the remote training machine. It materializes
one text column per corpus under BASE_DATA_DIR using the layout expected by
dataset.py and dataloader.py.

By default (`--backend auto`), Hugging Face Parquet datasets are downloaded with
bounded concurrent prefetch (`huggingface_hub` / `hf_xet`) and filtered directly
in C++ via PyArrow column projection and row-group statistics while preserving
exact deterministic shard and document order. Non-Parquet datasets (e.g. JSONL)
and complex chat-message datasets fall back automatically to `datasets` streaming.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data.dataset import DATA_DIR, get_corpus_specs

SCORE_COLUMNS = ("int_score", "edu_int_score", "score")
SMOLTALK_EXCLUDE = "OpenThoughts3-1.2M_think"
PARQUET_TEXT_CHUNK_SIZE = 16_384

for logger_name in ("httpx", "httpcore", "huggingface_hub", "datasets"):
    logging.getLogger(logger_name).setLevel(logging.WARNING)

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except AttributeError:
    pass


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


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m"
    if minutes:
        return f"{minutes:d}m{seconds:02d}s"
    return f"{seconds:d}s"


def parse_token_count(value):
    text = str(value).strip().lower().replace("_", "")
    multipliers = {
        "": 1,
        "k": 10**3,
        "m": 10**6,
        "b": 10**9,
        "g": 10**9,
        "t": 10**12,
    }
    for suffix, multiplier in sorted(multipliers.items(), key=lambda item: -len(item[0])):
        if suffix and text.endswith(suffix):
            return int(float(text[:-len(suffix)]) * multiplier)
    return int(float(text))


def parse_revisions(values, revisions_file=None):
    revisions = {}
    if revisions_file is not None:
        with open(revisions_file, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"--revisions-file {revisions_file} must contain a JSON object")
        for repo, revision in loaded.items():
            if revision:
                revisions[str(repo)] = str(revision)

    for value in values or []:
        if "=" not in value:
            raise argparse.ArgumentTypeError(
                f"Invalid --revision {value!r}; expected dataset/repo=commit_sha"
            )
        repo, revision = value.split("=", 1)
        revisions[repo] = revision

    return revisions


def get_score_threshold(spec) -> int | None:
    note = spec.filter_note or ""
    if "int_score >= 3" in note or "edu_int_score >= 3" in note:
        return 3
    return None


def score_at_least(row, threshold):
    for column in SCORE_COLUMNS:
        if column in row and row[column] is not None:
            try:
                return int(row[column]) >= threshold
            except (TypeError, ValueError):
                return False
    raise KeyError(
        f"Could not find a score column in row. Tried {SCORE_COLUMNS}; row keys={sorted(row)}"
    )


def is_excluded_smoltalk_row(row):
    for value in row.values():
        if isinstance(value, str) and SMOLTALK_EXCLUDE in value:
            return True
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str) and SMOLTALK_EXCLUDE in item:
                    return True
                if isinstance(item, dict) and any(
                    isinstance(v, str) and SMOLTALK_EXCLUDE in v
                    for v in item.values()
                ):
                    return True
    return False


def row_passes_filter(spec, row):
    threshold = get_score_threshold(spec)
    if threshold is not None:
        if not score_at_least(row, threshold):
            return False
    if spec.name == "smoltalk2_sft_no_openthoughts3_think":
        if is_excluded_smoltalk_row(row):
            return False
    return True


def message_content(message):
    content = message.get("content")
    if content is None:
        content = message.get("value")
    if content is None:
        content = message.get("text", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("content") or ""
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def coerce_messages(value):
    if isinstance(value, list):
        messages = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not (stripped.startswith("[") and stripped.endswith("]")):
            return None
        try:
            messages = json.loads(stripped)
        except json.JSONDecodeError:
            try:
                messages = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return None
    else:
        return None

    if not isinstance(messages, list):
        return None
    if not all(isinstance(message, dict) for message in messages):
        return None
    if not all(
        ("role" in message or "from" in message or "speaker" in message)
        and ("content" in message or "value" in message or "text" in message)
        for message in messages
    ):
        return None
    return messages


def coerce_mapping(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return None
        return parsed if isinstance(parsed, dict) else None
    return None


def stringify_template_value(value):
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, dict):
        return [json.dumps(value, ensure_ascii=False, sort_keys=True)]
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    items.append(stripped)
            elif isinstance(item, dict):
                items.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
            elif item is not None:
                items.append(str(item))
        return items
    return [str(value)]


def coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def render_chat_template_kwargs(value):
    kwargs = coerce_mapping(value)
    if kwargs is None:
        return None

    parts = []
    custom_parts = []
    custom_instructions = (
        kwargs.get("custom_instructions")
        or kwargs.get("system")
        or kwargs.get("system_prompt")
    )
    custom_parts.extend(stringify_template_value(custom_instructions))

    python_tools = stringify_template_value(kwargs.get("python_tools"))
    xml_tools = stringify_template_value(kwargs.get("xml_tools"))

    parts.extend(custom_parts)
    has_non_thinking_context = bool(custom_parts or python_tools or xml_tools)
    if "enable_thinking" in kwargs:
        enable_thinking = coerce_bool(kwargs["enable_thinking"])
        if enable_thinking or has_non_thinking_context:
            parts.append(f"Thinking: {'enabled' if enable_thinking else 'disabled'}")

    if python_tools:
        parts.append("Python tools:\n" + "\n".join(python_tools))

    if xml_tools:
        parts.append("XML tools:\n" + "\n".join(xml_tools))

    return "\n\n".join(parts) if parts else None


def render_messages(messages, system_content=None):
    rendered = []
    if system_content:
        rendered.append(f"<|system_start|>{system_content}<|system_end|>")
    for message in messages:
        role = message.get("role") or message.get("from") or message.get("speaker")
        role = str(role).lower()
        content = message_content(message)
        if role in {"system"}:
            rendered.append(f"<|system_start|>{content}<|system_end|>")
        elif role in {"user", "human"}:
            rendered.append(f"<|user_start|>{content}<|user_end|>")
        elif role in {"assistant", "gpt", "model"}:
            rendered.append(f"<|assistant_start|>{content}<|assistant_end|>")
        elif role in {"tool", "function"}:
            rendered.append(f"<|tool_start|>{content}<|tool_end|>")
        else:
            rendered.append(str(content))
    return "\n".join(rendered)


def row_to_text(row):
    system_content = render_chat_template_kwargs(row.get("chat_template_kwargs"))

    for column in ("messages", "conversations"):
        messages = coerce_messages(row.get(column))
        if messages is not None:
            return render_messages(messages, system_content=system_content)

    text_messages = coerce_messages(row.get("text"))
    if text_messages is not None:
        return render_messages(text_messages, system_content=system_content)

    if isinstance(row.get("text"), str):
        return row["text"]

    prompt = row.get("prompt") or row.get("instruction") or row.get("question")
    answer = (
        row.get("completion")
        or row.get("response")
        or row.get("answer")
        or row.get("output")
    )
    if prompt is not None and answer is not None:
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        return render_messages(messages, system_content=system_content)

    for value in row.values():
        if isinstance(value, str) and len(value) > 0:
            return value

    raise KeyError(f"Could not infer text field. Row keys={sorted(row)}")


def write_shard(path, texts, row_group_size, compression):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    writer = None
    try:
        for start in range(0, len(texts), row_group_size):
            table = pa.table({"text": texts[start:start + row_group_size]})
            if writer is None:
                writer = pq.ParquetWriter(
                    tmp_path,
                    table.schema,
                    compression=compression,
                )
            writer.write_table(table, row_group_size=row_group_size)
    finally:
        if writer is not None:
            writer.close()
    tmp_path.replace(path)


def iter_parquet_text_batches(path, batch_size):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for row_group_idx in range(pf.num_row_groups):
        table = pf.read_row_group(row_group_idx, columns=["text"])
        texts = table.column("text").to_pylist()
        for start in range(0, len(texts), batch_size):
            yield texts[start:start + batch_size]


def clean_output_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast parallel HF Parquet prefetch + vectorized C++ PyArrow filtering
# ---------------------------------------------------------------------------

def _supports_fast_parquet(spec) -> bool:
    """Return True when the corpus uses simple text/score filtering suitable for PyArrow."""
    if spec.name == "smoltalk2_sft_no_openthoughts3_think":
        return False
    if spec.hf_repo == "HuggingFaceTB/smoltalk2":
        return False
    return True


def _strip_hf_uri_to_repo_path(uri: str, hf_repo: str) -> str | None:
    """Convert a datasets DataFiles URI (`hf://datasets/repo@rev/path`) to repo-relative path."""
    text = str(uri)
    prefix = f"hf://datasets/{hf_repo}"
    if text.startswith(prefix):
        rest = text[len(prefix):]
        if rest.startswith("@"):
            slash = rest.find("/")
            return rest[slash + 1:] if slash != -1 else None
        if rest.startswith("/"):
            return rest[1:]
    if "://" not in text:
        return text.lstrip("/")
    return None


def _list_repo_tree_parquets(api, hf_repo: str, path_in_repo: str, revision: str | None) -> list[str]:
    from huggingface_hub.errors import EntryNotFoundError, RevisionNotFoundError

    def _query(rev):
        return sorted(
            entry.path
            for entry in api.list_repo_tree(
                hf_repo,
                path_in_repo=path_in_repo,
                repo_type="dataset",
                revision=rev,
            )
            if getattr(entry, "path", "").endswith(".parquet")
        )

    try:
        return _query(revision)
    except EntryNotFoundError:
        return []
    except RevisionNotFoundError:
        # Some large HF repos reject commit SHAs on `/tree/{sha}/{subdir}` even when
        # the SHA matches current `main` HEAD; fall back to `main` only if exact SHA matches.
        if revision is not None:
            head_sha = api.dataset_info(hf_repo).sha
            if head_sha == revision:
                try:
                    return _query(None)
                except EntryNotFoundError:
                    return []
        raise


def _has_mixed_split_filenames(paths: list[str]) -> bool:
    basenames = [Path(p).name.lower() for p in paths]
    has_val_or_test = any(
        name.startswith(("val", "validation", "test", "dev")) or "-test-" in name or "-validation-" in name
        for name in basenames
    )
    return has_val_or_test


def resolve_hf_parquet_files(
    spec,
    hf_split: str,
    revision: str | None,
    hf_token: str | None,
) -> list[str]:
    """Resolve ordered HF repo-relative Parquet file paths for a corpus split.

    Returns an empty list if the split is not stored as Parquet files.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)

    # Fast path: single tree listing on the config/data directory when unambiguous.
    if hf_split == "train":
        candidate_dirs = []
        if spec.hf_config:
            candidate_dirs.extend([spec.hf_config, f"data/{spec.hf_config}"])
        else:
            candidate_dirs.append("data")

        for subdir in candidate_dirs:
            files = _list_repo_tree_parquets(api, spec.hf_repo, subdir, revision)
            if files and not _has_mixed_split_filenames(files):
                return files

    # Authoritative fallback: let `datasets` resolve README YAML config globs.
    from datasets import load_dataset_builder

    builder = load_dataset_with_optional_token(
        load_dataset_builder,
        spec.hf_repo,
        spec.hf_config,
        revision=revision,
    )
    data_files = getattr(builder.config, "data_files", None) or {}
    split_files = data_files.get(hf_split)
    if not split_files:
        return []

    rel_paths = []
    for uri in split_files:
        rel = _strip_hf_uri_to_repo_path(uri, spec.hf_repo)
        if rel is None or not rel.endswith(".parquet"):
            return []
        rel_paths.append(rel)

    return rel_paths


def _download_hf_shard_with_retries(
    hf_repo: str,
    filename: str,
    revision: str | None,
    local_dir: Path,
    hf_token: str | None,
    cancel_event: threading.Event,
    max_attempts: int = 4,
) -> Path | None:
    from huggingface_hub import hf_hub_download

    for attempt in range(1, max_attempts + 1):
        if cancel_event.is_set():
            return None
        try:
            downloaded = hf_hub_download(
                repo_id=hf_repo,
                filename=filename,
                repo_type="dataset",
                revision=revision,
                local_dir=str(local_dir),
                token=hf_token,
            )
            path = Path(downloaded)
            if cancel_event.is_set():
                path.unlink(missing_ok=True)
                return None
            return path
        except Exception as exc:
            if cancel_event.is_set():
                return None
            if attempt >= max_attempts:
                raise
            wait_s = min(30, 2**attempt)
            print(
                f"  download retry {attempt}/{max_attempts} for {filename}: "
                f"{type(exc).__name__}: {exc} (waiting {wait_s}s)"
            )
            if cancel_event.wait(wait_s):
                return None

    raise RuntimeError(f"Unreachable retry loop exit for {filename}")


def iter_prefetched_hf_parquet_shards(
    hf_repo: str,
    remote_files: list[str],
    revision: str | None,
    hf_token: str | None,
    temp_dir: Path,
    download_workers: int,
    prefetch_shards: int,
):
    """Download HF Parquet shards concurrently and yield local paths in exact order.

    Deletes each temporary file immediately after the caller advances to the next
    shard and removes `temp_dir` completely on completion or early break.
    """
    workers = max(1, int(download_workers))
    prefetch = max(1, int(prefetch_shards))
    temp_dir.mkdir(parents=True, exist_ok=True)
    cancel_event = threading.Event()

    pending: deque[tuple[int, str, object]] = deque()
    next_idx = 0
    total = len(remote_files)

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        while next_idx < total and len(pending) < prefetch:
            remote_path = remote_files[next_idx]
            fut = executor.submit(
                _download_hf_shard_with_retries,
                hf_repo,
                remote_path,
                revision,
                temp_dir,
                hf_token,
                cancel_event,
            )
            pending.append((next_idx, remote_path, fut))
            next_idx += 1

        while pending:
            shard_idx, remote_path, fut = pending.popleft()
            local_path = fut.result()
            if local_path is None:
                break

            while next_idx < total and len(pending) < prefetch:
                next_remote = remote_files[next_idx]
                next_fut = executor.submit(
                    _download_hf_shard_with_retries,
                    hf_repo,
                    next_remote,
                    revision,
                    temp_dir,
                    hf_token,
                    cancel_event,
                )
                pending.append((next_idx, next_remote, next_fut))
                next_idx += 1

            try:
                yield shard_idx, total, remote_path, local_path
            finally:
                try:
                    local_path.unlink(missing_ok=True)
                except OSError:
                    pass
    finally:
        cancel_event.set()
        for _, _, fut in pending:
            fut.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(temp_dir, ignore_errors=True)


def filter_parquet_table_texts(
    table,
    score_col: str | None,
    score_threshold: int | None,
    chunk_size: int = PARQUET_TEXT_CHUNK_SIZE,
):
    """Filter a PyArrow table in C++ and yield non-empty text chunks as Python lists."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if score_threshold is not None:
        if score_col is None or score_col not in table.column_names:
            raise KeyError(
                f"Could not find a score column in parquet table. Tried {SCORE_COLUMNS}; "
                f"columns={sorted(table.column_names)}"
            )
        col = table[score_col]
        try:
            scores = col if pa.types.is_int64(col.type) else pc.cast(col, pa.int64(), safe=False)
            score_mask = pc.and_kleene(pc.is_valid(scores), pc.greater_equal(scores, score_threshold))
        except pa.ArrowInvalid:
            # Rare fallback for dirty string score columns matching legacy `int(v) >= threshold`.
            py_mask = []
            for val in col.to_pylist():
                if val is None:
                    py_mask.append(False)
                else:
                    try:
                        py_mask.append(int(val) >= score_threshold)
                    except (TypeError, ValueError):
                        py_mask.append(False)
            score_mask = pa.array(py_mask, type=pa.bool_())
        table = table.filter(score_mask)

    if table.num_rows == 0:
        return

    text_col = table["text"]
    non_empty_mask = pc.and_kleene(pc.is_valid(text_col), pc.greater(pc.binary_length(text_col), 0))
    table = table.filter(non_empty_mask)

    n_rows = table.num_rows
    for start in range(0, n_rows, chunk_size):
        yield table.slice(start, chunk_size).column("text").to_pylist()


def _parquet_score_column_index(pf, score_col: str) -> int | None:
    schema = pf.schema_arrow
    for idx, name in enumerate(schema.names):
        if name == score_col:
            return idx
    return None


def iter_parquet_file_filtered_texts(
    local_path: Path,
    spec,
    *,
    remaining_input_rows: int | None = None,
    chunk_size: int = PARQUET_TEXT_CHUNK_SIZE,
):
    """Read a local Parquet file row-group-by-row-group, returning `(raw_rows_read, texts)` chunks.

    Uses Parquet footer min/max statistics to skip row groups that cannot satisfy
    the score filter and skips re-filtering row groups whose min already passes.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(local_path)
    schema = pf.schema_arrow
    if "text" not in schema.names:
        raise KeyError(f"Parquet file {local_path} has no 'text' column; columns={schema.names}")

    text_field = schema.field("text")
    if not (pa.types.is_string(text_field.type) or pa.types.is_large_string(text_field.type)):
        raise TypeError(
            f"Parquet file {local_path} has non-string 'text' column ({text_field.type}); "
            "use --backend streaming for structured message columns"
        )

    score_threshold = get_score_threshold(spec)
    score_col = None
    score_col_idx = None
    if score_threshold is not None:
        score_col = next((col for col in SCORE_COLUMNS if col in schema.names), None)
        if score_col is None:
            raise KeyError(
                f"Could not find a score column in {local_path}. Tried {SCORE_COLUMNS}; "
                f"columns={schema.names}"
            )
        score_col_idx = _parquet_score_column_index(pf, score_col)

    metadata = pf.metadata
    rows_left = remaining_input_rows

    for rg_idx in range(pf.num_row_groups):
        if rows_left is not None and rows_left <= 0:
            break

        rg_meta = metadata.row_group(rg_idx)
        rg_num_rows = rg_meta.num_rows
        take_rows = rg_num_rows if rows_left is None else min(rg_num_rows, rows_left)
        if rows_left is not None:
            rows_left -= take_rows

        need_score_filter = score_threshold is not None
        if score_threshold is not None and score_col_idx is not None:
            stats = rg_meta.column(score_col_idx).statistics
            if stats is not None and stats.has_min_max:
                try:
                    stat_max = int(stats.max)
                    stat_min = int(stats.min)
                    if stat_max < score_threshold:
                        yield take_rows, []
                        continue
                    if stat_min >= score_threshold and stats.null_count == 0:
                        need_score_filter = False
                except (TypeError, ValueError):
                    pass

        cols = ["text", score_col] if need_score_filter else ["text"]
        table = pf.read_row_group(rg_idx, columns=cols)
        if take_rows < table.num_rows:
            table = table.slice(0, take_rows)

        first_chunk = True
        for text_chunk in filter_parquet_table_texts(
            table,
            score_col=score_col if need_score_filter else None,
            score_threshold=score_threshold if need_score_filter else None,
            chunk_size=chunk_size,
        ):
            yield (take_rows if first_chunk else 0), text_chunk
            first_chunk = False
        if first_chunk:
            yield take_rows, []


def prepare_one(spec, args, tokenizer, revisions):
    from datasets import load_dataset

    out_root = Path(args.data_dir) / spec.local_subdir
    if args.overwrite:
        clean_output_dir(out_root)
    elif out_root.exists() and any(out_root.rglob("*.parquet")):
        raise FileExistsError(
            f"{out_root} already contains parquet files. Pass --overwrite to replace it."
        )

    target_tokens = None
    if args.corpus_tokens is not None:
        target_tokens = int(args.corpus_tokens)
    elif args.target_tokens is not None:
        target_tokens = int(args.target_tokens * spec.ratio / 100.0)
    effective_deferred_check_docs = spec.deferred_check_docs or args.deferred_check_docs

    revision = revisions.get(spec.hf_repo)
    hf_splits = tuple(spec.hf_splits) if spec.hf_splits else (args.hf_split,)
    hf_token = get_hf_token()

    parquet_plan: list[tuple[str, list[str]]] = []
    use_parquet_backend = False
    if args.backend in ("auto", "parquet") and _supports_fast_parquet(spec):
        resolved_all = True
        for split_name in hf_splits:
            files = resolve_hf_parquet_files(spec, split_name, revision, hf_token)
            if not files:
                resolved_all = False
                break
            parquet_plan.append((split_name, files))
        if resolved_all and parquet_plan:
            use_parquet_backend = True
        elif args.backend == "parquet":
            raise RuntimeError(
                f"Requested --backend parquet for {spec.name}, but no Parquet files were "
                f"resolved for {spec.hf_repo}/{spec.hf_config or ''}"
            )
    elif args.backend == "parquet":
        raise RuntimeError(
            f"Corpus {spec.name} requires structured row/chat handling; use --backend auto or streaming."
        )

    backend_used = "parquet" if use_parquet_backend else "streaming"
    print(
        f"Preparing {spec.name}: {spec.hf_repo}"
        f"{'/' + spec.hf_config if spec.hf_config else ''}"
        f" -> {out_root}"
    )
    print(f"  backend: {backend_used}")
    if revision:
        print(f"  revision: {revision}")
    if spec.hf_splits:
        print(f"  hf splits: {', '.join(hf_splits)}")
    else:
        print(f"  hf split: {args.hf_split}")
    if use_parquet_backend:
        total_remote_shards = sum(len(files) for _, files in parquet_plan)
        print(
            f"  remote parquet shards: {total_remote_shards:,} "
            f"(workers={args.download_workers}, prefetch={args.prefetch_shards})"
        )
    if spec.max_row_tokens is not None:
        print(f"  max row tokens: {spec.max_row_tokens:,}")
    if target_tokens is not None:
        print(f"  token budget: {target_tokens:,}")
    if args.deferred_token_budget and target_tokens is not None:
        print(f"  deferred check docs: {effective_deferred_check_docs:,}")

    bos = tokenizer.get_bos_token_id() if tokenizer is not None else None
    train_buffer = []
    val_buffer = []
    train_shard = 0
    val_shard = 0
    written_train_docs = 0
    written_val_docs = 0
    seen_val_rows = 0
    train_tokens = 0
    start_time = time.monotonic()
    pending_token_count_texts = []
    deferred_token_budget = bool(args.deferred_token_budget and tokenizer is not None and target_tokens is not None)
    unchecked_train_paths = []
    unchecked_train_docs = 0
    counted_train_docs = 0
    skipped_long_rows = 0
    done = False

    def filter_texts_by_max_tokens(texts):
        nonlocal skipped_long_rows
        if spec.max_row_tokens is None:
            return list(texts)
        if tokenizer is None:
            raise ValueError("max_row_tokens requires a tokenizer")

        kept = []
        for start in range(0, len(texts), args.token_count_batch_size):
            batch = texts[start:start + args.token_count_batch_size]
            token_lists = tokenizer.encode(
                batch,
                prepend=bos,
                num_threads=args.tokenizer_threads,
            )
            for text, token_ids in zip(batch, token_lists):
                if len(token_ids) <= spec.max_row_tokens:
                    kept.append(text)
                else:
                    skipped_long_rows += 1
        return kept

    def flush_train():
        nonlocal train_buffer, train_shard, written_train_docs, unchecked_train_docs
        if not train_buffer:
            return
        path = out_root / "train" / f"shard_{train_shard:05d}.parquet"
        num_docs = len(train_buffer)
        write_shard(path, train_buffer, args.row_group_size, args.compression)
        written_train_docs += num_docs
        if deferred_token_budget:
            unchecked_train_paths.append(path)
            unchecked_train_docs += num_docs
            print(
                f"[{spec.name}] wrote train {path.name}: docs={num_docs} "
                f"total_docs={written_train_docs} unchecked_docs={unchecked_train_docs}"
            )
            train_buffer = []
            train_shard += 1
            return
        elapsed = max(time.monotonic() - start_time, 1e-6)
        token_rate = train_tokens / elapsed if train_tokens else 0
        progress = ""
        if target_tokens is not None and token_rate > 0:
            remaining_tokens = max(target_tokens - train_tokens, 0)
            progress = (
                f" progress={100.0 * train_tokens / target_tokens:.2f}%"
                f" eta={format_duration(remaining_tokens / token_rate)}"
            )
        print(
            f"[{spec.name}] wrote train {path.name}: docs={len(train_buffer)} "
            f"total_docs={written_train_docs} tokens={train_tokens:,} "
            f"tok/s={token_rate:,.0f}{progress}"
        )
        train_buffer = []
        train_shard += 1

    def flush_val():
        nonlocal val_buffer, val_shard, written_val_docs
        if not val_buffer:
            return
        val_texts = filter_texts_by_max_tokens(val_buffer)
        if not val_texts:
            print(f"  skipped val shard candidate: no rows <= {spec.max_row_tokens} tokens")
            val_buffer = []
            return
        path = out_root / "val" / f"shard_{val_shard:05d}.parquet"
        write_shard(path, val_texts, args.row_group_size, args.compression)
        written_val_docs += len(val_texts)
        print(f"  wrote val {path.name}: docs={len(val_texts)} total_docs={written_val_docs}")
        val_buffer = []
        val_shard += 1

    def progress_string(token_rate):
        if target_tokens is None or token_rate <= 0:
            return ""
        remaining_tokens = max(target_tokens - train_tokens, 0)
        return (
            f" progress={100.0 * train_tokens / target_tokens:.2f}%"
            f" eta={format_duration(remaining_tokens / token_rate)}"
        )

    def delete_paths(paths):
        for path in paths:
            try:
                Path(path).unlink()
            except FileNotFoundError:
                pass

    def check_deferred_token_budget(force=False):
        nonlocal train_tokens, counted_train_docs, written_train_docs
        nonlocal unchecked_train_paths, unchecked_train_docs, done
        nonlocal skipped_long_rows
        if not deferred_token_budget or not unchecked_train_paths:
            return
        if not force and unchecked_train_docs < effective_deferred_check_docs:
            return

        paths = list(unchecked_train_paths)
        docs_to_check = unchecked_train_docs
        unchecked_train_paths = []
        unchecked_train_docs = 0
        check_start = time.monotonic()
        start_tokens = train_tokens
        start_docs = counted_train_docs
        print(
            f"[{spec.name}] checking token budget: new_docs={docs_to_check} "
            f"current_tokens={train_tokens:,} target={target_tokens:,}"
        )

        checked_docs_since_log = 0
        for path_idx, path in enumerate(paths):
            kept_texts = []
            path_filtered = False
            for texts in iter_parquet_text_batches(path, args.token_count_batch_size):
                token_lists = tokenizer.encode(
                    texts,
                    prepend=bos,
                    num_threads=args.tokenizer_threads,
                )
                for text, token_ids in zip(texts, token_lists):
                    checked_docs_since_log += 1
                    token_count = len(token_ids)
                    if spec.max_row_tokens is not None and token_count > spec.max_row_tokens:
                        skipped_long_rows += 1
                        path_filtered = True
                        continue
                    if train_tokens + token_count <= target_tokens:
                        kept_texts.append(text)
                        train_tokens += token_count
                        counted_train_docs += 1
                        if train_tokens == target_tokens:
                            write_shard(path, kept_texts, args.row_group_size, args.compression)
                            delete_paths(paths[path_idx + 1:])
                            written_train_docs = counted_train_docs
                            done = True
                            break
                        continue

                    if kept_texts:
                        write_shard(path, kept_texts, args.row_group_size, args.compression)
                    else:
                        delete_paths([path])
                    delete_paths(paths[path_idx + 1:])
                    written_train_docs = counted_train_docs
                    done = True
                    if train_tokens != target_tokens:
                        print(
                            f"[{spec.name}] stopped at document boundary; "
                            f"short by {target_tokens - train_tokens:,} tokens"
                        )
                    break
                if done:
                    break
                if checked_docs_since_log >= 50_000:
                    checked_docs_since_log = 0
                    print(
                        f"[{spec.name}] token check progress: "
                        f"path={path_idx + 1}/{len(paths)} "
                        f"total_tokens={train_tokens:,} "
                        f"counted_docs={counted_train_docs} "
                        f"skipped_long_rows={skipped_long_rows}"
                    )
            if done:
                break
            if path_filtered:
                if kept_texts:
                    write_shard(path, kept_texts, args.row_group_size, args.compression)
                else:
                    delete_paths([path])

        if not done:
            written_train_docs = counted_train_docs
        elapsed = max(time.monotonic() - check_start, 1e-6)
        checked_tokens = train_tokens - start_tokens
        token_rate = checked_tokens / elapsed if checked_tokens else 0
        overall_elapsed = max(time.monotonic() - start_time, 1e-6)
        overall_rate = train_tokens / overall_elapsed if train_tokens else 0
        skipped_note = ""
        if spec.max_row_tokens is not None:
            skipped_note = f" skipped_long_rows={skipped_long_rows}"
        print(
            f"[{spec.name}] checked token budget: docs={counted_train_docs - start_docs} "
            f"tokens={checked_tokens:,} check_tok/s={token_rate:,.0f} "
            f"total_tokens={train_tokens:,} total_docs={counted_train_docs} "
            f"overall_tok/s={overall_rate:,.0f}{progress_string(overall_rate)}{skipped_note}"
        )

    def append_counted_train_texts(texts):
        nonlocal train_tokens, done, skipped_long_rows
        if not texts or done:
            return
        token_lists = tokenizer.encode(
            texts,
            prepend=bos,
            num_threads=args.tokenizer_threads,
        )
        for text, tokens in zip(texts, token_lists):
            token_count = len(tokens)
            if spec.max_row_tokens is not None and token_count > spec.max_row_tokens:
                skipped_long_rows += 1
                continue
            if target_tokens is not None and train_tokens + token_count > target_tokens:
                done = True
                break
            train_tokens += token_count
            train_buffer.append(text)
            if target_tokens is not None and train_tokens == target_tokens:
                done = True
            if len(train_buffer) >= args.docs_per_shard:
                flush_train()

    def consume_filtered_texts(texts):
        nonlocal seen_val_rows, done, pending_token_count_texts
        if not texts or done:
            return

        start_idx = 0
        if seen_val_rows < args.val_docs:
            need_val = args.val_docs - seen_val_rows
            val_slice = texts[:need_val]
            start_idx = len(val_slice)
            for text in val_slice:
                seen_val_rows += 1
                val_buffer.append(text)
                if len(val_buffer) >= args.docs_per_shard or seen_val_rows >= args.val_docs:
                    flush_val()
            if args.val_only and seen_val_rows >= args.val_docs:
                done = True
                return

        train_texts = texts[start_idx:]
        if not train_texts or done:
            return

        if deferred_token_budget or tokenizer is None:
            for text in train_texts:
                train_buffer.append(text)
                if len(train_buffer) >= args.docs_per_shard:
                    flush_train()
                if deferred_token_budget and unchecked_train_docs + len(train_buffer) >= effective_deferred_check_docs:
                    flush_train()
                    check_deferred_token_budget()
                    if done:
                        return
            return

        batch_size = args.token_count_batch_size
        pending_token_count_texts.extend(train_texts)
        while len(pending_token_count_texts) >= batch_size and not done:
            batch = pending_token_count_texts[:batch_size]
            pending_token_count_texts = pending_token_count_texts[batch_size:]
            append_counted_train_texts(batch)

    input_rows = 0
    if use_parquet_backend:
        effective_prefetch = args.prefetch_shards
        if args.val_only or (args.max_input_rows is not None and args.max_input_rows <= 50_000):
            effective_prefetch = 1
        elif target_tokens is not None and target_tokens <= 50_000_000:
            effective_prefetch = 1

        temp_root = Path(args.temp_dir) if args.temp_dir else (out_root / ".hf_parquet_tmp")
        try:
            for split_name, remote_files in parquet_plan:
                if done:
                    break
                split_tmp = temp_root / split_name
                print(f"[{spec.name}] fetching HF parquet split {split_name} ({len(remote_files):,} shards)")
                for shard_idx, total_shards, remote_path, local_path in iter_prefetched_hf_parquet_shards(
                    spec.hf_repo,
                    remote_files,
                    revision=revision,
                    hf_token=hf_token,
                    temp_dir=split_tmp,
                    download_workers=args.download_workers,
                    prefetch_shards=effective_prefetch,
                ):
                    if done:
                        break
                    remaining_rows = None
                    if args.max_input_rows is not None:
                        remaining_rows = max(args.max_input_rows - input_rows, 0)
                        if remaining_rows == 0:
                            done = True
                            break

                    shard_t0 = time.monotonic()
                    shard_raw = 0
                    shard_kept = 0
                    for raw_count, text_chunk in iter_parquet_file_filtered_texts(
                        local_path,
                        spec,
                        remaining_input_rows=remaining_rows,
                    ):
                        input_rows += raw_count
                        shard_raw += raw_count
                        shard_kept += len(text_chunk)
                        if text_chunk:
                            consume_filtered_texts(text_chunk)
                        if done:
                            break
                        if args.max_input_rows is not None and input_rows >= args.max_input_rows:
                            done = True
                            break

                    shard_dt = max(time.monotonic() - shard_t0, 1e-6)
                    print(
                        f"[{spec.name}] shard {shard_idx + 1}/{total_shards} ({remote_path}): "
                        f"raw={shard_raw:,} kept={shard_kept:,} in {shard_dt:.2f}s | "
                        f"train_docs={written_train_docs + len(train_buffer):,} "
                        f"train_tokens={train_tokens:,}"
                    )
        finally:
            if args.temp_dir is None:
                shutil.rmtree(temp_root, ignore_errors=True)
    else:
        for split_name in hf_splits:
            if done:
                break
            print(f"[{spec.name}] streaming HF split {split_name}")
            dataset = load_dataset_with_optional_token(
                load_dataset,
                spec.hf_repo,
                spec.hf_config,
                split=split_name,
                streaming=True,
                revision=revision,
            )
            for row in dataset:
                if done:
                    break
                if args.max_input_rows is not None and input_rows >= args.max_input_rows:
                    break
                input_rows += 1
                if not row_passes_filter(spec, row):
                    continue

                text = row_to_text(row)
                if not text:
                    continue

                consume_filtered_texts([text])
                if input_rows % 10_000 == 0:
                    print(
                        f"[{spec.name}] stream progress: input_rows={input_rows} "
                        f"train_docs={written_train_docs + len(train_buffer)} "
                        f"val_docs={written_val_docs + len(val_buffer)} "
                        f"unchecked_docs={unchecked_train_docs + len(train_buffer)}"
                    )

    flush_val()
    flush_train()
    if deferred_token_budget:
        check_deferred_token_budget(force=True)
    else:
        append_counted_train_texts(pending_token_count_texts)
        flush_train()

    metadata = {
        "spec_name": spec.name,
        "hf_repo": spec.hf_repo,
        "hf_config": spec.hf_config,
        "hf_split": args.hf_split,
        "hf_splits": list(hf_splits),
        "uses_spec_hf_splits": bool(spec.hf_splits),
        "backend": backend_used,
        "max_row_tokens": spec.max_row_tokens,
        "skipped_long_rows": skipped_long_rows,
        "deferred_check_docs": effective_deferred_check_docs if deferred_token_budget else None,
        "revision": revision,
        "filter_note": spec.filter_note,
        "ratio": spec.ratio,
        "target_tokens": target_tokens,
        "train_tokens": train_tokens if tokenizer is not None else None,
        "train_docs": written_train_docs,
        "val_docs": written_val_docs,
        "docs_per_shard": args.docs_per_shard,
        "row_group_size": args.row_group_size,
        "compression": args.compression,
        "deferred_token_budget": deferred_token_budget,
    }
    with open(out_root / "prepare_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write("\n")
    skipped_note = ""
    if spec.max_row_tokens is not None:
        skipped_note = f" skipped_long_rows={skipped_long_rows}"
    print(
        f"Done {spec.name}: train_docs={written_train_docs} "
        f"val_docs={written_val_docs} train_tokens={train_tokens:,}{skipped_note}"
    )


def main():
    specs = get_corpus_specs()
    spec_by_name = {spec.name: spec for spec in specs}

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DATA_DIR, help="Output base_data directory. Defaults to BASE_DATA_DIR or ./base_data.")
    parser.add_argument("--corpus", action="append", choices=["all", *spec_by_name], default=None, help="Corpus name to prepare. Repeatable. Default: all.")
    parser.add_argument("--hf-split", default="train", help="Hugging Face split to stream. Default: train.")
    parser.add_argument("--revision", action="append", default=[], help="Pin a dataset revision as repo=commit_sha. Repeat for each repo.")
    parser.add_argument("--revisions-file", type=Path, default=None, help="Optional JSON mapping {hf_repo: commit_sha}; --revision flags override entries.")
    parser.add_argument("--backend", choices=("auto", "parquet", "streaming"), default="auto", help="Download backend: fast parallel HF Parquet + PyArrow C++ filter or legacy datasets streaming.")
    parser.add_argument("--download-workers", type=int, default=4, help="Concurrent HF Parquet shard downloads (parquet backend).")
    parser.add_argument("--prefetch-shards", type=int, default=4, help="Maximum prefetched HF Parquet shards kept on disk at once.")
    parser.add_argument("--temp-dir", type=Path, default=None, help="Temporary directory for downloaded HF Parquet shards (default: <out_root>/.hf_parquet_tmp).")
    parser.add_argument("--tokenizer-from", default="pretrained", help="Tokenizer used to count token budgets: 'pretrained' for r50k_base/tiktoken, or a local tokenizer dir.")
    parser.add_argument("--target-tokens", type=parse_token_count, default=None, help="Total target token budget, e.g. 100b. Per-corpus cap is ratio percent of this.")
    parser.add_argument("--corpus-tokens", type=parse_token_count, default=None, help="Direct per-corpus token budget (e.g. 2.6b), ignoring spec.ratio scaling.")
    parser.add_argument("--docs-per-shard", type=int, default=4096, help="Rows per output parquet shard.")
    parser.add_argument("--row-group-size", type=int, default=1024, help="Parquet row group size.")
    parser.add_argument("--val-docs", type=int, default=2048, help="Number of validation docs per corpus.")
    parser.add_argument("--token-count-batch-size", type=int, default=1024, help="Texts per tokenizer batch when counting token budgets.")
    parser.add_argument("--tokenizer-threads", type=int, default=8, help="Tokenizer threads per prepare process.")
    parser.add_argument("--deferred-token-budget", action="store_true", help="Write docs first, then count tokens in local parquet chunks and drop extra whole documents when the budget is reached.")
    parser.add_argument("--deferred-check-docs", type=int, default=2_000_000, help="Docs to write before each deferred token-count pass.")
    parser.add_argument("--compression", default="zstd", help="Parquet compression. Use none for no compression.")
    parser.add_argument("--max-input-rows", type=int, default=None, help="Debug cap on streamed HF rows before filtering.")
    parser.add_argument("--val-only", action="store_true", help="Stop after collecting val-docs; do not stream train rows.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing corpus output directory.")
    args = parser.parse_args()

    if args.target_tokens is not None and args.corpus_tokens is not None:
        parser.error("Use either --target-tokens or --corpus-tokens, not both.")

    if args.compression.lower() == "none":
        args.compression = None

    selected = args.corpus or ["all"]
    if "all" in selected:
        selected_specs = specs
    else:
        selected_specs = [spec_by_name[name] for name in selected]

    needs_tokenizer = (
        args.target_tokens is not None
        or args.corpus_tokens is not None
        or any(spec.max_row_tokens is not None for spec in selected_specs)
    )
    tokenizer = None
    if needs_tokenizer:
        from tokenizer import get_tokenizer

        tokenizer = get_tokenizer(args.tokenizer_from)
        print(f"Tokenizer vocab_size={tokenizer.get_vocab_size()} mod8={tokenizer.get_vocab_size() % 8}")

    revisions = parse_revisions(args.revision, revisions_file=args.revisions_file)
    for spec in selected_specs:
        prepare_one(spec, args, tokenizer, revisions)


if __name__ == "__main__":
    main()
