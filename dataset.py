from __future__ import annotations

"""
The base/pretraining dataset is a set of local parquet files.

Training still streams parquet row groups and tokenizes on the fly. The only
contract this module enforces is the corpus layout and the target mix weights.
Large Hugging Face corpora are intentionally prepared out of band on the
training machine; importing this module never downloads data.
"""

import os
import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from multiprocessing import Pool

try:
    from common import get_base_dir
except ModuleNotFoundError:
    def get_base_dir():
        return Path(__file__).resolve().parent

# -----------------------------------------------------------------------------
# The specifics of the legacy FineWeb-Edu dataset

# The URL where the old FineWeb-Edu shards live. Kept for explicit legacy
# downloads, but the default training mix below does not use it.
BASE_URL = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main"
MAX_SHARD = 1822 # the last datashard is shard_01822.parquet
index_to_filename = lambda index: f"shard_{index:05d}.parquet" # format of the filenames
base_dir = get_base_dir()
DATA_DIR = os.path.expanduser(os.environ.get("BASE_DATA_DIR", os.path.join(base_dir, "base_data")))
os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# New 100B-ish pretraining mix

TEXT_COLUMN = "text"


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    ratio: float
    local_subdir: str
    hf_repo: str
    hf_config: str | None = None
    hf_splits: tuple[str, ...] = ()
    max_row_tokens: int | None = None
    deferred_check_docs: int | None = None
    filter_note: str | None = None
    children: tuple["CorpusSpec", ...] = ()


@dataclass(frozen=True)
class CorpusSource:
    name: str
    ratio: float
    parquet_paths: tuple[str, ...]
    root_dir: str
    text_column: str = TEXT_COLUMN


FINEPHRASE_PROMPTS = ("faq", "math", "table", "tutorial")

SMOLTALK2_SFT_SPLITS_NO_OPENTHOUGHTS3_THINK = (
    "LongAlign_64k_Qwen3_32B_yarn_131k_think",
    "aya_dataset_Qwen3_32B_think",
    "multi_turn_reasoning_if_think",
    "s1k_1.1_think",
    "smolagents_toolcalling_traces_think",
    "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
    "smoltalk_multilingual8_Qwen3_32B_think",
    "smoltalk_systemchats_Qwen3_32B_think",
    "table_gpt_Qwen3_32B_think",
    "LongAlign_64k_context_lang_annotated_lang_6_no_think",
    "Mixture_of_Thoughts_science_no_think",
    "OpenHermes_2.5_no_think",
    "OpenThoughts3_1.2M_no_think_no_think",
    "hermes_function_calling_v1_no_think",
    "smoltalk_multilingual_8languages_lang_5_no_think",
    "smoltalk_smollm3_everyday_conversations_no_think",
    "smoltalk_smollm3_explore_instruct_rewriting_no_think",
    "smoltalk_smollm3_smol_magpie_ultra_no_think",
    "smoltalk_smollm3_smol_rewrite_no_think",
    "smoltalk_smollm3_smol_summarize_no_think",
    "smoltalk_smollm3_systemchats_30k_no_think",
    "table_gpt_no_think",
    "tulu_3_sft_personas_instruction_following_no_think",
    "xlam_traces_no_think",
)

CORPUS_MIX = (
    CorpusSpec(
        name="dclm_edu_score3",
        ratio=29.0,
        local_subdir="dclm_edu_score3",
        hf_repo="HuggingFaceTB/dclm-edu",
        filter_note="edu_int_score >= 3",
    ),
    CorpusSpec(
        name="nemotron_cc_math_4plus",
        ratio=4.0,
        local_subdir="nemotron_cc_math_4plus",
        hf_repo="nvidia/Nemotron-CC-Math-v1",
        hf_config="4plus",
    ),
    CorpusSpec(
        name="nemotron_cc_math_4plus_MIND",
        ratio=4.0,
        local_subdir="nemotron_cc_math_4plus_MIND",
        hf_repo="nvidia/Nemotron-CC-Math-v1",
        hf_config="4plus_MIND",
    ),
    CorpusSpec(
        name="finephrase",
        ratio=45.0,
        local_subdir="finephrase",
        hf_repo="HuggingFaceFW/finephrase",
        filter_note="int_score >= 3; split equally across faq/math/table/tutorial",
        children=tuple(
            CorpusSpec(
                name=f"finephrase_{prompt}",
                ratio=45.0 / len(FINEPHRASE_PROMPTS),
                local_subdir=f"finephrase/{prompt}",
                hf_repo="HuggingFaceFW/finephrase",
                hf_config=prompt,
                filter_note="int_score >= 3",
            )
            for prompt in FINEPHRASE_PROMPTS
        ),
    ),
    CorpusSpec(
        name="fineweb2_hq_rus_Cyrl",
        ratio=1.0,
        local_subdir="fineweb2_hq_rus_Cyrl",
        hf_repo="epfml/FineWeb2-HQ",
        hf_config="rus_Cyrl",
    ),
    CorpusSpec(
        name="dolmino_cranecode",
        ratio=10.0,
        local_subdir="dolmino_cranecode",
        hf_repo="allenai/dolma3_dolmino_mix-100B-1025",
        hf_config="cranecode",
    ),
    CorpusSpec(
        name="smoltalk2_mid_llama_nemotron_reasoning_r1",
        ratio=2.25,
        local_subdir="smoltalk2_mid_llama_nemotron_reasoning_r1",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="Mid",
        hf_splits=("Llama_Nemotron_Post_Training_Dataset_reasoning_r1",),
        max_row_tokens=1800,
        deferred_check_docs=250_000,
        filter_note="Mid split capped to rows up to 1800 tokens",
    ),
    CorpusSpec(
        name="smoltalk2_mid_openthoughts3",
        ratio=2.25,
        local_subdir="smoltalk2_mid_openthoughts3",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="Mid",
        hf_splits=("OpenThoughts3_1.2M",),
        max_row_tokens=1800,
        deferred_check_docs=250_000,
        filter_note="Mid split capped to rows up to 1800 tokens",
    ),
    CorpusSpec(
        name="smoltalk2_sft_no_openthoughts3_think",
        ratio=2.5,
        local_subdir="smoltalk2_sft_no_openthoughts3_think",
        hf_repo="HuggingFaceTB/smoltalk2",
        hf_config="SFT",
        hf_splits=SMOLTALK2_SFT_SPLITS_NO_OPENTHOUGHTS3_THINK,
        filter_note="all SFT splits except OpenThoughts3_1.2M_think",
    ),
)

# -----------------------------------------------------------------------------
# These functions are useful utilities to other modules, can/should be imported

def list_parquet_files(data_dir=None):
    """ Looks into a data dir and returns full paths to all parquet files. """
    data_dir = DATA_DIR if data_dir is None else data_dir
    parquet_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith('.parquet') and not f.endswith('.tmp')
    ])
    parquet_paths = [os.path.join(data_dir, f) for f in parquet_files]
    return parquet_paths

def _list_parquets_in_dir(data_dir):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return []
    return tuple(str(path) for path in sorted(data_dir.glob("*.parquet")) if not path.name.endswith(".tmp"))

def _split_parquet_paths(root_dir, split):
    """
    Supports either:
    - root/train/*.parquet and root/val/*.parquet, or
    - root/*.parquet with the last shard used for val, matching the old loader.
    """
    root_dir = Path(root_dir)
    split_dir_paths = _list_parquets_in_dir(root_dir / split)
    if split_dir_paths:
        return split_dir_paths

    paths = _list_parquets_in_dir(root_dir)
    if not paths:
        return ()
    if len(paths) == 1:
        return paths
    return paths[:-1] if split == "train" else paths[-1:]

def _leaf_specs(specs):
    for spec in specs:
        if spec.children:
            yield from _leaf_specs(spec.children)
        else:
            yield spec

def get_corpus_specs():
    return tuple(_leaf_specs(CORPUS_MIX))

def get_weighted_corpus_sources(split, data_dir=None):
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    data_dir = Path(DATA_DIR if data_dir is None else data_dir)
    sources = []
    missing = []
    for spec in get_corpus_specs():
        root_dir = data_dir / spec.local_subdir
        paths = _split_parquet_paths(root_dir, split)
        if not paths:
            missing.append((spec.name, str(root_dir)))
            continue
        sources.append(
            CorpusSource(
                name=spec.name,
                ratio=spec.ratio,
                parquet_paths=paths,
                root_dir=str(root_dir),
            )
        )

    if missing:
        lines = "\n".join(f"  - {name}: {root}" for name, root in missing)
        raise FileNotFoundError(
            f"Missing parquet files for split={split!r} under {data_dir}:\n{lines}\n"
            "Each corpus directory should contain either *.parquet or split subdirs train/*.parquet and val/*.parquet."
        )
    return tuple(sources)

def corpus_mix_rows(data_dir=None, split="train"):
    data_dir = Path(DATA_DIR if data_dir is None else data_dir)
    rows = []
    total_ratio = sum(spec.ratio for spec in get_corpus_specs())
    for spec in get_corpus_specs():
        root_dir = data_dir / spec.local_subdir
        paths = _split_parquet_paths(root_dir, split)
        rows.append(
            {
                "name": spec.name,
                "ratio": spec.ratio,
                "normalized_pct": 100.0 * spec.ratio / total_ratio,
                "hf_repo": spec.hf_repo,
                "hf_config": spec.hf_config or "",
                "hf_splits": spec.hf_splits,
                "max_row_tokens": spec.max_row_tokens,
                "deferred_check_docs": spec.deferred_check_docs,
                "filter_note": spec.filter_note or "",
                "local_dir": str(root_dir),
                "num_parquets": len(paths),
                "exists": bool(paths),
            }
        )
    return rows

def print_corpus_mix(data_dir=None, split="train"):
    rows = corpus_mix_rows(data_dir=data_dir, split=split)
    total_ratio = sum(row["ratio"] for row in rows)
    print(f"data_dir: {DATA_DIR if data_dir is None else data_dir}")
    print(f"split: {split}")
    print(f"total requested ratio: {total_ratio:.2f}")
    for row in rows:
        status = "ok" if row["exists"] else "missing"
        config = f"/{row['hf_config']}" if row["hf_config"] else ""
        split_note = f" splits={len(row['hf_splits'])}" if row["hf_splits"] else ""
        print(
            f"{status:7} {row['ratio']:6.2f}% "
            f"({row['normalized_pct']:6.2f}% normalized) "
            f"{row['name']}: {row['hf_repo']}{config}{split_note} "
            f"parquets={row['num_parquets']} dir={row['local_dir']}"
        )

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def build_layout_manifest(data_dir=None, splits=("train", "val"), hash_files=False):
    import pyarrow.parquet as pq

    data_dir = Path(DATA_DIR if data_dir is None else data_dir).resolve()
    specs = get_corpus_specs()
    manifest = {
        "format": 1,
        "data_dir_name": data_dir.name,
        "hash_files": bool(hash_files),
        "splits": list(splits),
        "corpus_specs": [
            {
                "name": spec.name,
                "ratio": spec.ratio,
                "local_subdir": spec.local_subdir,
                "hf_repo": spec.hf_repo,
                "hf_config": spec.hf_config,
                "hf_splits": list(spec.hf_splits),
                "max_row_tokens": spec.max_row_tokens,
                "deferred_check_docs": spec.deferred_check_docs,
                "filter_note": spec.filter_note,
            }
            for spec in specs
        ],
        "files": [],
    }

    for split in splits:
        for spec in specs:
            root_dir = data_dir / spec.local_subdir
            for path_str in _split_parquet_paths(root_dir, split):
                path = Path(path_str)
                pf = pq.ParquetFile(path)
                metadata = pf.metadata
                row_groups = []
                for rg_idx in range(metadata.num_row_groups):
                    rg = metadata.row_group(rg_idx)
                    row_groups.append(
                        {
                            "num_rows": rg.num_rows,
                            "total_byte_size": rg.total_byte_size,
                        }
                    )
                record = {
                    "split": split,
                    "corpus": spec.name,
                    "relative_path": path.relative_to(data_dir).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "num_rows": metadata.num_rows,
                    "num_row_groups": metadata.num_row_groups,
                    "schema": str(pf.schema_arrow),
                    "row_groups": row_groups,
                }
                if hash_files:
                    record["sha256"] = _sha256_file(path)
                manifest["files"].append(record)
    return manifest

def _manifest_splits(value):
    return ("train", "val") if value == "all" else (value,)

def verify_layout_manifest(manifest_path, data_dir=None, hash_files=False):
    with open(manifest_path, "r", encoding="utf-8") as f:
        expected = json.load(f)

    splits = tuple(expected.get("splits", ["train", "val"]))
    current = build_layout_manifest(
        data_dir=data_dir,
        splits=splits,
        hash_files=hash_files or expected.get("hash_files", False),
    )

    expected_cmp = dict(expected)
    current_cmp = dict(current)
    expected_cmp["data_dir_name"] = current_cmp["data_dir_name"]

    if expected_cmp == current_cmp:
        return True, "layout manifest matches"

    expected_files = {
        (item["split"], item["corpus"], item["relative_path"]): item
        for item in expected_cmp.get("files", [])
    }
    current_files = {
        (item["split"], item["corpus"], item["relative_path"]): item
        for item in current_cmp.get("files", [])
    }
    missing = sorted(set(expected_files) - set(current_files))
    extra = sorted(set(current_files) - set(expected_files))
    changed = sorted(
        key for key in set(expected_files) & set(current_files)
        if expected_files[key] != current_files[key]
    )

    parts = ["layout manifest mismatch"]
    if missing:
        parts.append(f"missing files: {len(missing)} first={missing[0]}")
    if extra:
        parts.append(f"extra files: {len(extra)} first={extra[0]}")
    if changed:
        parts.append(f"changed files: {len(changed)} first={changed[0]}")
    if expected_cmp.get("corpus_specs") != current_cmp.get("corpus_specs"):
        parts.append("corpus specs changed")
    return False, "; ".join(parts)

def parquets_iter_batched(split, start=0, step=1):
    """
    Iterate through the dataset, in batches of underlying row_groups for efficiency.
    - split can be "train" or "val". the last parquet file will be val.
    - start/step are useful for skipping rows in DDP. e.g. start=rank, step=world_size
    """
    import pyarrow.parquet as pq

    assert split in ["train", "val"], "split must be 'train' or 'val'"
    parquet_paths = list_parquet_files()
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(start, pf.num_row_groups, step):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            yield texts

# -----------------------------------------------------------------------------
def download_single_file(index):
    """ Downloads a single file index, with some backoff """
    import requests

    # Construct the local filepath for this file and skip if it already exists
    filename = index_to_filename(index)
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"Skipping {filepath} (already exists)")
        return True

    # Construct the remote URL for this file
    url = f"{BASE_URL}/{filename}"
    print(f"Downloading {filename}...")

    # Download with retries
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            # Write to temporary file first
            temp_path = filepath + f".tmp"
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
            # Move temp file to final location
            os.rename(temp_path, filepath)
            print(f"Successfully downloaded {filename}")
            return True

        except (requests.RequestException, IOError) as e:
            print(f"Attempt {attempt}/{max_attempts} failed for {filename}: {e}")
            # Clean up any partial files
            for path in [filepath + f".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except:
                        pass
            # Try a few times with exponential backoff: 2^attempt seconds
            if attempt < max_attempts:
                wait_time = 2 ** attempt
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"Failed to download {filename} after {max_attempts} attempts")
                return False

    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the local corpus mix or explicitly download legacy FineWeb-Edu shards")
    parser.add_argument("-n", "--num-files", type=int, default=-1, help="Number of shards to download (default: -1), -1 = disable")
    parser.add_argument("-w", "--num-workers", type=int, default=4, help="Number of parallel download workers (default: 4)")
    parser.add_argument("--check-mix", action="store_true", help="Print the configured multi-corpus mix and local parquet status")
    parser.add_argument("--split", choices=["train", "val"], default="train", help="Split to inspect with --check-mix")
    parser.add_argument("--write-manifest", type=Path, default=None, help="Write a parquet layout manifest for reproducibility checks")
    parser.add_argument("--verify-manifest", type=Path, default=None, help="Verify the current parquet layout against a manifest")
    parser.add_argument("--manifest-split", choices=["train", "val", "all"], default="all", help="Split(s) to include in a manifest")
    parser.add_argument("--hash-files", action="store_true", help="Include full sha256 hashes in manifest checks; slow for large corpora")
    parser.add_argument("--download-fwedu", action="store_true", help="Explicitly download the legacy FineWeb-Edu shards")
    args = parser.parse_args()

    if args.write_manifest is not None:
        manifest = build_layout_manifest(
            splits=_manifest_splits(args.manifest_split),
            hash_files=args.hash_files,
        )
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        with open(args.write_manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"Wrote layout manifest to {args.write_manifest}")
        raise SystemExit(0)

    if args.verify_manifest is not None:
        ok, message = verify_layout_manifest(args.verify_manifest, hash_files=args.hash_files)
        print(message)
        raise SystemExit(0 if ok else 1)

    if args.check_mix or not args.download_fwedu:
        print_corpus_mix(split=args.split)
        raise SystemExit(0)

    num = MAX_SHARD + 1 if args.num_files == -1 else min(args.num_files, MAX_SHARD + 1)
    ids_to_download = list(range(num))
    print(f"Downloading {len(ids_to_download)} shards using {args.num_workers} workers...")
    print(f"Target directory: {DATA_DIR}")
    print()
    with Pool(processes=args.num_workers) as pool:
        results = pool.map(download_single_file, ids_to_download)

    # Report results
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {DATA_DIR}")
