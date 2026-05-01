"""
Convert base_data parquet shards into plain .txt files for tokenizer training.

Only parquet files with an index >= 100 are used. The output directory is
created inside base_data and is derived from the requested byte budget.
"""

import argparse
import os
import re
from pathlib import Path


MIN_SHARD_INDEX = 100


def parse_num_bytes(value):
    text = str(value).strip()
    match = re.fullmatch(r"(\d+)([kmgt]?b?|)", text, flags=re.IGNORECASE)
    if match is None:
        raise argparse.ArgumentTypeError(
            f"Invalid byte size {value!r}. Use an integer or a value like 10G, 500M, 1GB."
        )

    amount = int(match.group(1))
    suffix = match.group(2).upper().rstrip("B")
    multiplier = {
        "": 1,
        "K": 10**3,
        "M": 10**6,
        "G": 10**9,
        "T": 10**12,
    }[suffix]
    return amount * multiplier


def format_num_bytes(num_bytes):
    for suffix, multiplier in (("T", 10**12), ("G", 10**9), ("M", 10**6), ("K", 10**3)):
        if num_bytes >= multiplier and num_bytes % multiplier == 0:
            return f"{num_bytes // multiplier}{suffix}"
    return str(num_bytes)


def shard_index(path):
    match = re.fullmatch(r"shard_(\d+)\.parquet", path.name)
    if match is None:
        return None
    return int(match.group(1))


def list_source_parquets(base_data_dir):
    parquet_paths = []
    for path in base_data_dir.glob("*.parquet"):
        index = shard_index(path)
        if index is not None and index >= MIN_SHARD_INDEX:
            parquet_paths.append((index, path))
    parquet_paths.sort(key=lambda item: (item[0], item[1].name))
    return parquet_paths


def truncate_utf8(data, max_bytes):
    chunk = data[:max_bytes]
    while chunk:
        try:
            chunk.decode("utf-8")
            return chunk
        except UnicodeDecodeError as exc:
            chunk = chunk[:exc.start]
    return b""


def pad_to_size(data, size):
    if len(data) >= size:
        return data[:size]
    return data + (b"\n" * (size - len(data)))


def ensure_output_dir(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_txt = sorted(output_dir.glob("*.txt"))
    if existing_txt:
        raise FileExistsError(
            f"Output directory already contains .txt files: {output_dir}. "
            "Move or remove it before rerunning."
        )


def transfer_parquet(path, output_path, bytes_left):
    import pyarrow.parquet as pq

    bytes_written = 0
    docs_written = 0
    pf = pq.ParquetFile(path)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        raise FileExistsError(f"Temporary output file already exists: {tmp_path}")

    with open(tmp_path, "wb") as f:
        for row_group_idx in range(pf.num_row_groups):
            table = pf.read_row_group(row_group_idx, columns=["text"])
            for text in table.column("text").to_pylist():
                if text is None:
                    continue

                data = text.encode("utf-8") + b"\n"
                if len(data) > bytes_left:
                    data = truncate_utf8(data, bytes_left)
                    data = pad_to_size(data, bytes_left)
                    if data:
                        f.write(data)
                        bytes_written += len(data)
                        docs_written += 1
                    if bytes_written:
                        if output_path.exists():
                            raise FileExistsError(f"Output file already exists: {output_path}")
                        tmp_path.rename(output_path)
                    else:
                        tmp_path.unlink(missing_ok=True)
                    return bytes_written, docs_written, True

                f.write(data)
                bytes_written += len(data)
                bytes_left -= len(data)
                docs_written += 1

                if bytes_left <= 0:
                    if output_path.exists():
                        raise FileExistsError(f"Output file already exists: {output_path}")
                    tmp_path.rename(output_path)
                    return bytes_written, docs_written, True

    if bytes_written:
        if output_path.exists():
            raise FileExistsError(f"Output file already exists: {output_path}")
        tmp_path.rename(output_path)
    else:
        tmp_path.unlink(missing_ok=True)
    return bytes_written, docs_written, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base_data_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "base_data",
        help="Directory containing parquet shards. Default: ./base_data next to this script.",
    )
    parser.add_argument(
        "--num_bytes",
        type=parse_num_bytes,
        default=parse_num_bytes("10G"),
        help="How many UTF-8 bytes to write. Accepts integers or suffixes like 10G/500M. Default: 10G.",
    )
    args = parser.parse_args()

    base_data_dir = args.base_data_dir.expanduser().resolve()
    if not base_data_dir.is_dir():
        raise FileNotFoundError(f"base_data_dir does not exist: {base_data_dir}")

    source_parquets = list_source_parquets(base_data_dir)
    if not source_parquets:
        raise FileNotFoundError(
            f"No parquet files with index >= {MIN_SHARD_INDEX} found in {base_data_dir}"
        )

    output_dir = base_data_dir / f"txt_from_parquet_{format_num_bytes(args.num_bytes)}_shard100plus"
    ensure_output_dir(output_dir)

    print(f"base_data_dir: {base_data_dir}")
    print(f"output_dir: {output_dir}")
    print(f"target_bytes: {args.num_bytes}")
    print(f"source_parquets: {len(source_parquets)}")
    print(f"source_index_range: {source_parquets[0][0]}..{source_parquets[-1][0]}")
    print(f"first_source: {source_parquets[0][1].name}")
    print(f"last_source: {source_parquets[-1][1].name}")

    total_bytes = 0
    total_docs = 0
    hit_byte_budget = False
    for index, parquet_path in source_parquets:
        if total_bytes >= args.num_bytes:
            hit_byte_budget = True
            break

        output_path = output_dir / f"shard_{index:05d}.txt"
        bytes_left = args.num_bytes - total_bytes
        written, docs, done = transfer_parquet(parquet_path, output_path, bytes_left)
        total_bytes += written
        total_docs += docs
        print(
            f"{parquet_path.name} -> {output_path.name}: "
            f"{written} bytes, {docs} docs, total {total_bytes}/{args.num_bytes}"
        )
        if done:
            hit_byte_budget = True
            break

    print(f"done_bytes: {total_bytes}")
    print(f"done_docs: {total_docs}")
    print(f"done_dir: {output_dir}")
    if total_bytes < args.num_bytes and not hit_byte_budget:
        print(
            f"warning: requested {args.num_bytes} bytes, but only {total_bytes} bytes "
            f"were available from shard index >= {MIN_SHARD_INDEX}"
        )


if __name__ == "__main__":
    main()
