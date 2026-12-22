"""Восстановить и зафиксировать val по рецепту запуска d22_w1664_v2.

prepare повторно получает первые 2048 прошедших фильтр документов из pinned HF.
freeze сохраняет поток старого загрузчика и проверяет его против DP1/DP4 на CPU.
Старого хеша val нет: происхождение подтверждается рецептом, а новые хеши
фиксируют результат реконструкции для всех последующих сравнений.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import pwd
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "917b6c15b30aad501a77d3f78d951607103d0d6b"
CORPORA = [
    ("dclm_edu_score3", "dclm_edu_score3", "HuggingFaceTB/dclm-edu", "dbad8ad71224482740cd9c9d353591adbf62fe04"),
    ("nemotron_cc_math_4plus", "nemotron_cc_math_4plus", "nvidia/Nemotron-CC-Math-v1", "397a2502f2028c659ba411a6c4935b464a7f03aa"),
    ("finephrase_faq", "finephrase/faq", "HuggingFaceFW/finephrase", "78cf4a5ed0099214979c094c963e699c19163838"),
    ("dolmino_cranecode", "dolmino_cranecode", "allenai/dolma3_dolmino_mix-100B-1025", "f23942ae8a8114af6e992efe8188ce8c531acd16"),
]
MIX = "dclm_edu_score3=70,finephrase_faq=25,dolmino_cranecode=4,nemotron_cc_math_4plus=1"
B, T, EVAL_TOKENS = 8, 4096, 10485760
N = EVAL_TOKENS // (B * T)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(temp, path)


def configure(directory, world=1, rank=0):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                      BASE_DATA_DIR=str(directory / "raw"), VAL_CORPUS_MIX_WEIGHTS=MIX,
                      VAL_TOKENIZER_BATCH_SIZE="1", RANK=str(rank), LOCAL_RANK=str(rank),
                      WORLD_SIZE=str(world), HF_HUB_DISABLE_PROGRESS_BARS="1")


def recipe():
    return dict(run="d22_w1664_v2", code_commit=COMMIT,
                revisions={repo: sha for _, _, repo, sha in CORPORA},
                val_docs_per_corpus=2048, hf_split="train", row_group_size=1024,
                docs_per_shard=4096, compression="zstd", mix=MIX, mix_seed=1337,
                tokenizer_from="pretrained", tokenizer_batch_size=1,
                device_bs=B, max_seq_len=T, eval_tokens=EVAL_TOKENS,
                selection="Первые 2048 непустых документов после исторических фильтров; без shuffle.")


def prepare(directory, historical_repo):
    import pyarrow.parquet as pq
    from huggingface_hub import get_token
    source = directory / "recipe"
    source.mkdir(parents=True, exist_ok=True)
    for name in ("prepare_corpus_mix.py", "dataset.py", "dataloader.py", "tokenizer.py", "common.py"):
        data = subprocess.check_output(["git", "show", f"{COMMIT}:{name}"], cwd=historical_repo)
        dest = source / name
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f"Historical code changed: {dest}")
        dest.write_bytes(data)
    token = get_token()
    env = os.environ.copy()
    if token:
        env["HF_TOKEN"] = token
    revision_args = [x for _, _, repo, sha in CORPORA for x in ("--revision", f"{repo}={sha}")]
    for name, subdir, repo, sha in CORPORA:
        output = directory / "raw" / subdir
        meta_path = output / "prepare_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["revision"] != sha or meta["val_docs"] != 2048 or meta["train_docs"] != 0:
                raise ValueError(f"Unexpected existing corpus: {output}")
            print("PREPARE REUSE", name, flush=True)
        else:
            if output.exists() and any(output.rglob("*.parquet")):
                raise ValueError(f"Partial corpus needs inspection before retry: {output}")
            command = [sys.executable, "-B", str(source / "prepare_corpus_mix.py"),
                       "--data-dir", str(directory / "raw"), "--corpus", name, "--val-only",
                       "--val-docs", "2048", "--docs-per-shard", "4096", "--row-group-size", "1024",
                       "--hf-split", "train", *revision_args]
            print("PREPARE", name, sha, flush=True)
            subprocess.run(command, cwd=source, env=env, check=True)
        files = sorted((output / "val").glob("*.parquet"))
        assert len(files) == 1 and pq.read_metadata(files[0]).num_rows == 2048
        assert not list((output / "train").glob("*.parquet"))
    print("PREPARE COMPLETE: 4 corpora, 8192 documents", flush=True)


def baseline(directory):
    # A separate process imports all loader dependencies from the recorded Git commit.
    sys.path.insert(0, str(directory / "recipe"))
    import numpy as np
    import torch

    from data.dataloader import tokenizing_distributed_data_loader_with_state
    from tokenizer import get_tokenizer
    torch.set_num_threads(1)
    path = directory / "microbatches.pending.npy"
    data = np.lib.format.open_memmap(path, mode="w+", dtype="<u4", shape=(N, B * T + 1))
    loader = tokenizing_distributed_data_loader_with_state(
        B, T, "val", "pretrained", device="cpu", tokenizer_threads=4, mix_seed=1337)
    batch_hashes = []
    state = None
    for i in range(N):
        x, y, state = next(loader)
        assert torch.equal(x.flatten()[1:], y.flatten()[:-1])
        data[i, :-1] = x.flatten().numpy()
        data[i, -1] = y.flatten()[-1].item()
        batch_hashes.append(hashlib.sha256(data[i].tobytes()).hexdigest())
        if (i + 1) % 80 == 0:
            print(f"LEGACY DP1: {i+1}/{N}", flush=True)
    data.flush()
    del data
    os.replace(path, directory / "microbatches.npy")
    tokenizer = get_tokenizer("pretrained")
    write_json(directory / "baseline.json", dict(
        microbatches=N, predicted_tokens=EVAL_TOKENS, mix_token_counts=state["mix_token_counts"],
        source_order=state["source_order"], batch_sha256=batch_hashes,
        tokenizer_vocab_size=tokenizer.get_vocab_size(), bos_token=tokenizer.get_bos_token_id()))


def check_worker(rank, world, directory):
    directory = Path(directory)
    configure(directory, world, rank)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    import torch.distributed as dist

    from data.dataloader import tokenizing_distributed_data_loader_with_state
    from training.validation_snapshot import FrozenValidation
    torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group("gloo", rank=rank, world_size=world,
                                init_method=(directory / "gloo_rendezvous").as_uri(),
                                timeout=timedelta(minutes=15))
    expected = np.load(directory / "microbatches.npy", mmap_mode="r", allow_pickle=False)
    current = tokenizing_distributed_data_loader_with_state(
        B, T, "val", "pretrained", device="cpu", tokenizer_threads=4,
        mix_seed=1337, distributed_layout="global_microbatches")
    frozen = FrozenValidation(directory, B, T, EVAL_TOKENS, "pretrained").loader("cpu")
    checked = 0
    for index in range(rank, N, world):
        x, y, _ = next(current)
        ex = torch.from_numpy(expected[index, :-1].astype(np.int64)).view(B, T)
        ey = torch.from_numpy(expected[index, 1:].astype(np.int64)).view(B, T)
        assert torch.equal(x, ex) and torch.equal(y, ey), (world, rank, index, "stream")
        fx, fy = next(frozen)
        assert torch.equal(fx, ex) and torch.equal(fy, ey), (world, rank, index, "snapshot")
        checked += 1
    try:
        next(frozen)
        raise AssertionError("Frozen validation stream exceeded its budget")
    except StopIteration:
        pass
    total = torch.tensor(checked)
    if world > 1:
        dist.all_reduce(total)
        dist.destroy_process_group()
    assert total.item() == N
    write_json(directory / f"check_dp{world}_rank{rank}.json",
               dict(world_size=world, rank=rank, microbatches=checked,
                    predicted_tokens=checked*B*T, exact_inputs=True, exact_targets=True))
    print(f"CHECK DP{world} rank={rank}: {checked} batches, exact inputs and targets", flush=True)


def freeze(directory, historical_repo):
    import pyarrow.parquet as pq
    # Raw text and container hashes are both recorded: parquet bytes can change with writer versions.
    files = []
    comparisons = []
    for name, subdir, repo, sha in CORPORA:
        path = directory / "raw" / subdir / "val/shard_00000.parquet"
        docs = pq.read_table(path, columns=["text"]).column(0).to_pylist()
        assert len(docs) == 2048
        text_hash = hashlib.sha256()
        for text in docs:
            encoded = text.encode("utf-8")
            text_hash.update(len(encoded).to_bytes(8, "little"))
            text_hash.update(encoded)
        files.append(dict(corpus=name, file=str(path.relative_to(directory)), num_rows=len(docs),
                          sha256=digest(path), text_sha256=text_hash.hexdigest(), revision=sha,
                          size_bytes=path.stat().st_size))
        old = historical_repo / "base_data" / subdir / "val/shard_00000.parquet"
        if old.exists():
            old_docs = pq.read_table(old, columns=["text"]).column(0).to_pylist()
            comparisons.append(dict(corpus=name, path=str(old), identical_texts=docs == old_docs,
                                    identical_parquet=digest(old) == digest(path)))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--_worker", "baseline",
                    "--output", str(directory)], check=True, cwd=ROOT)
    baseline_info = json.loads((directory / "baseline.json").read_text())
    manifest = dict(format="et_validation_v1", created_at=datetime.now(timezone.utc).isoformat(),
                    historical_run="d22_w1664_v2", historical_step=195000,
                    historical_val_loss=2.07633376121521, recipe=recipe(),
                    evaluation=dict(device_bs=B, max_seq_len=T, eval_tokens=EVAL_TOKENS,
                                    tokenizer_from="pretrained"),
                    tokens=dict(file="microbatches.npy", sha256=digest(directory / "microbatches.npy"),
                                microbatches=N, stored_tokens=N*(B*T+1), predicted_tokens=EVAL_TOKENS,
                                dtype="uint32", packing="320 независимых строк B*T+1, как в старом загрузчике"),
                    files=files, comparison_with_surviving_files=comparisons,
                    code_sha256={p.name:digest(p) for p in sorted((directory / "recipe").glob("*.py"))},
                    versions={p:importlib.metadata.version(p) for p in
                              ("datasets", "huggingface-hub", "pyarrow", "tiktoken", "torch")},
                    provenance="Реконструкция по архивным pinned-ревизиям и историческому коду; старый SHA256 val не сохранился.",
                    baseline=baseline_info)
    write_json(directory / "manifest.json", manifest)
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--_worker", "check",
                    "--world-size", "1", "--output", str(directory)], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--_worker", "check",
                    "--world-size", "4", "--output", str(directory)], check=True, cwd=ROOT)
    checks = [json.loads(p.read_text()) for p in sorted(directory.glob("check_dp*_rank*.json"))]
    assert len(checks) == 5
    manifest["verification"] = dict(legacy_dp1_matches_new_dp1=True, legacy_dp1_matches_new_dp4=True,
                                    frozen_loader_matches_legacy=True, checks=checks)
    write_json(directory / "manifest.json", manifest)
    # Preserve the recorded loss curve as a reference, without claiming to have rerun the model.
    pattern = re.compile(r"^step:(\d+)/195000 val_loss:([0-9.]+)$")
    losses = []
    with open(historical_repo / "logs/d11-w1664-v2.txt") as stream:
        for line in stream:
            match = pattern.match(line.strip())
            if match:
                losses.append((int(match[1]), match[2]))
    (directory / "historical_val_loss.csv").write_text(
        "step,val_loss\n" + "".join(f"{step},{loss}\n" for step, loss in losses))
    print("FREEZE COMPLETE", manifest["tokens"]["sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-repo", type=Path, default=ROOT.parent / "mx-alleged-re1n")
    parser.add_argument("--stage", choices=("prepare", "freeze", "all"), default="all")
    parser.add_argument("--_worker", choices=("baseline", "check"), help=argparse.SUPPRESS)
    parser.add_argument("--world-size", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    required_user = os.environ.get("REQUIRED_CLUSTER_USER")
    if required_user and pwd.getpwuid(os.getuid()).pw_name != required_user:
        raise SystemExit(f"Run reconstruction as {required_user}")
    output = args.output.expanduser().resolve()
    directory = output if args._worker else output.with_name(output.name + ".partial")
    configure(directory)
    if args._worker == "baseline":
        baseline(directory)
        return
    if args._worker == "check":
        if args.world_size == 1:
            check_worker(0, 1, str(directory))
        else:
            import torch.multiprocessing as mp
            mp.spawn(check_worker, args=(4, str(directory)), nprocs=4, join=True)
        return
    subprocess.run(["id"], check=True)
    if output.exists():
        raise FileExistsError(f"Completed snapshot already exists: {output}")
    directory.mkdir(parents=True, exist_ok=True)
    recipe_path = directory / "reconstruction_recipe.json"
    if recipe_path.exists():
        assert json.loads(recipe_path.read_text()) == recipe(), "Different partial reconstruction"
    elif any(directory.iterdir()):
        raise ValueError(f"Unexpected existing staging directory: {directory}")
    write_json(recipe_path, recipe())
    if args.stage in ("prepare", "all"):
        prepare(directory, args.historical_repo.resolve())
    if args.stage in ("freeze", "all"):
        freeze(directory, args.historical_repo.resolve())
        os.replace(directory, output)
        print("RESTORED", output, flush=True)


if __name__ == "__main__":
    main()
