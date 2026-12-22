"""Unit tests for MoE-ET MFU estimation and fast HF Parquet corpus preparation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from data.dataset import CorpusSpec
from data.prepare_corpus_mix import (
    filter_parquet_table_texts,
    iter_parquet_file_filtered_texts,
    iter_prefetched_hf_parquet_shards,
    parse_revisions,
    prepare_one,
    row_passes_filter,
    row_to_text,
)
from model.gpt import GPT
from pretrain.diagnostics import (
    ETDiagnosticsTracker,
    avg_causal_window_keys,
    compute_mfu,
    detect_gpu_peak_tflops,
    estimate_active_flops_per_token,
)


class _DummyTokenizer:
    def get_bos_token_id(self) -> int:
        return 0

    def encode(self, texts, prepend=None, num_threads=1):
        # 1 token per whitespace-separated word plus optional BOS.
        extra = 1 if prepend is not None else 0
        return [[0] * (len(t.split()) + extra) for t in texts]


def _make_meta_gpt(*, macro_blocks: int = 1, use_paired_head: bool = False, use_shared_expert: bool = True):
    num_layers = 11 * macro_blocks
    model_dim = 768 if macro_blocks == 1 else 1664
    num_heads = 6 if macro_blocks == 1 else 13
    num_experts = 33 if use_shared_expert else 32
    expert_dim = (4 * model_dim) // 2 if use_shared_expert else (4 * model_dim)
    cfg = SimpleNamespace(
        hidden_size=model_dim,
        moe_intermediate_size=expert_dim,
        num_experts=num_experts,
        num_routed_experts=32,
        et_granularity=2 if use_shared_expert else 1,
        et_expansion=16 if use_shared_expert else 32,
        use_shared_expert=use_shared_expert,
        first_layer_dense=True,
        macro_blocks=macro_blocks,
        macro_block_size=11,
    )
    with torch.device("meta"):
        model = GPT(
            vocab_size=50304,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=128,
            model_dim=model_dim,
            seq_len=4096,
            max_seq_len=4096,
            num_experts=num_experts,
            num_experts_per_tok=1,
            use_paired_head=use_paired_head,
            block_size=128,
            world_size=1,
            device="meta",
            config=cfg,
        )
    return model


# ---------------------------------------------------------------------------
# MFU tests
# ---------------------------------------------------------------------------

def test_detect_gpu_peak_tflops():
    assert detect_gpu_peak_tflops(device_name="NVIDIA B300 SXM") == pytest.approx(2250.0)
    assert detect_gpu_peak_tflops(device_name="NVIDIA H100 PCIe") == pytest.approx(756.0)
    assert detect_gpu_peak_tflops(device_name="NVIDIA H100 80GB HBM3") == pytest.approx(989.5)
    assert detect_gpu_peak_tflops(device_name="NVIDIA GeForce RTX 3060") == pytest.approx(25.5)
    assert detect_gpu_peak_tflops(device_name="Unknown Mystery GPU") == 0.0
    assert detect_gpu_peak_tflops(override_tflops=1234.5, device_name="Unknown") == pytest.approx(1234.5)


def test_avg_causal_window_keys_exact():
    # Full causal attention (W >= T): average of 1..T is (T + 1) / 2.
    assert avg_causal_window_keys(1024, 512) == pytest.approx(256.5)
    # Window of 1 (self only): always 1.0.
    assert avg_causal_window_keys(1, 512) == pytest.approx(1.0)
    # Explicit small case: T=4, W=2 -> keys per pos = [1, 2, 2, 2] -> mean 7/4 = 1.75.
    assert avg_causal_window_keys(2, 4) == pytest.approx(1.75)


def test_estimate_active_flops_1b_and_8b():
    m1 = _make_meta_gpt(macro_blocks=1, use_shared_expert=True)
    m1_noshared = _make_meta_gpt(macro_blocks=1, use_shared_expert=False)
    flops_1b, active_1b = estimate_active_flops_per_token(m1, seq_len=4096, ws_short=6, ws_long=13)
    flops_1b_ns, active_1b_ns = estimate_active_flops_per_token(m1_noshared, seq_len=4096, ws_short=6, ws_long=13)

    # G=2, E=16, shared=True (1 shared + 1 routed of 1536) == G=1, E=32, shared=False (1 routed of 3072).
    assert active_1b == active_1b_ns
    assert flops_1b == pytest.approx(flops_1b_ns)
    assert 110_000_000 < active_1b < 120_000_000

    # Higher active routed count in threshold routing increases linear FLOPs linearly.
    flops_k2, active_k2 = estimate_active_flops_per_token(
        m1, seq_len=4096, ws_short=6, ws_long=13, active_routed_per_token=2.0
    )
    assert active_k2 > active_1b
    assert flops_k2 > flops_1b

    # 8B macro_blocks=2 has ~7x active linear params and higher FLOPs/tok.
    m8 = _make_meta_gpt(macro_blocks=2, use_shared_expert=True)
    flops_8b, active_8b = estimate_active_flops_per_token(m8, seq_len=4096, ws_short=6, ws_long=13)
    assert 780_000_000 < active_8b < 810_000_000
    assert flops_8b > 5.0 * flops_1b


def test_estimate_active_flops_respects_static_ws_and_paired_head():
    m_normal = _make_meta_gpt(macro_blocks=1, use_paired_head=False)
    m_paired = _make_meta_gpt(macro_blocks=1, use_paired_head=True)

    flops_normal, _ = estimate_active_flops_per_token(m_normal, seq_len=512, ws_short=6, ws_long=13)
    flops_paired, _ = estimate_active_flops_per_token(m_paired, seq_len=512, ws_short=6, ws_long=13)
    # With seq_len=512, normal long window clips to 512 while paired-head has 2*T=1024 slots.
    assert flops_paired > flops_normal

    m_normal.disable_ws_schedule = True
    m_normal._static_ws_short = 1
    m_normal._static_ws_long = 3
    flops_small_static, _ = estimate_active_flops_per_token(m_normal, seq_len=4096, ws_short=6, ws_long=13)
    m_normal.disable_ws_schedule = False
    flops_large_dynamic, _ = estimate_active_flops_per_token(m_normal, seq_len=4096, ws_short=6, ws_long=13)
    assert flops_small_static < flops_large_dynamic


def test_compute_mfu_and_tracker_dispatches():
    mfu, tflops = compute_mfu(
        flops_per_token=1e9,
        tokens_per_step=1_000_000,
        step_time_s=1.0,
        world_size=2,
        peak_tflops_per_gpu=1000.0,
    )
    assert tflops == pytest.approx(500.0)
    assert mfu == pytest.approx(50.0)

    # Unknown GPU peak returns 0% MFU while still reporting achieved TFLOPS.
    mfu_unk, tflops_unk = compute_mfu(1e9, 1_000_000, 1.0, 2, 0.0)
    assert tflops_unk == pytest.approx(500.0)
    assert mfu_unk == 0.0

    # Verify ETDiagnosticsTracker computes exact step routed dispatches from trace_cum delta.
    dummy_moe = SimpleNamespace(
        is_routed_moe=True,
        num_routed_experts=4,
        num_experts=5,
        trace_cum=torch.tensor([10, 10, 10, 10, 40], dtype=torch.long),
    )
    dummy_model = SimpleNamespace(
        blocks=[SimpleNamespace(moe=dummy_moe)],
        parameters=lambda: iter([torch.zeros(1)]),
    )
    tracker = ETDiagnosticsTracker()
    tracker.collect_windowed_expert_usage(dummy_model)
    assert tracker.last_step_routed_dispatches is None  # first observation establishes baseline

    dummy_moe.trace_cum = torch.tensor([15, 25, 20, 30, 100], dtype=torch.long)
    tracker.collect_windowed_expert_usage(dummy_model)
    # Routed delta = (5 + 15 + 10 + 20) = 50 (shared delta 60 excluded).
    assert tracker.last_step_routed_dispatches == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Fast Parquet preparation tests
# ---------------------------------------------------------------------------

def test_parse_revisions_with_file_and_cli_override(tmp_path: Path):
    rev_file = tmp_path / "hf_revisions.json"
    rev_file.write_text(
        json.dumps({"org/repo_a": "sha_file_a", "org/repo_b": "sha_file_b"}),
        encoding="utf-8",
    )
    parsed = parse_revisions(["org/repo_b=sha_cli_b", "org/repo_c=sha_cli_c"], revisions_file=rev_file)
    assert parsed == {
        "org/repo_a": "sha_file_a",
        "org/repo_b": "sha_cli_b",
        "org/repo_c": "sha_cli_c",
    }


def test_parquet_filter_matches_legacy_row_filter_exact(tmp_path: Path):
    spec = CorpusSpec(
        name="dclm_edu_score3",
        ratio=29.0,
        local_subdir="dclm_edu_score3",
        hf_repo="HuggingFaceTB/dclm-edu",
        filter_note="edu_int_score >= 3",
    )

    # Row group 0: all < 3 (pruned by footer stats).
    rg0 = pa.table({"text": ["low_a", "low_b"], "edu_int_score": [1, 2], "extra": [99, 98]})
    # Row group 1: mixed scores and empty text.
    rg1 = pa.table({"text": ["keep_1", "", "drop_2", "drop_low", "keep_3"], "edu_int_score": [3, 4, 2, 1, 5], "extra": [1, 2, 3, 4, 5]})
    # Row group 2: all >= 3 with 0 nulls (fast pass without reading score col).
    rg2 = pa.table({"text": ["fast_a", "fast_b"], "edu_int_score": [3, 4], "extra": [7, 8]})

    pq_path = tmp_path / "sample.parquet"
    writer = pq.ParquetWriter(pq_path, rg0.schema)
    for tbl in (rg0, rg1, rg2):
        writer.write_table(tbl)
    writer.close()

    # Fast PyArrow path
    fast_texts = []
    total_raw = 0
    for raw_n, chunk in iter_parquet_file_filtered_texts(pq_path, spec, chunk_size=2):
        total_raw += raw_n
        fast_texts.extend(chunk)

    # Legacy Python row-by-row path
    full_rows = pq.read_table(pq_path).to_pylist()
    legacy_texts = [
        row_to_text(row)
        for row in full_rows
        if row_passes_filter(spec, row) and row_to_text(row)
    ]

    assert total_raw == len(full_rows)
    assert fast_texts == legacy_texts == ["keep_1", "keep_3", "fast_a", "fast_b"]

    # Also check remaining_input_rows cap matches row-by-row slice.
    capped_texts = []
    capped_raw = 0
    for raw_n, chunk in iter_parquet_file_filtered_texts(pq_path, spec, remaining_input_rows=5):
        capped_raw += raw_n
        capped_texts.extend(chunk)
    assert capped_raw == 5
    assert capped_texts == ["keep_1"]


def test_filter_parquet_table_float_and_dirty_string_scores():
    float_tbl = pa.table({"text": ["a", "b", "c"], "score": [2.9, 3.0, 4.2]})
    out_float = [t for chunk in filter_parquet_table_texts(float_tbl, "score", 3) for t in chunk]
    assert out_float == ["b", "c"]

    str_tbl = pa.table({"text": ["a", "b", "c", "d", None], "int_score": ["2", "3", "bad", None, "5"]})
    out_str = [t for chunk in filter_parquet_table_texts(str_tbl, "int_score", 3) for t in chunk]
    assert out_str == ["b"]


def test_prefetch_shards_deterministic_order_and_cleanup(tmp_path: Path, monkeypatch):
    src_dir = tmp_path / "remote"
    src_dir.mkdir()
    names = ["shard_0.parquet", "shard_1.parquet", "shard_2.parquet", "shard_3.parquet"]
    for name in names:
        (src_dir / name).write_text(name, encoding="utf-8")

    # Deliberately make earlier shards slower so threads complete out-of-order.
    delays = {"shard_0.parquet": 0.08, "shard_1.parquet": 0.04, "shard_2.parquet": 0.01, "shard_3.parquet": 0.0}

    def fake_download(hf_repo, filename, revision, local_dir, hf_token, cancel_event, max_attempts=4):
        time.sleep(delays[filename])
        if cancel_event.is_set():
            return None
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((src_dir / filename).read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    monkeypatch.setattr("data.prepare_corpus_mix._download_hf_shard_with_retries", fake_download)

    tmp_stage = tmp_path / "stage"
    seen = []
    prev_paths = []
    for idx, total, remote_name, local_path in iter_prefetched_hf_parquet_shards(
        "org/repo",
        names,
        revision=None,
        hf_token=None,
        temp_dir=tmp_stage,
        download_workers=4,
        prefetch_shards=4,
    ):
        # Previous shard must already be unlinked as soon as iteration advances.
        for old_p in prev_paths:
            assert not old_p.exists()
        assert local_path.exists()
        seen.append((idx, total, remote_name, local_path.read_text(encoding="utf-8")))
        prev_paths.append(local_path)

    assert seen == [(i, 4, n, n) for i, n in enumerate(names)]
    assert not tmp_stage.exists()


def test_prepare_one_parquet_end_to_end_with_corpus_tokens_and_max_row_tokens(tmp_path: Path, monkeypatch):
    spec = CorpusSpec(
        name="finephrase_faq",
        ratio=11.25,
        local_subdir="finephrase/faq",
        hf_repo="HuggingFaceFW/finephrase",
        hf_config="faq",
        max_row_tokens=6,
        filter_note="int_score >= 3",
    )
    remote_dir = tmp_path / "remote_hf"
    remote_dir.mkdir()
    shard0 = remote_dir / "faq_0.parquet"
    # Each doc has (words + 1 BOS) tokens:
    # val_docs=2 -> first 2 kept docs ("v1 a", "v2 b") go to val.
    # train docs: "t1 a b" (4 tok), "too many words here exceed max limit" (8 tok -> skipped!),
    #             "t2 c d" (4 tok), "t3 e f" (4 tok -> exceeds corpus_tokens=9 -> stop!).
    table = pa.table({
        "text": [
            "dropped low score",
            "v1 a",
            "v2 b",
            "t1 a b",
            "too many words here exceed max limit",
            "t2 c d",
            "t3 e f",
        ],
        "int_score": [2, 3, 4, 5, 5, 3, 4],
    })
    pq.write_table(table, shard0)

    monkeypatch.setattr(
        "data.prepare_corpus_mix.resolve_hf_parquet_files",
        lambda spec, hf_split, revision, hf_token: ["faq_0.parquet"],
    )

    def fake_download(hf_repo, filename, revision, local_dir, hf_token, cancel_event, max_attempts=4):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(shard0.read_bytes())
        return dst

    monkeypatch.setattr("data.prepare_corpus_mix._download_hf_shard_with_retries", fake_download)

    out_dir = tmp_path / "out_data"
    args = SimpleNamespace(
        data_dir=str(out_dir),
        hf_split="train",
        backend="auto",
        download_workers=2,
        prefetch_shards=2,
        temp_dir=None,
        target_tokens=None,
        corpus_tokens=9,
        docs_per_shard=4096,
        row_group_size=1024,
        val_docs=2,
        token_count_batch_size=16,
        tokenizer_threads=1,
        deferred_token_budget=False,
        deferred_check_docs=1000,
        compression="zstd",
        max_input_rows=None,
        val_only=False,
        overwrite=True,
    )
    prepare_one(spec, args, _DummyTokenizer(), revisions={"HuggingFaceFW/finephrase": "abc123"})

    val_texts = pq.read_table(out_dir / "finephrase/faq/val/shard_00000.parquet")["text"].to_pylist()
    train_texts = pq.read_table(out_dir / "finephrase/faq/train/shard_00000.parquet")["text"].to_pylist()
    meta = json.loads((out_dir / "finephrase/faq/prepare_meta.json").read_text(encoding="utf-8"))

    assert val_texts == ["v1 a", "v2 b"]
    assert train_texts == ["t1 a b", "t2 c d"]
    assert meta["backend"] == "parquet"
    assert meta["train_tokens"] == 8
    assert meta["skipped_long_rows"] == 1
    assert not (out_dir / "finephrase/faq/.hf_parquet_tmp").exists()


# ---------------------------------------------------------------------------
# Background prefetch dataloader tests
# ---------------------------------------------------------------------------

def test_prefetch_iterator_exact_equivalence_and_resume(tmp_path: Path, monkeypatch):
    from data.dataloader import (
        PrefetchBatchIterator,
        resolve_prefetch_batches,
        tokenizing_distributed_data_loader_with_state,
    )

    assert resolve_prefetch_batches("train", None) == 2
    assert resolve_prefetch_batches("val", None) == 0
    assert resolve_prefetch_batches("train", 0) == 0
    assert resolve_prefetch_batches("train", 4) == 4

    # Create a small deterministic parquet corpus under tmp_path.
    corpus_dir = tmp_path / "dclm_edu_score3" / "train"
    corpus_dir.mkdir(parents=True)
    texts = [f"Document {i}: quick brown fox jumps over the lazy dog repeatedly." * 3 for i in range(64)]
    pq.write_table(pa.table({"text": texts}), corpus_dir / "shard_00000.parquet", row_group_size=16)

    monkeypatch.setattr("data.dataset.DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRAIN_CORPUS_MIX_WEIGHTS", "dclm_edu_score3=100")

    for layout in ("global_microbatches", "row_groups"):
        l0 = tokenizing_distributed_data_loader_with_state(
            2, 32, split="train", tokenizer_from="pretrained", tokenizer_threads=2,
            tokenizer_batch_size=8, device="cpu", distributed_layout=layout, prefetch_batches=0,
        )
        l2 = tokenizing_distributed_data_loader_with_state(
            2, 32, split="train", tokenizer_from="pretrained", tokenizer_threads=2,
            tokenizer_batch_size=8, device="cpu", distributed_layout=layout, prefetch_batches=2,
        )
        assert isinstance(l2, PrefetchBatchIterator)
        states_2 = []
        try:
            for _ in range(5):
                x0, y0, s0 = next(l0)
                x2, y2, s2 = next(l2)
                assert torch.equal(x0, x2)
                assert torch.equal(y0, y2)
                assert s0 == s2
                states_2.append((x2.clone(), y2.clone(), s2))
        finally:
            l2.close()

        # Verify exact checkpoint resume from step 2 state_dict on global_microbatches.
        if layout == "global_microbatches":
            resumed = tokenizing_distributed_data_loader_with_state(
                2, 32, split="train", tokenizer_from="pretrained", tokenizer_threads=2,
                tokenizer_batch_size=8, device="cpu", resume_state_dict=states_2[1][2],
                distributed_layout=layout, prefetch_batches=2,
            )
            try:
                for step_idx in (2, 3, 4):
                    xr, yr, sr = next(resumed)
                    assert torch.equal(xr, states_2[step_idx][0])
                    assert torch.equal(yr, states_2[step_idx][1])
                    assert sr == states_2[step_idx][2]
            finally:
                resumed.close()


def test_prefetch_iterator_propagates_worker_exception():
    from data.dataloader import PrefetchBatchIterator

    def _boom():
        yield torch.zeros(1, 2), torch.zeros(1, 2), {"step": 0}
        raise RuntimeError("simulated worker failure")

    it = PrefetchBatchIterator(_boom(), device="cpu", prefetch_batches=2)
    x, y, s = next(it)
    assert s == {"step": 0}
    with pytest.raises(RuntimeError, match="simulated worker failure"):
        next(it)
