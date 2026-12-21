"""Regression tests for the 3 post-refactor runtime bug fixes (docs/known_bugs.md)."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import torch

from pretrain.train import TrainingManager
from sft.train import SFTTrainingManager, grad_norm
from training.optimizers import DistAdam, NorMuon

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_distadam_load_state_dict_preserves_exact_float32_moments_on_bf16_params() -> None:
    """Bug #1: DistAdam.load_state_dict must not round float32 moments through bfloat16."""
    p1 = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p1.label = "value_embed"
    opt1 = DistAdam([p1], ["value_embed"], [[0.75, 0.95]], lr=1e-3, replicated=True)

    # Populate float32 moments with precision that bfloat16 would destroy.
    exact_m = torch.full((16, 16), 1.2345678e-4, dtype=torch.float32)
    exact_v = torch.full((16, 16), 9.8765432e-9, dtype=torch.float32)
    opt1.state[p1]["step"] = 7
    opt1.state[p1]["exp_avg"].copy_(exact_m)
    opt1.state[p1]["exp_avg_sq"].copy_(exact_v)

    saved = copy.deepcopy(opt1.state_dict())

    p2 = torch.nn.Parameter(p1.detach().clone())
    p2.label = "value_embed"
    opt2 = DistAdam([p2], ["value_embed"], [[0.75, 0.95]], lr=1e-3, replicated=True)
    opt2.load_state_dict(saved)

    assert opt2.state[p2]["step"] == 7
    assert opt2.state[p2]["exp_avg"].dtype == torch.float32
    assert opt2.state[p2]["exp_avg_sq"].dtype == torch.float32
    assert torch.equal(opt2.state[p2]["exp_avg"], exact_m)
    assert torch.equal(opt2.state[p2]["exp_avg_sq"], exact_v)


def test_training_manager_reset_preserves_muon_buffers_when_state_provided() -> None:
    """Bug #2: reset(state=saved) must restore NorMuon buffers instead of zeroing them."""
    class _DummyYarn:
        attn_scale = 0.1

        def reset(self):
            pass

        def apply(self, old_ws, new_ws):
            pass

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w_attn = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
            self.w_attn.label = "attn"
            self.embed = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
            self.embed.label = "embed"
            self.split_embed = False
            self.yarn = _DummyYarn()
            self.yarn_paired_head = _DummyYarn()

    model = _DummyModel()
    dummy_kernels = SimpleNamespace(
        polar_express=lambda g, split_baddbmm=False: g,
        variance_reduction=lambda v, buf, beta2, red_dim: v,
        cautious_update=lambda p, m, g, wd, lr: None,
    )
    muon = NorMuon([model.w_attn], replicated=True, custom_sizing=False, kernels=dummy_kernels)
    adam = DistAdam([model.embed], ["embed"], [[0.5, 0.95]], replicated=True)

    # Set non-zero NorMuon buffers
    for group in muon.param_groups:
        group["momentum_buffer"] = torch.full((1, 8, 8), 0.375, dtype=torch.bfloat16)
        group["second_momentum_buffer"] = torch.full((1, 8, 1), 0.125, dtype=torch.float32)
        group["mantissa"] = torch.full((1, 8, 8), 42, dtype=torch.uint16)

    saved = [copy.deepcopy(adam.state_dict()), copy.deepcopy(muon.state_dict())]

    # Test Pretrain TrainingManager.reset
    tm = TrainingManager.__new__(TrainingManager)
    tm.model = model
    tm.adam_opt = adam
    tm.muon_opt = muon
    tm.optimizers = [adam, muon]
    tm.split_step = 10
    tm.main_args = SimpleNamespace(resume_from_step=-1)
    tm.args = SimpleNamespace(
        num_scheduled_iterations=100,
        ws_schedule=(3, 7, 11),
        ws_final=13,
        dynamic_batch=False,
        train_bs_extension=0,
        train_bs_schedule=1024,
    )
    tm.print_fn = lambda *a, **k: None

    # reset(state=None) must zero NorMuon buffers
    tm.reset(state=None)
    for group in muon.param_groups:
        assert torch.all(group["momentum_buffer"] == 0)
        assert torch.all(group["second_momentum_buffer"] == 0)
        assert torch.all(group["mantissa"] == 0)

    # reset(state=saved) must restore them intact
    tm.reset(state=saved)
    for group in muon.param_groups:
        assert torch.all(group["momentum_buffer"] == 0.375)
        assert torch.all(group["second_momentum_buffer"] == 0.125)
        assert torch.all(group["mantissa"] == 42)

    # Also verify SFTTrainingManager.reset
    stm = SFTTrainingManager.__new__(SFTTrainingManager)
    stm.model = model
    stm.adam_opt = adam
    stm.muon_opt = muon
    stm.optimizers = [adam, muon]
    stm.tokens_per_step = 1024

    stm.reset(state=None)
    assert torch.all(muon.param_groups[0]["momentum_buffer"] == 0)

    stm.reset(state=saved)
    assert torch.all(muon.param_groups[0]["momentum_buffer"] == 0.375)


def test_sft_and_alignment_do_not_shadow_grad_norm_when_clipping() -> None:
    """Bug #3: grad_clip > 0 must not shadow grad_norm() in sft/train.py or alignment/train.py."""
    for rel in ("sft/train.py", "alignment/train.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                assigned = {
                    target.id
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Assign)
                    for target in sub.targets
                    if isinstance(target, ast.Name)
                }
                assert "grad_norm" not in assigned, f"{rel} main() assigns to grad_norm"
                assert "clipped_grad_norm" in assigned, f"{rel} main() missing clipped_grad_norm"

    # Exercise clip_grad_norm_ followed by grad_norm(params) directly
    p = torch.nn.Parameter(torch.ones(4, 4))
    p.grad = torch.full((4, 4), 2.0)
    clipped = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0).item()
    assert clipped > 1.0
    after = grad_norm([p]).item()
    assert abs(after - 1.0) < 1e-5


def test_distadam_wait_for_gradients_waits_all_futures() -> None:
    """Fix #7: DistAdam must expose wait_for_gradients() for SFT/alignment training loops."""
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    p.label = "embed"
    opt = DistAdam([p], ["embed"], [[0.5, 0.95]], lr=1e-3, replicated=True)

    waited = []

    class _FakeFuture:
        def wait(self):
            waited.append(True)

    opt._reduce_scatter_futures[p] = (_FakeFuture(), None)
    opt.wait_for_gradients()
    assert waited == [True]
    # Futures remain in dict for step() to consume.
    assert p in opt._reduce_scatter_futures


def test_is_naive_flash_attn_flag_matches_backend() -> None:
    """Fix #3: _IS_NAIVE_FLASH_ATTN must be True when naive backend is selected."""
    from model import attention

    if getattr(attention.flash_attn_interface, "is_naive", False):
        assert attention._IS_NAIVE_FLASH_ATTN is True


def test_eager_key_offset_matches_true_one_step_shift_cpu() -> None:
    """Fix #2: eager CausalSelfAttention key_offset must shift by 1 without overlapping overwrite."""
    from model.attention import AttnArgs, CausalSelfAttention
    from model.rope import Yarn

    torch.manual_seed(0)
    attn = CausalSelfAttention(dim=32, head_dim=16, num_heads=2, layer_idx=3, seq_len=16, max_seq_len=32)
    with torch.no_grad():
        attn.qkvo_w[32 * 3 :].normal_(0.0, 0.1)
    attn.eval()
    yarn = Yarn(head_dim=16, max_seq_len=32, block_size=16, device="cpu")

    x = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    sa_lambdas = torch.tensor([1.0, 1.0], dtype=torch.float32)
    attn_gate_w = torch.zeros(2, 12, dtype=torch.bfloat16)
    seqlens = torch.tensor([0, 16], dtype=torch.int32)

    # Compare uncached eager forward vs KV-cached forward (which uses explicit .clone() shift).
    from model.kv_cache import LayerKVCache

    layer_cache = LayerKVCache(
        k=torch.empty((1, 32, 2, 16), dtype=torch.bfloat16),
        v=torch.empty((1, 32, 2, 16), dtype=torch.bfloat16),
    )
    args_uncached = AttnArgs(
        ve=None,
        sa_lambdas=sa_lambdas,
        seqlens=seqlens,
        bm_size=32,
        yarn=yarn,
        key_offset=True,
        attn_gate_w=attn_gate_w,
        ve_gate_w=None,
        pos=torch.arange(16, dtype=torch.long),
    )
    args_cached = AttnArgs(
        ve=None,
        sa_lambdas=sa_lambdas,
        seqlens=seqlens,
        bm_size=32,
        yarn=yarn,
        key_offset=True,
        attn_gate_w=attn_gate_w,
        ve_gate_w=None,
        pos=torch.arange(16, dtype=torch.long),
        kv_cache=layer_cache,
        cache_pos=0,
    )
    with torch.inference_mode():
        y_uncached = attn(x, args_uncached)
        y_cached = attn(x, args_cached)

    max_diff = (y_uncached.float() - y_cached.float()).abs().max().item()
    assert max_diff < 5e-3, f"eager vs cached key_offset diverged: max_diff={max_diff}"


def test_gpt_max_seq_len_and_default_allocate_kv_cache() -> None:
    """Fix #4: GPT must expose seq_len/max_seq_len so allocate_kv_cache() works with defaults."""
    from tests.test_kv_cache import _build_et_model

    model = _build_et_model(device="cpu", macro_blocks=1, max_seq_len=96)
    assert model.max_seq_len == 96
    assert model.seq_len == 96
    cache = model.allocate_kv_cache()
    assert cache.max_seq_len == 96


def test_top_p_keeps_threshold_crossing_token() -> None:
    """Fix #6: nucleus top_p must retain the minimal prefix reaching cumulative prob >= top_p."""
    import importlib.util

    from inference.engine import Engine

    # Softmax of [log(0.50), log(0.45), log(0.05)] -> cumulative [0.50, 0.95, 1.00].
    # At top_p=0.9, both token 0 and token 1 must remain finite; only token 2 is masked.
    logits = torch.tensor([0.50, 0.45, 0.05], dtype=torch.float32).log()
    outputs = [Engine._filter_logits(logits, top_k=0, top_p=0.9)]
    if importlib.util.find_spec("lm_eval") is not None:
        from evaluation.wrapper import EvalLM

        outputs.append(EvalLM._top_k_top_p_filter(logits, top_k=0, top_p=0.9))

    for out in outputs:
        assert torch.isfinite(out[0])
        assert torch.isfinite(out[1])
        assert torch.isneginf(out[2])


def test_loader_resolve_split_embed_ws_and_yarn_for_all_checkpoint_types() -> None:
    """Fix #1 & loader ws/YaRN: handle pre-split, post-split, SFT/PO, and disable_ws_schedule."""
    from inference.loader import (
        replay_yarn_for_checkpoint,
        resolve_inference_ws,
        resolve_split_embed,
    )
    from model.rope import Yarn

    cfg_default = SimpleNamespace(et_disable_ws_schedule=False, et_untie_step=-1)
    meta_pre_split = {
        "step": 49000,
        "num_scheduled": 195000,
        "ws_schedule": (3, 7, 11),
        "ws_final": 13,
        "model_config": cfg_default,
        "user_config": {"untie_step": -1},
    }
    meta_post_split = {**meta_pre_split, "step": 195000}
    meta_sft = {
        "step": 2439,
        "num_scheduled": 2440,
        "ws_schedule": (13,),
        "ws_final": 13,
        "model_config": cfg_default,
        "user_config": {"src_tag": "base", "out_tag": "sft", "po_mode": True},
    }
    meta_static_ws = {
        **meta_post_split,
        "model_config": SimpleNamespace(et_disable_ws_schedule=True, et_untie_step=-1),
    }

    assert resolve_split_embed(meta_pre_split) is False
    assert resolve_split_embed(meta_post_split) is True
    assert resolve_split_embed(meta_sft) is True

    assert resolve_inference_ws(meta_pre_split) == (1, 3)
    assert resolve_inference_ws(meta_post_split) == (6, 20)
    assert resolve_inference_ws(meta_sft) == (6, 20)
    assert resolve_inference_ws(meta_static_ws) == (1, 3)

    dummy = SimpleNamespace(
        yarn=Yarn(head_dim=16, max_seq_len=64, block_size=16, device="cpu"),
        yarn_paired_head=Yarn(head_dim=16, max_seq_len=64, block_size=16, device="cpu"),
    )
    replay_yarn_for_checkpoint(dummy, meta_pre_split)
    assert abs(dummy.yarn.attn_scale - 0.1) < 1e-6

    replay_yarn_for_checkpoint(dummy, meta_sft)
    assert dummy.yarn.attn_scale > 0.13


def test_eval_wrapper_slice_until_and_mtbench_multiturn() -> None:
    """Fix #5: _slice_until strips stop strings, ignores empty stops, and MT-Bench includes Turn 1."""
    import importlib.util

    from evaluation.instruct import gen_mtbench

    if importlib.util.find_spec("lm_eval") is not None:
        from evaluation.wrapper import EvalLM

        assert EvalLM._slice_until("def foo():\n    return 1\ndef bar():", ["\ndef", ""]) == "def foo():\n    return 1"
        assert EvalLM._slice_until("hello world", [""]) == "hello world"

    # Verify gen_mtbench passes Turn 1 Q+A into Turn 2 chat template
    seen_histories = []

    class _FakeLM:
        def apply_chat_template(self, messages, add_generation_prompt=True):
            seen_histories.append(copy.deepcopy(messages))
            return f"PROMPT_{len(messages)}"

        def generate_until(self, requests, disable_tqdm=False):
            return [f"ANS_{i}" for i in range(len(requests))]

    import evaluation.instruct as instruct_mod

    orig_loader = instruct_mod.load_mtbench_questions
    orig_gen = instruct_mod.generate_chat
    try:
        instruct_mod.load_mtbench_questions = lambda: [
            {"question_id": 1, "category": "writing", "turns": ["First Q", "Follow-up Q"]}
        ]
        instruct_mod.generate_chat = lambda lm, prompts, **kw: [f"ANS_{i}" for i in range(len(prompts))]
        res = gen_mtbench(
            _FakeLM(),
            SimpleNamespace(n_answers=1, mtbench_max_new_tokens=16),
        )
    finally:
        instruct_mod.load_mtbench_questions = orig_loader
        instruct_mod.generate_chat = orig_gen

    assert len(seen_histories) == 2
    assert seen_histories[0] == [{"role": "user", "content": "First Q"}]
    assert seen_histories[1] == [
        {"role": "user", "content": "First Q"},
        {"role": "assistant", "content": "ANS_0"},
        {"role": "user", "content": "Follow-up Q"},
    ]
    assert res["questions"][0]["answers"] == ["ANS_0", "ANS_0"]


def test_distadam_sharded_non_divisible_param_uses_replicated_state() -> None:
    """Fix #11: sharded DistAdam must fall back to replicated state when dim 0 % world_size != 0."""
    p_nondiv = torch.nn.Parameter(torch.randn(10, 13, 12, dtype=torch.bfloat16))
    p_nondiv.label = "ve_gate"
    p_div = torch.nn.Parameter(torch.randn(64, 16, dtype=torch.bfloat16))
    p_div.label = "embed"

    opt = DistAdam([p_nondiv, p_div], ["ve_gate", "embed"], [[0.5, 0.95], [0.5, 0.95]], lr=1e-3, replicated=False)
    # Simulate world_size=4 sharding check directly.
    opt.world_size = 4
    assert opt._is_replicated_param(p_nondiv) is True
    assert opt._is_replicated_param(p_div) is False


def test_find_last_step_numeric_ordering_above_one_million(tmp_path: Path) -> None:
    """Fix find_last_step: must compare numeric step values, not lexicographic strings."""
    from training.checkpointing import find_last_step

    (tmp_path / "model_999999.pt").write_bytes(b"")
    (tmp_path / "model_1000000.pt").write_bytes(b"")
    assert find_last_step(tmp_path) == 1_000_000


def test_schedulers_zero_cooldown_and_muon_momentum_clamping() -> None:
    """Fix #18: cooldown_frac=0.0 must not divide by zero, and muon momentum stays clamped."""
    from training.schedulers import get_lrm, get_muon_momentum

    assert get_lrm(100, 100, cooldown_frac=0.0, warmup_steps=10) == 0.9
    assert get_muon_momentum(1050, 1000) == 0.85


def test_trace_cum_not_mutated_during_eval() -> None:
    """Fix trace_cum: eval() forward passes must not contaminate expert usage counters."""
    from tests.test_kv_cache import _build_et_model

    model = _build_et_model(device="cpu", macro_blocks=1)
    moe = model.blocks[1].moe
    moe.trace_cum.zero_()

    x_multi = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    x_single = torch.randn(1, 1, 64, dtype=torch.bfloat16)

    model.eval()
    with torch.inference_mode():
        moe(x_multi)
        moe(x_single)
    assert int(moe.trace_cum.sum().item()) == 0

    model.train()
    moe(x_multi)
    assert int(moe.trace_cum.sum().item()) > 0


def test_ensure_tokenizer_json_special_tokens_idempotent_no_rewrite(tmp_path: Path) -> None:
    """Fix #9: ensure_tokenizer_json_special_tokens must be a no-op with zero writes when already valid."""
    import json

    from tokenizer.tokenizer import ensure_tokenizer_json_special_tokens

    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(
        json.dumps({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": []}),
        encoding="utf-8",
    )

    changed_first = ensure_tokenizer_json_special_tokens(tok_path, pad_multiple=32)
    assert changed_first is True
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    max_id = max(
        max(data["model"]["vocab"].values()),
        max(t["id"] for t in data["added_tokens"]),
    )
    assert (max_id + 1) % 32 == 0

    mtime_before = tok_path.stat().st_mtime_ns
    changed_second = ensure_tokenizer_json_special_tokens(tok_path, pad_multiple=32)
    assert changed_second is False
    assert tok_path.stat().st_mtime_ns == mtime_before


def test_mtp_loss_masks_cross_document_boundaries() -> None:
    """Fix MTP: cross-document horizons must be masked out when pos resets to 0."""
    from tests.test_kv_cache import _build_et_model
    from training.schedulers import ForwardScheduleConfig

    model = _build_et_model(device="cpu", macro_blocks=1, ws=(1, 2), block_size=16, max_seq_len=64)
    model.disable_mtp = False
    model.train()

    # With weight 0 on k=0 and weight 1 on k=1,2, changing seg2_tgt[0] can ONLY affect loss
    # if seg1[14] (k=2) or seg1[15] (k=1) illegally predict across the segment boundary.
    sched = ForwardScheduleConfig(
        mtp_weights=torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32),
        ws_short=1,
        ws_long=2,
    )
    seqlens = torch.tensor([0, 16, 32], dtype=torch.int32)
    pos = torch.arange(16, dtype=torch.long).repeat(2)

    seg1_in = torch.randint(1, 100, (16,), generator=torch.Generator().manual_seed(1))
    seg1_tgt = torch.randint(1, 100, (16,), generator=torch.Generator().manual_seed(2))
    seg2_in = torch.randint(1, 100, (16,), generator=torch.Generator().manual_seed(3))
    seg2_tgt_a = torch.randint(1, 100, (16,), generator=torch.Generator().manual_seed(4))
    seg2_tgt_b = seg2_tgt_a.clone()
    seg2_tgt_b[0] = (seg2_tgt_b[0] + 17) % 100 + 1

    inputs = torch.cat([seg1_in, seg2_in])
    with torch.no_grad():
        loss_a, _ = model(inputs, torch.cat([seg1_tgt, seg2_tgt_a]), seqlens, sched, pos=pos)
        loss_b, _ = model(inputs, torch.cat([seg1_tgt, seg2_tgt_b]), seqlens, sched, pos=pos)

    assert float((loss_a - loss_b).abs().item()) == 0.0


def test_sft_and_alignment_capture_orig_model_before_compile() -> None:
    """Fix #8: orig_model = model must happen before compile_model_for_runtime in SFT and alignment."""
    for rel in ("sft/train.py", "alignment/train.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        idx_orig = src.index("orig_model = model")
        idx_compile = src.index("model = compile_model_for_runtime(model, print0)")
        assert idx_orig < idx_compile, f"{rel} captures orig_model after compile_model_for_runtime"


def test_sft_dataloader_emits_per_doc_positions() -> None:
    """Fix #13: SFTDataset.materialize must emit per-document pos resetting to 0 at every doc."""
    import numpy as np

    from sft.dataloader import SFTDataset

    ds = SFTDataset.__new__(SFTDataset)
    ds.ids = np.array([10, 11, 12, 20, 21, 22, 23], dtype=np.int32)
    ds.mask = np.array([0, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    ds.lens = np.array([3, 4], dtype=np.int64)
    ds.offsets = np.array([0, 3, 7], dtype=np.int64)

    batch = ds.materialize([0, 1], device="cpu")
    cum = batch["cum_seqlens"].tolist()
    pos = batch["pos"].tolist()
    assert cum == [0, 128, 256]
    assert pos[0] == 0 and pos[127] == 127
    assert pos[128] == 0 and pos[255] == 127
