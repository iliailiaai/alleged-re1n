"""Regression and parity tests for unpadded eval forward and KV-cached EvalLM."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("FLASH_ATTN_BACKEND", "naive")
os.environ.setdefault("DISABLE_FP8", "1")

import pytest
import torch

from model.gpt import GPT
from model.kv_cache import KVCache


def _build_tiny_et_model(*, use_paired_head: bool = False, max_seq_len: int = 128) -> GPT:
    torch.manual_seed(42)
    model_dim = 64
    num_heads = 2
    head_dim = 32
    cfg = SimpleNamespace(
        vocab_size=64,
        num_layers=11,
        macro_blocks=1,
        macro_block_size=11,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_size=model_dim,
        num_experts=5,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        norm_topk_prob=True,
        seq_len=max_seq_len,
        max_seq_len=max_seq_len,
        router_aux_loss_coef=0.001,
        output_router_logits=False,
        block_size=16,
        use_aux_loss=False,
        use_shared_expert=True,
        use_paired_head=use_paired_head,
        first_layer_dense=True,
        et_granularity=2,
        et_expansion=2,
        et_selection_policy="threshold",
        et_router_activation="sigmoid",
        et_cutoff_ema_alpha=0.99,
        et_capacity_factor=0.5,
        et_sync_cutoff_state=False,
        et_top_moe_layers=0,
        et_disable_mtp=True,
        et_disable_keyoffset=False,
        et_disable_smear=False,
        et_disable_ws_schedule=False,
        et_disable_value_embeds=False,
        et_untie_step=-1,
        et_disable_cap_logits=False,
        et_disable_diag_metrics=True,
    )
    model = GPT(
        vocab_size=cfg.vocab_size,
        num_layers=cfg.num_layers,
        num_heads=num_heads,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        head_dim=head_dim,
        model_dim=model_dim,
        seq_len=max_seq_len,
        max_seq_len=max_seq_len,
        use_paired_head=use_paired_head,
        block_size=16,
        world_size=1,
        device="cpu",
        config=cfg,
        ws=(1, 2),
    )
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(999)
        for param in model.parameters():
            if param.ndim >= 2:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.08
                param.copy_(vals.to(dtype=param.dtype))
        for module in model.modules():
            if isinstance(module, (torch.nn.Embedding, torch.nn.Linear)):
                module.to(dtype=torch.bfloat16)
        model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
        model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()
        for block in model.blocks:
            if getattr(block.moe, "is_routed_moe", False):
                block.moe.cutoff_ema_raw.copy_(
                    torch.linspace(-0.05, 0.05, block.moe.num_routed_experts)
                )
                block.moe.cutoff_ema_updates.fill_(10)
    model.split_embed = True
    model.set_moe_routing_mode("threshold")
    model.eval()
    return model


class _AsciiTokenizer:
    """Minimal byte-level tokenizer for deterministic EvalLM tests."""

    def __init__(self, vocab_size: int = 64):
        self._vocab_size = vocab_size
        self._bos_id = vocab_size - 1
        self._alphabet = [chr(ord("a") + i) for i in range(26)] + [" ", ".", ",", "\n"] + [
            str(i) for i in range(10)
        ] + [chr(ord("A") + i) for i in range(23)]
        self._char_to_id = {ch: idx + 1 for idx, ch in enumerate(self._alphabet)}

    def get_vocab_size(self) -> int:
        return self._vocab_size

    def get_bos_token_id(self) -> int:
        return self._bos_id

    def encode(self, text: str, prepend: int | None = None) -> list[int]:
        ids = [self._char_to_id.get(ch, 1) for ch in text]
        if prepend is not None:
            ids = [prepend] + ids
        return ids

    def decode(self, ids: list[int]) -> str:
        out = []
        for tid in ids:
            if tid == self._bos_id:
                continue
            if 1 <= tid <= len(self._alphabet):
                out.append(self._alphabet[tid - 1])
        return "".join(out)


@pytest.mark.parametrize("use_paired_head", [False, True])
@pytest.mark.parametrize("seq_len", [1, 5, 17, 33])
def test_unpadded_eval_forward_matches_kv_prefill(use_paired_head: bool, seq_len: int):
    model = _build_tiny_et_model(use_paired_head=use_paired_head)
    input_ids = torch.randint(1, 60, (seq_len,), dtype=torch.long)
    seqlens = torch.tensor([0, seq_len], dtype=torch.int32)

    with torch.no_grad():
        logits_unpadded = model.forward(input_ids, target_seq=None, seqlens=seqlens, schedule_cfg=None)
        cache = KVCache.allocate(model, max_seq_len=64, dtype=torch.bfloat16, device="cpu")
        logits_cached = model.forward(
            input_ids,
            target_seq=None,
            seqlens=None,
            schedule_cfg=None,
            kv_cache=cache,
            last_logit_only=False,
        )

    assert logits_unpadded.shape == logits_cached.shape
    diff = (logits_unpadded.float() - logits_cached.float()).abs()
    assert diff.mean().item() < 1.5e-2, f"Unpadded vs KV prefill mean diff too large: {diff.mean().item()}"
    assert diff.max().item() <= 0.25, f"Unpadded vs KV prefill max diff too large: {diff.max().item()}"


@pytest.mark.parametrize("use_paired_head", [False, True])
def test_training_mode_still_enforces_multiple_of_16(use_paired_head: bool):
    model = _build_tiny_et_model(use_paired_head=use_paired_head)
    model.train()
    input_ids = torch.randint(1, 60, (17,), dtype=torch.long)
    seqlens = torch.tensor([0, 17], dtype=torch.int32)

    with pytest.raises(AssertionError):
        model.forward(input_ids, target_seq=None, seqlens=seqlens, schedule_cfg=None)


def test_evallm_loglikelihood_unpadded_exact_match():
    pytest.importorskip("lm_eval")
    from evaluation.wrapper import EvalLM

    model = _build_tiny_et_model(use_paired_head=False)
    tok = _AsciiTokenizer(vocab_size=64)
    lm = EvalLM(model=model, tokenizer=tok, device="cpu", max_seq_len=64)

    assert lm.use_kv_cache is True
    assert lm.pad_to_multiple is None

    reqs = [
        (("a", "b"), [2], [3]),
        (("hello", " world"), tok.encode("hello"), tok.encode(" world")),
    ]
    results = lm._loglikelihood_tokens(reqs, disable_tqdm=True)

    with torch.no_grad():
        for (_pair, ctx_enc, cont_enc), (got_lp, got_greedy) in zip(reqs, results):
            whole = ctx_enc + cont_enc
            inp = torch.tensor(whole[:-1], dtype=torch.long)
            seqlens = torch.tensor([0, inp.numel()], dtype=torch.int32)
            logits = model.forward(inp, target_seq=None, seqlens=seqlens, schedule_cfg=None)[0].float()
            log_probs = torch.log_softmax(logits, dim=-1)

            expected_lp = 0.0
            expected_greedy = True
            for offset, target_id in enumerate(cont_enc):
                idx = len(ctx_enc) - 1 + offset
                expected_lp += float(log_probs[idx, target_id].item())
                if int(torch.argmax(log_probs[idx]).item()) != target_id:
                    expected_greedy = False

            assert got_lp == pytest.approx(expected_lp, abs=1e-5)
            assert bool(got_greedy) is expected_greedy


def test_evallm_loglikelihood_rolling_unpadded():
    pytest.importorskip("lm_eval")
    from evaluation.wrapper import EvalLM

    model = _build_tiny_et_model(use_paired_head=False)
    tok = _AsciiTokenizer(vocab_size=64)
    lm = EvalLM(model=model, tokenizer=tok, device="cpu", max_seq_len=16)

    req = SimpleNamespace(args=("hello world test string",))
    out = lm.loglikelihood_rolling([req], disable_tqdm=True)
    assert len(out) == 1
    assert isinstance(out[0], float)
    assert out[0] < 0.0


@pytest.mark.parametrize("use_paired_head", [False, True])
def test_evallm_generate_until_kv_matches_unpadded_reference(use_paired_head: bool):
    pytest.importorskip("lm_eval")
    from evaluation.wrapper import EvalLM

    model = _build_tiny_et_model(use_paired_head=use_paired_head)
    tok = _AsciiTokenizer(vocab_size=64)

    lm_kv = EvalLM(model=model, tokenizer=tok, device="cpu", max_seq_len=64, use_kv_cache=True)
    lm_ref = EvalLM(
        model=model,
        tokenizer=tok,
        device="cpu",
        max_seq_len=64,
        use_kv_cache=False,
        pad_to_multiple=1,
    )

    requests = [
        SimpleNamespace(
            args=(
                "hello",
                {
                    "max_new_tokens": 12,
                    "do_sample": False,
                    "temperature": 1.0,
                    "top_k": 0,
                    "top_p": 0.0,
                },
            )
        ),
        SimpleNamespace(
            args=(
                "test prompt 12345",
                {
                    "max_new_tokens": 10,
                    "do_sample": False,
                    "temperature": 1.0,
                    "top_k": 0,
                    "top_p": 0.0,
                    "repetition_penalty": 1.2,
                },
            )
        ),
        SimpleNamespace(
            args=(
                "short",
                {
                    "max_new_tokens": 0,
                    "do_sample": False,
                },
            )
        ),
    ]

    out_kv = lm_kv.generate_until(requests, disable_tqdm=True)
    out_ref = lm_ref.generate_until(requests, disable_tqdm=True)

    assert out_kv == out_ref
    assert out_kv[2] == ""


def test_evallm_generate_until_stop_and_logit_bias():
    pytest.importorskip("lm_eval")
    from evaluation.wrapper import EvalLM

    model = _build_tiny_et_model(use_paired_head=False)
    tok = _AsciiTokenizer(vocab_size=64)
    lm = EvalLM(model=model, tokenizer=tok, device="cpu", max_seq_len=64, use_kv_cache=True)

    # Bias heavily toward "." so stop-string triggers deterministically after min_new_tokens.
    dot_id = tok.encode(".")[0]
    req = SimpleNamespace(
        args=(
            "abc",
            {
                "max_new_tokens": 10,
                "do_sample": False,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 0.0,
                "until": ["."],
                "logit_bias": {dot_id: 100.0},
                "min_new_tokens": 2,
            },
        )
    )

    out = lm.generate_until([req], disable_tqdm=True)
    assert len(out) == 1
    assert not out[0].endswith(".")
    assert len(out[0]) == 2
