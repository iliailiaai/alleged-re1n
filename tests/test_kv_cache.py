"""Numerical parity and integration tests for architecture-aware KVCache and sparse T=1 MoE decode."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("FLASH_ATTN_BACKEND", "naive")
os.environ.setdefault("DISABLE_FP8", "1")

import pytest
import torch

from inference.engine import ChatCompletionRequest, ChatMessage, Engine, GenerationDefaults, ServerConfig
from model.gpt import GPT
from model.kv_cache import KVCache


def _build_et_model(
    *,
    device: str = "cpu",
    macro_blocks: int = 1,
    use_paired_head: bool = False,
    ws: tuple[int, int] = (1, 2),
    block_size: int = 16,
    max_seq_len: int = 128,
) -> GPT:
    torch.manual_seed(1234)
    model_dim = 64
    num_heads = 2
    head_dim = 32
    cfg = SimpleNamespace(
        vocab_size=128,
        num_layers=11 * macro_blocks,
        macro_blocks=macro_blocks,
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
        block_size=block_size,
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
        et_gate_lrm=1.0,
        et_disable_mtp=True,
        et_disable_keyoffset=False,
        et_disable_smear=False,
        et_disable_ws_schedule=False,
        et_disable_value_embeds=False,
        et_disable_cap_logits=False,
        et_disable_diag_metrics=True,
    )
    model = GPT(
        vocab_size=128,
        num_layers=11 * macro_blocks,
        num_heads=num_heads,
        head_dim=head_dim,
        model_dim=model_dim,
        use_paired_head=use_paired_head,
        config=cfg,
        num_experts=5,
        num_experts_per_tok=1,
        seq_len=max_seq_len,
        max_seq_len=max_seq_len,
        block_size=block_size,
        world_size=1,
        device=device,
        ws=ws,
    ).to(device)

    # Give non-zero weights to zero-initialized projections so smear, key_offset,
    # attention output, U-Net skip, backout, MoE experts, and lm_head all contribute,
    # and match load_model() BF16 weight dtype for Embedding/Linear/gate banks.
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(999)
        for p in model.parameters():
            if p.ndim >= 2:
                vals = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.08
                p.copy_(vals.to(device=device, dtype=p.dtype))
        for module in model.modules():
            if isinstance(module, (torch.nn.Embedding, torch.nn.Linear)):
                module.to(dtype=torch.bfloat16)
        model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
        model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()
        for block in model.blocks:
            if getattr(block.moe, "is_routed_moe", False):
                block.moe.cutoff_ema_raw.copy_(
                    torch.linspace(-0.05, 0.05, block.moe.num_routed_experts, device=device)
                )
                block.moe.cutoff_ema_updates.fill_(10)
    model.split_embed = True
    model.set_moe_routing_mode("threshold")
    model.eval()
    return model


@pytest.mark.parametrize("macro_blocks", [1, 2])
@pytest.mark.parametrize("use_paired_head", [False, True])
def test_kv_cache_matches_full_forward_across_sliding_windows(
    macro_blocks: int,
    use_paired_head: bool,
) -> None:
    """Prefill + 1-token decode must match full cached forward across window boundaries."""
    model = _build_et_model(
        device="cpu",
        macro_blocks=macro_blocks,
        use_paired_head=use_paired_head,
        ws=(1, 2),
        block_size=16,  # short_bm=16, long_bm=32; total seq_len=48 crosses BOTH windows
        max_seq_len=64,
    )
    gen = torch.Generator(device="cpu").manual_seed(7)
    full_seq = torch.randint(1, 120, (48,), generator=gen, dtype=torch.long)

    with torch.inference_mode():
        cache_full = model.allocate_kv_cache(max_seq_len=64, dtype=torch.bfloat16)
        full_logits = model(full_seq, target_seq=None, kv_cache=cache_full)

        cache_step = model.allocate_kv_cache(max_seq_len=64, dtype=torch.bfloat16)
        prefill_len = 19  # intentionally not a multiple of 16
        logits_parts = [model(full_seq[:prefill_len], target_seq=None, kv_cache=cache_step)]
        assert cache_step.seq_len == prefill_len

        for pos in range(prefill_len, 48):
            step_logits = model(full_seq[pos : pos + 1], target_seq=None, kv_cache=cache_step)
            logits_parts.append(step_logits)
        assert cache_step.seq_len == 48

        cached_logits = torch.cat(logits_parts, dim=1)

    assert torch.equal(cache_full.prev_embed, cache_step.prev_embed)
    for layer_full, layer_step in zip(cache_full.layers, cache_step.layers):
        if layer_full is None or layer_step is None:
            assert layer_full is None and layer_step is None
            continue
        used_slots = 48 * (2 if layer_full.is_paired_head else 1)
        k_diff = (layer_full.k[:, :used_slots].float() - layer_step.k[:, :used_slots].float()).abs().mean().item()
        v_diff = (layer_full.v[:, :used_slots].float() - layer_step.v[:, :used_slots].float()).abs().mean().item()
        assert k_diff < 2e-2, f"K cache mean diff={k_diff}"
        assert v_diff < 2e-2, f"V cache mean diff={v_diff}"

    prefill_diff = (full_logits[:, :prefill_len].float() - cached_logits[:, :prefill_len].float()).abs()
    assert prefill_diff.mean().item() < 1.5e-2, f"prefill mean_diff={prefill_diff.mean().item()}"
    assert prefill_diff.max().item() < 0.25, f"prefill max_diff={prefill_diff.max().item()}"

    decode_diff = (full_logits[:, prefill_len:].float() - cached_logits[:, prefill_len:].float()).abs()
    assert decode_diff.mean().item() < 1.5e-2, f"decode mean_diff={decode_diff.mean().item()}"
    assert decode_diff.max().item() < 0.25, f"decode max_diff={decode_diff.max().item()}"


def test_kv_cache_chunked_prefill_and_single_token_prompt() -> None:
    """Chunked prefill starting from a 1-token prompt must match single-shot prefill."""
    model = _build_et_model(device="cpu", macro_blocks=1, ws=(1, 2), block_size=16, max_seq_len=64)
    gen = torch.Generator(device="cpu").manual_seed(11)
    full_seq = torch.randint(1, 120, (32,), generator=gen, dtype=torch.long)

    with torch.inference_mode():
        cache_full = KVCache.allocate(model, max_seq_len=64, dtype=torch.bfloat16)
        full_logits = model(full_seq, target_seq=None, kv_cache=cache_full)

        # Chunked prefill: 1 token -> 12 tokens -> 9 tokens -> 1-by-1 decode
        cache_chunk = KVCache.allocate(model, max_seq_len=64, dtype=torch.bfloat16)
        chunks = [full_seq[:1], full_seq[1:13], full_seq[13:22]]
        parts = [model(chunk, target_seq=None, kv_cache=cache_chunk) for chunk in chunks]
        for pos in range(22, 32):
            parts.append(model(full_seq[pos : pos + 1], target_seq=None, kv_cache=cache_chunk))
        cached_logits = torch.cat(parts, dim=1)

    assert torch.equal(cache_full.prev_embed, cache_chunk.prev_embed)
    diff = (full_logits.float() - cached_logits.float()).abs()
    assert diff.mean().item() < 1.5e-2, f"chunked mean_diff={diff.mean().item()}"
    assert diff.max().item() < 0.25, f"chunked max_diff={diff.max().item()}"


def test_sparse_single_token_moe_matches_dense_dispatch() -> None:
    """Sparse T=1 MoE-ET decode must match the dense _dispatch_sorted path."""
    model = _build_et_model(device="cpu", macro_blocks=1)
    moe = model.blocks[1].moe
    assert getattr(moe, "is_routed_moe", False)

    x = torch.randn(1, 1, 64, dtype=torch.bfloat16)
    with torch.inference_mode():
        sparse_out, sparse_logits = moe(x)

        # Call dense _route_threshold + _dispatch_sorted directly for reference
        x_flat = x.view(-1, 64)
        router_logits = moe.router(x_flat).float()
        from model.moe import _apply_router_activation

        all_w, shared_w = _apply_router_activation(
            router_logits, moe.router_activation, moe.granularity, moe.use_shared_expert
        )
        sorted_idx, sel_w, route_counts, *_ = moe._route_threshold(router_logits, all_w)
        dense_res = moe._dispatch_sorted(x_flat, sorted_idx, sel_w, route_counts)
        if moe.use_shared_expert and moe.shared_expert is not None:
            shared_out = moe.shared_expert(x_flat).float()
            sw = torch.ones(1, dtype=torch.float32) if shared_w is None else shared_w.float()
            dense_res.add_(shared_out * sw.unsqueeze(-1))
        dense_out = dense_res.to(dtype=x_flat.dtype).view_as(x)

    assert torch.equal(sparse_logits, router_logits)
    max_diff = (sparse_out.float() - dense_out.float()).abs().max().item()
    assert max_diff < 1e-2, f"sparse vs dense MoE diff={max_diff}"


def test_engine_kv_cache_reuse_and_determinism() -> None:
    """Engine with use_kv_cache=True must reset cleanly and match GPT.generate(use_cache=True)."""
    model = _build_et_model(device="cpu", macro_blocks=1, ws=(1, 2), block_size=16, max_seq_len=64)

    class _Tok:
        class _Enc:
            def decode_bytes(self, ids):
                return "".join(chr(65 + (int(t) % 26)) for t in ids).encode("utf-8")

        enc = _Enc()
        _special = {
            "<|assistant_end|>": 120,
            "<|user_start|>": 121,
            "<|system_start|>": 122,
            "<|endoftext|>": 123,
        }

        def get_vocab_size(self):
            return 128

        def encode_special(self, token):
            return self._special[token]

        def encode(self, text):
            return [(ord(c) % 100) + 1 for c in text[:18]]

        def decode(self, ids):
            return self.enc.decode_bytes(ids).decode("utf-8")

    tok = _Tok()
    cfg = ServerConfig(model_name="test-et", context_length=64, use_kv_cache=True)
    defaults = GenerationDefaults(
        max_tokens=12,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        assistant_end_bias=0.0,
    )
    engine = Engine(model, tok, config=cfg, defaults=defaults, device="cpu")
    assert engine._kv_cache is not None

    req = ChatCompletionRequest(
        model="test-et",
        messages=[ChatMessage(role="user", content="hello kv cache!")],
        max_tokens=12,
        temperature=0.0,
    )
    _, prompt_ids = engine.render_prompt(req.messages)
    params = engine.resolve_params(req)

    run1 = [ev.text for ev in engine.stream_generate(prompt_ids, params)]
    run2 = [ev.text for ev in engine.stream_generate(prompt_ids, params)]
    assert run1 == run2

    # Must match GPT.generate(use_cache=True) decoded text when no bias/penalty is applied
    gen_ids = model.generate(
        torch.tensor(prompt_ids, dtype=torch.long),
        max_new_tokens=12,
        temperature=1.0,
        top_k=0,
        top_p=0.0,
        do_sample=False,
        eos_token_id=120,
        use_cache=True,
    )
    gen_new = gen_ids[len(prompt_ids) :].tolist()
    if 120 in gen_new:
        gen_new = gen_new[: gen_new.index(120)]
    assert "".join(run1) == tok.decode(gen_new)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_real_1b_checkpoint_kv_cache_parity_cuda() -> None:
    """Real a80m-1b checkpoint on CUDA: cached prefill+decode matches full forward with 0 argmax drift."""
    archive_root = os.environ.get("MX_ALLEGED_ARCHIVE_ROOT")
    if not archive_root:
        pytest.skip("MX_ALLEGED_ARCHIVE_ROOT not set")
    arch_ckpt = Path(archive_root) / "base_checkpoints/d11-et32-instruct-pr-po-b0.1"
    if not (arch_ckpt / "model_002439.pt").is_file():
        pytest.skip("Real 1B checkpoint not available")

    from inference.loader import load_model
    from tokenizer import get_tokenizer

    tokenizer = get_tokenizer("pretrained")
    model = load_model(2439, arch_ckpt, device="cuda:0", max_context=2048)
    model.eval()

    conv = {
        "messages": [
            {"role": "user", "content": "Explain in two sentences what a Mixture of Experts neural network is."},
            {"role": "assistant", "content": ""},
        ]
    }
    prompt_ids = tokenizer.render_for_completion(conv)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device="cuda:0")

    with torch.inference_mode():
        eos_id = tokenizer.encode_special("<|assistant_end|>")
        full_seq = model.generate(
            prompt_tensor,
            max_new_tokens=64 - len(prompt_ids),
            temperature=0.0,
            do_sample=False,
            eos_token_id=eos_id,
            use_cache=True,
        )[:64]

        cache_full = model.allocate_kv_cache(max_seq_len=128, device="cuda:0")
        full_logits = model(full_seq, target_seq=None, kv_cache=cache_full)

        cache_step = model.allocate_kv_cache(max_seq_len=128, device="cuda:0")
        prefill_len = len(prompt_ids)
        parts = [model(full_seq[:prefill_len], target_seq=None, kv_cache=cache_step)]
        for pos in range(prefill_len, full_seq.size(0)):
            parts.append(model(full_seq[pos : pos + 1], target_seq=None, kv_cache=cache_step))
        cached_logits = torch.cat(parts, dim=1)

    assert torch.equal(cache_full.prev_embed, cache_step.prev_embed)
    diff = (full_logits.float() - cached_logits.float()).abs()
    assert diff.mean().item() < 0.03, f"real 1B KV cache mean_diff={diff.mean().item()}"
    assert diff.max().item() < 1.5, f"real 1B KV cache max_diff={diff.max().item()}"
    assert torch.equal(full_logits[:, prefill_len:].argmax(dim=-1), cached_logits[:, prefill_len:].argmax(dim=-1))
