"""Real GPT CPU coverage: naive attention, BF16 weights, FP8 disabled only here."""
import copy
import os
from types import SimpleNamespace

import torch

from training.distributed import ReplicatedGradientAccumulator


def config_for(layers, width, heads, expansion):
    return SimpleNamespace(hidden_size=width, num_layers=layers, num_experts=2 * expansion + 1,
                           num_experts_per_tok=1, moe_intermediate_size=2 * width,
                           use_shared_expert=True, first_layer_dense=True,
                           et_granularity=2, et_expansion=expansion,
                           et_selection_policy="topk", et_router_activation="sigmoid",
                           et_cutoff_ema_alpha=0.99, et_capacity_factor=0.5,
                           et_disable_diag_metrics=True, et_disable_mtp=True,
                           et_sync_cutoff_state=True, macro_blocks=layers // 11, macro_block_size=11,
                           num_heads=heads, router_aux_loss_coef=0.001, use_aux_loss=False)


def make_gpt(cfg, width, heads, vocab, device):
    from model.gpt import GPT
    return GPT(vocab_size=vocab, num_layers=cfg.num_layers, num_heads=heads,
               num_experts=cfg.num_experts, num_experts_per_tok=1, head_dim=128,
               model_dim=width, seq_len=16, max_seq_len=128, use_paired_head=False,
               block_size=128, world_size=1, device=device, config=cfg)


def check_full_model(rank):
    os.environ["FLASH_ATTN_BACKEND"] = "naive"
    os.environ["DISABLE_FP8"] = "1"
    from training.schedulers import ForwardScheduleConfig
    torch.manual_seed(221664)
    cfg = config_for(11, 128, 1, 2)
    model = make_gpt(cfg, 128, 1, 128, "cpu")
    # Match the trainer's casting policy, including FP32 scalar parameters.
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.weight.data = module.weight.data.bfloat16()
    model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
    model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()
    reference = copy.deepcopy(model)
    accumulator = ReplicatedGradientAccumulator(model.parameters())
    accumulator.begin()
    schedule = ForwardScheduleConfig(torch.tensor([1.0]), 1, 3)
    generator = torch.Generator().manual_seed(1604)
    xs = [torch.randint(0, 128, (16,), generator=generator) for _ in range(16)]
    ys = [torch.randint(0, 128, (16,), generator=generator) for _ in range(16)]
    seqlens = torch.tensor([0, 16], dtype=torch.int32)
    losses = []
    for x, y in zip(xs, ys):
        loss, _ = reference(x, y, seqlens, schedule)
        losses.append(loss.detach())
        (loss / 16).backward()
    for i in range(rank, 16, 4):
        loss, _ = model(xs[i], ys[i], seqlens, schedule)
        torch.testing.assert_close(loss.detach(), losses[i], atol=0, rtol=0)
        (loss / 16).backward()
    accumulator.finish()
    diff_sq = ref_sq = 0.0
    for p, q in zip(model.parameters(), reference.parameters()):
        if q.grad is None:
            assert p.grad is None
            continue
        diff_sq += float((p.grad.double() - q.grad.double()).square().sum())
        ref_sq += float(q.grad.double().square().sum())
    relative_l2 = (diff_sq / max(ref_sq, 1e-30)) ** 0.5
    # BF16 accumulation order differs between 16 serial and 4x4 distributed batches.
    assert relative_l2 < 0.01, relative_l2
    model.step_complete(0, 0, 193000)
    for block in reference.blocks:
        finalize = getattr(block.moe, "finalize_cutoff_accumulation", None)
        if finalize is not None: finalize()
    for block, other in zip(model.blocks, reference.blocks):
        if hasattr(block.moe, "cutoff_ema"):
            torch.testing.assert_close(block.moe.cutoff_ema, other.moe.cutoff_ema, atol=1e-6, rtol=1e-5)
    if rank == 0:
        print(f"Full 11-layer GPT CPU/BF16: forward exact; relative gradient L2 error={relative_l2:.6g}; cutoff EMA matches", flush=True)
