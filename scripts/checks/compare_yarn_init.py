"""Compare Yarn initialization states for the base checkpoint on the same val subset.

Reproduces the pretraining val-loss protocol (step 195000, val_loss=2.4022) for:
  A) eval convention     : yarn reset (base freqs), attn_scale=0.1,           ws (6, 13)
  B) freq replay, base sc: replay 3->7->11->13 freqs, attn_scale=0.1,        ws (6, 13)
  C) pretrain final state: replay 3->7->11->13 freqs, attn_scale from replay, ws (6, 20)
  D) eval loader state   : model built exactly as load_moe_et.load_model does
                           (replay_yarn_to_final + get_final_ws ws_long=20), no manual
                           yarn manipulation. Expected to match C (smoke check).

The pretraining last-step val ran with: yarn after apply(11,13), ws_long=20
(apply_final_ws_ext), MoE routing = threshold (switched at step 193000).
"""
import os
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["BASE_DATA_DIR"] = os.path.join(PROJECT_DIR, "base_data_big")
os.environ["VAL_CORPUS_MIX_WEIGHTS"] = "dclm_edu_score3=70,finephrase_faq=25,dolmino_cranecode=4,nemotron_cc_math_4plus=1"

import torch
from torch import nn

from data.dataloader import tokenizing_distributed_data_loader
from inference.loader import load_model as eval_load_model
from model.gpt import GPT
from training.checkpointing import load_checkpoint
from training.runtime import get_base_dir
from training.schedulers import ForwardScheduleConfig, get_ws

CKPT_DIR = os.path.join(get_base_dir(), "base_checkpoints", "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100")
STEP = 195000
DEVICE = "cuda:0"
REF_VAL_LOSS = 2.4022

VAL_BS, VAL_T = 64, 4096
GRAD_ACCUM_STEPS = 2
VAL_TOKENS = 20 * 524288
VAL_BATCH_SIZE = 4 * 64 * 1024 * 8
VAL_STEPS = GRAD_ACCUM_STEPS * VAL_TOKENS // VAL_BATCH_SIZE


def load_model():
    model_data, _, meta = load_checkpoint(CKPT_DIR, STEP, DEVICE, load_optimizer=False, rank=0)
    cfg = meta["model_config"]
    ws = get_ws(meta["step"], meta["num_scheduled"], meta["ws_schedule"], meta["ws_final"])

    model = GPT(
        vocab_size=cfg.vocab_size,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        head_dim=cfg.head_dim,
        model_dim=cfg.hidden_size,
        seq_len=cfg.seq_len,
        max_seq_len=cfg.max_seq_len,
        use_paired_head=bool(getattr(cfg, "use_paired_head", False)),
        block_size=cfg.block_size,
        world_size=1,
        device=DEVICE,
        config=cfg,
        ws=ws,
    ).cuda()

    for m in model.modules():
        if isinstance(m, (nn.Embedding, nn.Linear)):
            m.weight.data = m.weight.data.bfloat16()
    model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
    model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()
    model.load_state_dict(model_data, strict=True)
    # pretraining switched to threshold routing at step 193000 (before the last val)
    model.set_moe_routing_mode("threshold")
    return model


def replay_transitions(yarn):
    yarn.apply(3, 7)
    yarn.apply(7, 11)
    yarn.apply(11, 13)


def run_val(model, name):
    ws_short, ws_long = model.ws
    fwd = ForwardScheduleConfig(
        mtp_weights=torch.tensor([1.0], device=DEVICE),
        ws_short=ws_short,
        ws_long=ws_long,
    )
    val_loader = tokenizing_distributed_data_loader(
        VAL_BS, VAL_T, split="val", tokenizer_from="pretrained", device="cuda"
    )

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for _ in range(VAL_STEPS):
            inputs, targets = next(val_loader)
            B, T = inputs.shape
            cum = torch.arange(0, B * T + 1, T, device=inputs.device, dtype=torch.int32)
            loss, _ = model(inputs.view(-1), targets.view(-1), cum, fwd)
            val_loss += loss.item()
    val_loss /= VAL_STEPS
    delta = val_loss - REF_VAL_LOSS
    print(f"{name:38s} attn_scale={model.yarn.attn_scale:.4f}  val_loss={val_loss:.4f}  "
          f"delta_vs_2.4022={delta:+.4f}", flush=True)
    return val_loss


def run_variant(model, name, apply_yarn, attn_scale, ws_short, ws_long):
    model.yarn.reset()
    model.yarn_paired_head.reset()
    if apply_yarn is not None:
        apply_yarn(model.yarn)
    if attn_scale is not None:
        model.yarn.attn_scale = attn_scale
    model.ws = (ws_short, ws_long)
    return run_val(model, name)


def run_smoke(model, name):
    """Val on a model loaded exactly as eval does (load_moe_et.load_model):
    yarn state + ws already set, no manual yarn manipulation."""
    return run_val(model, name)


def main():
    t0 = time.time()
    model = load_model()
    print(f"model loaded in {time.time() - t0:.1f}s; ws_final state = "
          f"short={get_ws(STEP, STEP, (3, 7, 11), 13)[0]} long={get_ws(STEP, STEP, (3, 7, 11), 13)[1]}", flush=True)
    print(f"reference pretrain val_loss (step {STEP}) = {REF_VAL_LOSS}", flush=True)
    print(f"val_steps={VAL_STEPS} (each {VAL_BS * VAL_T} tokens)", flush=True)
    print("-" * 100, flush=True)

    replay = lambda yarn: replay_transitions(yarn)

    results = []
    results.append(("A eval-convention reset ws6/13", run_variant(model, "A eval-convention reset ws6/13", None, 0.1, 6, 13)))
    results.append(("B freq-replay scale0.1 ws6/13", run_variant(model, "B freq-replay scale0.1 ws6/13", replay, 0.1, 6, 13)))
    results.append(("C pretrain-final ws6/20", run_variant(model, "C pretrain-final ws6/20", replay, None, 6, 20)))

    del model
    torch.cuda.empty_cache()
    eval_model = eval_load_model(STEP, "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100")
    print(f"D loaded via eval loader: ws={eval_model.ws}", flush=True)
    results.append(("D eval-loader state ws6/20", run_smoke(eval_model, "D eval-loader state ws6/20")))

    print("-" * 100, flush=True)
    print("summary (target reference = 2.4022):", flush=True)
    for name, v in results:
        print(f"  {name:28s} -> {v:.4f} (delta {v - REF_VAL_LOSS:+.4f})", flush=True)


if __name__ == "__main__":
    main()
