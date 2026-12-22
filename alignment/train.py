"""HyPO Preference Optimization (alignment) entrypoint for the ET MoE model.

Loads an SFT instruct checkpoint as both the initial policy and frozen reference
model, then optimizes the HyPO objective over chosen/rejected preference pairs
while tracking SFT and pretrain validation losses for forgetting.

Example:
    PO_BETA=0.1 PO_BASE_TAG=d11-et32-instruct-pr LR_PEAK=0.00013 EPOCHS=1 \
        TOKENS_PER_STEP=131072 OUT_TAG=d11-et32-instruct-pr-po-b0.1 DISABLE_FP8=1 \
        torchrun --nproc_per_node=1 alignment/train.py
"""

import copy
import gc
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist

from alignment.dataloader import PODataset, POValSubset
from alignment.hypo import _per_seq_response_log_probs, hypo_loss, run_po_val
from sft.dataloader import ValSubset
from sft.train import (
    WS_LONG_TRAIN,
    WS_LONG_VAL,
    WS_SHORT_TRAIN,
    WS_SHORT_VAL,
    SFTTrainingManager,
    compile_model_for_runtime,
    env_float,
    env_int,
    env_str,
    get_sft_lrm,
    grad_norm,
    load_posttrain_model,
    run_pretrain_val,
    run_sft_val,
)
from training.checkpointing import save_checkpoint
from training.runtime import get_base_dir
from training.schedulers import ForwardScheduleConfig


def resolve_base_step(base_ckpt_dir: Path, requested_step: int) -> int:
    if requested_step > 0:
        return requested_step

    ckpt_steps = [
        int(p.stem.split("_")[1])
        for p in base_ckpt_dir.glob("model_*.pt")
        if p.stem.startswith("model_")
    ]
    if not ckpt_steps:
        raise ValueError(f"PO alignment: no model_*.pt found in {base_ckpt_dir}")

    return max(ckpt_steps)


def main() -> None:
    po_beta = env_float("PO_BETA", 0.5)
    po_base_tag = env_str("PO_BASE_TAG", "d11-et32-instruct-0.04-npr")
    po_base_step = env_int("PO_BASE_STEP", 0)
    po_dataset_dir = env_str("PO_DATASET_DIR", "base_data/po/ultramix_dpo_annotated")
    po_pretrain_val_mix = env_str(
        "PO_PRETRAIN_VAL_MIX",
        "dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4",
    )

    out_tag = env_str("OUT_TAG", "d11-et32-instruct-po")
    tokens_per_step = env_int("TOKENS_PER_STEP", 131072)
    epochs = env_int("EPOCHS", 2)
    val_every = env_int("VAL_EVERY", 100)
    val_tokens = env_int("VAL_TOKENS", 2097152)
    po_sft_val_tokens = env_int("PO_SFT_VAL_TOKENS", val_tokens // 2)
    po_pretrain_val_tokens = env_int("PO_PRETRAIN_VAL_TOKENS", val_tokens // 2)
    lr_peak = env_float("LR_PEAK", 0.004)
    warmup_frac = env_float("WARMUP_FRAC", 0.03)
    grad_clip = env_float("GRAD_CLIP", 0.0)
    save_every = env_int("SAVE_EVERY", 0)
    print_logs = env_str("PRINT_LOGS", "full")
    max_steps = env_int("MAX_STEPS", 0)
    seed = env_int("SEED", 1337)
    adam_lr = 0.0045

    base_dir = get_base_dir()
    load_dir = base_dir / "base_checkpoints" / po_base_tag
    out_dir = base_dir / "base_checkpoints" / out_tag
    checkpoint_step = resolve_base_step(load_dir, po_base_step)

    torch.empty(
        1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
    ).backward()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 1, f"Alignment script currently supports world_size=1, got {world_size}"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    master_process = rank == 0

    run_id = env_str("RUN_ID", f"{out_tag}_lr{lr_peak}_{time.strftime('%Y%m%d_%H%M%S')}")
    logfile = None
    if master_process:
        os.makedirs("logs", exist_ok=True)
        logfile = f"logs/{run_id}.txt"
        print(logfile)

    def print0(s: str, console: bool = False) -> None:
        if master_process and logfile is not None:
            with open(logfile, "a") as f:
                if console:
                    print(s, flush=True)
                print(s, file=f)

    print0(
        f"PO config: base={po_base_tag}@{checkpoint_step} out={out_tag} "
        f"beta={po_beta} dataset={po_dataset_dir} tokens_per_step={tokens_per_step} "
        f"epochs={epochs} lr_peak={lr_peak} warmup_frac={warmup_frac} "
        f"val_every={val_every} val_tokens={val_tokens} grad_clip={grad_clip} "
        f"seed={seed} max_steps={max_steps}",
        console=True,
    )

    model, cfg, src_meta = load_posttrain_model(load_dir, checkpoint_step, device, rank, print0)
    gate_optimizer = getattr(cfg, "et_gate_optimizer", "muon")

    print0("Building frozen reference model for HyPO...", console=True)
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    print0("Reference model ready (eval, no_grad)", console=True)

    num_params = sum(p.numel() for p in model.parameters())
    print0(f"Number of parameters: {num_params:,}", console=True)
    print0(f"Vocab size: {cfg.vocab_size:,}", console=True)
    print0(f"num_layers: {cfg.num_layers}, model_dim: {cfg.hidden_size}, num_heads: {cfg.num_heads}", console=True)

    orig_model = model
    model = compile_model_for_runtime(model, print0)

    print0("Loading PO data...", console=True)
    train_ds = PODataset(split="train", dataset_dir=po_dataset_dir)
    val_sub = POValSubset(dataset_dir=po_dataset_dir, val_tokens=val_tokens, device=str(device))
    sft_val_sub = ValSubset(val_tokens=po_sft_val_tokens, device=str(device))
    print0(f"train pairs: {train_ds.n_pairs:,}, tokens: {train_ds.total_tokens:,}", console=True)
    print0(f"val pairs: {val_sub.n_pairs:,}", console=True)
    print0(f"sft_val subsample: {sum(sft_val_sub.cat_tokens.values()):,} tokens", console=True)

    steps_per_epoch = train_ds.make_epoch(seed=seed, tokens_per_step=tokens_per_step)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, round(warmup_frac * total_steps))

    # TODO: Fix grad_clip for non-replicated DistAdam in alignment (clips param.grad after reduce_scatter into grad_slice).
    if grad_clip > 0.0:
        raise NotImplementedError(
            "GRAD_CLIP > 0 is not yet supported in SFTTrainingManager (DistAdam reduce_scatters before clipping); "
            "set GRAD_CLIP=0"
        )
    training_manager = SFTTrainingManager(
        orig_model,
        gate_optimizer=gate_optimizer,
        adam_lr=adam_lr,
        tokens_per_step=tokens_per_step,
        total_steps=total_steps,
    )
    adam_params = [p for g in training_manager.adam_opt.param_groups for p in g["params"]]
    muon_params = [p for g in training_manager.muon_opt.param_groups for p in g["params"]]
    grad_clip_enabled = grad_clip > 0.0

    print0(
        f"steps/epoch: {steps_per_epoch}, total_steps: {total_steps}, warmup: {warmup_steps}",
        console=True,
    )

    train_schedule = ForwardScheduleConfig(mtp_weights=None, ws_short=WS_SHORT_TRAIN, ws_long=WS_LONG_TRAIN)
    val_schedule = ForwardScheduleConfig(mtp_weights=None, ws_short=WS_SHORT_VAL, ws_long=WS_LONG_VAL)

    print0("Compiling model and warming up kernels", console=True)
    with torch.no_grad():
        for b in val_sub.iter_batches():
            model(b["chosen"]["inputs"], target_seq=None, seqlens=b["chosen"]["cum_seqlens"], schedule_cfg=val_schedule, pos=b["chosen"]["pos"])
            model(b["rejected"]["inputs"], target_seq=None, seqlens=b["rejected"]["cum_seqlens"], schedule_cfg=val_schedule, pos=b["rejected"]["pos"])
            break

    model.train()
    for pairs in train_ds.batches[:3]:
        b = train_ds.materialize(pairs, device=str(device))
        model(b["chosen"]["inputs"], target_seq=None, seqlens=b["chosen"]["cum_seqlens"], schedule_cfg=train_schedule, pos=b["chosen"]["pos"])
        model(b["rejected"]["inputs"], target_seq=None, seqlens=b["rejected"]["cum_seqlens"], schedule_cfg=train_schedule, pos=b["rejected"]["pos"])
        break
    # Clear warmup cutoff accumulators so warmup does not pollute step 0's cutoff EMA update.
    for block in orig_model.blocks:
        moe = getattr(block, "moe", None)
        if hasattr(moe, "cutoff_accum_sum"):
            moe.cutoff_accum_sum.zero_()
            moe.cutoff_accum_count.zero_()
    model.zero_grad(set_to_none=True)
    gc.collect()

    print0("=== PO training start ===", console=True)
    model.train()
    approx_training_time_ms = 0.0
    smooth_loss = 0.0
    val_loss = 0.0
    total_step_counter = 0
    last_val_step = -1

    stop_training = False
    for epoch in range(epochs):
        n_batches = train_ds.make_epoch(seed=seed + epoch * 99991, tokens_per_step=tokens_per_step)
        print0(f"epoch {epoch + 1}/{epochs}: {n_batches} batches @ {tokens_per_step} tokens/step", console=True)

        bi = 0
        while bi < n_batches:
            step = total_step_counter
            is_last_batch = bi == n_batches - 1

            if step != last_val_step and (step % val_every == 0 or (epoch == epochs - 1 and is_last_batch)):
                po_val_metrics = run_po_val(
                    model,
                    ref_model,
                    val_sub,
                    sft_val_sub,
                    cfg,
                    device,
                    val_schedule,
                    po_beta=po_beta,
                    po_pretrain_val_mix=po_pretrain_val_mix,
                    po_pretrain_val_tokens=po_pretrain_val_tokens,
                    run_sft_val_fn=run_sft_val,
                    run_pretrain_val_fn=run_pretrain_val,
                )
                val_loss = po_val_metrics["loss"]
                last_val_step = step
                sft_cat_str = " | ".join(
                    f"{k}:{v:.4f}" for k, v in po_val_metrics["sft_val_losses"].items()
                )
                print0(
                    f"val step:{step:05d} | hypo_loss:{po_val_metrics['loss']:.4f} | "
                    f"po_acc:{po_val_metrics['acc']:.4f} | margin:{po_val_metrics['margin']:.4f} | "
                    f"ref_margin:{po_val_metrics['ref_margin']:.4f} | "
                    f"sft_val:{po_val_metrics['sft_val_loss']:.4f} | "
                    f"pretrain_val:{po_val_metrics['pretrain_val_loss']:.4f} | "
                    + sft_cat_str,
                    console=True,
                )

            pairs = train_ds.batches[bi]
            bi += 1
            batch = train_ds.materialize(pairs, device=str(device))
            c, r = batch["chosen"], batch["rejected"]

            policy_logps_c = _per_seq_response_log_probs(
                model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"],
                schedule_cfg=train_schedule, pos=c["pos"],
            )
            policy_logps_r = _per_seq_response_log_probs(
                model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"],
                schedule_cfg=train_schedule, pos=r["pos"],
            )
            # Match train-mode routing behavior on ref_model (no grads, cutoff_ema never stepped)
            # so policy_logps == ref_logps holds at step 0 even when et_capacity_factor >= 0.
            ref_model.train()
            with torch.no_grad():
                ref_logps_c = _per_seq_response_log_probs(
                    ref_model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"],
                    schedule_cfg=train_schedule, pos=c["pos"],
                )
                ref_logps_r = _per_seq_response_log_probs(
                    ref_model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"],
                    schedule_cfg=train_schedule, pos=r["pos"],
                )
            ref_model.eval()
            loss, delta_theta, delta_ref = hypo_loss(
                policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, po_beta
            )
            loss_mean = loss.mean()

            tt = batch["n_tokens"]
            st = c["n_response_tokens"] + r["n_response_tokens"]
            seq_mean = (c["seq_len_mean"] + r["seq_len_mean"]) / 2
            seq_max = max(c["seq_len_max"], r["seq_len_max"])
            n_pad = c["n_pad"] + r["n_pad"]
            po_metrics = {
                "po_acc": (delta_theta > 0).float().mean().item(),
                "po_margin": delta_theta.mean().item(),
                "ref_margin": delta_ref.mean().item(),
            }

            training_manager.activate_hooks(step)
            torch.cuda.synchronize()
            step_t0 = time.time()

            loss_mean.backward()
            training_manager.adam_opt.wait_for_gradients()

            clipped_grad_norm = 0.0
            if grad_clip_enabled:
                clipped_grad_norm = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), grad_clip).item()

            grad_norm_adam = grad_norm(adam_params).item()
            grad_norm_muon = grad_norm(muon_params).item()

            lrm = get_sft_lrm(step, total_steps, warmup_steps, lr_peak)
            training_manager.step_optimizers(step, lrm)
            if hasattr(orig_model, "step_complete"):
                orig_model.step_complete(step=step, ema_start_steps=0, threshold_warmup_steps=0)

            torch.cuda.synchronize()
            dt = time.time() - step_t0

            approx_training_time_ms += 1000 * dt
            step_avg_ms = approx_training_time_ms / (step + 1)

            ema_beta = 0.9
            smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * loss_mean.item()

            tok_per_sec = int(tt / dt)
            mem_gb = torch.cuda.memory_allocated() / 1e9
            print_grad_norm = f" grad norm: {clipped_grad_norm:.4f} |" if grad_clip_enabled else ""
            po_tag = (
                f" | po_acc:{po_metrics['po_acc']:.3f}"
                f" | po_margin:{po_metrics['po_margin']:.4f}"
                f" | ref_margin:{po_metrics['ref_margin']:.4f}"
            )

            if print_logs == "simple":
                print0(
                    f"step:{step + 1}/{total_steps} train_time:{approx_training_time_ms:.0f}ms "
                    f"step_avg:{step_avg_ms:.2f}ms "
                    f"| grad_norm_adam:{grad_norm_adam / 1000:.3f} | grad_norm_muon:{grad_norm_muon / 1000:.3f}",
                    console=True,
                )
            else:
                print0(
                    f"step:{step + 1:05d}/{total_steps:05d} epoch:{epoch + 1}/{epochs} "
                    f"| loss:{loss_mean.item():.6f} | lrm:{lrm:.4f}{print_grad_norm} "
                    f"| grad_norm_adam:{grad_norm_adam / 1000:.3f} | grad_norm_muon:{grad_norm_muon / 1000:.3f} "
                    f"| tok/s:{tok_per_sec:>10,} | total_tok:{tt:>10,} | sup_tok:{st:>10,} "
                    f"| sup_ratio:{st / tt:.3f} | seq_mean:{seq_mean:.1f} "
                    f"| seq_max:{seq_max:5d} | pad:{n_pad / tt:.4f} "
                    f"| mem:{mem_gb:.2f}GB | step_avg:{step_avg_ms:.1f}ms{po_tag}",
                    console=True,
                )

            total_step_counter += 1
            if max_steps > 0 and total_step_counter >= max_steps:
                print0(f"SMOKE: stopping after {max_steps} steps", console=True)
                stop_training = True
                break

            if (step > 0 and save_every > 0 and step % save_every == 0) or (bi == n_batches):
                save_checkpoint(
                    str(out_dir),
                    step,
                    orig_model.state_dict(),
                    [opt.state_dict() for opt in training_manager.optimizers],
                    {
                        "step": step,
                        "val_loss": val_loss,
                        "model_config": cfg,
                        "user_config": {
                            "src_tag": po_base_tag,
                            "out_tag": out_tag,
                            "checkpoint_step": checkpoint_step,
                            "tokens_per_step": tokens_per_step,
                            "epochs": epochs,
                            "val_every": val_every,
                            "val_tokens": val_tokens,
                            "lr_peak": lr_peak,
                            "warmup_frac": warmup_frac,
                            "steps_per_epoch": steps_per_epoch,
                            "po_mode": True,
                            "po_beta": po_beta,
                            "po_base_tag": po_base_tag,
                            "po_dataset_dir": po_dataset_dir,
                        },
                        "num_scheduled": total_steps,
                        "ws_schedule": (13,),
                        "ws_final": 13,
                        "pretrain_ws_schedule": tuple(src_meta.get("pretrain_ws_schedule", src_meta["ws_schedule"])),
                        "loop_state": {
                            "epoch": epoch,
                            "smooth_train_loss": smooth_loss,
                            "total_training_time": approx_training_time_ms,
                        },
                    },
                    rank=rank,
                )

        if stop_training:
            break

    print0(
        f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
        f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB",
        console=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
