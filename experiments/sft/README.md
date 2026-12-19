# SFT: Supervised Fine-Tuning (1B ET-MoE)

Supervised fine-tuning of the 1B 195k base checkpoint on `smol-smoltalk` + `openhermes-100k`
with assistant-only loss masking, fixed `(6, 13)` / `(6, 20)` attention windows, and
optional pretrain-corpus replay (`10M` tokens spread across 2 epochs) to curb forgetting.

## Summary

| Run | LR Peak | Pretrain Replay | Steps | Final SFT Val | Best SFT Val | Pretrain Val (base: 2.4022) |
|---|---:|:---:|---:|---:|---:|---:|
| **`instruct-pr-lr0.04`** (selected) | 0.04 | Yes | 6,965 | **1.0189** | 1.0185 | **2.5008** (+0.099) |
| `instruct-pr-lr0.09` | 0.09 | Yes | 6,965 | 0.9697 | 0.9693 | 2.6095 (+0.207) |
| `instruct-npr-lr0.04` | 0.04 | No | 6,659 | 1.0145 | 1.0144 | 2.6176 (+0.215) |
| `instruct-npr-lr0.01` | 0.01 | No | 1,000 | 1.4543 | 1.3642 | 2.5537 |
| `instruct-npr-lr0.09` | 0.09 | No | 2,300 | 1.0228 | 1.0228 | 2.5165 |
| `instruct-npr-lr0.4` | 0.40 | No | 600 | 1.1838 | 1.1838 | 2.8670 |

> **Key takeaway:** Interleaving 10M pretrain replay tokens (`instruct-pr-lr0.04`) achieves
> nearly identical SFT validation loss to no-replay (`1.0189` vs `1.0145`) while cutting
> pretrain-domain forgetting by **>50%** (`+0.099` vs `+0.215` nats).
> Note: `eval_results/sft_smoke*` in the archive contains 1-sample smoke checks only (not full instruct benchmarks).

## Plots

![SFT Validation Loss and Forgetting](plots/sft_val_and_forgetting.png)

![SFT Per-Category Validation Loss](plots/sft_categories.png)

![SFT Learning Rate Sweep](plots/sft_lr_sweep.png)

## Reproduce

```bash
TRAIN_CORPUS_MIX_WEIGHTS="dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4" \
VAL_CORPUS_MIX_WEIGHTS="$TRAIN_CORPUS_MIX_WEIGHTS" \
OUT_TAG=d11-et32-instruct-pr LR_PEAK=0.04 PRETRAIN_REPLAY=1 TOKENS_PER_STEP=131072 DISABLE_FP8=1 \
  torchrun --standalone --nproc_per_node=1 sft/train.py
```

## Files

- [`val_metrics.csv`](val_metrics.csv), [`metrics.csv`](metrics.csv), [`results.json`](results.json)
- [`checkpoints.json`](checkpoints.json) — Off-Git HDD inventory
- [`raw_logs/`](raw_logs/) — Lossless zstd-compressed logs for all 7 runs
