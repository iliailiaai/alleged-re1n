# Alignment: HyPO Preference Optimization (1B ET-MoE)

Hybrid Preference Optimization (HyPO) on `aladinDJ/ultramix-DPO-annotated` starting from
the `d11-et32-instruct-pr` SFT checkpoint, with simultaneous monitoring of preference
accuracy, chosen-vs-rejected log-prob margin, SFT val loss, and pretrain val loss.

## Summary

| Run | Base SFT | `beta` | LR Peak | Steps | HyPO Loss | Pref Acc | Margin | SFT Val | Pretrain Val |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pr-po-b0.1-lr1.3e-4`** (selected) | `instruct-pr` | 0.1 | 1.3e-4 | 2,439 | 0.6912 | **63.0% → 66.1%** | 0.728 | **1.0727** | **2.5651** |
| `pr-po-b0.5-lr1.3e-4` | `instruct-pr` | 0.5 | 1.3e-4 | 2,439 | 0.7013 | 62.8% → 65.6% | 0.685 | 1.0735 | 2.5648 |
| `pr-po-b0.1-lr5e-4` | `instruct-pr` | 0.1 | 5.0e-4 | 2,439 | 0.6889 | 63.0% → 66.5% | 0.779 | 1.0928 | 2.5837 |
| `pr-po-b0.1-lr1e-3` | `instruct-pr` | 0.1 | 1.0e-3 | 2,439 | 0.6830 | 63.2% → 67.8% | 0.912 | 1.1667 | 2.6360 |
| `npr-po-b0.5-lr1.3e-4` | `instruct-npr` | 0.5 | 1.3e-4 | 2,800 | 0.7008 | 62.6% → 65.5% | 0.682 | 1.0720 | 2.7474 |
| `npr-po-b0.5-lr1e-3` | `instruct-npr` | 0.5 | 1.0e-3 | 700 | 0.7027 | 62.3% → 65.7% | 0.676 | 1.0627 | 2.7378 |
| `npr-po-b0.5-lr4e-3` | `instruct-npr` | 0.5 | 4.0e-3 | 600 | 0.6545 | 62.6% → 69.1% | 0.957 | 1.2844 | 3.0317 |

## Plots

![HyPO Loss and Preference Accuracy](plots/hypo_loss_and_accuracy.png)

![HyPO Reward Margin and SFT Retention](plots/hypo_margins_and_forgetting.png)

## Reproduce

```bash
PO_BETA=0.1 PO_BASE_TAG=d11-et32-instruct-pr LR_PEAK=0.00013 EPOCHS=1 \
TOKENS_PER_STEP=131072 OUT_TAG=d11-et32-instruct-pr-po-b0.1 DISABLE_FP8=1 \
  torchrun --standalone --nproc_per_node=1 alignment/train.py
```

## Files

- [`val_metrics.csv`](val_metrics.csv), [`metrics.csv`](metrics.csv), [`results.json`](results.json)
- [`checkpoints.json`](checkpoints.json) — Off-Git HDD inventory
- [`raw_logs/`](raw_logs/) — Lossless zstd-compressed logs for all 7 runs
