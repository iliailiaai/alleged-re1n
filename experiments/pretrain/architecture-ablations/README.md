# Pretrain: Architecture Ablations (Extracted from Training Notebooks)

Lossless archive of all **43 runs (532 validation points)** originally logged inside the
5 exploratory Jupyter notebooks (`a_train_base.ipynb`, `a_train_moe.ipynb`,
`a_train_moe_h.ipynb`, `train_moes.ipynb`, `train_moe_et.ipynb`).

All 24.98 MB of raw notebook stdout logs are preserved losslessly in [`raw_logs/`](raw_logs/)
(1.56 MB total with `zstd -19`, SHA-256 verified in [`manifest.json`](manifest.json)).

## Key Architecture Progression (2,100 steps)

| Architecture | Trainer | Tag | Wall-Clock (min) | Final Val Loss |
|---|---|---|---:|---:|
| Dense GPT (`d11`) | `train_gpt.py` | `d11_0` | 33.8 | 3.0393 |
| MoE-H (`2x8` + shared) | `train_gpt_moe_h.py` | `d11_0_2x8_gbmm_1.25_sh` | 73.1 | 2.9791 |
| MoE-H (`2x36` + shared) | `train_gpt_moe_h.py` | `d11_0_2x36_gbmm_1.25_sh` | 82.2 | 2.9660 |
| MoE-ET (`16` experts) | `train_gpt_moe_et.py` | `d11_et16_off3init` | 41.1 | 2.9568 |
| **MoE-ET (`32` experts, no MTP)** | `train_gpt_moe_et.py` | `d11_et32_offmtp_mg` | **45.5** | **2.9355** |
| MoE-ET (`32` experts, 7k steps) | `train_gpt_moe_et.py` | `d11_et32_offmtp_mg1_7k` | — | **2.7898** |

## Plots

![Architecture Progression at 2.1k Steps (vs Step and Wall-Clock Time)](plots/arch_progression_2100.png)

![ET Routing Ablations](plots/et_ablations.png)

## Files

- [`manifest.json`](manifest.json) — Command, parameter count, steps, val loss, and SHA-256 for all 43 runs
- [`val_metrics.csv`](val_metrics.csv) — Parsed validation loss curves across all runs
- [`raw_logs/`](raw_logs/) — Complete lossless zstd-compressed logs per notebook cell
