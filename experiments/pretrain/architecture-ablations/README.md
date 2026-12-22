# Pretrain: Architecture Ablations (Extracted from Training Notebooks)

Lossless archive of all **43 runs (532 validation points)** originally logged inside the
5 exploratory Jupyter notebooks (`a_train_base.ipynb`, `a_train_moe.ipynb`,
`a_train_moe_h.ipynb`, `train_moes.ipynb`, `train_moe_et.ipynb`).

All 24.98 MB of raw notebook stdout logs are preserved losslessly in [`raw_logs/`](raw_logs/)
(1.56 MB total with `zstd -19`, SHA-256 verified in [`manifest.json`](manifest.json)).

## Controlled Iso-Time Comparison: Dense vs MoE-ET (4,000 steps, 2.10B tokens)

Both runs share identical settings (`Paired Head Off`, `MTP Off`, `524k tok/step`):

| Architecture | Trainer | Tag | Params | Wall-Clock (min) | Final Val Loss |
|---|---|---|---:|---:|---:|
| D11 ET-16 (baseline gate) | `train_gpt_moe_et.py` | `d11_et16` | 623M | 81.0 | 3.0679 |
| D13 Dense (`13 × 896`) | `train_gpt.py` | `d13_base_off3` | 347M | 84.0 | 2.9044 |
| **D11 ET-16 (tuned gate, 16R + 1S)** | `train_gpt_moe_et.py` | `d11_et16_off3mglong` | **623M** | **82.0** | **2.8676** |

## MoE Architecture Progression (2,100 steps, Paired Head Off)

*(The earlier `d11_0` Dense run used Paired Head ON and is excluded from the direct MoE comparison.)*

| Architecture | Trainer | Tag | Wall-Clock (min) | Final Val Loss |
|---|---|---|---:|---:|
| MoE-H (`2x8` + shared) | `train_gpt_moe_h.py` | `d11_0_2x8_gbmm_1.25_sh` | 73.1 | 2.9791 |
| MoE-H (`2x36` + shared) | `train_gpt_moe_h.py` | `d11_0_2x36_gbmm_1.25_sh` | 82.2 | 2.9660 |
| MoE-ET (`16` experts) | `train_gpt_moe_et.py` | `d11_et16_off3init` | 41.1 | 2.9568 |
| **MoE-ET (`32` experts)** | `train_gpt_moe_et.py` | `d11_et32_offmtp_mg` | **45.5** | **2.9355** |
| MoE-ET (`32` experts, 7k steps) | `train_gpt_moe_et.py` | `d11_et32_offmtp_mg1_7k` | — | **2.7898** |

## Plots

![Controlled Iso-Time Dense vs MoE-ET (4k Steps)](plots/dense_vs_et_4k.png)

![MoE Architecture Progression at 2.1k Steps (vs Step and Wall-Clock Time)](plots/arch_progression_2100.png)

## Files

- [`manifest.json`](manifest.json) — Command, parameter count, steps, val loss, and SHA-256 for all 43 runs
- [`val_metrics.csv`](val_metrics.csv) — Parsed validation loss curves across all runs
- [`raw_logs/`](raw_logs/) — Complete lossless zstd-compressed logs per notebook cell
