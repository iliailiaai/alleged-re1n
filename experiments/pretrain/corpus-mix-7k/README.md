# Pretrain: 7k Corpus-Mix Ablations & Width/Depth Scaling Probes

Short 7,000-step (~3.67B token) ablations on the 1B ET-MoE architecture to choose the
pretraining corpus mixture and tokenizer before launching the 100B-token runs, followed
by 2k–4k width/depth scaling probes to select the 8B configuration (`d22_w1664`).

## Key Findings

- **Corpus mix:** 70% `dclm_edu_score3` + 25% `finephrase_faq` + 4% `dolmino_cranecode` + 1% `nemotron_cc_math_4plus` balanced strong core likelihood scores (`all_base 0.53–0.54`) with code/math coverage.
- **Tokenizer:** Standard GPT-2 `r50k_base` (50k) outperformed the custom 32k corpus BPE (`all_base 0.53` vs `0.51`, `arc_easy 0.57` vs `0.47`).
- **8B shape selection:** Comparing `d11_w1536`, `d22_w1024`, `d11_w2304`, `d44_et32`, and `d22_w1664` selected `depth=22, model_dim=1664` (`macro_blocks=2`).

## Plots

![7k Benchmark Comparison](plots/benchmark_comparison.png)

![7k Validation Loss Comparison](plots/val_loss_comparison.png)

![Width/Depth Scaling Probes](plots/scaling_probes_val_loss.png)

## Files

- [`results.json`](results.json) — Benchmark metrics across all 9 7k checkpoints
- [`val_metrics.csv`](val_metrics.csv) — Validation loss curves for 7k mix runs and scaling probes
- [`checkpoints.json`](checkpoints.json) — Off-Git HDD inventory of 7k checkpoints
