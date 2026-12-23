# Experiments

All training curves, benchmark tables, and compressed raw logs are committed here.
Every plot in this directory can be regenerated from the committed CSV/JSON files via:

```bash
python experiments/plot_metrics.py
```

## Model Lineage

```mermaid
flowchart TD
    A["Architecture Ablations<br/>(Dense -> MoE -> MoE-H -> MoE-ET)"] --> B["Corpus Mix & Scaling Probes<br/>(7k mixes + width/depth)"]
    B --> C["Pretrain 1B-100B<br/>d11 w768 ET-32 | 102.2B tok<br/>val: 2.4022 | avg: 0.31"]
    B --> D["Pretrain 8B-100B<br/>d22 w1664 ET-32 | 102.2B tok<br/>val: 2.0763 | avg: 0.39"]
    C --> E["SFT: instruct-pr-lr0.04<br/>SmolTalk + 10M pretrain replay<br/>sft_val: 1.0189 | pt_val: 2.5008"]
    C --> F["SFT: instruct-pr-lr0.09<br/>sft_val: 0.9697 | pt_val: 2.6095"]
    C --> G["SFT: instruct-npr-lr0.04<br/>No replay<br/>sft_val: 1.0145 | pt_val: 2.6176"]
    E --> H["Alignment: pr-po-b0.1-lr1.3e-4<br/>HyPO beta=0.1 | acc: 63.0% -> 66.1%"]
    E --> I["Alignment: pr-po-b0.5-lr1.3e-4<br/>HyPO beta=0.5 | acc: 62.8% -> 65.6%"]
    E --> J["Alignment: pr-po-b0.1-lr5e-4 / 1e-3<br/>Higher LR sweep | acc up to 67.8%"]
```

## Headline Results

![Benchmarks vs HF Baselines](plots/benchmarks_vs_hf.png)

![Training Efficiency and DDP Scaling](plots/training_efficiency.png)

![1B vs 8B Validation Loss](plots/1b_vs_8b_val_loss.png)

## Experiment Index

| Experiment | Stage | Params | Tokens / Steps | Key Outcome | Raw Logs |
|---|---|---:|---:|---|---|
| [pretrain/1b-100b](pretrain/1b-100b/README.md) | Pretrain | 1.00B | 102.2B / 195k | `val_loss 2.4022`, `all_base 0.58`, `avg_all 0.31` | `raw.log.zst` (6.4 MB) |
| [pretrain/8b-100b](pretrain/8b-100b/README.md) | Pretrain | 8.00B | 102.2B / 195k | `val_loss 2.0763`, `all_base 0.67`, `avg_all 0.39` | `raw.log.zst` (5.9 MB) |
| [pretrain/corpus-mix-7k](pretrain/corpus-mix-7k/README.md) | Pretrain | 1.00B–8B | 3.7B / 7k (+probes) | Selected 70/25/4/1 corpus mix & `d22 w1664` | metrics + 9 eval JSONs |
| [pretrain/architecture-ablations](pretrain/architecture-ablations/README.md) | Pretrain | 0.1B–1.0B | 43 notebook runs | Dense `3.039` → MoE-H `2.966` → MoE-ET `2.936` (2.1k) | `raw_logs/*.zst` (1.6 MB) |
| [sft](sft/README.md) | SFT | 1.00B | 2 epochs / 6,965 steps | Replay halves forgetting (`+0.10` vs `+0.22` pt_val) | `raw_logs/*.zst` |
| [alignment](alignment/README.md) | Alignment | 1.00B | 1 epoch / 2,439 steps | HyPO raises pref acc `63.0% → 66.1%` (`beta=0.1`) | `raw_logs/*.zst` |
| [infra/optimization_log](infra/optimization_log.md) | Infra / Speed | 1.00B–8.00B | B300 (1× / DP2 / DP4) | 8B `96k → 183k` (`41.1% MFU`), DP4 `678k tok/s` | `training_efficiency.json` |
| [baselines](baselines/README.md) | Evaluation | 135M–8B | 14 HF base models | Reference leaderboard under identical harness | `benchmarks.json` |
