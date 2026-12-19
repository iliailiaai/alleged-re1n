# alleged-re1n

Research repository for **Expert-Thresholding (ET) Mixture-of-Experts GPT** models trained
from scratch up to **102.2B tokens** (1B and 8B parameters), followed by Supervised
Fine-Tuning (SFT with pretrain replay) and HyPO Preference Optimization.

## Headline Results

| Model | Params | Tokens | Final Val Loss | Core 5 Base (`all_base`) | All Likelihood (`all_ll`) | Overall 13-Task (`avg_all`) |
|---|---:|---:|---:|---:|---:|---:|
| **1B ET-MoE** (`d11, w768`) | 1.00B | 102.2B | 2.4022 | 0.58 | 0.43 | 0.31 |
| **8B ET-MoE** (`d22, w1664`) | 8.00B | 102.2B | **2.0763** | **0.67** | **0.51** | **0.39** |
| *Reference: TinyLlama-1.1B@105B* | 1.10B | 105B | — | 0.55 | 0.41 | 0.29 |
| *Reference: SmolLM-1.7B* | 1.70B | 1,000B | — | 0.69 | 0.51 | 0.39 |
| *Reference: Qwen2-0.5B* | 0.50B | 7,000B | — | 0.58 | 0.50 | 0.38 |

![1B vs 8B Validation Loss](experiments/plots/1b_vs_8b_val_loss.png)

![Benchmarks vs HF Baselines](experiments/plots/benchmarks_vs_hf.png)

See [`experiments/README.md`](experiments/README.md) for the full model lineage, all 25 training/evaluation plots, metrics, and lossless compressed raw logs (`1b-100b`, `8b-100b`, 43 notebook ablations, SFT, and HyPO).

## Architecture Overview

- **Backbone (`model/`):** Decoder-only Transformer with sliding-window & long-window attention, YaRN RoPE extension (`[1,3] → [3,7] → [5,11] → [6,13] → 20`), smear gate, value embeddings, U-Net skip connection, and backout residual.
- **MoE-ET (`model/moe.py`):** First layer dense; remaining layers use 32 routed experts + 1 shared expert (`G=2, E=16`), trained with top-k routing and switched to EMA threshold routing at step 193k.
- **Optimization (`training/`):** `NorMuon` (Triton Polar Express orthogonalization + variance reduction) for matrix weights + `DistAdam` for embeddings/scalars, supporting both sharded and replicated DP layouts.
- **Detailed layer table:** [`docs/architecture.md`](docs/architecture.md)

## Repository Layout

```text
├── model/          # GPT, attention, RoPE/YaRN, MoE-ET, and core layers
├── training/       # Optimizers (NorMuon/DistAdam), Triton kernels, FP8, schedulers, DP, checkpointing
├── pretrain/       # Pretrain trainer, diagnostics, DP1/DP4 launcher & GPU checks
├── sft/            # SFT dataset prep, packed dataloader, and SFT trainer (with pretrain replay)
├── alignment/      # HyPO preference dataloader, loss, and alignment trainer
├── inference/      # Checkpoint loader, OpenAI-compatible FastAPI server, and interactive CLI
├── evaluation/     # lm-evaluation-harness runner, instruct eval, CORE eval, and summary tables
├── data/           # Streaming corpus-mix dataloaders and preparation scripts
├── tokenizer/      # RustBPE/tiktoken/HF tokenizer wrapper, chat template, and saved vocabs
├── configs/        # Canonical pretraining profiles (1B & 8B DP)
├── experiments/    # Reproducible experiment records, metrics CSV/JSON, compressed raw logs, 25 plots
├── scripts/        # Shell launchers and standalone verification checks
├── tests/          # Unit, DP equivalence, inference server, and A/B numerical parity suite
├── docs/           # Architecture spec, equivalence report, known bugs, and training notes
├── legacy/         # Archived earlier architectures, trainers, stripped notebooks, and cluster ops
└── rustbpe_rs/     # PyO3 Rust BPE extension
```

## Setup

```bash
# Install Python dependencies & build rustbpe (uses pyproject.toml + uv.lock)
./scripts/install_deps.sh
source .venv/bin/activate

# Optional environment variables
cp .env.example .env
```

## Quick Commands

### Inference (Interactive CLI & OpenAI-Compatible Server)

```bash
# Interactive one-shot chat
python inference/interact.py \
  --checkpoint d11-et32-instruct-pr-po-b0.1 \
  --step 2439 --instruct --gpu 0

# OpenAI-compatible HTTP server (/v1/chat/completions)
python inference/engine.py \
  --checkpoint d11-et32-instruct-pr-po-b0.1 \
  --step 2439 --host 127.0.0.1 --port 8000 --gpu 0
```

### Pretraining

```bash
# 1B ET-MoE (102B tokens)
./experiments/pretrain/1b-100b/launch.sh

# 8B ET-MoE (DP1 or DP4 — add --dry-run to inspect the resolved command)
python pretrain/launch.py --world-size 4 --gpus 0,1,2,3 --data-dir /path/to/base_data --dry-run
```

### SFT & HyPO Alignment

```bash
# SFT with pretrain replay
OUT_TAG=d11-et32-instruct-pr LR_PEAK=0.04 PRETRAIN_REPLAY=1 DISABLE_FP8=1 \
  torchrun --standalone --nproc_per_node=1 sft/train.py

# HyPO alignment from SFT checkpoint
PO_BETA=0.1 PO_BASE_TAG=d11-et32-instruct-pr LR_PEAK=0.00013 EPOCHS=1 DISABLE_FP8=1 \
  torchrun --standalone --nproc_per_node=1 alignment/train.py
```

### Evaluation & Plots

```bash
# Summarize all benchmark JSONs
python evaluation/summarize.py --dir eval_results

# Run expanded lm-evaluation-harness suite on an ET checkpoint
python evaluation/harness.py expanded --kind et --model-tag <tag> --step <step>

# Regenerate all 25 plots under experiments/
python experiments/plot_metrics.py
```

### Testing & Verification

```bash
# Fast unit + A/B equivalence suite
pytest -v -m "not slow" tests/

# Full suite (includes 25-step CPU pretrain parity)
pytest -v tests/

# Linter check (ruff linter only)
ruff check model/ training/ tokenizer/ data/ pretrain/ sft/ alignment/ inference/ evaluation/ experiments/plot_metrics.py
```

## Documentation

- [`experiments/README.md`](experiments/README.md) — Experiment index, lineage diagram, and plots
- [`docs/architecture.md`](docs/architecture.md) — Layer-by-layer ET-MoE specification
- [`docs/equivalence_report.md`](docs/equivalence_report.md) — Numerical A/B parity verification report
- [`docs/known_bugs.md`](docs/known_bugs.md) — Documented pre-existing bugs preserved for refactor equivalence
- [`docs/training_notes.md`](docs/training_notes.md) — Chronological engineering log
- [`legacy/README.md`](legacy/README.md) — Archived pre-ET code and notebooks
