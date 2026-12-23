# alleged-re1n

Research repository for experimental large language models, designed to run and research architectures, training pipelines, data selection, and inference end-to-end — covering **pretraining**, **post-training**, **evaluation**, and **inference**, with reproducible logs and ablations.

**Featured models:** **alleged-re1n** (**A80M-1B** and **A0.7B-8B**) — trained from scratch up to **102.2B tokens**, followed by Supervised Fine-Tuning (SFT with pretrain replay) and HyPO Preference Optimization.

## Headline Results

### A80M-1B (80M Active / 1B Total) vs Small Models

| Model | Active / Total | Tokens | Hardware | Training Time | Overall 12-Task (`avg_all`) |
|---|---:|---:|---|---:|---:|
| **A80M-1B** *(measured after `lm_head` fix)* | **80M / 1B** | **102.2B** | **1× B300** | **2.69 days** | **35.0%** |
| *A80M-1B (historical eval, `lm_head` bug)* | *80M / 1B* | *102.2B* | *1× B300* | *2.69 days* | *31.7%* |
| *A80M-1B (projected current speed and fix)* | *80M / 1B* | *102.2B* | *1× B300* | *~1.1 days* | *35.0%* |
| SmolLM2-360M | 360M / 360M | 4T | 128× H100 | ~6.5 days | 36.8% |
| SmolLM-135M | 135M / 135M | 600B | 64× H100 | ~1 day | 31.5% |
| TinyLlama-1.1B @ 50k | 1.1B / 1.1B | 105B | 16× A100 | ~3 days | 29.6% |
| Gemma 3 270M | 270M / 270M | 6T | TPU (n/a) | n/a | 31.7% |
| SmolLM2-135M | 135M / 135M | 2T | 64× H100 | ~3.3 days | 31.6% |
| LFM2.5-230M-Base | 230M / 230M | 28T | n/a | n/a | 36.2% |
| SmolLM-360M | 360M / 360M | 600B | 64× H100 | n/a | 34.2% |
| Qwen1.5-0.5B | 0.5B / 0.5B | n/a | n/a | n/a | 35.6% |

### A0.7B-8B (0.7B Active / 8B Total) vs Mid / Large Models

| Model | Active / Total | Tokens | Hardware | Training Time | Overall 12-Task (`avg_all`) |
|---|---:|---:|---|---:|---:|
| **A0.7B-8B** *(historical eval, `lm_head` bug)* | **0.7B / 8B** | **102.2B** | **1× B300** | **12.21 days** | **39.5%** |
| *A0.7B-8B (projected current speed and fix)* | *0.7B / 8B* | *102.2B* | *1× B300* | *~6.5 days* | *~43.6%* |
| SmolLM-1.7B | 1.7B / 1.7B | 1T | 64× H100 | ~6 days | 40.3% |
| Qwen2-0.5B | 0.5B / 0.5B | 12T | n/a | n/a | 38.9% |
| SmolLM2-1.7B | 1.7B / 1.7B | 11T | 256× H100 | ~22.8 days | 47.0% |
| JetMoE-8B | 2.2B / 8B | 1.25T | 96× H100 | ~14 days | 50.8% |
| Gemma 2 2B | 2.6B / 2.6B | 2T | 512× TPU v5e | n/a | 51.6% |
| Falcon-H1-0.5B-Base | 0.5B / 0.5B | 2.5T | n/a | n/a | 46.1% |

> **Notes:** `avg_all` = unweighted average across all 12 lm-evaluation-harness tasks (same harness for all models). Original 102.2B evals ran with `split_embed=False` (embedding inputs with `lm_head.weight` instead of trained `embed.weight`) + `left_pad`; re-evaluating **A80M-1B** (100% full, no retraining) lifted `avg_all` by `+10.4%` (`31.7% → 35.0%`). Projected rows reflect measured current `1× B300` speed (`main`) and apply the same `+10.4%` relative eval lift (`~43.6%`) to **A0.7B-8B**.

![Benchmarks vs HF Baselines](experiments/plots/benchmarks_vs_hf.png)

![1B vs 8B Validation Loss](experiments/plots/1b_vs_8b_val_loss.png)

## Training Speed & Multi-GPU Scaling (Lossless BF16 on B300)

- **Single-GPU (`1× B300`, 524k tok/step):** lossless BF16 throughput reaching **1.07M tok/s** (35.6% MFU, `~1.1 days` / 102.2B) on `A80M-1B` and **183.2k tok/s** (**41.1% MFU**, `~6.5 days` / 102.2B, `act_mem_budget=1.0`) on `A0.7B-8B` via FA4 fullgraph, Triton CSR MoE, zero-copy `bmm_nt`, chunked BF16 `lm_head` + fused Softcap+CE, save-`h` `ReLU²`, and PolarExpress V5.
- **Multi-GPU DDP (`sharded`):** backward-overlapped `NorMuon` `reduce_scatter`, streaming `all_gather`, load-balanced 3D MoE sharding, and sync-free step orchestration — reaching **354.4k tok/s** (**96.7%** scaling efficiency, 39.7% MFU) on DP2 and **678k tok/s** (**92.5%** scaling efficiency, 38.0% MFU, `~1.75 days` / 102.2B) on DP4.

![Training Efficiency and DDP Scaling](experiments/plots/training_efficiency.png)

See [`experiments/README.md`](experiments/README.md) for the full model lineage, all 24 training/evaluation plots, metrics, and lossless compressed raw logs (`1b-100b`, `8b-100b`, 43 notebook ablations, SFT, and HyPO).

## Architecture Overview

Two sparse macro-block models built on the same 11-layer block template (`model/gpt.py`):
- **`A80M-1B` (`d11, w768`):** 11 layers (`1` macro-block), `6 × 128` heads, **~80M active / 1.00B total** parameters.
- **`A0.7B-8B` (`d22, w1664`):** 22 layers (`2` macro-blocks), `13 × 128` heads, **~0.7B active / 8.00B total** parameters.

### Attention & Positional Encoding (`model/attention.py`, `model/rope.py`)
- **FlashAttention-4 (`cute`):** Blackwell FlashAttention-4 varlen kernel backend.
- **QK-Norm:** RMSNorm applied to query and key projections before rotary embeddings to stabilize attention logits.
- **Sparse Attention Gates:** per-head sigmoid gating from `x[..., :12]` enabling context-dependent no-op attention.
- **4:1 Local:Full Attention:** 4:1 local:full causal pattern (`--attn_pattern 4:1 --attn_local_window 1024`, layer 6 MLP/MoE-only) — combining 1024-token sliding windows on 80% of attention layers with full causal attention every 5th layer (`L4`, `L10`).
- **YaRN RoPE:** rotary positional embeddings (`model/rope.py`) with YaRN frequency scaling and length-aware attention scaling for long-context generalization.
- **Partial Key Offset:** shifts half of key head dimensions by 1 token on global attention layers (`L4`, `L10`) to strengthen local induction.

### Expert-Threshold (ET) MoE (`model/moe.py`)
- **Sparse MoE Layout:** first layer of each macro-block is dense (`first_layer_dense=True`); remaining layers use **32 routed experts + 1 always-on shared expert** (`G=2, E=16`).
- **`ReLU²` Activation:** used across the dense first-layer MLP, the shared expert, and all routed experts (`F.relu(z).square()`), keeping a 2-matrix (`W1`/`W2`) FFN with high natural activation sparsity and no third SwiGLU gate projection.
- **Expert-Threshold Routing (Expert-Choice):** trains with top-k routing while tracking per-expert EMA activation cutoffs, then switches near the end of pretraining to dynamic **threshold routing** — allocating **0, 1, or 2+ routed experts per token** with no auxiliary load-balancing loss.

### Residual Stream, Embeddings & Output Head (`model/gpt.py`, `model/layers.py`)
- **1-Token Smear Module (`smear_gate`):** gated blend of each input embedding with the preceding token for 1-step lookback.
- **Gated Value Embeddings (Zhou et al., 2024):** 3 shared token value-embedding tables injected via learned per-head gates (`ve_gate_bank`) on layers `{0, 1, 8, 9, 10}` of each macro-block.
- **Gated U-Net Skip & Backout Residual:** gated skip connection from layer 3 → layer 6 (`skip_gate`), learnable per-layer residual/x0 mixing scalars (`resid_lambdas`, `x0_lambdas`), and a final **backout** subtraction (`backout_lambda · x_L7`).
- **Delayed Untying, Zero-Init & Soft-Capped Head:** `embed` and `lm_head` stay tied for the first 2/3 of pretraining before untying (`split_embed=True`); output projections (`O`, `weight2`, gates) use **muP-like zero initialization**; logits use **soft-capping** (`23 · sigmoid((z + 5) / 7.5)`) with fused **Triton Softcap+CE** (supporting optional MTP) and optional **FP8 `lm_head`**.

### Optimization & Inference (`training/`, `model/kv_cache.py`)
- **`NorMuon` + Polar Express:** matrix weights trained with **Polar Express** orthogonalization and low-rank **variance reduction**; embeddings, `lm_head`, scalars, and gates use **`DistAdam`** (FP32 moments).
- **Cautious Weight Decay:** sign-aligned weight decay applied only where parameter and update directions agree (`grad * param >= 0`), coupled to the LR schedule.
- **Architecture-Aware KV Cache:** native inference cache (`model/kv_cache.py`) preserving smear, key-offset boundary state, and sliding/full windows behind an OpenAI-compatible FastAPI server (`inference/engine.py`).

### Training Infrastructure & Custom Kernels (`training/`, `model/`)
- **Full-Model `torch.compile(fullgraph=True)`:** FA4 (`cute`) wrapped as a pure-functional `@torch.library.custom_op` (`model/attention.py`), eliminating graph breaks across all layers.
- **Native 3D Expert Parameters (`[E, H, D]`):** contiguous 3D routed expert weights (`expert_weight1/2`) eliminating per-forward `torch.stack` copies.
- **Multi-GPU DDP (`replicated` & `sharded`):** supports both `replicated` (async double-buffered buckets) and `sharded` (backward-overlapped `NorMuon` `reduce_scatter`, streaming `all_gather`, load-balanced 3D sharding, sync-free step orchestration, and sharded even-step checkpointing) (`training/optimizers.py`, `training/distributed.py`).
- **Custom Triton Kernels:**
  - **Triton CSR MoE Gather/Scatter (`training/moe_kernels.py`):** zero-atomic deterministic gather and weighted scatter-add with fused `shared_expert` accumulation.
  - **Zero-Copy `bmm_nt` (`training/bmm_nt.py`):** computes routed expert weight gradients `dw = bmm(dout.T, x)` directly in contiguous `[E, H, D]` layout without extra transpose/copy passes.
  - **Chunked BF16 `lm_head` + Fused `Softcap+CE / MTP3` (`training/softcap_ce.py`):** Blackwell `exp2` + 2D-grid backward fused with 32k-token chunked `lm_head` and FP32 `dw` accumulation (`−16.3 GiB` peak HBM).
  - **Save-`h` Triton `ReLU²` (`training/relu2.py`):** retains only output `h = relu(z)²` for backward (`dz = dh · 2√h`), saving `~25 GiB` activation HBM on 8B and unlocking `act_mem_budget=1.0`.
  - **PolarExpress V5 (`training/kernels.py`):** compact lower-triangular symmetric Blackwell kernels (`_sym_xxt_v5`, `_sym_poly_v5`) with fused 2D `sqsum` and 64×64 tiled transpose+scale.
- **Detailed layer-by-layer table:** [`docs/architecture.md`](docs/architecture.md)

## Repository Layout

```text
├── model/          # GPT, attention, RoPE/YaRN, MoE-ET, and core layers
├── training/       # Optimizers (NorMuon/DistAdam), Triton kernels, FP8, schedulers, DP, checkpointing
├── pretrain/       # Pretrain trainer, diagnostics, DP1/DP4 launcher & GPU checks
├── sft/            # SFT dataset prep, packed dataloader, and SFT trainer (with pretrain replay)
├── alignment/      # HyPO preference dataloader, loss, and alignment trainer
├── inference/      # Checkpoint loader, OpenAI-compatible FastAPI server, and interactive CLI
├── evaluation/     # lm-evaluation-harness runner, instruct eval, and summary tables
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
