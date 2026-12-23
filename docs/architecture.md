# Architecture Specification (`alleged-re1n`)

`alleged-re1n` implements a sparse **Expert-Threshold (ET) Mixture-of-Experts** decoder-only Transformer organized around a reusable **11-layer macro-block** (`model/gpt.py`).

## 1. Model Profiles

| Profile | Model Tag | Layers (`macro_blocks × 11`) | `model_dim` | Heads (`head_dim`) | Experts (`G=2, E=16`) | `expert_dim` | Active / Total Params | Vocab | Seq Len |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **A80M-1B** | `d11_et32_...` | 11 (`1 × 11`) | 768 | 6 (`128`) | 32 routed + 1 shared | 1,536 | **~80M / 1.00B** | 50,257 (`r50k_base`) | 4,096 |
| **A0.7B-8B** | `d22_w1664_v2` | 22 (`2 × 11`) | 1,664 | 13 (`128`) | 32 routed + 1 shared | 3,328 | **~0.7B / 8.00B** | 50,257 (`r50k_base`) | 4,096 |

## 2. Macro-Block Layer Map (11-Layer Template)

Each macro-block repeats the following 11-layer layout (on `A0.7B-8B`, macro-block 0 is layers `0–10` and macro-block 1 is layers `11–21`):

| Local Layer | Attention | Window (`default`) | Window (`--attn_pattern 4:1`) | Partial Key Offset | MLP / MoE | `value_embed` | `attn_gate` | `ve_gate` | Special Role |
|---:|---|---|---|---|---|---|---|---|---|
| 0 | `CausalSelfAttention` | short | local (`1024`) | off | **Dense MLP** (`4d`) | `ve[1]` | `ag[0]` | `veg[0]` | `first_layer_dense=True` |
| 1 | `CausalSelfAttention` | short | local (`1024`) | off | ET-MoE (`32R+1S`) | `ve[2]` | `ag[1]` | `veg[1]` | — |
| 2 | `CausalSelfAttention` | short | local (`1024`) | off | ET-MoE (`32R+1S`) | — | `ag[2]` | — | — |
| 3 | `CausalSelfAttention` | **long** | local (`1024`) | **on** (`default`) | ET-MoE (`32R+1S`) | — | `ag[3]` | — | **skip source** (saved for L6) |
| 4 | `CausalSelfAttention` | short | **full (`-1`)** | **on** (`4:1`) | ET-MoE (`32R+1S`) | — | `ag[4]` | — | 5th attention layer |
| 5 | `CausalSelfAttention` | short | local (`1024`) | off | ET-MoE (`32R+1S`) | — | `ag[5]` | — | — |
| 6 | **None** | — | — | — | ET-MoE (`32R+1S`) | — | — | — | **U-Net skip target** (`+ skip_gate · x_L3`) |
| 7 | `CausalSelfAttention` | short | local (`1024`) | off | ET-MoE (`32R+1S`) | — | `ag[6]` | — | **backout source** (saved as `x_backout`) |
| 8 | `CausalSelfAttention` | short | local (`1024`) | off | ET-MoE (`32R+1S`) | `ve[0]` | `ag[7]` | `veg[2]` | — |
| 9 | `CausalSelfAttention` | short | local (`1024`) | off | ET-MoE (`32R+1S`) | `ve[1]` | `ag[8]` | `veg[3]` | — |
| 10 | `CausalSelfAttention` | **long** | **full (`-1`)** | **on** | ET-MoE (`32R+1S`) | `ve[2]` | `ag[9]` | `veg[4]` | Final layer of macro-block |

> **Residual mixing:** every layer updates the residual stream with learnable per-layer scalars (`resid_lambdas[i] * x + x0_lambdas[i] * x0_global`), and attention projections are pre-scaled by `sa_lambdas[i, 0]` (QKV) and `sa_lambdas[i, 1]` (O).

## 3. Attention & Positional Encoding (`model/attention.py`, `model/rope.py`)

- **Merged QKVO:** Q, K, V, and O weights are packed into a single `qkvo_w` parameter (`[4d, d]`).
- **QK-Norm:** RMSNorm applied to Q and K projections before rotary embeddings to prevent attention logit growth.
- **FlashAttention-4 (`cute`):** registered as a pure-functional `@torch.library.custom_op` so full-model `torch.compile(fullgraph=True)` traces through Blackwell FA4 without graph breaks. Non-FA4 platforms fall back to fused SDPA / exact causal sliding-window attention.
- **YaRN RoPE (`model/rope.py`):** rotary positional embeddings with YaRN frequency interpolation and length-aware attention scaling (`attn_scale`).
- **4:1 Local:Full Attention (`--attn_pattern 4:1`):**
  - Sets every 5th attention layer (`local=4` and `local=10`) to full causal attention (`bm_size = -1`) and the remaining 4 layers to `--attn_local_window` (default `1024` tokens), yielding `8×w1024 + 2×FULL` on `A80M-1B` and `16×w1024 + 4×FULL` on `A0.7B-8B`. MFU estimation, checkpoints, and `KVCache` handle it natively.
  - On 7k-step `A80M-1B` ablations (`70/25/4/1`), `4:1` improved `val_loss` by `−0.0070` (`2.6345 → 2.6275`) and outperformed the previous sliding-window schedule across all 4 benchmark aggregates (`all_base: 54.52% → 55.43%`, `avg_all: 29.99% → 30.16%`).
- **Sparse Attention Gate:** multiplies attention head outputs by `sigmoid(F.linear(x[..., :12], attn_gate_w))`, allowing any head to gate itself down toward a no-op based on the token state.
- **Partial Key Offset:** on global layers (`L4, L10` in `4:1`), slices `head_dim/4 : head_dim/2` and `3*head_dim/4 : head_dim` of keys are shifted right by 1 position within each document (`pos != 0`), strengthening induction and local copy behavior.
- **Paired-Head Attention (off in 1B/8B runs):** interleaves head pairs into `2T` sequences (`--paired_heads`).

## 4. Expert-Threshold (ET) Mixture-of-Experts (`model/moe.py`)

- **Layer Structure:** `first_layer_dense=True` keeps layer 0 of each macro-block a dense `4d` MLP; all remaining layers have **32 routed experts + 1 always-on shared expert** (`granularity=2`, `expansion=16`).
- **`ReLU²` Activation:** all feed-forward blocks — the dense layer-0 MLP (`model/layers.py`), the shared expert, and all 32 routed experts (`model/moe.py`) — use squared ReLU (`F.relu(z).square()`). Unlike gated SwiGLU MLPs, this keeps a 2-matrix (`W1`, `W2`) up/down design with lower parameter/FLOP overhead and strong natural activation sparsity.
- **Expert-Threshold Routing (Expert-Choice without Aux Loss):**
  - Router produces sigmoid-activated scores (`router_logits = W_r x`).
  - During the top-k warmup phase, each expert selects its top-`k` tokens (Expert-Choice) while updating a synchronized per-expert EMA cutoff buffer (`cutoff_ema`).
  - Near the end of pretraining (`--et_threshold_warmup_steps`), routing switches to **threshold mode**: each token dynamically activates all routed experts whose score exceeds that expert's learned cutoff (`0`, `1`, or `2+` routed experts per token, plus the shared expert). No auxiliary load-balancing loss is needed.

## 5. Residual Stream, Embeddings & Output Head (`model/gpt.py`, `model/layers.py`)

- **1-Token Smear Module (`smear_gate`):** immediately after token embedding, blends each token with the previous token within the same document via `x[t] += smear_lambda * sigmoid(W_smear x[t, :12]) * x[t-1]`.
- **Gated Value Embeddings (Zhou et al., 2024):** three shared token embedding tables (`value_embeds[0..2]`) are added to attention `V` on layers `{0, 1, 8, 9, 10}` of each macro-block through per-head gates `2 * sigmoid(W_ve x[..., :12])`.
- **Gated U-Net Skip & Backout Residual:** layer 6 receives a gated skip connection from layer 3 (`skip_lambda * sigmoid(W_skip x[..., :12]) * x_L3`); after the final block, a learnable fraction of layer 7's hidden state (`backout_lambda * x_L7`) is subtracted before the final RMSNorm and `lm_head`.
- **Delayed Embedding Untying (`split_embed`):** `embed.weight` and `lm_head.weight` remain tied for the first `2/3` of pretraining (`split_embed=False`), then copy and untie (`split_embed=True`) for the final third, SFT, and alignment. Checkpoints record `split_embed` and `inference/loader.py` resolves it automatically for both legacy and new checkpoints.
- **muP-Like Zero Initialization:** output projections (`qkvo_w[3d:]`, `weight2`, `value_embeds`, `attn_gate_bank`, `ve_gate_bank`, `x0_lambdas`) are initialized to zero for clean residual signal propagation at step 0.
- **Soft-Capped Logits & Fused Loss (`training/softcap_ce.py`):** logits are soft-capped via `23 * sigmoid((z + 5) / 7.5)` inside a fused Blackwell Triton `Softcap+CE` kernel (supporting `n_predict ∈ {1, 2, 3}` for optional Multi-Token Prediction). `lm_head` uses `CastedLinear` with optional FP8 GEMM (`DISABLE_FP8=1` for pure BF16).

## 6. Optimization & Inference

- **`NorMuon` (`training/optimizers.py`, `training/kernels.py`):**
  - Optimizes 2D/3D matrix weights (attention `qkvo_w`, dense MLP, routed/shared MoE weights, router gate).
  - Performs **Polar Express** orthogonalization and Adafactor-style low-rank **variance reduction**.
  - Maintains BF16 weights + `uint16` mantissa error compensation.
- **Cautious Weight Decay:** sign-aligned decay applied only where gradient and weight signs agree (`grad * p >= 0`), coupled to the LR schedule.
- **`DistAdam`:** optimizes embeddings, `lm_head`, value embeddings, scalars, and small gates with `float32` first/second moments (`step` executes every 2 steps with gradient carry across even steps).
- **KV Cache & Serving (`model/kv_cache.py`, `inference/engine.py`):**
  - Static pre-allocated `KVCache` tracking per-layer `k`/`v`, `prev_embed` (smear continuity), and `prev_k_raw` (key-offset boundary continuity) across prefill and autoregressive decode for both sliding-window and full-attention layers.

## 7. Training Infrastructure & Custom Kernels (`training/`, `model/`)

- **Full-Model `torch.compile(fullgraph=True)`:** FA4 (`cute`) wrapped as a pure-functional `@torch.library.custom_op` (`model/attention.py`), eliminating graph breaks across all layers.
- **Native 3D Expert Parameters (`[E, H, D]`):** contiguous 3D routed expert weights (`expert_weight1`, `expert_weight2`) eliminating per-forward `torch.stack` copies while retaining backwards-compatible loading of legacy per-expert checkpoints.
- **Multi-GPU DDP (`training/optimizers.py`, `training/distributed.py`, `training/checkpointing.py`):**
  - **`sharded` layout (recommended on multi-GPU):** load-balanced `max_chunk = world_size` for 3D MoE groups, backward-overlapped `NorMuon` `reduce_scatter` via `post_accumulate_grad_hook`, streaming single-in-flight `all_gather` (cuts peak HBM by 24–28 GiB), sync-free step orchestration, and rank-local `pending_{step:06d}_rank{rank}.pt` sidecars for exact even-step resume. Achieves **96.7%** scaling efficiency (`354.4k tok/s`) on DP2 and **92.5%** (`678k tok/s`) on DP4 for `A0.7B-8B`.
  - **`replicated` layout:** full optimizer replica per GPU with async double-buffered 256 MiB gradient reduction buckets (`reduce_gradients`) and exact single-GPU equivalence.
- **Custom Triton Kernels:**
  - **Triton CSR MoE Gather/Scatter (`training/moe_kernels.py`):** zero-atomic deterministic gather and weighted scatter-add with fused `shared_expert` accumulation.
  - **Zero-Copy `bmm_nt` (`training/bmm_nt.py`):** computes routed expert weight gradients `dw = bmm(dout.T, x)` directly in contiguous `[E, H, D]` layout without extra transpose/copy passes.
  - **Chunked BF16 `lm_head` + Fused `Softcap+CE / MTP3` (`training/softcap_ce.py`):** Blackwell `exp2` + 2D-grid backward fused with 32k-token chunked `lm_head` and FP32 `dw` accumulation (`−16.3 GiB` peak HBM).
  - **Save-`h` Triton `ReLU²` (`training/relu2.py`):** retains only output `h = relu(z)²` for backward (`dz = dh · 2√h`), saving `~25 GiB` activation HBM on 8B and unlocking `act_mem_budget=1.0`.
  - **PolarExpress V5 (`training/kernels.py`):** compact lower-triangular symmetric Blackwell kernels (`_sym_xxt_v5_kernel`, `_sym_poly_v5_kernel`) with fused 2D `sqsum` and 64×64 tiled transpose+scale.
