"""
SFT trainer for the ET MoE model, adapted from train_gpt_moe_et.py.

Initializes from a pretraining checkpoint (strict load), replays YaRN to the final
rotary state, forces threshold MoE routing and split embeddings, then fine-tunes on
chat corpora (smol_smoltalk + smoltalk_openhermes_100k) with:

  - varlen batches of ~TOKENS_PER_STEP tokens, loss only on assistant tokens
    (targets = -100 on prompt/pad), CE_sum / n_supervised as the train loss
  - the pretraining optimizers (DistAdam + NorMuon), adam stepped on odd steps
  - cosine lr schedule (peak multiplier LR_PEAK, warmup WARMUP_FRAC of total steps)
  - fixed train windows ws=(6,13), validation windows ws=(6,20)
  - validation every VAL_EVERY steps on a stratified per-category subset
  - a checkpoint saved at the end of every epoch

NOTE: the FP8 lm_head backward was identified as the source of NaN
gradients on full SFT batches. Run with DISABLE_FP8=1 (lm_head -> bf16 F.linear)
unless you have verified the fp8 path is clean for your data. That env var is read
by gpt_moe_et.py at model build time and is independent of this script.

Environment:
  SRC_TAG, OUT_TAG, CHECKPOINT_STEP, TOKENS_PER_STEP, EPOCHS, VAL_EVERY,
  VAL_TOKENS, LR_PEAK, WARMUP_FRAC, GRAD_CLIP, SAVE_EVERY, PRINT_LOGS,
  MAX_STEPS (smoke test), SEED, RUN_ID

SFT:
TRAIN_CORPUS_MIX_WEIGHTS="dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4" VAL_CORPUS_MIX_WEIGHTS="dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4" MAX_STEPS=0 TOKENS_PER_STEP=131072 OUT_TAG=d11-et32-instruct-pr CUDA_VISIBLE_DEVICES=7 DISABLE_FP8=1 torchrun --nproc_per_node=1 train_sft_et.py
PO:
PO_MODE=1 PO_BETA=0.1 PO_BASE_TAG=d11-et32-instruct-pr LR_PEAK=0.00013 EPOCHS=1 TOKENS_PER_STEP=131072 OUT_TAG=d11-et32-instruct-pr-po-b0.1 PRETRAIN_REPLAY=0 DISABLE_FP8=1 CUDA_VISIBLE_DEVICES=6 .venv/bin/torchrun --nproc_per_node=1 train_sft_et.py
"""
import os
import sys

import copy
import glob
import math
import threading
import time
from dataclasses import dataclass
from collections import defaultdict, deque
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
import gc
import argparse

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import torch

torch.empty(
    1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
).backward()  # prevents a bug on some systems
import torch._dynamo as dynamo
import torch.distributed as dist
import torch.nn.functional as F

# torch._inductor.config.coordinate_descent_tuning = True # we have banned this flag for new records because it causes compilation to take 30min
import triton
import triton.language as tl
from kernels import get_kernel
from torch import Tensor, nn

from training.runtime import get_base_dir, replay_yarn_to_final
from training.checkpointing import save_checkpoint, load_checkpoint
from data.dataloader import tokenizing_distributed_data_loader
from sft_dataloader import SFTDataset, ValSubset
from po_dataloader import PODataset, POValSubset
from training.schedulers import get_ws, get_final_ws, get_lrm, get_muon_momentum, ForwardScheduleConfig

dynamo.config.recompile_limit = 64
compile_dynamic = False

# -----------------------------------------------------------------------------
def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value from {value!r}")


def selected_flash_backend_is_fa4() -> bool:
    backend = os.environ.get("FLASH_ATTN_BACKEND", "auto").strip().lower()
    if backend in {"fa4", "flash4", "flash-attn-4"}:
        return True
    if backend == "auto" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 10:
            return True
    return False


def should_compile_model_fullgraph() -> bool:
    env_value = os.environ.get("TORCH_COMPILE_FULLGRAPH")
    if env_value is not None:
        return str2bool(env_value)

    if selected_flash_backend_is_fa4():
        return False
    return True


def get_compile_scope() -> str:
    env_value = os.environ.get("TORCH_COMPILE_SCOPE")
    if env_value is None:
        # SFT batches are varlen/dynamic: whole-model compile would recompile per
        # shape, so default to no model compile (helpers stay compiled).
        return "off"

    scope = env_value.strip().lower().replace("-", "_")
    aliases = {
        "1": "model",
        "true": "model",
        "yes": "model",
        "full": "model",
        "top": "model",
        "all": "model",
        "none": "off",
        "0": "off",
        "false": "off",
        "no": "off",
        "moe": "non_attn",
        "moe_only": "non_attn",
        "non_attention": "non_attn",
    }
    scope = aliases.get(scope, scope)
    if scope not in {"model", "non_attn", "off"}:
        raise ValueError(
            "TORCH_COMPILE_SCOPE must be one of model/non_attn/off, "
            f"got {env_value!r}"
        )
    return scope


def compile_non_attention_modules(model: nn.Module) -> int:
    compiled = 0
    for block in getattr(model, "blocks", []):
        moe = getattr(block, "moe", None)
        if moe is not None:
            moe.forward = torch.compile(moe.forward, dynamic=compile_dynamic, fullgraph=True)
            compiled += 1

        mlp = getattr(block, "mlp", None)
        if mlp is not None:
            mlp.forward = torch.compile(mlp.forward, dynamic=compile_dynamic, fullgraph=True)
            compiled += 1
    return compiled


# -----------------------------------------------------------------------------
# Environment-driven config (model architecture comes from the pretraining checkpoint)

def env_int(name, default):
    return int(os.environ.get(name, default))

def env_float(name, default):
    return float(os.environ.get(name, default))

def env_str(name, default):
    return os.environ.get(name, default)

# Preference Optimization (PO / HyPO) mode.
# When PO_MODE=1 the trainer loads an instruct checkpoint as both the initial
# policy and the frozen reference model, and optimizes the HyPO objective on
# chosen/rejected preference pairs.
PO_MODE = str2bool(os.environ.get("PO_MODE", "0"))
PO_BETA = env_float("PO_BETA", 0.5)
PO_BASE_TAG = env_str("PO_BASE_TAG", "d11-et32-instruct-0.04-npr")
PO_BASE_STEP = env_int("PO_BASE_STEP", 0)  # 0 = auto-detect latest model_*.pt
PO_DATASET_DIR = env_str("PO_DATASET_DIR", "base_data/po/ultramix_dpo_annotated")
PO_PRETRAIN_VAL_MIX = env_str(
    "PO_PRETRAIN_VAL_MIX",
    "dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4",
)

SRC_TAG = env_str("SRC_TAG", "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100")
OUT_TAG = env_str("OUT_TAG", "d11-et32-instruct-po" if PO_MODE else "sft_smoltalk")
CHECKPOINT_STEP = env_int("CHECKPOINT_STEP", 195000)
TOKENS_PER_STEP = env_int("TOKENS_PER_STEP", 131072)
EPOCHS = env_int("EPOCHS", 2)
VAL_EVERY = env_int("VAL_EVERY", 100)
VAL_TOKENS = env_int("VAL_TOKENS", 2097152)
# In PO mode we also track SFT-domain and pretrain-domain val losses on subsamples
# to monitor forgetting. Sizes default to half of VAL_TOKENS.
PO_SFT_VAL_TOKENS = env_int("PO_SFT_VAL_TOKENS", VAL_TOKENS // 2)
PO_PRETRAIN_VAL_TOKENS = env_int("PO_PRETRAIN_VAL_TOKENS", VAL_TOKENS // 2)
LR_PEAK = env_float("LR_PEAK", 0.004 if PO_MODE else 0.04)
WARMUP_FRAC = env_float("WARMUP_FRAC", 0.03)
GRAD_CLIP = env_float("GRAD_CLIP", 0.0)
SAVE_EVERY = env_int("SAVE_EVERY", 0)
PRINT_LOGS = env_str("PRINT_LOGS", "full")
MAX_STEPS = env_int("MAX_STEPS", 0)  # >0: stop after this many steps (smoke testing)
SEED = env_int("SEED", 1337)
ADAM_LR = 0.0045

# Optional pretrain-data replay during SFT to mitigate catastrophic forgetting.
# Set PRETRAIN_REPLAY=1 to enable. Pretrain batches are inserted every N SFT steps
# so that roughly PRETRAIN_REPLAY_TOKENS pretrain tokens are consumed by the end.
PRETRAIN_REPLAY = str2bool(os.environ.get("PRETRAIN_REPLAY", "0" if PO_MODE else "1"))
PRETRAIN_REPLAY_TOKENS = env_int("PRETRAIN_REPLAY_TOKENS", 10_000_000)
PRETRAIN_REPLAY_BATCH_TOKENS = env_int("PRETRAIN_REPLAY_BATCH_TOKENS", 32_768)

# SFT attention windows: fixed (6,13) for training, (6,20) for validation
WS_SHORT_TRAIN, WS_LONG_TRAIN = 6, 13
WS_SHORT_VAL, WS_LONG_VAL = 6, 20

main_args = SimpleNamespace(
    gate_optimizer="muon",   # overridden from checkpoint cfg before TrainingManager init
    adam_lr=ADAM_LR,
    untie_step=-1,           # embeddings stay split (already split in the source checkpoint)
    resume_from_step=-1,     # SFT always starts fresh optimizer state
    print_logs=PRINT_LOGS,
    grad_clip=GRAD_CLIP,
    save_every=SAVE_EVERY,
    disable_et_diag_metrics=False,
)

# In PO mode the policy starts from an instruct checkpoint. Override SRC_TAG and
# (optionally) auto-detect the latest step in PO_BASE_TAG.
if PO_MODE:
    SRC_TAG = PO_BASE_TAG
    if PO_BASE_STEP <= 0:
        base_ckpt_dir = get_base_dir() / "base_checkpoints" / PO_BASE_TAG
        ckpt_steps = [
            int(p.stem.split("_")[1])
            for p in base_ckpt_dir.glob("model_*.pt")
            if p.stem.startswith("model_")
        ]
        if not ckpt_steps:
            raise ValueError(f"PO_MODE: no model_*.pt found in {base_ckpt_dir}")
        CHECKPOINT_STEP = max(ckpt_steps)
    else:
        CHECKPOINT_STEP = PO_BASE_STEP


from model.gpt import GPT

# -----------------------------------------------------------------------------
# Custom operators: FP8 matmul by @YouJiacheng

@torch.library.custom_op("nanogpt::mm", mutates_args=())
def mm_op(x: Tensor, w: Tensor, x_s: float, w_s: float, grad_s: float) -> tuple[Tensor, Tensor, Tensor]:
    @torch.compile
    def impl(x: Tensor, w: Tensor):
        assert x.is_contiguous() and w.is_contiguous()
        x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
        w_f8 = w.div(w_s).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_f8,
            w_f8.T,
            out_dtype=torch.bfloat16,
            scale_a=x.new_tensor(x_s, dtype=torch.float32),
            scale_b=x.new_tensor(w_s, dtype=torch.float32),
            use_fast_accum=True,
        )
        return out, x_f8, w_f8

    return impl(x, w)

@mm_op.register_fake
def _(x: Tensor, w: Tensor, *_):
    assert x.ndim == w.ndim == 2
    assert x.shape[1] == w.shape[1]
    assert x.device == w.device
    assert x.is_contiguous() and w.is_contiguous()
    return x @ w.T, x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)

@torch.library.custom_op("nanogpt::mm_backward", mutates_args=())
def mm_backward_op(g: Tensor, x_f8: Tensor, w_f8: Tensor, x_s: float, w_s: float, grad_s: float) -> tuple[Tensor, Tensor]:
    @torch.compile
    def impl(grad: Tensor, x_f8: Tensor, w_f8: Tensor):
        assert grad.is_contiguous()
        x_inv_s = grad.new_tensor(x_s, dtype=torch.float32)
        w_inv_s = grad.new_tensor(w_s, dtype=torch.float32)
        grad_inv_s = grad.new_tensor(grad_s, dtype=torch.float32)
        grad_f8 = grad.div(grad_s).to(torch.float8_e5m2)
        grad_x = torch._scaled_mm(
            grad_f8,
            w_f8.T.contiguous().T,
            out_dtype=torch.bfloat16,
            scale_a=grad_inv_s,
            scale_b=w_inv_s,
            use_fast_accum=False,
        )
        # faster than grad_f8_t @ x_f8, for (d_out, d_in) == (50304, 768)
        grad_w = torch._scaled_mm(
            x_f8.T.contiguous(),
            grad_f8.T.contiguous().T,
            out_dtype=torch.float32,
            scale_a=x_inv_s,
            scale_b=grad_inv_s,
            use_fast_accum=False,
        ).T
        return grad_x, grad_w

    return impl(g, x_f8, w_f8)

@mm_backward_op.register_fake
def _(g: Tensor, x_f8: Tensor, w_f8: Tensor, *_):
    return x_f8.to(torch.bfloat16), w_f8.T.contiguous().T.to(torch.float32)

def backward(ctx, grad_out: Tensor, *_):
    x_f8, w_f8 = ctx.saved_tensors
    x_s, w_s, grad_s = ctx.scales
    grad_x, grad_w = torch.ops.nanogpt.mm_backward(
        grad_out, x_f8, w_f8, x_s, w_s, grad_s
    )
    return grad_x, grad_w, None, None, None

def setup_context(ctx: torch.autograd.function.FunctionCtx, inputs, output):
    *_, x_s, w_s, grad_s = inputs
    _, x_f8, w_f8 = output
    ctx.save_for_backward(x_f8, w_f8)
    ctx.scales = x_s, w_s, grad_s
    ctx.set_materialize_grads(False)

mm_op.register_autograd(backward, setup_context=setup_context)

# -----------------------------------------------------------------------------
# Triton kernel for symmetric matrix multiplication by @byronxu99

def _get_autotune_configs():
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": 8,
                "LOWER_UPPER": 1,
            },
            num_stages=stages,
            num_warps=warps,
        )
        for bm in [64, 128]
        for bn in [64, 128, 256]
        for bk in [64, 128]
        for stages, warps in [(3, 4), (3, 8), (4, 4)]
        if bm // bn <= 2 and bn // bm <= 2
    ]

@triton.jit
def _pid_to_block(
    pid,
    M,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # Split output matrix into blocks of size (BLOCK_SIZE_M, BLOCK_SIZE_N)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(M, BLOCK_SIZE_N)

    # Map PID to a single matrix in batch
    batch_idx = pid // (num_pid_m * num_pid_n)
    pid = pid % (num_pid_m * num_pid_n)

    # Map PID to 2D grid of blocks
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)

    m_idx = pid_m * BLOCK_SIZE_M
    n_idx = pid_n * BLOCK_SIZE_N
    return batch_idx, m_idx, n_idx

@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M", "K", "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
)
@triton.jit
def XXT_kernel(
    A_ptr, C_ptr,
    M, K,
    a_stride_b, a_stride_r, a_stride_c,
    c_stride_b, c_stride_r, c_stride_c,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    LOWER_UPPER: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    batch_idx, m_idx, n_idx = _pid_to_block(
        pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
    )

    # Skip blocks that don't need to be computed
    skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
    skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
    if skip_block_below_diag or skip_block_above_diag:
        return

    # Index into one matrix of batch
    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    # Create pointer arrays for A and A.T
    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Accumulate over blocks of K
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, at, accumulator)
        a_ptrs += BLOCK_SIZE_K * a_stride_c
        at_ptrs += BLOCK_SIZE_K * a_stride_c

    out_dtype = C_ptr.dtype.element_ty
    output = accumulator.to(out_dtype)

    # Store block of C
    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, output, mask=c_mask)

    # Store block of C mirrored across the diagonal
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
    tl.store(c_ptrs_t, output.T, mask=c_mask_t)

def XXT(A: torch.Tensor, out: torch.Tensor):
    """
    Launch Triton kernel to compute C = A @ A.T
    """
    assert A.ndim == 2 or A.ndim == 3
    M, K = A.shape[-2:]
    assert out.size(-2) == M, "Output matrix has incorrect shape"
    assert out.size(-1) == M, "Output matrix has incorrect shape"

    batch_size = A.size(0) if A.ndim == 3 else 1
    input_batch_stride = A.stride(0) if A.ndim == 3 else 0
    output_batch_stride = out.stride(0) if out.ndim == 3 else 0

    grid = lambda meta: (
        batch_size * triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
    )
    XXT_kernel[grid](
        A_ptr=A,
        C_ptr=out,
        M=M,
        K=K,
        a_stride_b=input_batch_stride,
        a_stride_r=A.stride(-2),
        a_stride_c=A.stride(-1),
        c_stride_b=output_batch_stride,
        c_stride_r=out.stride(-2),
        c_stride_c=out.stride(-1),
    )
    return out

@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M", "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
)
@triton.jit
def ba_plus_cAA_kernel(
    A_ptr, C_ptr,
    M,
    a_stride_b, a_stride_r, a_stride_c,
    c_stride_b, c_stride_r, c_stride_c,
    alpha, beta,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    LOWER_UPPER: tl.constexpr,
):
    # This is mostly duplicated from XXT_kernel, but also loads and adds a block of A
    # Performance is slightly slower than XXT_kernel, so we use two separate kernels
    pid = tl.program_id(axis=0)
    batch_idx, m_idx, n_idx = _pid_to_block(
        pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
    )

    # Skip blocks that don't need to be computed
    skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
    skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
    if skip_block_below_diag or skip_block_above_diag:
        return

    # Index into one matrix of batch
    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    # Create pointer arrays for A and A.T
    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Accumulate over blocks of K
    for k in tl.range(0, tl.cdiv(M, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < M - k * BLOCK_SIZE_K, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[:, None] < M - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, at, accumulator)
        a_ptrs += BLOCK_SIZE_K * a_stride_c
        at_ptrs += BLOCK_SIZE_K * a_stride_c

    # Load block of A to add (corresponds to the current block of C)
    offs_am = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_an = n_idx + tl.arange(0, BLOCK_SIZE_N)
    a_add_ptrs = A_ptr + (offs_am[:, None] * a_stride_r + offs_an[None, :] * a_stride_c)
    a_add_mask = (offs_am[:, None] < M) & (offs_an[None, :] < M)
    a_add = tl.load(a_add_ptrs, mask=a_add_mask, other=0.0).to(tl.float32)

    # Apply alpha and beta
    accumulator *= alpha
    accumulator += a_add * beta

    out_dtype = C_ptr.dtype.element_ty
    output = accumulator.to(out_dtype)

    # Store block of C
    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, output, mask=c_mask)

    # Store block of C mirrored across the diagonal
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
    tl.store(c_ptrs_t, output.T, mask=c_mask_t)

def ba_plus_cAA(A: torch.Tensor, alpha: float, beta: float, out: torch.Tensor):
    """
    Launch Triton kernel to compute C = alpha * A @ A.T + beta * A
    """
    assert A.ndim == 2 or A.ndim == 3
    M, K = A.shape[-2:]
    assert M == K, "Input matrix must be square"
    assert out.size(-2) == M
    assert out.size(-1) == M

    batch_size = A.size(0) if A.ndim == 3 else 1
    input_batch_stride = A.stride(0) if A.ndim == 3 else 0
    output_batch_stride = out.stride(0) if out.ndim == 3 else 0

    grid = lambda meta: (
        batch_size * triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
    )
    ba_plus_cAA_kernel[grid](
        A_ptr=A,
        C_ptr=out,
        M=M,
        a_stride_b=input_batch_stride,
        a_stride_r=A.stride(-2),
        a_stride_c=A.stride(-1),
        c_stride_b=output_batch_stride,
        c_stride_r=out.stride(-2),
        c_stride_c=out.stride(-1),
        alpha=alpha,
        beta=beta,
    )
    return out

# Computed for num_iters=5, safety_factor=2e-2, cushion=2
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)
]

@torch.compile(dynamic=compile_dynamic, fullgraph=True) # Must use dynamic=False or else it's much slower
def polar_express(G: torch.Tensor, split_baddbmm: bool = False):
    """
    Polar Express Sign Method: https://arxiv.org/pdf/2505.16932
    by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.
    """
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * (1 + 2e-2) + 1e-6)

    # Allocate buffers
    X = X.contiguous()
    A = torch.empty((*X.shape[:-1], X.size(-2)), device=X.device, dtype=X.dtype)
    B = torch.empty_like(A)
    C = torch.empty_like(X)

    # Select batched vs unbatched
    if split_baddbmm:
        BX_matmul = torch.bmm if X.ndim > 2 else torch.mm
    else:
        aX_plus_BX = torch.baddbmm if X.ndim > 2 else torch.addmm

    # Perform the iterations
    for a, b, c in polar_express_coeffs:
        XXT(X, out=A)  # A = X @ X.mT
        ba_plus_cAA(A, alpha=c, beta=b, out=B)  # B = b * A + c * A @ A

        # Referencing X twice causes pytorch to make a defensive copy,
        # resulting in a cudaMemcpyAsync in baddbmm.
        # For large matrices (i.e., the mlp weights), it's faster to split
        # the operation into two kernels to avoid this.
        if split_baddbmm:
            BX_matmul(B, X, out=C)  # C = B @ X
            C.add_(X, alpha=a)      # C = C + a*X  (in-place, X only read)
        else:
            aX_plus_BX(X, B, X, beta=a, out=C)  # C = a * X + B @ X

        X, C = C, X  # Swap references to avoid unnecessary copies

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


# -----------------------------------------------------------------------------
# Compiled helpers for NorMuon by @chrisjmccormick

@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def cautious_wd_and_update_inplace(p, mantissa, grad, wd_tensor, lr_tensor):
    """
    Cautious weight decay + parameter update. wd_tensor and lr_tensor are 0-D CPU tensors.
    Mantissa is tracked to enable higher precision updates on bfloat16 parameters.
    bfloat16 format: 1 sign bit + 8 exponent bits + 7 mantissa bits = 16 bits total
    float32 format: 1 sign bit + 8 exponent bits + 23 mantissa bits = 32 bits total
    """
    assert p.dtype == mantissa.dtype == torch.uint16
    grad = grad.float()
    wd_factor = wd_tensor.to(torch.float32)
    lr_factor = lr_tensor.to(torch.float32)
    p_precise_raw = (p.to(torch.uint32) << 16) | mantissa.to(torch.uint32)
    p_precise = p_precise_raw.view(torch.float32)
    mask = (grad * p_precise) >= 0
    p_precise.copy_(p_precise - (p_precise * mask * wd_factor * lr_factor) - (grad * lr_factor))
    p.copy_((p_precise_raw >> 16).to(torch.uint16))
    mantissa.copy_(p_precise_raw.to(torch.uint16))

@torch.compile(dynamic=compile_dynamic, fullgraph=True)
def apply_normuon_variance_reduction(v_chunk, second_momentum_buffer, beta2, red_dim):
    """NorMuon variance reduction. Algebraically fuses the normalization steps to minimize memory ops."""
    v_mean = v_chunk.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = v_chunk.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True).mul_(red_dim_size)
    v_norm = v_norm_sq.sqrt_()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt_()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt_()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min_(1e-10))
    return v_chunk.mul_(final_scale.type_as(v_chunk))


# -----------------------------------------------------------------------------
# NorMuon optimizer

class NorMuon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz

    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Warning: This optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).

    Differences from standard Muon:
    - Newton-Shulz is replaced with Polar Express for the orthogonalization step
    - NorMuon adds a low-rank variance estimator similar to Adafactor. https://arxiv.org/pdf/2510.05491
    - small 1D parameters handled here instead of in Adam
    - Cautious weight decay, a gated version of decoupled weight decay
    - Custom distributed sizing:
    The model stores all attn and mlp weights in the same shape, and then updates the view as
    needed on the forward pass. This enables attn and mlp weights to be contained within the same
    dist.reduce_scatter_tensor() call. The model architecture has been customized to enable
    (n_attn_layers+n_mlp_layers*2)%8==0 for batching across 8 GPUs with zero padding on mlp and attn.
    The scheduling is:
        1. reduce scatter attn/mlp round 1 (10 attn params 6 mlp params)
        2. reduce scatter attn/mlp round 2 (16 mlp params)
        3. wait on step 1, then compute update of 1 and schedule all gather
        4. wait on step 2, then compute update of 2 and schedule all gather
            GPUs receive [2 ATTN, 2 ATTN, 2 ATTN, 2 ATTN, 2 ATTN, 2 MLP, 2 MLP, 2 MLP]
            GPUs that receive params of type attn reshape before computing update
        5. wait for each all gather to complete and update params
    """
    def __init__(self, params, lr=0.02, weight_decay=0.01, momentum=0.95, beta2=0.95, custom_sizing=True):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, beta2=beta2)
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        # custom sizing requires 8 GPUs
        if custom_sizing and dist.get_world_size()==8:
            param_groups = self.generate_custom_param_groups(params)
        else:
            param_groups = self.generate_standard_param_groups(params)
        super().__init__(param_groups, defaults)

    def reset(self):
        # expose a reset for clearing buffers
        for group in self.param_groups:
            if "momentum_buffer" in group:
                group["momentum_buffer"].zero_()
                group["mantissa"].zero_()
                group["second_momentum_buffer"].zero_()

    def generate_standard_param_groups(self, params):
        """
        Use this method if running on less than 8 GPU or experimenting with additional attn or mlp modules.
        Creates one param group per module.
        """
        groups = defaultdict(list)
        for param in params:
            key = (param.label, tuple(param.shape))
            groups[key].append(param)

        param_groups = []
        for (_module_name, _shape), group_params in groups.items():
            chunk_size = (len(group_params) + self.world_size - 1) // self.world_size
            param_groups.append(dict(params=group_params, chunk_size=chunk_size))

        return param_groups

    def generate_custom_param_groups(self, params):
        """
        Implementation requires that a single GPU does not receive both attn
        and mlp params when a param group is split across GPUs.
        """
        params_list = list(params)
        module_group_order = ['attn', 'mlp']
        group_sizes = [16, 16]  # 10 attn + 6 mlp, then 16 mlp
        params_list.sort(key=lambda x: module_group_order.index(x.label))

        idx = 0
        assert len(params_list) == sum(group_sizes)
        param_groups = []
        for size in group_sizes:
            chunk_size = (size + self.world_size - 1) // self.world_size
            group_params = params_list[idx: idx + size]
            param_groups.append(dict(params=group_params, chunk_size=chunk_size))
            idx += size

        return param_groups

    def step(self):
        self.step_p1()
        self.step_p2()
        self.step_p3()
        
    @torch.no_grad()
    def step_p1(self):
        """
        Part 1: Launch distributed reduce_scatter operations for parameter groups.
        """
        rank = dist.get_rank()
        self.group_infos = []
        for group in self.param_groups:
            params: list[Tensor] = group["params"]
            if not params:
                continue

            chunk_size = group["chunk_size"]
            padded_num_params = chunk_size * self.world_size

            stacked_grads = torch.empty(
                (padded_num_params, *params[0].shape),
                dtype=params[0].dtype,
                device=params[0].device
            )
            for i, p in enumerate(params):
                stacked_grads[i].copy_(p.grad, non_blocking=True)
            if len(params) < padded_num_params:
                stacked_grads[len(params):].zero_()

            grad_chunk = torch.empty_like(stacked_grads[:chunk_size])

            reduce_future = dist.reduce_scatter_tensor(
                grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True
            ).get_future()

            self.group_infos.append(dict(grad_chunk=grad_chunk, reduce_future=reduce_future))
    
    @torch.no_grad()
    def step_p2(self):
        """
        Part 2: Compute gradient updates and launch all_gather operations
        Wait for all gather to complete for all parameter groups except final one
        """
        # Efficient distributed step by @YouJiacheng, @KonstantinWilleke, @alexrgilbert,
        # @adricarda, @tuttyfrutyee, @vdlad, @ryanyang0, @vagrawal, @varunneal, @chrisjmccormick
        rank = dist.get_rank()
        group_infos = self.group_infos
        
        self.all_gather_infos = []
        # Second pass: wait for gradients, compute updates for the local shard of parameters,
        # and launch all async all_gather operations.
        for group, info in zip(self.param_groups, group_infos):
            info["reduce_future"].wait()

            params = group["params"]
            grad_chunk = info["grad_chunk"].float()
            chunk_size = group["chunk_size"]
            padded_num_params = chunk_size * self.world_size

            start_idx = rank * chunk_size
            module_idx = start_idx if start_idx < len(params) else 0

            num_params = min(chunk_size, max(0, len(params) - start_idx))  # num params for this rank

            if "momentum_buffer" not in group:
                group["momentum_buffer"]  = torch.zeros_like(grad_chunk[:num_params], dtype=torch.float32)
                
            momentum_buffer = group["momentum_buffer"]
            # Apply momentum update to the persistent momentum buffer in-place
            momentum_buffer.lerp_(grad_chunk[:num_params], 1 - group["momentum"])
            updated_grads = grad_chunk[:num_params].lerp_(momentum_buffer, group["momentum"])

            grad_shape = updated_grads.shape
            if params[module_idx].label == 'attn':
                for p in params[module_idx:module_idx + num_params]:
                    assert p.label == 'attn'
                updated_grads = updated_grads.view(4 * grad_shape[0], grad_shape[1] // 4, grad_shape[2])

            ref_param = params[module_idx]
            param_shape = ref_param.shape

            if "second_momentum_buffer" not in group:
                group["second_momentum_buffer"] = (torch.zeros_like(updated_grads[..., :, :1], dtype=torch.float32)
                    if param_shape[-2] >= param_shape[-1] else torch.zeros_like(updated_grads[..., :1, :])
                )
            second_momentum_buffer = group["second_momentum_buffer"]

            if "param_lr_cpu" not in group:
                # Define multipliers for ALL params in this group (global, not per-shard)
                lr_mults = []
                wd_mults = []
                for p in params:
                    # Increase learning rate for modules with larger inputs than outputs.
                    # This shape check also assumes rows=input, columns=output, so take care
                    # when changing memory layouts. @chrisjmccormick
                    shape = p.shape
                    if len(shape) >= 2:
                        shape_mult = max(1.0, shape[-2] / shape[-1]) ** 0.5
                    else:
                        shape_mult = 1.0
                    lr_mults.append(shape_mult * getattr(p, "lr_mul", 1.0))
                    wd_mults.append(getattr(p, "wd_mul", 1.0))
                # Define as cpu tensors to enable Inductor constant folding
                group["param_lr_cpu"] = torch.tensor(lr_mults, dtype=torch.float32, device="cpu")
                group["param_wd_cpu"] = torch.tensor(wd_mults, dtype=torch.float32, device="cpu")

            eff_lr_all = group["param_lr_cpu"] * group["lr"]
            eff_wd_all = group["param_wd_cpu"] * group["weight_decay"] * group["lr"]

            # Slice the portion corresponding to this rank's shard
            eff_lr_cpu = eff_lr_all[module_idx:module_idx + num_params]
            eff_wd_cpu = eff_wd_all[module_idx:module_idx + num_params]

            # Compute zeropower for the entire chunk in a single, batched call.
            if num_params == 0:
                v_chunk = updated_grads
            else:
                v_chunk = polar_express(updated_grads, split_baddbmm=(ref_param.label == 'mlp'))

            # Note that the head orientation in O is transposed relative to QKV, so red_dim
            # is 'incorrect' for O. However, correcting this showed no improvement. @chrisjmccormick
            red_dim = -1 if param_shape[-2] >= param_shape[-1] else -2

            v_chunk = apply_normuon_variance_reduction(
                v_chunk, second_momentum_buffer, group["beta2"], red_dim
            )

            v_chunk = v_chunk.view(grad_shape)

            # # "Cautious" weight decay (https://arxiv.org/abs/2510.12402)
            updated_params = torch.empty_like(grad_chunk, dtype=torch.bfloat16)
            if num_params > 0:
                # Work on a stacked copy to avoid touching original params
                param_chunk = torch.stack(params[module_idx:module_idx + num_params])

                if "mantissa" not in group:
                    group["mantissa"] = torch.zeros_like(param_chunk, dtype=torch.uint16)
                mantissa = group["mantissa"]

                for local_idx in range(num_params):
                    cautious_wd_and_update_inplace(
                        param_chunk[local_idx].view(torch.uint16),
                        mantissa[local_idx],
                        v_chunk[local_idx],
                        eff_wd_cpu[local_idx],
                        eff_lr_cpu[local_idx]
                    )
            else:
                param_chunk = torch.zeros_like(v_chunk)

            updated_params[:num_params].copy_(param_chunk)
            if num_params < chunk_size:
                updated_params[num_params:].zero_()

            stacked_params = torch.empty(
                (padded_num_params, *param_shape),
                dtype=updated_params.dtype,
                device=updated_params.device,
            )

            gather_future = dist.all_gather_into_tensor(
                stacked_params, updated_params, async_op=True
            ).get_future()

            self.all_gather_infos.append(
                {
                    "gather_future": gather_future,
                    "stacked_params": stacked_params,
                    "orig_params": params,
                }
            )

        # Final pass: wait for all_gather to complete for all except final and copy results back into original parameter tensors.
        for info in self.all_gather_infos[:-1]:
            info["gather_future"].wait()
            stacked_params = info["stacked_params"]
            orig_params = info["orig_params"]

            unstacked_params = torch.unbind(stacked_params)
            for i, p in enumerate(orig_params):
                p.copy_(unstacked_params[i], non_blocking=True)

    @torch.no_grad()
    def step_p3(self):
        """
        Part 3: Wait for final all gather to complete and copy results back into original parameter tensors
        """
        info = self.all_gather_infos[-1]
        info["gather_future"].wait()
        stacked_params = info["stacked_params"]
        orig_params = info["orig_params"]

        unstacked_params = torch.unbind(stacked_params)
        for i, p in enumerate(orig_params):
            p.copy_(unstacked_params[i], non_blocking=True)


class DistAdam(torch.optim.Optimizer):
    def __init__(self, params, label_order: list[str], betas: list[list[float]], lr: float = 1e-3, eps: float = 1e-8, weight_decay: float = 0.01):
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        defaults = dict(lr=lr, eps=eps, weight_decay=weight_decay)
        params = list(params)
        self.params = params
        # Group by label, with explicit ordering for execution control.
        params_by_label = defaultdict(list)
        for p in params:
            params_by_label[getattr(p, 'label', None)].append(p)
        param_groups = []
        for idx, label in enumerate(label_order):
            if label in params_by_label:
                param_groups.append(dict(params=params_by_label[label], betas=betas[idx]))
        # include any unlabeled params at the end (processed last)
        if None in params_by_label:
            param_groups.append(dict(params=params_by_label[None]))
        super().__init__(param_groups, defaults)
        # init state: small params (numel < 1024) use full-sized state, others use sharded
        for p in params:
            chunk = p if p.numel() < 1024 else p[:p.size(0) // self.world_size]
            exp_avg = torch.zeros_like(chunk, dtype=torch.float32, device=p.device)
            self.state[p] = dict(step=0, exp_avg=exp_avg, exp_avg_sq=torch.zeros_like(exp_avg))

        # tag the final param for optimizer pipelining, run all gather after muon copy
        #param_groups[-1]['params'][-1].is_final_param = True
        if len(param_groups) > 0 and len(param_groups[-1]['params']) > 0:
            param_groups[-1]['params'][-1].is_final_param = True
        
        # DistributedAdam implementation by @vagrawal, @akash5474
        self.should_sync = False
        self._reduce_scatter_hooks = []
        self._reduce_scatter_futures = {}
        # 0-D CPU tensors to avoid recompilation in _update_step
        self._step_size_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._eff_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self.register_backward_hooks()

    def register_backward_hooks(self):
        for group in self.param_groups:
            for param in group["params"]:
                self._reduce_scatter_hooks.append(param.register_post_accumulate_grad_hook(self._sync_gradient))

    def load_state_dict(self, state_dict):
        """Override to preserve optimizer state dtypes (avoid BFloat16->Float32 cast that causes recompilation)."""
        # Save original state dtypes before loading
        original_dtypes = {}
        for p, s in self.state.items():
            original_dtypes[p] = {k: v.dtype for k, v in s.items() if isinstance(v, torch.Tensor)}
        
        # Call parent load_state_dict (which may cast dtypes to match param dtype)
        super().load_state_dict(state_dict)
        
        # Restore original dtypes
        for p, s in self.state.items():
            if p in original_dtypes:
                for k, v in s.items():
                    if isinstance(v, torch.Tensor) and k in original_dtypes[p]:
                        if v.dtype != original_dtypes[p][k]:
                            s[k] = v.to(original_dtypes[p][k])

    @torch.no_grad()
    def _sync_gradient(self, param):
        if not self.should_sync:
            return

        grad = param.grad
        if param.numel() < 1024:
            # Small params: use all_reduce (no scatter/gather needed)
            self._reduce_scatter_futures[param] = (
                dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future(),
                grad
            )
        else:
            rank_size = grad.shape[0] // self.world_size
            if grad is not None:
                grad_slice = torch.empty_like(grad[:rank_size])
                self._reduce_scatter_futures[param] = (
                    dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future(),
                    grad_slice
                )

    def wait_for_gradients(self):
        """Wait for all in-flight gradient collectives launched during backward.

        Reads of param.grad must not race with the async all_reduce/reduce_scatter
        launched by _sync_gradient. The futures are left in _reduce_scatter_futures
        so that step() can consume them afterwards.
        """
        for fut, _ in self._reduce_scatter_futures.values():
            fut.wait()

    def copy_lm_to_embed(self):
        # Prefer saved explicit refs
        lm_head = getattr(self, "_lm_head_param", None)
        embed = getattr(self, "_embed_param", None)

        # if not found, try find by label in param_groups
        if lm_head is None or embed is None:
            for g in self.param_groups:
                for p in g["params"]:
                    lbl = getattr(p, "label", None)
                    if lbl == "lm_head":
                        lm_head = p
                    elif lbl == "embed":
                        embed = p

        # fallback: if you have name map saved in optimizer (recommended), use it
        if (lm_head is None or embed is None) and getattr(self, "_named_params", None):
            for name, p in self.params: 
                if lm_head is None and ("lm_head" in name and p.dim() == 2):
                    lm_head = p 
                if embed is None and ("embed" in name and p.dim() == 2):
                    embed = p

        # final fallback: match by identical shape among 2D big tensors
        if lm_head is None or embed is None:
            cand = [p for g in self.param_groups for p in g["params"] if p.dim() == 2]
            # try to find two tensors with same shape and large vocab dim
            for a in cand:
                for b in cand:
                    if a is b:
                        continue
                    if tuple(a.shape) == tuple(b.shape) and a.shape[0] > 10000:
                        lm_head = a
                        embed = b
                        break
                if lm_head is not None:
                    break

        if lm_head is None or embed is None:
            #print("copy_lm_to_embed: failed to locate lm_head/embed; skipping copy")
            return

        # safety: ensure shapes match
        if tuple(lm_head.shape) != tuple(embed.shape):
            raise RuntimeError(f"copy_lm_to_embed: shape mismatch embed {tuple(embed.shape)} vs lm_head {tuple(lm_head.shape)}")

        # cast if necessary and copy
        embed.data.copy_(lm_head.data.to(embed.dtype))
        #print("copy_lm_to_embed: success")


    @staticmethod
    @torch.compile(dynamic=compile_dynamic, fullgraph=True)
    def _update_step(p_slice, g_slice, exp_avg, exp_avg_sq, beta1, beta2, eps, step_size_t, eff_wd_t):
        """Compiled Adam update step. step_size_t and eff_wd_t are 0-D CPU tensors to avoid recompilation."""
        exp_avg.mul_(beta1).add_(g_slice, alpha=1 - beta1)  # exp_avg = beta1 * exp_avg + (1 - beta1) * g_slice
        exp_avg_sq.mul_(beta2).addcmul_(g_slice, g_slice, value=1 - beta2)  # exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * g_slice^2
        # compute step
        update = exp_avg.div(exp_avg_sq.sqrt().add_(eps)).mul_(step_size_t)  # update = (exp_avg / (sqrt(exp_avg_sq) + eps)) * step_size
        # cautious weight decay
        mask = (update * p_slice) > 0
        update.addcmul_(p_slice, mask, value=eff_wd_t)  # update += eff_wd_t * p_slice * mask
        p_slice.add_(other=update, alpha=-1.0)  # p_slice -= update

    @torch.no_grad()
    def step(self, muon_opt):
        muon_opt.step_p1()
        rank = dist.get_rank()
        all_gather_futures: list[torch.Future] = []

        last_param = None
        last_p_slice = None
        for group in self.param_groups:      
            beta1, beta2 = group['betas']
            eps = group['eps']
            wd = group['weight_decay']
            for param in group['params']:
                if param not in self._reduce_scatter_futures:
                    continue

                fut, g_slice = self._reduce_scatter_futures[param]
                fut.wait()

                is_small = param.numel() < 1024
                if is_small:
                    # Small params: g_slice is actually full grad, p_slice is full param
                    p_slice = param
                else:
                    rank_size = param.shape[0] // self.world_size
                    p_slice = param[rank * rank_size:(rank + 1) * rank_size]

                lr = group['lr'] * getattr(param, "lr_mul", 1.0)
                state = self.state[param]
                state["step"] += 1
                t = state["step"]
                
                # Pre-compute changing values as 0-D CPU tensors to avoid recompilation.
                # `.fill_(value)` is the same as "= value", but doesn't change the tensor object.
                bias1, bias2 = 1 - beta1 ** t, 1 - beta2 ** t
                self._step_size_t.fill_(lr * (bias2 ** 0.5 / bias1))
                self._eff_wd_t.fill_(lr * lr * wd * getattr(param, "wd_mul", 1.0)) # `lr` included twice to serve as weight decay schedule.

                DistAdam._update_step(p_slice, g_slice, state["exp_avg"], state["exp_avg_sq"],
                                      beta1, beta2, eps, self._step_size_t, self._eff_wd_t)

                if not is_small:
                    if getattr(param, "is_final_param", False):
                        last_param = param
                        last_p_slice = p_slice
                    else:
                        all_gather_futures.append(dist.all_gather_into_tensor(param, p_slice, async_op=True).get_future())
        self._reduce_scatter_futures.clear()

        muon_opt.step_p2()
        # дождёмся всех обычных all_gather futures (если есть)
        if all_gather_futures:
            torch.futures.collect_all(all_gather_futures).wait()

        # обработаем последний параметр отдельно
        if last_param is not None:
            last_all_gather_future = dist.all_gather_into_tensor(last_param, last_p_slice, async_op=True).get_future()
            muon_opt.step_p3()
            torch.futures.collect_all([last_all_gather_future]).wait()
        else:
            # нет last_param — просто выполним шаг p3
            muon_opt.step_p3()

# -----------------------------------------------------------------------------
# Training Management

class TrainingManager():
    """
    Manages three optimizers for Adam embed/lm_head, Adam scalars, and Muon weight matrices.
    Notable Features:
        1. Scalars are given higher momentum terms to smooth learning @ChrisJMcCormick
        2. Scalar weights are temporarily frozen during batch size or window size updates @ChrisJMcCormick
        3. Adam optimizers are only stepped on odd steps @classiclarryd
        4. Adam optimizers have hooks to start gradient communication during backwards pass @akash5474
        5. Muon has a linear momentum warmup and cooldown schedule
        6. Learning rates follow a linear decay schedule
        7. Embed/lm_head weights and optimizer state splits at 2/3 of training @classiclarryd

    Manages model architecture, data, and target that changes during training
    Notable Features:
        1. Multi Token Prediction schedule of [1, 0.5, 0.25->0] -> [1, 0.5->0] -> [1] @varunneal
        2. Sliding Attention window schedule of [1,3] -> [3,7] -> [5,11] -> [6,13]
        3. YaRN updates to RoPE on window changes
        4. Split embed and lm head at 2/3 of training
        5. Batch size schedule of 8 -> 16 -> 24
        6. Post training extension of long windows from 13 to 20
    """
    def __init__(self, model):
        self.mtp_weights_schedule = self._build_mtp_schedule()
        self.model = model
        adam_betas = { 
            'lm_head': [0.5, 0.95],
            'smear_gate': [0.9, 0.99],
            'attn_gate_bank': [0.9, 0.99],
            've_gate_bank': [0.9, 0.99],
            'skip_gate': [0.9, 0.99],
            'x0_lambdas': [0.65, 0.95],
            'scalars': [0.9, 0.99],
            'embed': [0.5, 0.95],
            'value_embed': [0.75, 0.95],
        }
        gate_optimizer = getattr(main_args, "gate_optimizer", "muon")
        if gate_optimizer == "adamw":
            adam_betas['moe_gate'] = [0.8, 0.95]

        if any(getattr(p, 'label', None) == 'moe_shared_gate' for p in model.parameters()):
            adam_betas['moe_shared_gate'] = [0.9, 0.99]

        adam_labels = list(adam_betas.keys())
        adam_beta_values = list(adam_betas.values())
        muon_labels = ['attn', 'mlp']
        if gate_optimizer == "muon":
            muon_labels.append('moe_gate')
        adam_params = [p for p in model.parameters() if getattr(p, 'label', None) in adam_labels]
        muon_params = [p for p in model.parameters() if getattr(p, 'label', None) in muon_labels]
        assert set(getattr(p, 'label', None) for p in model.parameters()) == set(adam_labels + muon_labels), "All params must have label"

        self.adam_opt = DistAdam(adam_params, adam_labels, adam_beta_values, lr=getattr(main_args, "adam_lr", 0.0045), eps=1e-10, weight_decay=0.005)
        self.muon_opt = NorMuon(muon_params, lr=0.023, momentum=0.95, beta2=0.95, weight_decay=1.2, custom_sizing=False)
        self.optimizers = [self.adam_opt, self.muon_opt]
        
        # SFT: embeddings are already split in the source checkpoint, so never
        # trigger the mid-run lm_head->embed copy and keep split_embed=True.
        self.split_step = 1 << 30

        # set defaults
        for opt in self.optimizers:
            opt.odd_step_only = False 
            opt.should_sync = True
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"]

        # on even steps, only step Muon params
        self.adam_opt.odd_step_only = True

        self.reset()

    def _build_mtp_schedule(self):
        # SFT uses no MTP (mtp_weights=None throughout); keep the hook for parity.
        return []

    def apply_final_ws_ext(self):
        self.ws_long = WS_LONG_VAL

    def get_forward_args(self):
        return ForwardScheduleConfig(
            mtp_weights = self.mtp_weights,
            ws_short = self.ws_short,
            ws_long = self.ws_long
        )
    
    def _is_active_step(self, opt, step: int):
        return (opt.odd_step_only and step%2==1) or not opt.odd_step_only

    def advance_schedule(self, step: int):
        # SFT keeps fixed attention windows: (6,13) for training, (6,20) for validation.
        self.ws_short, self.ws_long = WS_SHORT_TRAIN, WS_LONG_TRAIN
        self.batch_size = TOKENS_PER_STEP
        self.mtp_weights = None
    
    def step_optimizers(self, step: int, lrm: float):                
        #step_lr = get_lrm(step) 
        muon_momentum = get_muon_momentum(step, args.num_iterations)
        for group in self.muon_opt.param_groups:
            group["momentum"] = muon_momentum

        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * lrm
                
        if self._is_active_step(self.adam_opt, step):
            # adam will interleave calls to muon step
            self.adam_opt.step(self.muon_opt)
            self.model.zero_grad(set_to_none=True)
            self.adam_opt.should_sync = False
        else:
            self.muon_opt.step()
            self.muon_opt.zero_grad(set_to_none=True)
            
        if self.split_step > 0 and step == self.split_step:
            self.adam_opt.copy_lm_to_embed()
            self.model.split_embed = True
    
    def activate_hooks(self, step: int):
        for opt in self.optimizers:
            if self._is_active_step(opt, step):
                opt.should_sync = True

    def reset(self, state=None):
        if state is not None:
            for opt, opt_state in zip(self.optimizers, state):
                opt.should_sync = False
                opt.load_state_dict(opt_state)

        # muon momentum buffers not in state dict
        self.muon_opt.reset()
        # No lm_head->embed copy: the source checkpoint already has separate
        # (untied) embed/lm_head, so the pretrained embed table must be kept.
        # No yarn.reset() here: replay_yarn_to_final() already restored the final
        # rotary state, and SFT keeps fixed windows so no transitions occur.
        self.model.split_embed = True
        self.ws_short, self.ws_long = WS_SHORT_TRAIN, WS_LONG_TRAIN
        self.batch_size = TOKENS_PER_STEP
        self.mtp_weights = None

    def get_state(self):
        return [copy.deepcopy(opt.state_dict()) for opt in self.optimizers]

# -----------------------------------------------------------------------------
# int main

args = SimpleNamespace(
    num_iterations=0,
    num_scheduled_iterations=0,
    block_size=128,
    ws_schedule=(13,),
    ws_final=13,
    split_embed_frac=1.0,
    ws_validate_post_yarn_ext=20,
    cooldown_frac=0.0,
    warmup_steps=0,
    train_bs_schedule=0,
    dynamic_batch=False,
    train_bs_extension=0,
    train_max_seq_len=4096,
    val_loss_every=VAL_EVERY,
    save_checkpoint=False,
    val_tokens=VAL_TOKENS,
    run_id=env_str("RUN_ID", f"{OUT_TAG}_lr{LR_PEAK}_{time.strftime('%Y%m%d_%H%M%S')}"),
)

data_path = os.environ.get("DATA_PATH", ".")
base_dir = get_base_dir()

# torchrun sets these env variables
rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
assert 8 % world_size == 0, "world_size must be a divisor of 8"
assert torch.cuda.is_available()
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
master_process = (rank == 0) # this process will do logging, checkpointing etc.

# begin logging
logfile = None
if master_process:
    run_id = args.run_id
    log_subdir = "logs/po" if PO_MODE else "logs/sft"
    os.makedirs(log_subdir, exist_ok=True)
    logfile = f"{log_subdir}/{run_id}.txt"
    print(logfile)
def print0(s, console=False):
    if master_process:
        with open(logfile, "a") as f:
            if console:
                print(s)
            print(s, file=f)

# log the important configuration instead of the full source code
print0("="*100)
print0(f"run_id={args.run_id}")
mode_str = "PO (HyPO)" if PO_MODE else "SFT"
print0(f"mode={mode_str} | src={SRC_TAG}@{CHECKPOINT_STEP} -> out={OUT_TAG}")
print0(f"tokens_per_step={TOKENS_PER_STEP} | epochs={EPOCHS} | val_every={VAL_EVERY} | val_tokens={VAL_TOKENS}")
print0(f"lr_peak={LR_PEAK} | warmup_frac={WARMUP_FRAC} | adam_lr={ADAM_LR} | grad_clip={GRAD_CLIP}")
print0(f"save_every={SAVE_EVERY} | print_logs={PRINT_LOGS} | max_steps={MAX_STEPS} | seed={SEED}")
print0(f"ws_train=({WS_SHORT_TRAIN},{WS_LONG_TRAIN}) | ws_val=({WS_SHORT_VAL},{WS_LONG_VAL})")
if PO_MODE:
    print0(f"po_beta={PO_BETA} | po_base_tag={PO_BASE_TAG} | po_dataset={PO_DATASET_DIR}")
    print0(
        f"po_sft_val_tokens={PO_SFT_VAL_TOKENS} | "
        f"po_pretrain_val_tokens={PO_PRETRAIN_VAL_TOKENS} | "
        f"po_pretrain_val_mix={PO_PRETRAIN_VAL_MIX}"
    )
print0("="*100)
print0(f"Running Python {sys.version}")
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}")
print0(f"Running Triton version {triton.__version__}")
print0("="*100)

# -----------------------------------------------------------------------------
# Build the model from the pretraining checkpoint

base_dir = get_base_dir()
load_dir = base_dir / "base_checkpoints" / SRC_TAG
out_dir = base_dir / "base_checkpoints" / OUT_TAG

print0(f"Loading checkpoint {CHECKPOINT_STEP} from {SRC_TAG}", console=True)
model_data, _, meta_data = load_checkpoint(str(load_dir), CHECKPOINT_STEP, device, load_optimizer=False, rank=rank)
cfg = meta_data["model_config"]
ws = get_final_ws(meta_data["step"], meta_data["num_scheduled"], meta_data["ws_schedule"], meta_data["ws_final"])
main_args.gate_optimizer = getattr(cfg, "et_gate_optimizer", "muon")

model: nn.Module = GPT(
    vocab_size=cfg.vocab_size,
    num_layers=cfg.num_layers,
    num_heads=cfg.num_heads,
    head_dim=cfg.head_dim,
    model_dim=cfg.hidden_size,
    use_paired_head=bool(getattr(cfg, "use_paired_head", False)),
    config=cfg,
    num_experts=cfg.num_experts,
    num_experts_per_tok=cfg.num_experts_per_tok,
    seq_len=cfg.seq_len,
    max_seq_len=cfg.max_seq_len,
    block_size=cfg.block_size,
    world_size=1,
    device=str(device),
    ws=ws,
).cuda()

for m in model.modules():
    if isinstance(m, (nn.Embedding, nn.Linear)):
        m.weight.data = m.weight.data.bfloat16()
model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()

model.load_state_dict(model_data, strict=True)
del model_data
gc.collect()

replay_yarn_to_final(model)
model.split_embed = True
model.set_moe_routing_mode("threshold")
print0("YaRN state replayed to final, split_embed=True, routing=threshold", console=True)

# Build a frozen reference model for HyPO before compiling the policy.
ref_model = None
if PO_MODE:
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

compile_fullgraph = should_compile_model_fullgraph()
compile_scope = get_compile_scope()
if compile_scope == "model":
    print0(f"torch.compile scope=model fullgraph={compile_fullgraph}", console=True)
    model = torch.compile(model, dynamic=compile_dynamic, fullgraph=compile_fullgraph)
elif compile_scope == "non_attn":
    compiled_modules = compile_non_attention_modules(model)
    print0(f"torch.compile scope=non_attn compiled_modules={compiled_modules} fullgraph=True", console=True)
else:
    print0("torch.compile scope=off", console=True)

orig_model = model
training_manager = TrainingManager(model)

adam_params = [p for g in training_manager.adam_opt.param_groups for p in g["params"]]
muon_params = [p for g in training_manager.muon_opt.param_groups for p in g["params"]]

grad_clip_enabled = main_args.grad_clip > 0.0
grad_norm = 0.0

# -----------------------------------------------------------------------------
# SFT / PO data

if PO_MODE:
    print0("Loading PO data...", console=True)
    train_ds = PODataset(split="train", dataset_dir=PO_DATASET_DIR)
    val_sub = POValSubset(dataset_dir=PO_DATASET_DIR, val_tokens=VAL_TOKENS, device=str(device))
    # SFT-domain val subsample for forgetting tracking.
    sft_val_sub = ValSubset(val_tokens=PO_SFT_VAL_TOKENS, device=str(device))
    print0(f"train pairs: {train_ds.n_pairs:,}, tokens: {train_ds.total_tokens:,}", console=True)
    print0(f"val pairs: {val_sub.n_pairs:,}", console=True)
    print0(f"sft_val subsample: {sum(sft_val_sub.cat_tokens.values()):,} tokens", console=True)
else:
    print0("Loading SFT data...", console=True)
    train_ds = SFTDataset(split="train")
    val_sub = ValSubset(val_tokens=VAL_TOKENS, device=str(device))
    sft_val_sub = val_sub
    print0(f"train docs: {train_ds.n_docs:,}, tokens: {train_ds.total_tokens:,}", console=True)
    print0(f"val categories: {val_sub.names()}", console=True)

# Pretrain-domain validation stream (same tokenizer/sequence length as pretraining).
# Used to track catastrophic forgetting: the SFT-tuned model is evaluated on
# held-out pretrain text without updating any weights.
# NOTE: for the pretrain_val metric to be comparable to the pretraining val loss,
# set VAL_CORPUS_MIX_WEIGHTS to the same mix used during pretraining. If unset,
# the dataloader defaults to VAL_MIX_MODE=equal (all sources weighted equally),
# so the number will NOT match the original pretrain val loss.
PRETRAIN_VAL_BS = max(1, 65_536 // cfg.seq_len)
if not PO_MODE and os.environ.get("VAL_CORPUS_MIX_WEIGHTS") is None:
    print0(
        "WARNING: VAL_CORPUS_MIX_WEIGHTS is not set. pretrain_val will use equal "
        "weights across all pretrain sources and will NOT be comparable to the "
        "pretraining val loss. Set it to the pretrain mix (e.g. "
        "'dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4') "
        "for a comparable metric.",
        console=True,
    )

# Optional pretrain-train replay loader (separate from pretrain-domain val).
pretrain_train_iter = None
pretrain_replay_every = None
pretrain_replay_steps_total = None
if PRETRAIN_REPLAY:
    if os.environ.get("TRAIN_CORPUS_MIX_WEIGHTS") is None:
        print0(
            "WARNING: TRAIN_CORPUS_MIX_WEIGHTS is not set. Pretrain replay will use "
            "source ratios instead of the exact pretraining mix. Set it to the pretrain "
            "mix for a faithful replay (e.g. "
            "'dclm_edu_score3=70,nemotron_cc_math_4plus=1,finephrase_faq=25,dolmino_cranecode=4').",
            console=True,
        )
    pretrain_replay_t = cfg.seq_len
    pretrain_replay_b = max(1, PRETRAIN_REPLAY_BATCH_TOKENS // pretrain_replay_t)
    pretrain_replay_step_tokens = pretrain_replay_b * pretrain_replay_t
    pretrain_replay_steps_total = math.ceil(PRETRAIN_REPLAY_TOKENS / pretrain_replay_step_tokens)
    pretrain_train_loader = tokenizing_distributed_data_loader(
        pretrain_replay_b,
        pretrain_replay_t,
        split="train",
        tokenizer_from="pretrained",
        device=str(device),
    )
    pretrain_train_iter = iter(pretrain_train_loader)
    print0(
        f"Pretrain replay enabled: {PRETRAIN_REPLAY_TOKENS:,} tokens in "
        f"{pretrain_replay_steps_total} steps of {pretrain_replay_step_tokens:,} tokens "
        f"(B={pretrain_replay_b}, T={pretrain_replay_t})",
        console=True,
    )

steps_per_epoch = train_ds.make_epoch(seed=SEED, tokens_per_step=TOKENS_PER_STEP)
sft_total_steps = steps_per_epoch * EPOCHS
total_steps = sft_total_steps + (pretrain_replay_steps_total if PRETRAIN_REPLAY else 0)
warmup_steps = max(1, round(WARMUP_FRAC * total_steps))
args.num_iterations = total_steps
args.num_scheduled_iterations = total_steps

if PRETRAIN_REPLAY and pretrain_replay_steps_total:
    # Spread pretrain replay steps evenly across the SFT schedule.
    pretrain_replay_every = max(1, sft_total_steps // pretrain_replay_steps_total)
    print0(
        f"Inserting one pretrain replay step every {pretrain_replay_every} SFT steps "
        f"({pretrain_replay_steps_total} pretrain steps across {sft_total_steps} SFT steps, "
        f"total scheduled steps {total_steps})",
        console=True,
    )

print0(f"steps/epoch: {steps_per_epoch}, sft_steps: {sft_total_steps}, total_steps: {total_steps}, warmup: {warmup_steps}", console=True)

train_schedule = ForwardScheduleConfig(mtp_weights=None, ws_short=WS_SHORT_TRAIN, ws_long=WS_LONG_TRAIN)
val_schedule = ForwardScheduleConfig(mtp_weights=None, ws_short=WS_SHORT_VAL, ws_long=WS_LONG_VAL)


def get_sft_lrm(step: int, total_steps: int, warmup_steps: int, peak: float):
    """Linear warmup then cosine decay from peak down to 1% of peak."""
    if step < warmup_steps:
        return peak * (step / warmup_steps)
    x = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, x)))
    return peak * (0.01 + 0.99 * cos)


@torch.no_grad()
def grad_norm(params):
    if not params:
        return torch.zeros((), device="cuda")
    total_sq = torch.zeros((), device=params[0].device)
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        total_sq += g.square().sum()
    return total_sq.sqrt()


def _per_seq_response_log_probs(model, inputs, targets, cum_seqlens, response_mask):
    """Return length-normalized log-prob of the response for each sequence.

    logits = model(inputs, seqlens=cum_seqlens) -> (T, V)
    token_log_prob[t] = log p(targets[t] | inputs[:t+1])
    Per-sequence response log-prob = sum(token_log_prob * response_mask) / sum(response_mask)
    """
    logits = model(inputs, target_seq=None, seqlens=cum_seqlens)
    # Model returns logits with a leading batch dim: (1, T, V) for a flat input.
    if logits.dim() == 3:
        logits = logits.squeeze(0)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    # Targets contain -100 on prompt/pad positions. Clamp to 0 for gather, then
    # zero out non-response positions with the response mask.
    gather_targets = targets.clone()
    gather_targets[response_mask == 0] = 0
    token_log_probs = log_probs.gather(1, gather_targets.unsqueeze(1)).squeeze(1)
    token_log_probs = token_log_probs * response_mask.float()
    n_seqs = cum_seqlens.size(0) - 1
    seq_ids = torch.zeros(inputs.size(0), dtype=torch.long, device=inputs.device)

    for i in range(n_seqs):
        seq_ids[cum_seqlens[i]:cum_seqlens[i + 1]] = i
    per_seq_log_prob = torch.zeros(n_seqs, device=inputs.device)
    
    per_seq_len = torch.zeros(n_seqs, device=inputs.device)
    per_seq_log_prob.scatter_add_(0, seq_ids, token_log_probs * response_mask.float())
    per_seq_len.scatter_add_(0, seq_ids, response_mask.float())
    return per_seq_log_prob / per_seq_len.clamp(min=1)


def hypo_loss(policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, beta):
    delta_theta = policy_logps_c - policy_logps_r
    delta_ref = ref_logps_c - ref_logps_r
    loss = -F.logsigmoid(beta * (delta_theta - torch.clamp(delta_ref, min=0)))
    return loss, delta_theta, delta_ref


def run_po_val(step: int):
    """Evaluate HyPO loss and accuracy on the PO validation set, plus SFT-domain
    and pretrain-domain val losses for forgetting tracking."""
    model.eval()
    if ref_model is not None:
        ref_model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_margin = 0.0
    total_ref_margin = 0.0
    total_pairs = 0
    with torch.no_grad():
        for b in val_sub.iter_batches():
            c, r = b["chosen"], b["rejected"]
            policy_logps_c = _per_seq_response_log_probs(
                model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"]
            )
            policy_logps_r = _per_seq_response_log_probs(
                model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"]
            )
            ref_logps_c = _per_seq_response_log_probs(
                ref_model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"]
            )
            ref_logps_r = _per_seq_response_log_probs(
                ref_model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"]
            )
            loss, delta_theta, delta_ref = hypo_loss(
                policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, PO_BETA
            )
            n = delta_theta.size(0)
            total_loss += loss.sum().item()
            total_acc += (delta_theta > 0).float().sum().item()
            total_margin += delta_theta.sum().item()
            total_ref_margin += delta_ref.sum().item()
            total_pairs += n

    # SFT-domain and pretrain-domain forgetting metrics (computed on subsamples).
    sft_val_loss, sft_val_losses = run_val(step, subset=sft_val_sub)
    pretrain_val_loss = run_po_pretrain_val(step)
    model.train()
    return {
        "loss": total_loss / total_pairs,
        "acc": total_acc / total_pairs,
        "margin": total_margin / total_pairs,
        "ref_margin": total_ref_margin / total_pairs,
        "sft_val_loss": sft_val_loss,
        "sft_val_losses": sft_val_losses,
        "pretrain_val_loss": pretrain_val_loss,
    }


def run_val(step: int, subset=None):
    subset = subset or val_sub
    model.eval()
    losses = {}
    with torch.no_grad():
        for name, batches in subset.iter_categories():
            num = 0.0
            den = 0
            for b in batches:
                if b["n_supervised"] == 0:
                    continue
                loss, _ = model(b["inputs"], b["targets"], b["cum_seqlens"], val_schedule)
                num += float(loss.item()) * b["n_supervised"]
                den += b["n_supervised"]
            losses[name] = num / den if den else 0.0
    model.train()
    return subset.overall(losses), losses


def run_pretrain_val(step: int, val_tokens: int = None):
    """Evaluate the current SFT model on the same held-out pretrain validation text."""
    val_tokens = val_tokens if val_tokens is not None else VAL_TOKENS
    model.eval()
    num = 0.0
    den = 0
    seen_tokens = 0
    # Recreate the loader so every val call evaluates on the same first val_tokens tokens.
    loader = tokenizing_distributed_data_loader(
        PRETRAIN_VAL_BS,
        cfg.seq_len,
        split="val",
        tokenizer_from="pretrained",
        device=str(device),
    )
    with torch.no_grad():
        for inputs, targets in loader:
            if seen_tokens >= val_tokens:
                break
            inputs = inputs.view(-1)
            targets = targets.view(-1)
            cum_seqlens = torch.arange(
                0, inputs.size(0) + 1, cfg.seq_len, device=device, dtype=torch.int32
            )
            loss, _ = model(inputs, targets, cum_seqlens, val_schedule)
            n = inputs.size(0)
            num += float(loss.item()) * n
            den += n
            seen_tokens += n
    model.train()
    return num / den if den else 0.0


def run_po_pretrain_val(step: int):
    """Pretrain-domain val for PO mode: fixed mix, half-size subsample."""
    prev_mix = os.environ.get("VAL_CORPUS_MIX_WEIGHTS")
    os.environ["VAL_CORPUS_MIX_WEIGHTS"] = PO_PRETRAIN_VAL_MIX
    try:
        return run_pretrain_val(step, val_tokens=PO_PRETRAIN_VAL_TOKENS)
    finally:
        if prev_mix is None:
            os.environ.pop("VAL_CORPUS_MIX_WEIGHTS", None)
        else:
            os.environ["VAL_CORPUS_MIX_WEIGHTS"] = prev_mix

# -----------------------------------------------------------------------------
# Warm up kernels (forward-only, no optimizer steps, so no state reset needed)

print0("Compiling model and warming up kernels", console=True)
with torch.no_grad():
    if PO_MODE:
        for b in val_sub.iter_batches():
            model(b["chosen"]["inputs"], target_seq=None, seqlens=b["chosen"]["cum_seqlens"])
            model(b["rejected"]["inputs"], target_seq=None, seqlens=b["rejected"]["cum_seqlens"])
            break
    else:
        for name, batches in val_sub.iter_categories():
            if batches and batches[0]["n_supervised"] > 0:
                b = batches[0]
                model(b["inputs"], b["targets"], b["cum_seqlens"], val_schedule)
                break
model.train()
for docs in train_ds.batches[:3]:
    b = train_ds.materialize(docs, device=str(device))
    if PO_MODE:
        model(b["chosen"]["inputs"], target_seq=None, seqlens=b["chosen"]["cum_seqlens"])
        model(b["rejected"]["inputs"], target_seq=None, seqlens=b["rejected"]["cum_seqlens"])
    else:
        if b["n_supervised"] == 0:
            continue
        loss_sum, _ = model(b["inputs"], b["targets"], b["cum_seqlens"], train_schedule)
    break
model.zero_grad(set_to_none=True)
gc.collect()

# -----------------------------------------------------------------------------
# Training and validation

print0("=== PO training start ===" if PO_MODE else "=== SFT training start ===", console=True)
model.train()
approx_training_time_ms = 0.0
smooth_loss = 0.0
val_loss = 0.0
val_losses = {}
po_metrics = {}
total_step_counter = 0
pretrain_step_counter = 0
last_val_step = -1

stop_training = False
for epoch in range(EPOCHS):
    n_batches = train_ds.make_epoch(seed=SEED + epoch * 99991, tokens_per_step=TOKENS_PER_STEP)
    print0(f"epoch {epoch + 1}/{EPOCHS}: {n_batches} batches @ {TOKENS_PER_STEP} tokens/step", console=True)

    sft_bi = 0
    pretrain_just_done = False
    while sft_bi < n_batches:
        step = total_step_counter

        is_last_sft_batch = (sft_bi == n_batches - 1)
        if step != last_val_step and (step % VAL_EVERY == 0 or (epoch == EPOCHS - 1 and is_last_sft_batch)):
            if PO_MODE:
                po_val_metrics = run_po_val(step)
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
            else:
                val_loss, val_losses = run_val(step)
                pretrain_val_loss = run_pretrain_val(step)
                last_val_step = step
                print0(
                    f"val step:{step:05d} | loss:{val_loss:.4f} | pretrain_val:{pretrain_val_loss:.4f} | "
                    + " | ".join(f"{k}:{v:.4f}" for k, v in val_losses.items()),
                    console=True,
                )

        if PO_MODE:
            # HyPO training step.
            pairs = train_ds.batches[sft_bi]
            sft_bi += 1
            batch = train_ds.materialize(pairs, device=str(device))
            c, r = batch["chosen"], batch["rejected"]

            policy_logps_c = _per_seq_response_log_probs(
                model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"]
            )
            policy_logps_r = _per_seq_response_log_probs(
                model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"]
            )
            with torch.no_grad():
                ref_logps_c = _per_seq_response_log_probs(
                    ref_model, c["inputs"], c["targets"], c["cum_seqlens"], c["response_mask"]
                )
                ref_logps_r = _per_seq_response_log_probs(
                    ref_model, r["inputs"], r["targets"], r["cum_seqlens"], r["response_mask"]
                )
            loss, delta_theta, delta_ref = hypo_loss(
                policy_logps_c, policy_logps_r, ref_logps_c, ref_logps_r, PO_BETA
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
            is_pretrain = False
        else:
            is_pretrain = (
                PRETRAIN_REPLAY
                and pretrain_train_iter is not None
                and sft_bi > 0
                and pretrain_replay_every is not None
                and sft_bi % pretrain_replay_every == 0
                and pretrain_step_counter < pretrain_replay_steps_total
                and not pretrain_just_done
            )

            if is_pretrain:
                inputs, targets = next(pretrain_train_iter)
                inputs = inputs.view(-1)
                targets = targets.view(-1)
                n_tok = inputs.size(0)
                cum_seqlens = torch.arange(
                    0, n_tok + 1, cfg.seq_len, device=device, dtype=torch.int32
                )
                loss_sum, _ = model(inputs, targets, cum_seqlens, train_schedule)
                loss_mean = loss_sum / max(1, n_tok)
                tt = n_tok
                st = n_tok
                seq_mean = float(cfg.seq_len)
                seq_max = cfg.seq_len
                n_pad = 0
                pretrain_just_done = True
            else:
                docs = train_ds.batches[sft_bi]
                sft_bi += 1
                pretrain_just_done = False
                batch = train_ds.materialize(docs, device=str(device))
                if batch["n_supervised"] == 0:
                    total_step_counter += 1
                    continue
                inputs = batch["inputs"]
                targets = batch["targets"]
                cum_seqlens = batch["cum_seqlens"]
                loss_sum, _ = model(inputs, targets, cum_seqlens, train_schedule)
                loss_mean = loss_sum / batch["n_supervised"]
                tt = batch["n_tokens"]
                st = batch["n_supervised"]
                seq_mean = batch["seq_len_mean"]
                seq_max = batch["seq_len_max"]
                n_pad = batch["n_pad"]

        training_manager.activate_hooks(step)
        torch.cuda.synchronize()
        step_t0 = time.time()

        loss_mean.backward()

        training_manager.adam_opt.wait_for_gradients()

        if grad_clip_enabled:
            grad_norm = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), main_args.grad_clip).item()

        grad_norm_adam = grad_norm(adam_params).item()
        grad_norm_muon = grad_norm(muon_params).item()

        lrm = get_sft_lrm(step, total_steps, warmup_steps, LR_PEAK)
        training_manager.step_optimizers(step, lrm)
        if hasattr(orig_model, "step_complete"):
            orig_model.step_complete(step=step, ema_start_steps=0, threshold_warmup_steps=0)

        torch.cuda.synchronize()
        step_t1 = time.time()
        dt = step_t1 - step_t0

        approx_training_time_ms += 1000 * dt
        step_avg_ms = approx_training_time_ms / (step + 1)

        ema_beta = 0.9
        smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * loss_mean.item()

        tok_per_sec = int(tt / dt)
        mem_gb = torch.cuda.memory_allocated() / 1e9
        print_grad_norm = f" grad norm: {grad_norm:.4f} |" if grad_clip_enabled else ""
        pretrain_tag = " | pretrain_step:True" if is_pretrain else ""
        po_tag = ""
        if PO_MODE and po_metrics:
            po_tag = (
                f" | po_acc:{po_metrics['po_acc']:.3f}"
                f" | po_margin:{po_metrics['po_margin']:.4f}"
                f" | ref_margin:{po_metrics['ref_margin']:.4f}"
            )

        if main_args.print_logs == 'simple':
            print0(
                f"step:{step + 1}/{total_steps} train_time:{approx_training_time_ms:.0f}ms "
                f"step_avg:{step_avg_ms:.2f}ms "
                f"| grad_norm_adam:{grad_norm_adam / 1000:.3f} | grad_norm_muon:{grad_norm_muon / 1000:.3f}{pretrain_tag}",
                console=True,
            )
        else:
            print0(
                f"step:{step + 1:05d}/{total_steps:05d} epoch:{epoch + 1}/{EPOCHS} "
                f"| loss:{loss_mean.item():.6f} | lrm:{lrm:.4f}{print_grad_norm} "
                f"| grad_norm_adam:{grad_norm_adam / 1000:.3f} | grad_norm_muon:{grad_norm_muon / 1000:.3f} "
                f"| tok/s:{tok_per_sec:>10,} | total_tok:{tt:>10,} | sup_tok:{st:>10,} "
                f"| sup_ratio:{st / tt:.3f} | seq_mean:{seq_mean:.1f} "
                f"| seq_max:{seq_max:5d} | pad:{n_pad / tt:.4f} "
                f"| mem:{mem_gb:.2f}GB | step_avg:{step_avg_ms:.1f}ms{pretrain_tag}{po_tag}",
                console=True,
            )

        total_step_counter += 1
        if is_pretrain:
            pretrain_step_counter += 1

        if MAX_STEPS > 0 and total_step_counter >= MAX_STEPS:
            print0(f"SMOKE: stopping after {MAX_STEPS} steps", console=True)
            stop_training = True
            break

        if (step > 0 and main_args.save_every > 0 and step % main_args.save_every == 0) or (sft_bi == n_batches):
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
                        "src_tag": SRC_TAG,
                        "out_tag": OUT_TAG,
                        "checkpoint_step": CHECKPOINT_STEP,
                        "tokens_per_step": TOKENS_PER_STEP,
                        "epochs": EPOCHS,
                        "val_every": VAL_EVERY,
                        "val_tokens": VAL_TOKENS,
                        "lr_peak": LR_PEAK,
                        "warmup_frac": WARMUP_FRAC,
                        "steps_per_epoch": steps_per_epoch,
                        "po_mode": PO_MODE,
                        "po_beta": PO_BETA,
                        "po_base_tag": PO_BASE_TAG,
                        "po_dataset_dir": PO_DATASET_DIR,
                    },
                    "num_scheduled": total_steps,
                    "ws_schedule": (13,),
                    "ws_final": 13,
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

print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
       f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
dist.destroy_process_group()
