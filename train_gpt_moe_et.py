import os
import sys

with open(sys.argv[0]) as f:
    code = f.read()  # read the code of this file ASAP, for logging
import copy
import glob
import math
import threading
import time
import uuid
from dataclasses import dataclass
from collections import defaultdict, deque
from itertools import accumulate
from pathlib import Path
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

from tokenizer import get_tokenizer
from dataloader import tokenizing_distributed_data_loader_with_state, tokenizing_distributed_data_loader
from common import get_base_dir
from checkpoint_manager import save_checkpoint, load_checkpoint
from training_schedulers import get_bs, get_ws, get_lrm, get_muon_momentum, ForwardScheduleConfig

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


def derive_et_low_level(model_dim: int, et_granularity: int, et_expansion: int, use_shared_expert: bool) -> dict[str, int]:
    if et_granularity <= 0 or (et_granularity & (et_granularity - 1)) != 0:
        raise ValueError(f"et_granularity must be a positive power of two, got {et_granularity}")
    if et_expansion <= 0:
        raise ValueError(f"et_expansion must be positive, got {et_expansion}")

    dense_intermediate = 4 * model_dim
    if dense_intermediate % et_granularity != 0:
        raise ValueError(
            f"4 * model_dim must be divisible by et_granularity, got 4*{model_dim} and G={et_granularity}"
        )

    moe_intermediate_size = dense_intermediate // et_granularity
    routed_experts = et_granularity * et_expansion
    total_experts = routed_experts + (1 if use_shared_expert else 0)
    avg_routed_per_token = (et_granularity - 1) if use_shared_expert else et_granularity
    return {
        "moe_intermediate_size": moe_intermediate_size,
        "num_experts": total_experts,
        "num_routed_experts": routed_experts,
        "num_experts_per_tok": avg_routed_per_token,
    }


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
        return "non_attn" if selected_flash_backend_is_fa4() else "model"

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


# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain ET model", allow_abbrev=False)
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
parser.add_argument("--print_logs", type=str, default="full", help="print logs, simple = only time, step, val_loss (simple, full)")
# Runtime
parser.add_argument("--device_type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model architecture
parser.add_argument("--depth", type=int, default=11, help="base depth of the Transformer model")
parser.add_argument("--num_heads", type=int, default=6, help="quantity of heads in block")
parser.add_argument("--head_dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--model_dim", type=int, default=768, help="model dimension")
parser.add_argument("--max_seq_len", type=int, default=2048, help="max context length")
parser.add_argument("--paired_heads", type=str2bool, default=False, help="paired_heads")
parser.add_argument("--macro_blocks", type=int, default=1, help="repeat the base macro-block layout N times; effective depth = base_depth*N (+ add_top_moe_layers). N>1 requires --add_top_moe_layers=0")
parser.add_argument(
    "--num_experts",
    type=int,
    default=None,
    help="optional explicit total experts; if provided, must match ET-derived settings",
)
parser.add_argument(
    "--num_experts_per_tok",
    type=int,
    default=None,
    help="optional explicit top-k; if provided, must match ET-derived settings",
)
parser.add_argument(
    "--moe_intermediate_size",
    type=int,
    default=None,
    help="optional explicit expert hidden size; if provided, must match ET-derived settings",
)
parser.add_argument("--use_aux_loss", type=str2bool, default=False, help="use_aux_loss")
parser.add_argument("--use_shared_expert", type=str2bool, default=False, help="use_shared_expert")
parser.add_argument("--use_base_no_gbmm", type=str2bool, default=False, help="kept for CLI compatibility; unused in ET runtime")
parser.add_argument("--first_layer_dense", type=str2bool, default=True, help="keep the first layer dense instead of routed MoE")
parser.add_argument("--et_granularity", type=int, default=2, help="G from ET repo: d_ff / d_expert")
parser.add_argument("--et_expansion", type=int, default=8, help="E from ET repo: routed expansion factor")
parser.add_argument(
    "--add_top_moe_layers",
    type=int,
    default=0,
    help="add N ET-MoE layers on top of the base depth (effective depth = depth + N)",
)
parser.add_argument("--et_selection_policy", choices=["topk", "threshold"], default="topk")
parser.add_argument(
    "--et_router_activation",
    choices=["sigmoid", "relu", "softmax_k", "softmax_e", "softmax_e_shared_out"],
    default="sigmoid",
)
parser.add_argument("--et_ema_start_steps", type=int, default=0)
parser.add_argument("--et_threshold_warmup_steps", type=int, default=4000)
parser.add_argument("--et_cutoff_ema_alpha", type=float, default=0.99)
parser.add_argument("--et_capacity_factor", type=float, default=-1.0)
parser.add_argument("--et_sync_cutoff_state", type=str2bool, default=True)
parser.add_argument(
    "--gate_lrm",
    type=float,
    default=0.38,
    help="additional LR multiplier for moe_gate after the global lrm schedule is applied",
)
parser.add_argument(
    "--gate_optimizer",
    choices=["muon", "adamw"],
    default="muon",
    help="optimizer for the routed MoE gate (moe_gate); default is muon",
)
parser.add_argument("--disable_mtp", type=str2bool, default=False, help="disable MTP for the whole training run")
parser.add_argument("--disable_keyoffset", type=str2bool, default=False, help="disable key_offset in attention")
parser.add_argument("--disable_smear", type=str2bool, default=False, help="disable smear contribution")
parser.add_argument(
    "--disable_ws_schedule",
    type=str2bool,
    default=False,
    help="freeze WS at startup value for the whole training",
)
parser.add_argument(
    "--disable_value_embeds",
    type=str2bool,
    default=False,
    help="disable value embeddings contribution while keeping params in grad flow",
)
parser.add_argument(
    "--untie_step",
    type=int,
    default=-1,
    help="step to untie embeddings (0 = untie from start, <0 = keep default base schedule)",
)
parser.add_argument(
    "--disable_cap_logits",
    type=str2bool,
    default=False,
    help="disable logits soft-cap (23 * sigmoid((logits + 5) / 7.5))",
)
parser.add_argument(
    "--disable_et_diag_metrics",
    type=str2bool,
    default=False,
    help="disable ET diagnostic metrics set and litlogger logging",
)
# Tokenizer
parser.add_argument("--vocab_size", type=int, default=50257, help="tokenizer vocab size")
parser.add_argument(
    "--tokenizer_from",
    type=str,
    default="pretrained",
    help="tokenizer source: pretrained or a HuggingFace tokenizer directory path containing tokenizer.json",
)
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num_iterations", type=int, default=2100, help="explicit number of optimization steps (-1 = disable)")
#parser.add_argument("--target_param_data_ratio", type=int, default=-1, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
# dynamic batch not support currently
parser.add_argument("--total_batch_size", type=tuple, default=(32 * 2048 * 8), help="total batch size in tokens") #524288 #(8 * 2048 * 8, 16 * 2048 * 8, 24 * 2048 * 8)
parser.add_argument("--device_bs", type=int, default=16, help="batch size stack")
#parser.add_argument("--warmup_ratio", type=float, default=0.0, help="ratio of iterations for LR warmup") #0
parser.add_argument("--warmup_steps", type=int, default=0, help="number of iterations for LR warmup (0 = disabled)")
parser.add_argument("--warmdown_ratio", type=float, default=0.3, help="ratio of iterations for LR warmdown") #0.4
parser.add_argument("--adam_lr", type=float, default=0.0045, help="base LR for Adam optimizer groups")
parser.add_argument("--resume_from_step", type=int, default=-1, help="resume training from this step (-1 = disable)")
parser.add_argument("--grad_clip", type=float, default=0.0, help="gradient clipping, disabled = 0.0")
# Evaluation
parser.add_argument("--eval_every", type=int, default=125, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval_tokens", type=int, default=20 * 524288, help="number of tokens to evaluate val loss on")
#parser.add_argument("--core_metric_every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
#parser.add_argument("--core_metric_max_per_task", type=int, default=500, help="examples per task for CORE metric")
#parser.add_argument("--sample_every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save_every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model_tag", type=str, default=None, help="override model tag for checkpoint directory name")
main_args = parser.parse_args()

main_args.base_depth = main_args.depth
main_args.et_top_moe_layers = max(0, main_args.add_top_moe_layers)
if main_args.macro_blocks > 1 and main_args.et_top_moe_layers > 0:
    raise ValueError("--macro_blocks>1 requires --add_top_moe_layers=0")
main_args.depth = main_args.base_depth * main_args.macro_blocks + main_args.et_top_moe_layers
if main_args.model_tag is None:
    main_args.model_tag = f"d{main_args.depth}_et"

derived_et = derive_et_low_level(
    model_dim=main_args.model_dim,
    et_granularity=main_args.et_granularity,
    et_expansion=main_args.et_expansion,
    use_shared_expert=main_args.use_shared_expert,
)
low_level_fields = ("num_experts", "num_experts_per_tok", "moe_intermediate_size")
has_partial_low_level_override = any(getattr(main_args, field) is None for field in low_level_fields) and not all(
    getattr(main_args, field) is None for field in low_level_fields
)
if has_partial_low_level_override:
    raise ValueError("Provide either all of --num_experts/--num_experts_per_tok/--moe_intermediate_size or none of them.")
if all(getattr(main_args, field) is None for field in low_level_fields):
    main_args.num_experts = derived_et["num_experts"]
    main_args.num_experts_per_tok = derived_et["num_experts_per_tok"]
    main_args.moe_intermediate_size = derived_et["moe_intermediate_size"]
else:
    explicit_low_level = {
        "num_experts": main_args.num_experts,
        "num_experts_per_tok": main_args.num_experts_per_tok,
        "moe_intermediate_size": main_args.moe_intermediate_size,
    }
    mismatched = [
        f"{field}={value} (expected {derived_et[field]})"
        for field, value in explicit_low_level.items()
        if value != derived_et[field]
    ]
    if mismatched:
        joined = ", ".join(mismatched)
        raise ValueError(f"Low-level MoE args must match ET-derived settings for this script: {joined}")

main_args.num_routed_experts = main_args.num_experts - (1 if main_args.use_shared_expert else 0)
if main_args.num_routed_experts <= 0:
    raise ValueError(
        f"num_experts must exceed shared expert count, got total={main_args.num_experts}, shared={main_args.use_shared_expert}"
    )

user_config = vars(main_args).copy()  # for logging
user_config.update({
    "first_layer_dense": main_args.first_layer_dense,
    "et_granularity": main_args.et_granularity,
    "et_expansion": main_args.et_expansion,
    "et_selection_policy": main_args.et_selection_policy,
    "et_router_activation": main_args.et_router_activation,
    "et_ema_start_steps": main_args.et_ema_start_steps,
    "et_threshold_warmup_steps": main_args.et_threshold_warmup_steps,
    "et_cutoff_ema_alpha": main_args.et_cutoff_ema_alpha,
    "et_capacity_factor": main_args.et_capacity_factor,
    "et_sync_cutoff_state": main_args.et_sync_cutoff_state,
    "et_gate_lrm": main_args.gate_lrm,
    "et_gate_optimizer": main_args.gate_optimizer,
    "et_top_moe_layers": main_args.et_top_moe_layers,
    "macro_blocks": main_args.macro_blocks,
    "macro_block_size": main_args.base_depth,
    "et_disable_mtp": main_args.disable_mtp,
    "et_disable_keyoffset": main_args.disable_keyoffset,
    "et_disable_smear": main_args.disable_smear,
    "et_disable_ws_schedule": main_args.disable_ws_schedule,
    "et_disable_value_embeds": main_args.disable_value_embeds,
    "et_untie_step": main_args.untie_step,
    "et_disable_cap_logits": main_args.disable_cap_logits,
    "et_disable_diag_metrics": main_args.disable_et_diag_metrics,
    "et_derived_num_experts": derived_et["num_experts"],
    "et_derived_routed_experts": derived_et["num_routed_experts"],
    "et_derived_expert_dim": derived_et["moe_intermediate_size"],
})


from gpt_moe_et import GPT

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
            # int32-overflow guard: the Muon Triton kernels (XXT / ba_plus_cAA) index the
            # stacked param batch with int32 strides. A single group whose total element
            # count exceeds ~2^31 (e.g. deep macro-block models with many same-shaped expert
            # weights) causes an illegal memory access / NaN. Split oversized groups into
            # chunks that stay safely below the threshold.
            numel = group_params[0].numel() if group_params else 0
            max_chunk = max(1, (1 << 30) // numel) if numel else len(group_params)
            for i in range(0, len(group_params), max_chunk):
                chunk_params = group_params[i:i + max_chunk]
                chunk_size = (len(chunk_params) + self.world_size - 1) // self.world_size
                param_groups.append(dict(params=chunk_params, chunk_size=chunk_size))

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
        
        # split after odd number step, can be overridden by ET CLI
        self.split_step = (
            main_args.untie_step
            if main_args.untie_step >= 0
            else (math.ceil(args.split_embed_frac * args.num_scheduled_iterations) | 1)
        )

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
        # Precompute MTP weights for all steps to avoid tensor allocation during training
        # Schedule: [1, 0.5, 0.25->0] -> [1, 0.5->0] -> [1]
        mtp_weights_schedule = []
        for s in range(args.num_iterations + 1):
            x = s / args.num_scheduled_iterations
            if x < 1/3:
                w = [1.0, 0.5, 0.25 * (1 - 3*x)]
            elif x < 2/3:
                w = [1.0, 0.5 * (1 - (3*x - 1))]
            else:
                w = [1.0]
            mtp_weights_schedule.append(torch.tensor(w, device=device))
        return mtp_weights_schedule

    def apply_final_ws_ext(self):
        self.ws_long = args.ws_validate_post_yarn_ext

    def get_forward_args(self):
        return ForwardScheduleConfig(
            mtp_weights = self.mtp_weights,
            ws_short = self.ws_short,
            ws_long = self.ws_long
        )
    
    def _is_active_step(self, opt, step: int):
        return (opt.odd_step_only and step%2==1) or not opt.odd_step_only

    def get_transition_steps(self):
        transition_steps = []
        ws_short, ws_long = get_ws(0, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
        for step in range(1, args.num_iterations):
            ws_short, new_ws_long = get_ws(step, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
            if new_ws_long != ws_long:
                transition_steps.append(step)
                ws_long = new_ws_long
        return transition_steps

    def advance_schedule(self, step: int):
        self.ws_short, new_ws_long = get_ws(step, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
        if new_ws_long != self.ws_long:
            self.model.yarn.apply(self.ws_long, new_ws_long)
            self.model.yarn_paired_head.apply(self.ws_long, new_ws_long)

        new_batch_size = get_bs(step, args.dynamic_batch, args.train_bs_extension, args.num_scheduled_iterations, args.train_bs_schedule)
        if new_batch_size != self.batch_size:
            self.train_loader_send_args = (new_batch_size, args.train_max_seq_len, grad_accum_steps)
        else:
            self.train_loader_send_args = None

        self.ws_long = new_ws_long
        self.mtp_weights = self.mtp_weights_schedule[step]
    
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

    def _replay_yarn_to_step(self, step: int):
        """Replay YaRN window transitions from base up to `step` so a resumed run
        starts with the same rotary frequencies / attn_scale as a non-resumed run."""
        self.model.yarn.reset()
        self.model.yarn_paired_head.reset()
        self.ws_short, self.ws_long = get_ws(0, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
        for transition_step in self.get_transition_steps():
            if transition_step > step:
                break
            _, new_ws_long = get_ws(transition_step, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
            if new_ws_long != self.ws_long:
                self.model.yarn.apply(self.ws_long, new_ws_long)
                self.model.yarn_paired_head.apply(self.ws_long, new_ws_long)
                self.ws_long = new_ws_long
        # Ensure exact state for the resume step (handles extension phase).
        target_short, target_long = get_ws(step, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
        if target_long != self.ws_long:
            self.model.yarn.apply(self.ws_long, target_long)
            self.model.yarn_paired_head.apply(self.ws_long, target_long)
        self.ws_short, self.ws_long = target_short, target_long
        print0(
            f"Replayed YaRN up to step {step}: ws_long={self.ws_long}, "
            f"attn_scale={self.model.yarn.attn_scale:.6f}",
            console=True,
        )

    def reset(self, state=None):
        if state is not None:
            for opt, opt_state in zip(self.optimizers, state):
                opt.should_sync = False
                opt.load_state_dict(opt_state)

        # muon momentum buffers not in state dict
        self.muon_opt.reset()
        resume_step = getattr(main_args, "resume_from_step", -1)
        if self.split_step <= 0:
            if resume_step == -1:
                self.adam_opt.copy_lm_to_embed()
            self.model.split_embed = True
        elif resume_step >= self.split_step:
            self.model.split_embed = True
        else:
            self.model.split_embed = False

        # Restore window schedule / YaRN state for the resume step.
        if resume_step > 0:
            self._replay_yarn_to_step(resume_step)
        else:
            self.ws_short, self.ws_long = get_ws(0, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
            self.model.yarn.reset()
            self.model.yarn_paired_head.reset()

        self.batch_size = get_bs(
            resume_step if resume_step > 0 else 0,
            args.dynamic_batch,
            args.train_bs_extension,
            args.num_scheduled_iterations,
            args.train_bs_schedule,
        )

    def get_state(self):
        return [copy.deepcopy(opt.state_dict()) for opt in self.optimizers]

# -----------------------------------------------------------------------------
# int main

@dataclass
class Hyperparameters:
    # data
    train_files: str = "data/fineweb10B/fineweb_train_*.bin" # input .bin to train on
    val_files: str = "data/fineweb10B/fineweb_val_*.bin" # input .bin to eval validation loss on
    val_tokens: int = main_args.eval_tokens # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    # batch sizes
    train_bs_schedule: tuple = main_args.total_batch_size
    dynamic_batch: bool = type(train_bs_schedule) != int 
    train_bs_extension: int = 32 * 2048 * 8
    train_max_seq_len: int = main_args.max_seq_len
    val_batch_size: int = 4 * 64 * 1024 * 8
    # optimization 
    num_scheduled_iterations: int = main_args.num_iterations  # number of steps to complete lr and ws schedule
    num_extension_iterations: int = 0  # number of steps to continue training at final lr and ws
    num_iterations: int = num_scheduled_iterations + num_extension_iterations
    cooldown_frac: float = main_args.warmdown_ratio  # fraction of num_scheduled_iterations spent cooling down the learning rate
    warmup_steps: int = main_args.warmup_steps  # number of iterations spent ramping the learning rate up (0 = disabled)
    split_embed_frac: float = 2/3  # fraction of training when embeddings split from lm_head
    # evaluation and logging
    run_id: str = f"{uuid.uuid4()}"
    val_loss_every: int = main_args.eval_every  # every how many steps to evaluate val loss? 0 for only at the end
    save_checkpoint: bool = False
    # attention masking
    block_size: int = 128
    ws_schedule: tuple = (3, 7, 11)
    ws_final: int = 13 # increase final validation ws, used for YaRN extension and short window size @classiclarryd
    ws_validate_post_yarn_ext: int = 20 # extend long windows out even further after applying YaRN

args = Hyperparameters()

data_path = os.environ.get("DATA_PATH", ".")
args.train_files = os.path.join(data_path, args.train_files)
args.val_files = os.path.join(data_path, args.val_files)

base_dir = get_base_dir()

# torchrun sets these env variables
rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
assert 8 % world_size == 0, "world_size must be a divisor of 8"
#grad_accum_steps = 8 // world_size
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
    os.makedirs("logs", exist_ok=True)
    logfile = f"logs/{run_id}.txt"
    print(logfile)
def print0(s, console=False):
    if master_process:
        with open(logfile, "a") as f:
            if console:
                print(s)
            print(s, file=f)


et_disable_diag_metrics = main_args.disable_et_diag_metrics
lit_experiment = None
if master_process and not et_disable_diag_metrics:
    try:
        import litlogger

        lit_name = main_args.model_tag if main_args.model_tag else f"d{main_args.depth}"
        lit_experiment = litlogger.init(
            name=lit_name,
            metadata={"run_id": run_id, "mode": "moe_et"},
            print_url=False,
            verbose=False,
        )
        print0(f"litlogger enabled: name={lit_name}", console=True)
    except Exception as e:
        lit_experiment = None
        print0(f"litlogger init failed: {e}", console=True)

et_usage_window = deque(maxlen=20)
et_prev_trace_counts = None


# tokenizer
tokenizer = get_tokenizer(main_args.tokenizer_from)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}", console = True)
if main_args.vocab_size != vocab_size:
    print0(
        f"Overriding --vocab_size {main_args.vocab_size:,} with tokenizer vocab size {vocab_size:,}",
        console = True,
    )
    main_args.vocab_size = vocab_size

# Model kwargs are derived from the desired depth of the model
print0(f"num_layers: {main_args.depth}", console = True)
print0(f"model_dim: {main_args.model_dim}", console = True)
print0(f"num_heads: {main_args.num_heads}", console = True)

# figure out the needed gradient accumulation to reach the desired total batch size
tokens_per_fwdbwd = main_args.device_bs * main_args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * world_size # total tokens per iteration for all ranks
assert main_args.total_batch_size % world_tokens_per_fwdbwd == 0
grad_accum_steps = main_args.total_batch_size // world_tokens_per_fwdbwd 
print0(f"Tokens / micro-batch / rank: {main_args.device_bs} x {main_args.max_seq_len} = {tokens_per_fwdbwd:,}", console = True)
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}", console = True)
print0(f"Total batch size {main_args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}", console = True)

# begin by printing this file (the Python code)
print0(code)
print0("="*100)
# log information about the hardware/software environment this is running on
print0(f"Running Python {sys.version}")
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}")
print0(f"Running Triton version {triton.__version__}")

def nvidia_smi():
    import subprocess  # avoid top level import
    return subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout
print0(nvidia_smi())
print0("="*100)

config = dict(
    vocab_size = main_args.vocab_size,
    num_layers = main_args.depth,
    num_heads = main_args.num_heads,
    head_dim = main_args.head_dim,
    hidden_size = main_args.model_dim,
    num_experts = main_args.num_experts,
    num_experts_per_tok = main_args.num_experts_per_tok,
    moe_intermediate_size = main_args.moe_intermediate_size,
    norm_topk_prob = True,
    seq_len = main_args.max_seq_len,
    router_aux_loss_coef = 0.001,
    output_router_logits = True,
    block_size = args.block_size, 
    use_aux_loss = main_args.use_aux_loss,
    use_shared_expert = main_args.use_shared_expert,
    use_paired_head = main_args.paired_heads,
    max_seq_len = args.val_batch_size // (grad_accum_steps * world_size),
    moe_max_tokens = main_args.device_bs * main_args.max_seq_len,
    moe_capacity_factor = 1.25,
    first_layer_dense = main_args.first_layer_dense,
    et_granularity = main_args.et_granularity,
    et_expansion = main_args.et_expansion,
    et_selection_policy = main_args.et_selection_policy,
    et_router_activation = main_args.et_router_activation,
    et_ema_start_steps = main_args.et_ema_start_steps,
    et_threshold_warmup_steps = main_args.et_threshold_warmup_steps,
    et_cutoff_ema_alpha = main_args.et_cutoff_ema_alpha,
    et_capacity_factor = main_args.et_capacity_factor,
    et_sync_cutoff_state = main_args.et_sync_cutoff_state,
    et_gate_lrm = main_args.gate_lrm,
    et_gate_optimizer = main_args.gate_optimizer,
    et_top_moe_layers = main_args.et_top_moe_layers,
    macro_blocks = main_args.macro_blocks,
    macro_block_size = main_args.base_depth,
    et_disable_mtp = main_args.disable_mtp,
    et_disable_keyoffset = main_args.disable_keyoffset,
    et_disable_smear = main_args.disable_smear,
    et_disable_ws_schedule = main_args.disable_ws_schedule,
    et_disable_value_embeds = main_args.disable_value_embeds,
    et_untie_step = main_args.untie_step,
    et_disable_cap_logits = main_args.disable_cap_logits,
    et_disable_diag_metrics = main_args.disable_et_diag_metrics)

from types import SimpleNamespace
config = SimpleNamespace(**config)

model: nn.Module = GPT(
    vocab_size = main_args.vocab_size,
    num_layers = main_args.depth,
    num_heads = main_args.num_heads,
    head_dim = main_args.head_dim,
    model_dim = main_args.model_dim,
    seq_len = main_args.max_seq_len,
    num_experts = main_args.num_experts,
    num_experts_per_tok = main_args.num_experts_per_tok,
    use_paired_head = main_args.paired_heads,
    block_size = args.block_size,
    world_size = world_size,
    device = device, 
    config = config, 
    max_seq_len = args.val_batch_size // (grad_accum_steps * world_size)
).cuda()

# debug: какие параметры не имеют label?
missing = [(name, tuple(param.shape)) for name, param in model.named_parameters() if getattr(param, "label", None) is None]
print0(f">>> MISSING LABELS COUNT: {len(missing)}", console = True)
for name, shape in missing:
    print0(f"{name}, {shape}", console = True)

for m in model.modules():
    if isinstance(m, (nn.Embedding, nn.Linear)):
        m.weight.data = m.weight.data.bfloat16()
model.attn_gate_bank.data = model.attn_gate_bank.data.bfloat16()
model.ve_gate_bank.data = model.ve_gate_bank.data.bfloat16()

for param in model.parameters():
    dist.broadcast(param.detach(), 0)

# dir 
model_tag = main_args.model_tag
base_dir = get_base_dir()
output_dirname = model_tag if model_tag else f"d{main_args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)

resuming = main_args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {main_args.resume_from_step}", console = True)
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, main_args.resume_from_step, device, load_optimizer=True, rank=rank)
    model.load_state_dict(model_data, strict=True)
    del model_data # free up this memory after the copy

# grad
grad_clip_enabled = main_args.grad_clip > 0.0

orig_model = model
et_selection_policy = getattr(config, "et_selection_policy", "topk")
et_ema_start_steps = getattr(config, "et_ema_start_steps", 0)
et_threshold_warmup_steps = getattr(config, "et_threshold_warmup_steps", -1)
et_sync_cutoff_state = getattr(config, "et_sync_cutoff_state", True)
initial_et_mode = et_selection_policy
if resuming and et_threshold_warmup_steps >= 0 and main_args.resume_from_step >= et_threshold_warmup_steps:
    initial_et_mode = "threshold"
if hasattr(orig_model, "set_moe_routing_mode"):
    orig_model.set_moe_routing_mode(initial_et_mode)
num_params = sum(p.numel() for p in model.parameters())
total_tokens = main_args.total_batch_size * main_args.num_iterations

print0(f"Number of parameters: {num_params:,}", console = True)
print0(f"Number of iterations: {main_args.num_iterations:,}", console = True)
print0(f"Total number of training tokens: {total_tokens:,}", console = True)
print0(f"Tokens : Params ratio: {main_args.total_batch_size * main_args.num_iterations / num_params:.2f}", console = True) # Chinchilla is ~20

# Pre-aggregate routed-expert params per layer so we print one line per layer
# instead of 2 * num_routed_experts lines, inlined where the experts appear.
_expert_agg: dict[str, dict] = {}
_expert_count: dict[str, int] = {}
for name, param in model.named_parameters():
    if ".moe.experts." in name:
        layer_key = name.split(".moe.experts.")[0] + ".moe.experts"
        agg = _expert_agg.setdefault(layer_key, {"params": 0, "w1_shape": None})
        agg["params"] += param.numel()
        if agg["w1_shape"] is None and name.endswith(".weight1"):
            agg["w1_shape"] = tuple(param.shape)
        if name.endswith(".weight1"):
            _expert_count[layer_key] = _expert_count.get(layer_key, 0) + 1
_printed_expert_layers: set[str] = set()
for name, param in model.named_parameters():
    if ".moe.experts." in name:
        layer_key = name.split(".moe.experts.")[0] + ".moe.experts"
        if layer_key in _printed_expert_layers:
            continue
        _printed_expert_layers.add(layer_key)
        n_exp = _expert_count.get(layer_key, 0)
        w1_shape = _expert_agg[layer_key]["w1_shape"]
        shape = torch.Size([n_exp, *w1_shape]) if w1_shape is not None else param.shape
        print0(f"{layer_key:40} | shape: {shape} | params: {_expert_agg[layer_key]['params']}", console = True)
        continue
    print0(f"{name:40} | shape: {param.shape} | params: {param.numel()}", console = True)


compile_fullgraph = should_compile_model_fullgraph()
compile_scope = get_compile_scope()
if compile_scope == "model":
    print0(f"torch.compile scope=model fullgraph={compile_fullgraph}", console=True)
    model: nn.Module = torch.compile(model, dynamic=compile_dynamic, fullgraph=compile_fullgraph)
elif compile_scope == "non_attn":
    compiled_modules = compile_non_attention_modules(model)
    print0(
        f"torch.compile scope=non_attn compiled_modules={compiled_modules} fullgraph=True",
        console=True,
    )
else:
    print0("torch.compile scope=off", console=True)

training_manager = TrainingManager(model)

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
tokens_dir = os.path.join(base_dir, "tokenized_data")
bs_val = args.train_bs_schedule[0] if args.dynamic_batch else args.train_bs_schedule # select first if dynamic batch

dataloader_resume_state_dict = None if main_args.resume_from_step == -1 else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state(main_args.device_bs, main_args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict, tokenizer_from=main_args.tokenizer_from)
build_val_loader = lambda: tokenizing_distributed_data_loader(main_args.device_bs, main_args.max_seq_len, split="val", device=device, tokenizer_from=main_args.tokenizer_from)

########################################
#            Warmup kernels            #
########################################
print0("Compiling model and warming up kernels (~7 minutes on first execution)", console=True)
# Warmup the training kernels, then re-initialize the state so we aren't cheating
initial_state = dict(model=copy.deepcopy(model.state_dict()),
                     optimizers=training_manager.get_state()) # save the initial state

transition_steps = training_manager.get_transition_steps()


# first few steps plus transitions
warmup_steps = sorted(
    {0,}
    | set(s + offset for s in transition_steps for offset in [0] if s + offset >= 0)
    | ({et_threshold_warmup_steps} if et_threshold_warmup_steps >= 0 else set())
) 
print0(f"Sampling steps {warmup_steps} for warmup", console=True)

for step in warmup_steps:
    if hasattr(orig_model, "set_moe_routing_mode"):
        warmup_mode = "threshold" if et_threshold_warmup_steps >= 0 and step >= et_threshold_warmup_steps else et_selection_policy
        orig_model.set_moe_routing_mode(warmup_mode)
    training_manager.advance_schedule(step)  
    model.eval()  
    val_loader = build_val_loader()
    with torch.no_grad():
        #inputs, targets, cum_seqlens = next(val_loader)
        inputs_val, targets_val = next(val_loader)
        B_val, T_val = inputs_val.shape
        cum_seqlens_val = torch.arange(0, B_val*T_val + 1, T_val, device=inputs_val.device, dtype=torch.int32)
        model(inputs_val.view(-1), targets_val.view(-1), cum_seqlens_val, training_manager.get_forward_args())
    model.train()
    for idx in range(grad_accum_steps):
        # enable gradient sync for the DistAdam optimizers on the last iteration before we step them
        if idx == grad_accum_steps - 1:
            training_manager.activate_hooks(step)

        inputs, targets, dataloader_state_dict = next(train_loader)
        B, T = inputs.shape
        cum_seqlens = torch.arange(0, B*T + 1, T, device=inputs.device, dtype=torch.int32)
        loss, aux = model(inputs.view(-1), targets.view(-1), cum_seqlens, training_manager.get_forward_args()) 
        
        (loss / grad_accum_steps).backward() #cum_seqlen = inputs.size(1)

    # gradient clipping
    if grad_clip_enabled:
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), main_args.grad_clip)
        grad_norm = grad_norm_tensor.item() # GPU tensor -> CPU float (note: cpu-gpu sync point)

    # step
    lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac, args.warmup_steps)
    training_manager.step_optimizers(step, lrm)
    if hasattr(orig_model, "step_complete"):
        orig_model.step_complete(
            step=step,
            ema_start_steps=et_ema_start_steps,
            threshold_warmup_steps=et_threshold_warmup_steps if et_sync_cutoff_state else -1,
        )

print0("Resetting Model", console=True)
model.zero_grad(set_to_none=True)
model.load_state_dict(initial_state["model"])
training_manager.reset(initial_state["optimizers"])
del val_loader, train_loader, initial_state
if hasattr(orig_model, "set_moe_routing_mode"):
    orig_model.set_moe_routing_mode(initial_et_mode)
if hasattr(orig_model, "reset_step_diagnostic_metrics"):
    orig_model.reset_step_diagnostic_metrics()
et_usage_window.clear()
et_prev_trace_counts = None
model.train()


########################################
#        Training and validation       #
########################################

if resuming:
    for opt, dat in zip(training_manager.optimizers, optimizer_data):
        opt.load_state_dict(dat)
    del optimizer_data # free up the memory

train_loader = tokenizing_distributed_data_loader_with_state(main_args.device_bs, main_args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict, tokenizer_from=main_args.tokenizer_from)
inputs, targets, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data
B, T = inputs.shape
cum_seqlens = torch.arange(0, B*T + 1, T, device=inputs.device, dtype=torch.int32)

gc.collect()

if not resuming:
    start_step = 0
    smooth_train_loss = 0 # EMA of training loss
    approx_training_time_ms = 0 # total wall-clock time of training
else:
    start_step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    approx_training_time_ms = loop_state["total_training_time"]

if grad_clip_enabled:
    grad_norm = 0.0

ET_DIAG_KEYS = [
    "starvation_rate",
    "capacity_overflow_rate",
    "capacity_underflow_rate",
    "tokens_with_no_expert",
    "tokens_with_1_expert",
    "tokens_with_2+_experts",
    "cutoff_abs_deviation",
    "router_logits_std",
    "gate_std",
]


def _zero_et_diag_metrics():
    return {k: 0.0 for k in ET_DIAG_KEYS}


def _collect_routed_moes(model):
    moes = []
    for block in model.blocks:
        moe = getattr(block, "moe", None)
        if moe is not None and getattr(moe, "is_routed_moe", False):
            moes.append(moe)
    return moes


def _collect_layer_diag_metrics(model):
    metrics = _zero_et_diag_metrics()
    pop_fn = getattr(model, "pop_step_diagnostic_metrics", None)
    if callable(pop_fn):
        popped = pop_fn()
        for key in ET_DIAG_KEYS:
            metrics[key] = float(popped.get(key, 0.0))

    if dist.is_initialized():
        device = next(model.parameters()).device
        vals = torch.tensor([metrics[k] for k in ET_DIAG_KEYS], device=device, dtype=torch.float32)
        dist.all_reduce(vals, op=dist.ReduceOp.SUM)
        vals.div_(dist.get_world_size())
        for idx, key in enumerate(ET_DIAG_KEYS):
            metrics[key] = float(vals[idx].item())

    return metrics


def _collect_windowed_expert_usage(model):
    global et_prev_trace_counts

    moes = _collect_routed_moes(model)
    if not moes:
        return []

    device = next(model.parameters()).device
    local_counts = torch.stack([moe.trace_cum.to(device=device) for moe in moes], dim=0)

    if dist.is_initialized():
        dist.all_reduce(local_counts, op=dist.ReduceOp.SUM)

    if et_prev_trace_counts is None or et_prev_trace_counts.shape != local_counts.shape:
        et_prev_trace_counts = local_counts.clone()
        step_counts = torch.zeros_like(local_counts)
    else:
        step_counts = local_counts - et_prev_trace_counts
        step_counts.clamp_(min=0)
        et_prev_trace_counts = local_counts.clone()

    per_layer_totals = step_counts.sum(dim=1, keepdim=True).float()
    per_layer_pct = torch.zeros_like(step_counts, dtype=torch.float32)
    valid = per_layer_totals.squeeze(1) > 0
    if valid.any():
        per_layer_pct[valid] = step_counts[valid].float() * (100.0 / per_layer_totals[valid])

    step_pct = per_layer_pct.mean(dim=0)
    et_usage_window.append(step_pct.cpu())
    if len(et_usage_window) == 0:
        return [float(x) for x in step_pct.cpu().tolist()]

    usage_window = torch.stack(list(et_usage_window), dim=0).mean(dim=0)
    return [float(x) for x in usage_window.tolist()]


def _collect_grad_norms_by_expert(model):
    moes = _collect_routed_moes(model)
    if not moes:
        return [], []

    device = next(model.parameters()).device
    num_routed = moes[0].num_routed_experts
    num_experts = moes[0].num_experts
    zero = torch.zeros((), device=device, dtype=torch.float32)

    router_sum = torch.zeros(num_routed, device=device, dtype=torch.float32)
    expert_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)

    layer_count = 0
    for moe in moes:
        layer_count += 1

        router_grad = moe.router.weight.grad
        if router_grad is not None:
            router_sum.add_(router_grad.detach().float().norm(dim=1))

        for expert_idx, expert in enumerate(moe.experts):
            g1 = expert.weight1.grad
            g2 = expert.weight2.grad
            n1 = g1.detach().float().norm() if g1 is not None else zero
            n2 = g2.detach().float().norm() if g2 is not None else zero
            expert_sum[expert_idx].add_(torch.sqrt(n1 * n1 + n2 * n2))

        if moe.use_shared_expert and moe.shared_expert is not None:
            g1 = moe.shared_expert.weight1.grad
            g2 = moe.shared_expert.weight2.grad
            n1 = g1.detach().float().norm() if g1 is not None else zero
            n2 = g2.detach().float().norm() if g2 is not None else zero
            expert_sum[moe.num_routed_experts].add_(torch.sqrt(n1 * n1 + n2 * n2))

    denom = float(max(1, layer_count))
    router_avg = router_sum / denom
    expert_avg = expert_sum / denom

    if dist.is_initialized():
        dist.all_reduce(router_avg, op=dist.ReduceOp.SUM)
        dist.all_reduce(expert_avg, op=dist.ReduceOp.SUM)
        router_avg.div_(dist.get_world_size())
        expert_avg.div_(dist.get_world_size())

    return [float(x) for x in router_avg.cpu().tolist()], [float(x) for x in expert_avg.cpu().tolist()]


def collect_et_diag_metrics(model):
    if et_disable_diag_metrics:
        return _zero_et_diag_metrics(), [], [], []

    layer_diag = _collect_layer_diag_metrics(model)
    router_grad, expert_grad = _collect_grad_norms_by_expert(model)
    usage_window = _collect_windowed_expert_usage(model)

    return layer_diag, router_grad, expert_grad, usage_window


def _mean_or_zero(values):
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def log_et_diag_metrics(step, layer_diag, router_grad, expert_grad, usage_window, console=False):
    if et_disable_diag_metrics:
        return

    if master_process and console:
        print0(
            f"ET diag | starvation:{layer_diag['starvation_rate']:.4f} | "
            f"cap_over:{layer_diag['capacity_overflow_rate']:.4f} | "
            f"cap_under:{layer_diag['capacity_underflow_rate']:.4f} | "
            f"no_exp:{layer_diag['tokens_with_no_expert']:.4f} | "
            f"1_exp:{layer_diag['tokens_with_1_expert']:.4f} | "
            f"2p_exp:{layer_diag['tokens_with_2+_experts']:.4f} | "
            f"cutoff_dev:{layer_diag['cutoff_abs_deviation']:.4f} | "
            f"router_std:{layer_diag['router_logits_std']:.4f} | "
            f"gate_std:{layer_diag['gate_std']:.4f} | "
            f"router_gn_mean:{_mean_or_zero(router_grad):.4f} | "
            f"expert_gn_mean:{_mean_or_zero(expert_grad):.4f}",
            console=True,
        )
        if usage_window:
            pct_str = ", ".join(f"{i}:{p:.2f}%" for i, p in enumerate(usage_window))
            print0(f"Expert usage w20 %: {pct_str}", console=True)

    if master_process and lit_experiment is not None:
        metrics = {
            "moe_diag_starvation_rate": float(layer_diag.get("starvation_rate", 0.0)),
            "moe_diag_capacity_overflow_rate": float(layer_diag.get("capacity_overflow_rate", 0.0)),
            "moe_diag_capacity_underflow_rate": float(layer_diag.get("capacity_underflow_rate", 0.0)),
            "moe_diag_tokens_with_no_expert": float(layer_diag.get("tokens_with_no_expert", 0.0)),
            "moe_diag_tokens_with_1_expert": float(layer_diag.get("tokens_with_1_expert", 0.0)),
            "moe_diag_tokens_with_2p_experts": float(layer_diag.get("tokens_with_2+_experts", 0.0)),
            "moe_diag_cutoff_abs_deviation": float(layer_diag.get("cutoff_abs_deviation", 0.0)),
            "moe_diag_router_logits_std": float(layer_diag.get("router_logits_std", 0.0)),
            "moe_diag_gate_std": float(layer_diag.get("gate_std", 0.0)),
            "moe_diag_router_grad_norm_mean": _mean_or_zero(router_grad),
            "moe_diag_expert_grad_norm_mean": _mean_or_zero(expert_grad),
        }

        for idx, value in enumerate(router_grad):
            metrics[f"moe_diag_router_grad_norm_e{idx}"] = float(value)
        for idx, value in enumerate(expert_grad):
            metrics[f"moe_diag_expert_grad_norm_e{idx}"] = float(value)
        for idx, value in enumerate(usage_window):
            metrics[f"moe_diag_expert_usage_w20_e{idx}"] = float(value)

        try:
            lit_experiment.log_metrics(metrics, step=step)
        except Exception as e:
            print0(f"litlogger log_metrics failed: {e}", console=True)
    
# begin training
train_steps = args.num_iterations

for step in range(start_step, train_steps + 1):
    last_step = (step == train_steps)
    training_manager.advance_schedule(step)
    if hasattr(orig_model, "set_moe_routing_mode") and et_selection_policy == "topk" and et_threshold_warmup_steps >= 0 and step == et_threshold_warmup_steps:
        cutoff_stats = None
        for block in orig_model.blocks:
            if hasattr(block.moe, "cutoff_ema"):
                cutoff_stats = (block.moe.cutoff_ema.mean().item(), block.moe.cutoff_ema.max().item())
                break
        if cutoff_stats is not None:
            print0(f"ET cutoff_ema mean:{cutoff_stats[0]:.4f} max:{cutoff_stats[1]:.4f}", console=True)
        orig_model.set_moe_routing_mode("threshold")
        print0(f"Switched ET routing to threshold at step {step}", console=True)
        
    # --------------- VALIDATION SECTION -----------------
    if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
        if last_step:
            training_manager.apply_final_ws_ext()
        
        model.eval()
        assert args.val_tokens % args.val_batch_size == 0
        val_steps = grad_accum_steps * args.val_tokens // args.val_batch_size
        #val_loader = distributed_data_generator(args.val_files, args.val_batch_size, -1, grad_accum_steps=grad_accum_steps, align_to_bos=False)
        val_loader = build_val_loader()
        val_loss = 0
        with torch.no_grad():
            for _ in range(val_steps):
                inputs_val, targets_val = next(val_loader)
                B_val, T_val = inputs_val.shape
                cum_seqlens_val = torch.arange(0, B_val*T_val + 1, T_val, device=inputs_val.device, dtype=torch.int32)
                val_loss_curr, _ = model(inputs_val.view(-1), targets_val.view(-1), cum_seqlens_val, training_manager.get_forward_args())
                val_loss += val_loss_curr

        val_loss /= val_steps
        del val_loader
        dist.reduce(val_loss, 0, op=dist.ReduceOp.AVG)
        print0(f"step:{step}/{train_steps} val_loss:{val_loss:.4f}", console=True)
        if master_process and lit_experiment is not None:
            try:
                lit_experiment.log_metrics({"val_loss": float(val_loss.item())}, step=step)
            except Exception as e:
                print0(f"litlogger val_loss log failed: {e}", console=True)
        model.train()

    # --------------- TRAINING SECTION -----------------
    # start the clock
    torch.cuda.synchronize()
    t0 = time.time()

    sum_loss_numer = 0.0
    sum_effective_preds = 0.0
    aux_loss = 0

    for idx in range(grad_accum_steps):
        # enable gradient sync for the DistAdam optimizers on the last iteration before we step them
        if idx == grad_accum_steps - 1:
            training_manager.activate_hooks(step)

        loss, aux = model(inputs.view(-1), targets.view(-1), cum_seqlens, training_manager.get_forward_args())
        aux_loss += aux

        # train loss with mtp
        n_predict = training_manager.mtp_weights.size(0)
        targets_flat = targets.view(-1)

        # effective number of predictions per position
        eff_per_pos = torch.zeros(T, device=targets.device)
        for k in range(n_predict):
            eff_per_pos[:T-k] += training_manager.mtp_weights[k]  # only valid positions

        # batch
        effective_count = (eff_per_pos.sum() * B).item()  # число “weighted predictions”
        sum_loss_numer += loss.detach().item()
        sum_effective_preds += effective_count

        # backward
        loss = loss / grad_accum_steps 
        loss.backward()

        # preparing next batch
        inputs, targets, dataloader_state_dict = next(train_loader)
        B, T = inputs.shape
        cum_seqlens = torch.arange(0, B*T + 1, T, device=inputs.device, dtype=torch.int32)

    train_loss = sum_loss_numer / max(1.0, sum_effective_preds)
    aux_loss /= grad_accum_steps

    # gradient clipping
    if grad_clip_enabled:
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), main_args.grad_clip)
        grad_norm = grad_norm_tensor.item() # GPU tensor -> CPU float (note: cpu-gpu sync point)

    et_diag_layer_metrics, et_diag_router_grad, et_diag_expert_grad, et_diag_usage_window = collect_et_diag_metrics(orig_model)

    # steps
    lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac, args.warmup_steps)
    training_manager.step_optimizers(step, lrm)
    if hasattr(orig_model, "step_complete"):
        orig_model.step_complete(
            step=step,
            ema_start_steps=et_ema_start_steps,
            threshold_warmup_steps=et_threshold_warmup_steps if et_sync_cutoff_state else -1,
        )

    if step < 3:
        _nan_params = [n for n, p in orig_model.named_parameters() if not torch.isfinite(p).all()]
        if _nan_params:
            print0(f"NaN after step {step} in params: {_nan_params[:5]} (total {len(_nan_params)})", console=True)
        _inf_grads = [n for n, p in orig_model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        if _inf_grads:
            print0(f"non-finite grad at step {step}: {_inf_grads[:5]} (total {len(_inf_grads)})", console=True)
        _gn = grad_norm if grad_clip_enabled else -1.0
        print0(f"step {step} raw_train_loss={train_loss:.6f} grad_norm={_gn:.4f} lrm={lrm:.4f}", console=True)
    
    # time
    torch.cuda.synchronize()
    t1 = time.time()
    dt = t1 - t0

    # logging
    approx_training_time_ms += 1000 * dt
    step_avg_ms = approx_training_time_ms / (step + 1)

    # ema loss
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA

    # tok per sec + grad acc
    tok_per_sec = int(main_args.total_batch_size / dt)

    print_grad_norm = f" grad norm: {grad_norm:.4f} |" if grad_clip_enabled else ""

    if main_args.print_logs == 'simple':
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time_ms:.0f}ms "
               f"step_avg:{step_avg_ms:.2f}ms", console=True)
    else:
        pct_done = 100 * step / main_args.num_iterations
        aux_str = f"aux_loss: {aux_loss:.4f} | " if main_args.use_aux_loss else ""
        
        print0(
            f"step: {step:05d}/{main_args.num_iterations:05d} "
            f"({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"{aux_str}"
            f"{print_grad_norm} lrm: {lrm:.2f} | "
            f"tok/sec: {tok_per_sec:,} | "
            f"step_avg: {step_avg_ms:.2f}ms | "
            f"total time: {approx_training_time_ms/1000/60:.2f}m",
            console=True
        )

    log_et_diag_metrics(
        step,
        et_diag_layer_metrics,
        et_diag_router_grad,
        et_diag_expert_grad,
        et_diag_usage_window,
        console=(main_args.print_logs != 'simple'),
    )

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    if last_step or (step > 0 and step != main_args.resume_from_step and main_args.save_every > 0 and step % main_args.save_every == 0):
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            [opt.state_dict() for opt in training_manager.optimizers], # optimizer states
            { # metadata saved as json
                "step": step,
                "val_loss": val_loss, # loss at last step
                "model_config": config,
                "user_config": user_config, # inputs to the training script
                "device_batch_size": main_args.device_bs,
                "max_seq_len": main_args.max_seq_len,
                "dataloader_state_dict": dataloader_state_dict,
                "num_scheduled": args.num_scheduled_iterations,
                "ws_schedule": args.ws_schedule,
                "ws_final": args.ws_final,
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": approx_training_time_ms,
                },
            },
            rank=rank,
        )

print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
       f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
if master_process and lit_experiment is not None:
    try:
        lit_experiment.finalize()
    except Exception as e:
        print0(f"litlogger finalize failed: {e}", console=True)
dist.destroy_process_group()
