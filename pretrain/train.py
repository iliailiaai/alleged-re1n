"""Pretraining entrypoint for the Expert-Thresholding (ET) MoE GPT model."""

import argparse
import copy
import gc
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch._dynamo as dynamo
import torch._functorch.config as functorch_config
import torch.distributed as dist
import triton
from torch import nn

from data.dataloader import (
    tokenizing_distributed_data_loader,
    tokenizing_distributed_data_loader_with_state,
)
from model.gpt import GPT
from pretrain.diagnostics import (
    ETDiagnosticsTracker,
    compute_mfu,
    detect_gpu_peak_tflops,
    estimate_active_flops_per_token,
)
from tokenizer import get_tokenizer
from training import fp8 as _fp8_ops  # noqa: F401 - registers nanogpt::mm custom ops
from training.checkpointing import AsyncCheckpointSaver, load_checkpoint, prune_checkpoints, save_checkpoint
from training.compile import (
    compile_non_attention_modules,
    get_compile_scope,
    should_compile_model_fullgraph,
    str2bool,
)
from training.distributed import (
    ReplicatedGradientAccumulator,
    accumulation_steps,
    capture_pending_gradients,
    restore_pending_gradients,
)
from training.kernels import default_muon_kernels
from training.optimizers import DistAdam, NorMuon
from training.runtime import get_base_dir
from training.schedulers import (
    ForwardScheduleConfig,
    get_bs,
    get_lrm,
    get_muon_momentum,
    get_ws,
)

dynamo.config.recompile_limit = 64
compile_dynamic = False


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


def build_arg_parser() -> argparse.ArgumentParser:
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
        "--ws_schedule",
        type=str,
        default="11,11,11",
        help="comma-separated long-window schedule in 128-token blocks (default: 11,11,11 -> (5,11) then (6,13) at ws_final)",
    )
    parser.add_argument(
        "--ws_final",
        type=int,
        default=13,
        help="final long-window size in 128-token blocks applied at step >= num_scheduled (default: 13 -> (6,13))",
    )
    parser.add_argument(
        "--attn_scale_init",
        type=float,
        default=None,
        help="initial QK-norm attention scale (default: 0.12 when starting ws >= 11, else 0.10)",
    )
    parser.add_argument(
        "--attn_pattern",
        choices=["default", "4:1"],
        default="4:1",
        help="per-layer attention window pattern ('4:1': 4 local : 1 full causal [default]; 'default': legacy short/long schedule)",
    )
    parser.add_argument(
        "--attn_local_window",
        type=int,
        default=1024,
        help="local sliding window size in tokens used when --attn_pattern 4:1 is enabled (default: 1024)",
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
    parser.add_argument("--total_batch_size", type=int, default=(32 * 2048 * 8), help="total batch size in tokens") #524288 #(8 * 2048 * 8, 16 * 2048 * 8, 24 * 2048 * 8)
    parser.add_argument("--device_bs", type=int, default=16, help="batch size stack")
    #parser.add_argument("--warmup_ratio", type=float, default=0.0, help="ratio of iterations for LR warmup") #0
    parser.add_argument("--warmup_steps", type=int, default=0, help="number of iterations for LR warmup (0 = disabled)")
    parser.add_argument("--warmdown_ratio", type=float, default=0.3, help="ratio of iterations for LR warmdown") #0.4
    parser.add_argument("--lr_bridge_start_step", type=int, default=-1, help="optional step at which to smoothly bridge lrm down to --lr_bridge_target_lrm (-1 = disabled)")
    parser.add_argument("--lr_bridge_steps", type=int, default=0, help="number of steps for linear lrm bridge ramp before re-anchored decay")
    parser.add_argument("--lr_bridge_target_lrm", type=float, default=None, help="target lrm at the end of the bridge ramp (e.g. 0.50)")
    parser.add_argument("--lr_final_lrm", type=float, default=None, help="final lrm at num_scheduled_iterations after bridge ramp (default: 0.1 * lr_bridge_target_lrm)")
    parser.add_argument("--adam_lr", type=float, default=0.0045, help="base LR for Adam optimizer groups")
    parser.add_argument("--resume_from_step", type=int, default=-1, help="resume training from this step (-1 = disable)")
    parser.add_argument("--grad_clip", type=float, default=0.0, help="gradient clipping, disabled = 0.0")
    # Evaluation
    parser.add_argument("--eval_every", type=int, default=125, help="evaluate val bpb every N steps (-1 = disable)")
    parser.add_argument("--eval_tokens", type=int, default=20 * 524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--val_snapshot", type=str, default=None, help="directory containing a fixed validation token snapshot")
    #parser.add_argument("--core_metric_every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
    #parser.add_argument("--core_metric_max_per_task", type=int, default=500, help="examples per task for CORE metric")
    #parser.add_argument("--sample_every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
    parser.add_argument("--save_every", type=int, default=-1, help="save permanent milestone checkpoints every N steps (-1 = only at end)")
    parser.add_argument("--save_state_every", type=int, default=-1, help="save frequent rolling full-state checkpoints every N steps; older non-milestone rolling checkpoints are pruned (-1 = disable)")
    parser.add_argument("--keep_optim_anchor_every", type=int, default=0, help="when > 0, prune optimizer states to keep only the latest state plus rollback anchor(s) on multiples of this step interval (0 = keep all)")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="override checkpoint directory path (default: <repo>/base_checkpoints/<model_tag>)")
    parser.add_argument("--async_checkpoint", type=str2bool, default=False, help="stage checkpoint tensors to CPU RAM and write to disk asynchronously in a background thread")
    # Output
    parser.add_argument("--model_tag", type=str, default=None, help="override model tag for checkpoint directory name")
    parser.add_argument("--optimizer_layout", choices=("replicated", "sharded"), default="replicated")
    parser.add_argument("--data_layout", choices=("global_microbatches", "row_groups"), default="global_microbatches")
    parser.add_argument("--seed", type=int, default=None, help="optional common initialization seed for DP1/DP4 comparisons")
    parser.add_argument("--gpu_check", type=str, default=None, help="run a bounded GPU comparison using a JSON configuration and the frozen val stream")
    parser.add_argument("--gpu_peak_tflops", type=float, default=0.0, help="Peak BF16 TFLOPS per GPU for MFU calculation (0 = auto-detect)")
    parser.add_argument("--dataloader_prefetch", type=int, default=-1, help="Background CPU tokenization prefetch queue depth (-1 = env/default 2, 0 = disabled)")
    parser.add_argument("--tokenizer_threads", type=int, default=4, help="Tokenizer threads per rank in dataloader")
    parser.add_argument("--dist_backend", choices=("auto", "nccl", "gloo"), default="auto", help="torch.distributed backend (auto uses nccl, falling back to gloo when world_size==1)")
    parser.add_argument("--et_route_chunk_size", type=int, default=8192, help="chunk size for ET routed dispatch")
    parser.add_argument("--act_mem_budget", type=float, default=1.0, help="torch.compile activation_memory_budget (0.0..1.0; e.g. 0.92 enables larger microbatches)")
    parser.add_argument("--compile_mode", type=str, default="default", help="torch.compile mode (e.g. default or max-autotune-no-cudagraphs)")
    parser.add_argument("--diag_every", type=int, default=1, help="collect and log ET gradient-norm diagnostics every N steps")
    parser.add_argument("--triton_softcap_ce", type=str2bool, default=True, help="use fused Triton Softcap+CrossEntropy custom_op on CUDA")
    parser.add_argument("--lm_head_chunk_size", type=int, default=0, help="optional token chunk size for checkpointed lm_head loss (0 = disabled)")

    return parser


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
    def __init__(self, model, main_args, args, device, grad_accum_steps, print_fn):
        self.main_args = main_args
        self.args = args
        self.device = device
        self.grad_accum_steps = grad_accum_steps
        self.print_fn = print_fn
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
        gate_optimizer = getattr(self.main_args, "gate_optimizer", "muon")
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

        self.replicated = self.main_args.optimizer_layout == "replicated"
        self.gradient_accumulator = ReplicatedGradientAccumulator(model.parameters()) if self.replicated else None
        self.adam_opt = DistAdam(adam_params, adam_labels, adam_beta_values, lr=getattr(self.main_args, "adam_lr", 0.0045), eps=1e-10, weight_decay=0.005, replicated=self.replicated)
        self.muon_opt = NorMuon(
            muon_params,
            lr=0.023,
            momentum=0.95,
            beta2=0.95,
            weight_decay=1.2,
            custom_sizing=False,
            replicated=self.replicated,
            kernels=default_muon_kernels(),
        )
        self.optimizers = [self.adam_opt, self.muon_opt]
        
        # split after odd number step, can be overridden by ET CLI
        self.split_step = (
            self.main_args.untie_step
            if self.main_args.untie_step >= 0
            else (math.ceil(self.args.split_embed_frac * self.args.num_scheduled_iterations) | 1)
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
        for s in range(self.args.num_iterations + 1):
            x = s / self.args.num_scheduled_iterations
            if x < 1/3:
                w = [1.0, 0.5, 0.25 * (1 - 3*x)]
            elif x < 2/3:
                w = [1.0, 0.5 * (1 - (3*x - 1))]
            else:
                w = [1.0]
            mtp_weights_schedule.append(torch.tensor(w, device=self.device))
        return mtp_weights_schedule

    def apply_final_ws_ext(self):
        self.ws_long = self.args.ws_validate_post_yarn_ext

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
        ws_short, ws_long = get_ws(0, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
        for step in range(1, self.args.num_iterations):
            ws_short, new_ws_long = get_ws(step, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
            if new_ws_long != ws_long:
                transition_steps.append(step)
                ws_long = new_ws_long
        return transition_steps

    def advance_schedule(self, step: int):
        self.ws_short, new_ws_long = get_ws(step, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
        if new_ws_long != self.ws_long:
            self.model.yarn.apply(self.ws_long, new_ws_long)
            self.model.yarn_paired_head.apply(self.ws_long, new_ws_long)

        new_batch_size = get_bs(step, self.args.dynamic_batch, self.args.train_bs_extension, self.args.num_scheduled_iterations, self.args.train_bs_schedule)
        if new_batch_size != self.batch_size:
            self.train_loader_send_args = (new_batch_size, self.args.train_max_seq_len, self.grad_accum_steps)
        else:
            self.train_loader_send_args = None

        self.ws_long = new_ws_long
        self.mtp_weights = self.mtp_weights_schedule[step]
    
    def begin_gradient_accumulation(self):
        for opt in self.optimizers:
            opt.should_sync = False
        if self.replicated:
            self.gradient_accumulator.begin()

    def synchronize_gradients(self):
        if self.replicated:
            self.gradient_accumulator.finish()

    def step_optimizers(self, step: int, lrm: float):                
        #step_lr = get_lrm(step) 
        muon_momentum = get_muon_momentum(step, self.args.num_iterations)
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
        self.ws_short, self.ws_long = get_ws(0, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
        for transition_step in self.get_transition_steps():
            if transition_step > step:
                break
            _, new_ws_long = get_ws(transition_step, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
            if new_ws_long != self.ws_long:
                self.model.yarn.apply(self.ws_long, new_ws_long)
                self.model.yarn_paired_head.apply(self.ws_long, new_ws_long)
                self.ws_long = new_ws_long
        # Ensure exact state for the resume step (handles extension phase).
        target_short, target_long = get_ws(step, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
        if target_long != self.ws_long:
            self.model.yarn.apply(self.ws_long, target_long)
            self.model.yarn_paired_head.apply(self.ws_long, target_long)
        self.ws_short, self.ws_long = target_short, target_long
        self.print_fn(
            f"Replayed YaRN up to step {step}: ws_long={self.ws_long}, "
            f"attn_scale={self.model.yarn.attn_scale:.6f}",
            console=True,
        )

    def reset(self, state=None):
        if state is not None:
            for opt, opt_state in zip(self.optimizers, state):
                opt.should_sync = False
                opt.load_state_dict(opt_state)
        else:
            self.muon_opt.reset()
        resume_step = getattr(self.main_args, "resume_from_step", -1)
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
            self.ws_short, self.ws_long = get_ws(0, self.args.num_scheduled_iterations, self.args.ws_schedule, self.args.ws_final)
            self.model.yarn.reset()
            self.model.yarn_paired_head.reset()

        self.batch_size = get_bs(
            resume_step if resume_step > 0 else 0,
            self.args.dynamic_batch,
            self.args.train_bs_extension,
            self.args.num_scheduled_iterations,
            self.args.train_bs_schedule,
        )

    def get_state(self):
        return [copy.deepcopy(opt.state_dict()) for opt in self.optimizers]


def main(argv: list[str] | None = None) -> None:
    code = Path(__file__).read_text(encoding="utf-8")

    # Prevents a CUDA allocator bug on some systems before distributed init.
    torch.empty(
        1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
    ).backward()

    parser = build_arg_parser()
    main_args = parser.parse_args(argv)

    # Verify the fixed validation stream before allocating the model.
    frozen_val = None
    if main_args.val_snapshot is not None:
        from training.validation_snapshot import FrozenValidation
        frozen_val = FrozenValidation(main_args.val_snapshot, main_args.device_bs, main_args.max_seq_len,
                                      main_args.eval_tokens, main_args.tokenizer_from)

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
        "ws_schedule": tuple(int(v.strip()) for v in main_args.ws_schedule.split(",") if v.strip()),
        "ws_final": int(main_args.ws_final),
        "attn_scale_init": (
            float(main_args.attn_scale_init)
            if main_args.attn_scale_init is not None
            else (0.12 if int(main_args.ws_schedule.split(",")[0].strip()) >= 11 else 0.1)
        ),
        "attn_pattern": main_args.attn_pattern,
        "attn_local_window": int(main_args.attn_local_window),
        "et_disable_value_embeds": main_args.disable_value_embeds,
        "et_untie_step": main_args.untie_step,
        "et_disable_cap_logits": main_args.disable_cap_logits,
        "et_disable_diag_metrics": main_args.disable_et_diag_metrics,
        "et_derived_num_experts": derived_et["num_experts"],
        "et_derived_routed_experts": derived_et["num_routed_experts"],
        "et_derived_expert_dim": derived_et["moe_intermediate_size"],
    })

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
        ws_schedule: tuple = user_config["ws_schedule"]
        ws_final: int = user_config["ws_final"] # increase final validation ws, used for YaRN extension and short window size @classiclarryd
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
    if main_args.dist_backend == "gloo":
        dist.init_process_group(backend="gloo")
    elif main_args.dist_backend == "nccl":
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        try:
            dist.init_process_group(backend="nccl", device_id=device)
        except RuntimeError:
            if world_size == 1:
                dist.init_process_group(backend="gloo")
            else:
                raise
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
    if master_process and not et_disable_diag_metrics and main_args.gpu_check is None:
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

    et_diagnostics = ETDiagnosticsTracker(window_size=20)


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
    grad_accum_steps = accumulation_steps(main_args.total_batch_size, main_args.device_bs, main_args.max_seq_len, world_size)
    # Preserve FP8/BF16 backward scaling per microbatch; replicated DP SUMs gradients.
    backward_accum_steps = grad_accum_steps * world_size if main_args.optimizer_layout == "replicated" else grad_accum_steps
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
        max_seq_len = max(int(main_args.max_seq_len), 16384),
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
        attn_scale_init = user_config["attn_scale_init"],
        attn_pattern = main_args.attn_pattern,
        attn_local_window = int(main_args.attn_local_window),
        et_disable_value_embeds = main_args.disable_value_embeds,
        et_untie_step = main_args.untie_step,
        et_disable_cap_logits = main_args.disable_cap_logits,
        et_disable_diag_metrics = main_args.disable_et_diag_metrics,
        et_route_chunk_size = main_args.et_route_chunk_size,
        use_triton_softcap_ce = main_args.triton_softcap_ce,
        lm_head_chunk_size = main_args.lm_head_chunk_size)

    from types import SimpleNamespace
    config = SimpleNamespace(**config)

    if main_args.seed is not None:
        torch.manual_seed(main_args.seed)
        torch.cuda.manual_seed_all(main_args.seed)
    if world_size > 1 and main_args.optimizer_layout == "replicated":
        if main_args.data_layout != "global_microbatches" or not main_args.et_sync_cutoff_state:
            raise ValueError("Equivalent replicated DP requires global_microbatches and synchronized ET cutoff statistics")
    # TODO: Fix grad_clip for sharded multi-GPU DistAdam/NorMuon (clips param.grad after reduce_scatter into grad_slice).
    if main_args.grad_clip > 0.0 and main_args.optimizer_layout == "sharded" and world_size > 1:
        raise NotImplementedError(
            "grad_clip > 0 is not supported with --optimizer_layout sharded on multi-GPU; "
            "use --optimizer_layout replicated or --grad_clip 0"
        )
    # TODO: Fix use_aux_loss (missing .detach() on accumulated aux causes OOM; aux mean vs CE sum shrinks weight by ~token_count).
    if main_args.use_aux_loss:
        raise NotImplementedError(
            "use_aux_loss=True has known bugs (autograd graph retention across grad_accum and CE-sum vs aux-mean scaling); "
            "ET-MoE uses cutoff EMA balancing instead (--use_aux_loss False)"
        )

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
        world_size = 1 if main_args.optimizer_layout == "replicated" else world_size,
        device = device, 
        config = config, 
        max_seq_len = max(int(main_args.max_seq_len), 16384)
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
    checkpoint_dir = (
        os.path.abspath(os.path.expanduser(main_args.checkpoint_dir))
        if main_args.checkpoint_dir
        else os.path.join(base_dir, "base_checkpoints", output_dirname)
    )

    resuming = main_args.resume_from_step != -1
    if resuming:
        print0(f"Resuming optimization from step {main_args.resume_from_step}", console = True)
        model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, main_args.resume_from_step, device, load_optimizer=True, rank=rank, replicated_optimizer=main_args.optimizer_layout == "replicated")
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
    gpu_peak_tflops = detect_gpu_peak_tflops(device=device, override_tflops=main_args.gpu_peak_tflops)
    init_ws_short, init_ws_long = get_ws(0, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)
    init_flops_per_tok, active_linear_params = estimate_active_flops_per_token(
        orig_model,
        seq_len=main_args.max_seq_len,
        ws_short=init_ws_short,
        ws_long=init_ws_long,
    )
    gpu_name = torch.cuda.get_device_name(device)
    peak_str = f"{gpu_peak_tflops:.1f} TFLOPS" if gpu_peak_tflops > 0.0 else "unknown (pass --gpu_peak_tflops)"
    print0(
        f"Active linear parameters (nominal): {active_linear_params:,} | "
        f"Init FLOPs/tok: {init_flops_per_tok / 1e9:.3f} GFLOPs | "
        f"GPU BF16 peak: {peak_str} ({gpu_name})",
        console=True,
    )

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


    if main_args.act_mem_budget != 1.0:
        functorch_config.activation_memory_budget = float(main_args.act_mem_budget)
        print0(f"activation_memory_budget={functorch_config.activation_memory_budget:.3f}", console=True)

    compile_fullgraph = should_compile_model_fullgraph()
    compile_scope = get_compile_scope()
    if compile_scope == "model":
        print0(
            f"torch.compile scope=model mode={main_args.compile_mode} fullgraph={compile_fullgraph}",
            console=True,
        )
        model: nn.Module = torch.compile(
            model,
            dynamic=compile_dynamic,
            fullgraph=compile_fullgraph,
            mode=main_args.compile_mode,
        )
    elif compile_scope == "non_attn":
        compiled_modules = compile_non_attention_modules(model)
        print0(
            f"torch.compile scope=non_attn compiled_modules={compiled_modules} fullgraph=True",
            console=True,
        )
    else:
        print0("torch.compile scope=off", console=True)

    training_manager = TrainingManager(model, main_args, args, device, grad_accum_steps, print0)

    if main_args.gpu_check is not None:
        from pretrain.dp_check import run_gpu_check
        run_gpu_check(model, training_manager, main_args, args, device, rank, world_size)
        dist.destroy_process_group()
        raise SystemExit(0)

    # -----------------------------------------------------------------------------
    # Initialize the DataLoaders for train/val

    dataloader_resume_state_dict = None if main_args.resume_from_step == -1 else meta_data["dataloader_state_dict"]
    train_loader = tokenizing_distributed_data_loader_with_state(main_args.device_bs, main_args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict, tokenizer_from=main_args.tokenizer_from, tokenizer_threads=main_args.tokenizer_threads, distributed_layout=main_args.data_layout, prefetch_batches=main_args.dataloader_prefetch)
    if frozen_val is not None:
        build_val_loader = lambda: frozen_val.loader(device)
    else:
        build_val_loader = lambda: tokenizing_distributed_data_loader(main_args.device_bs, main_args.max_seq_len, split="val", device=device, tokenizer_from=main_args.tokenizer_from, distributed_layout=main_args.data_layout)

    ########################################
    #            Warmup kernels            #
    ########################################
    print0("Compiling model and warming up kernels (~7 minutes on first execution)", console=True)
    # Warmup the training kernels, then re-initialize the state so we aren't cheating
    initial_state = dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                         optimizers=training_manager.get_state()) # save the initial state

    if main_args.lr_bridge_start_step >= 0 and main_args.lr_bridge_target_lrm is not None:
        _bridge_start_lrm = get_lrm(
            main_args.lr_bridge_start_step,
            args.num_scheduled_iterations,
            args.cooldown_frac,
            args.warmup_steps,
        )
        _bridge_final_lrm = (
            main_args.lr_final_lrm
            if main_args.lr_final_lrm is not None
            else 0.1 * main_args.lr_bridge_target_lrm
        )
        print0(
            f"LR bridge enabled: step {main_args.lr_bridge_start_step} -> "
            f"{main_args.lr_bridge_start_step + max(0, main_args.lr_bridge_steps)} "
            f"(lrm {_bridge_start_lrm:.4f} -> {main_args.lr_bridge_target_lrm:.4f}), "
            f"then linear decay -> {_bridge_final_lrm:.4f} at step {args.num_scheduled_iterations}",
            console=True,
        )

    transition_steps = training_manager.get_transition_steps()


    # first few steps plus transitions
    warmup_steps = sorted(
        s
        for s in (
            {0}
            | set(s + offset for s in transition_steps for offset in [0] if s + offset >= 0)
            | ({et_threshold_warmup_steps} if et_threshold_warmup_steps >= 0 else set())
        )
        if 0 <= s <= args.num_iterations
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
            pos_val = torch.arange(T_val, device=inputs_val.device, dtype=torch.long).repeat(B_val)
            model(inputs_val.view(-1), targets_val.view(-1), cum_seqlens_val, training_manager.get_forward_args(), pos=pos_val)
        model.train()
        training_manager.begin_gradient_accumulation()
        for idx in range(grad_accum_steps):
            # enable gradient sync for the DistAdam optimizers on the last iteration before we step them
            if idx == grad_accum_steps - 1:
                training_manager.activate_hooks(step)

            inputs, targets, dataloader_state_dict = next(train_loader)
            B, T = inputs.shape
            cum_seqlens = torch.arange(0, B*T + 1, T, device=inputs.device, dtype=torch.int32)
            pos = torch.arange(T, device=inputs.device, dtype=torch.long).repeat(B)
            loss, aux = model(inputs.view(-1), targets.view(-1), cum_seqlens, training_manager.get_forward_args(), pos=pos)

            (loss / backward_accum_steps).backward() #cum_seqlen = inputs.size(1)

        training_manager.synchronize_gradients()

        # gradient clipping
        if grad_clip_enabled:
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), main_args.grad_clip)
            grad_norm = grad_norm_tensor.item() # GPU tensor -> CPU float (note: cpu-gpu sync point)

        # step
        lrm = get_lrm(
            step,
            args.num_scheduled_iterations,
            args.cooldown_frac,
            args.warmup_steps,
            lr_bridge_start_step=main_args.lr_bridge_start_step,
            lr_bridge_steps=main_args.lr_bridge_steps,
            lr_bridge_target_lrm=main_args.lr_bridge_target_lrm,
            lr_final_lrm=main_args.lr_final_lrm,
        )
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
    if hasattr(train_loader, 'close'):
        train_loader.close()
    del val_loader, train_loader, initial_state
    if hasattr(orig_model, "set_moe_routing_mode"):
        orig_model.set_moe_routing_mode(initial_et_mode)
    if hasattr(orig_model, "reset_step_diagnostic_metrics"):
        orig_model.reset_step_diagnostic_metrics()
    et_diagnostics.reset()
    model.train()


    ########################################
    #        Training and validation       #
    ########################################

    if resuming:
        for opt, dat in zip(training_manager.optimizers, optimizer_data):
            opt.load_state_dict(dat)
        del optimizer_data # free up the memory
        # Adam intentionally carries gradients across even steps; optimizer.state_dict
        # does not contain these pending gradients.
        if main_args.optimizer_layout == "replicated":
            restore_pending_gradients(orig_model, meta_data.get("pending_gradients", {}))
        else:
            restore_pending_gradients(orig_model, meta_data.get("pending_gradients_rank", {}))

    train_loader = tokenizing_distributed_data_loader_with_state(main_args.device_bs, main_args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict, tokenizer_from=main_args.tokenizer_from, tokenizer_threads=main_args.tokenizer_threads, distributed_layout=main_args.data_layout, prefetch_batches=main_args.dataloader_prefetch)
    # Fetch each microbatch immediately before its forward; checkpoint cursor has no hidden prefetch.

    gc.collect()

    if not resuming:
        start_step = 0
        smooth_train_loss = 0 # EMA of training loss
        approx_training_time_ms = 0 # total wall-clock time of training
    else:
        start_step = meta_data.get("next_step", meta_data["step"])
        loop_state = meta_data["loop_state"]
        smooth_train_loss = loop_state["smooth_train_loss"]
        approx_training_time_ms = loop_state["total_training_time"]

    if grad_clip_enabled:
        grad_norm = 0.0
    val_loss = float("nan")
    dataloader_state_dict = None

    async_ckpt_saver = (
        AsyncCheckpointSaver(rank=rank, world_size=world_size)
        if main_args.async_checkpoint
        else None
    )

    def _save_run_checkpoint(ckpt_step: int, is_final: bool = False) -> None:
        meta_payload = {
            "step": ckpt_step,
            "next_step": ckpt_step + 1,
            "split_embed": bool(orig_model.split_embed),
            "pending_gradients": capture_pending_gradients(orig_model) if main_args.optimizer_layout == "replicated" else {},
            "_pending_gradients_rank": capture_pending_gradients(orig_model) if main_args.optimizer_layout != "replicated" else None,
            "optimizer_layout": main_args.optimizer_layout,
            "data_layout": main_args.data_layout,
            "validation_tokens_sha256": frozen_val.manifest["tokens"]["sha256"] if frozen_val is not None else None,
            "val_loss": val_loss,
            "model_config": config,
            "user_config": user_config,
            "device_batch_size": main_args.device_bs,
            "max_seq_len": main_args.max_seq_len,
            "dataloader_state_dict": dataloader_state_dict,
            "num_scheduled": args.num_scheduled_iterations,
            "ws_schedule": args.ws_schedule,
            "ws_final": args.ws_final,
            "loop_state": {
                "smooth_train_loss": smooth_train_loss,
                "total_training_time": approx_training_time_ms,
            },
        }
        enable_prune = main_args.save_state_every > 0 or main_args.keep_optim_anchor_every > 0
        if async_ckpt_saver is not None:
            stage_s = async_ckpt_saver.submit(
                checkpoint_dir=checkpoint_dir,
                step=ckpt_step,
                model_data=orig_model.state_dict() if rank == 0 else None,
                optimizer_data=[opt.state_dict() for opt in training_manager.optimizers],
                meta_data=meta_payload,
                replicated_optimizer=main_args.optimizer_layout == "replicated",
                milestone_every=main_args.save_every,
                optim_anchor_every=main_args.keep_optim_anchor_every,
                enable_prune=enable_prune,
                is_final=is_final,
            )
            print0(f"Staged async checkpoint at step {ckpt_step} to CPU RAM in {stage_s:.2f}s", console=True)
            if is_final:
                async_ckpt_saver.wait(raise_on_error=True)
            return

        save_checkpoint(
            checkpoint_dir,
            ckpt_step,
            orig_model.state_dict(),
            [opt.state_dict() for opt in training_manager.optimizers],
            meta_payload,
            rank=rank,
            replicated_optimizer=main_args.optimizer_layout == "replicated",
        )
        if enable_prune:
            if world_size > 1:
                dist.barrier()
            prune_checkpoints(
                checkpoint_dir,
                current_step=ckpt_step,
                milestone_every=main_args.save_every,
                optim_anchor_every=main_args.keep_optim_anchor_every,
                rank=rank,
                is_final=is_final,
            )

    # begin training
    train_steps = args.num_iterations

    last_diag_step = -1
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
            val_microbatch_tokens = main_args.device_bs * main_args.max_seq_len * world_size
            assert args.val_tokens % val_microbatch_tokens == 0, (
                f"eval_tokens ({args.val_tokens}) must be divisible by "
                f"device_bs*max_seq_len*world_size ({val_microbatch_tokens})"
            )
            val_steps = args.val_tokens // val_microbatch_tokens
            val_loader = build_val_loader()
            val_loss = 0
            with torch.no_grad():
                for _ in range(val_steps):
                    inputs_val, targets_val = next(val_loader)
                    B_val, T_val = inputs_val.shape
                    cum_seqlens_val = torch.arange(0, B_val*T_val + 1, T_val, device=inputs_val.device, dtype=torch.int32)
                    pos_val = torch.arange(T_val, device=inputs_val.device, dtype=torch.long).repeat(B_val)
                    val_loss_curr, _ = model(inputs_val.view(-1), targets_val.view(-1), cum_seqlens_val, training_manager.get_forward_args(), pos=pos_val)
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

        if last_step:
            _save_run_checkpoint(step, is_final=True)
            break

        # --------------- TRAINING SECTION -----------------
        # start the clock
        torch.cuda.synchronize()
        t0 = time.time()

        sum_loss_numer_t = torch.zeros((), device=device, dtype=torch.float64)
        sum_effective_preds = 0.0
        aux_loss = 0
        cached_bt: tuple[int, int] | None = None
        cum_seqlens: torch.Tensor | None = None
        pos: torch.Tensor | None = None

        fwd_args = training_manager.get_forward_args()
        n_predict = 1 if orig_model.disable_mtp else training_manager.mtp_weights.size(0)
        mtp_w_cpu = training_manager.mtp_weights[:n_predict].detach().cpu().tolist()

        training_manager.begin_gradient_accumulation()
        for idx in range(grad_accum_steps):
            # enable gradient sync for the DistAdam optimizers on the last iteration before we step them
            if idx == grad_accum_steps - 1:
                training_manager.activate_hooks(step)

            inputs, targets, dataloader_state_dict = next(train_loader)
            B, T = inputs.shape
            if cached_bt != (B, T):
                cached_bt = (B, T)
                cum_seqlens = torch.arange(0, B * T + 1, T, device=inputs.device, dtype=torch.int32)
                pos = torch.arange(T, device=inputs.device, dtype=torch.long).repeat(B)
            loss, aux = model(inputs.view(-1), targets.view(-1), cum_seqlens, fwd_args, pos=pos)
            aux_loss += aux

            # Pure-Python effective weighted prediction count avoids mid-loop CPU-GPU sync.
            effective_count = B * sum((T - k) * float(mtp_w_cpu[k]) for k in range(n_predict))
            sum_loss_numer_t += loss.detach().to(torch.float64)
            sum_effective_preds += effective_count

            # backward
            loss = loss / backward_accum_steps
            loss.backward()

        loss_stats_t = torch.stack(
            [sum_loss_numer_t, sum_loss_numer_t.new_tensor(sum_effective_preds, dtype=torch.float64)]
        )
        loss_stats_work = (
            dist.all_reduce(loss_stats_t, op=dist.ReduceOp.SUM, async_op=True)
            if world_size > 1
            else None
        )
        aux_loss /= grad_accum_steps

        training_manager.synchronize_gradients()

        # gradient clipping
        if grad_clip_enabled:
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), main_args.grad_clip)
            grad_norm = grad_norm_tensor.item() # GPU tensor -> CPU float (note: cpu-gpu sync point)

        collect_diag_now = (not et_disable_diag_metrics) and (
            main_args.diag_every <= 1 or step % main_args.diag_every == 0 or step == train_steps - 1
        )
        if not et_disable_diag_metrics and not collect_diag_now:
            for block in orig_model.blocks:
                if hasattr(block.moe, "reset_step_diag_metrics"):
                    block.moe.reset_step_diag_metrics()
        diag_step_span = (step - last_diag_step) if last_diag_step >= 0 else 1
        et_diag_layer_metrics, et_diag_router_grad, et_diag_expert_grad, et_diag_usage_window = et_diagnostics.collect(
            orig_model, disabled=(not collect_diag_now), step_span=diag_step_span
        )
        if collect_diag_now:
            last_diag_step = step

        # steps
        lrm = get_lrm(
            step,
            args.num_scheduled_iterations,
            args.cooldown_frac,
            args.warmup_steps,
            lr_bridge_start_step=main_args.lr_bridge_start_step,
            lr_bridge_steps=main_args.lr_bridge_steps,
            lr_bridge_target_lrm=main_args.lr_bridge_target_lrm,
            lr_final_lrm=main_args.lr_final_lrm,
        )
        training_manager.step_optimizers(step, lrm)
        if hasattr(orig_model, "step_complete"):
            orig_model.step_complete(
                step=step,
                ema_start_steps=et_ema_start_steps,
                threshold_warmup_steps=et_threshold_warmup_steps if et_sync_cutoff_state else -1,
            )

        if loss_stats_work is not None:
            loss_stats_work.wait()
        sum_loss_numer, sum_effective_preds = loss_stats_t.tolist()
        train_loss = sum_loss_numer / max(1.0, sum_effective_preds)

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

        # tok per sec + MFU
        tok_per_sec = int(main_args.total_batch_size / dt)
        active_routed = None
        if (
            not et_disable_diag_metrics
            and et_diagnostics.last_step_routed_dispatches is not None
            and et_diagnostics.last_step_routed_dispatches > 0.0
        ):
            active_routed = et_diagnostics.last_step_routed_dispatches / main_args.total_batch_size
        flops_per_tok, _ = estimate_active_flops_per_token(
            orig_model,
            seq_len=main_args.max_seq_len,
            ws_short=training_manager.ws_short,
            ws_long=training_manager.ws_long,
            active_routed_per_token=active_routed,
        )
        mfu_pct, achieved_tflops = compute_mfu(
            flops_per_tok,
            tokens_per_step=main_args.total_batch_size,
            step_time_s=dt,
            world_size=world_size,
            peak_tflops_per_gpu=gpu_peak_tflops,
        )
        mfu_str = f"{mfu_pct:.1f}%" if gpu_peak_tflops > 0.0 else "n/a"

        print_grad_norm = f" grad norm: {grad_norm:.4f} |" if grad_clip_enabled else ""

        if main_args.print_logs == 'simple':
            print0(
                f"step:{step+1}/{train_steps} train_time:{approx_training_time_ms:.0f}ms "
                f"step_avg:{step_avg_ms:.2f}ms mfu:{mfu_str}",
                console=True,
            )
        else:
            pct_done = 100 * step / main_args.num_iterations
            aux_str = f"aux_loss: {aux_loss:.4f} | " if main_args.use_aux_loss else ""

            print0(
                f"step: {step:05d}/{main_args.num_iterations:05d} "
                f"({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | "
                f"{aux_str}"
                f"{print_grad_norm} lrm: {lrm:.2f} | "
                f"tok/sec: {tok_per_sec:,} | "
                f"mfu: {mfu_str} ({achieved_tflops:.1f} TF/s) | "
                f"step_avg: {step_avg_ms:.2f}ms | "
                f"total time: {approx_training_time_ms/1000/60:.2f}m",
                console=True,
            )

        if master_process and lit_experiment is not None:
            step_metrics = {
                "train_loss": float(debiased_smooth_loss),
                "train_tok_per_sec": float(tok_per_sec),
                "train_tflops_per_gpu": float(achieved_tflops),
            }
            if gpu_peak_tflops > 0.0:
                step_metrics["train_mfu"] = float(mfu_pct)
            try:
                lit_experiment.log_metrics(step_metrics, step=step)
            except Exception as e:
                print0(f"litlogger step metrics log failed: {e}", console=True)

        et_diagnostics.log(
            step,
            et_diag_layer_metrics,
            et_diag_router_grad,
            et_diag_expert_grad,
            et_diag_usage_window,
            print_fn=print0,
            disabled=(not collect_diag_now),
            master_process=master_process,
            lit_experiment=lit_experiment,
            console=(main_args.print_logs != 'simple'),
        )

        # save checkpoint: milestone (save_every) or rolling full state (save_state_every)
        should_save_milestone = main_args.save_every > 0 and step % main_args.save_every == 0
        should_save_state = main_args.save_state_every > 0 and step % main_args.save_state_every == 0
        if step > 0 and step != main_args.resume_from_step and (should_save_milestone or should_save_state):
            _save_run_checkpoint(step)

    print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
    if master_process and lit_experiment is not None:
        try:
            lit_experiment.finalize()
        except Exception as e:
            print0(f"litlogger finalize failed: {e}", console=True)
    if async_ckpt_saver is not None:
        async_ckpt_saver.close(raise_on_error=True)
    if hasattr(train_loader, 'close'):
        train_loader.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
