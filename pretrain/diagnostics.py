"""Expert-Thresholding (ET) routing diagnostics, windowed expert usage, and MFU."""

from collections import deque

import torch
import torch.distributed as dist

from model.attention import PairedHeadCausalSelfAttention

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

# Dense BF16 Tensor Core peak TFLOPS per GPU (most specific substrings first).
GPU_BF16_PEAK_TFLOPS: tuple[tuple[str, float], ...] = (
    ("gb200", 2500.0),
    ("b300", 2250.0),
    ("b200", 2250.0),
    ("h200", 989.5),
    ("h100 nvl", 835.0),
    ("h100 pcie", 756.0),
    ("h100", 989.5),
    ("l40s", 362.0),
    ("l40", 181.0),
    ("a100", 312.0),
    ("rtx 5090", 209.5),
    ("rtx 4090", 165.2),
    ("rtx 3090", 71.0),
    ("rtx 3060", 25.5),
)


def detect_gpu_peak_tflops(
    device=None,
    override_tflops: float = 0.0,
    device_name: str | None = None,
) -> float:
    """Return dense BF16 peak TFLOPS for one GPU, or 0.0 if unknown."""
    if override_tflops > 0.0:
        return float(override_tflops)

    name = device_name
    if name is None and torch.cuda.is_available():
        name = torch.cuda.get_device_name(device)
    if not name:
        return 0.0

    lowered = name.lower()
    for token, peak in GPU_BF16_PEAK_TFLOPS:
        if token in lowered:
            return peak

    return 0.0


def avg_causal_window_keys(window_tokens: int, seq_len: int) -> float:
    """Average keys attended per query in causal sliding-window attention."""
    t = int(seq_len)
    if t <= 0:
        return 0.0

    w = min(max(1, int(window_tokens)), t)
    total_pairs = (w * (w + 1)) / 2.0 + (t - w) * w

    return total_pairs / t


def estimate_active_flops_per_token(
    model,
    seq_len: int,
    ws_short: int,
    ws_long: int,
    active_routed_per_token: float | None = None,
) -> tuple[float, int]:
    """Estimate forward+backward FLOPs/token and active linear params for MoE-ET GPT.

    Counts 6 * N_active_linear_params (dense attn projections, dense MLP, lm_head,
    gates, router, shared expert, and active routed experts) plus exact causal
    sliding-window attention FLOPs (12 * d_attn * avg_k per attention layer).
    Embedding table lookups are excluded per standard MFU convention.
    """
    if getattr(model, "disable_ws_schedule", False):
        static_short = getattr(model, "_static_ws_short", None)
        static_long = getattr(model, "_static_ws_long", None)
        if static_short is not None and static_long is not None:
            ws_short = int(static_short)
            ws_long = int(static_long)

    active_linear = float(model.lm_head.weight.numel())
    if not getattr(model, "disable_smear", False) and hasattr(model, "smear_gate"):
        active_linear += float(model.smear_gate.weight.numel())
    if hasattr(model, "skip_gate") and model.skip_gate is not None:
        active_linear += float(model.skip_gate.weight.numel())
    if hasattr(model, "attn_gate_bank"):
        active_linear += float(model.attn_gate_bank.numel())
    if not getattr(model, "disable_value_embeds", False) and hasattr(model, "ve_gate_bank"):
        active_linear += float(model.ve_gate_bank.numel())

    block_size = int(model.block_size)
    short_bm = int(ws_short) * block_size
    long_bm = int(ws_long) * block_size
    mbs = int(model.macro_block_size)
    base_layers = int(model.base_layers)
    num_layers = int(model.num_layers)
    layer_windows = (
        model.get_layer_window_sizes(int(ws_short), int(ws_long))
        if hasattr(model, "get_layer_window_sizes")
        else None
    )

    attn_flops_per_token = 0.0
    for layer_idx, block in enumerate(model.blocks):
        if block.attn is not None:
            active_linear += float(block.attn.qkvo_w.numel())

            if layer_windows is not None and layer_windows[layer_idx] is not None:
                bm_size = int(layer_windows[layer_idx])
            elif layer_idx < base_layers:
                local_idx = layer_idx % mbs
                bm_size = long_bm if local_idx in (3, mbs - 1) else short_bm
            else:
                bm_size = long_bm if layer_idx == num_layers - 1 else short_bm

            eff_seq_len = 2 * seq_len if isinstance(block.attn, PairedHeadCausalSelfAttention) else seq_len
            d_attn = int(block.attn.num_heads) * int(block.attn.head_dim)
            # FlashAttention window_size=(bm_size, 0) attends to bm_size + 1 keys (or full causal when bm_size < 0).
            if bm_size < 0:
                avg_k = avg_causal_window_keys(eff_seq_len, eff_seq_len)
            else:
                avg_k = avg_causal_window_keys(bm_size + 1, eff_seq_len)
            attn_flops_per_token += 12.0 * d_attn * avg_k

        moe = getattr(block, "moe", None)
        if moe is None:
            continue

        if getattr(moe, "is_routed_moe", False):
            active_linear += float(moe.router.weight.numel())
            if moe.use_shared_expert and moe.shared_expert is not None:
                active_linear += float(sum(p.numel() for p in moe.shared_expert.parameters()))
            if hasattr(moe, "expert_weight1"):
                per_expert = float(moe.expert_weight1[0].numel() + moe.expert_weight2[0].numel())
            elif hasattr(moe, "experts") and len(moe.experts) > 0:
                per_expert = float(sum(p.numel() for p in moe.experts[0].parameters()))
            else:
                per_expert = 0.0
            if per_expert > 0.0:
                if active_routed_per_token is None:
                    if moe.use_shared_expert:
                        k_eff = float(moe.num_routed_experts) * (moe.granularity - 1) / (moe.granularity * moe.expansion)
                    else:
                        k_eff = float(moe.num_routed_experts) / moe.expansion
                else:
                    k_eff = float(active_routed_per_token)
                active_linear += k_eff * per_expert
        else:
            active_linear += float(sum(p.numel() for p in moe.parameters()))

    total_flops_per_token = 6.0 * active_linear + attn_flops_per_token

    return total_flops_per_token, int(round(active_linear))


def compute_mfu(
    flops_per_token: float,
    tokens_per_step: int,
    step_time_s: float,
    world_size: int,
    peak_tflops_per_gpu: float,
) -> tuple[float, float]:
    """Return (mfu_pct, achieved_tflops_per_gpu) for one training step."""
    if step_time_s <= 0.0 or world_size <= 0 or tokens_per_step <= 0 or flops_per_token <= 0.0:
        return 0.0, 0.0

    achieved_tflops = (flops_per_token * tokens_per_step) / (step_time_s * world_size * 1e12)
    mfu_pct = (100.0 * achieved_tflops / peak_tflops_per_gpu) if peak_tflops_per_gpu > 0.0 else 0.0

    return mfu_pct, achieved_tflops


def _zero_et_diag_metrics() -> dict[str, float]:
    return {k: 0.0 for k in ET_DIAG_KEYS}


def _collect_routed_moes(model):
    moes = []
    for block in model.blocks:
        moe = getattr(block, "moe", None)
        if moe is not None and getattr(moe, "is_routed_moe", False):
            moes.append(moe)

    return moes


def _mean_or_zero(values: list[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


class ETDiagnosticsTracker:
    """Collects and logs per-step ET MoE routing diagnostics."""

    def __init__(self, window_size: int = 20):
        self.usage_window: deque[torch.Tensor] = deque(maxlen=window_size)
        self.prev_trace_counts: torch.Tensor | None = None
        self.last_step_routed_dispatches: float | None = None

    def reset(self) -> None:
        self.usage_window.clear()
        self.prev_trace_counts = None
        self.last_step_routed_dispatches = None

    def collect_layer_metrics(self, model) -> dict[str, float]:
        metrics = _zero_et_diag_metrics()
        pop_fn = getattr(model, "pop_step_diagnostic_metrics", None)
        if callable(pop_fn):
            popped = pop_fn()
            for key in ET_DIAG_KEYS:
                metrics[key] = float(popped.get(key, 0.0))

        if dist.is_initialized():
            device = next(model.parameters()).device
            vals = torch.tensor(
                [metrics[k] for k in ET_DIAG_KEYS],
                device=device,
                dtype=torch.float32,
            )
            dist.all_reduce(vals, op=dist.ReduceOp.SUM)
            vals.div_(dist.get_world_size())
            for idx, key in enumerate(ET_DIAG_KEYS):
                metrics[key] = float(vals[idx].item())

        return metrics

    def collect_windowed_expert_usage(self, model, step_span: int = 1) -> list[float]:
        moes = _collect_routed_moes(model)
        if not moes:
            self.last_step_routed_dispatches = None
            return []

        device = next(model.parameters()).device
        local_counts = torch.stack([moe.trace_cum.to(device=device) for moe in moes], dim=0)

        if dist.is_initialized():
            dist.all_reduce(local_counts, op=dist.ReduceOp.SUM)

        if self.prev_trace_counts is None or self.prev_trace_counts.shape != local_counts.shape:
            self.prev_trace_counts = local_counts.clone()
            step_counts = torch.zeros_like(local_counts)
            self.last_step_routed_dispatches = None
        else:
            step_counts = local_counts - self.prev_trace_counts
            step_counts.clamp_(min=0)
            self.prev_trace_counts = local_counts.clone()
            num_routed = moes[0].num_routed_experts
            routed_sum = float(step_counts[:, :num_routed].sum().item())
            self.last_step_routed_dispatches = routed_sum / (len(moes) * max(1, int(step_span)))

        per_layer_totals = step_counts.sum(dim=1, keepdim=True).float()
        per_layer_pct = torch.zeros_like(step_counts, dtype=torch.float32)
        valid = per_layer_totals.squeeze(1) > 0
        if valid.any():
            per_layer_pct[valid] = step_counts[valid].float() * (100.0 / per_layer_totals[valid])

        step_pct = per_layer_pct.mean(dim=0)
        self.usage_window.append(step_pct.cpu())
        if len(self.usage_window) == 0:
            return [float(x) for x in step_pct.cpu().tolist()]

        usage_window = torch.stack(list(self.usage_window), dim=0).mean(dim=0)

        return [float(x) for x in usage_window.tolist()]

    def collect_grad_norms_by_expert(self, model) -> tuple[list[float], list[float]]:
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

            if hasattr(moe, "expert_weight1"):
                g1 = moe.expert_weight1.grad
                g2 = moe.expert_weight2.grad
                n1 = g1.detach().float().norm(dim=(1, 2)) if g1 is not None else torch.zeros(num_routed, device=device)
                n2 = g2.detach().float().norm(dim=(1, 2)) if g2 is not None else torch.zeros(num_routed, device=device)
                expert_sum[:num_routed].add_(torch.sqrt(n1 * n1 + n2 * n2))
            else:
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

        if layer_count > 0:
            router_sum.div_(layer_count)
            expert_sum.div_(layer_count)

        if dist.is_initialized():
            dist.all_reduce(router_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(expert_sum, op=dist.ReduceOp.SUM)
            world = dist.get_world_size()
            router_sum.div_(world)
            expert_sum.div_(world)

        return (
            [float(x) for x in router_sum.cpu().tolist()],
            [float(x) for x in expert_sum.cpu().tolist()],
        )

    def collect(self, model, disabled: bool = False, step_span: int = 1):
        if disabled:
            self.last_step_routed_dispatches = None
            return None, [], [], []

        layer_diag = self.collect_layer_metrics(model)
        router_grad, expert_grad = self.collect_grad_norms_by_expert(model)
        usage_window = self.collect_windowed_expert_usage(model, step_span=step_span)

        return layer_diag, router_grad, expert_grad, usage_window

    def log(
        self,
        step: int,
        layer_diag,
        router_grad: list[float],
        expert_grad: list[float],
        usage_window: list[float],
        *,
        print_fn,
        disabled: bool = False,
        master_process: bool = True,
        lit_experiment=None,
        console: bool = False,
    ) -> None:
        if disabled or layer_diag is None:
            return

        r_min = min(router_grad) if router_grad else 0.0
        r_max = max(router_grad) if router_grad else 0.0
        e_min = min(expert_grad) if expert_grad else 0.0
        e_max = max(expert_grad) if expert_grad else 0.0
        u_min = min(usage_window) if usage_window else 0.0
        u_max = max(usage_window) if usage_window else 0.0

        print_fn(
            f"et_diag step:{step:05d} | "
            f"starv:{layer_diag['starvation_rate']:.4f} "
            f"ovf:{layer_diag['capacity_overflow_rate']:.4f} "
            f"unf:{layer_diag['capacity_underflow_rate']:.4f} | "
            f"tok0:{layer_diag['tokens_with_no_expert']:.4f} "
            f"tok1:{layer_diag['tokens_with_1_expert']:.4f} "
            f"tok2+:{layer_diag['tokens_with_2+_experts']:.4f} | "
            f"cut_dev:{layer_diag['cutoff_abs_deviation']:.4f} "
            f"r_std:{layer_diag['router_logits_std']:.4f} "
            f"g_std:{layer_diag['gate_std']:.4f} | "
            f"r_gn:{_mean_or_zero(router_grad):.4f}[{r_min:.4f},{r_max:.4f}] "
            f"e_gn:{_mean_or_zero(expert_grad):.4f}[{e_min:.4f},{e_max:.4f}] | "
            f"use20%:[{u_min:.2f},{u_max:.2f}]",
            console=console,
        )

        if master_process and lit_experiment is not None:
            metrics = {f"moe_diag_{k}": float(layer_diag[k]) for k in ET_DIAG_KEYS}
            metrics["moe_diag_router_grad_norm_mean"] = float(_mean_or_zero(router_grad))
            metrics["moe_diag_router_grad_norm_min"] = float(r_min)
            metrics["moe_diag_router_grad_norm_max"] = float(r_max)
            metrics["moe_diag_expert_grad_norm_mean"] = float(_mean_or_zero(expert_grad))
            metrics["moe_diag_expert_grad_norm_min"] = float(e_min)
            metrics["moe_diag_expert_grad_norm_max"] = float(e_max)
            for idx, value in enumerate(router_grad):
                metrics[f"moe_diag_router_grad_norm_e{idx}"] = float(value)
            for idx, value in enumerate(expert_grad):
                metrics[f"moe_diag_expert_grad_norm_e{idx}"] = float(value)
            for idx, value in enumerate(usage_window):
                metrics[f"moe_diag_expert_usage_w20_e{idx}"] = float(value)

            try:
                lit_experiment.log_metrics(metrics, step=step)
            except Exception as e:
                print_fn(f"litlogger log_metrics failed: {e}", console=True)
