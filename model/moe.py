"""Expert-Threshold (ET) Mixture-of-Experts routing layer and aux loss."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from training.relu2 import relu2
from torch import Tensor, nn

from model.layers import ExpertMLP, _repo_matrix_std
from training.bmm_nt import bmm_nt
from training.moe_kernels import moe_build_csr, moe_gather_csr, moe_weighted_scatter_csr


def _apply_router_activation(
    router_logits: Tensor,
    activation: str,
    granularity: int,
    include_shared: bool,
) -> tuple[Tensor, Tensor | None]:
    if activation == "sigmoid":
        return torch.sigmoid(router_logits), None
    if activation == "relu":
        return F.relu(router_logits), None
    # BUG (deferred): softmax_k normalizes over dim=0 (tokens), collapsing to 1.0 at T=1 decode and leaking across tokens.
    if activation == "softmax_k":
        return F.softmax(router_logits, dim=0), None
    if activation == "softmax_e":
        if not include_shared:
            return F.softmax(router_logits, dim=-1), None
        anchor = torch.zeros(router_logits.size(0), 1, device=router_logits.device, dtype=router_logits.dtype)
        all_weights = F.softmax(torch.cat([anchor, router_logits], dim=-1), dim=-1)
        return all_weights[:, 1:], all_weights[:, 0]
    if activation == "softmax_e_shared_out":
        if not include_shared:
            return F.softmax(router_logits, dim=-1), None
        anchor = torch.zeros(router_logits.size(0), 1, device=router_logits.device, dtype=router_logits.dtype)
        all_weights = F.softmax(torch.cat([anchor, router_logits], dim=-1), dim=-1)
        shared_weights = torch.full(
            (router_logits.size(0),),
            1.0 / float(granularity),
            device=router_logits.device,
            dtype=router_logits.dtype,
        )
        return all_weights[:, 1:], shared_weights
    raise ValueError(f"Unsupported ET router activation: {activation}")




class ExpertThresholdMoeLayer(nn.Module):
    def __init__(self, dim: int, num_experts: int, config):
        super().__init__()
        self.config = config
        self.use_shared_expert = bool(getattr(config, "use_shared_expert", False))
        self.num_experts = num_experts
        self.num_routed_experts = num_experts - 1 if self.use_shared_expert else num_experts
        if self.num_routed_experts <= 0:
            raise ValueError(
                f"num_experts must exceed shared expert count, got total={num_experts}, shared={self.use_shared_expert}"
            )
        self.expert_dim = int(config.moe_intermediate_size)
        self.granularity = int(getattr(config, "et_granularity", 2))
        self.expansion = int(getattr(config, "et_expansion", 8))
        self.router_activation = getattr(config, "et_router_activation", "sigmoid")
        self.selection_policy = getattr(config, "et_selection_policy", "topk")
        self.routing_mode = self.selection_policy
        self.cutoff_ema_alpha = float(getattr(config, "et_cutoff_ema_alpha", 0.99))
        self.capacity_factor = float(getattr(config, "et_capacity_factor", -1.0))
        self.route_chunk_size = max(1, int(getattr(config, "et_route_chunk_size", 8192)))
        self.enable_diag_metrics = not bool(getattr(config, "et_disable_diag_metrics", False))
        env_csr = os.environ.get("USE_TRITON_MOE_CSR")
        self.use_triton_moe_csr = (
            env_csr == "1" if env_csr is not None else bool(getattr(config, "use_triton_moe_csr", True))
        )
        env_bmm_nt = os.environ.get("USE_BMM_NT")
        self.use_bmm_nt = (
            env_bmm_nt == "1" if env_bmm_nt is not None else bool(getattr(config, "use_bmm_nt", True))
        )
        self.is_routed_moe = True

        self.router = nn.Linear(dim, self.num_routed_experts, bias=False)
        self.router.weight.label = "moe_gate"
        self.router.weight.lr_mul = float(getattr(config, "et_gate_lrm", 0.38))
        with torch.no_grad():
            self.router.weight.normal_(mean=0.0, std=1.0 / math.sqrt(dim))

        # Native 3D contiguous expert tensors [E, H, D] eliminate per-forward torch.stack copies
        # and per-expert gradient scatter/gather overhead. Per-expert init loop preserves exact RNG parity.
        self.expert_weight1 = nn.Parameter(
            torch.empty(self.num_routed_experts, self.expert_dim, dim, dtype=torch.bfloat16)
        )
        self.expert_weight2 = nn.Parameter(
            torch.empty(self.num_routed_experts, self.expert_dim, dim, dtype=torch.bfloat16)
        )
        self.expert_weight1.label = "mlp"
        self.expert_weight2.label = "mlp"
        std = _repo_matrix_std(self.expert_dim, dim)
        with torch.no_grad():
            for e in range(self.num_routed_experts):
                self.expert_weight1[e].normal_(mean=0.0, std=std)
            self.expert_weight2.zero_()
        self.shared_expert = ExpertMLP(dim, self.expert_dim) if self.use_shared_expert else None

        self.register_buffer("trace_cum", torch.zeros(self.num_experts, dtype=torch.long))
        self.register_buffer("cutoff_ema_raw", torch.zeros(self.num_routed_experts))
        self.register_buffer("cutoff_ema_updates", torch.zeros(1, dtype=torch.long))
        self.register_buffer("cutoff_accum_sum", torch.zeros(self.num_routed_experts), persistent=False)
        self.register_buffer("cutoff_accum_count", torch.zeros(1, dtype=torch.long), persistent=False)
        self.register_buffer("diag_sum_starvation_rate", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_capacity_overflow_rate", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_capacity_underflow_rate", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_tokens_with_no_expert", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_tokens_with_1_expert", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_tokens_with_2p_experts", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_cutoff_abs_deviation", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_router_logits_std", torch.zeros(1), persistent=False)
        self.register_buffer("diag_sum_gate_std", torch.zeros(1), persistent=False)
        self.register_buffer("diag_count", torch.zeros(1, dtype=torch.long), persistent=False)

    def _target_tokens_per_expert(self, n_tokens: int) -> int:
        if self.use_shared_expert:
            target = int(n_tokens * (self.granularity - 1) // (self.granularity * self.expansion))
        else:
            target = int(n_tokens // self.expansion)
        return min(max(target, 0), n_tokens)

    def _effective_cutoff(self) -> Tensor:
        updates = self.cutoff_ema_updates.to(device=self.cutoff_ema_raw.device, dtype=self.cutoff_ema_raw.dtype)
        alpha = self.cutoff_ema_raw.new_tensor(self.cutoff_ema_alpha)
        denom = 1.0 - torch.pow(alpha, updates)
        denom = denom.clamp_min(torch.finfo(self.cutoff_ema_raw.dtype).tiny)
        corrected = self.cutoff_ema_raw / denom
        return torch.where(updates > 0, corrected, self.cutoff_ema_raw)

    @property
    def cutoff_ema(self) -> Tensor:
        return self._effective_cutoff()

    def _accumulate_cutoffs(self, cutoffs: Tensor) -> None:
        if self.training:
            self.cutoff_accum_sum.add_(cutoffs.detach())
            self.cutoff_accum_count.add_(1)

    def finalize_cutoff_accumulation(self, apply_update: bool = True) -> None:
        if apply_update:
            has_data = self.cutoff_accum_count > 0
            count_f = self.cutoff_accum_count.to(self.cutoff_ema_raw.dtype).clamp_min(1.0)
            cutoff_mean = self.cutoff_accum_sum / count_f
            updated = self.cutoff_ema_raw * self.cutoff_ema_alpha + cutoff_mean * (1.0 - self.cutoff_ema_alpha)
            self.cutoff_ema_raw.copy_(torch.where(has_data, updated, self.cutoff_ema_raw))
            self.cutoff_ema_updates.add_(has_data.to(self.cutoff_ema_updates.dtype))
        self.cutoff_accum_sum.zero_()
        self.cutoff_accum_count.zero_()

    def sync_cutoff_state(self) -> Tensor:
        return self.cutoff_ema_raw

    def reset_step_diag_metrics(self) -> None:
        self.diag_sum_starvation_rate.zero_()
        self.diag_sum_capacity_overflow_rate.zero_()
        self.diag_sum_capacity_underflow_rate.zero_()
        self.diag_sum_tokens_with_no_expert.zero_()
        self.diag_sum_tokens_with_1_expert.zero_()
        self.diag_sum_tokens_with_2p_experts.zero_()
        self.diag_sum_cutoff_abs_deviation.zero_()
        self.diag_sum_router_logits_std.zero_()
        self.diag_sum_gate_std.zero_()
        self.diag_count.zero_()

    def _accumulate_step_diag_metrics(
        self,
        router_logits: Tensor,
        sorted_indices: Tensor,
        selected_weights: Tensor,
        route_counts: Tensor,
        cutoff_current: Tensor,
        above_counts: Tensor | None,
        capacity_bounds: tuple[int, int] | None,
    ) -> None:
        if (not self.enable_diag_metrics) or (not self.training):
            return

        with torch.no_grad():
            token_count = router_logits.shape[0]
            width = sorted_indices.shape[1]
            slots = torch.arange(width, device=router_logits.device).unsqueeze(0)
            valid_mask = slots < route_counts.unsqueeze(1)
            flat_indices = sorted_indices.reshape(-1)
            flat_valid = valid_mask.reshape(-1).to(dtype=torch.float32)
            token_fanout = torch.zeros(token_count, device=router_logits.device, dtype=torch.float32)
            token_fanout.scatter_add_(0, flat_indices, flat_valid)

            starvation_rate = (route_counts == 0).float().mean()
            tokens_with_no_expert = (token_fanout == 0).float().mean()
            tokens_with_1_expert = (token_fanout == 1).float().mean()
            tokens_with_2p_experts = (token_fanout >= 2).float().mean()

            if capacity_bounds is not None and above_counts is not None:
                k_min, k_max = capacity_bounds
                capacity_overflow_rate = (above_counts > k_max).float().mean()
                capacity_underflow_rate = (above_counts < k_min).float().mean()
            else:
                capacity_overflow_rate = router_logits.new_tensor(0.0)
                capacity_underflow_rate = router_logits.new_tensor(0.0)

            cutoff_ema = self._effective_cutoff().to(dtype=cutoff_current.dtype, device=cutoff_current.device)
            cutoff_abs_deviation = torch.abs(cutoff_current - cutoff_ema).mean()

            router_logits_std = router_logits.float().std(unbiased=False)

            valid_float = valid_mask.to(dtype=torch.float32)
            valid_count = valid_float.sum()
            weights = selected_weights.float()
            gate_mean = (weights * valid_float).sum() / valid_count.clamp_min(1.0)
            gate_var = ((weights - gate_mean).pow(2) * valid_float).sum() / valid_count.clamp_min(1.0)
            gate_std = torch.sqrt(gate_var)

            self.diag_sum_starvation_rate.add_(starvation_rate)
            self.diag_sum_capacity_overflow_rate.add_(capacity_overflow_rate)
            self.diag_sum_capacity_underflow_rate.add_(capacity_underflow_rate)
            self.diag_sum_tokens_with_no_expert.add_(tokens_with_no_expert)
            self.diag_sum_tokens_with_1_expert.add_(tokens_with_1_expert)
            self.diag_sum_tokens_with_2p_experts.add_(tokens_with_2p_experts)
            self.diag_sum_cutoff_abs_deviation.add_(cutoff_abs_deviation.float())
            self.diag_sum_router_logits_std.add_(router_logits_std.float())
            self.diag_sum_gate_std.add_(gate_std.float())
            self.diag_count.add_(1)

    def pop_step_diag_metrics(self) -> dict[str, float]:
        count = int(self.diag_count.item())
        if count <= 0:
            return {"_count": 0.0}

        inv = 1.0 / float(count)
        metrics = {
            "_count": 1.0,
            "starvation_rate": float((self.diag_sum_starvation_rate * inv).item()),
            "capacity_overflow_rate": float((self.diag_sum_capacity_overflow_rate * inv).item()),
            "capacity_underflow_rate": float((self.diag_sum_capacity_underflow_rate * inv).item()),
            "tokens_with_no_expert": float((self.diag_sum_tokens_with_no_expert * inv).item()),
            "tokens_with_1_expert": float((self.diag_sum_tokens_with_1_expert * inv).item()),
            "tokens_with_2+_experts": float((self.diag_sum_tokens_with_2p_experts * inv).item()),
            "cutoff_abs_deviation": float((self.diag_sum_cutoff_abs_deviation * inv).item()),
            "router_logits_std": float((self.diag_sum_router_logits_std * inv).item()),
            "gate_std": float((self.diag_sum_gate_std * inv).item()),
        }
        self.reset_step_diag_metrics()
        return metrics

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        w1_key = f"{prefix}expert_weight1"
        w2_key = f"{prefix}expert_weight2"
        legacy_0_w1 = f"{prefix}experts.0.weight1"
        if w1_key not in state_dict and legacy_0_w1 in state_dict:
            w1_list = [state_dict.pop(f"{prefix}experts.{e}.weight1") for e in range(self.num_routed_experts)]
            w2_list = [state_dict.pop(f"{prefix}experts.{e}.weight2") for e in range(self.num_routed_experts)]
            state_dict[w1_key] = torch.stack(w1_list, dim=0)
            state_dict[w2_key] = torch.stack(w2_list, dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _stack_expert_weights(self, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        weight1 = self.expert_weight1 if self.expert_weight1.dtype == dtype else self.expert_weight1.to(dtype)
        weight2 = self.expert_weight2 if self.expert_weight2.dtype == dtype else self.expert_weight2.to(dtype)
        return weight1, weight2

    def _current_policy(self) -> str:
        return "threshold" if (not self.training or self.selection_policy == "threshold") else "topk"

    def _route_topk(self, router_logits: Tensor, all_weights: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        n_tokens = router_logits.shape[0]
        k_target = self._target_tokens_per_expert(n_tokens)
        k_select = max(1, min(k_target, n_tokens))
        topk_values, topk_indices = torch.topk(router_logits.transpose(0, 1), k=k_select, dim=1, sorted=True)
        cutoff_current = torch.zeros(self.num_routed_experts, device=router_logits.device, dtype=router_logits.dtype)
        if k_target > 0:
            cutoff_current = topk_values[:, k_target - 1]
            self._accumulate_cutoffs(cutoff_current)
        route_counts = torch.full(
            (self.num_routed_experts,),
            k_target,
            device=router_logits.device,
            dtype=torch.long,
        )
        selected_weights = torch.gather(all_weights.transpose(0, 1), dim=1, index=topk_indices)
        return topk_indices, selected_weights, route_counts, cutoff_current

    def _route_threshold(
        self,
        router_logits: Tensor,
        all_weights: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, tuple[int, int] | None]:
        n_tokens = router_logits.shape[0]
        cutoff = self._effective_cutoff().to(dtype=router_logits.dtype, device=router_logits.device)
        above_mask = router_logits >= cutoff.unsqueeze(0)
        above_counts = above_mask.sum(dim=0)
        cutoff_current = cutoff
        capacity_bounds: tuple[int, int] | None = None

        if self.training:
            k_target = self._target_tokens_per_expert(n_tokens)
            if self.capacity_factor >= 0.0:
                k_min = int(k_target * (1.0 - self.capacity_factor))
                k_max = int(k_target * (1.0 + self.capacity_factor))
                if k_max < k_min:
                    k_max = k_min
                width = max(1, min(k_max, n_tokens))
                sorted_values, sorted_indices = torch.topk(
                    router_logits.transpose(0, 1),
                    k=width,
                    dim=1,
                    sorted=True,
                )
                if k_target > 0:
                    kth_idx = min(k_target, width) - 1
                    cutoff_current = sorted_values[:, kth_idx]
                    self._accumulate_cutoffs(cutoff_current)
                route_counts = torch.clamp(above_counts, min=k_min, max=k_max)
                capacity_bounds = (k_min, k_max)
            else:
                sorted_values, sorted_indices = torch.sort(router_logits.transpose(0, 1), dim=1, descending=True)
                if k_target > 0:
                    cutoff_current = sorted_values[:, min(k_target, n_tokens) - 1]
                    self._accumulate_cutoffs(cutoff_current)
                route_counts = above_counts
        else:
            sorted_indices = torch.argsort(router_logits.transpose(0, 1), dim=1, descending=True)
            route_counts = above_counts

        selected_weights = torch.gather(all_weights.transpose(0, 1), dim=1, index=sorted_indices)
        return sorted_indices, selected_weights, route_counts, cutoff_current, above_counts, capacity_bounds

    def _dispatch_sorted(
        self,
        x_flat: Tensor,
        sorted_indices: Tensor,
        selected_weights: Tensor,
        route_counts: Tensor,
        *,
        all_valid: bool = False,
        shared_out: Tensor | None = None,
        out_bf16: bool = False,
    ) -> Tensor:
        token_count, model_dim = x_flat.shape
        width = sorted_indices.shape[1]

        if self.training:
            with torch.no_grad():
                self.trace_cum[: self.num_routed_experts].add_(route_counts.to(dtype=self.trace_cum.dtype))
                if self.use_shared_expert:
                    self.trace_cum[self.num_routed_experts].add_(token_count)

        weight1, weight2 = self._stack_expert_weights(x_flat.dtype)

        if self.use_triton_moe_csr and x_flat.is_cuda and width <= self.route_chunk_size:
            flat_indices = sorted_indices.reshape(-1)
            perm, offs = moe_build_csr(flat_indices, token_count)
            x_chunk = moe_gather_csr(x_flat, flat_indices, perm, offs).view(
                self.num_routed_experts, width, model_dim
            )
            if not all_valid:
                slots = torch.arange(width, device=x_flat.device).unsqueeze(0)
                valid_mask = slots < route_counts.unsqueeze(1)
                x_chunk = x_chunk * valid_mask.unsqueeze(-1).to(dtype=x_chunk.dtype)
                eff_weights = (selected_weights.float() * valid_mask.float()).reshape(-1)
            else:
                eff_weights = selected_weights.float().reshape(-1)

            hidden = bmm_nt(x_chunk, weight1) if self.use_bmm_nt else torch.bmm(x_chunk, weight1.transpose(1, 2))
            hidden = relu2(hidden)
            out_chunk = torch.bmm(hidden, weight2)

            return moe_weighted_scatter_csr(
                out_chunk.reshape(-1, model_dim),
                eff_weights,
                flat_indices,
                perm,
                offs,
                token_count,
                shared_out=shared_out,
                out_bf16=out_bf16,
            )

        results = torch.zeros((token_count, model_dim), device=x_flat.device, dtype=torch.float32)

        if all_valid:
            for start in range(0, width, self.route_chunk_size):
                end = min(start + self.route_chunk_size, width)
                idx_chunk = sorted_indices[:, start:end]
                flat_indices = idx_chunk.reshape(-1)
                x_chunk = x_flat.index_select(0, flat_indices).view(self.num_routed_experts, end - start, model_dim)

                hidden = bmm_nt(x_chunk, weight1) if self.use_bmm_nt else torch.bmm(x_chunk, weight1.transpose(1, 2))
                hidden = relu2(hidden)
                out_chunk = torch.bmm(hidden, weight2)

                weighted_chunk = out_chunk.float() * selected_weights[:, start:end].float().unsqueeze(-1)
                results.index_add_(0, flat_indices, weighted_chunk.reshape(-1, model_dim))
            if shared_out is not None:
                results = results + shared_out.float()
            return results.to(x_flat.dtype) if out_bf16 else results

        slots = torch.arange(width, device=x_flat.device).unsqueeze(0)
        valid_mask = slots < route_counts.unsqueeze(1)

        for start in range(0, width, self.route_chunk_size):
            end = min(start + self.route_chunk_size, width)
            idx_chunk = sorted_indices[:, start:end]
            valid_chunk = valid_mask[:, start:end]

            flat_indices = idx_chunk.reshape(-1)
            x_chunk = x_flat.index_select(0, flat_indices).view(self.num_routed_experts, end - start, model_dim)
            x_chunk = x_chunk * valid_chunk.unsqueeze(-1).to(dtype=x_chunk.dtype)

            hidden = bmm_nt(x_chunk, weight1) if self.use_bmm_nt else torch.bmm(x_chunk, weight1.transpose(1, 2))
            hidden = relu2(hidden)
            out_chunk = torch.bmm(hidden, weight2)

            weighted_chunk = out_chunk.float()
            weighted_chunk = weighted_chunk * selected_weights[:, start:end].float().unsqueeze(-1)
            weighted_chunk = weighted_chunk * valid_chunk.unsqueeze(-1).to(dtype=weighted_chunk.dtype)

            results.index_add_(0, flat_indices, weighted_chunk.reshape(-1, model_dim))

        if shared_out is not None:
            results = results + shared_out.float()
        return results.to(x_flat.dtype) if out_bf16 else results

    def _dispatch_single_token_threshold(
        self,
        x_flat: Tensor,
        router_logits: Tensor,
        all_weights: Tensor,
    ) -> Tensor:
        """Sparse single-token eval dispatch: evaluate only experts above threshold without weight stacking."""
        cutoff = self._effective_cutoff().to(dtype=router_logits.dtype, device=router_logits.device)
        active_mask = router_logits[0] >= cutoff
        active_indices = torch.nonzero(active_mask, as_tuple=False).flatten().tolist()

        if self.training:
            with torch.no_grad():
                self.trace_cum[: self.num_routed_experts].add_(active_mask.to(dtype=self.trace_cum.dtype))
                if self.use_shared_expert:
                    self.trace_cum[self.num_routed_experts].add_(1)

        results = torch.zeros((1, x_flat.shape[1]), device=x_flat.device, dtype=torch.float32)
        for expert_idx in active_indices:
            w1 = self.expert_weight1[expert_idx].type_as(x_flat)
            w2 = self.expert_weight2[expert_idx].type_as(x_flat)
            h = relu2(F.linear(x_flat, w1))
            expert_out = F.linear(h, w2.T).float()
            results.add_(expert_out * all_weights[0, expert_idx].float())

        return results

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        x_flat = inputs.view(-1, inputs.shape[-1])
        router_logits = self.router(x_flat).float()
        all_weights, shared_weights = _apply_router_activation(
            router_logits,
            self.router_activation,
            self.granularity,
            self.use_shared_expert,
        )

        policy = self._current_policy()
        if not self.training and policy == "threshold" and x_flat.size(0) == 1:
            results = self._dispatch_single_token_threshold(x_flat, router_logits, all_weights)
        else:
            if policy == "topk":
                sorted_indices, selected_weights, route_counts, cutoff_current = self._route_topk(router_logits, all_weights)
                above_counts = None
                capacity_bounds = None
            else:
                sorted_indices, selected_weights, route_counts, cutoff_current, above_counts, capacity_bounds = self._route_threshold(
                    router_logits,
                    all_weights,
                )

            self._accumulate_step_diag_metrics(
                router_logits=router_logits,
                sorted_indices=sorted_indices,
                selected_weights=selected_weights,
                route_counts=route_counts,
                cutoff_current=cutoff_current,
                above_counts=above_counts,
                capacity_bounds=capacity_bounds,
            )

            all_valid = policy == "topk" and self._target_tokens_per_expert(x_flat.shape[0]) > 0
            fuse_shared = (
                self.use_triton_moe_csr
                and x_flat.is_cuda
                and sorted_indices.shape[1] <= self.route_chunk_size
                and (not self.use_shared_expert or shared_weights is None)
            )
            if fuse_shared:
                shared_out = (
                    self.shared_expert(x_flat)
                    if (self.use_shared_expert and self.shared_expert is not None)
                    else None
                )
                results = self._dispatch_sorted(
                    x_flat,
                    sorted_indices,
                    selected_weights,
                    route_counts,
                    all_valid=all_valid,
                    shared_out=shared_out,
                    out_bf16=True,
                )
                return results.view_as(inputs), router_logits

            results = self._dispatch_sorted(
                x_flat, sorted_indices, selected_weights, route_counts, all_valid=all_valid
            )

        if self.use_shared_expert and self.shared_expert is not None:
            shared_out = self.shared_expert(x_flat)
            if shared_weights is None:
                results = results + shared_out.float()
            else:
                results = results + shared_out.float() * shared_weights.float().unsqueeze(-1)

        return results.to(dtype=x_flat.dtype).view_as(inputs), router_logits




def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2, 
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.
    """
    # accept only tensor gate_logits (either shape (L, T, E) or (L*T, E)) ===
    if gate_logits is None:
        return 0

    # now require tensor input (no tuples/lists). give clear error if wrong type.
    if not isinstance(gate_logits, torch.Tensor):
        raise ValueError(
            "load_balancing_loss_func now accepts only a tensor 'gate_logits' "
            "of shape (L, T, E) or (L*T, E). Please pass a single tensor, not a tuple/list."
        )
    compute_device = gate_logits.device

    # normalize to concatenated 2D tensor of shape (L*T, E)
    if gate_logits.dim() == 3:
        # (L, T, E) -> (L*T, E)
        concatenated_gate_logits = gate_logits.reshape(-1, gate_logits.size(-1)).to(compute_device)
    elif gate_logits.dim() == 2:
        # already (L*T, E)
        concatenated_gate_logits = gate_logits.to(compute_device)
    else:
        raise ValueError("gate_logits tensor must be 2D (L*T, E) or 3D (L, T, E)")

    routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)

        # Compute the mask that masks all padding tokens as 0 with the same shape of expert_mask
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )
        # Compute the mask that masks all padding tokens as 0 with the same shape of tokens_per_expert
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )
        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )
    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts

