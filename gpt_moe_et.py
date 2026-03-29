import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from gpt_moe_h import GPT as BaseGPT
from gpt_moe_h import MLP


def _apply_router_activation(router_logits: Tensor, activation: str) -> Tensor:
    if activation == "sigmoid":
        return torch.sigmoid(router_logits)
    if activation == "relu":
        return F.relu(router_logits)
    if activation == "softmax_k":
        return F.softmax(router_logits, dim=0)
    if activation == "softmax_e":
        return F.softmax(router_logits, dim=-1)
    raise ValueError(f"Unsupported ET router activation: {activation}")


class ExpertThresholdMoeLayer(nn.Module):
    def __init__(
        self,
        experts: list[nn.Module],
        gate: nn.Module,
        config,
        shared_expert: nn.Module | None = None,
        shared_expert_gate: nn.Module | None = None,
    ):
        super().__init__()
        assert len(experts) > 0
        self.experts = nn.ModuleList(experts)
        self.gate = gate
        self.gate.weight.label = "moe_gate"
        self.config = config
        self.num_experts = len(experts)
        self.granularity = int(getattr(config, "et_granularity", 1))
        self.expansion = int(getattr(config, "et_expansion", 8))
        self.router_activation = getattr(config, "et_router_activation", "sigmoid")
        self.selection_policy = getattr(config, "et_selection_policy", "threshold")
        self.routing_mode = self.selection_policy
        self.cutoff_ema_alpha = float(getattr(config, "et_cutoff_ema_alpha", 0.99))
        self.capacity_bound = float(getattr(config, "et_capacity_factor", 1.0))
        self.use_shared_expert = bool(config.use_shared_expert)

        max_tokens = int(getattr(config, "moe_max_tokens", config.seq_len))
        cap_factor = float(getattr(config, "moe_capacity_factor", 1.25))
        avg_routed_per_token = max(1, self.granularity - 1) if self.use_shared_expert else max(1, self.granularity)
        self.expert_capacity = max(
            1,
            math.ceil(cap_factor * max_tokens * avg_routed_per_token / self.num_experts),
        )

        if self.use_shared_expert:
            self.shared_expert = shared_expert if shared_expert is not None else MLP(
                config.hidden_size, config.moe_intermediate_size
            )
            self.shared_expert_gate = shared_expert_gate if shared_expert_gate is not None else nn.Linear(
                config.hidden_size, 1, bias=False, dtype=torch.bfloat16
            )
            self.shared_expert_gate.weight.label = "moe_shared_gate"

        self.register_buffer("trace_cum", torch.zeros(self.num_experts, dtype=torch.long))
        self.register_buffer("cutoff_ema_raw", torch.zeros(self.num_experts))
        self.register_buffer("cutoff_ema_updates", torch.zeros(1, dtype=torch.long))
        self.register_buffer("cutoff_accum_sum", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("cutoff_accum_count", torch.zeros(1, dtype=torch.long), persistent=False)

    def _stack_expert_weights(self, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        fc_w = torch.stack([expert.c_fc for expert in self.experts], dim=0).to(dtype)
        proj_w = torch.stack([expert.c_proj for expert in self.experts], dim=0).to(dtype)
        return fc_w, proj_w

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
        if self.cutoff_accum_count.item() == 0:
            return
        if apply_update:
            cutoff_mean = self.cutoff_accum_sum / self.cutoff_accum_count
            self.cutoff_ema_raw.mul_(self.cutoff_ema_alpha).add_(cutoff_mean, alpha=1 - self.cutoff_ema_alpha)
            self.cutoff_ema_updates.add_(1)
        self.cutoff_accum_sum.zero_()
        self.cutoff_accum_count.zero_()

    def sync_cutoff_state(self) -> Tensor:
        return self.cutoff_ema_raw

    def _build_route_table(self, gate_logits: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        n_tokens, n_experts = gate_logits.shape
        capacity = self.expert_capacity
        device = gate_logits.device

        k_select = min(capacity, n_tokens)
        topk_values, topk_indices = torch.topk(gate_logits.transpose(0, 1), k=k_select, dim=1, sorted=True)

        indices_batched = torch.zeros((n_experts, capacity), dtype=torch.long, device=device)
        values_batched = torch.full((n_experts, capacity), float("-inf"), dtype=gate_logits.dtype, device=device)
        if k_select > 0:
            indices_batched[:, :k_select] = topk_indices
            values_batched[:, :k_select] = topk_values

        slots = torch.arange(capacity, device=device).unsqueeze(0)
        if self.selection_policy == "topk":
            target_k = min(self._target_tokens_per_expert(n_tokens), capacity)
            valid_counts = torch.full((n_experts,), target_k, device=device, dtype=torch.long)
            valid_mask = slots < valid_counts.unsqueeze(1)
            if target_k > 0 and k_select > 0:
                self._accumulate_cutoffs(topk_values[:, target_k - 1])
            return indices_batched, values_batched, valid_mask

        cutoff = self._effective_cutoff().to(dtype=gate_logits.dtype, device=device)
        above_counts = (gate_logits >= cutoff.unsqueeze(0)).sum(dim=0)

        if self.training:
            target_k = self._target_tokens_per_expert(n_tokens)
            if target_k > 0 and k_select > 0:
                kth_idx = min(target_k, k_select) - 1
                self._accumulate_cutoffs(topk_values[:, kth_idx])

            if self.capacity_bound >= 0.0 and target_k > 0:
                k_min = int(target_k * (1.0 - self.capacity_bound))
                k_max = min(capacity, math.ceil(target_k * (1.0 + self.capacity_bound)))
                if k_max < k_min:
                    k_max = k_min
                valid_counts = torch.clamp(above_counts, min=k_min, max=k_max)
            else:
                valid_counts = torch.clamp(above_counts, max=capacity)
        else:
            valid_counts = torch.clamp(above_counts, max=capacity)

        valid_mask = slots < valid_counts.unsqueeze(1)
        return indices_batched, values_batched, valid_mask

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        inputs_squashed = inputs.view(-1, inputs.shape[-1])
        gate_logits = self.gate(inputs_squashed).float()
        route_weights = _apply_router_activation(gate_logits, self.router_activation).to(inputs_squashed.dtype)

        indices_batched, _values_batched, valid_mask = self._build_route_table(gate_logits)

        with torch.no_grad():
            self.trace_cum += valid_mask.sum(dim=1).to(self.trace_cum.dtype)

        selected_x = inputs_squashed[indices_batched]
        selected_x = selected_x * valid_mask.unsqueeze(-1)

        weights_t = route_weights.transpose(0, 1)
        selected_weights = weights_t.gather(1, indices_batched)
        selected_weights = selected_weights * valid_mask.to(selected_weights.dtype)

        fc_w, proj_w = self._stack_expert_weights(inputs_squashed.dtype)
        hidden = torch.bmm(selected_x, fc_w.transpose(1, 2))
        hidden = F.relu(hidden).square()
        expert_out = torch.bmm(hidden, proj_w)

        weighted_out = expert_out * selected_weights.unsqueeze(-1)

        results = torch.zeros_like(inputs_squashed)
        results.index_add_(0, indices_batched[valid_mask], weighted_out[valid_mask])

        if self.use_shared_expert:
            shared_out = self.shared_expert(inputs_squashed)
            shared_gate_out = self.shared_expert_gate(inputs_squashed)
            results += torch.sigmoid(torch.sigmoid(shared_gate_out)) * shared_out

        return results.view_as(inputs), gate_logits


class DenseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp = MLP(config.hidden_size, 4 * config.hidden_size)
        self.register_buffer("trace_cum", torch.zeros(config.num_experts, dtype=torch.long))

    def forward(self, inputs: Tensor) -> tuple[Tensor, None]:
        return self.mlp(inputs), None


class GPT(BaseGPT):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        num_heads: int,
        num_experts: int,
        num_experts_per_tok: int,
        head_dim: int,
        model_dim: int,
        seq_len: int,
        max_seq_len: int,
        use_paired_head: bool,
        block_size: int,
        world_size: int,
        device: str,
        config,
        ws: tuple | None = None,
        ):
        super().__init__(
            vocab_size=vocab_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            head_dim=head_dim,
            model_dim=model_dim,
            seq_len=seq_len,
            max_seq_len=max_seq_len,
            use_paired_head=use_paired_head,
            block_size=block_size,
            world_size=world_size,
            device=device,
            config=config,
            ws=ws,
        )

        self.first_layer_dense = bool(getattr(config, "first_layer_dense", True))
        for block in self.blocks:
            old_moe = block.moe
            block.moe = ExpertThresholdMoeLayer(
                experts=list(old_moe.experts),
                gate=old_moe.gate,
                config=config,
                shared_expert=getattr(old_moe, "shared_expert", None),
                shared_expert_gate=getattr(old_moe, "shared_expert_gate", None),
            )

        if self.first_layer_dense and len(self.blocks) > 0:
            self.blocks[0].moe = DenseMoeBlock(config)

        self.set_moe_routing_mode(getattr(config, "et_selection_policy", "topk"))

    def set_moe_routing_mode(self, mode: str) -> None:
        if mode not in {"topk", "threshold"}:
            raise ValueError(f"ET routing mode must be 'topk' or 'threshold', got {mode}")
        for block in self.blocks:
            if getattr(block, "moe", None) is not None:
                block.moe.selection_policy = mode
                block.moe.routing_mode = mode

    def step_complete(self, step: int, ema_start_steps: int, threshold_warmup_steps: int) -> None:
        apply_update = step >= ema_start_steps
        for block in self.blocks:
            finalize = getattr(block.moe, "finalize_cutoff_accumulation", None)
            if callable(finalize):
                finalize(apply_update=apply_update)

        if threshold_warmup_steps < 0:
            return
        if step < threshold_warmup_steps:
            return
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
            return

        world_size = dist.get_world_size()
        for block in self.blocks:
            cutoff_state = getattr(block.moe, "cutoff_ema_raw", None)
            if cutoff_state is None:
                continue
            dist.all_reduce(cutoff_state, op=dist.ReduceOp.SUM)
            cutoff_state.div_(world_size)
