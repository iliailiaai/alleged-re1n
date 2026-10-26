import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from common import print0
from gpt_moe_h import (
    GPT as LegacyGPT,
    AttnArgs,
    CastedLinear,
    CausalSelfAttention,
    PairedHeadCausalSelfAttention,
    Yarn,
    YarnPairedHead,
    load_balancing_loss_func,
    next_multiple_of_n,
    norm,
)
from training_schedulers import ForwardScheduleConfig


from moe_et_layer import DenseMLP, ExpertMLP, ExpertThresholdMoeLayer, _apply_router_activation
from dp_utils import synchronize_cutoff_accumulators


class DenseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp = DenseMLP(config.hidden_size)
        self.is_routed_moe = False
        self.register_buffer("trace_cum", torch.zeros(config.num_experts, dtype=torch.long))

    def forward(self, inputs: Tensor) -> tuple[Tensor, None]:
        return self.mlp(inputs), None


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_experts: int,
        num_experts_per_tok: int,
        head_dim: int,
        num_heads: int,
        layer_idx: int,
        local_idx: int,
        is_tail: bool,
        use_paired_head: bool,
        seq_len: int,
        max_seq_len: int,
        config,
    ):
        super().__init__()
        has_attn = (local_idx != 6) or is_tail
        if use_paired_head:
            self.attn = PairedHeadCausalSelfAttention(dim, head_dim, num_heads, layer_idx, seq_len, max_seq_len) if has_attn else None
        else:
            self.attn = CausalSelfAttention(dim, head_dim, num_heads, layer_idx, seq_len, max_seq_len) if has_attn else None

        top_moe_layers = max(0, int(getattr(config, "et_top_moe_layers", 0)))
        if top_moe_layers > 0:
            total_layers = int(getattr(config, "num_layers", 0))
            moe_start = max(0, total_layers - min(total_layers, top_moe_layers))
            use_routed_moe = layer_idx >= moe_start
        else:
            use_routed_moe = not (bool(getattr(config, "first_layer_dense", True)) and local_idx == 0)

        if use_routed_moe:
            self.moe = ExpertThresholdMoeLayer(dim=dim, num_experts=num_experts, config=config)
        else:
            self.moe = DenseMoeBlock(config)

    def forward(self, x: Tensor, attn_args: AttnArgs):
        layer_gate_logits = None
        if self.attn is not None:
            x = x + self.attn(norm(x), attn_args)
        if self.moe is not None:
            expert_out, layer_gate_logits = self.moe(norm(x))
            x = x + expert_out
        return x, layer_gate_logits


class GPT(nn.Module):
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
        super().__init__()
        self.num_layers = num_layers
        self.macro_blocks = max(1, int(getattr(config, "macro_blocks", 1)))
        self.macro_block_size = int(getattr(config, "macro_block_size", num_layers if self.macro_blocks == 1 else 11))
        self.base_layers = self.macro_blocks * self.macro_block_size
        self.block_size = block_size
        self.ws = ws
        self.device = device
        self.config = config
        self.first_layer_dense = bool(getattr(config, "first_layer_dense", True))
        self.disable_mtp = bool(getattr(config, "et_disable_mtp", False))
        self.disable_keyoffset = bool(getattr(config, "et_disable_keyoffset", False))
        self.disable_smear = bool(getattr(config, "et_disable_smear", False))
        self.disable_ws_schedule = bool(getattr(config, "et_disable_ws_schedule", False))
        self.disable_value_embeds = bool(getattr(config, "et_disable_value_embeds", False))
        self.disable_cap_logits = bool(getattr(config, "et_disable_cap_logits", False))
        self.disable_diag_metrics = bool(getattr(config, "et_disable_diag_metrics", False))
        self.top_moe_layers = max(0, int(getattr(config, "et_top_moe_layers", 0)))
        self._static_ws_short: int | None = None
        self._static_ws_long: int | None = None
        if self.top_moe_layers > num_layers:
            self.top_moe_layers = num_layers
        if self.top_moe_layers > 0:
            print0(f"Top-MoE mode enabled: top {self.top_moe_layers}/{num_layers} layers routed ET")
        self.num_routed_experts = config.num_experts - 1 if bool(getattr(config, "use_shared_expert", False)) else config.num_experts
        vocab_size = next_multiple_of_n(vocab_size, n=128)

        self.smear_gate = CastedLinear(12, 1)
        self.smear_gate.weight.label = "smear_gate"
        self.smear_gate.weight.lr_mul = 0.01
        self.smear_gate.weight.wd_mul = 0.0

        self.skip_gate = CastedLinear(12, 1)
        self.skip_gate.weight.label = "skip_gate"
        self.skip_gate.weight.lr_mul = 0.05
        self.skip_gate.weight.wd_mul = 0.0

        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        for embed in self.value_embeds:
            nn.init.zeros_(embed.weight)
            embed.weight.label = "value_embed"

        n_attn_gates = (self.macro_block_size - 1) * self.macro_blocks + self.top_moe_layers
        n_ve_gates = n_attn_gates // 2
        self.attn_gate_bank = nn.Parameter(torch.zeros(n_attn_gates, num_heads, 12))
        self.attn_gate_bank.label = "attn_gate_bank"
        self.ve_gate_bank = nn.Parameter(torch.zeros(n_ve_gates, num_heads, 12))
        self.ve_gate_bank.label = "ve_gate_bank"

        self.paired_head_layers = [0, 2, 5, 9] if use_paired_head else []
        if use_paired_head:
            print0("Paired Head On")
        else:
            print0("Paired Head Off")
        if self.macro_blocks > 1:
            print0(f"Macro-block mode: {self.macro_blocks} x {self.macro_block_size} = {self.base_layers} layers")

        self.blocks = nn.ModuleList(
            [
                Block(
                    model_dim,
                    num_experts,
                    num_experts_per_tok,
                    head_dim,
                    num_heads,
                    i,
                    i % self.macro_block_size,
                    i >= self.base_layers,
                    (i < self.base_layers) and ((i % self.macro_block_size) in self.paired_head_layers),
                    seq_len,
                    max_seq_len,
                    config,
                )
                for i in range(num_layers)
            ]
        )
        self.yarn = Yarn(head_dim, max_seq_len, block_size, device)
        self.yarn_paired_head = YarnPairedHead(head_dim, max_seq_len, block_size, device)
        if self.disable_ws_schedule:
            print0("WS schedule disabled: keeping startup ws values fixed")
            self.yarn.apply = lambda *args, **kwargs: None
            self.yarn_paired_head.apply = lambda *args, **kwargs: None
        if self.disable_value_embeds:
            print0("Value embeds disabled")
        if self.disable_cap_logits:
            print0("Logits soft-cap disabled")
        if self.disable_diag_metrics:
            print0("ET diagnostic metrics disabled")

        use_fp8 = not os.environ.get("DISABLE_FP8", False)
        self.lm_head = CastedLinear(
            model_dim,
            vocab_size,
            use_fp8=use_fp8,
            x_s=100 / 448,
            w_s=1.6 / 448,
            grad_s=0.75 / 448,
        )
        nn.init.normal_(self.lm_head.weight, mean=0, std=0.005)
        self.lm_head.weight.label = "lm_head"

        self.embed = nn.Embedding(vocab_size, model_dim)
        self.embed.weight.label = "embed"

        self.x0_lambdas = nn.Parameter(torch.zeros(num_layers))
        self.x0_lambdas.label = "x0_lambdas"
        self.x0_lambdas.lr_mul = 5.0
        self.x0_lambdas.wd_mul = 0.0

        pad = (-num_layers * 3 - 3) % world_size
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    1.1 * torch.ones(num_layers),
                    *[torch.tensor([0.5, 1.0]) for _ in range(num_layers)],
                    torch.zeros(1),
                    0.5 * torch.ones(1),
                    -1.5 * torch.ones(1),
                    torch.ones(pad),
                ]
            )
        )
        self.scalars.label = "scalars"

        for param in self.value_embeds.parameters():
            param.lr_mul = 75.0
            param.wd_mul = 5.0
        for param in self.embed.parameters():
            param.wd_mul = 150.0
        for param in self.lm_head.parameters():
            param.wd_mul = 150.0
        self.scalars.lr_mul = 5.0
        self.scalars.wd_mul = 0.0

        self.split_embed = False
        self.set_moe_routing_mode(getattr(config, "et_selection_policy", "topk"))

    def reset_step_diagnostic_metrics(self) -> None:
        for block in self.blocks:
            reset_fn = getattr(getattr(block, "moe", None), "reset_step_diag_metrics", None)
            if callable(reset_fn):
                reset_fn()

    def pop_step_diagnostic_metrics(self) -> dict[str, float]:
        keys = [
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
        sums = {k: 0.0 for k in keys}
        count = 0
        for block in self.blocks:
            pop_fn = getattr(getattr(block, "moe", None), "pop_step_diag_metrics", None)
            if not callable(pop_fn):
                continue
            layer_metrics = pop_fn()
            if float(layer_metrics.get("_count", 0.0)) <= 0.0:
                continue
            count += 1
            for key in keys:
                sums[key] += float(layer_metrics.get(key, 0.0))
        if count == 0:
            return {k: 0.0 for k in keys}
        inv = 1.0 / float(count)
        return {k: v * inv for k, v in sums.items()}

    def set_moe_routing_mode(self, mode: str) -> None:
        if mode not in {"topk", "threshold"}:
            raise ValueError(f"ET routing mode must be 'topk' or 'threshold', got {mode}")
        for block in self.blocks:
            if getattr(block, "moe", None) is not None and getattr(block.moe, "is_routed_moe", False):
                block.moe.selection_policy = mode
                block.moe.routing_mode = mode

    def set_routing_mode(self, mode: str) -> None:
        self.set_moe_routing_mode(mode)

    def step_complete(self, step: int, ema_start_steps: int, threshold_warmup_steps: int) -> None:
        # Merge the same microbatch statistics used by a single-replica step.
        # Do this BEFORE EMA and also before switching to threshold routing.
        layers = [block.moe for block in self.blocks
                  if hasattr(block.moe, "finalize_cutoff_accumulation")]
        if getattr(self.config, "et_sync_cutoff_state", True):
            synchronize_cutoff_accumulators(layers)
        for layer in layers:
            layer.finalize_cutoff_accumulation(apply_update=step >= ema_start_steps)

    def forward(
        self,
        input_seq: Tensor,
        target_seq: Tensor = None,
        seqlens: Tensor = None,
        schedule_cfg: ForwardScheduleConfig = None,
        step: int = None,
        pos: Tensor = None,
    ):
        assert input_seq.ndim == 1

        if schedule_cfg:
            mtp_weights, ws_short_cfg, ws_long_cfg = schedule_cfg.mtp_weights, schedule_cfg.ws_short, schedule_cfg.ws_long
            n_predict = mtp_weights.size(0) if mtp_weights is not None else 1
        else:
            mtp_weights = None
            ws_short_cfg, ws_long_cfg = self.ws
            n_predict = 1
        if self.disable_ws_schedule:
            if self._static_ws_short is None or self._static_ws_long is None:
                self._static_ws_short = int(ws_short_cfg)
                self._static_ws_long = int(ws_long_cfg)
            ws_short, ws_long = self._static_ws_short, self._static_ws_long
        else:
            ws_short, ws_long = ws_short_cfg, ws_long_cfg
        if self.disable_mtp:
            n_predict = 1

        skip_connections = []

        resid_lambdas = self.scalars[: 1 * self.num_layers]
        x0_lambdas = self.x0_lambdas
        sa_lambdas = self.scalars[1 * self.num_layers : 3 * self.num_layers].view(-1, 2)
        smear_lambda = self.scalars[3 * self.num_layers]
        backout_lambda = self.scalars[3 * self.num_layers + 1]
        skip_lambda = self.scalars[3 * self.num_layers + 2]

        short_bm = ws_short * self.block_size
        long_bm = ws_long * self.block_size
        mbs = self.macro_block_size

        # Local 11-layer block pattern: [S,S,S,L,S,S,None,S,S,S,L]
        bm_local = [short_bm] * mbs
        bm_local[3] = long_bm
        bm_local[6] = None
        bm_local[-1] = long_bm
        ko_local = [b == long_bm for b in bm_local]
        if self.disable_keyoffset:
            ko_local = [False for _ in ko_local]

        # local L -> ve_raw index, attn-gate row-within-block, ve-gate row-within-block
        ve_local_map = {0: 1, 1: 2, 8: 0, 9: 1, 10: 2}
        attn_gate_local_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 6, 8: 7, 9: 8, 10: 9}
        ve_gate_local_map = {0: 0, 1: 1, 8: 2, 9: 3, 10: 4}

        if self.split_embed:
            x = self.embed(input_seq)
        else:
            x = F.embedding(input_seq, self.lm_head.weight)
        value_embed_scale = 0.0 if self.disable_value_embeds else 1.0
        ve_raw = [value_embed(input_seq) * value_embed_scale for value_embed in self.value_embeds]

        smear_scale = 0.0 if self.disable_smear else 1.0
        smear_lambda_eff = smear_lambda * smear_scale
        smear_gate_out = smear_lambda_eff * torch.sigmoid(self.smear_gate(x[1:, : self.smear_gate.weight.size(-1)]))
        if pos is not None:
            smear_gate_out = smear_gate_out * (pos[1:] != 0).to(x.dtype)[:, None]
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0_global = norm(x[None])

        ag = [w.bfloat16() for w in self.attn_gate_bank.unbind(0)]
        veg = [w.bfloat16() for w in self.ve_gate_bank.unbind(0)]

        # Build per-global-layer lists (length num_layers) for ve / attn_gate / ve_gate / bm / key_offset
        ve_list = [None] * self.num_layers
        attn_gates = [None] * self.num_layers
        ve_gates = [None] * self.num_layers
        bm_sizes = [None] * self.num_layers
        key_offset = [None] * self.num_layers
        for b in range(self.macro_blocks):
            base = b * mbs
            ag_base = b * (mbs - 1)
            veg_base = b * 5
            for local in range(mbs):
                i = base + local
                bm_sizes[i] = bm_local[local]
                key_offset[i] = ko_local[local]
                if local in ve_local_map:
                    ve_list[i] = ve_raw[ve_local_map[local]]
                if local in attn_gate_local_map:
                    attn_gates[i] = ag[ag_base + attn_gate_local_map[local]]
                if local in ve_gate_local_map:
                    ve_gates[i] = veg[veg_base + ve_gate_local_map[local]]

        # tail (top_moe layers, only when macro_blocks==1 and top_moe>0)
        base_attn_count = (mbs - 1) * self.macro_blocks
        for t_idx, i in enumerate(range(self.base_layers, self.num_layers)):
            is_last = (i == self.num_layers - 1)
            bm_sizes[i] = long_bm if is_last else short_bm
            key_offset[i] = (bm_sizes[i] == long_bm) and not self.disable_keyoffset
            ve_list[i] = None
            ve_gates[i] = None
            attn_gates[i] = ag[base_attn_count + t_idx]

        batch_size, sequence_length, _ = x0_global.shape
        token_count = batch_size * sequence_length
        routed_layers = sum(1 for block in self.blocks if getattr(block.moe, "is_routed_moe", False))
        gate_logits_tensor = None
        if routed_layers > 0:
            gate_logits_tensor = torch.zeros(
                (routed_layers, token_count, self.num_routed_experts),
                device=x0_global.device,
                dtype=torch.float32,
            )
            moe_write_idx = 0

        for b in range(self.macro_blocks):
            if b == 0:
                x = x0 = x0_global
            else:
                x = x0 = norm(x)
            skip_connections = []
            x_backout = None
            for local in range(mbs):
                i = b * mbs + local
                yarn = self.yarn_paired_head if local in self.paired_head_layers else self.yarn
                attn_args = AttnArgs(
                    ve=ve_list[i],
                    sa_lambdas=sa_lambdas[i],
                    seqlens=seqlens,
                    bm_size=bm_sizes[i],
                    yarn=yarn,
                    key_offset=key_offset[i],
                    attn_gate_w=attn_gates[i],
                    ve_gate_w=ve_gates[i],
                    pos=pos,
                )
                if local == 6:
                    skip_gate_out = torch.sigmoid(skip_lambda) * 2 * torch.sigmoid(
                        self.skip_gate(x0[..., : self.skip_gate.weight.size(-1)])
                    )
                    x = x + skip_gate_out * skip_connections.pop()
                if local == 0:
                    x = (resid_lambdas[i] + x0_lambdas[i]) * x
                else:
                    x = resid_lambdas[i] * x + x0_lambdas[i] * x0

                x, layer_gate_logits = self.blocks[i](x, attn_args)

                if layer_gate_logits is not None and gate_logits_tensor is not None:
                    gate_logits_tensor[moe_write_idx].copy_(layer_gate_logits)
                    moe_write_idx += 1

                if local == 3:
                    skip_connections.append(x)
                if local == 7:
                    x_backout = x
            x = x - backout_lambda * x_backout

        for i in range(self.base_layers, self.num_layers):
            attn_args = AttnArgs(
                ve=None,
                sa_lambdas=sa_lambdas[i],
                seqlens=seqlens,
                bm_size=bm_sizes[i],
                yarn=self.yarn,
                key_offset=key_offset[i],
                attn_gate_w=attn_gates[i],
                ve_gate_w=None,
                pos=pos,
            )
            x = resid_lambdas[i] * x + x0_lambdas[i] * x0
            x, layer_gate_logits = self.blocks[i](x, attn_args)
            if layer_gate_logits is not None and gate_logits_tensor is not None:
                gate_logits_tensor[moe_write_idx].copy_(layer_gate_logits)
                moe_write_idx += 1

        x = norm(x)
        logits = self.lm_head(x)
        if not self.disable_cap_logits:
            logits = 23 * torch.sigmoid((logits + 5) / 7.5)
        logits_for_loss = logits.float() if not self.training else logits

        if target_seq is None:
            return logits

        if self.training and n_predict > 1:
            logits_flat = logits_for_loss.view(-1, logits_for_loss.size(-1))
            idx = F.pad(target_seq, (0, n_predict - 1)).unfold(0, n_predict, 1)
            target_logits = logits_flat.gather(1, idx)
            cross_entropy = torch.logsumexp(logits_flat, dim=-1).unsqueeze(1) - target_logits
            for k in range(1, n_predict):
                cross_entropy[-k:, k] = 0
            loss = (cross_entropy * mtp_weights).sum()
        elif self.training:
            loss = F.cross_entropy(logits_for_loss.view(-1, logits_for_loss.size(-1)), target_seq, reduction="sum")
        else:
            loss = F.cross_entropy(logits_for_loss.view(-1, logits_for_loss.size(-1)), target_seq, reduction="mean")

        aux_loss = 0
        if self.training and self.config.use_aux_loss:
            assert gate_logits_tensor is not None and moe_write_idx > 0
            if moe_write_idx != gate_logits_tensor.size(0):
                gate_logits_tensor = gate_logits_tensor[:moe_write_idx]
            aux_loss = load_balancing_loss_func(
                gate_logits=gate_logits_tensor,
                num_experts=self.num_routed_experts,
                top_k=self.config.num_experts_per_tok,
            )
            aux_loss = self.config.router_aux_loss_coef * aux_loss
            loss = loss + aux_loss

        return loss, aux_loss


GPT.generate = LegacyGPT.generate
