"""MoE-ET GPT architecture (1B and 8B macro-block transformer models)."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from model.attention import (
    AttnArgs,
    CausalSelfAttention,
    PairedHeadCausalSelfAttention,
)
from model.kv_cache import KVCache
from model.layers import CastedLinear, DenseMLP, next_multiple_of_n, norm
from model.moe import ExpertThresholdMoeLayer, load_balancing_loss_func
from model.rope import Yarn, YarnPairedHead
from training.distributed import synchronize_cutoff_accumulators
from training.runtime import print0
from training.schedulers import ForwardScheduleConfig
from training.softcap_ce import (
    fused_softcap_ce_loss,
    fused_softcap_mtp3_loss,
    fused_chunked_lm_head_softcap_ce_loss,
    fused_chunked_lm_head_softcap_mtp3_loss,
)


class DenseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp = DenseMLP(config.hidden_size)
        self.is_routed_moe = False
        self.register_buffer("trace_cum", torch.zeros(config.num_experts, dtype=torch.long))

    def get_layer_window_sizes(self, ws_short: int, ws_long: int) -> list[int | None]:
        """Return per-layer attention left window sizes in tokens (-1 = full causal, None = no attention)."""
        mbs = self.macro_block_size
        # BUG (deferred): hardcoded macro_block_size==11 index maps crash for --depth != 11.
        if self.attn_pattern == "4:1":
            # 4:1 local:full cadence across the 10 attention layers of each 11-layer macro-block
            # (local=6 has no attention): [W, W, W, W, FULL, W, None, W, W, W, FULL]
            local_bm = self.attn_local_window
            bm_local: list[int | None] = [local_bm] * mbs
            bm_local[4] = -1
            bm_local[6] = None
            bm_local[-1] = -1
        else:
            # Local 11-layer block pattern: [S,S,S,L,S,S,None,S,S,S,L]
            short_bm = ws_short * self.block_size
            long_bm = ws_long * self.block_size
            bm_local = [short_bm] * mbs
            bm_local[3] = long_bm
            bm_local[6] = None
            bm_local[-1] = long_bm

        bm_sizes: list[int | None] = [None] * self.num_layers
        for b in range(self.macro_blocks):
            base = b * mbs
            for local in range(mbs):
                bm_sizes[base + local] = bm_local[local]

        for t_idx, i in enumerate(range(self.base_layers, self.num_layers)):
            is_last = i == self.num_layers - 1
            if self.attn_pattern == "4:1":
                is_full = is_last or ((t_idx + 1) % 5 == 0)
                bm_sizes[i] = -1 if is_full else self.attn_local_window
            else:
                bm_sizes[i] = long_bm if is_last else short_bm
        return bm_sizes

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

    def get_layer_window_sizes(self, ws_short: int, ws_long: int) -> list[int | None]:
        """Return per-layer attention left window sizes in tokens (-1 = full causal, None = no attention)."""
        mbs = self.macro_block_size
        # BUG (deferred): hardcoded macro_block_size==11 index maps crash for --depth != 11.
        if self.attn_pattern == "4:1":
            # 4:1 local:full cadence across the 10 attention layers of each 11-layer macro-block
            # (local=6 has no attention): [W, W, W, W, FULL, W, None, W, W, W, FULL]
            local_bm = self.attn_local_window
            bm_local: list[int | None] = [local_bm] * mbs
            bm_local[4] = -1
            bm_local[6] = None
            bm_local[-1] = -1
        else:
            # Local 11-layer block pattern: [S,S,S,L,S,S,None,S,S,S,L]
            short_bm = ws_short * self.block_size
            long_bm = ws_long * self.block_size
            bm_local = [short_bm] * mbs
            bm_local[3] = long_bm
            bm_local[6] = None
            bm_local[-1] = long_bm

        bm_sizes: list[int | None] = [None] * self.num_layers
        for b in range(self.macro_blocks):
            base = b * mbs
            for local in range(mbs):
                bm_sizes[base + local] = bm_local[local]

        for t_idx, i in enumerate(range(self.base_layers, self.num_layers)):
            is_last = i == self.num_layers - 1
            if self.attn_pattern == "4:1":
                is_full = is_last or ((t_idx + 1) % 5 == 0)
                bm_sizes[i] = -1 if is_full else self.attn_local_window
            else:
                bm_sizes[i] = long_bm if is_last else short_bm
        return bm_sizes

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
        self.seq_len = int(seq_len)
        self.max_seq_len = int(max_seq_len)
        self.block_size = block_size
        self.ws = ws
        self.device = device
        self.config = config
        self.first_layer_dense = bool(getattr(config, "first_layer_dense", True))
        self.disable_mtp = bool(getattr(config, "et_disable_mtp", False))
        self.disable_keyoffset = bool(getattr(config, "et_disable_keyoffset", False))
        self.disable_smear = bool(getattr(config, "et_disable_smear", False))
        self.disable_ws_schedule = bool(getattr(config, "et_disable_ws_schedule", False))
        self.attn_pattern = str(getattr(config, "attn_pattern", "default"))
        self.attn_local_window = int(getattr(config, "attn_local_window", 1024))
        if self.attn_pattern not in ("default", "4:1"):
            raise ValueError(f"Unsupported attn_pattern={self.attn_pattern!r}; expected 'default' or '4:1'")
        if self.attn_local_window <= 0:
            raise ValueError(f"attn_local_window must be positive, got {self.attn_local_window}")
        self.disable_value_embeds = bool(getattr(config, "et_disable_value_embeds", False))
        self.disable_cap_logits = bool(getattr(config, "et_disable_cap_logits", False))
        self.disable_diag_metrics = bool(getattr(config, "et_disable_diag_metrics", False))
        self.use_triton_softcap_ce = bool(getattr(config, "use_triton_softcap_ce", True))
        self.lm_head_chunk_size = max(0, int(getattr(config, "lm_head_chunk_size", 0)))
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
        init_attn_scale = float(getattr(config, "attn_scale_init", 0.1))
        self.yarn = Yarn(head_dim, max_seq_len, block_size, device, init_attn_scale=init_attn_scale)
        self.yarn_paired_head = YarnPairedHead(head_dim, max_seq_len, block_size, device, init_attn_scale=init_attn_scale)
        if self.disable_ws_schedule or self.attn_pattern == "4:1":
            if self.attn_pattern == "4:1":
                print0(
                    f"Attention pattern: 4:1 (local_window={self.attn_local_window}, "
                    "4 local : 1 full causal; YaRN ws_schedule disabled)"
                )
            else:
                print0("WS schedule disabled: keeping startup ws values fixed")
            self.yarn.apply = lambda *args, **kwargs: None
            self.yarn_paired_head.apply = lambda *args, **kwargs: None
        if self.disable_value_embeds:
            print0("Value embeds disabled")
        if self.disable_cap_logits:
            print0("Logits soft-cap disabled")
        if self.disable_diag_metrics:
            print0("ET diagnostic metrics disabled")

        # BUG (deferred): non-empty strings like DISABLE_FP8="0" or "false" are truthy and disable FP8.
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

    def allocate_kv_cache(
        self,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device | None = None,
    ) -> KVCache:
        return KVCache.allocate(self, max_seq_len=max_seq_len, dtype=dtype, device=device)

    def get_layer_window_sizes(self, ws_short: int, ws_long: int) -> list[int | None]:
        """Return per-layer attention left window sizes in tokens (-1 = full causal, None = no attention)."""
        mbs = self.macro_block_size
        # BUG (deferred): hardcoded macro_block_size==11 index maps crash for --depth != 11.
        if self.attn_pattern == "4:1":
            # 4:1 local:full cadence across the 10 attention layers of each 11-layer macro-block
            # (local=6 has no attention): [W, W, W, W, FULL, W, None, W, W, W, FULL]
            local_bm = self.attn_local_window
            bm_local: list[int | None] = [local_bm] * mbs
            bm_local[4] = -1
            bm_local[6] = None
            bm_local[-1] = -1
        else:
            # Local 11-layer block pattern: [S,S,S,L,S,S,None,S,S,S,L]
            short_bm = ws_short * self.block_size
            long_bm = ws_long * self.block_size
            bm_local = [short_bm] * mbs
            bm_local[3] = long_bm
            bm_local[6] = None
            bm_local[-1] = long_bm

        bm_sizes: list[int | None] = [None] * self.num_layers
        for b in range(self.macro_blocks):
            base = b * mbs
            for local in range(mbs):
                bm_sizes[base + local] = bm_local[local]

        for t_idx, i in enumerate(range(self.base_layers, self.num_layers)):
            is_last = i == self.num_layers - 1
            if self.attn_pattern == "4:1":
                is_full = is_last or ((t_idx + 1) % 5 == 0)
                bm_sizes[i] = -1 if is_full else self.attn_local_window
            else:
                bm_sizes[i] = long_bm if is_last else short_bm
        return bm_sizes

    def forward(
        self,
        input_seq: Tensor,
        target_seq: Tensor = None,
        seqlens: Tensor = None,
        schedule_cfg: ForwardScheduleConfig = None,
        step: int = None,
        pos: Tensor = None,
        kv_cache: KVCache | None = None,
        last_logit_only: bool = False,
    ):
        assert input_seq.ndim == 1
        cache_pos = 0
        if kv_cache is not None:
            assert target_seq is None, "kv_cache is supported only for inference (target_seq=None)"
            cache_pos = kv_cache.seq_len
            seq_new = input_seq.size(0)
            if cache_pos + seq_new > kv_cache.max_seq_len:
                raise ValueError(
                    f"KV cache capacity exceeded: {cache_pos} + {seq_new} > {kv_cache.max_seq_len}"
                )
            if pos is None:
                pos = torch.arange(cache_pos, cache_pos + seq_new, device=input_seq.device, dtype=torch.long)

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

        long_bm = ws_long * self.block_size
        mbs = self.macro_block_size
        bm_sizes = self.get_layer_window_sizes(ws_short, ws_long)
        global_bm_marker = -1 if self.attn_pattern == "4:1" else long_bm
        key_offset = [
            (b == global_bm_marker and not self.disable_keyoffset) if b is not None else False
            for b in bm_sizes
        ]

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
        if kv_cache is not None:
            x_raw_last = x[-1:].detach().clone()
            if cache_pos == 0:
                if x.size(0) > 1:
                    smear_gate_out = smear_lambda_eff * torch.sigmoid(
                        self.smear_gate(x[1:, : self.smear_gate.weight.size(-1)])
                    )
                    x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
            else:
                if kv_cache.prev_embed is None:
                    raise RuntimeError("Missing prev_embed in KVCache at cache_pos > 0")
                prev_x = kv_cache.prev_embed if x.size(0) == 1 else torch.cat([kv_cache.prev_embed, x[:-1]], dim=0)
                smear_gate_out = smear_lambda_eff * torch.sigmoid(
                    self.smear_gate(x[:, : self.smear_gate.weight.size(-1)])
                )
                x = x + smear_gate_out * prev_x
            kv_cache.prev_embed = x_raw_last
        else:
            if x.size(0) > 1:
                smear_gate_out = smear_lambda_eff * torch.sigmoid(self.smear_gate(x[1:, : self.smear_gate.weight.size(-1)]))
                if pos is not None:
                    smear_gate_out = smear_gate_out * (pos[1:] != 0).to(x.dtype)[:, None]
                x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0_global = norm(x[None])

        ag = [w.bfloat16() for w in self.attn_gate_bank.unbind(0)]
        veg = [w.bfloat16() for w in self.ve_gate_bank.unbind(0)]

        # Build per-global-layer lists (length num_layers) for ve / attn_gate / ve_gate
        ve_list = [None] * self.num_layers
        attn_gates = [None] * self.num_layers
        ve_gates = [None] * self.num_layers
        for b in range(self.macro_blocks):
            base = b * mbs
            ag_base = b * (mbs - 1)
            veg_base = b * 5
            for local in range(mbs):
                i = base + local
                if local in ve_local_map:
                    ve_list[i] = ve_raw[ve_local_map[local]]
                if local in attn_gate_local_map:
                    attn_gates[i] = ag[ag_base + attn_gate_local_map[local]]
                if local in ve_gate_local_map:
                    ve_gates[i] = veg[veg_base + ve_gate_local_map[local]]

        # tail (top_moe layers, only when macro_blocks==1 and top_moe>0)
        base_attn_count = (mbs - 1) * self.macro_blocks
        for t_idx, i in enumerate(range(self.base_layers, self.num_layers)):
            ve_list[i] = None
            ve_gates[i] = None
            attn_gates[i] = ag[base_attn_count + t_idx]

        batch_size, sequence_length, _ = x0_global.shape
        token_count = batch_size * sequence_length
        routed_layers = sum(1 for block in self.blocks if getattr(block.moe, "is_routed_moe", False))
        gate_logits_tensor = None
        if routed_layers > 0 and target_seq is not None and self.training and self.config.use_aux_loss:
            gate_logits_tensor = torch.zeros(
                (routed_layers, token_count, self.num_routed_experts),
                device=x0_global.device,
                dtype=torch.float32,
            )
            moe_write_idx = 0

        rotary_f1, rotary_f2 = self.yarn.gather_factors(sequence_length, pos)
        if self.paired_head_layers:
            rotary_ph_f1, rotary_ph_f2 = self.yarn_paired_head.gather_factors(sequence_length, pos)
        else:
            rotary_ph_f1, rotary_ph_f2 = None, None

        for b in range(self.macro_blocks):
            if b == 0:
                x = x0 = x0_global
            else:
                x = x0 = norm(x)
            skip_connections = []
            x_backout = None
            for local in range(mbs):
                i = b * mbs + local
                is_ph = local in self.paired_head_layers
                yarn = self.yarn_paired_head if is_ph else self.yarn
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
                    kv_cache=kv_cache.layers[i] if kv_cache is not None else None,
                    cache_pos=cache_pos,
                    rotary_f1=rotary_ph_f1 if is_ph else rotary_f1,
                    rotary_f2=rotary_ph_f2 if is_ph else rotary_f2,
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
                kv_cache=kv_cache.layers[i] if kv_cache is not None else None,
                cache_pos=cache_pos,
                rotary_f1=rotary_f1,
                rotary_f2=rotary_f2,
            )
            x = resid_lambdas[i] * x + x0_lambdas[i] * x0
            x, layer_gate_logits = self.blocks[i](x, attn_args)
            if layer_gate_logits is not None and gate_logits_tensor is not None:
                gate_logits_tensor[moe_write_idx].copy_(layer_gate_logits)
                moe_write_idx += 1

        if kv_cache is not None:
            kv_cache.advance(input_seq.size(0))

        if last_logit_only and target_seq is None:
            x = x[:, -1:, :]
        x = norm(x)
        lm_chunk = self.lm_head_chunk_size
        if target_seq is not None and self.training and lm_chunk > 0 and x.size(1) > lm_chunk:
            x_flat = x.view(-1, x.size(-1))
            total_t = x_flat.size(0)
            if n_predict > 1:
                idx_all = F.pad(target_seq, (0, n_predict - 1)).unfold(0, n_predict, 1)
                valid_mask_all = torch.ones((total_t, n_predict), device=x.device, dtype=torch.float32)
                if pos is not None:
                    is_seg_start = pos == 0
                    for k in range(1, n_predict):
                        valid_mask_all[-k:, k] = 0.0
                        crosses_boundary = is_seg_start[k:]
                        valid_mask_all[:-k, k] = valid_mask_all[:-k, k - 1] * (~crosses_boundary).to(torch.float32)
                else:
                    for k in range(1, n_predict):
                        valid_mask_all[-k:, k] = 0.0
                w_mtp = valid_mask_all * mtp_weights.float()

                def _mtp_chunk_loss(xc: Tensor, ic: Tensor, wc: Tensor) -> Tensor:
                    lc = self.lm_head(xc)
                    if not self.disable_cap_logits:
                        lc = 23 * torch.sigmoid((lc + 5) / 7.5)
                    lc_f = lc.float()
                    t_logits = lc_f.gather(1, ic)
                    ce = torch.logsumexp(lc_f, dim=-1).unsqueeze(1) - t_logits
                    return (ce * wc).sum()

                loss = x.new_zeros((), dtype=torch.float32)
                for s in range(0, total_t, lm_chunk):
                    e = min(s + lm_chunk, total_t)
                    loss = loss + torch.utils.checkpoint.checkpoint(
                        _mtp_chunk_loss,
                        x_flat[s:e],
                        idx_all[s:e],
                        w_mtp[s:e],
                        use_reentrant=False,
                    )
            else:
                def _ce_chunk_loss(xc: Tensor, tc: Tensor) -> Tensor:
                    lc = self.lm_head(xc)
                    if not self.disable_cap_logits:
                        lc = 23 * torch.sigmoid((lc + 5) / 7.5)
                    return F.cross_entropy(lc, tc, reduction="sum")

                loss = x.new_zeros((), dtype=torch.float32)
                for s in range(0, total_t, lm_chunk):
                    e = min(s + lm_chunk, total_t)
                    loss = loss + torch.utils.checkpoint.checkpoint(
                        _ce_chunk_loss,
                        x_flat[s:e],
                        target_seq[s:e],
                        use_reentrant=False,
                    )
        elif (
            target_seq is not None
            and self.training
            and not self.disable_cap_logits
            and self.use_triton_softcap_ce
            and x.is_cuda
            and n_predict in (1, 2, 3)
        ):
            chunk_lm = int(os.environ.get("CHUNKED_LM_HEAD_SIZE", "32768"))
            use_chunked_bf16_lm = (
                os.environ.get("USE_CHUNKED_LM_HEAD", "1") == "1"
                and not self.lm_head.use_fp8
                and chunk_lm > 0
                and x.numel() // x.size(-1) > chunk_lm
            )
            if use_chunked_bf16_lm:
                if n_predict == 1:
                    loss = fused_chunked_lm_head_softcap_ce_loss(x, self.lm_head.weight, target_seq, chunk_size=chunk_lm)
                else:
                    loss = fused_chunked_lm_head_softcap_mtp3_loss(x, self.lm_head.weight, target_seq, mtp_weights, pos, chunk_size=chunk_lm)
            else:
                logits = self.lm_head(x)
                if n_predict == 1:
                    loss = fused_softcap_ce_loss(logits, target_seq)
                else:
                    loss = fused_softcap_mtp3_loss(logits, target_seq, mtp_weights, pos)
        else:
            logits = self.lm_head(x)
            if not self.disable_cap_logits:
                logits = 23 * torch.sigmoid((logits + 5) / 7.5)
            logits_for_loss = logits.float() if not self.training else logits

            if target_seq is None:
                return logits

            if self.training and n_predict > 1:
                logits_flat = logits.float().view(-1, logits.size(-1))
                idx = F.pad(target_seq, (0, n_predict - 1)).unfold(0, n_predict, 1)
                target_logits = logits_flat.gather(1, idx)
                cross_entropy = torch.logsumexp(logits_flat, dim=-1).unsqueeze(1) - target_logits
                valid_mask = torch.ones_like(cross_entropy)
                if pos is not None:
                    is_seg_start = pos == 0
                    for k in range(1, n_predict):
                        valid_mask[-k:, k] = 0.0
                        # Zero out any position t whose k-step future crosses into a new segment.
                        crosses_boundary = is_seg_start[k:]
                        valid_mask[:-k, k] = valid_mask[:-k, k - 1] * (~crosses_boundary).to(valid_mask.dtype)
                else:
                    for k in range(1, n_predict):
                        valid_mask[-k:, k] = 0.0
                loss = (cross_entropy * valid_mask * mtp_weights.float()).sum()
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

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        eos_token_id: int = 50256,
        pad_token_id: int = 0,
        do_sample: bool = False,
        device: str | torch.device | None = None,
        logit_bias: dict[int, float] | None = None,
        min_new_tokens: int = 0,
        logit_bias_after_tokens: list[int] | None = None,
        token_callback: Callable[[int], bool | None] | None = None,
        use_cache: bool = True,
        vocab_size: int | None = None,
    ) -> torch.LongTensor:
        """
        Simple generation loop for the GPT model (B==1).
        Returns the full sequence (initial + generated).
        Notes:
         - The model requires sequence length T to be multiple of 16, so we left-pad input to that.
         - Works with B==1 only (model attention asserts that).
        """
        # device
        if device is None:
            device = next(self.parameters()).device
        device = torch.device(device)

        # prepare input
        if isinstance(input_ids, (list, tuple)):
            input_ids = torch.tensor(input_ids, dtype=torch.long, device=device)
        else:
            input_ids = input_ids.to(device).long()

        if input_ids.ndim != 1:
            raise ValueError("generate() expects 1D input_ids (sequence)")

        if input_ids.size(0) == 0:
            raise ValueError("input_ids must contain at least one token")

        # model expects B==1
        # keep original training state and temporarily eval() for generation
        prev_training = self.training
        self.eval()

        seq = input_ids.clone()

        def left_pad_to_multiple(t: torch.LongTensor, multiple: int, pad_id: int):
            L = t.size(0)
            pad_len = (multiple - (L % multiple)) % multiple
            if pad_len == 0:
                return t, 0
            pad = torch.full((pad_len,), pad_id, dtype=t.dtype, device=t.device)
            return torch.cat([pad, t], dim=0), pad_len

        def top_k_top_p_filtering(logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0):
            # logits: 1D tensor (vocab,)
            logits = logits.clone()
            if top_k > 0:
                # keep top_k
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                min_topk = topk_vals[-1]
                logits[logits < min_topk] = -float("Inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                # keep the minimal prefix whose cumulative probability reaches top_p
                cutoff = cumulative_probs > top_p
                cutoff[1:] = cutoff[:-1].clone()
                cutoff[0] = False
                if cutoff.any():
                    indices_to_remove = sorted_indices[cutoff]
                    logits[indices_to_remove] = -float("Inf")
            return logits

        kv_cache = (
            self.allocate_kv_cache(max_seq_len=input_ids.size(0) + max_new_tokens, device=device)
            if use_cache and max_new_tokens > 0
            else None
        )

        try:
            for step_idx in range(max_new_tokens):
                if kv_cache is not None:
                    step_input = seq if step_idx == 0 else seq[-1:]
                    logits = self.forward(
                        step_input,
                        target_seq=None,
                        seqlens=None,
                        schedule_cfg=None,
                        kv_cache=kv_cache,
                        last_logit_only=True,
                    )
                else:
                    # prepare padded input for model (left-pad to multiple of 16)
                    input_for_model, pad_len = left_pad_to_multiple(seq, 16, pad_token_id)
                    T = input_for_model.size(0)
                    # seqlens for single sequence concatenation expected by flash_attn_varlen: [0, T]
                    seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)

                    # forward -- returns logits (B, T, V)
                    logits = self.forward(input_for_model, target_seq=None, seqlens=seqlens, schedule_cfg=None)
                # logits has shape (1, T, V) as in forward
                if logits.ndim == 3:
                    last_logits = logits[0, -1, :].float()
                elif logits.ndim == 2:
                    last_logits = logits[-1, :].float()
                else:
                    raise RuntimeError("Unexpected logits shape from forward(): %s" % (str(logits.shape),))
                if vocab_size is not None and vocab_size < last_logits.size(0):
                    last_logits[vocab_size:] = -float("Inf")

                # apply per-token logit bias (e.g. EOS boosting) before temperature,
                # only after the minimum number of new tokens has been generated
                # and optionally only when the last generated token is a "boundary" token.
                generated_len = len(seq) - input_ids.size(0)
                can_bias = (
                    logit_bias
                    and generated_len >= min_new_tokens
                    and (
                        logit_bias_after_tokens is None
                        or (generated_len > 0 and int(seq[-1].item()) in logit_bias_after_tokens)
                    )
                )
                if can_bias:
                    for token_id, bias in logit_bias.items():
                        if 0 <= token_id < last_logits.size(0):
                            last_logits[token_id] += bias

                # apply temperature (skip scaling for greedy / zero-temperature decoding)
                if do_sample and temperature > 0.0 and temperature != 1.0:
                    last_logits = last_logits / temperature

                if repetition_penalty is not None and repetition_penalty != 1.0:
                    # unique previous tokens (seq contains only "real" tokens)
                    # skip the current position (we only consider tokens already in seq)
                    # seq is 1D long tensor on correct device
                    prev_tokens = torch.unique(seq)
                    if prev_tokens.numel() > 0:
                        # ensure indices are valid for vocab size
                        vocab_size = last_logits.size(0)
                        # mask tokens that are in-range (just in case)
                        in_range_mask = prev_tokens < vocab_size
                        if in_range_mask.any():
                            prev_tokens = prev_tokens[in_range_mask]
                            # fancy indexing and conditional scaling:
                            # if logit > 0 -> /= penalty, else *= penalty (same logic as HF)
                            logits_at_prev = last_logits[prev_tokens]
                            # create tensors for two branches
                            pos_mask = logits_at_prev > 0
                            if pos_mask.any():
                                last_logits[prev_tokens[pos_mask]] = logits_at_prev[pos_mask] / repetition_penalty
                            if (~pos_mask).any():
                                last_logits[prev_tokens[~pos_mask]] = logits_at_prev[~pos_mask] * repetition_penalty

                # apply top_k / top_p filtering when sampling
                use_sampling = do_sample and temperature > 0.0
                if use_sampling and ((top_k and top_k > 0) or (top_p and 0.0 < top_p < 1.0)):
                    filtered_logits = top_k_top_p_filtering(last_logits, top_k=top_k, top_p=top_p)
                else:
                    filtered_logits = last_logits

                # sample or greedy
                if use_sampling:
                    probs = torch.softmax(filtered_logits, dim=-1)
                    # if all -inf (happens if filtering removed everything), fallback to softmax(original)
                    if torch.isinf(probs).all() or torch.isnan(probs).any() or probs.sum() == 0:
                        probs = torch.softmax(last_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).to(device)
                    next_token_id = int(next_token.item())
                else:
                    # greedy
                    next_token_id = int(torch.argmax(filtered_logits).item())

                # append token (no padding in sequence tensor; seq holds "real" tokens)
                seq = torch.cat([seq, torch.tensor([next_token_id], dtype=torch.long, device=device)], dim=0)

                callback_requested_stop = (
                    bool(token_callback(next_token_id)) if token_callback else False
                )

                if (
                    (eos_token_id is not None and next_token_id == eos_token_id)
                    or callback_requested_stop
                ):
                    break
        finally:
            # restore training state
            if prev_training:
                self.train()
            else:
                self.eval()

        return seq

