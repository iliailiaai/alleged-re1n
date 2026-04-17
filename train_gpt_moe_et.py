import argparse
import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE_TRAIN_SCRIPT = ROOT / "train_gpt_moe_h.py"
GENERATED_TRAIN_SCRIPT = ROOT / "_train_gpt_moe_et_generated.py"


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value from {value!r}")


def replace_once(source: str, old: str, new: str) -> str:
    if old not in source:
        raise RuntimeError(f"Failed to find source snippet to replace:\n{old}")
    return source.replace(old, new, 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch ET training using train_gpt_moe_h.py as the base runtime",
        allow_abbrev=False,
    )

    # Defaults aligned with d12 ET, but for this repo's d11 depth.
    parser.add_argument("--depth", type=int, default=11)
    parser.add_argument("--num_heads", type=int, default=6)
    parser.add_argument("--head_dim", type=int, default=128)
    parser.add_argument("--model_dim", type=int, default=768)
    parser.add_argument("--first_layer_dense", type=str2bool, default=True)
    parser.add_argument("--et_granularity", type=int, default=2, help="G from ET repo: d_ff / d_expert")
    parser.add_argument("--et_expansion", type=int, default=8, help="E from ET repo: routed expansion factor")
    parser.add_argument("--use_shared_expert", type=str2bool, default=True)
    parser.add_argument("--use_aux_loss", type=str2bool, default=False)
    parser.add_argument("--paired_heads", type=str2bool, default=False)
    parser.add_argument("--use_base_no_gbmm", type=str2bool, default=False)
    parser.add_argument("--model_tag", type=str, default="d11_et")
    parser.add_argument(
        "--add_top_moe_layers",
        type=int,
        default=0,
        help="Add N ET-MoE layers on top of the base depth (effective depth = depth + N)",
    )

    # ET-specific controls.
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
    parser.add_argument("--disable_mtp", type=str2bool, default=False, help="Disable MTP for the whole training run")
    parser.add_argument("--disable_keyoffset", type=str2bool, default=False, help="Disable key_offset in attention")
    parser.add_argument("--disable_smear", type=str2bool, default=False, help="Disable smear contribution")
    parser.add_argument(
        "--disable_ws_schedule",
        type=str2bool,
        default=False,
        help="Freeze WS at startup value for the whole training (disable ws transitions)",
    )
    parser.add_argument(
        "--disable_value_embeds",
        type=str2bool,
        default=False,
        help="Disable value embeddings contribution while keeping params in grad flow",
    )
    parser.add_argument(
        "--untie_step",
        type=int,
        default=-1,
        help="Step to untie embeddings (0 = untie from start, <0 = keep default base schedule)",
    )
    parser.add_argument(
        "--disable_cap_logits",
        type=str2bool,
        default=False,
        help="Disable logits soft-cap (23 * sigmoid((logits + 5) / 7.5))",
    )
    return parser


def derive_et_low_level(args: argparse.Namespace) -> dict[str, int]:
    if args.et_granularity <= 0 or (args.et_granularity & (args.et_granularity - 1)) != 0:
        raise ValueError(f"et_granularity must be a positive power of two, got {args.et_granularity}")
    if args.et_expansion <= 0:
        raise ValueError(f"et_expansion must be positive, got {args.et_expansion}")

    dense_intermediate = 4 * args.model_dim
    if dense_intermediate % args.et_granularity != 0:
        raise ValueError(
            f"4 * model_dim must be divisible by et_granularity, got 4*{args.model_dim} and G={args.et_granularity}"
        )

    moe_intermediate_size = dense_intermediate // args.et_granularity
    routed_experts = args.et_granularity * args.et_expansion
    total_experts = routed_experts + (1 if args.use_shared_expert else 0)
    avg_routed_per_token = (args.et_granularity - 1) if args.use_shared_expert else args.et_granularity

    return {
        "moe_intermediate_size": moe_intermediate_size,
        "num_experts": total_experts,
        "num_routed_experts": routed_experts,
        "num_experts_per_tok": avg_routed_per_token,
    }


def build_base_argv(args: argparse.Namespace, passthrough: list[str]) -> list[str]:
    derived = derive_et_low_level(args)
    effective_depth = args.depth + max(0, args.add_top_moe_layers)
    argv = [
        str(GENERATED_TRAIN_SCRIPT),
        "--depth",
        str(effective_depth),
        "--num_heads",
        str(args.num_heads),
        "--head_dim",
        str(args.head_dim),
        "--model_dim",
        str(args.model_dim),
        "--num_experts",
        str(derived["num_experts"]),
        "--num_experts_per_tok",
        str(derived["num_experts_per_tok"]),
        "--moe_intermediate_size",
        str(derived["moe_intermediate_size"]),
        "--model_tag",
        args.model_tag,
    ]

    if args.use_shared_expert:
        argv.extend(["--use_shared_expert", "True"])
    if args.use_aux_loss:
        argv.extend(["--use_aux_loss", "True"])
    if args.paired_heads:
        argv.extend(["--paired_heads", "True"])
    if args.use_base_no_gbmm:
        argv.extend(["--use_base_no_gbmm", "True"])

    argv.extend(passthrough)
    return argv


def build_transformed_source() -> str:
    source = BASE_TRAIN_SCRIPT.read_text(encoding="utf-8")

    source = replace_once(
        source,
        """if main_args.use_base_no_gbmm:\n    from gpt_moe_h_base import GPT\nelse:\n    from gpt_moe_h import GPT\n""",
        """from gpt_moe_et import GPT\n""",
    )

    source = replace_once(
        source,
        """user_config = vars(main_args).copy()  # for logging\n""",
        """user_config = vars(main_args).copy()  # for logging\nuser_config.update({\n    "first_layer_dense": os.environ.get("GPT_MOE_ET_FIRST_LAYER_DENSE", "1") == "1",\n    "et_granularity": int(os.environ.get("GPT_MOE_ET_GRANULARITY", "2")),\n    "et_expansion": int(os.environ.get("GPT_MOE_ET_EXPANSION", "8")),\n    "et_selection_policy": os.environ.get("GPT_MOE_ET_SELECTION_POLICY", "topk"),\n    "et_router_activation": os.environ.get("GPT_MOE_ET_ROUTER_ACTIVATION", "sigmoid"),\n    "et_ema_start_steps": int(os.environ.get("GPT_MOE_ET_EMA_START_STEPS", "0")),\n    "et_threshold_warmup_steps": int(os.environ.get("GPT_MOE_ET_THRESHOLD_WARMUP_STEPS", "-1")),\n    "et_cutoff_ema_alpha": float(os.environ.get("GPT_MOE_ET_CUTOFF_EMA_ALPHA", "0.99")),\n    "et_capacity_factor": float(os.environ.get("GPT_MOE_ET_CAPACITY_FACTOR", "-1.0")),\n    "et_sync_cutoff_state": os.environ.get("GPT_MOE_ET_SYNC_CUTOFF_STATE", "1") == "1",\n    "et_top_moe_layers": int(os.environ.get("GPT_MOE_ET_TOP_MOE_LAYERS", "0")),\n    "et_disable_mtp": os.environ.get("GPT_MOE_ET_DISABLE_MTP", "0") == "1",\n    "et_disable_keyoffset": os.environ.get("GPT_MOE_ET_DISABLE_KEYOFFSET", "0") == "1",\n    "et_disable_smear": os.environ.get("GPT_MOE_ET_DISABLE_SMEAR", "0") == "1",\n    "et_disable_ws_schedule": os.environ.get("GPT_MOE_ET_DISABLE_WS_SCHEDULE", "0") == "1",\n    "et_disable_value_embeds": os.environ.get("GPT_MOE_ET_DISABLE_VALUE_EMBEDS", "0") == "1",\n    "et_untie_step": int(os.environ.get("GPT_MOE_ET_UNTIE_STEP", "-1")),\n    "et_disable_cap_logits": os.environ.get("GPT_MOE_ET_DISABLE_CAP_LOGITS", "0") == "1",\n})\n""",
    )

    source = replace_once(
        source,
        """    use_paired_head = main_args.use_paired_head,\n""",
        """    use_paired_head = main_args.paired_heads,\n""",
    )

    source = replace_once(
        source,
        """    moe_max_tokens = main_args.device_bs * main_args.max_seq_len,\n    moe_capacity_factor = 1.25)\n""",
        """    moe_max_tokens = main_args.device_bs * main_args.max_seq_len,\n    moe_capacity_factor = 1.25,\n    first_layer_dense = os.environ.get("GPT_MOE_ET_FIRST_LAYER_DENSE", "1") == "1",\n    et_granularity = int(os.environ.get("GPT_MOE_ET_GRANULARITY", "2")),\n    et_expansion = int(os.environ.get("GPT_MOE_ET_EXPANSION", "8")),\n    et_selection_policy = os.environ.get("GPT_MOE_ET_SELECTION_POLICY", "topk"),\n    et_router_activation = os.environ.get("GPT_MOE_ET_ROUTER_ACTIVATION", "sigmoid"),\n    et_ema_start_steps = int(os.environ.get("GPT_MOE_ET_EMA_START_STEPS", "0")),\n    et_threshold_warmup_steps = int(os.environ.get("GPT_MOE_ET_THRESHOLD_WARMUP_STEPS", "-1")),\n    et_cutoff_ema_alpha = float(os.environ.get("GPT_MOE_ET_CUTOFF_EMA_ALPHA", "0.99")),\n    et_capacity_factor = float(os.environ.get("GPT_MOE_ET_CAPACITY_FACTOR", "-1.0")),\n    et_sync_cutoff_state = os.environ.get("GPT_MOE_ET_SYNC_CUTOFF_STATE", "1") == "1",\n    et_top_moe_layers = int(os.environ.get("GPT_MOE_ET_TOP_MOE_LAYERS", "0")),\n    et_disable_mtp = os.environ.get("GPT_MOE_ET_DISABLE_MTP", "0") == "1",\n    et_disable_keyoffset = os.environ.get("GPT_MOE_ET_DISABLE_KEYOFFSET", "0") == "1",\n    et_disable_smear = os.environ.get("GPT_MOE_ET_DISABLE_SMEAR", "0") == "1",\n    et_disable_ws_schedule = os.environ.get("GPT_MOE_ET_DISABLE_WS_SCHEDULE", "0") == "1",\n    et_disable_value_embeds = os.environ.get("GPT_MOE_ET_DISABLE_VALUE_EMBEDS", "0") == "1",\n    et_untie_step = int(os.environ.get("GPT_MOE_ET_UNTIE_STEP", "-1")),\n    et_disable_cap_logits = os.environ.get("GPT_MOE_ET_DISABLE_CAP_LOGITS", "0") == "1")\n""",
    )

    source = replace_once(
        source,
        """        # split after odd number step\n        self.split_step = math.ceil(args.split_embed_frac * args.num_scheduled_iterations) | 1\n""",
        """        # split after odd number step, can be overridden by ET CLI\n        et_untie_step = int(os.environ.get("GPT_MOE_ET_UNTIE_STEP", "-1"))\n        self.split_step = et_untie_step if et_untie_step >= 0 else (math.ceil(args.split_embed_frac * args.num_scheduled_iterations) | 1)\n""",
    )

    source = replace_once(
        source,
        """        if model.config.use_shared_expert:\n            adam_betas['moe_shared_gate'] = [0.9, 0.99]\n""",
        """        if any(getattr(p, 'label', None) == 'moe_shared_gate' for p in model.parameters()):\n            adam_betas['moe_shared_gate'] = [0.9, 0.99]\n""",
    )

    source = replace_once(
        source,
        """        groups = defaultdict(list)\n        for param in params:\n            groups[param.label].append(param)\n\n        param_groups = []\n        for module_name, group_params in groups.items():\n            chunk_size = (len(group_params) + self.world_size - 1) // self.world_size\n            param_groups.append(dict(params=group_params, chunk_size=chunk_size))\n\n        return param_groups\n""",
        """        groups = defaultdict(list)\n        for param in params:\n            key = (param.label, tuple(param.shape))\n            groups[key].append(param)\n\n        param_groups = []\n        for (_module_name, _shape), group_params in groups.items():\n            chunk_size = (len(group_params) + self.world_size - 1) // self.world_size\n            param_groups.append(dict(params=group_params, chunk_size=chunk_size))\n\n        return param_groups\n""",
    )

    source = replace_once(
        source,
        """        self.muon_opt = NorMuon(muon_params, lr=0.023, momentum=0.95, beta2=0.95, weight_decay=1.2)\n""",
        """        self.muon_opt = NorMuon(muon_params, lr=0.023, momentum=0.95, beta2=0.95, weight_decay=1.2, custom_sizing=False)\n""",
    )

    source = replace_once(
        source,
        """# grad\ngrad_clip_enabled = main_args.grad_clip > 0.0\n""",
        """# grad\ngrad_clip_enabled = main_args.grad_clip > 0.0\n""",
    )

    source = replace_once(
        source,
        """orig_model = model\nnum_params = sum(p.numel() for p in model.parameters())\n""",
        """orig_model = model\net_selection_policy = getattr(config, "et_selection_policy", "topk")\net_ema_start_steps = getattr(config, "et_ema_start_steps", 0)\net_threshold_warmup_steps = getattr(config, "et_threshold_warmup_steps", -1)\net_sync_cutoff_state = getattr(config, "et_sync_cutoff_state", True)\ninitial_et_mode = et_selection_policy\nif resuming and et_threshold_warmup_steps >= 0 and main_args.resume_from_step >= et_threshold_warmup_steps:\n    initial_et_mode = "threshold"\nif hasattr(orig_model, "set_moe_routing_mode"):\n    orig_model.set_moe_routing_mode(initial_et_mode)\nnum_params = sum(p.numel() for p in model.parameters())\n""",
    )

    source = replace_once(
        source,
        """warmup_steps = sorted({0,} | set(s + offset for s in transition_steps for offset in [0] if s + offset >= 0)) \n""",
        """warmup_steps = sorted(\n    {0,}\n    | set(s + offset for s in transition_steps for offset in [0] if s + offset >= 0)\n    | ({et_threshold_warmup_steps} if et_threshold_warmup_steps >= 0 else set())\n) \n""",
    )

    source = replace_once(
        source,
        """for step in warmup_steps:\n    training_manager.advance_schedule(step)  \n""",
        """for step in warmup_steps:\n    if hasattr(orig_model, "set_moe_routing_mode"):\n        warmup_mode = "threshold" if et_threshold_warmup_steps >= 0 and step >= et_threshold_warmup_steps else et_selection_policy\n        orig_model.set_moe_routing_mode(warmup_mode)\n    training_manager.advance_schedule(step)  \n""",
    )

    source = replace_once(
        source,
        """    # step\n    lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac)\n    training_manager.step_optimizers(step, lrm)\n""",
        """    # step\n    lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac)\n    training_manager.step_optimizers(step, lrm)\n    if hasattr(orig_model, "step_complete"):\n        orig_model.step_complete(\n            step=step,\n            ema_start_steps=et_ema_start_steps,\n            threshold_warmup_steps=et_threshold_warmup_steps if et_sync_cutoff_state else -1,\n        )\n""",
    )

    source = replace_once(
        source,
        """print0("Resetting Model", console=True)\nmodel.zero_grad(set_to_none=True)\nmodel.load_state_dict(initial_state["model"])\ntraining_manager.reset(initial_state["optimizers"])\ndel val_loader, train_loader, initial_state\nmodel.train()\n""",
        """print0("Resetting Model", console=True)\nmodel.zero_grad(set_to_none=True)\nmodel.load_state_dict(initial_state["model"])\ntraining_manager.reset(initial_state["optimizers"])\ndel val_loader, train_loader, initial_state\nif hasattr(orig_model, "set_moe_routing_mode"):\n    orig_model.set_moe_routing_mode(initial_et_mode)\nmodel.train()\n""",
    )

    source = replace_once(
        source,
        """for step in range(start_step, train_steps + 1):\n    last_step = (step == train_steps)\n    training_manager.advance_schedule(step)\n""",
        """for step in range(start_step, train_steps + 1):\n    last_step = (step == train_steps)\n    training_manager.advance_schedule(step)\n    if hasattr(orig_model, "set_moe_routing_mode") and et_selection_policy == "topk" and et_threshold_warmup_steps >= 0 and step == et_threshold_warmup_steps:\n        cutoff_stats = None\n        for block in orig_model.blocks:\n            if hasattr(block.moe, "cutoff_ema"):\n                cutoff_stats = (block.moe.cutoff_ema.mean().item(), block.moe.cutoff_ema.max().item())\n                break\n        if cutoff_stats is not None:\n            print0(f"ET cutoff_ema mean:{cutoff_stats[0]:.4f} max:{cutoff_stats[1]:.4f}", console=True)\n        orig_model.set_moe_routing_mode("threshold")\n        print0(f"Switched ET routing to threshold at step {step}", console=True)\n""",
    )

    source = replace_once(
        source,
        """    # steps\n    lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac)\n    training_manager.step_optimizers(step, lrm)\n""",
        """    # steps\n    lrm = get_lrm(step, args.num_scheduled_iterations, args.cooldown_frac)\n    training_manager.step_optimizers(step, lrm)\n    if hasattr(orig_model, "step_complete"):\n        orig_model.step_complete(\n            step=step,\n            ema_start_steps=et_ema_start_steps,\n            threshold_warmup_steps=et_threshold_warmup_steps if et_sync_cutoff_state else -1,\n        )\n""",
    )

    source = replace_once(
        source,
        """        if step == self.split_step:\n            self.adam_opt.copy_lm_to_embed()\n            self.model.split_embed = True\n""",
        """        if self.split_step > 0 and step == self.split_step:\n            self.adam_opt.copy_lm_to_embed()\n            self.model.split_embed = True\n""",
    )

    source = replace_once(
        source,
        """        self.model.split_embed = False\n\n        self.ws_short, self.ws_long = get_ws(0, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)\n""",
        """        resume_step = getattr(main_args, "resume_from_step", -1)\n        if self.split_step <= 0:\n            if resume_step == -1:\n                self.adam_opt.copy_lm_to_embed()\n            self.model.split_embed = True\n        elif resume_step >= self.split_step:\n            self.model.split_embed = True\n        else:\n            self.model.split_embed = False\n\n        self.ws_short, self.ws_long = get_ws(0, args.num_scheduled_iterations, args.ws_schedule, args.ws_final)\n""",
    )

    source = replace_once(
        source,
        """model: nn.Module = torch.compile(model, dynamic=compile_dynamic, fullgraph=True)\n""",
        """model: nn.Module = torch.compile(model, dynamic=compile_dynamic, fullgraph=True)\n""",
    )

    return source


def main() -> None:
    parser = build_parser()
    args, passthrough = parser.parse_known_args()
    derived = derive_et_low_level(args)
    effective_depth = args.depth + max(0, args.add_top_moe_layers)

    os.environ["GPT_MOE_ET_FIRST_LAYER_DENSE"] = "1" if args.first_layer_dense else "0"
    os.environ["GPT_MOE_ET_GRANULARITY"] = str(args.et_granularity)
    os.environ["GPT_MOE_ET_EXPANSION"] = str(args.et_expansion)
    os.environ["GPT_MOE_ET_SELECTION_POLICY"] = args.et_selection_policy
    os.environ["GPT_MOE_ET_ROUTER_ACTIVATION"] = args.et_router_activation
    os.environ["GPT_MOE_ET_EMA_START_STEPS"] = str(args.et_ema_start_steps)
    os.environ["GPT_MOE_ET_THRESHOLD_WARMUP_STEPS"] = str(args.et_threshold_warmup_steps)
    os.environ["GPT_MOE_ET_CUTOFF_EMA_ALPHA"] = str(args.et_cutoff_ema_alpha)
    os.environ["GPT_MOE_ET_CAPACITY_FACTOR"] = str(args.et_capacity_factor)
    os.environ["GPT_MOE_ET_SYNC_CUTOFF_STATE"] = "1" if args.et_sync_cutoff_state else "0"
    os.environ["GPT_MOE_ET_TOP_MOE_LAYERS"] = str(max(0, args.add_top_moe_layers))
    os.environ["GPT_MOE_ET_DISABLE_MTP"] = "1" if args.disable_mtp else "0"
    os.environ["GPT_MOE_ET_DISABLE_KEYOFFSET"] = "1" if args.disable_keyoffset else "0"
    os.environ["GPT_MOE_ET_DISABLE_SMEAR"] = "1" if args.disable_smear else "0"
    os.environ["GPT_MOE_ET_DISABLE_WS_SCHEDULE"] = "1" if args.disable_ws_schedule else "0"
    os.environ["GPT_MOE_ET_DISABLE_VALUE_EMBEDS"] = "1" if args.disable_value_embeds else "0"
    os.environ["GPT_MOE_ET_UNTIE_STEP"] = str(args.untie_step)
    os.environ["GPT_MOE_ET_DISABLE_CAP_LOGITS"] = "1" if args.disable_cap_logits else "0"
    os.environ["GPT_MOE_ET_EFFECTIVE_DEPTH"] = str(effective_depth)
    os.environ["GPT_MOE_ET_DERIVED_NUM_EXPERTS"] = str(derived["num_experts"])
    os.environ["GPT_MOE_ET_DERIVED_ROUTED_EXPERTS"] = str(derived["num_routed_experts"])
    os.environ["GPT_MOE_ET_DERIVED_EXPERT_DIM"] = str(derived["moe_intermediate_size"])

    transformed_source = build_transformed_source()
    GENERATED_TRAIN_SCRIPT.write_text(transformed_source, encoding="utf-8")

    sys.argv = build_base_argv(args, passthrough)
    runpy.run_path(str(GENERATED_TRAIN_SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
