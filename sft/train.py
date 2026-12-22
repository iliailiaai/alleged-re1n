"""Supervised Fine-Tuning (SFT) entrypoint for the ET MoE model.

Loads a pretrained base checkpoint, replays its final YaRN rotary state, keeps
fixed attention windows (6, 13) for training and (6, 20) for validation, and
trains on packed assistant-masked chat sequences with optional pretrain replay.

Example:
    OUT_TAG=d11-et32-instruct-pr TOKENS_PER_STEP=131072 DISABLE_FP8=1 \
        torchrun --nproc_per_node=1 sft/train.py
"""

import copy
import gc
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch._dynamo as dynamo
import torch.distributed as dist
from torch import nn

from data.dataloader import tokenizing_distributed_data_loader
from model.gpt import GPT
from sft.dataloader import SFTDataset, ValSubset
from training import fp8 as _fp8_ops  # noqa: F401 - registers nanogpt::mm custom ops
from training.checkpointing import load_checkpoint, save_checkpoint
from training.compile import (
    compile_non_attention_modules,
    get_compile_scope,
    should_compile_model_fullgraph,
    str2bool,
)
from training.kernels import (
    apply_normuon_variance_reduction,
    cautious_wd_and_update_inplace,
    polar_express,
)
from training.optimizers import DistAdam, NorMuon
from inference.loader import replay_yarn_for_checkpoint
from training.runtime import get_base_dir
from training.schedulers import ForwardScheduleConfig, get_final_ws, get_muon_momentum

dynamo.config.recompile_limit = 64
compile_dynamic = False

WS_SHORT_TRAIN, WS_LONG_TRAIN = 6, 13
WS_SHORT_VAL, WS_LONG_VAL = 6, 20


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def get_sft_lrm(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Linear warmup then cosine decay from peak down to 1% of peak."""
    if step < warmup_steps:
        return peak * (step / warmup_steps)

    x = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, x)))

    return peak * (0.01 + 0.99 * cos)


@torch.no_grad()
def grad_norm(params) -> torch.Tensor:
    if not params:
        return torch.zeros((), device="cuda")

    total_sq = torch.zeros((), device=params[0].device)
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        total_sq += g.square().sum()

    return total_sq.sqrt()


class SFTTrainingManager:
    """Manages DistAdam and NorMuon optimizers with fixed post-pretrain windows."""

    def __init__(
        self,
        model: nn.Module,
        *,
        gate_optimizer: str = "muon",
        adam_lr: float = 0.0045,
        tokens_per_step: int = 131072,
        total_steps: int = 0,
    ):
        self.model = model
        self.tokens_per_step = tokens_per_step
        self.total_steps = total_steps
        self.mtp_weights_schedule: list = []

        adam_betas = {
            "lm_head": [0.5, 0.95],
            "smear_gate": [0.9, 0.99],
            "attn_gate_bank": [0.9, 0.99],
            "ve_gate_bank": [0.9, 0.99],
            "skip_gate": [0.9, 0.99],
            "x0_lambdas": [0.65, 0.95],
            "scalars": [0.9, 0.99],
            "embed": [0.5, 0.95],
            "value_embed": [0.75, 0.95],
        }
        if gate_optimizer == "adamw":
            adam_betas["moe_gate"] = [0.8, 0.95]

        if any(getattr(p, "label", None) == "moe_shared_gate" for p in model.parameters()):
            adam_betas["moe_shared_gate"] = [0.9, 0.99]

        adam_labels = list(adam_betas.keys())
        adam_beta_values = list(adam_betas.values())
        muon_labels = ["attn", "mlp"]
        if gate_optimizer == "muon":
            muon_labels.append("moe_gate")

        adam_params = [p for p in model.parameters() if getattr(p, "label", None) in adam_labels]
        muon_params = [p for p in model.parameters() if getattr(p, "label", None) in muon_labels]
        assert set(getattr(p, "label", None) for p in model.parameters()) == set(
            adam_labels + muon_labels
        ), "All params must have label"

        kernels = SimpleNamespace(
            polar_express=polar_express,
            variance_reduction=apply_normuon_variance_reduction,
            cautious_update=cautious_wd_and_update_inplace,
        )
        self.adam_opt = DistAdam(
            adam_params,
            adam_labels,
            adam_beta_values,
            lr=adam_lr,
            eps=1e-10,
            weight_decay=0.005,
        )
        self.muon_opt = NorMuon(
            muon_params,
            lr=0.023,
            momentum=0.95,
            beta2=0.95,
            weight_decay=1.2,
            custom_sizing=False,
            kernels=kernels,
        )
        self.optimizers = [self.adam_opt, self.muon_opt]

        # Source checkpoint already has untied embed/lm_head.
        self.split_step = 1 << 30

        for opt in self.optimizers:
            opt.odd_step_only = False
            opt.should_sync = True
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"]

        self.adam_opt.odd_step_only = True
        self.reset()

    def apply_final_ws_ext(self) -> None:
        self.ws_long = WS_LONG_VAL

    def get_forward_args(self) -> ForwardScheduleConfig:
        return ForwardScheduleConfig(
            mtp_weights=self.mtp_weights,
            ws_short=self.ws_short,
            ws_long=self.ws_long,
        )

    def _is_active_step(self, opt, step: int) -> bool:
        return (opt.odd_step_only and step % 2 == 1) or not opt.odd_step_only

    def advance_schedule(self, step: int) -> None:
        self.ws_short, self.ws_long = WS_SHORT_TRAIN, WS_LONG_TRAIN
        self.batch_size = self.tokens_per_step
        self.mtp_weights = None

    def step_optimizers(self, step: int, lrm: float) -> None:
        muon_momentum = get_muon_momentum(step, self.total_steps)
        for group in self.muon_opt.param_groups:
            group["momentum"] = muon_momentum

        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * lrm

        if self._is_active_step(self.adam_opt, step):
            self.adam_opt.step(self.muon_opt)
            self.model.zero_grad(set_to_none=True)
            self.adam_opt.should_sync = False
        else:
            self.muon_opt.step()
            self.muon_opt.zero_grad(set_to_none=True)

        if self.split_step > 0 and step == self.split_step:
            self.adam_opt.copy_lm_to_embed()
            self.model.split_embed = True

    def activate_hooks(self, step: int) -> None:
        for opt in self.optimizers:
            if self._is_active_step(opt, step):
                opt.should_sync = True

    def reset(self, state=None) -> None:
        if state is not None:
            for opt, opt_state in zip(self.optimizers, state):
                opt.should_sync = False
                opt.load_state_dict(opt_state)
        else:
            self.muon_opt.reset()
        self.model.split_embed = True
        self.ws_short, self.ws_long = WS_SHORT_TRAIN, WS_LONG_TRAIN
        self.batch_size = self.tokens_per_step
        self.mtp_weights = None

    def get_state(self):
        return [copy.deepcopy(opt.state_dict()) for opt in self.optimizers]


def load_posttrain_model(
    load_dir: Path,
    checkpoint_step: int,
    device: torch.device,
    rank: int,
    print_fn,
):
    """Load an ET checkpoint, convert weights to bf16, and replay final YaRN state."""
    print_fn(f"Loading checkpoint {checkpoint_step} from {load_dir.name}", console=True)
    model_data, _, meta_data = load_checkpoint(
        str(load_dir),
        checkpoint_step,
        device,
        load_optimizer=False,
        rank=rank,
    )
    cfg = meta_data["model_config"]
    if bool(getattr(cfg, "use_aux_loss", False)):
        # TODO: Fix use_aux_loss scaling in post-train (aux mean is divided by n_supervised).
        raise NotImplementedError("use_aux_loss=True is not supported in post-train; set use_aux_loss=False")
    ws = get_final_ws(
        meta_data["step"],
        meta_data["num_scheduled"],
        meta_data["ws_schedule"],
        meta_data["ws_final"],
    )
    from sft.data import MAX_TOKENS as POSTTRAIN_MAX_TOKENS

    effective_seq_len = max(int(cfg.seq_len), int(POSTTRAIN_MAX_TOKENS))
    effective_max_seq_len = max(int(cfg.max_seq_len), effective_seq_len)

    if any(k.startswith("_orig_mod.") for k in model_data):
        model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}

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
        seq_len=effective_seq_len,
        max_seq_len=effective_max_seq_len,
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

    if "scalars" in model_data and model_data["scalars"].numel() > model.scalars.numel():
        model_data["scalars"] = model_data["scalars"][: model.scalars.numel()]
    model.load_state_dict(model_data, strict=True)
    del model_data
    gc.collect()

    replay_yarn_for_checkpoint(model, meta_data)
    model.split_embed = True
    model.set_moe_routing_mode("threshold")
    print_fn("YaRN state replayed to final, split_embed=True, routing=threshold", console=True)

    return model, cfg, meta_data


def compile_model_for_runtime(model: nn.Module, print_fn) -> nn.Module:
    compile_fullgraph = should_compile_model_fullgraph()
    compile_scope = get_compile_scope()

    if compile_scope == "model":
        print_fn(f"torch.compile scope=model fullgraph={compile_fullgraph}", console=True)
        return torch.compile(model, dynamic=compile_dynamic, fullgraph=compile_fullgraph)

    if compile_scope == "non_attn":
        compiled_modules = compile_non_attention_modules(model)
        print_fn(
            f"torch.compile scope=non_attn compiled_modules={compiled_modules} fullgraph=True",
            console=True,
        )
        return model

    print_fn("torch.compile scope=off", console=True)

    return model


def run_sft_val(
    model: nn.Module,
    subset: ValSubset,
    val_schedule: ForwardScheduleConfig,
) -> tuple[float, dict[str, float]]:
    model.eval()
    losses: dict[str, float] = {}

    with torch.no_grad():
        for name, batches in subset.iter_categories():
            num = 0.0
            den = 0
            for b in batches:
                if b["n_supervised"] == 0:
                    continue
                loss, _ = model(b["inputs"], b["targets"], b["cum_seqlens"], val_schedule, pos=b["pos"])
                num += float(loss.item()) * b["n_supervised"]
                den += b["n_supervised"]
            losses[name] = num / den if den else 0.0

    model.train()

    return subset.overall(losses), losses


def run_pretrain_val(
    model: nn.Module,
    cfg,
    device: torch.device,
    val_schedule: ForwardScheduleConfig,
    val_tokens: int,
) -> float:
    """Evaluate the current model on the held-out pretrain validation stream."""
    pretrain_val_bs = max(1, 65_536 // cfg.seq_len)
    model.eval()
    num = 0.0
    den = 0
    seen_tokens = 0

    loader = tokenizing_distributed_data_loader(
        pretrain_val_bs,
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
            pos = torch.arange(cfg.seq_len, device=device, dtype=torch.long).repeat(inputs.size(0) // cfg.seq_len)
            loss, _ = model(inputs, targets, cum_seqlens, val_schedule, pos=pos)
            n = inputs.size(0)
            num += float(loss.item()) * n
            den += n
            seen_tokens += n

    model.train()

    return num / den if den else 0.0


def main() -> None:
    src_tag = env_str("SRC_TAG", "d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100")
    out_tag = env_str("OUT_TAG", "sft_smoltalk")
    checkpoint_step = env_int("CHECKPOINT_STEP", 195000)
    tokens_per_step = env_int("TOKENS_PER_STEP", 131072)
    epochs = env_int("EPOCHS", 2)
    val_every = env_int("VAL_EVERY", 100)
    val_tokens = env_int("VAL_TOKENS", 2097152)
    lr_peak = env_float("LR_PEAK", 0.04)
    warmup_frac = env_float("WARMUP_FRAC", 0.03)
    grad_clip = env_float("GRAD_CLIP", 0.0)
    save_every = env_int("SAVE_EVERY", 0)
    print_logs = env_str("PRINT_LOGS", "full")
    max_steps = env_int("MAX_STEPS", 0)
    seed = env_int("SEED", 1337)
    adam_lr = 0.0045

    pretrain_replay = str2bool(os.environ.get("PRETRAIN_REPLAY", "1"))
    pretrain_replay_tokens = env_int("PRETRAIN_REPLAY_TOKENS", 10_000_000)
    pretrain_replay_batch_tokens = env_int("PRETRAIN_REPLAY_BATCH_TOKENS", 32_768)

    torch.empty(
        1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
    ).backward()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 1, f"SFT script currently supports world_size=1, got {world_size}"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    master_process = rank == 0

    run_id = env_str("RUN_ID", f"{out_tag}_lr{lr_peak}_{time.strftime('%Y%m%d_%H%M%S')}")
    logfile = None
    if master_process:
        os.makedirs("logs", exist_ok=True)
        logfile = f"logs/{run_id}.txt"
        print(logfile)

    def print0(s: str, console: bool = False) -> None:
        if master_process and logfile is not None:
            with open(logfile, "a") as f:
                if console:
                    print(s, flush=True)
                print(s, file=f)

    print0(
        f"SFT config: src={src_tag}@{checkpoint_step} out={out_tag} "
        f"tokens_per_step={tokens_per_step} epochs={epochs} lr_peak={lr_peak} "
        f"warmup_frac={warmup_frac} val_every={val_every} val_tokens={val_tokens} "
        f"grad_clip={grad_clip} seed={seed} max_steps={max_steps} "
        f"pretrain_replay={pretrain_replay} replay_tokens={pretrain_replay_tokens} "
        f"replay_batch_tokens={pretrain_replay_batch_tokens}",
        console=True,
    )

    base_dir = get_base_dir()
    load_dir = base_dir / "base_checkpoints" / src_tag
    out_dir = base_dir / "base_checkpoints" / out_tag

    model, cfg, src_meta = load_posttrain_model(load_dir, checkpoint_step, device, rank, print0)
    gate_optimizer = getattr(cfg, "et_gate_optimizer", "muon")

    num_params = sum(p.numel() for p in model.parameters())
    print0(f"Number of parameters: {num_params:,}", console=True)
    print0(f"Vocab size: {cfg.vocab_size:,}", console=True)
    print0(f"num_layers: {cfg.num_layers}, model_dim: {cfg.hidden_size}, num_heads: {cfg.num_heads}", console=True)

    orig_model = model
    model = compile_model_for_runtime(model, print0)

    print0("Loading SFT data...", console=True)
    train_ds = SFTDataset(split="train")
    val_sub = ValSubset(val_tokens=val_tokens, device=str(device))
    print0(f"train docs: {train_ds.n_docs:,}, tokens: {train_ds.total_tokens:,}", console=True)
    print0(f"val categories: {val_sub.names()}", console=True)

    if os.environ.get("VAL_CORPUS_MIX_WEIGHTS") is None:
        print0(
            "WARNING: VAL_CORPUS_MIX_WEIGHTS is not set. pretrain_val will use equal "
            "weights across all pretrain sources and will NOT be comparable to the "
            "pretraining val loss.",
            console=True,
        )

    pretrain_train_iter = None
    pretrain_replay_steps_total = None
    if pretrain_replay:
        if os.environ.get("TRAIN_CORPUS_MIX_WEIGHTS") is None:
            print0(
                "WARNING: TRAIN_CORPUS_MIX_WEIGHTS is not set. Pretrain replay will use "
                "source ratios instead of the exact pretraining mix.",
                console=True,
            )
        pretrain_replay_t = cfg.seq_len
        pretrain_replay_b = max(1, pretrain_replay_batch_tokens // pretrain_replay_t)
        pretrain_replay_step_tokens = pretrain_replay_b * pretrain_replay_t
        pretrain_replay_steps_total = math.ceil(pretrain_replay_tokens / pretrain_replay_step_tokens)
        pretrain_train_loader = tokenizing_distributed_data_loader(
            pretrain_replay_b,
            pretrain_replay_t,
            split="train",
            tokenizer_from="pretrained",
            device=str(device),
        )
        pretrain_train_iter = iter(pretrain_train_loader)
        print0(
            f"Pretrain replay enabled: {pretrain_replay_tokens:,} tokens in "
            f"{pretrain_replay_steps_total} steps of {pretrain_replay_step_tokens:,} tokens "
            f"(B={pretrain_replay_b}, T={pretrain_replay_t})",
            console=True,
        )

    steps_per_epoch = train_ds.make_epoch(seed=seed, tokens_per_step=tokens_per_step)
    sft_total_steps = steps_per_epoch * epochs
    total_steps = sft_total_steps + (pretrain_replay_steps_total if pretrain_replay else 0)
    warmup_steps = max(1, round(warmup_frac * total_steps))

    # TODO: Fix grad_clip for non-replicated DistAdam in SFT (clips param.grad after reduce_scatter into grad_slice).
    if grad_clip > 0.0:
        raise NotImplementedError(
            "GRAD_CLIP > 0 is not yet supported in SFTTrainingManager (DistAdam reduce_scatters before clipping); "
            "set GRAD_CLIP=0"
        )
    training_manager = SFTTrainingManager(
        orig_model,
        gate_optimizer=gate_optimizer,
        adam_lr=adam_lr,
        tokens_per_step=tokens_per_step,
        total_steps=total_steps,
    )
    adam_params = [p for g in training_manager.adam_opt.param_groups for p in g["params"]]
    muon_params = [p for g in training_manager.muon_opt.param_groups for p in g["params"]]
    grad_clip_enabled = grad_clip > 0.0

    if pretrain_replay and pretrain_replay_steps_total:
        print0(
            f"Evenly interleaving {pretrain_replay_steps_total} pretrain replay steps across "
            f"{sft_total_steps} SFT steps (total scheduled steps {total_steps})",
            console=True,
        )

    print0(
        f"steps/epoch: {steps_per_epoch}, sft_steps: {sft_total_steps}, "
        f"total_steps: {total_steps}, warmup: {warmup_steps}",
        console=True,
    )

    train_schedule = ForwardScheduleConfig(mtp_weights=None, ws_short=WS_SHORT_TRAIN, ws_long=WS_LONG_TRAIN)
    val_schedule = ForwardScheduleConfig(mtp_weights=None, ws_short=WS_SHORT_VAL, ws_long=WS_LONG_VAL)

    print0("Compiling model and warming up kernels", console=True)
    with torch.no_grad():
        for _, batches in val_sub.iter_categories():
            if batches and batches[0]["n_supervised"] > 0:
                b = batches[0]
                model(b["inputs"], b["targets"], b["cum_seqlens"], val_schedule, pos=b["pos"])
                break

    model.train()
    for docs in train_ds.batches[:3]:
        b = train_ds.materialize(docs, device=str(device))
        if b["n_supervised"] == 0:
            continue
        model(b["inputs"], b["targets"], b["cum_seqlens"], train_schedule, pos=b["pos"])
        break
    model.zero_grad(set_to_none=True)
    gc.collect()

    print0("=== SFT training start ===", console=True)
    model.train()
    approx_training_time_ms = 0.0
    smooth_loss = 0.0
    val_loss = 0.0
    total_step_counter = 0
    sft_steps_done = 0
    pretrain_step_counter = 0
    last_val_step = -1

    stop_training = False
    for epoch in range(epochs):
        n_batches = train_ds.make_epoch(seed=seed + epoch * 99991, tokens_per_step=tokens_per_step)
        print0(f"epoch {epoch + 1}/{epochs}: {n_batches} batches @ {tokens_per_step} tokens/step", console=True)

        sft_bi = 0
        is_final_epoch = epoch == epochs - 1
        while sft_bi < n_batches or (
            is_final_epoch
            and pretrain_replay
            and pretrain_train_iter is not None
            and pretrain_replay_steps_total is not None
            and pretrain_step_counter < pretrain_replay_steps_total
        ):
            step = total_step_counter
            is_last_sft_batch = sft_bi == n_batches - 1

            if step != last_val_step and (step % val_every == 0 or (is_final_epoch and is_last_sft_batch)):
                val_loss, val_losses = run_sft_val(model, val_sub, val_schedule)
                pretrain_val_loss = run_pretrain_val(model, cfg, device, val_schedule, val_tokens)
                last_val_step = step
                print0(
                    f"val step:{step:05d} | loss:{val_loss:.4f} | pretrain_val:{pretrain_val_loss:.4f} | "
                    + " | ".join(f"{k}:{v:.4f}" for k, v in val_losses.items()),
                    console=True,
                )

            replay_due = (
                pretrain_replay
                and pretrain_train_iter is not None
                and pretrain_replay_steps_total is not None
                and pretrain_step_counter < pretrain_replay_steps_total
                and (
                    sft_bi >= n_batches
                    or (
                        sft_steps_done > 0
                        and (pretrain_step_counter + 1) * sft_total_steps
                        <= sft_steps_done * pretrain_replay_steps_total
                    )
                )
            )
            is_pretrain = bool(replay_due)

            if is_pretrain:
                inputs, targets = next(pretrain_train_iter)
                inputs = inputs.view(-1)
                targets = targets.view(-1)
                n_tok = inputs.size(0)
                cum_seqlens = torch.arange(0, n_tok + 1, cfg.seq_len, device=device, dtype=torch.int32)
                pos = torch.arange(cfg.seq_len, device=device, dtype=torch.long).repeat(n_tok // cfg.seq_len)
                loss_sum, _ = model(inputs, targets, cum_seqlens, train_schedule, pos=pos)
                loss_mean = loss_sum / max(1, n_tok)
                tt = n_tok
                st = n_tok
                seq_mean = float(cfg.seq_len)
                seq_max = cfg.seq_len
                n_pad = 0
            else:
                docs = train_ds.batches[sft_bi]
                sft_bi += 1
                sft_steps_done += 1
                batch = train_ds.materialize(docs, device=str(device))
                if batch["n_supervised"] == 0:
                    total_step_counter += 1
                    continue
                loss_sum, _ = model(batch["inputs"], batch["targets"], batch["cum_seqlens"], train_schedule, pos=batch["pos"])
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

            clipped_grad_norm = 0.0
            if grad_clip_enabled:
                clipped_grad_norm = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), grad_clip).item()

            grad_norm_adam = grad_norm(adam_params).item()
            grad_norm_muon = grad_norm(muon_params).item()

            lrm = get_sft_lrm(step, total_steps, warmup_steps, lr_peak)
            training_manager.step_optimizers(step, lrm)
            if hasattr(orig_model, "step_complete"):
                orig_model.step_complete(step=step, ema_start_steps=0, threshold_warmup_steps=0)

            torch.cuda.synchronize()
            dt = time.time() - step_t0

            approx_training_time_ms += 1000 * dt
            step_avg_ms = approx_training_time_ms / (step + 1)

            ema_beta = 0.9
            smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * loss_mean.item()

            tok_per_sec = int(tt / dt)
            mem_gb = torch.cuda.memory_allocated() / 1e9
            print_grad_norm = f" grad norm: {clipped_grad_norm:.4f} |" if grad_clip_enabled else ""
            pretrain_tag = " | pretrain_step:True" if is_pretrain else ""

            if print_logs == "simple":
                print0(
                    f"step:{step + 1}/{total_steps} train_time:{approx_training_time_ms:.0f}ms "
                    f"step_avg:{step_avg_ms:.2f}ms "
                    f"| grad_norm_adam:{grad_norm_adam / 1000:.3f} | grad_norm_muon:{grad_norm_muon / 1000:.3f}{pretrain_tag}",
                    console=True,
                )
            else:
                print0(
                    f"step:{step + 1:05d}/{total_steps:05d} epoch:{epoch + 1}/{epochs} "
                    f"| loss:{loss_mean.item():.6f} | lrm:{lrm:.4f}{print_grad_norm} "
                    f"| grad_norm_adam:{grad_norm_adam / 1000:.3f} | grad_norm_muon:{grad_norm_muon / 1000:.3f} "
                    f"| tok/s:{tok_per_sec:>10,} | total_tok:{tt:>10,} | sup_tok:{st:>10,} "
                    f"| sup_ratio:{st / tt:.3f} | seq_mean:{seq_mean:.1f} "
                    f"| seq_max:{seq_max:5d} | pad:{n_pad / tt:.4f} "
                    f"| mem:{mem_gb:.2f}GB | step_avg:{step_avg_ms:.1f}ms{pretrain_tag}",
                    console=True,
                )

            total_step_counter += 1
            if is_pretrain:
                pretrain_step_counter += 1

            if max_steps > 0 and total_step_counter >= max_steps:
                print0(f"SMOKE: stopping after {max_steps} steps", console=True)
                stop_training = True
                break

            if (step > 0 and save_every > 0 and step % save_every == 0) or (sft_bi == n_batches):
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
                            "src_tag": src_tag,
                            "out_tag": out_tag,
                            "checkpoint_step": checkpoint_step,
                            "tokens_per_step": tokens_per_step,
                            "epochs": epochs,
                            "val_every": val_every,
                            "val_tokens": val_tokens,
                            "lr_peak": lr_peak,
                            "warmup_frac": warmup_frac,
                            "steps_per_epoch": steps_per_epoch,
                            "po_mode": False,
                        },
                        "num_scheduled": total_steps,
                        "ws_schedule": (13,),
                        "ws_final": 13,
                        "pretrain_ws_schedule": tuple(src_meta.get("pretrain_ws_schedule", src_meta["ws_schedule"])),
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

    print0(
        f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
        f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB",
        console=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
