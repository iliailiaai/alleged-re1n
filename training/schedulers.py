from dataclasses import dataclass

import torch

# -----------------------------------------------------------------------------
# Training schedulers
 
def get_bs(step: int, dynamic_batch: bool, train_bs_extension: int, num_scheduled_iterations: int, train_bs_schedule):
    if dynamic_batch:
        if step >= num_scheduled_iterations:
            return train_bs_extension
        x = step / num_scheduled_iterations
        bs_idx = int(len(train_bs_schedule) * x)
        return train_bs_schedule[bs_idx]
    else:
        return train_bs_schedule

def get_ws(step: int, num_scheduled_iterations: int, ws_schedule, ws_final):
    # set short window size to half of long window size
    # Higher ws on "extension" steps
    if step >= num_scheduled_iterations:
        return ws_final // 2, ws_final
    x = step / num_scheduled_iterations
    assert 0 <= x < 1
    ws_idx = int(len(ws_schedule) * x)
    return ws_schedule[ws_idx] // 2, ws_schedule[ws_idx]

def get_final_ws(step: int, num_scheduled_iterations: int, ws_schedule, ws_final, ws_validate_post_yarn_ext: int = 20):
    """get_ws plus the post-training long-window extension that pretraining applies
    on the last step before validation (TrainingManager.apply_final_ws_ext)."""
    ws_short, ws_long = get_ws(step, num_scheduled_iterations, ws_schedule, ws_final)
    if step >= num_scheduled_iterations:
        ws_long = ws_validate_post_yarn_ext
    return ws_short, ws_long

# learning rate schedule: tied to batch size schedule, with warmup at the start and cooldown at the end.
def _base_lrm(step: int, num_scheduled_iterations: int, cooldown_frac: float, warmup_steps: int = 0) -> float:
    lr_max = 0.9
    if step > num_scheduled_iterations:
        return 0.1 * lr_max

    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * (step / warmup_steps)

    x = step / num_scheduled_iterations

    if cooldown_frac > 0.0 and x >= 1 - cooldown_frac:
        w = max(0.0, min(1.0, (1 - x) / cooldown_frac))
        lr = lr_max * w + (1 - w) * 0.1 * lr_max
        return lr
    return lr_max


def get_lrm(
    step: int,
    num_scheduled_iterations: int,
    cooldown_frac: float,
    warmup_steps: int = 0,
    lr_bridge_start_step: int = -1,
    lr_bridge_steps: int = 0,
    lr_bridge_target_lrm: float | None = None,
    lr_final_lrm: float | None = None,
) -> float:
    if lr_bridge_start_step < 0 or lr_bridge_target_lrm is None or step < lr_bridge_start_step:
        return _base_lrm(step, num_scheduled_iterations, cooldown_frac, warmup_steps)

    bridge_steps = max(0, int(lr_bridge_steps))
    bridge_end = lr_bridge_start_step + bridge_steps
    target_lrm = float(lr_bridge_target_lrm)
    final_lrm = float(lr_final_lrm) if lr_final_lrm is not None else 0.1 * target_lrm

    if bridge_steps > 0 and step < bridge_end:
        start_lrm = _base_lrm(lr_bridge_start_step, num_scheduled_iterations, cooldown_frac, warmup_steps)
        alpha = (step - lr_bridge_start_step) / bridge_steps
        return start_lrm * (1.0 - alpha) + target_lrm * alpha

    if step >= num_scheduled_iterations:
        return final_lrm

    remaining = max(1, num_scheduled_iterations - bridge_end)
    w = max(0.0, min(1.0, (num_scheduled_iterations - step) / remaining))
    return target_lrm * w + (1.0 - w) * final_lrm

def get_muon_momentum(step: int, num_iterations: int, muon_warmup_steps=300, muon_cooldown_steps=50, momentum_min=0.85, momentum_max=0.95):
    # warmup phase: linearly increase momentum from min to max
    # cooldown phase: linearly decrease momentum from max to min
    momentum_cd_start = num_iterations - muon_cooldown_steps
    if step < muon_warmup_steps:
        frac = step / muon_warmup_steps
        momentum = momentum_min + frac * (momentum_max - momentum_min)
    elif step > momentum_cd_start and muon_cooldown_steps > 0:
        frac = min(1.0, (step - momentum_cd_start) / muon_cooldown_steps)
        momentum = momentum_max - frac * (momentum_max - momentum_min)
    else:
        momentum = momentum_max
    return momentum


@dataclass
class ForwardScheduleConfig:
    mtp_weights: torch.Tensor
    ws_short: int
    ws_long: int