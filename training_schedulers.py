import torch
from dataclasses import dataclass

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

# learning rate schedule: tied to batch size schedule, with warmup at the start and cooldown at the end.
def get_lrm(step: int, num_scheduled_iterations: int, cooldown_frac: float, warmup_steps: int = 0):
    if step > num_scheduled_iterations:
        return 0.1
    lr_max = 1.3
    #if step < 750:
        #lr_max = 1.3  # (32/8)**0.5, bs 32*8*2048
    #else:
        #lr_max = 0.9

    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * (step / warmup_steps)

    x = step / num_scheduled_iterations

    if x >= 1 - cooldown_frac:
        w = (1 - x) / cooldown_frac
        lr = lr_max * w + (1 - w) * 0.1
        return lr
    return lr_max

def get_muon_momentum(step: int, num_iterations: int, muon_warmup_steps=300, muon_cooldown_steps=50, momentum_min=0.85, momentum_max=0.95):
    # warmup phase: linearly increase momentum from min to max
    # cooldown phase: linearly decrease momentum from max to min
    momentum_cd_start = num_iterations - muon_cooldown_steps
    if step < muon_warmup_steps:
        frac = step / muon_warmup_steps
        momentum = momentum_min + frac * (momentum_max - momentum_min)
    elif step > momentum_cd_start:
        frac = (step - momentum_cd_start) / muon_cooldown_steps
        momentum = momentum_max - frac * (momentum_max - momentum_min)
    else:
        momentum = momentum_max
    return momentum


@dataclass
class ForwardScheduleConfig:
    mtp_weights: torch.Tensor
    ws_short: int
    ws_long: int