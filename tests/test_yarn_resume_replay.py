"""Regression test: YaRN state after resume must match step-by-step training.

The pretrain scripts replay window-size transitions during resume. A single
large jump (e.g. 3 -> 13) produces different rotary frequencies / attn_scale
than the sequence of scheduled jumps (3 -> 7 -> 11 -> 13). This test verifies
that the replay helper logic matches advancing one step at a time.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.rope import Yarn, YarnPairedHead
from training.schedulers import get_ws

HEAD_DIM = 128
MAX_SEQ_LEN = 4096
BLOCK_SIZE = 128
DEVICE = "cpu"


def make_yarns():
    return Yarn(HEAD_DIM, MAX_SEQ_LEN, BLOCK_SIZE, DEVICE), YarnPairedHead(
        HEAD_DIM, MAX_SEQ_LEN, BLOCK_SIZE, DEVICE
    )


def transition_steps(num_scheduled, ws_schedule, ws_final, num_iterations):
    ts = []
    _, ws_long = get_ws(0, num_scheduled, ws_schedule, ws_final)
    for step in range(1, num_iterations):
        _, new_ws_long = get_ws(step, num_scheduled, ws_schedule, ws_final)
        if new_ws_long != ws_long:
            ts.append(step)
            ws_long = new_ws_long
    return ts


def step_by_step(resume_step, num_scheduled, ws_schedule, ws_final):
    yarn, paired = make_yarns()
    _, ws_long = get_ws(0, num_scheduled, ws_schedule, ws_final)
    for step in range(1, resume_step + 1):
        _, new_ws_long = get_ws(step, num_scheduled, ws_schedule, ws_final)
        if new_ws_long != ws_long:
            yarn.apply(ws_long, new_ws_long)
            paired.apply(ws_long, new_ws_long)
            ws_long = new_ws_long
    return yarn, paired, ws_long


def replay_to_step(resume_step, num_scheduled, ws_schedule, ws_final, num_iterations):
    yarn, paired = make_yarns()
    yarn.reset()
    paired.reset()
    _, ws_long = get_ws(0, num_scheduled, ws_schedule, ws_final)
    for ts in transition_steps(num_scheduled, ws_schedule, ws_final, num_iterations):
        if ts > resume_step:
            break
        _, new_ws_long = get_ws(ts, num_scheduled, ws_schedule, ws_final)
        if new_ws_long != ws_long:
            yarn.apply(ws_long, new_ws_long)
            paired.apply(ws_long, new_ws_long)
            ws_long = new_ws_long
    target_short, target_long = get_ws(resume_step, num_scheduled, ws_schedule, ws_final)
    if target_long != ws_long:
        yarn.apply(ws_long, target_long)
        paired.apply(ws_long, target_long)
        ws_long = target_long
    return yarn, paired, ws_long


def test_replay_matches_step_by_step():
    configs = [
        (6966, (3, 7, 11), 13, 6966, 0),
        (6966, (3, 7, 11), 13, 6966, 1),
        (6966, (3, 7, 11), 13, 6966, 2321),
        (6966, (3, 7, 11), 13, 6966, 2322),
        (6966, (3, 7, 11), 13, 6966, 4644),
        (6966, (3, 7, 11), 13, 6966, 5000),
        (6966, (3, 7, 11), 13, 6966, 6965),
        (6966, (3, 7, 11), 13, 7000, 6966),
        (6966, (3, 7, 11), 13, 7000, 6999),
    ]
    for num_scheduled, ws_schedule, ws_final, num_iterations, resume_step in configs:
        y1, p1, wl1 = step_by_step(
            resume_step, num_scheduled, ws_schedule, ws_final
        )
        y2, p2, wl2 = replay_to_step(
            resume_step, num_scheduled, ws_schedule, ws_final, num_iterations
        )
        assert wl1 == wl2, f"resume={resume_step}: ws_long mismatch {wl1} vs {wl2}"
        assert torch.allclose(y1.angular_freq, y2.angular_freq), (
            f"resume={resume_step}: yarn angular_freq mismatch"
        )
        assert torch.allclose(p1.angular_freq, p2.angular_freq), (
            f"resume={resume_step}: paired head angular_freq mismatch"
        )
        assert abs(y1.attn_scale - y2.attn_scale) < 1e-6
        assert abs(p1.attn_scale - p2.attn_scale) < 1e-6


def test_single_jump_is_different():
    """Sanity check: the old (buggy) single-jump resume is NOT equivalent."""
    y_seq, _, _ = step_by_step(5000, 6966, (3, 7, 11), 13)
    y_jump, _ = make_yarns()
    y_jump.apply(3, 13)
    assert not torch.allclose(y_seq.angular_freq, y_jump.angular_freq)
    assert abs(y_seq.attn_scale - y_jump.attn_scale) > 1e-6


if __name__ == "__main__":
    test_replay_matches_step_by_step()
    test_single_jump_is_different()
    print("yarn resume replay tests passed")


def test_wide_window_schedule_11_to_13_and_attn_scale_init():
    import math
    from types import SimpleNamespace
    from inference.loader import is_posttrain_meta, replay_yarn_for_checkpoint
    from training.schedulers import get_ws

    # Constant (5, 11) during scheduled steps, (6, 13) at step >= num_scheduled.
    ws_sched = (11, 11, 11)
    assert get_ws(0, 195000, ws_sched, 13) == (5, 11)
    assert get_ws(50000, 195000, ws_sched, 13) == (5, 11)
    assert get_ws(194999, 195000, ws_sched, 13) == (5, 11)
    assert get_ws(195000, 195000, ws_sched, 13) == (6, 13)

    # Single-element pretrain schedule (11,) must not be misclassified as post-train.
    assert is_posttrain_meta({"ws_schedule": (11,), "ws_final": 13}) is False
    assert is_posttrain_meta({"ws_schedule": (11, 11, 11), "ws_final": 13}) is False
    assert is_posttrain_meta({"ws_schedule": (13,), "ws_final": 13}) is True

    # init_attn_scale=0.12 preserved through reset and only 11->13 replayed at step >= num_scheduled.
    yarn = Yarn(HEAD_DIM, MAX_SEQ_LEN, BLOCK_SIZE, DEVICE, init_attn_scale=0.12)
    yarn_ph = YarnPairedHead(HEAD_DIM, MAX_SEQ_LEN, BLOCK_SIZE, DEVICE, init_attn_scale=0.12)
    dummy = SimpleNamespace(yarn=yarn, yarn_paired_head=yarn_ph)

    meta_mid = {
        "model_config": SimpleNamespace(et_disable_ws_schedule=False),
        "ws_schedule": (11, 11, 11),
        "ws_final": 13,
        "step": 50000,
        "num_scheduled": 195000,
    }
    replay_yarn_for_checkpoint(dummy, meta_mid)
    assert abs(yarn.attn_scale - 0.12) < 1e-7

    meta_end = dict(meta_mid, step=195000)
    replay_yarn_for_checkpoint(dummy, meta_end)
    expected_13 = 0.12 * (0.2 * math.log(13 / 11) + 1.0)
    assert abs(yarn.attn_scale - expected_13) < 1e-6

    # Post-train checkpoint carrying pretrain_ws_schedule=(11, 11, 11) replays 11->13, not 3->7->11->13.
    meta_sft = {
        "model_config": SimpleNamespace(et_disable_ws_schedule=False),
        "user_config": {"po_mode": False},
        "ws_schedule": (13,),
        "ws_final": 13,
        "pretrain_ws_schedule": (11, 11, 11),
        "step": 6965,
        "num_scheduled": 6965,
    }
    replay_yarn_for_checkpoint(dummy, meta_sft)
    assert abs(yarn.attn_scale - expected_13) < 1e-6
