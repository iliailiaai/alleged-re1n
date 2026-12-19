"""Regression test: YaRN state after resume must match step-by-step training.

The pretrain scripts replay window-size transitions during resume. A single
large jump (e.g. 3 -> 13) produces different rotary frequencies / attn_scale
than the sequence of scheduled jumps (3 -> 7 -> 11 -> 13). This test verifies
that the replay helper logic matches advancing one step at a time.
"""

import sys
import torch

from pathlib import Path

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
