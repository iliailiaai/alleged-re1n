# Pre-Existing Bugs Found During Refactoring (All Fixed)

During Stage 2 baseline testing we identified three pre-existing runtime bugs in the
reference implementation. They were preserved intact throughout the structural refactor
to prove `0.000e+00` A/B equivalence against the archive (`docs/equivalence_report.md`),
and then fixed in isolated post-refactor commits with dedicated regression tests
(`tests/test_bug_fixes.py`, `tests/equivalence/test_checkpoint_resume.py`).

## 1. [FIXED in `c228619`] `DistAdam.load_state_dict` truncated `float32` Adam moments through `bfloat16` on resume

- **Location:** `training/optimizers.py` (`DistAdam.load_state_dict`).
- **Root cause:** Calling `super().load_state_dict(state_dict)` caused PyTorch `Optimizer`
  to cast floating-point state tensors (`exp_avg`, `exp_avg_sq`) to match `param.dtype`
  (`bfloat16` for embeddings and weights), permanently destroying float32 precision before
  the subsequent cast back to `float32`.
- **Fix:** Copy saved tensors directly from `state_dict["state"]` in their original
  `float32` dtype onto `param.device` after `super().load_state_dict(state_dict)`.
- **Verification:** `test_checkpoint_resume_scenarios_abc_cpu` now passes with `0.000e+00`
  bit-exact equality between uninterrupted and resumed runs (`exp_avg`/`exp_avg_sq` stay
  `float32`); covered directly by `tests/test_bug_fixes.py`.

## 2. [FIXED in `69763d5`] `TrainingManager.reset` cleared `NorMuon` buffers when restoring state

- **Location:** `pretrain/train.py` (`TrainingManager.reset`) and `sft/train.py` (`SFTTrainingManager.reset`).
- **Root cause:** `self.muon_opt.reset()` was called unconditionally immediately after
  `opt.load_state_dict(opt_state)` even though `NorMuon` stores `momentum_buffer`,
  `second_momentum_buffer`, and `mantissa` in `param_groups`.
- **Fix:** Only call `self.muon_opt.reset()` when `state is None`.
- **Verification:** Covered by `tests/test_bug_fixes.py`.

## 3. [FIXED in `412c294`] `grad_norm` variable shadowed `grad_norm()` function when `grad_clip > 0`

- **Location:** `sft/train.py` and `alignment/train.py`.
- **Root cause:** When `GRAD_CLIP > 0`, assigning the clipped scalar to `grad_norm`
  shadowed `def grad_norm(params)`, causing `TypeError: 'float' object is not callable`
  on the next line.
- **Fix:** Store the clipped norm in `clipped_grad_norm` and call `grad_norm(...)` directly.
- **Verification:** Covered by `tests/test_bug_fixes.py`.
