# Known Pre-Existing Bugs (Documented, Preserved During Refactor)

During Stage 2 baseline testing we observed the following pre-existing bugs in the
reference implementation. Per the zero-behavioral-drift refactoring rule, they are
**documented and characterized by tests**, and intentionally left unfixed until after
structural equivalence is proven so any future fix can be evaluated in isolation.

## 1. `DistAdam.load_state_dict` downcasts `float32` Adam moments to `bfloat16` on fresh resume

- **Location:** `et_optimizers.py` (`DistAdam.load_state_dict`, lines 373-389).
- **Root cause:** `load_state_dict` records `original_dtypes` from `self.state` before
  calling `super().load_state_dict(state_dict)`. When resuming into a freshly created
  `DistAdam` (before any `step()` has populated `self.state`), `self.state` is empty, so
  `original_dtypes` is empty. PyTorch `Optimizer.load_state_dict` then casts `exp_avg`
  and `exp_avg_sq` to match `param.dtype` (`bfloat16` for embeddings/weights), and the
  dtype restoration loop skips every parameter.
- **Observed impact:** On the next step after resume, `value_embeds.{0,1,2}.weight`
  diverge by ~0.47 compared to continuous training (verified in
  `tests/equivalence/test_checkpoint_resume.py`).
- **Planned post-refactor fix:** Capture expected state dtypes from `state_dict["state"]`
  (or enforce `float32` for `exp_avg`/`exp_avg_sq`) instead of reading empty `self.state`.

## 2. `TrainingManager.reset` clears `NorMuon` momentum buffers on resume

- **Location:** `pretrain/train.py` (originally `train_gpt_moe_et.py`, `TrainingManager.reset`).
- **Root cause:** `self.muon_opt.reset()` is called unconditionally right after
  `opt.load_state_dict(opt_state)` even though `NorMuon` saves `momentum_buffer`,
  `second_momentum_buffer`, and `mantissa` inside `param_groups`.
- **Planned post-refactor fix:** Only call `self.muon_opt.reset()` when `state is None`.

## 3. `grad_norm` variable shadows `grad_norm()` function in `train_sft_et.py`

- **Location:** `sft/train.py` & `alignment/train.py` (originally `train_sft_et.py`, lines 1910-1914).
- **Root cause:** When `grad_clip > 0`, `grad_norm = torch.nn.utils.clip_grad_norm_(...).item()`
  rebinds the name `grad_norm` to a `float`, causing the next line
  `grad_norm_adam = grad_norm(adam_params).item()` to raise `TypeError: 'float' object is not callable`.
- **Observed impact:** Dormant in historical runs because `grad_clip=0.0` was used.
- **Planned post-refactor fix:** Rename the local scalar variable to `total_grad_norm`.
