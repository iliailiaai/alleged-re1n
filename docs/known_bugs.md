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

## 4. [FIXED] `inference/loader.py` and `evaluation/harness.py` left `model.split_embed = False` and mismatched `ws`/YaRN replay

- **Location:** `inference/loader.py`, `evaluation/harness.py`, `inference/interact.py`.
- **Root cause:** `GPT.split_embed` is not stored in `state_dict`, so post-split pretrain,
  SFT, and alignment checkpoints silently embedded inputs with `lm_head.weight` instead of
  the trained `embed.weight`. SFT/PO checkpoints also received `ws=(6, 13)` instead of
  `(6, 20)`, intermediate pretrain checkpoints replayed YaRN all the way to step 195k, and
  `--disable_ws_schedule` checkpoints used wrong windows.
- **Fix:** Added `resolve_split_embed`, `resolve_inference_ws`, and
  `replay_yarn_for_checkpoint` in `inference/loader.py` and shared them with
  `evaluation/harness.py`, plus automatic `_orig_mod.` prefix stripping.

## 5. [FIXED] Eager-mode `key_offset` overlapping in-place slice copy corrupted keys on L3/L10

- **Location:** `model/attention.py` (`CausalSelfAttention.forward`).
- **Root cause:** `k[:, 1:, :, sl] = k[:, :-1, :, sl]` without `.clone()` caused an
  overlapping-memory write race on CUDA (`diff=1536`) and forward overwrite on CPU
  (`diff=47616`) whenever attention ran outside full-model `torch.compile` (including
  `compile_scope="non_attn"` on B300 and all non-cached inference/eval).
- **Fix:** Added `.clone()` on the source slices, matching `torch.compile` and `KVCache`.

## 6. [FIXED] `_IS_NAIVE_FLASH_ATTN` identity check was always `False`, disabling fused SDPA prefill

- **Location:** `model/attention.py`.
- **Root cause:** `_wrap_naive_flash_attn_interface()` wrapped `_naive_flash_attn_varlen`
  in a lambda, so `is _naive_flash_attn_varlen` always evaluated to `False`.
- **Fix:** Marked the naive interface with `is_naive=True`.

## 7. [FIXED] `GPT` did not store `self.max_seq_len` / `self.seq_len`

- **Location:** `model/gpt.py`, `model/kv_cache.py`.
- **Root cause:** `GPT.__init__` forwarded `max_seq_len` to submodules without assigning
  `self.max_seq_len`, crashing default `model.allocate_kv_cache()` and disabling prompt
  truncation in `EvalLM`.
- **Fix:** Stored `self.seq_len` and `self.max_seq_len` in `GPT.__init__`, and unwrapped
  `_orig_mod` in `KVCache.allocate`.

## 8. [FIXED] `evaluation/` stop-string slicing, EOS handling, MT-Bench Turn 2, and broken legacy scripts

- **Location:** `evaluation/wrapper.py`, `evaluation/instruct.py`, `evaluation/harness.py`.
- **Fix:** Stripped stop strings in `_slice_until`, checked EOS before appending to
  `gen_toks`, defaulted chat-template `eos_token_id` to `<|assistant_end|>`, returned
  `List[float]` from `loglikelihood_rolling`, truncated `_loglikelihood_tokens` to
  `max_seq_len`, generated MT-Bench Turn 2 with Turn 1 history, fixed `--redo` / `args.step`
  mutation / HFLM `--use-cache`, and removed broken legacy `base_eval.py`/`core_eval.py`/`loss_eval.py`.

## 9. [FIXED] Nucleus `top_p` off-by-one and `GPT.generate` FP32/vocab masking

- **Location:** `inference/engine.py`, `model/gpt.py`, `evaluation/wrapper.py`, `inference/interact.py`.
- **Fix:** Shifted `top_p` cutoff mask by 1 token so the threshold-crossing token is kept,
  guarded `0.0 < top_p < 1.0`, cast `GPT.generate` logits to `float32`, avoided dividing by
  `1e-8` in greedy mode, and passed `vocab_size` masking from `interact.py`.

## 10. [FIXED] Restored `DistAdam.wait_for_gradients()` for SFT and alignment

- **Location:** `training/optimizers.py`.
- **Fix:** Restored `DistAdam.wait_for_gradients()` needed by `sft/train.py:630` and
  `alignment/train.py:284`.

## 11. [FIXED] SFT/Alignment `orig_model` captured after `torch.compile`, missing `pos`, HyPO masking, and replay schedule

- **Location:** `sft/train.py`, `sft/dataloader.py`, `alignment/train.py`, `alignment/dataloader.py`, `alignment/hypo.py`.
- **Fix:** Captured `orig_model = model` before `compile_model_for_runtime` (preventing `_orig_mod.` keys in checkpoints), added per-document `pos` to SFT/PO dataloaders and training/val calls, capped post-train `seq_len` to `max(cfg.seq_len, MAX_TOKENS)`, filtered 0-response truncated preference pairs and masked only the final assistant turn in multi-turn HyPO, aligned `ref_model` train/eval routing parity and passed `val_schedule` in `run_po_val`, fixed even pretrain-replay interleaving, and fixed `ValSubset` padded packing.

## 12. [FIXED] Pretrain warmup clamp, `val_steps`/`max_seq_len`, `last_step` break, `pos`, MTP, `val_loss` init, and `sharded` `DistAdam`

- **Location:** `pretrain/train.py`, `training/optimizers.py`, `training/schedulers.py`, `training/checkpointing.py`, `data/dataloader.py`, `model/gpt.py`, `model/moe.py`, `tokenizer/tokenizer.py`.
- **Fix:** Clamped `warmup_steps` to `[0, num_iterations]`, fixed `val_steps = eval_tokens // (device_bs * max_seq_len * world_size)` and bounded `GPT.max_seq_len`, stopped after final validation/save on `last_step` without an extra `ws_long=20` step, passed per-sequence `pos` in pretrain train/val, fixed MTP FP32 `logsumexp` + cross-document masking + `disable_mtp` train-loss denominator, initialized `val_loss`, fixed `DistAdam` sharding fallback when `shape[0] % world_size != 0` and `scalars` trim on load, guarded `trace_cum` with `if self.training:`, fixed `find_last_step` numeric max, fixed `cooldown_frac=0.0` `ZeroDivisionError`, guarded `row_groups` infinite spin, made `ensure_tokenizer_json_special_tokens` idempotent + atomic, and added fail-fast `NotImplementedError` guards for unsupported `grad_clip > 0` (sharded/SFT/alignment) and `use_aux_loss=True`.
