# Legacy & Archived Code

This directory preserves earlier architecture iterations, exploratory notebooks,
and host-specific operational scripts that predate the current Expert-Thresholding
(ET) MoE pipeline (`model/`, `training/`, `pretrain/`, `sft/`, `alignment/`).

- `models/` — Dense GPT (`gpt_new.py`), MoE-H (`gpt_moe_h.py`, `gpt_moe_h_base.py`),
  and earlier prototypes (`archive/`). Kept so `evaluation/harness.py` can still load
  historical `base` and `moe_h` checkpoints.
- `trainers/` — Pre-ET training scripts (`train_gpt.py`, `train_moe.py`,
  `train_gpt_moe_h.py`, `configurator.py`).
- `tokenizer/` — One-off tokenizer conversion scripts (`superbpe_to_tiktoken.py`,
  `construct_hf_tokenizer.py`, `base_data_to_txt.py`).
- `notebooks/` — Code-only copies (outputs stripped) of early exploratory notebooks.
  Extracted training logs, metrics, and plots from the 5 main ablation notebooks live
  under `experiments/pretrain/architecture-ablations/`.
- `planck_ops/` — Host-specific Planck cluster utilities (`<cluster-user>` / GPU UUID scripts).
- `notes/` — Raw early benchmark scratchpad (`lm_harness_res.txt`).
