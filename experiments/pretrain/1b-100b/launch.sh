#!/usr/bin/env bash
set -euo pipefail

export TRAIN_CORPUS_MIX_WEIGHTS="dclm_edu_score3=70,finephrase_faq=25,dolmino_cranecode=4,nemotron_cc_math_4plus=1"
export VAL_CORPUS_MIX_WEIGHTS="${TRAIN_CORPUS_MIX_WEIGHTS}"

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" pretrain/train.py \
  --model_tag d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100 \
  --depth 11 --model_dim 768 --num_heads 6 --head_dim 128 \
  --device_bs 64 --max_seq_len 4096 --total_batch_size 524288 \
  --first_layer_dense true --et_granularity 2 --et_expansion 16 --use_shared_expert true \
  --et_selection_policy topk --et_router_activation sigmoid \
  --et_ema_start_steps 0 --et_threshold_warmup_steps 193000 --et_cutoff_ema_alpha 0.99 \
  --et_capacity_factor 0.5 --et_sync_cutoff_state true \
  --num_iterations 195000 --save_every 49000 --eval_every 500 --eval_tokens 10485760 \
  --vocab_size 50257 --tokenizer_from pretrained --disable_mtp true \
  --gate_lrm 1 --gate_optimizer muon --warmup_steps 500 --warmdown_ratio 0.997 \
  --adam_lr 0.0045 --grad_clip 0
