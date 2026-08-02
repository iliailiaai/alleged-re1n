#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECT_DIR}/.uv-cache}"
RUSTUP_HOME="${RUSTUP_HOME:-${PROJECT_DIR}/.rustup}"
CARGO_HOME="${CARGO_HOME:-${PROJECT_DIR}/.cargo}"
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${PROJECT_DIR}/.cargo-target}"
TORCHRUN_BIN="${TORCHRUN_BIN:-${VENV_DIR}/bin/torchrun}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs/train_moe_et_mix_series_gpu2_extra}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_FILE="${LOG_DIR}/train_moe_et_mix_series_gpu2_extra_${RUN_ID}.log"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

cd "${PROJECT_DIR}"

export UV_CACHE_DIR RUSTUP_HOME CARGO_HOME CARGO_TARGET_DIR
export UV_PROJECT_ENVIRONMENT="${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${CARGO_HOME}/bin:${VENV_DIR}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export BASE_DATA_DIR="${BASE_DATA_DIR:-${PROJECT_DIR}/base_data}"

if [ ! -x "${TORCHRUN_BIN}" ]; then
  echo "Missing project torchrun: ${TORCHRUN_BIN}"
  echo "Run scripts/install_deps.sh first, or set TORCHRUN_BIN to the intended torchrun."
  exit 1
fi

echo "Project dir: ${PROJECT_DIR}"
echo "Torchrun: ${TORCHRUN_BIN}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "BASE_DATA_DIR: ${BASE_DATA_DIR}"
echo "Log file: ${LOG_FILE}"
echo "Extra train args: $*"

run_exp() {
  local model_tag="$1"
  local corpus_mix="$2"
  shift 2

  local checkpoint_dir="${PROJECT_DIR}/base_checkpoints/${model_tag}"
  if [[ -e "${checkpoint_dir}" && "${ALLOW_EXISTING_CHECKPOINT_DIR:-0}" != "1" ]]; then
    echo
    echo "Refusing to write into existing checkpoint dir: ${checkpoint_dir}"
    echo "Move/remove it first, or set ALLOW_EXISTING_CHECKPOINT_DIR=1 if you really want to reuse it."
    exit 1
  fi

  export TRAIN_CORPUS_MIX_WEIGHTS="${corpus_mix}"
  export VAL_CORPUS_MIX_WEIGHTS="${corpus_mix}"

  echo
  echo "================================================================================"
  echo "Starting experiment: ${model_tag}"
  echo "TRAIN_CORPUS_MIX_WEIGHTS: ${TRAIN_CORPUS_MIX_WEIGHTS}"
  echo "Started at: $(date -Is)"
  echo "================================================================================"

  "${TORCHRUN_BIN}" --nproc_per_node="${NPROC_PER_NODE}" train_gpt_moe_et.py \
    --depth 11 \
    --model_dim 768 \
    --num_heads 6 \
    --head_dim 128 \
    --device_bs 64 \
    --max_seq_len 4096 \
    --first_layer_dense True \
    --et_granularity 2 \
    --et_expansion 16 \
    --use_shared_expert True \
    --et_selection_policy "topk" \
    --et_router_activation sigmoid \
    --et_ema_start_steps 0 \
    --et_threshold_warmup_steps 4000 \
    --et_cutoff_ema_alpha 0.99 \
    --save_every -1 \
    --num_iterations 7000 \
    --et_capacity_factor 0.5 \
    --model_tag "${model_tag}" \
    --vocab_size 50257 \
    --tokenizer_from pretrained \
    --disable_mtp true \
    --gate_lrm 1.0 \
    --gate_optimizer "muon" \
    --warmdown_ratio 0.25 \
    "$@"

  echo
  echo "Finished experiment: ${model_tag}"
  echo "Finished at: $(date -Is)"
}

# 1) finephrase_faq (30%) + dclm_edu_score3 (70%)
run_exp \
  "d11_et32_r50k_finephraseFaq30_dclm70_7k" \
  "finephrase_faq=30,dclm_edu_score3=70" \
  "$@"

# 2) cosmopedia_v2 (30%) + dclm_edu_score3 (70%)
run_exp \
  "d11_et32_r50k_cosmopedia30_dclm70_7k" \
  "cosmopedia_v2=30,dclm_edu_score3=70" \
  "$@"

echo
echo "All experiments finished at: $(date -Is)"
