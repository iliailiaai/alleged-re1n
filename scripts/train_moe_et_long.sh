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
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/train_moe_et_long_${RUN_ID}.log"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

cd "${PROJECT_DIR}"

export UV_CACHE_DIR RUSTUP_HOME CARGO_HOME CARGO_TARGET_DIR
export UV_PROJECT_ENVIRONMENT="${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${CARGO_HOME}/bin:${VENV_DIR}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

if [ ! -x "${TORCHRUN_BIN}" ]; then
  echo "Missing project torchrun: ${TORCHRUN_BIN}"
  echo "Run scripts/install_deps.sh first, or set TORCHRUN_BIN to the intended torchrun."
  exit 1
fi

echo "Project dir: ${PROJECT_DIR}"
echo "Torchrun: ${TORCHRUN_BIN}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Log file: ${LOG_FILE}"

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
  --save_every 4000 \
  --num_iterations 7000 \
  --et_capacity_factor 0.5 \
  --model_tag "d11_et32_offmtp_mg1_7k" \
  --tokenizer_from tokenizer_json/corpus_mix_19G_vocab32768 \
  --disable_mtp true \
  --gate_lrm 1.0 \
  --gate_optimizer "muon" \
  --warmdown_ratio 0.25 \
  "$@"
