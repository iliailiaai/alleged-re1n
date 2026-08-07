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
PY="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/eval_results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
STEP="${STEP:-195000}"

GPU="${GPU:-7}"
RESUME_STEP="${RESUME_STEP:-49000}"
GATE_LRM="${GATE_LRM:-0.5}"
SAVE_EVERY="${SAVE_EVERY:-49000}"
EVAL_EVERY="${EVAL_EVERY:-500}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
WARMDOWN_RATIO="${WARMDOWN_RATIO:-0.997}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

export UV_CACHE_DIR RUSTUP_HOME CARGO_HOME CARGO_TARGET_DIR
export UV_PROJECT_ENVIRONMENT="${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${CARGO_HOME}/bin:${VENV_DIR}/bin:${PATH}"
export BASE_DATA_DIR="${BASE_DATA_DIR:-${PROJECT_DIR}/base_data_big}"
export TORCH_COMPILE_SCOPE="${TORCH_COMPILE_SCOPE:-non_attn}"
export TORCH_COMPILE_FULLGRAPH="${TORCH_COMPILE_FULLGRAPH:-true}"

if [ ! -x "${TORCHRUN_BIN}" ]; then
  echo "Missing project torchrun: ${TORCHRUN_BIN}"
  exit 1
fi
if [ ! -x "${PY}" ]; then
  echo "Missing project python: ${PY}"
  exit 1
fi

MIX="dclm_edu_score3=70,finephrase_faq=25,dolmino_cranecode=4,nemotron_cc_math_4plus=1"
SRC_TAG="d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100"
TAG="${SRC_TAG}_g05"
TOK="pretrained"

echo "run_id=${RUN_ID} gpu=${GPU} resume=${RESUME_STEP} gate_lrm=${GATE_LRM} (r50k pretrained)"
echo "mix: ${MIX}"
echo "tag: ${TAG} (resume copy of ${SRC_TAG})"
echo "steps: ${STEP} (=$(( STEP * 524288 / 1000000000 ))B tokens total schedule)"
echo "save every: ${SAVE_EVERY}"
echo "eval every: ${EVAL_EVERY}"

src_dir="${PROJECT_DIR}/base_checkpoints/${SRC_TAG}"
dst_dir="${PROJECT_DIR}/base_checkpoints/${TAG}"

mkdir -p "${dst_dir}"
for f in "model_$(printf %06d "${RESUME_STEP}").pt" "meta_$(printf %06d "${RESUME_STEP}").pt" "optim_$(printf %06d "${RESUME_STEP}")_rank0.pt"; do
  if [ ! -f "${src_dir}/${f}" ]; then
    echo "Missing source checkpoint file: ${src_dir}/${f}"
    exit 1
  fi
  if [ ! -f "${dst_dir}/${f}" ]; then
    cp "${src_dir}/${f}" "${dst_dir}/${f}"
    echo "copied ${f}"
  else
    echo "already present: ${f}"
  fi
done

export CUDA_VISIBLE_DEVICES="${GPU}"
export TRAIN_CORPUS_MIX_WEIGHTS="${MIX}"
export VAL_CORPUS_MIX_WEIGHTS="${MIX}"
export ALLOW_EXISTING_CHECKPOINT_DIR=1

train_log="${LOG_DIR}/${RUN_ID}_train_${TAG}.log"
echo "=== Resuming training on GPU ${GPU} (r50k) ==="
echo "[train] log: ${train_log}"
{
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
    --et_threshold_warmup_steps "${ET_THRESHOLD_WARMUP_STEPS:-193000}" \
    --et_cutoff_ema_alpha 0.99 \
    --save_every "${SAVE_EVERY}" \
    --eval_every "${EVAL_EVERY}" \
    --num_iterations "${STEP}" \
    --et_capacity_factor 0.5 \
    --model_tag "${TAG}" \
    --vocab_size 50257 \
    --tokenizer_from "${TOK}" \
    --disable_mtp true \
    --gate_lrm "${GATE_LRM}" \
    --gate_optimizer "muon" \
    --resume_from_step "${RESUME_STEP}" \
    --warmup_steps "${WARMUP_STEPS}" \
    --warmdown_ratio "${WARMDOWN_RATIO}"
} > >(tee -a "${train_log}") 2>&1
echo "[train] ${TAG} finished at $(date -Is)"

echo "=== Table ==="
"${PY}" "${PROJECT_DIR}/scripts/eval_print_all.py" --dir "${OUT_DIR}"
