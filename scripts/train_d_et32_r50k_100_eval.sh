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
MACRO_BLOCKS="${MACRO_BLOCKS:-1}"
DEVICE_BS="${DEVICE_BS:-64}"

GPU="${GPU:-5}"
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
  echo "Run scripts/install_deps.sh first, or set TORCHRUN_BIN to the intended torchrun."
  exit 1
fi
if [ ! -x "${PY}" ]; then
  echo "Missing project python: ${PY}"
  exit 1
fi

MIX="dclm_edu_score3=70,finephrase_faq=25,dolmino_cranecode=4,nemotron_cc_math_4plus=1"
EFFECTIVE_DEPTH=$(( 11 * MACRO_BLOCKS ))
TAG="d${EFFECTIVE_DEPTH}_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100"
TAG=d22_w1664-v2
TOK="pretrained"

echo "run_id=${RUN_ID} gpu=${GPU} (r50k pretrained) macro_blocks=${MACRO_BLOCKS}"
echo "mix: ${MIX}"
echo "tag: ${TAG}"
echo "steps: ${STEP} (=$(( STEP * 524288 / 1000000000 ))B tokens)"
echo "effective depth: $(( 11 * MACRO_BLOCKS )) layers"
echo "lr warmup steps: ${WARMUP_STEPS}"
echo "warmdown ratio: ${WARMDOWN_RATIO}"
echo "save every: ${SAVE_EVERY}"
echo "eval every: ${EVAL_EVERY}"
echo "torch.compile: scope=${TORCH_COMPILE_SCOPE} fullgraph=${TORCH_COMPILE_FULLGRAPH}"
echo "base data dir: ${BASE_DATA_DIR}"

checkpoint_dir="${PROJECT_DIR}/base_checkpoints/${TAG}"
if [[ -e "${checkpoint_dir}" && "${ALLOW_EXISTING_CHECKPOINT_DIR:-0}" != "1" ]]; then
  echo "Refusing to write into existing checkpoint dir: ${checkpoint_dir}"
  echo "Move/remove it first, or set ALLOW_EXISTING_CHECKPOINT_DIR=1 if you really want to reuse it."
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export TRAIN_CORPUS_MIX_WEIGHTS="${MIX}"
export VAL_CORPUS_MIX_WEIGHTS="${MIX}"

train_log="${LOG_DIR}/${RUN_ID}_train_${TAG}.log"
echo "=== Training on GPU ${GPU} (r50k) ==="
echo "[train] log: ${train_log}"
{
  "${TORCHRUN_BIN}" --nproc_per_node="${NPROC_PER_NODE}" train_gpt_moe_et.py \
    --depth 11 \
    --model_dim 1664 \
    --num_heads 13 \
    --head_dim 128 \
    --device_bs "${DEVICE_BS}" \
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
    --gate_lrm 1.0 \
    --gate_optimizer "muon" \
    --macro_blocks "${MACRO_BLOCKS}" \
    --warmup_steps "${WARMUP_STEPS}" \
    --warmdown_ratio "${WARMDOWN_RATIO}"
} > >(tee -a "${train_log}") 2>&1
echo "[train] ${TAG} finished at $(date -Is)"

eval_log="${LOG_DIR}/${RUN_ID}_eval_${TAG}.log"
if compgen -G "${OUT_DIR}/*_${TAG}.json" > /dev/null; then
  echo "[eval] ${TAG} already evaluated in ${OUT_DIR}"
else
  echo "=== Eval on GPU ${GPU} ==="
  echo "[eval] log: ${eval_log}"
  "${PY}" "${PROJECT_DIR}/eval_harness_entry.py" expanded \
    --checkpoint-name "${TAG}" --step "${STEP}" --kind et --device cuda:0 \
    --batch-size auto --tokenizer-from "${TOK}" \
    --output-dir "${OUT_DIR}" --run-id "${RUN_ID}_${TAG}" > "${eval_log}" 2>&1
  echo "[eval] ${TAG} done"
fi

echo "=== Table ==="
"${PY}" "${PROJECT_DIR}/scripts/eval_print_all.py" --dir "${OUT_DIR}"
