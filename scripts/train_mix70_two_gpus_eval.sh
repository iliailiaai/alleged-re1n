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
STEP="${STEP:-7000}"

GPU_A="${GPU_A:-3}"
GPU_B="${GPU_B:-4}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

export UV_CACHE_DIR RUSTUP_HOME CARGO_HOME CARGO_TARGET_DIR
export UV_PROJECT_ENVIRONMENT="${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${CARGO_HOME}/bin:${VENV_DIR}/bin:${PATH}"
export BASE_DATA_DIR="${BASE_DATA_DIR:-${PROJECT_DIR}/base_data}"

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
TAG_A="d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_7k"
TAG_B="d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_tok32k_7k"
TOK32K="tokenizer_json/corpus_mix_19G_vocab32768"

echo "run_id=${RUN_ID} gpu_a=${GPU_A} (pretrained) gpu_b=${GPU_B} (tok32k)"
echo "mix: ${MIX}"
echo "tag_a: ${TAG_A}"
echo "tag_b: ${TAG_B}"

run_train() {
  local gpu="$1" tag="$2" tok="$3"
  local checkpoint_dir="${PROJECT_DIR}/base_checkpoints/${tag}"
  if [[ -e "${checkpoint_dir}" && "${ALLOW_EXISTING_CHECKPOINT_DIR:-0}" != "1" ]]; then
    echo "Refusing to write into existing checkpoint dir: ${checkpoint_dir}"
    echo "Move/remove it first, or set ALLOW_EXISTING_CHECKPOINT_DIR=1 if you really want to reuse it."
    exit 1
  fi

  export CUDA_VISIBLE_DEVICES="${gpu}"
  export TRAIN_CORPUS_MIX_WEIGHTS="${MIX}"
  export VAL_CORPUS_MIX_WEIGHTS="${MIX}"

  local log="${LOG_DIR}/${RUN_ID}_train_${tag}.log"
  echo "[GPU ${gpu}] training ${tag} (tokenizer=${tok})"
  echo "[GPU ${gpu}] log: ${log}"
  exec > >(tee -a "${log}") 2>&1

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
    --num_iterations "${STEP}" \
    --et_capacity_factor 0.5 \
    --model_tag "${tag}" \
    --vocab_size 50257 \
    --tokenizer_from "${tok}" \
    --disable_mtp true \
    --gate_lrm 1.0 \
    --gate_optimizer "muon" \
    --warmdown_ratio 0.25

  echo "[GPU ${gpu}] training ${tag} finished at $(date -Is)"
}

run_eval() {
  local gpu="$1" name="$2" tok="$3"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  local log="${LOG_DIR}/${RUN_ID}_eval_${name}.log"
  if compgen -G "${OUT_DIR}/*_${name}.json" > /dev/null; then
    echo "[GPU ${gpu}] [skip] ${name} already evaluated in ${OUT_DIR}"
    return
  fi
  echo "[GPU ${gpu}] evaluating ${name}"
  "${PY}" "${PROJECT_DIR}/eval_harness_entry.py" expanded \
    --checkpoint-name "${name}" --step "${STEP}" --kind et --device cuda:0 \
    --batch-size auto --tokenizer-from "${tok}" \
    --output-dir "${OUT_DIR}" --run-id "${RUN_ID}_${name}" > "${log}" 2>&1
  echo "[GPU ${gpu}] eval ${name} done"
}

echo "=== Training (parallel on GPU ${GPU_A} and GPU ${GPU_B}) ==="
(
  run_train "${GPU_A}" "${TAG_A}" "pretrained"
) &
train_a=$!
(
  run_train "${GPU_B}" "${TAG_B}" "${TOK32K}"
) &
train_b=$!
wait "${train_a}"
wait "${train_b}"
echo "=== All training done ==="

echo "=== Eval (parallel on GPU ${GPU_A} and GPU ${GPU_B}) ==="
(
  run_eval "${GPU_A}" "${TAG_A}" "pretrained"
) &
eval_a=$!
(
  run_eval "${GPU_B}" "${TAG_B}" "${TOK32K}"
) &
eval_b=$!
wait "${eval_a}"
wait "${eval_b}"
echo "=== All eval done ==="

echo "=== Table ==="
"${PY}" "${PROJECT_DIR}/scripts/eval_print_all.py" --dir "${OUT_DIR}"
