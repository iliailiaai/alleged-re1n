#!/usr/bin/env bash
# Evaluate a single checkpoint step of an in-training run on the expanded benchmark set.
# Usage: ./scripts/eval_one.sh [STEP]
#   STEP defaults to 49000. GPU defaults to 7.
#   TAG must match the running checkpoint dir under base_checkpoints/.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
PY="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/eval_results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

TAG="${TAG:-d11_et32_r50k_dclm70_fph25_cranecode4_nemath1_wup1k_100}"
STEP="${1:-49000}"
GPU="${GPU:-7}"
TOK="${TOK:-pretrained}"

checkpoint_dir="${PROJECT_DIR}/base_checkpoints/${TAG}"
model_file="${checkpoint_dir}/model_$(printf '%06d' "${STEP}").pt"
if [[ ! -f "${model_file}" ]]; then
  echo "Missing checkpoint: ${model_file}"
  echo "Available steps in ${checkpoint_dir}:"
  ls "${checkpoint_dir}" 2>/dev/null | grep -E "^model_" | sed 's/model_0*\([0-9]*\)\.pt/  \1/' | sort -n
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU}"

eval_log="${LOG_DIR}/${RUN_ID}_eval_one_${TAG}_${STEP}.log"
echo "=== Eval step ${STEP} of ${TAG} on GPU ${GPU} ==="
echo "[eval] log: ${eval_log}"
echo "  tasks: expanded ($(grep -E '^EXPANDED_TASKS' "${PROJECT_DIR}/eval_harness_entry.py" | cut -d'"' -f2))"

"${PY}" "${PROJECT_DIR}/eval_harness_entry.py" expanded \
  --checkpoint-name "${TAG}" --step "${STEP}" --kind et --device cuda:0 \
  --batch-size auto --tokenizer-from "${TOK}" \
  --output-dir "${OUT_DIR}" --run-id "${RUN_ID}_${TAG}" > "${eval_log}" 2>&1
echo "[eval] ${TAG}@${STEP} done -> ${OUT_DIR}"
echo "=== Table ==="
"${PY}" "${PROJECT_DIR}/scripts/eval_print_all.py" --dir "${OUT_DIR}"
