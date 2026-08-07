#!/usr/bin/env bash
# Evaluate HuggingFace models through lm-eval harness on the expanded benchmark set.
# Usage: ./scripts/eval_hf.sh [MODEL]
#   MODEL: 'all' (default), a 1-based index into MODELS, or a full HF repo id.
#   GPU defaults to 7. Set HF_TOKEN to auth against gated repos (e.g. gemma-3).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
PY="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/eval_results}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

GPU="${GPU:-7}"
TASKS="${TASKS:-hellaswag,winogrande,piqa,boolq,arc_easy,drop,openbookqa,commonsense_qa,squadv2,triviaqa,mmlu,humaneval}"

# HF repo ids. Models that need trust_remote_code are marked below in TRUST.
MODELS=(
  "HuggingFaceTB/SmolLM-135M"
  "HuggingFaceTB/SmolLM2-135M"
  "HuggingFaceTB/SmolLM-360M"
  "HuggingFaceTB/SmolLM2-360M"
  "Qwen/Qwen1.5-0.5B"
  "TinyLlama/TinyLlama-1.1B-step-50K-105b"
  "facebook/MobileLLM-R1-140M-base"
  "LiquidAI/LFM2.5-230M-Base"
  "google/gemma-3-270m"
)

declare -A TRUST=(
  ["facebook/MobileLLM-R1-140M-base"]=1
  ["LiquidAI/LFM2.5-230M-Base"]=1
)

mkdir -p "${LOG_DIR}" "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU}"

if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
  echo "HF_TOKEN set: gated model access enabled"
fi

run_one() {
  local model="$1"
  local tag="${model//\//_}"
  local out="${OUT_DIR}/${RUN_ID}_${tag}.json"
  local log="${LOG_DIR}/${RUN_ID}_eval_hf_${tag}.log"

  if [[ -f "${out}" ]]; then
    echo "[eval] ${model} already evaluated: ${out}"
    return 0
  fi

  echo "=== HF eval ${model} on GPU ${GPU} ==="
  echo "[eval] log: ${log}"

  local args=(
    --pretrained "${model}"
    --tasks "${TASKS}"
    --device cuda:0
    --batch-size auto
    --confirm-run-unsafe-code
    --output-dir "${OUT_DIR}"
    --run-id "${RUN_ID}_${tag}"
  )
  if [[ "${TRUST[${model}]:-0}" == "1" ]]; then
    echo "[eval] trust_remote_code: true"
    args+=(--trust-remote-code)
  fi

  "${PY}" "${PROJECT_DIR}/eval_harness_entry.py" hf "${args[@]}" > "${log}" 2>&1
  echo "[eval] ${model} done -> ${out}"
}

SELECTOR="${1:-all}"
if [[ "${SELECTOR}" == "all" ]]; then
  for model in "${MODELS[@]}"; do
    if ! run_one "${model}"; then
      echo "[eval] ${model} FAILED (see log above)"
    fi
  done
elif [[ "${SELECTOR}" =~ ^[0-9]+$ ]]; then
  if ! run_one "${MODELS[$((SELECTOR - 1))]}"; then
    echo "[eval] ${MODELS[$((SELECTOR - 1))]} FAILED (see log above)"
  fi
else
  if ! run_one "${SELECTOR}"; then
    echo "[eval] ${SELECTOR} FAILED (see log above)"
  fi
fi

echo "=== Table ==="
"${PY}" "${PROJECT_DIR}/scripts/eval_print_all.py" --dir "${OUT_DIR}"
