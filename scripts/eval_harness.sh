#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODE="${1:-}"
if [[ -z "$MODE" || "$MODE" == "-h" || "$MODE" == "--help" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
  if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="${PYTHON_BIN_FALLBACK:-python3}"
  fi
  "$PYTHON_BIN" "$PROJECT_DIR/evaluation/harness.py" --help
  exit 0
fi
shift

if [[ -n "${EVAL_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$EVAL_CUDA_VISIBLE_DEVICES"
fi

export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$MODE}"
export OUT_DIR="${OUT_DIR:-$PROJECT_DIR/eval_results}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LOG_FILE="${LOG_FILE:-$LOG_DIR/eval_harness_${RUN_ID}.log}"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${PYTHON_BIN_FALLBACK:-python3}"
fi

{
  echo "mode=$MODE"
  echo "run_id=$RUN_ID"
  echo "out_dir=$OUT_DIR"
  echo "log_file=$LOG_FILE"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-}"
  echo "python=$PYTHON_BIN"
  echo
} | tee "$LOG_FILE"

"$PYTHON_BIN" "$PROJECT_DIR/evaluation/harness.py" "$MODE" \
  --output-dir "$OUT_DIR" \
  --run-id "$RUN_ID" \
  "$@" 2>&1 | tee -a "$LOG_FILE"
