#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
[[ -x "$PY" ]] || PY="python3"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-$PROJECT_DIR/eval_results}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
mkdir -p "$OUT_DIR" "$LOG_DIR"

GPU_A="${GPU_A:-4}"
GPU_B="${GPU_B:-6}"
SKIP_CHECKPOINTS="${SKIP_CHECKPOINTS:-}"

echo "run_id=$RUN_ID out_dir=$OUT_DIR log_dir=$LOG_DIR gpu_a=$GPU_A gpu_b=$GPU_B"

run_ckpt() {
  local name="$1" tok="$2"
  export CUDA_VISIBLE_DEVICES="$gpu"
  log="$LOG_DIR/${RUN_ID}_${name}.log"
  if compgen -G "$OUT_DIR/*_${name}.json" > /dev/null; then
    echo "[skip] $name already evaluated in $OUT_DIR"
    return
  fi
  for skip in ${SKIP_CHECKPOINTS//,/ }; do
    if [[ "$name" == "$skip" ]]; then
      echo "[skip] $name in SKIP_CHECKPOINTS"
      return
    fi
  done
  echo "[GPU $gpu] $name"
  $PY "$PROJECT_DIR/eval_harness_entry.py" expanded \
    --checkpoint-name "$name" --step 7000 --kind et --device cuda:0 \
    --batch-size auto --tokenizer-from "$tok" \
    --output-dir "$OUT_DIR" --run-id "${RUN_ID}_${name}" > "$log" 2>&1
  echo "[GPU $gpu] $name done"
}

# 6 checkpoints, 3+3 in parallel on GPU_A and GPU_B
r50k=()
for d in "$PROJECT_DIR"/base_checkpoints/d11_et32_r50k_*_7k; do
  r50k+=("$(basename "$d")")
done
mixcor="d11_et32_offmtp_mg1_7k_tok32k_mixcor"
tok_mixcor="$PROJECT_DIR/tokenizer_json/corpus_mix_19G_vocab32768"

(
  gpu="$GPU_A"
  run_ckpt "${r50k[0]}" "pretrained"
  run_ckpt "${r50k[1]}" "pretrained"
  run_ckpt "${r50k[2]}" "pretrained"
) &

(
  gpu="$GPU_B"
  run_ckpt "${r50k[3]}" "pretrained"
  run_ckpt "${r50k[4]}" "pretrained"
  run_ckpt "$mixcor" "$tok_mixcor"
) &

wait
echo "=== All done ==="
echo "=== Table ==="
$PY "$PROJECT_DIR/scripts/eval_print_all.py" --dir "$OUT_DIR"
