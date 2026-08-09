#!/usr/bin/env bash
# Run SFT instruct evaluation in two waves:
#   1. Local checkpoints (ours)
#   2. HF instruct baselines
#
# Usage:
#   scripts/run_sft_eval_ours_then_hf.sh           # full eval
#   scripts/run_sft_eval_ours_then_hf.sh --smoke   # quick smoke (1 example each)

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# Load env (HF_TOKEN, OPENROUTER_API_KEY, etc.)
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

# Parse args
SMOKE=false
DEVICE="cuda:0"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            SMOKE=true
            shift
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# Build flag sets
LIMIT_FLAGS=""
if $SMOKE; then
    LIMIT_FLAGS="--limit 1 --n-answers 1 --max-instances 1"
    echo "=== SMOKE MODE (1 example per benchmark) ==="
else
    echo "=== FULL EVAL MODE ==="
fi

RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="eval_results/sft"
COMMON_FLAGS="--harness --mtbench --alpaca --device ${DEVICE} --batch-size 1 --confirm-run-unsafe-code --output-dir ${OUT_DIR} --run-id ${RUN_ID}"

LOCAL_MODELS="d11-et32-instruct-0.04-npr,d11-et32-instruct-pr,d11-et32-instruct-pr-po"
HF_MODELS="Qwen1.5-0.5B-Chat,SmolLM-135M-Instruct,SmolLM2-135M-Instruct,SmolLM-360M-Instruct,SmolLM2-360M-Instruct,LFM2.5-230M,gemma-3-270m-it"

echo "Run ID: ${RUN_ID}"
echo "Device: ${DEVICE}"
echo "Output: ${OUT_DIR}"
echo ""

echo "=== 1/2 Running local checkpoints ==="
CUDA_VISIBLE_DEVICES="${DEVICE##cuda:}" .venv/bin/python scripts/eval_instruct.py \
    --model "${LOCAL_MODELS}" \
    ${LIMIT_FLAGS} \
    ${COMMON_FLAGS}

echo ""
echo "=== 2/2 Running HF baselines ==="
CUDA_VISIBLE_DEVICES="${DEVICE##cuda:}" .venv/bin/python scripts/eval_instruct.py \
    --model "${HF_MODELS}" \
    ${LIMIT_FLAGS} \
    ${COMMON_FLAGS}

echo ""
echo "=== Done ==="
echo "Results in: ${OUT_DIR}"
