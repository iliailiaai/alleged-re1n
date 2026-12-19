#!/usr/bin/env bash
set -euo pipefail

# Reproducible DP1/DP4 launcher (use --dry-run to inspect resolved command)
python pretrain/launch.py \
  --world-size "${WORLD_SIZE:-4}" \
  --gpus "${GPUS:-0,1,2,3}" \
  --data-dir "${BASE_DATA_DIR:?Set BASE_DATA_DIR to the full corpus directory}" \
  --run-name "${RUN_NAME:-d22_w1664_v2_dp4}"
