#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

BASE_DATA_DIR="${BASE_DATA_DIR:-${PROJECT_DIR}/base_data_big}"
DCLM_TARGET_TOKENS="${DCLM_TARGET_TOKENS:-241b}"
FAQ_TARGET_TOKENS="${FAQ_TARGET_TOKENS:-222b}"
PREPARE_SH="${PREPARE_SH:-${SCRIPT_DIR}/prepare_corpus_mix.sh}"

if [ ! -x "${PREPARE_SH}" ]; then
  echo "Missing prepare script: ${PREPARE_SH}"
  exit 1
fi

echo "Base data dir: ${BASE_DATA_DIR}"
echo "dclm_edu_score3 budget: ${DCLM_TARGET_TOKENS} (~70B tokens)"
echo "finephrase_faq budget: ${FAQ_TARGET_TOKENS} (~25B tokens)"
echo "Note: existing base_data/ is untouched."

echo
echo "=== [1/2] dclm_edu_score3 (edu_int_score >= 3) ==="
BASE_DATA_DIR="${BASE_DATA_DIR}" TARGET_TOKENS="${DCLM_TARGET_TOKENS}" \
  "${PREPARE_SH}" --corpus dclm_edu_score3

echo
echo "=== [2/2] finephrase_faq (int_score >= 3) ==="
BASE_DATA_DIR="${BASE_DATA_DIR}" TARGET_TOKENS="${FAQ_TARGET_TOKENS}" \
  "${PREPARE_SH}" --corpus finephrase_faq

echo
echo "=== Done. Corpora prepared under ${BASE_DATA_DIR} ==="
