#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECT_DIR}/.uv-cache}"
RUSTUP_HOME="${RUSTUP_HOME:-${PROJECT_DIR}/.rustup}"
CARGO_HOME="${CARGO_HOME:-${PROJECT_DIR}/.cargo}"
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${PROJECT_DIR}/.cargo-target}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
BASE_DATA_DIR="${BASE_DATA_DIR:-${PROJECT_DIR}/base_data}"
HF_HOME="${HF_HOME:-${PROJECT_DIR}/.hf-cache}"
MAX_PARALLEL_DOWNLOADS="${MAX_PARALLEL_DOWNLOADS:-4}"
DOCS_PER_SHARD="${DOCS_PER_SHARD:-4096}"
ROW_GROUP_SIZE="${ROW_GROUP_SIZE:-1024}"
VAL_DOCS="${VAL_DOCS:-2048}"
TOKENIZER_THREADS="${TOKENIZER_THREADS:-4}"
TOKEN_COUNT_BATCH_SIZE="${TOKEN_COUNT_BATCH_SIZE:-2048}"
DEFERRED_CHECK_DOCS="${DEFERRED_CHECK_DOCS:-1000000}"
TARGET_TOKENS="${TARGET_TOKENS:-100b}"
OVERWRITE="${OVERWRITE:-1}"
RUN_CAPPED="${RUN_CAPPED:-1}"
RUN_CAPPED_STAGE2="${RUN_CAPPED_STAGE2:-0}"
RUN_UNCAPPED="${RUN_UNCAPPED:-1}"
RUN_MANIFEST_CHECKS="${RUN_MANIFEST_CHECKS:-1}"

REVISION_FILE="${REVISION_FILE:-${BASE_DATA_DIR}/hf_revisions.json}"
MANIFEST_FILE="${MANIFEST_FILE:-${BASE_DATA_DIR}/layout_manifest.json}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs/prepare_corpus_mix}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/prepare_corpus_mix_${RUN_ID}.log"

REPOS=(
  "HuggingFaceTB/dclm-edu"
  "nvidia/Nemotron-CC-Math-v1"
  "HuggingFaceFW/finephrase"
  "epfml/FineWeb2-HQ"
  "allenai/dolma3_dolmino_mix-100B-1025"
  "HuggingFaceTB/smoltalk2"
  "HuggingFaceTB/smollm-corpus"
)

CAPPED_CORPORA=(
  "dclm_edu_score3"
  "nemotron_cc_math_4plus"
  "nemotron_cc_math_4plus_MIND"
  "finephrase_faq"
  "finephrase_math"
  "finephrase_table"
  "finephrase_tutorial"
  "fineweb2_hq_rus_Cyrl"
  "cosmopedia_v2"
)

UNCAPPED_CORPORA=(
  "smoltalk2_sft_no_openthoughts3_think"
)

CAPPED_STAGE2_CORPORA=(
  "dolmino_cranecode"
  "smoltalk2_mid_llama_nemotron_reasoning_r1"
)

CAPPED_EXTRA_ARGS=(
  "--tokenizer-from" "pretrained"
  "--target-tokens" "${TARGET_TOKENS}"
  "--deferred-token-budget"
  "--deferred-check-docs" "${DEFERRED_CHECK_DOCS}"
  "--tokenizer-threads" "${TOKENIZER_THREADS}"
  "--token-count-batch-size" "${TOKEN_COUNT_BATCH_SIZE}"
)

mkdir -p "${BASE_DATA_DIR}" "${HF_HOME}" "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

export UV_CACHE_DIR RUSTUP_HOME CARGO_HOME CARGO_TARGET_DIR
export UV_PROJECT_ENVIRONMENT="${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${CARGO_HOME}/bin:${VENV_DIR}/bin:${PATH}"
export BASE_DATA_DIR
export PYTHONUNBUFFERED=1
export HF_HUB_VERBOSITY=warning
export DATASETS_VERBOSITY=warning
export HF_DATASETS_IN_MEMORY_MAX_SIZE=0
export HF_HOME
export HF_DATASETS_CACHE="${HF_HOME}/datasets"

cd "${PROJECT_DIR}"

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Missing project Python: ${PYTHON_BIN}"
  echo "Run scripts/install_deps.sh first, or set PYTHON_BIN to the intended interpreter."
  exit 1
fi

if ! [[ "${MAX_PARALLEL_DOWNLOADS}" =~ ^[0-9]+$ ]] || [ "${MAX_PARALLEL_DOWNLOADS}" -lt 1 ]; then
  echo "MAX_PARALLEL_DOWNLOADS must be a positive integer"
  exit 1
fi

is_enabled() {
  case "$1" in
    1|true|TRUE|yes|YES|on|ON)
      return 0
      ;;
    0|false|FALSE|no|NO|off|OFF)
      return 1
      ;;
    *)
      echo "Expected boolean value, got: $1"
      exit 1
      ;;
  esac
}

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  "$@"
}

find_hf_token() {
  if [ -n "${HF_TOKEN:-}" ]; then
    printf '%s' "${HF_TOKEN}"
    return
  fi
  if [ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]; then
    printf '%s' "${HUGGING_FACE_HUB_TOKEN}"
    return
  fi
  "${PYTHON_BIN}" - <<'PY'
try:
    from huggingface_hub import get_token
except Exception:
    raise SystemExit(0)

token = get_token()
if token:
    print(token, end="")
PY
}

HF_TOKEN="$(find_hf_token)"
if [ -z "${HF_TOKEN}" ]; then
  echo "HF_TOKEN is required for gated datasets such as nvidia/Nemotron-CC-Math-v1."
  echo "Set it first: export HF_TOKEN=..."
  exit 1
fi
export HF_TOKEN
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"

REQUESTED_CORPORA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --corpus)
      REQUESTED_CORPORA+=("$2")
      shift 2
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

if [ ${#REQUESTED_CORPORA[@]} -gt 0 ]; then
  echo "Will only prepare requested corpora: ${REQUESTED_CORPORA[*]}"
fi

echo "Project dir: ${PROJECT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Base data dir: ${BASE_DATA_DIR}"
echo "HF cache dir: ${HF_HOME}"
echo "Revision file: ${REVISION_FILE}"
echo "Manifest file: ${MANIFEST_FILE}"
echo "Log file: ${LOG_FILE}"
echo "Run capped corpora: ${RUN_CAPPED}"
echo "Run capped stage2 corpora: ${RUN_CAPPED_STAGE2}"
echo "Run uncapped corpora: ${RUN_UNCAPPED}"
echo "Run manifest checks: ${RUN_MANIFEST_CHECKS}"

"${PYTHON_BIN}" - <<'PY'
import os
from huggingface_hub import HfApi

token = os.environ["HF_TOKEN"]
whoami = HfApi().whoami(token=token)
print("HF auth ok:", whoami.get("name") or whoami.get("email") or whoami)
PY

if [ ! -s "${REVISION_FILE}" ]; then
  echo "Resolving pinned Hugging Face dataset revisions"
  "${PYTHON_BIN}" - "${REVISION_FILE}" "${REPOS[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

out_path = Path(sys.argv[1])
repos = sys.argv[2:]
token = os.environ["HF_TOKEN"]
api = HfApi()
revisions = {}

for repo in repos:
    sha = api.dataset_info(repo, token=token).sha
    revisions[repo] = sha
    print(f"{repo}={sha}")

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(revisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("Saved pinned revisions to", out_path)
PY
else
  echo "Using existing pinned revisions from ${REVISION_FILE}"
fi

REV_ARGS=()
while IFS= read -r revision_arg; do
  REV_ARGS+=("${revision_arg}")
done < <("${PYTHON_BIN}" - "${REVISION_FILE}" <<'PY'
import json
import sys
from pathlib import Path

revisions = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for repo, sha in revisions.items():
    print("--revision")
    print(f"{repo}={sha}")
PY
)

OVERWRITE_ARGS=()
if is_enabled "${OVERWRITE}"; then
  OVERWRITE_ARGS=("--overwrite")
fi

prepare_one_corpus() {
  local corpus="$1"
  shift
  local corpus_log="${LOG_DIR}/prepare_corpus_mix_${RUN_ID}_${corpus}.log"

  {
    echo "Preparing corpus: ${corpus}"
    echo "Corpus log: ${corpus_log}"
    run_cmd "${PYTHON_BIN}" "data/prepare_corpus_mix.py" \
      "--data-dir" "${BASE_DATA_DIR}" \
      "${REV_ARGS[@]}" \
      "--corpus" "${corpus}" \
      "--docs-per-shard" "${DOCS_PER_SHARD}" \
      "--row-group-size" "${ROW_GROUP_SIZE}" \
      "--val-docs" "${VAL_DOCS}" \
      "${OVERWRITE_ARGS[@]}" \
      "$@"
  } > >(tee -a "${corpus_log}") 2>&1
}

active_job_count() {
  local count
  count="$(jobs -rp | wc -l)"
  echo "${count//[[:space:]]/}"
}

wait_for_slot() {
  local failures_ref="$1"
  while [ "$(active_job_count)" -ge "${MAX_PARALLEL_DOWNLOADS}" ]; do
    if ! wait -n; then
      printf -v "${failures_ref}" '%s' "1"
    fi
  done
}

wait_for_all_jobs() {
  local failures=0
  while [ "$(active_job_count)" -gt 0 ]; do
    if ! wait -n; then
      failures=1
    fi
  done
  return "${failures}"
}

_corpus_wanted() {
  local name="$1"
  if [ ${#REQUESTED_CORPORA[@]} -eq 0 ]; then
    return 0
  fi
  local wanted
  for wanted in "${REQUESTED_CORPORA[@]}"; do
    if [ "$wanted" = "$name" ]; then
      return 0
    fi
  done
  return 1
}

run_capped_corpora() {
  local failures=0
  echo "Preparing capped corpora with up to ${MAX_PARALLEL_DOWNLOADS} parallel jobs"
  for corpus in "${CAPPED_CORPORA[@]}"; do
    if ! _corpus_wanted "$corpus"; then continue; fi
    wait_for_slot failures
    prepare_one_corpus "${corpus}" "${CAPPED_EXTRA_ARGS[@]}" &
  done
  if ! wait_for_all_jobs; then
    failures=1
  fi
  return "${failures}"
}

run_capped_stage2_corpora() {
  local failures=0
  echo "Preparing capped stage2 corpora with up to ${MAX_PARALLEL_DOWNLOADS} parallel jobs"
  for corpus in "${CAPPED_STAGE2_CORPORA[@]}"; do
    if ! _corpus_wanted "$corpus"; then continue; fi
    wait_for_slot failures
    prepare_one_corpus "${corpus}" "${CAPPED_EXTRA_ARGS[@]}" &
  done
  if ! wait_for_all_jobs; then
    failures=1
  fi
  return "${failures}"
}

run_uncapped_corpora() {
  local failures=0
  echo "Preparing uncapped corpora with up to ${MAX_PARALLEL_DOWNLOADS} parallel jobs"
  for corpus in "${UNCAPPED_CORPORA[@]}"; do
    if ! _corpus_wanted "$corpus"; then continue; fi
    wait_for_slot failures
    prepare_one_corpus "${corpus}" &
  done
  if ! wait_for_all_jobs; then
    failures=1
  fi
  return "${failures}"
}

run_manifest_checks() {
  run_cmd "${PYTHON_BIN}" "dataset.py" "--check-mix" "--split" "train"
  run_cmd "${PYTHON_BIN}" "dataset.py" "--check-mix" "--split" "val"
  run_cmd "${PYTHON_BIN}" "dataset.py" "--write-manifest" "${MANIFEST_FILE}" "--manifest-split" "all"
  echo "Saved layout manifest to ${MANIFEST_FILE}"
  run_cmd "${PYTHON_BIN}" "dataset.py" "--verify-manifest" "${MANIFEST_FILE}"
}

if is_enabled "${RUN_CAPPED}"; then
  run_capped_corpora
else
  echo "Skipping capped corpora"
fi

if is_enabled "${RUN_CAPPED_STAGE2}"; then
  run_capped_stage2_corpora
else
  echo "Skipping capped stage2 corpora"
fi

if is_enabled "${RUN_UNCAPPED}"; then
  run_uncapped_corpora
else
  echo "Skipping uncapped corpora"
fi

if is_enabled "${RUN_MANIFEST_CHECKS}"; then
  run_manifest_checks
else
  echo "Skipping manifest checks"
fi

echo "Done. Logs are in ${LOG_DIR}"
