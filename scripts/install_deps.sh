#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

PYTHON_VERSION="${PYTHON_VERSION:-python3}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
UV_INSTALL_DIR="${UV_INSTALL_DIR:-${PROJECT_DIR}/.uv/bin}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECT_DIR}/.uv-cache}"
UV_INDEX_STRATEGY="${UV_INDEX_STRATEGY:-unsafe-best-match}"
RUSTUP_HOME="${RUSTUP_HOME:-${PROJECT_DIR}/.rustup}"
CARGO_HOME="${CARGO_HOME:-${PROJECT_DIR}/.cargo}"
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${PROJECT_DIR}/.cargo-target}"
RUSTUP_INIT_SKIP_PATH_CHECK="${RUSTUP_INIT_SKIP_PATH_CHECK:-yes}"

export UV_CACHE_DIR RUSTUP_HOME CARGO_HOME CARGO_TARGET_DIR RUSTUP_INIT_SKIP_PATH_CHECK
export UV_PROJECT_ENVIRONMENT="${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${UV_INSTALL_DIR}:${CARGO_HOME}/bin:${VENV_DIR}/bin:${PATH}"

cd "${PROJECT_DIR}"

UV_BIN="${UV_BIN:-}"

if [ -n "${UV_BIN}" ]; then
  if [ ! -x "${UV_BIN}" ]; then
    echo "UV_BIN points to a non-executable file: ${UV_BIN}"
    exit 1
  fi
elif [ -x "${UV_INSTALL_DIR}/uv" ]; then
  UV_BIN="${UV_INSTALL_DIR}/uv"
elif command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
else
  mkdir -p "${UV_INSTALL_DIR}"
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="${UV_INSTALL_DIR}" sh
  UV_BIN="${UV_INSTALL_DIR}/uv"
fi

"${UV_BIN}" --version
"${UV_BIN}" venv "${VENV_DIR}" --python "${PYTHON_VERSION}"

if [ ! -x "${CARGO_HOME}/bin/cargo" ] || [ ! -x "${CARGO_HOME}/bin/rustc" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path
fi

if [ -f "${CARGO_HOME}/env" ]; then
  # shellcheck disable=SC1091
  source "${CARGO_HOME}/env"
else
  export PATH="${CARGO_HOME}/bin:${PATH}"
fi

rustc --version
cargo --version

"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" -U pip maturin
"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" --index-strategy "${UV_INDEX_STRATEGY}" -r requirements.txt
"${VENV_DIR}/bin/python" -m maturin develop

echo "Project-local environment is ready."
echo "Activate it with: source ${VENV_DIR}/bin/activate"
