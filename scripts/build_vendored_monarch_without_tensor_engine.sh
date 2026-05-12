#!/usr/bin/env bash
# Build or install torchmonarch from the vendored submodule without tensor_engine.
#
# Source builds (`uv sync`) need Rust nightly, protobuf, cmake, ninja, etc. (see third_party/monarch/README.md).
# On many toolchain + Rust edition combinations the crates.io `zvariant` 5.x stack hits rustc errors
# (commonly `E0463`/derive-helper resolution inside `zvariant`; see patches/monarch_vendor/README.md).
# When `uv sync` fails, this script installs the pinned PyPI wheel from the repo pyproject.toml (same pins as notebooks).
#
# Env:
#   MONARCH_VENDOR_WHEEL_ONLY — if 1: skip compiling; install wheel only.
#   MONARCH_REQUIRE_SOURCE — if 1: do not fall back to the wheel when `uv sync` fails (exit non-zero).
#   MONARCH_APPLY_SETUP_OVERLAY — default 1: rewrite setup.py so MONARCH_RUST_THREADS controls -Zthreads (upstream hard-codes 16).
#       Set to 0 to leave submodule setup.py untouched (then MONARCH_RUST_THREADS has no effect).
#   MONARCH_RUST_THREADS — passed through setup.py when overlay is on (default 1 here to ease flaky proc-macro builds).
#   CARGO_BUILD_JOBS — default 1 before `uv sync` / Cargo (helps some flaky rustc / proc-macro jobs).
#   RUSTUP_TOOLCHAIN — submodule default nightly-2026-01-18 if unset (see third_party/monarch/rust-toolchain).
#   TORCHMONARCH_PIP_SPEC — override wheel spec (default: pinned version from ../../pyproject.toml).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MONARCH_DIR="${ROOT}/third_party/monarch"
PYPROJECT="${ROOT}/pyproject.toml"

_torch_from_pyproject() {
  # torchmonarch==0.4.1  →  torchmonarch==0.4.1
  local pin
  pin="$(grep -E 'torchmonarch==[0-9]' "${PYPROJECT}" | head -1 | grep -Eo 'torchmonarch==[^[:space:],]+' | sed 's/torchmonarch==//' | tr -d '"' || true)"
  if [[ -z "${pin}" ]]; then
    echo "warning: torchmonarch pin not found in pyproject.toml; using 0.4.1" >&2
    pin="0.4.1"
  fi
  echo "${pin}"
}

TORCHMONARCH_PIP_SPEC="${TORCHMONARCH_PIP_SPEC:-torchmonarch==$(_torch_from_pyproject)}"

if [[ ! -f "${MONARCH_DIR}/pyproject.toml" ]]; then
  echo "error: missing ${MONARCH_DIR}; git submodule update --init --recursive" >&2
  exit 1
fi

export USE_TENSOR_ENGINE=0
export MONARCH_RUST_THREADS="${MONARCH_RUST_THREADS:-1}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"

# Monarch upstream pins nightly-2026-01-18; honor unless caller overrides.
export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-nightly-2026-01-18}"

# Without this, Monarch setup.py ignores MONARCH_RUST_THREADS (always -Zthreads=16).
export MONARCH_APPLY_SETUP_OVERLAY="${MONARCH_APPLY_SETUP_OVERLAY:-1}"

cd "${MONARCH_DIR}"

wheel_only() {
  echo "Installing ${TORCHMONARCH_PIP_SPEC} into ${MONARCH_DIR}/.venv …"
  uv venv --allow-existing
  uv pip install "${TORCHMONARCH_PIP_SPEC}"
  "${MONARCH_DIR}/.venv/bin/python" -c "from monarch import actor; print('smoke (wheel):', 'monarch.actor import OK')"
}

if [[ "${MONARCH_VENDOR_WHEEL_ONLY:-0}" == "1" ]]; then
  echo "MONARCH_VENDOR_WHEEL_ONLY=1: skipping source build"
  wheel_only
  exit 0
fi

if [[ "${MONARCH_APPLY_SETUP_OVERLAY}" == "1" ]]; then
  python3 "${ROOT}/scripts/vendor_monarch/setup_rust_threads_overlay.py" "${MONARCH_DIR}/setup.py"
fi

if uv sync "$@"; then
  echo "ok: editable source install (USE_TENSOR_ENGINE=0)"
  uv run python -c "from monarch import actor; print('smoke:', 'monarch.actor import OK')"
  exit 0
fi

echo "error: editable install via uv sync failed." >&2
echo "hints (see patches/monarch_vendor/README.md \"Source builds and zvariant\"):" >&2
echo "  - Use wheel: MONARCH_VENDOR_WHEEL_ONLY=1 ./scripts/build_vendored_monarch_without_tensor_engine.sh" >&2
echo "  - Stale rustc incremental artifacts: (cd third_party/monarch && cargo clean) then rerun this script." >&2
echo "  - Setup overlay is on by default; disable with MONARCH_APPLY_SETUP_OVERLAY=0 if you must keep setup.py pristine." >&2
echo "  - Try another Rust via RUSTUP_TOOLCHAIN=… (upstream uses nightly matching third_party/monarch/rust-toolchain)." >&2

if [[ "${MONARCH_REQUIRE_SOURCE:-0}" == "1" ]]; then
  echo "MONARCH_REQUIRE_SOURCE=1 - not falling back to PyPI wheels." >&2
  exit 1
fi

echo "warn: falling back to PyPI wheel (${TORCHMONARCH_PIP_SPEC})." >&2
wheel_only
