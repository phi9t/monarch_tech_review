#!/usr/bin/env bash
# Apply optional overlay patches after checking out third_party/monarch.
# Mandatory vendoring stays tag-clean; patches here are optional ergonomics only.
#
# Uses patch files when possible, then falls back to a tolerant string overlay for
# 0001-setup-py-monarch-rust-threads (avoids failures when upstream line numbers drift
# or the overlay was partially applied ahead of git apply).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MONARCH="${ROOT}/third_party/monarch"
PATCH_DIR="${ROOT}/patches/monarch_vendor/optional"
OVERLAY="${ROOT}/scripts/vendor_monarch/setup_rust_threads_overlay.py"

if [[ ! -f "${MONARCH}/setup.py" ]]; then
  echo "error: ${MONARCH} missing.\nClone with submodules: git clone --recurse-submodules <url>\nor from existing clone: git submodule update --init --recursive" >&2
  exit 1
fi

apply_rust_threads_patch() {
  local p="$1"
  echo "applying $(basename "${p}") (or idempotent fallback)"
  if git -C "${MONARCH}" apply "${p}" 2>/dev/null; then
    return 0
  fi
  if grep -q "MONARCH_RUST_THREADS" "${MONARCH}/setup.py"; then
    echo "already applied ($(basename "${p}") content present); skipping"
    return 0
  fi
  echo "note: unified diff rejected (branch differs or patch already staged); applying string overlay …" >&2
  python3 "${OVERLAY}" "${MONARCH}/setup.py"
}

shopt -s nullglob
patches=( "${PATCH_DIR}"/*.patch )
if [[ ${#patches[@]} -eq 0 ]]; then
  echo "no patches in ${PATCH_DIR}"
  exit 0
fi

for p in "${patches[@]}"; do
  bn=$(basename "${p}")
  case "${bn}" in
    0001-setup-py-monarch-rust-threads.patch)
      apply_rust_threads_patch "${p}"
      ;;
    *)
      echo "applying ${bn}"
      git -C "${MONARCH}" apply "${p}"
      ;;
  esac
done

echo "ok: processed ${#patches[@]} optional patch(es) under ${PATCH_DIR}"
