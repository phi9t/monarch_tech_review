#!/usr/bin/env bash
# Build Pages from the pinned Monarch sources. No GPU or model downloads.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ! -f third_party/monarch/LICENSE ]]; then
  echo "Initialize the Monarch source with git submodule update --init third_party/monarch" >&2
  exit 1
fi
if [[ -x /opt/spack_store/view/bin/python ]]; then
  exec ./scripts/zephyr_uv_run.sh python browser/build.py
fi
exec "${PYTHON:-python3}" browser/build.py
