"""Helpers to validate marimo notebooks via `marimo export html` (CPU/export mode)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
ZEPHYR_RUNNER = REPO_ROOT / "scripts" / "zephyr_uv_run.sh"


def _uv_run(*args: str) -> list[str]:
    if ZEPHYR_RUNNER.exists() and os.path.exists("/opt/spack_store/view/bin/python"):
        return [str(ZEPHYR_RUNNER), *args]
    return ["uv", "run", *args]


def run_export_smoke(notebook_name: str) -> subprocess.CompletedProcess[str]:
    notebook_path = NOTEBOOKS_DIR / notebook_name
    assert notebook_path.is_file(), f"notebook not found: {notebook_path}"

    env = os.environ.copy()
    env["MARIMO_NOTEBOOK_EXPORT"] = "1"
    if "HF_HUB_OFFLINE" not in env:
        env["HF_HUB_OFFLINE"] = "0"

    cmd = _uv_run(
        "marimo",
        "export",
        "html",
        str(notebook_path),
        "-o",
        "/tmp/marimo_smoke_export.html",
        "-f",
    )
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
