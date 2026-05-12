"""CPU/export-mode smoke: `marimo export html` for each tutorial notebook."""

from __future__ import annotations

import pytest

from tests.monarch.notebook_export_smoke import run_export_smoke

NOTEBOOKS = [
    "01_history_and_vision.py",
    "02_interactive_devx.py",
    "03_fault_tolerance.py",
    "04_distributed_tensors.py",
    "05_rl_intro.py",
    "06_services.py",
    "07_rdma_weight_sync.py",
    "07b_weight_sync_deep_dive.py",
    "08_rl_e2e.py",
]


@pytest.mark.parametrize("notebook_name", NOTEBOOKS)
def test_marimo_export_smoke(notebook_name: str) -> None:
    proc = run_export_smoke(notebook_name)
    assert proc.returncode == 0, (
        f"marimo export failed for {notebook_name}:\n{proc.stdout}\n{proc.stderr}"
    )
