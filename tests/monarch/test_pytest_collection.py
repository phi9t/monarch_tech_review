"""Tests for the repository's pytest collection contract."""

from __future__ import annotations

from pathlib import Path


def test_pytest_collects_repo_script_tests(repo_root: Path) -> None:
    pytest_ini = (repo_root / "pytest.ini").read_text(encoding="utf-8")
    assert "testpaths =" in pytest_ini
    assert "tests" in pytest_ini
    assert "scripts" in pytest_ini
