"""Canonical tutorial notebook manifest."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
TUTORIAL_NOTEBOOKS: tuple[str, ...] = tuple(
    path.name for path in sorted(NOTEBOOKS_DIR.glob("*.py")) if path.name != "train.py"
)


def iter_tutorial_notebooks() -> tuple[Path, ...]:
    """Return tutorial notebooks in presentation order."""
    return tuple(NOTEBOOKS_DIR / name for name in TUTORIAL_NOTEBOOKS)


def tutorial_notebook_names() -> tuple[str, ...]:
    """Return tutorial notebook file names in presentation order."""
    return TUTORIAL_NOTEBOOKS


def main() -> None:
    for notebook in iter_tutorial_notebooks():
        print(notebook)


if __name__ == "__main__":
    main()
