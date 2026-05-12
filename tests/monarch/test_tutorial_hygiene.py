"""Static checks that presentation code tracks the public Monarch API."""

from pathlib import Path


def test_notebooks_avoid_monarch_src_imports():
    root = Path(__file__).resolve().parents[2]
    nb_dir = root / "notebooks"
    for path in sorted(nb_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "monarch._src" not in text, f"{path.relative_to(root)} should use public monarch.* imports"


def test_notebooks_avoid_deprecated_is_rdma_available():
    root = Path(__file__).resolve().parents[2]
    nb_dir = root / "notebooks"
    for path in sorted(nb_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "is_rdma_available" not in text, (
            f"{path.relative_to(root)}: prefer is_ibverbs_available() / get_rdma_backend()"
        )


def test_scripts_avoid_monarch_src_where_fixable():
    root = Path(__file__).resolve().parents[2]
    scripts_dir = root / "scripts"
    for path in sorted(scripts_dir.rglob("*.py")):
        if "third_party" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        assert "monarch._src" not in text, f"{path.relative_to(root)} should use public monarch.* imports"
