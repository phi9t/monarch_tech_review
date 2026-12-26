"""Check Vaso runtime pins and staging without fetching packages."""

import hashlib
import os
from pathlib import Path

import pytest
import vaso


def test_published_lock(tmp_path: Path):
    pins = vaso.manifest()
    assert pins["source"] == "published"
    entries = pins["common"] + pins["torch"] + pins["jax"]
    assert all(item["url"].startswith("https://") for item in entries)
    lock = tmp_path / "pixi.lock"
    if external := os.environ.get("VASO_LOCK"):
        lock.write_bytes(Path(external).read_bytes())
    else:
        lock.write_text(
            "packages:\n"
            + "".join(
                f"- conda: {item['url']}\n  sha256: {item['sha256']}\n"
                for item in entries
            )
        )
    vaso.verify_lock(lock)
    lock.write_text(lock.read_text().replace(entries[-1]["sha256"], "0" * 64))
    with pytest.raises(ValueError, match="opt_einsum"):
        vaso.verify_lock(lock)


@pytest.fixture
def archives(tmp_path: Path):
    root = tmp_path / "out"
    for package in ("pytorch", "libtorch", "jax", "jaxlib"):
        family = "jax" if package.startswith("jax") else "pytorch"
        platform = "noarch" if package == "jax" else "emscripten-wasm64"
        folder = root / family / platform
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{package}-1-local.tar.bz2").write_bytes(package.encode())
    return root


def test_stage_local_archives(archives: Path, tmp_path: Path):
    site = tmp_path / "site"
    published = vaso.manifest()
    local = vaso.manifest(archives, site)
    assert local["source"] == "local"
    assert local == vaso.manifest(archives)
    assert local["common"] == published["common"]
    for family in ("torch", "jax"):
        assert local[family][2:] == published[family][2:]
        for item in local[family][:2]:
            path = site / item["url"]
            assert path.parent == site / "vaso"
            data = path.read_bytes()
            assert data == path.name.split("-")[0].encode()
            assert item["sha256"] == hashlib.sha256(data).hexdigest()
    assert vaso.manifest() == published


@pytest.mark.parametrize("duplicate", [False, True])
def test_reject_missing_or_duplicate_before_staging(
    archives: Path, tmp_path: Path, duplicate: bool
):
    directory = archives / "jax" / "emscripten-wasm64"
    if duplicate:
        (directory / "jaxlib-2-local.tar.bz2").touch()
    else:
        (directory / "jaxlib-1-local.tar.bz2").unlink()
    with pytest.raises(ValueError, match="jaxlib"):
        vaso.manifest(archives, tmp_path / "site")
    assert not (tmp_path / "site").exists()
