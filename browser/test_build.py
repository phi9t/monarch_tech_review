"""Regressions for the release gate. Never rewrite the committed site."""

import gzip
from base64 import b64decode, b64encode
from pathlib import Path

import build
import pytest


def test_detects_stale_artifacts_without_repair(tmp_path: Path):
    build.build(destination=tmp_path)
    build.build(check=True, destination=tmp_path)
    page = tmp_path / "index.html"
    source = page.read_text()
    template = (build.HERE / "index.html").read_text()
    before, after = template.split("{{course}}")
    payload = source.split(before.splitlines()[-1], 1)[1].split(
        after.splitlines()[0], 1
    )[0]
    # Identical JSON with a different compression level remains the same course.
    repacked = b64encode(
        gzip.compress(gzip.decompress(b64decode(payload)), compresslevel=1)
    ).decode()
    page.write_text(source.replace(payload, repacked))
    build.build(check=True, destination=tmp_path)
    stale = b64encode(gzip.compress(b"{}")).decode()
    page.write_text(source.replace(payload, stale))
    (tmp_path / "monarch.py").write_text("stale")
    redirect = next(tmp_path.glob("01_*.html"))
    redirect.unlink()
    with pytest.raises(ValueError, match="monarch.py.*index.html.*01_"):
        build.build(check=True, destination=tmp_path)
    assert stale in page.read_text() and not redirect.exists()
    page.write_text(source + "<!-- stale frontend -->")
    with pytest.raises(ValueError, match="frontend"):
        build.build(check=True, destination=tmp_path)
