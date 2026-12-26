# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "playwright==1.66.1",
#   "pytest==9.2.0",
#   "ruff==0.17.8",
# ]
# ///
"""Verify the checked-in notebook without writing to docs or installing Torch."""

import argparse
import ast
import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import build
import check_browser
import check_processes
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def run(*command: str) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


@contextmanager
def site(directory: Path = ROOT / "docs") -> Iterator[str]:
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


def local_export(page: Page, url: str) -> list[str]:
    """Run the fallback backend and download the real, local notebook."""
    page.goto(url + "?backend=local#35")
    check_browser.ready(page)
    expect(page.locator("#backend")).to_have_value("local")
    page.locator("#all").click()
    check_browser.ready(page)
    assert not page.locator(".failed").count(), page.locator(
        ".failed"
    ).first.inner_text()
    expect(page.locator(".out").nth(3)).to_contain_text(
        "Partial sums match dense NumPy"
    )
    with page.expect_download() as event:
        page.locator("#save").click()
    notebook = json.loads(event.value.path().read_text())
    return [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]


async def replay(sources: list[str]) -> None:
    # Only the verified loopback site can supply these cells. Keep the general
    # URL checker separate so it never executes remote Python on the host.
    scope = {"__name__": "__main__"}
    for i, source in enumerate(sources):
        cell = compile(source, f"<export {i}>", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(cell, scope)
        if result is not None:
            await result
    assert scope["actual"].shape == (7, 2)
    print("PASS Local backend and exported NumPy notebook")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install-browser",
        action="store_true",
        help="Install the pinned Chromium headless shell",
    )
    parser.add_argument(
        "--chapters",
        nargs="+",
        choices=check_browser.CHAPTERS,
        default=check_browser.CHAPTERS,
    )
    parser.add_argument(
        "--vaso-out",
        type=Path,
        help="Stage all four local Wasm64 archives and test chapter 36 with them",
    )
    args = parser.parse_args()
    if args.vaso_out and "36" not in args.chapters:
        parser.error("--vaso-out requires chapter 36")
    build.build(check=True)
    for options in [("check",), ("format", "--check")]:
        run(sys.executable, "-m", "ruff", *options, "browser", "src/monarch_numpy")
    run(sys.executable, "-m", "pytest", "-q", "browser")
    run(os.environ.get("NODE", "node"), "browser/wasm/check.mjs")
    if args.install_browser:
        run(sys.executable, "-m", "playwright", "install", "--only-shell", "chromium")
    with TemporaryDirectory() as tmp:
        directory = ROOT / "docs"
        if args.vaso_out:
            directory = Path(tmp)
            build.build(destination=directory, vaso_out=args.vaso_out)
        exercise(directory, args.chapters, "local" if args.vaso_out else "published")


def exercise(directory: Path, chapters: list[str], source: str) -> None:
    with (
        site(directory) as url,
        sync_playwright() as play,
        play.chromium.launch() as browser,
    ):
        with browser.new_page() as page:
            check_processes.check(page, url)
        with browser.new_page() as page:
            export = local_export(page, url)
        with browser.new_page(viewport={"width": 1400, "height": 920}) as page:
            check_browser.check(page, url, chapters, source)
    asyncio.run(replay(export))


if __name__ == "__main__":
    main()
