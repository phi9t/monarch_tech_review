"""Exercise the real notebook through its public controls with headless Chromium."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = [
    p.stem.split("_")[0] for p in sorted((ROOT / "browser/lessons").glob("[0-9]*.py"))
]


def ready(page: Page, timeout: int = 60000):
    page.wait_for_selector("#status.ready, #status.error", timeout=timeout)
    assert page.locator("#status.ready").count(), page.locator("#notice").text_content()


def check(page: Page, url: str, chapters: list[str], source: str = "published"):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    ready(page)
    workers = page.locator("#backend").input_value() == "workers"
    expect(page.locator(".out").first).to_contain_text("Seat 3", timeout=60000)
    if workers:
        for label in [
            "Port IDs",
            "Hyperactor frames",
            "Process health",
            "Channel protocol",
        ]:
            expect(page.locator(".wasm-stats").first).to_contain_text(label)
    expect(page.locator(".wasm-stats").first).to_contain_text("Mailboxes")
    expect(page.locator(".wasm-stats").first).to_contain_text("4 Tokio deliveries")
    expect(page.locator(".wasm-stats").first).to_contain_text("Mesh geometry")
    page.locator("#step").press("Home")
    expect(page.locator("#ticks")).to_have_text("1 / 16")
    page.locator("#step").press("End")
    total = 0
    for chapter in chapters:
        if chapter != "01":
            page.locator(f'nav a[href="#{chapter}"]').click()
            expect(page.locator("#chapter")).to_have_text(f"Chapter {chapter}")
        page.locator("#all").click()
        ready(page, timeout=600000 if chapter == "36" else 60000)
        assert not page.locator(".failed").count(), page.locator(
            ".failed .error"
        ).first.inner_text()
        if chapter == "08":
            expect(page.locator(".out").last).to_contain_text("96.99")
        if chapter == "29":
            expect(page.locator(".out").last).to_contain_text("Ready for policy 811")
        if chapter == "15":
            expect(
                page.locator(".wasm-stats").filter(has_text="Cast tree").first
            ).to_be_visible()
        if chapter == "26":
            expect(
                page.locator(".wasm-stats").filter(has_text="Channel protocol").first
            ).to_be_visible()
        if chapter == "36":
            if workers:
                for i, framework in [(6, "torch"), (7, "jax")]:
                    output = page.locator(".out").nth(i)
                    for marker in [
                        framework,
                        source,
                        "24 updates",
                        "Max full-batch error",
                        "Hyperactor frames",
                        "Tokio deliveries",
                    ]:
                        expect(output).to_contain_text(marker)
                    print(output.locator("pre").first.inner_text(), flush=True)
                expect(page.locator(".out").last).to_contain_text(
                    "PyTorch and JAX agree across 24 updates"
                )
            else:
                expect(page.locator(".out").first).to_contain_text("Select Workers")
        if chapter == "35":
            expect(page.locator(".out").nth(1)).to_contain_text("NumPy 2.4.6")
            expect(page.locator(".out").nth(1)).to_contain_text("Rows per rank [4, 3]")
            expect(page.locator(".out").nth(3)).to_contain_text(
                "Partial sums match dense NumPy"
            )
            if workers:
                expect(page.locator(".out").nth(3)).to_contain_text(
                    "4 Tokio deliveries"
                )
                expect(
                    page.locator(".wasm-stats")
                    .filter(has_text="Hyperactor frames")
                    .first
                ).to_be_visible()
        if chapter == "33":
            expected = "['left', 'empty']" if workers else "['left', 'left']"
            expect(page.locator(".out").nth(1)).to_contain_text(expected)
            expect(page.locator(".out").nth(2)).to_contain_text(
                "controller receipt ('received', 'right')"
            )
            expect(page.locator(".out").nth(3)).to_contain_text("33423360")
        if chapter == "34" and workers:
            expect(page.locator(".out").nth(2)).to_contain_text(
                "Pending request rejected"
            )
            expect(page.locator(".out").nth(2)).to_contain_text(
                "Sibling still serving 27"
            )
            expect(page.locator(".out").nth(3)).to_contain_text(
                "Stale address rejected"
            )
            expect(page.locator(".out").last).to_contain_text("All processes terminal")
        if chapter == "32":
            expect(page.locator(".out").first).to_contain_text(
                "Tokio receiver deliveries 3"
            )
            expect(page.locator(".out").nth(2)).to_contain_text(
                "Values from resumed tasks [19, 81]"
            )
            expect(page.locator(".out").nth(3)).to_contain_text("Rust turns")
            expect(page.locator(".out").last).to_contain_text(
                "Independent worker state verified"
            )
        if chapter == "31":
            expect(page.locator(".out").first).to_contain_text("Rust / Wasm ABI 1")
            expect(page.locator(".out").nth(4)).to_contain_text(
                "Rust accepted 12 and completed 12"
            )
        if chapter == "30":
            expect(page.locator(".out").nth(1)).to_contain_text(
                "python/monarch/_src/actor/endpoint.py"
            )
            expect(page.locator(".out").nth(2)).to_contain_text(
                "Distinct process IDs 3" if workers else "Distinct process IDs 1"
            )
        stamps = page.locator(".stamp").all_text_contents()
        assert len(stamps) >= 4 and all(s.startswith("[") for s in stamps), stamps
        total += len(stamps)
        page.locator("#read").click()
        assert page.locator("#reading pre").count() > 0
        if chapter >= "09":
            assert page.locator('#reading a[href*="#L"]').count() >= 2
            expect(page.locator("#read")).to_have_text("Source tour")
        page.locator("#reference .close").click()
        print(f"PASS {chapter} · {len(stamps)} cells", flush=True)

    page.keyboard.press("Control+k")
    expect(page.locator("#search")).to_be_visible()
    page.locator("#query").fill("monarch.actor.Endpoint.stream")
    expect(page.locator(".hit").first).to_contain_text("monarch.actor.Endpoint.stream")
    page.locator("#query").fill("mesh_orphan_timeout")
    page.locator("#kind").select_option("Setting")
    expect(page.locator(".hit > a").first).to_have_text("mesh_orphan_timeout ↗")
    page.locator("#query").fill("")
    page.locator("#kind").select_option("Port")
    expect(page.locator(".hit")).to_have_count(21)
    page.keyboard.press("Escape")
    with page.expect_download() as download:
        page.locator("#save").click()
    nb = json.loads(download.value.path().read_text())
    assert nb["nbformat"] == 4 and "import asyncio" in nb["cells"][1]["source"]
    page.locator('nav a[href="#01"]').click()
    expect(page.locator("#chapter")).to_have_text("Chapter 01")
    ready(page)
    editor = page.locator("textarea").first
    source = editor.input_value()
    editor.fill(source.replace("width = 4", "width = 5"))
    editor.press("Control+Enter")
    expect(page.locator(".out").first).to_contain_text("Seat 4", timeout=60000)
    editor.fill(source.replace("width = 4", "width = 2"))
    editor.press("Control+Enter")
    expect(page.locator("#ticks")).to_have_text("8 / 8", timeout=60000)
    expect(page.locator(".out").first).not_to_contain_text("Seat 2")
    page.reload()
    ready(page)
    assert "width = 2" in editor.input_value()
    expect(page.locator(".stamp").first).to_be_empty()
    page.locator("#add").click()
    scratch = page.locator("textarea").last
    scratch.fill("raise ValueError('visible exception')")
    scratch.press("Shift+Enter")
    expect(page.locator(".failed .error")).to_contain_text(
        "ValueError: visible exception"
    )
    scratch.fill("sum(x**2 for x in range(10))")
    scratch.press("Control+Enter")
    expect(page.locator(".out").last).to_have_text("285")
    scratch.fill("while True: pass")
    scratch.press("Control+Enter")
    expect(page.locator("#all")).to_contain_text("Stop")
    page.locator("#all").click()
    ready(page)
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#reset").click()
    expect(page.locator("textarea")).to_have_count(5)
    ready(page)
    page.set_viewport_size({"width": 375, "height": 812})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#toggle").click()
    expect(page.locator("#inspector")).to_be_visible()
    page.locator("#toggle").click()
    page.locator("#menu").click()
    expect(page.locator("nav")).to_be_visible()
    page.locator("#find").click()
    page.locator("#query").fill("grpo")
    page.locator("#kind").select_option("Lesson")
    page.locator('.hit a[href="#25"]').click()
    expect(page.locator("#chapter")).to_have_text("Chapter 25")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.goto(url + "#api/monarch.actor.Endpoint.stream")
    expect(page.locator("#query")).to_have_value("monarch.actor.Endpoint.stream")
    expect(page.locator("#search")).to_be_visible()
    assert page.evaluate(
        "document.querySelector('#search').scrollWidth <= document.querySelector('#search').clientWidth"
    )
    assert not errors, errors
    print(
        f"PASS {total} cells, native reader, trace, edits, export, restart and mobile layout"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default=(ROOT / "docs/index.html").as_uri())
    parser.add_argument("--chapters", nargs="+", choices=CHAPTERS, default=CHAPTERS)
    args = parser.parse_args()
    with sync_playwright() as play:
        browser = play.chromium.launch()
        try:
            check(
                browser.new_page(viewport={"width": 1400, "height": 920}),
                args.url,
                args.chapters,
            )
        finally:
            browser.close()
