"""Exercise the real notebook through its public controls with headless Chromium."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ["01", "02", "03", "04", "05", "06", "07", "07b", "08"]


def ready(page: Page):
    page.wait_for_selector("#status.ready, #status.error", timeout=60000)
    assert page.locator("#status.ready").count(), page.locator("#notice").text_content()


def check(page: Page, url: str):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    ready(page)
    expect(page.locator(".out").first).to_contain_text("Seat 3")
    page.locator("#step").press("Home")
    expect(page.locator("#ticks")).to_have_text("1 / 16")
    page.locator("#step").press("End")
    total = 0
    for chapter in CHAPTERS:
        if chapter != "01":
            page.locator(f'nav a[href="#{chapter}"]').click()
            expect(page.locator("#chapter")).to_have_text(f"Chapter {chapter}")
        page.locator("#all").click()
        ready(page)
        assert not page.locator(".failed").count(), page.locator(".failed").inner_text()
        stamps = page.locator(".stamp").all_text_contents()
        assert len(stamps) >= 4 and all(s.startswith("[") for s in stamps), stamps
        total += len(stamps)
        page.locator("#read").click()
        assert page.locator("#reading pre").count() > 0
        page.locator("#reference .close").click()
        print(f"PASS {chapter} · {len(stamps)} cells", flush=True)

    expect(page.locator(".out").last).to_contain_text("96.99")
    with page.expect_download() as download:
        page.locator("#save").click()
    nb = json.loads(download.value.path().read_text())
    assert nb["nbformat"] == 4 and "import asyncio" in nb["cells"][1]["source"]
    page.locator('nav a[href="#01"]').click()
    expect(page.locator("#chapter")).to_have_text("Chapter 01")
    ready(page)
    editor = page.locator("textarea").first
    editor.fill(editor.input_value().replace("width = 4", "width = 2"))
    editor.press("Control+Enter")
    expect(page.locator("#ticks")).to_have_text("8 / 8")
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
    assert not errors, errors
    print(
        f"PASS {total} cells, native reader, trace, edits, export, restart and mobile layout"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default=(ROOT / "docs/index.html").as_uri())
    args = parser.parse_args()
    with sync_playwright() as play:
        browser = play.chromium.launch()
        try:
            check(browser.new_page(viewport={"width": 1400, "height": 920}), args.url)
        finally:
            browser.close()
