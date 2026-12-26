"""Exercise inter-worker ordering and failure paths in a real notebook kernel."""

import argparse
from pathlib import Path

from check_browser import ready
from playwright.sync_api import expect, sync_playwright

PROBE = """
import asyncio
import monarch
from monarch.actor import Actor, Channel, endpoint, this_host

class Target(Actor):
    @endpoint
    async def ping(self):
        return monarch.worker_id

    @endpoint
    async def wait(self, port):
        port.send(monarch.worker_id)
        await asyncio.Event().wait()

class Relay(Actor):
    def __init__(self):
        self.seen = []

    @endpoint
    async def append(self, item, other=None):
        if other is not None:
            await other.ping.call_one()
        self.seen.append(item)
        return list(self.seen)

    @endpoint
    async def relay(self, target, port):
        try:
            await target.wait.call_one(port)
        except monarch.WorkerLost:
            return "peer lost"
        return "unexpected success"

pool = this_host().spawn_procs({"replica":2})
left, right = [pool.slice(replica=i) for i in range(2)]
relay = left.spawn("relay", Relay)
await relay.initialized
# The first message carries a new handle. The second message must queue behind it.
target = right.spawn("new", Target)
first = relay.append.call_one(1, target)
second = relay.append.call_one(2)
assert await second == [1, 2] and await first == [1]
pid = await target.ping.call_one()
assert monarch.browser_wasm.health_status(pid) == 2
await target.stop()
try:
    await target.ping.call_one()
except RuntimeError as exc:
    assert "stopped" in str(exc)
else:
    raise AssertionError("Stopped actor accepted new work")
target = right.spawn("new", Target)
try:
    await relay.append.call_one(bytes(8*1024*1024))
except ValueError as exc:
    assert "8 MiB" in str(exc)
else:
    raise AssertionError("Oversized packet accepted")
assert await relay.append.call_one(3, target) == [1, 2, 3]
# There is one pending request on a peer channel and one on the controller channel.
port, inbox = Channel.open()
forwarded = relay.relay.call_one(target, port)
assert await asyncio.wait_for(inbox.recv(), timeout=10) == pid
queued = target.ping.call_one()
monarch.terminate_process(right)
assert await asyncio.wait_for(forwarded, timeout=5) == "peer lost"
try:
    await asyncio.wait_for(queued, timeout=5)
except monarch.WorkerLost:
    pass
else:
    raise AssertionError("Controller call survived worker death")
assert monarch.browser_wasm.health_status(pid) == 5
assert await relay.append.call_one(4) == [1, 2, 3, 4]
await pool.stop()
assert monarch.browser_wasm.health_terminating() == 2
print("Worker regression checks passed")
"""


def check(page, url):
    launched = []
    page.on("worker", lambda worker: launched.append(worker))
    page.goto(url.split("#")[0] + "#33")
    ready(page)
    editor = page.locator("textarea").first
    editor.fill(PROBE)
    editor.press("Control+Enter")
    ready(page)
    assert not page.locator(".failed").count(), page.locator(
        ".failed"
    ).first.inner_text()
    expect(page.locator(".out").first).to_contain_text(
        "Worker regression checks passed"
    )
    assert len(launched) >= 3
    page.locator("#backend").select_option("local")
    ready(page)
    assert editor.input_value().strip() == PROBE.strip()
    editor.fill("import monarch\nprint(monarch.backend)")
    editor.press("Control+Enter")
    expect(page.locator(".out").first).to_have_text("local")
    print(
        "PASS worker startup, send ordering, peer death, limits, cleanup and backend switch"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "url",
        nargs="?",
        default=(Path(__file__).resolve().parents[1] / "docs/index.html").as_uri(),
    )
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            check(browser.new_page(), args.url)
        finally:
            browser.close()
