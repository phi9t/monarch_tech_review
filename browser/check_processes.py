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
    async def array(self, matrix):
        import numpy as np
        return np.square(matrix[:, ::-1])

    @endpoint
    async def wait(self, port):
        port.send(monarch.worker_id)
        await asyncio.Event().wait()

class Relay(Actor):
    def __init__(self, cleanup):
        self.seen = []
        self.cleanup = cleanup

    async def __cleanup__(self, exc):
        self.cleanup.send((monarch.worker_id, exc is None))

    @endpoint
    async def append(self, item, other=None):
        if other is not None:
            await other.ping.call_one()
        self.seen.append(item)
        return list(self.seen)

    @endpoint
    async def transform(self, target, data):
        return await target.array.call_one(data)

    @endpoint
    async def relay(self, target, port):
        try:
            await target.wait.call_one(port)
        except monarch.WorkerLost:
            return monarch.worker_id
        raise AssertionError("Peer call survived worker death")

pool = this_host().spawn_procs({"replica":2})
left, right = [pool.slice(replica=i) for i in range(2)]
cleanup, notices = Channel.open()
relay = left.spawn("relay", Relay, cleanup)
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
import numpy as np
view = np.arange(48, dtype=np.int16).reshape(4, 12)[:, ::3]
reply = await relay.transform.call_one(target, view)
assert type(reply) is np.ndarray and reply.dtype == view.dtype
assert np.array_equal(reply, np.square(view[:, ::-1]))
# A second actor lets both handlers suspend on the same worker. Each receipt
# proves its request reached that worker before we sever the two reply paths.
other = right.spawn("direct", Target)
peer_port, peer_entered = Channel.open()
controller_port, controller_entered = Channel.open()
forwarded = relay.relay.call_one(target, peer_port)
direct = other.wait.call_one(controller_port)
assert await asyncio.wait_for(peer_entered.recv(), timeout=10) == pid
assert await asyncio.wait_for(controller_entered.recv(), timeout=10) == pid
monarch.terminate_process(right)
survivor = await asyncio.wait_for(forwarded, timeout=5)
try:
    await asyncio.wait_for(direct, timeout=5)
except monarch.WorkerLost:
    pass
else:
    raise AssertionError("Controller call survived worker death")
assert monarch.browser_wasm.health_status(pid) == 5
assert monarch.browser_wasm.health_status(survivor) == 2
assert await relay.append.call_one(4) == [1, 2, 3, 4]
await pool.stop()
# Shutdown acknowledges all cleanup sends. A local marker bounds the queue
# so missing or duplicate cleanup notifications fail without a timing guess.
cleanup.send("done")
assert await notices.recv() == (survivor, True)
assert await notices.recv() == "done"
assert monarch.browser_wasm.health_status(survivor) == 4
assert monarch.browser_wasm.health_status(pid) == 5
assert monarch.browser_wasm.health_terminating() == 2
print("Worker regression checks passed")
"""


def check(page, url):
    page.goto(url.split("#")[0] + "#33")
    ready(page)
    (controller,) = page.workers
    children = []
    page.on("worker", children.append)
    editor = page.locator("textarea").first
    editor.fill(PROBE)
    editor.press("Control+Enter")
    ready(page)
    assert not page.locator(".failed").count(), page.locator(
        ".failed .error"
    ).first.inner_text()
    expect(page.locator(".out").first).to_contain_text(
        "Worker regression checks passed"
    )
    assert len(children) == 2
    # Check actual browser teardown before switching backends. Restarting the
    # controller would otherwise mask any workers left running by pool.stop().
    for child in children:
        if child in page.workers:
            with child.expect_event("close", timeout=5000):
                pass
    assert page.workers == [controller]
    with controller.expect_event("close", timeout=5000):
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
