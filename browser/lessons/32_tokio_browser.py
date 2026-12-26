# %% [markdown]
"""
# Tokio on a browser thread

Can an actor wait for an event without freezing the tab? Run the chapter to follow an ordinary endpoint through Tokio, interrupt a frame midway through the header, then deliver an out-of-order stream to a second Web Worker.

The browser runs the upstream Hyperactor `SequencedReceiver` on Tokio 1.54.1 with `rt`, `sync` and `io-util`. Python handlers keep using asyncio. A single-thread runtime runs a finite amount of local work and gives the browser the thread back. The CPython export runs reference calculations and prints which tests require the browser.
"""

# %% Count deliveries through a normal endpoint
import asyncio
import json
import sys

import monarch
from monarch.actor import Actor, endpoint, this_host

core = getattr(monarch, "browser_wasm", None)
if sys.platform == "emscripten":
    assert core is not None


class Offset(Actor):
    @endpoint
    async def plus_one(self, value):
        await asyncio.sleep(0)
        return value + 1


procs = this_host().spawn_procs({"lane": 3})
try:
    actors = procs.spawn("offset", Offset)
    if core is not None:
        first = core.tokio_receives()
    replies = await actors.plus_one.call(41)
    print("Handler replies", list(replies.values()))
    assert list(replies.values()) == [42, 42, 42]
    if core is not None:
        received = core.tokio_receives() - first
        print("Tokio receiver deliveries", received)
        assert received == 3
    else:
        print("Open the browser edition for the Wasm counters.")
finally:
    await procs.stop()

# %% [markdown]
"""
## Why a sequence gap cannot freeze Python

Each mailbox has a long-lived Rust task awaiting `rx.recv()`. We submit a numbered handler ticket followed by a direct control message. Hyperactor buffers a future sequence but allows the direct message through. The task replies over a Tokio oneshot with whatever was released in that turn. The browser can return an empty batch immediately and submit the missing ticket later.

Try the sequence 2, 2, 1. Count the submissions, control replies and handler tickets separately. The duplicate uses a different ID. Check which one survives.
"""

# %% Let a direct message overtake a blocked ticket
arrivals = [[2, 21], [2, 22], [1, 10]]
if core is not None:
    handle = core.mail_open()
    turns, delivered = core.tokio_drains(), core.tokio_receives()
    released = []
    try:
        for seq, ticket in arrivals:
            count = core.mail_admit(handle, seq, ticket)
            for _ in range(count):
                msg = core.mail_claim(handle)
                assert msg > 0 and core.mail_complete(handle, msg) == 1
                released.append(msg)
            print(
                "Input", seq, "buffered", core.mail_buffered(handle), "ready", released
            )
        counts = core.tokio_drains() - turns, core.tokio_receives() - delivered
        print("Control replies and handler tickets", counts)
        assert counts == (3, 2) and released == [10, 21]
    finally:
        assert core.mail_close(handle) == 1
else:
    print("Prediction for the browser", [10, 21])

# %% [markdown]
"""
## Wait for the browser without blocking it

A Wasm call cannot synchronously wait for a JavaScript callback on the same thread. The callback would never get its turn. The adapter starts a Tokio task, waits for its local startup acknowledgement, then returns a Promise to Python. JavaScript schedules a timer using the browser clock. The timer callback signals a Rust oneshot and drives Tokio until the task returns its value.

The wait below spans multiple turns of the browser event loop. It uses `setTimeout` and a monotonic deadline. A busy or background tab can delay the callback. This is a host timer, separate from `tokio::time::sleep`.
"""

# %% Park two Rust tasks and wake them from JavaScript
if core is not None:
    baseline = core.tokio_waiting()
    slow = core.tokio_delay(35, 81)
    fast = core.tokio_delay(5, 19)
    assert core.tokio_waiting() == baseline + 2
    print("Waiting in Tokio", core.tokio_waiting() - baseline)
    answers = [await fast, await slow]
    print("Values from resumed tasks", answers)
    assert answers == [19, 81] and core.tokio_waiting() == baseline
    abandoned = core.tokio_arm()
    assert core.tokio_signal(abandoned, -1) == -1
    assert core.tokio_signal(abandoned, 100) == -1
    assert core.tokio_waiting() == baseline
else:
    print(
        "An asyncio-only reference",
        await asyncio.gather(asyncio.sleep(0.005, 19), asyncio.sleep(0.035, 81)),
    )

# %% [markdown]
"""
## Make the stream too small for its own header

The next test uses the native `FrameWrite::send` and `FrameReader::next` state machines with a bounded `tokio::io::duplex` stream. The sender writes an eight-byte header and a deterministic payload. The receiver verifies the tag, each payload byte and the final EOF. After each pending poll, the adapter drops the future and recreates it on the same writer or reader. Only the state preserved by the underlying objects survives.

The schedule alternates one writer poll and one reader poll. The predicted number of turns is the ceiling of total bytes divided by pipe capacity. These counts describe this schedule. They are not network latency measurements.
"""

# %% Compare Rust progress with a byte-count oracle
length = 17
turns = {}
for capacity in [1, 3, 7, 8, 16, 25, 64]:
    expected = (length + 8 + capacity - 1) // capacity
    actual = (
        core.duplex_transfer(capacity, length, 1, 0) if core is not None else expected
    )
    assert actual == expected
    turns[str(capacity) + " B"] = actual
print("Rust turns" if core is not None else "Predicted turns", turns)
viz(turns)

# %% Distinguish truncation from an oversized frame
if core is not None:
    cases = {"short header": (3, 1), "short body": (12, 1), "too large": (3, 2)}
    failures = {
        case: core.duplex_transfer(capacity, 17, 1, mode)
        for case, (capacity, mode) in cases.items()
    }
    print("Rust error codes", failures)
    assert list(failures.values()) == [-2, -2, -3]
else:
    print("Browser error codes · -2 unexpected EOF · -3 invalid data")

# %% [markdown]
"""
## Give two workers the same module

A compiled `WebAssembly.Module` can be sent to several workers. Each creates a distinct instance with its own linear memory, Tokio executor and mailbox. Here the controller sends arrays of integer pairs over `MessageChannel`. The remote task runs the same Rust receiver. Python stays in the controller worker.

The left mailbox sees sequence 2 then 1. The right mailbox sees only 2. A release by the left must never unblock the right. The helper closes each mailbox and terminates its worker before returning.
"""


# %% Send two independent streams to actual peer workers
async def replay_on_peer(pairs):
    return json.loads(await core.tokio_peer(json.dumps(pairs)))


if core is not None:
    local = core.mail_admissions()
    left, right = await asyncio.gather(
        replay_on_peer([[2, 21], [1, 10]]), replay_on_peer([[2, 99]])
    )
    print("Left peer", left)
    print("Right peer", right)
    assert left == {"released": [10, 21], "buffered": 0, "admitted": 2, "received": 2}
    assert right == {"released": [], "buffered": 1, "admitted": 1, "received": 0}
    assert core.mail_admissions() == local
    print("Independent worker state verified")
else:
    print("The peer test requires Web Workers. Expected releases are [10,21] and [].")

# %% [markdown]
"""
## What remains native?

The integer experiment creates short-lived peers. Chapter 33 uses persistent process workers for ordinary Python actors, with one copy of this same Rust runtime per interpreter. The browser supports message ports and an in-memory Tokio stream. A real cluster also needs listeners, process launch, a compatible Python extension and tensor execution. Removing accelerator dependencies alone leaves all four problems.

Read the [portability audit](https://github.com/phi9t/monarch_tech_review/blob/main/browser/wasm/PORTABILITY.md) for the compile probes and [Tokio's Wasm notes](https://docs.rs/tokio/1.54.1/tokio/#wasm-support) for feature restrictions.
"""
