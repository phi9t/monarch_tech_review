# %% [markdown]
"""
# Hyperactor in WebAssembly

Make the Rust receiver hold message 3 until message 2 arrives. Replay a duplicate. Then invoke an ordinary Python actor and check that the compiled admission counter changes.

This worker loads two WebAssembly modules. Pyodide runs CPython. A separate [Rust module](https://github.com/phi9t/monarch_tech_review/blob/main/docs/monarch.wasm) runs selected algorithms extracted from Monarch 0.8.1. Local mode uses a scalar interface for mailbox tickets. Workers mode also transfers serialized Python payloads through Wasm frame buffers. Open **Source tour** for the upstream code and expand **Rust / Wasm** under a cell to see the actual calls. The exported Jupyter version and a native Linux run use the Python reference branch of the low-level exercises.
"""

# %% Identify the actual backend
import sys

import monarch

core = getattr(monarch, "browser_wasm", None)
if sys.platform == "emscripten":
    assert core is not None and core.monarch_abi() == 1
if core is not None:
    print("Rust / Wasm ABI", core.monarch_abi())
    print("Prior admissions", core.mail_admissions())
else:
    print("Outside the browser · Python reference for low-level tests")

# %% [markdown]
"""
## Inspect the reorder buffer

The receiver expects sequence 1. An early message goes into a ring or a spillover map. An arrival at the expected sequence releases a contiguous prefix. A stale sequence or a second copy of a buffered message must leave the original message intact.

There are two numbers in each input. The **sequence** controls release order. The **message ID** tells Python which pending task to resume. A conflicting duplicate uses a different ID so that we can detect an accidental overwrite.
"""

# %% Predict releases without Rust
arrivals = [(3, 30), (1, 10), (3, 31), (2, 20), (1, 11), (4, 40)]


def oracle(trace):
    pending = {}
    expect = 1
    rows = []
    for seq, ticket in trace:
        if seq >= expect:
            pending.setdefault(seq, ticket)
        released = []
        while expect in pending:
            released.append(pending.pop(expect))
            expect += 1
        rows.append((seq, expect, len(pending), released))
    return rows


expected = oracle(arrivals)
print("Arrived · next expected · buffered · ready")
for row in expected:
    print(row)


# %% Feed the same stream to the WebAssembly receiver
def rust_trace(trace):
    box = core.mail_open()
    rows = []
    try:
        for seq, ticket in trace:
            assert 0 < seq < 2**31 and 0 < ticket < 2**31
            n = core.mail_admit(box, seq, ticket)
            released = []
            while (msg := core.mail_claim(box)) > 0:
                assert core.mail_claim(box) == 0
                released.append(msg)
                assert core.mail_complete(box, msg) == 1
            assert n == len(released)
            rows.append(
                (seq, core.mail_expected(box), core.mail_buffered(box), released)
            )
    finally:
        core.mail_close(box)
    return rows


observed = rust_trace(arrivals) if core is not None else expected
print("Released message IDs", [r[3] for r in observed])
assert observed == expected

# %% [markdown]
"""
## Move beyond the ring

The upstream buffer keeps a small window for nearby messages. Push sequence 65 first. Send a different ID for each duplicate. As the window moves, entries have to migrate from the sparse spillover map without being lost or emitted twice.
"""

# %% Force a spill, then fill the hole
burst = [(i, i) for i in range(65, 1, -1)]
burst += [(i, i + 1000) for i in (65, 4, 2)] + [(1, 1)]
result = rust_trace(burst) if core is not None else oracle(burst)
assert result == oracle(burst)
print("Peak buffered", max(row[2] for row in result))
print("Final release", len(result[-1][3]), "original IDs")
assert result[-1][3] == list(range(1, 66))

# %% [markdown]
"""
## Verify the normal endpoint path

The browser bridge assigns one ordered handler session per local mailbox. Every ordinary endpoint submission reserves a sequence, enters the Rust receiver and waits for its work ticket. The handler can yield, but its mailbox cannot have two active tickets. Other ranks can make progress. The pending futures, deep copies, callbacks and exception propagation remain in Python.

The counters below are maintained by the compiled module. They are independent of the inspector's event log. Change the number of workers and check that the difference follows the number of recipients.
"""

# %% Send real actor calls and read back Rust counters
import asyncio

from monarch.actor import Actor, endpoint, this_host


class Ledger(Actor):
    def __init__(self):
        self.items = []

    @endpoint
    async def note(self, i):
        await asyncio.sleep(0)
        self.items.append(i)
        return self.items.copy()


workers = 3
calls = 4
hosts = this_host().spawn_procs({"worker": workers})
ledgers = hosts.spawn("wasm-ledger", Ledger)
if core is not None:
    before = core.mail_admissions(), core.mail_completions()
pending = [ledgers.note.call(i) for i in range(calls)]
last = await pending[-1]
for i, reply in enumerate(pending):
    assert all(row == list(range(i + 1)) for row in (await reply).values())
print("Final state", list(last.values()))
if core is not None:
    accepted = core.mail_admissions() - before[0]
    finished = core.mail_completions() - before[1]
    print(f"Rust accepted {accepted} and completed {finished}")
    assert accepted == finished == calls * workers
await hosts.stop()

# %% [markdown]
"""
## Change the view without moving the actors

The browser uses the pinned `ndslice` implementation for rank and coordinate operations. Compare dense logical indices with physical ranks in a strided view. A view can be activated in WebAssembly and read through scalar calls. Read the complete result before switching to another view because the scratch space belongs to the worker.
"""

# %% Compare a strided Rust slice against a direct index calculation
sizes = (2, 3)
strides = (8, 2)
offset = 1
physical = [
    offset + i * strides[0] + j * strides[1] for i in range(2) for j in range(3)
]
if core is not None:
    core.mesh_reset(offset)
    for n, stride in zip(sizes, strides, strict=True):
        core.mesh_axis(n, stride, 0)
    count = core.mesh_build()
    from_rust = [core.mesh_get(i) for i in range(count)]
    assert from_rust == physical
    assert [core.mesh_index(r) for r in physical] == list(range(count))
print("Logical index → physical rank", list(enumerate(physical)))

# %% [markdown]
"""
## Where the boundary sits

The bridge compiles specific pieces of Hyperactor. It uses local numeric addresses, one handler session per actor, Python-owned tasks and ordinary object copies. The wire and cast experiments in chapters 26 and 15 call Rust explicitly. Local actor traffic never needs a socket. Chapter 33 tests isolation across dedicated workers. Native transport retries, PyO3 integration, CUDA and RDMA execution require a compatible host.

The [rebuild instructions](https://github.com/phi9t/monarch_tech_review/tree/main/browser/wasm) describe the exact source ranges, adapters and checks.
"""
