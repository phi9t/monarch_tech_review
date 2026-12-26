# %% [markdown]
"""
# How Monarch runs in this tab

The browser runs CPython through Pyodide and loads a second WebAssembly module compiled from Monarch Rust source. The Python layer defines actors and executes your handlers. Rust computes mesh coordinates and controls mailbox order. Both modules live in the same worker. Open **Source tour** to see the code that produced this page.

A fresh chapter creates one Web Worker. The [worker](https://github.com/phi9t/monarch_tech_review/blob/main/browser/worker.js) loads Pyodide, installs Python files into its in-memory filesystem, then runs a [kernel](https://github.com/phi9t/monarch_tech_review/blob/main/browser/kernel.py). Each cell runs with top-level await in the chapter's shared namespace. Stopping the worker also stops an infinite loop.
"""

# %% Ask the running interpreter
import os
import sys

import monarch
from monarch.actor import Actor, current_rank, endpoint, this_host

port = hasattr(monarch, "set_trace")
print("Python", sys.version.split()[0], "on", sys.platform)
print("Module", getattr(monarch, "__file__", "in-memory module"))
wasm = getattr(monarch, "browser_wasm", None)
print(
    "Transport",
    "Rust/Wasm + asyncio"
    if wasm is not None
    else "Python fallback"
    if port
    else "native",
)
print("Controller PID", os.getpid())

# %% [markdown]
"""
## What came from upstream?

At build time [port.py](https://github.com/phi9t/monarch_tech_review/blob/main/browser/port.py) checks the git revision and uses Python's syntax tree to locate definitions in four upstream modules. It copies the original source for `Actor`, `ActorMesh`, `endpoint`, mesh operations, validation and other definitions. The builder skips the native decorator on `ValueMesh` and supplies the backing operations in [runtime.py](https://github.com/phi9t/monarch_tech_review/blob/main/browser/runtime.py).

The [generated module](https://github.com/phi9t/monarch_tech_review/blob/main/docs/monarch.py) includes the upstream license. The [page builder](https://github.com/phi9t/monarch_tech_review/blob/main/browser/build.py) compresses it with the Rust binary, lessons and index. The worker instantiates that binary and exposes its functions to Pyodide. Chapter 31 tests the Rust calls directly. Your browser downloads Pyodide separately. There is no remote notebook kernel.
"""

# %% Inspect the actual loaded Python source
import ast
from pathlib import Path

location = getattr(monarch, "__file__", None)
if port and location:
    source = Path(location).read_text()
    definitions = ast.parse(source).body
    for node in definitions:
        if isinstance(node, ast.ClassDef) and node.name in {
            "Actor",
            "ActorMesh",
            "Endpoint",
            "ActorEndpoint",
            "_Mailbox",
        }:
            print(f"{node.name:16} lines {node.lineno}–{node.end_lineno}")
    print("Upstream files embedded")
    print(
        *[line for line in source.splitlines() if line.startswith("# From python/")],
        sep="\n",
    )
else:
    print("Use the linked port.py to inspect the browser build.")

# %% [markdown]
"""
## Distinguish ranks from processes

Native `spawn_procs` can create separate OS processes on a Linux host. In Local mode the ranks share one interpreter. In Workers mode each process rank has a dedicated interpreter. Pyodide's emulated OS PID does not distinguish workers, so use the controller-assigned worker number. Chapter 33 also tests heap isolation directly. Ask the actors themselves for evidence. Try changing `width`.
"""


# %% Compare rank identities and process identities
class Probe(Actor):
    def __init__(self):
        self.slot = current_rank()["slot"]
        self.total = 0

    @endpoint
    def where(self):
        import os

        import monarch

        return self.slot, getattr(monarch, "worker_id", os.getpid())

    @endpoint
    def add(self, payload):
        self.total += payload.pop()
        return self.total


width = 3
procs = this_host().spawn_procs({"slot": width})
probes = procs.spawn("probe", Probe)
addresses = list((await probes.where.call()).values())
print("Rank and process pairs", addresses)
pids = {pid for rank, pid in addresses}
print("Distinct process IDs", len(pids))
assert len(pids) == (1 if getattr(monarch, "backend", "") == "local" else width)

# %% [markdown]
"""
## Follow a call through the transport

When you run `probes.add.call(payload)`, the port checks the endpoint signature, selects slots and copies ordinary Python arguments per recipient. It creates one asyncio task per mailbox. In WebAssembly, Hyperactor assigns a sequence and releases ready messages. A small Rust adapter grants one handler ticket at a time. Python sets the rank, runs the handler, copies the result and returns the ticket. The CPython fallback uses an asyncio lock. A future gathers the responses into a `ValueMesh`. Use **Inspect events** to compare send, start and reply order.
"""

# %% Mutate the sender after dispatch
payload = [7]
pending = probes.add.call(payload)
payload[0] = 900
totals = list((await pending).values())
print("Sender", payload, "received totals", totals)
assert totals == [7] * width

# %% Prove that a slice points to the same state
last = probes.slice(slot=width - 1)
assert await last.add.call_one([2]) == 9
observed = list((await probes.add.call([0])).values())
print("Updated totals", observed)
assert observed == [7] * (width - 1) + [9]
await procs.stop()

# %% [markdown]
"""
## What can we conclude?

The two transport tests check delivery semantics for ordinary lists and actor state. They cannot establish wire compatibility, parallel CPU execution, failure isolation or network latency. Python globals can leak between local actors. A blocking handler can stall every actor in the worker. Native tensor execution, the full Tokio transport, CUDA, NCCL and RDMA are outside this port.

To reproduce the comparison in a checkout, run `python browser/test_runtime.py --lessons`, then `python browser/test_runtime.py --native --lessons` with torchmonarch installed on Linux. Run `python browser/check_browser.py --chapters 30` with Playwright to exercise the WebAssembly version.
"""
