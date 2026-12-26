# %% [markdown]
"""
# Process isolation

A process rank now has a dedicated Web Worker with its own Python heap, module cache and Rust runtime. Start with **Workers** in the header. Later, switch to **Local** and run the chapter again. Which observations change?

The controller compiles one Wasm module and passes it to each worker. Every worker instantiates its own memory and Tokio runtime. Process numbers below identify browser workers within this kernel. A browser can assign several workers to the same OS process.
"""

# %% Place two actors in different interpreters
import os
import sys

import monarch
from monarch.actor import Actor, Channel, current_rank, endpoint, this_host

mode = getattr(monarch, "backend", "native")


class Replica(Actor):
    def __init__(self):
        self.rank = current_rank()["replica"]

    @endpoint
    def locate(self):
        return self.rank, getattr(monarch, "worker_id", os.getpid())

    @endpoint
    def write(self, value):
        sys.monarch_probe = value
        return self.rank

    @endpoint
    def read(self):
        return getattr(sys, "monarch_probe", "empty")


pool = this_host().spawn_procs({"replica": 2})
shards = pool.spawn("shards", Replica)
placements = list((await shards.locate.call()).values())
print("Backend", mode, "· (rank, process)", placements)
print(*map(str, shards.actor_addrs()), sep="\n")
if mode == "workers":
    assert len({pid for _, pid in placements}) == 2

# %% [markdown]
"""
## Test the boundary with shared state

Write to a module on rank zero. An actor field would be private in either mode, so it would make a poor isolation test. The module cache belongs to the interpreter. A second actor on rank zero must see the write. Rank one and the controller should see nothing in Workers mode.
"""
# %% Inspect state from three positions
observers = pool.spawn("observers", Replica)
await shards.slice(replica=0).write.call_one("left")
observed = list((await observers.read.call()).values())
controller = getattr(sys, "monarch_probe", "empty")
print("Colocated observer and its sibling", observed)
print("Controller", controller)
if mode == "workers":
    assert observed == ["left", "empty"] and controller == "empty"
elif mode == "local":
    assert observed == ["left", "left"] and controller == "left"

# %% [markdown]
"""
## Pass a mesh as a reference

Ask a courier on rank zero to read rank one's module. The courier receives an actor reference and a reply port. It calls the other process through a direct MessageChannel. A response then travels to the courier, which sends a separate receipt to the controller.

Each request carries a Hyperactor port address and a tagged frame. The receiver checks the address, decodes the frame, and submits a ticket to the actor's Tokio mailbox. Expand **Rust / Wasm** to see those operations.
"""
# %% Cross the process boundary twice
import asyncio


class Courier(Actor):
    @endpoint
    async def fetch(self, remote, receipt):
        value = await remote.read.call_one()
        receipt.send(("received", value))
        return value


courier = pool.slice(replica=0).spawn("courier", Courier)
right = shards.slice(replica=1)
await right.write.call_one("right")
port, inbox = Channel.open()
value = await courier.fetch.call_one(right, port)
receipt = await asyncio.wait_for(inbox.recv(), timeout=10)
assert value == "right" and receipt == ("received", value)
print("Peer reply", value, "· controller receipt", receipt)

# %% [markdown]
"""
## Move a binary payload

A Python list passed by value is snapshotted for each destination. Bytes travel in the same request. The browser uses cloudpickle to serialize trusted notebook objects, then transfers a new ArrayBuffer containing one frame. This includes copies into and out of Wasm. Each encoded body must fit within 8 MiB.
"""


# %% Check send-time snapshots and binary data
class Checksum(Actor):
    @endpoint
    def inspect(self, payload):
        return payload[0], len(payload[1]), sum(payload[1])


checkers = pool.spawn("checkers", Checksum)
payload = ["before", bytes(range(256)) * 1024]
future = checkers.inspect.call(payload)
payload[0] = "after"
samples = list((await future).values())
assert samples == [("before", 262144, 33423360)] * 2
print("Verified snapshots", samples)

# %% [markdown]
"""
## Release the processes

Process shutdown runs actor cleanup, receives an acknowledgment and closes the worker and its channels. Switching chapters or interrupting a cell terminates the whole kernel, so cleanup is best effort in that case. Use **Run chapter** to start a clean session.
"""
# %% Stop the process mesh
await pool.stop()
if hasattr(sys, "monarch_probe"):
    del sys.monarch_probe
print("Process mesh stopped")
