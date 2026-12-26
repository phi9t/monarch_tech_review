# %% [markdown]
"""
# Kill a process mid-call

A returned Python exception leaves a responding interpreter behind. Terminating a worker erases every actor on it and closes its reply paths. Compare those cases with a two-replica counter. This lab uses a browser-only fault injector in **Workers** mode. The other backends exercise graceful replacement.
"""

# %% Commit a checkpoint outside the process
import asyncio

import monarch
from monarch.actor import Actor, ActorError, Channel, endpoint, this_host

workers = getattr(monarch, "backend", "") == "workers"


class Ledger(Actor):
    def __init__(self, value):
        self.value = value

    @endpoint
    async def add(self, amount):
        if amount < 0:
            raise ValueError("negative deposit")
        self.value += amount
        return self.value

    @endpoint
    async def suspend(self, entered):
        self.value += 100
        entered.send(self.value)
        await asyncio.Event().wait()


pool = this_host().spawn_procs({"copy": 2})
left = pool.slice(copy=0).spawn("ledger", Ledger, 20)
right = pool.slice(copy=1).spawn("sibling", Ledger, 20)
checkpoint = await left.add.call_one(3)
assert checkpoint == 23
print("Controller checkpoint", checkpoint)

# %% [markdown]
"""
## A failed request can return an exception

A negative deposit fails at an endpoint. The exception crosses the reply channel as an ActorError. A read against the same reference must still work.
"""
# %% Check that the original worker still responds
try:
    await left.add.call_one(-1)
except ActorError as error:
    assert isinstance(error.exception, ValueError)
    print("Endpoint rejected", error.exception)
else:
    raise AssertionError("Expected an endpoint error")
assert await left.add.call_one(0) == checkpoint

# %% [markdown]
"""
## Remove a worker with a request outstanding

Wait for a receipt sent **after** the mutation. This barrier avoids guessing how long the endpoint needs to start. Kill just that worker before the call replies. All pending requests to it must fail without waiting for a timeout. Its sibling must keep serving.
"""
# %% Observe failure and survival
if workers:
    port, entered = Channel.open()
    outstanding = left.suspend.call_one(port)
    changed = await asyncio.wait_for(entered.recv(), timeout=10)
    assert changed == 123
    print("Uncommitted state", changed)
    monarch.terminate_process(pool.slice(copy=0))
    try:
        await asyncio.wait_for(outstanding, timeout=5)
    except monarch.WorkerLost as error:
        print("Pending request rejected", str(error).splitlines()[0])
    else:
        raise AssertionError("Expected loss of the reply path")
else:
    print("Use Workers for forced loss. Stopping the old actor gracefully.")
    await left.stop()
survivor = await right.add.call_one(7)
assert survivor == 27
print("Sibling still serving", survivor)

# %% [markdown]
"""
## Recover from the acknowledged value

A new process receives a fresh Hyperactor process identity. Reusing the actor name cannot revive an old handle. Browser health tracking applies the pinned Monarch generation and terminal-state rules. Recovery policy belongs to this controller. A durable service would also persist the checkpoint outside the tab and deduplicate retried writes.
"""
# %% Fence the old reference and restore
replacement = this_host().spawn_procs()
restored = replacement.spawn("ledger", Ledger, checkpoint)
assert await restored.add.call_one(1) == 24
if workers:
    assert left.actor_addrs() != restored.actor_addrs()
    try:
        await asyncio.wait_for(left.add.call_one(500), timeout=5)
    except monarch.WorkerLost:
        print("Stale address rejected")
    else:
        raise AssertionError("A stale actor reference reached the replacement")
assert await restored.add.call_one(0) == 24
print("Restored balance", 24)

# %% [markdown]
"""
## Inspect terminal status

The Wasm controller tracks worker status by process number. A late ready message cannot undo a failed state. A clean stop is different from losing the process. The notebook does not replay calls automatically.
"""
# %% Drain the live workers
await replacement.stop()
await pool.stop()
if workers:
    assert monarch.browser_wasm.health_terminating() == 2
    print("All processes terminal")
else:
    print("Both meshes closed")
