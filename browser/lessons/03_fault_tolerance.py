# %% [markdown]
"""
# Failures and recovery

What happens if the worker commits an update but its reply is lost? Inject an exception after the write. Retry with the same request ID and check that the count only changes once.
"""

# %% Lose the first acknowledgement
from monarch.actor import Actor, ActorError, endpoint, this_proc


class Counter(Actor):
    def __init__(self):
        self.receipts = {}
        self.total = 0

    @endpoint
    def add(self, key, amount, fail=False):
        if key not in self.receipts:
            self.total += amount
            self.receipts[key] = self.total
            if fail:
                raise RuntimeError("write committed, reply lost")
        return self.receipts[key]


counter = this_proc().spawn("counter", Counter)
try:
    await counter.add.call_one("A", 10, fail=True)
except ActorError as error:
    print("Caller caught", error.exception)

# %% [markdown]
"""
## Retry without writing twice

The reply path carries a recoverable endpoint error to the caller. Our actor keeps receipts in memory. A full process restart would lose them, so a durable service must commit the write and its receipt together.
"""
# %% Replay the request
for key in ["A", "A", "B"]:
    print(key, await counter.add.call_one(key, 10))

# %% [markdown]
"""
## Who handles a missing reply path?

`broadcast` has no result future. When an unhandled failure reaches the owner, native Monarch consults the supervision tree. Version 0.8.1 adds `ClientHooks` for the root client. This lab exercises that hook with a failing endpoint. Returning true acknowledges the incident. It does not repair the worker.
"""
# %% Catch a supervision event
import asyncio

from monarch.actor import ClientHooks, set_client_hooks

incidents = []


class Handler(ClientHooks):
    def __supervise__(self, failure):
        incidents.append(failure.report())
        return True


class Broken(Actor):
    @endpoint
    def run(self):
        raise RuntimeError("worker lost")


set_client_hooks(Handler())
try:
    broken = this_proc().spawn("broken", Broken)
    broken.run.broadcast()
    for _ in range(100):
        if incidents:
            break
        await asyncio.sleep(0.01)
    assert incidents, "Expected a supervision event"
    print(incidents[0])
finally:
    set_client_hooks(None)

# %% [markdown]
"""
## Decide whether to take the next step

A training quorum must agree on the current step as well as membership. Below, replica C is alive but stale. Change its step or raise the quorum. This small model illustrates a decision made by fault-tolerant training systems such as TorchFT. Native recovery additionally requires collective coordination and state transfer.
"""
# %% Vote on a checkpoint version
step, quorum = 8, 2
replicas = {"A": 8, "B": 8, "C": 7, "D": None}
members = [r for r, version in replicas.items() if version == step]
print("Ready", members)
print("Commit" if len(members) >= quorum else "Wait for recovery")
print("Resync", sorted(set(replicas) - set(members)))
