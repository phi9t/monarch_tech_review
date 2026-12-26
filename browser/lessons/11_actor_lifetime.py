# %% [markdown]
"""
# Actor lifetime and recovery

A serving replica owns a model shard. A router holds a reference to the shard. Which one can replace the shard after a failure? Build a small service that separates references, ownership and application-level readiness.
"""

# %% Define a versioned worker
import asyncio

from monarch.actor import Actor, Channel, endpoint, this_host, this_proc


class Shard(Actor):
    def __init__(self, generation, state, notices):
        self.generation = generation
        self.value = state
        self.notices = notices

    @endpoint
    def health(self):
        return self.generation, self.value

    @endpoint
    def apply(self, expected, amount):
        if expected != self.generation:
            return "stale", self.value
        self.value += amount
        return "accepted", self.value

    @endpoint
    def crash(self):
        raise RuntimeError("lost shard")

    def __cleanup__(self, exc):
        self.notices.send((self.generation, "normal" if exc is None else "failed"))


print("Worker contract", Shard.__name__)

# %% [markdown]
"""
## Create the owner

The actor calling `spawn` owns the new actor mesh. Its [supervision hook](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2474-L2518) records a failure and returns true to absorb it. One failed rank can generate its own notification. Keep the recovery decision separate from the notification.

The owner here survives a child failure. Its checkpoint lives only in its memory. A production owner needs an independent store to survive its own loss.
"""


# %% Keep the recovery point above the worker
class Owner(Actor):
    def __init__(self, pool, notices):
        self.pool = pool
        self.notices = notices
        self.saved = 0
        self.generation = 0
        self.failed = asyncio.Event()
        self.child = self.make_child()

    def make_child(self):
        name = f"shard_{self.generation}"
        return self.pool.spawn(name, Shard, self.generation, self.saved, self.notices)

    def __supervise__(self, failure):
        self.failed.set()
        return True

    @endpoint
    async def route(self):
        await self.child.initialized
        generation, _ = await self.child.health.call_one()
        return {"destination": self.child, "generation": generation}

    @endpoint
    async def checkpoint(self):
        _, self.saved = await self.child.health.call_one()
        return self.saved

    @endpoint
    async def recover(self):
        await asyncio.wait_for(self.failed.wait(), timeout=10)
        self.failed.clear()
        self.generation += 1
        self.child = self.make_child()
        return await self.child.health.call_one()

    @endpoint
    async def drain(self):
        final = await self.child.health.call_one()
        await self.child.stop()
        return final


port, notices = Channel.open()
pool = this_host().spawn_procs({"shard": 1})
owner = this_proc().spawn("owner", Owner, pool, port)
route = await owner.route.call_one()
print("Ready generation", route["generation"])

# %% [markdown]
"""
## Pass a handle through a third actor

The [native initialized future](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2770-L2780) can resolve before Python construction finishes. The browser waits through construction. An endpoint reply after loading gives both backends a common readiness check.

The router receives a dictionary containing an actor mesh. Sending it preserves the identity of the actor it addresses. Ordinary Python values cross this boundary by value. Forward a write through the router and read it back through the owner's checkpoint endpoint.
"""


# %% Commit one update and leave another unsaved
class Router(Actor):
    @endpoint
    async def update(self, route, amount):
        target = route["destination"]
        return await target.apply.call_one(route["generation"], amount)


router = this_proc().spawn("router", Router)
print(await router.update.call_one(route, 10))
saved = await owner.checkpoint.call_one()
print("Checkpoint", saved)
_, volatile = await router.update.call_one(route, 3)
assert volatile == saved + 3
print("In memory", volatile)

# %% [markdown]
"""
## Crash the borrowed destination

A request with a reply could report an ordinary exception to its caller. This broadcast has no reply path. Its uncaught exception fails the worker and reaches the owner, even though the client sent the broadcast. Wait for the failure callback before spawning a replacement. Change the checkpoint position above to alter how much work is lost.
"""

# %% Recover under a new generation
route["destination"].crash.broadcast()
generation, recovered = await owner.recover.call_one()
old, reason = await asyncio.wait_for(notices.recv(), timeout=10)
print("Retired generation", old, reason)
print("Replacement", generation, "· restored", recovered)
assert old == route["generation"] and generation == old + 1
assert recovered == saved

# %% [markdown]
"""
## Fence delayed requests

An old handle still names the retired worker. A separate risk is a delayed update routed to the replacement using old metadata. Pass a stale generation to the new actor, then recover the missing work once with the current generation. This fence rejects earlier generations. Duplicate retries within one generation still need request IDs.
"""

# %% Reject a stale writer
updated = await owner.route.call_one()
stale = dict(updated, generation=old)
assert await router.update.call_one(stale, 3) == ("stale", saved)
status, restored = await router.update.call_one(updated, volatile - saved)
print(status, restored)
assert restored == volatile

# %% [markdown]
"""
## Stop in dependency order

Drain while dependencies are available. Native Monarch has already signaled owned meshes to stop when an owner's [cleanup hook](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2521-L2556) runs. Release local resources there. A fatal process loss may skip cleanup entirely. Explicitly awaiting [stop](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2750-L2762) waits for terminal state or timeout. The notice below independently confirms that the normal cleanup hook ran.

This final cell retires the service. Run the chapter again to rebuild it.
"""

# %% Drain and confirm cleanup
await router.stop()
final = await owner.drain.call_one()
notice = await asyncio.wait_for(notices.recv(), timeout=10)
print("Final state", final, "· cleanup", notice)
assert notice == (generation, "normal")
await owner.stop()
await pool.stop()
