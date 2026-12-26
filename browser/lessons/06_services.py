# %% [markdown]
"""
# Route around a failing replica

An actor mesh gives you a collection of workers. A service adds a routing policy. Keep a replica's identity separate from its position in the healthy set, then route a sequence of idempotent requests through a failure.
"""

# %% Give the workers stable identities
from monarch.actor import (
    Actor,
    ActorError,
    current_rank,
    endpoint,
    this_host,
    this_proc,
)


class Replica(Actor):
    def __init__(self):
        self.rank = current_rank()["worker"]
        self.online = True
        self.calls = 0

    @endpoint
    def set_online(self, state):
        self.online = state

    @endpoint
    def ping(self):
        return self.online

    @endpoint
    def square(self, x):
        self.calls += 1
        if not self.online:
            raise RuntimeError(f"replica {self.rank} unavailable")
        return self.rank, x * x

    @endpoint
    def count(self):
        return self.calls


width = 4
workers = this_host().spawn_procs({"worker": width}).spawn("replicas", Replica)
print("Broadcast one request", list((await workers.square.call(3)).values()))
print("Address one replica", await workers.slice(worker=1).square.call_one(3))

# %% [markdown]
"""
## Keep routing decisions in one actor

A replica gets at most one attempt per request. Quarantine it on failure and move the cursor forward. This example treats every endpoint error as a health failure because the only injected error is unavailability. A real router should classify application errors separately.
"""


# %% Build the round-robin service
class Service(Actor):
    def __init__(self, mesh, width):
        self.pool = [mesh.slice(worker=i) for i in range(width)]
        self.down = set()
        self.cursor = 0

    @endpoint
    async def request(self, x):
        attempts = []
        for _ in self.pool:
            i = self.cursor
            self.cursor = (i + 1) % len(self.pool)
            if i in self.down:
                continue
            attempts.append(i)
            try:
                rank, value = await self.pool[i].square.call_one(x)
                return attempts, rank, value
            except ActorError:
                self.down.add(i)
        raise RuntimeError("no healthy replicas")

    @endpoint
    async def probe(self):
        for i in list(self.down):
            if await self.pool[i].ping.call_one():
                self.down.remove(i)
        return sorted(self.down)


service = this_proc().spawn("squares", Service, workers, width)
print("First route", await service.request.call_one(2))

# %% [markdown]
"""
## Fail one worker and replay the request

Change the set of unavailable ranks. Watch the route grow when the router discovers a failure. A worker that responds to a probe can rejoin without rebuilding the whole service.
"""

# %% Trace retries and recovery
failed = {1, 3}
for rank in failed:
    await workers.slice(worker=rank).set_online.call_one(False)


async def route(client, inputs):
    for x in inputs:
        try:
            path, rank, value = await client.request.call_one(x)
            assert value == x * x
            print(f"{x}² → {value:3}   rank {rank}   attempted {path}")
        except ActorError as exc:
            print("Request failed", exc)
            break


await route(service, range(3, 9))
print("Quarantined", await service.probe.call_one())
await workers.set_online.call(True)
print("After probes", await service.probe.call_one())
await route(service, range(9, 13))

# %% [markdown]
"""
## Discover the service by name

Return a reference to the router. Every caller then sees the same cursor and health state. Here the registry lives in the current process. A larger application can use Monarch's get_or_spawn_controller to share a registry across processes.
"""


# %% Call through a registry
class Registry(Actor):
    def __init__(self):
        self.services = {}

    @endpoint
    def register(self, name, ref):
        self.services[name] = ref

    @endpoint
    def lookup(self, name):
        return self.services[name]


registry = this_proc().spawn("registry", Registry)
await registry.register.call_one("square", service)
client = await registry.lookup.call_one("square")
await route(client, [13, 14])
counts = await workers.count.call()
viz({f"Rank {i} · attempts": count for i, count in enumerate(counts.values())})

# %% [markdown]
"""
The router waits for each response before taking the next request. That keeps the state easy to inspect but serializes the service. For a busy pool, consider handing the caller a replica reference and reporting failures separately. A timed-out write may already have committed, so give retried writes a deduplication key.
"""
