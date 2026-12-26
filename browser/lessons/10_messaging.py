# %% [markdown]
"""
# Requests, replies and futures

An inference service keeps a small cache on each replica. Which endpoint operation will reach the rank that owns a cached prompt? Which will return an early answer if another rank is slow? Run the same endpoint through several delivery modes.
"""

# %% Warm one cache on each replica
import asyncio

from monarch.actor import Actor, current_rank, endpoint, this_host


class Cache(Actor):
    def __init__(self):
        self.rank = current_rank()["replica"]
        self.entries = {self.rank}
        self.writes = 0

    @endpoint
    async def lookup(self, key, slow=None):
        if self.rank == slow:
            await asyncio.sleep(0.025)
        return self.rank, key in self.entries

    @endpoint
    async def store(self, key):
        await asyncio.sleep(0)
        self.writes += 1
        self.entries.add(key)
        return self.writes


n = 3
replicas = this_host().spawn_procs({"replica": n}).spawn("cache", Cache)
key = 1
all_results = await replicas.lookup.call(key)
print("All replicas", list(all_results.values()))
assert sum(hit for rank, hit in all_results.values()) == 1

# %% [markdown]
"""
## Make placement explicit

`call` visits every selected rank. `call_one` enforces singleton cardinality. `choose` selects a rank uniformly at random, independent of queue length or cache affinity. With exactly one warm copy, the expected hit rate under random routing is 1/n. Try several runs and compare the observed rate to the expectation.

The [endpoint interface](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/endpoint.py#L84-L134) spells out the difference between selecting a destination and choosing how to observe the reply.
"""

# %% Compare random and affinity routing
try:
    await replicas.lookup.call_one(key)
except ValueError as exc:
    print("Ambiguous destination", exc)
else:
    raise AssertionError("Expected a cardinality error")

owner = replicas.slice(replica=key)
assert await owner.lookup.call_one(key) == (key, True)
draws = [replicas.lookup.choose(key) for _ in range(30)]
hits = sum(hit for rank, hit in await asyncio.gather(*draws))
print(f"Random hits {hits}/{len(draws)} · expected {1 / n:.1%}")
print(f"Affinity hits on warm key {key} every time")

# %% [markdown]
"""
## Stream before the slowest reply

A `ValueMesh` preserves spatial indexing. A stream yields futures that take queued replies on observation. Return the stable rank with each value when identity matters. Delay one rank below. Scheduling can vary, so test membership instead of asserting a wall-clock order.

Each `next()` spends one iterator position. Dropping an unobserved item can leave a queued reply unread. Consume all the items to retain all results.
"""

# %% Drain a stream and reconstruct rank order
slow_rank = 0
stream = replicas.lookup.stream(key, slow=slow_rank)
arrived = []
for future in stream:
    reply = await future
    arrived.append(reply)
    print(f"Reply {len(arrived)} from rank {reply[0]} · hit {reply[1]}")
assert sorted(arrived) == list(all_results.values())

# %% [markdown]
"""
## Dispatch now, observe later

Requests start when the caller invokes the endpoint. In native Monarch the reply can remain serialized until observed. The browser port copies Python values instead. Both let a later read observe an earlier write sent by this caller to the same ordinary actor. A second await of the original future reads the same result without issuing another write.
"""

# %% Await the read before the write
fresh = n + 10
write = owner.store.call_one(fresh)
read = owner.lookup.call_one(fresh)
assert await read == (key, True)
first = await write
again = await write
print("Write acknowledgements", first, again)
assert first == again

# %% [markdown]
"""
## Cancel one observer

A timeout at the client leaves the write outcome uncertain. [Future.as_asyncio](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/future.py#L230-L249) gives the loop its own observer. Cancel it before yielding, then inspect the operation through its original handle. Blindly retrying could apply a second update.
"""

# %% Check the outcome after cancellation
pending = owner.store.call_one(fresh + 1)
observer = pending.as_asyncio()
observer.cancel()
try:
    await observer
except asyncio.CancelledError:
    print("The observer stopped waiting")
confirmed = await pending
print("The actor recorded write", confirmed)
assert await owner.lookup.call_one(fresh + 1) == (key, True)

# %% [markdown]
"""
## Does a broadcast count as a commit?

`broadcast` provides no acknowledgement. A later successful lookup from each actor supplies evidence about its actual state. Here FIFO ordering is per sender and destination. Another client could interleave a write. A distributed checkpoint protocol needs a version and explicit agreement about which ranks committed it.
"""

# %% Verify a write with a separate read
token = n + 100
assert replicas.store.broadcast(token) is None
observed = await replicas.lookup.call(token)
assert all(hit for rank, hit in observed.values())
print("Confirmed by ranks", [rank for rank, hit in observed.values()])
