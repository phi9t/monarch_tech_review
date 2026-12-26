# %% [markdown]
"""
# Concurrency and flow control

Can two async endpoint calls overlap on the same actor? Test it with a gate that requires an explicit release. The gate gives us a causal observation without relying on timing measurements or a fast network.
"""

# %% Build a worker that reports before it waits
import asyncio

from monarch.actor import Actor, Channel, current_rank, endpoint, this_host, this_proc


class Gate(Actor):
    def __init__(self):
        self.lane = current_rank()["lane"]

    @endpoint
    async def enter(self, ticket, started):
        release, wait = Channel.open(once=True)
        started.send((self.lane, ticket, release))
        await asyncio.wait_for(wait.recv(), timeout=10)
        return ticket


pool = this_host().spawn_procs({"lane": 2})
gates = pool.spawn("gates", Gate)
print("Lanes", gates.sizes)

# %% [markdown]
"""
## Yielding versus releasing the mailbox

Send A and B to lane zero and C to lane one. A yields its event loop while waiting. The ordinary endpoint still occupies its actor's turn. C runs on a different actor, so the first two start notifications must be A and C in either order. Release their one-shot ports before waiting for B.
"""

# %% Prove the ordering with a handshake
started, inbox = Channel.open()
left, right = [gates.slice(lane=i) for i in range(2)]
a = left.enter.call_one("A", started)
b = left.enter.call_one("B", started)
c = right.enter.call_one("C", started)
wave = [await asyncio.wait_for(inbox.recv(), timeout=10) for _ in range(2)]
print("Blocked simultaneously", [(lane, job) for lane, job, _ in wave])
assert {job for _, job, _ in wave} == {"A", "C"}
for _, _, resume in wave:
    resume.send(True)
lane, job, resume = await asyncio.wait_for(inbox.recv(), timeout=10)
assert (lane, job) == (0, "B")
resume.send(True)
print("All returned", await asyncio.gather(a, b, c))

# %% [markdown]
"""
## Find a deadlock before launching it

Consider a trainer waiting on a loader. The loader synchronously requests metadata from the same busy trainer. Both endpoint turns are occupied. An async wait lets other tasks run, but the queued metadata request still needs the trainer's turn. Trace this simplified wait graph, in which each turn waits on at most one other turn.
"""


# %% Detect a circular wait
def find_cycle(waits, actor):
    path = []
    while actor in waits:
        if actor in path:
            return path[path.index(actor) :] + [actor]
        path.append(actor)
        actor = waits[actor]
    return []


cycle = find_cycle({"trainer": "loader", "loader": "trainer"}, "trainer")
print("Would stall", " → ".join(cycle))
assert cycle
assert not find_cycle({"trainer": "loader", "loader": "catalog"}, "trainer")

# %% [markdown]
"""
## Break the dependency

Pass the metadata in the request instead. Here the trainer is the controller and the metadata is a scale. Each worker pushes its reply to a port. The controller keeps a separate future for each submission so it can see an endpoint error. [PortReceiver.recv](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L1465-L1479) starts on first observation. A never-observed receive takes no message.
"""


# %% Return the result to a port
class Loader(Actor):
    @endpoint
    async def load(self, index, scale, result):
        await asyncio.sleep(0)
        result.send((index, scale * index))


loaders = pool.spawn("loaders", Loader)
out, incoming = Channel.open()
unused = incoming.recv()
await loaders.slice(lane=0).load.call_one(7, 3, out)
print("Decoded sample", await asyncio.wait_for(incoming.recv(), timeout=10))
del unused

# %% [markdown]
"""
## Bound the work in flight

Treat a free slot as permission to submit one more load. Return it only when the endpoint finishes and the result is consumed. One credit serializes the pipeline. Credits above the worker count permit queuing. The bound controls the number of requests, so choose a separate byte budget for variable-length sequences.

Change the limit below. A missing result causes a timeout. An endpoint exception reaches the submitter through its future before the receive. A production system should also define how to drain or retry the remaining requests after a failure.
"""


# %% Apply a sliding window of requests
async def load_epoch(limit, total=12):
    assert 1 <= limit <= total
    pending, results = set(), {}
    peak = 0

    async def one(i):
        output, receiver = Channel.open(once=True)
        lane = loaders.slice(lane=i % loaders.size())
        await lane.load.call_one(i, 3, output)
        return await asyncio.wait_for(receiver.recv(), timeout=10)

    next_index = 0
    while next_index < total or pending:
        while next_index < total and len(pending) < limit:
            pending.add(asyncio.create_task(one(next_index)))
            next_index += 1
        peak = max(peak, len(pending))
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            i, value = task.result()
            results[i] = value
    assert results == {i: 3 * i for i in range(total)}
    return peak


limit = 3
peak = await load_epoch(limit)
print("Peak submitted tasks", peak, "· ordinary worker turns", loaders.size())
assert peak == limit

# %% [markdown]
"""
## Allow concurrent turns deliberately

Native [concurrent_endpoint](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/concurrent.py#L287-L353) launches an async body as a background task and frees the actor to dispatch again. Two such messages from the same sender start in order. They can finish in either order. A later ordinary endpoint may even run before a concurrent body starts. Pending decorator tasks are cancelled and awaited before user cleanup.

Force two tasks to read the same counter before writing. Native Python uses the actual decorator. The browser demonstrates the interleaving directly with asyncio tasks. Move the increment to one uninterrupted step after the gate and compare both results.
"""


# %% Reproduce and repair a lost update
class CounterBody:
    def __init__(self):
        self.total = self.started = 0
        self.both = asyncio.Event()

    async def increment(self, safe):
        previous = self.total
        self.started += 1
        if self.started == 2:
            self.both.set()
        await asyncio.wait_for(self.both.wait(), timeout=10)
        self.total = (self.total if safe else previous) + 1
        return self.total


async def race(safe):
    try:
        from monarch.actor import concurrent_endpoint
    except ImportError:
        local = CounterBody()
        return await asyncio.gather(local.increment(safe), local.increment(safe))

    class Concurrent(Actor):
        def __init__(self):
            self.body = CounterBody()

        @concurrent_endpoint
        async def add(self, safe):
            return await self.body.increment(safe)

    counter = this_proc().spawn(f"counter_{safe}", Concurrent)
    try:
        return await asyncio.gather(
            counter.add.call_one(safe), counter.add.call_one(safe)
        )
    finally:
        await counter.stop()


unsafe, safe = await race(False), await race(True)
print("Stale read", unsafe, "· uninterrupted update", safe)
assert unsafe == [1, 1] and sorted(safe) == [1, 2]
