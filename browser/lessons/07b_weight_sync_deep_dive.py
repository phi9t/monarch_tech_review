# %% [markdown]
"""
# What a completed read guarantees

Trace a posted request from a registered region to a local byte array. Then compare three ways to move the same weights. All copies here use real Python buffers. Queue pairs, memory keys and completion events are a teaching model of ibverbs.
"""

# %% Register a region and exchange its descriptor
from collections import deque
from itertools import count


class Regions:
    def __init__(self):
        self.keys = count(1)
        self.live = {}

    def register(self, data):
        view = memoryview(data).cast("B")
        if not view:
            raise ValueError("empty region")
        key = next(self.keys)
        self.live[key] = view
        return key, len(view)

    def drop(self, descriptor):
        del self.live[descriptor[0]]


regions = Regions()
source = bytearray(b"policy.0")
descriptor = regions.register(source)
print("Remote key and length", descriptor)
print("Source bytes", source)

# %% [markdown]
"""
## Separate posting from completion

Real queue pairs exchange connection information before reaching the ready-to-send state. A requester supplies its local destination and a remote address, length and key. Here an integer key indexes an entire region. Polling advances the model by one request. A physical NIC can progress independently.
"""


# %% Execute the work queue
class ReadQueue:
    def __init__(self, remote):
        self.remote = remote
        self.pending = deque()
        self.state = "RESET"

    def connect(self, trace=False):
        for state in ("INIT", "RTR", "RTS"):
            self.state = state
            if trace:
                print("Queue pair →", state)

    def post(self, request, dst, descriptor):
        if self.state != "RTS":
            raise RuntimeError("queue not ready")
        key, length = descriptor
        view = memoryview(dst).cast("B")
        if view.readonly or len(view) < length:
            raise ValueError("destination must be writable and large enough")
        self.pending.append((request, view, key, length))

    def poll(self):
        request, dst, key, length = self.pending.popleft()
        src = self.remote.live.get(key)
        if src is None or len(src) < length:
            return request, "access error"
        dst[:length] = src[:length]
        return request, "complete"


queue = ReadQueue(regions)
queue.connect(trace=True)
local = bytearray(len(source))
queue.post(10, local, descriptor)
print("After post", local)
print(queue.poll(), local)

# %% [markdown]
"""
A descriptor identifies live memory. It does not freeze the bytes. Try changing the source before the next read. Then invalidate its key and confirm the failed request leaves the destination intact.
"""

# %% Reuse a descriptor, then revoke it
source[-1] = ord("1")
queue.post(11, local, descriptor)
print(queue.poll(), local)
regions.drop(descriptor)
queue.post(12, local, descriptor)
status = queue.poll()
print(status, local)
assert status[1] == "access error" and local == source

# %% [markdown]
"""
## Compare transfer plans

Naive copies register each parameter every step. Packing registers one contiguous staging area and copies each new set of parameters into it. A scattered plan keeps every source registered and batches the reads. In Monarch 0.8.1 the last pattern uses RDMAAction.read_remote(dst, src) for each pair, followed by a single awaited submit() per step.

Count sender registrations and application submissions. A batched submission may still issue many physical reads.
"""


# %% Move the same bytes three ways
def transfer(mode, steps, sizes):
    params = [bytearray(n) for n in sizes]
    packed = bytearray(sum(sizes))
    destination = bytearray(sum(sizes))
    outputs = []
    offset = 0
    for n in sizes:
        outputs.append(memoryview(destination)[offset : offset + n])
        offset += n

    registry = Regions()
    q = ReadQueue(registry)
    q.connect()
    handles = []
    registrations = submissions = reads = 0
    for step in range(steps):
        for i, buf in enumerate(params):
            buf[:] = bytes([(i + step) % 256]) * len(buf)
        if mode == "Packed":
            packed[:] = b"".join(params)
            pairs = [(packed, destination)]
        else:
            pairs = list(zip(params, outputs))

        if not handles:
            handles = [registry.register(src) for src, _ in pairs]
            registrations += len(handles)
        indices = range(len(pairs))
        groups = [(i,) for i in indices] if mode == "Naive" else [indices]
        for group in groups:
            submissions += 1
            for i in group:
                q.post(i, pairs[i][1], handles[i])
                reads += 1
            for i in group:
                completion = q.poll()
                assert completion == (i, "complete")
        assert destination == b"".join(params)
        if mode == "Naive" or step == steps - 1:
            for handle in handles:
                registry.drop(handle)
            handles.clear()
    return registrations, submissions, reads


print("One parameter, one step", transfer("Packed", 1, [16]))

# %% [markdown]
"""
## Run one plan per actor

Broadcast the same sizes and step count to a three-rank mesh. Each rank selects a plan, checks every copied byte and returns its counters. Try increasing the number of small parameters while keeping the total size fixed.
"""

# %% Compare registrations and submissions
from monarch.actor import Actor, current_rank, endpoint, this_host


class Experiment(Actor):
    @endpoint
    def measure(self, steps, sizes):
        mode = ("Naive", "Packed", "Batched")[current_rank()["plan"]]
        return mode, transfer(mode, steps, sizes)


sizes, steps = [32, 8, 64, 16], 12
experiments = this_host().spawn_procs({"plan": 3}).spawn("plans", Experiment)
plans = dict((await experiments.measure.call(steps, sizes)).values())
print(f"Each plan copied {sum(sizes) * steps} bytes")
print("           register  submit  reads")
for mode, (regs, calls, reads) in plans.items():
    print(f"{mode:10} {regs:8} {calls:7} {reads:6}")
viz({f"{mode} · registrations": stats[0] for mode, stats in plans.items()})

# %% [markdown]
"""
Set steps to one, then try 100 small parameters. Which cost disappears with reuse? Which cost stays proportional to the number of parameters? Only the native benchmark measures actual transfer latency. This model omits local registration, network time and device copies.
"""
