# %% [markdown]
"""
# Pull a consistent weight snapshot

A trainer publishes a new policy while generators finish requests at different times. Estimate the cost of a full refresh, force the writer to catch a slow reader, and copy a matrix between two sharding schemes.
"""

# %% Size a transfer
parameters = 7_000_000_000
bytes_per_weight, generators = 2, 4
link_gbps, efficiency = 400, 0.8
payload = parameters * bytes_per_weight
seconds = payload * 8 / (link_gbps * 1e9 * efficiency)
print(f"One snapshot   {payload / 1e9:.2f} GB")
print(f"One reader     {seconds * 1000:.1f} ms")
print(f"Shared uplink  {generators * seconds * 1000:.1f} ms for {generators} copies")

# %% [markdown]
"""
Those are link budget estimates assuming a shared sender, no multicast and no overlap with other work. CPU staging also pays device-to-host and host-to-device copy costs.

## Reserve the slot before reading

In native Monarch the trainer can return an RDMABuffer handle. A generator calls read_into on the handle and waits for completion. Here a ticket names a slot and a version. The data travels through a second actor call as Python bytes, so the experiment tests snapshot ownership without a network device.
"""

# %% Implement a ring with outstanding readers
from array import array
from itertools import count

from monarch.actor import Actor, endpoint, this_proc


class Publisher(Actor):
    def __init__(self, slots):
        self.ring = [None] * slots
        self.latest = -1
        self.readers = {}
        self.ids = count()

    @endpoint
    def publish(self, weights):
        version = self.latest + 1
        slot = version % len(self.ring)
        if any(s == slot for s, v in self.readers.values()):
            return False
        self.ring[slot] = array("f", weights).tobytes()
        self.latest = version
        return True

    @endpoint
    def borrow(self):
        if self.latest < 0:
            raise RuntimeError("no snapshot")
        ticket = next(self.ids)
        slot = self.latest % len(self.ring)
        self.readers[ticket] = (slot, self.latest)
        return ticket, slot, self.latest

    @endpoint
    def pull(self, ticket):
        slot, _ = self.readers[ticket]
        return self.ring[slot]

    @endpoint
    def release(self, ticket):
        del self.readers[ticket]


print("Publisher ready to spawn")

# %% [markdown]
"""
A circular buffer buys time. A reservation prevents overwrite. Try one slot, then four. The trainer should pause on wraparound in either case.
"""

# %% Hold version zero past the next publish
slots = 3
trainer = this_proc().spawn("publisher", Publisher, slots)
await trainer.publish.call_one([1.0, -0.5])
token, slot, version = await trainer.borrow.call_one()
try:
    for step in range(1, slots + 1):
        ok = await trainer.publish.call_one([step, step + 1])
        print(f"Publish v{step}", "accepted" if ok else "reader still active")
        assert ok == (step < slots)
    staging = bytearray(await trainer.pull.call_one(token))
    weights = memoryview(staging).cast("f")
    print(f"Read v{version} from slot {slot}", list(weights))
    assert list(weights) == [1.0, -0.5]
finally:
    await trainer.release.call_one(token)
print("Retry after release", await trainer.publish.call_one([2, 3]))

# %% [markdown]
"""
## Re-shard rows into columns

Suppose the trainer partitions rows and the generator partitions columns. Every sender owns a rectangle needed by each receiver. Split unevenly, pack the intersections, then reconstruct the original matrix to check delivery. The labels below count elements received by each destination.
"""

# %% Execute a two-dimensional transfer plan
height, width = 7, 11
senders, receivers = 3, 4
matrix = [[100 * r + c for c in range(width)] for r in range(height)]


def partition(n, parts):
    assert 0 < parts <= n
    return [(i * n // parts, (i + 1) * n // parts) for i in range(parts)]


rows = partition(height, senders)
cols = partition(width, receivers)
incoming = [[] for _ in cols]
moved = 0
for src, (top, bottom) in enumerate(rows):
    sizes = []
    for dst, (left, right) in enumerate(cols):
        block = [row[left:right] for row in matrix[top:bottom]]
        incoming[dst].extend(block)
        sizes.append((bottom - top) * (right - left))
    print(f"Sender {src} →", sizes)
    moved += sum(sizes)

rebuilt = [[x for part in incoming for x in part[r]] for r in range(height)]
assert rebuilt == matrix and moved == height * width
print(f"Reassembled {moved} elements, checked every value")
viz({f"Destination {i}": height * (b - a) for i, (a, b) in enumerate(cols)})

# %% [markdown]
"""
A column slice of a row-major matrix can have gaps between rows. The packed blocks above make those gaps explicit. Chapter 07b compares packing with a batch of separate reads. On native hosts, get_rdma_backend distinguishes ibverbs, the TCP fallback and no available backend.
"""
