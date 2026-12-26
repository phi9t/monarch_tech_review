# %% [markdown]
"""
# Mesh algebra and placement

A trainer needs two data replicas with two tensor shards each. How do you send a request to shard 1 of every replica without starting another process? Begin with a flat allocation and keep each actor's original slot for comparison.
"""

# %% Give every process a stable identity
from monarch.actor import Actor, current_rank, current_size, endpoint, this_host

slots, tp = 4, 2
assert tp > 1 and slots % tp == 0 and slots // tp >= 2


class Partition(Actor):
    def __init__(self):
        self.slot = current_rank()["slot"]
        self.version = 0

    @endpoint
    def locate(self):
        return self.slot, dict(current_rank()), current_size()

    @endpoint
    def advance(self, delta):
        self.version += delta
        return self.version


allocation = this_host().spawn_procs({"slot": slots})
workers = allocation.spawn("partitions", Partition)
await workers.initialized
print("Allocated", workers.sizes, "→", workers.region)
print("Unique addresses", len({str(a) for a in workers.actor_addrs()}))

# %% [markdown]
"""
## Derive the rank formula

A mesh's **extent** gives its named axis lengths. A **region** also specifies how to map a point into the underlying rank space through an offset and strides. For this dense split the last axis has stride one. A point (d, t) maps to the original slot d × tp + t.

The [split implementation](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/shape.py#L91-L170) infers a missing length only when the product is exact. Giving axes the names dp and tp does not create process groups or change which GPU a process uses.
"""

# %% Reinterpret the allocation as a grid
grid = workers.split(slot=("dp", "tp"), tp=tp)
print("Extent", grid.sizes, "· region", grid.region)
locations = await grid.locate.call()
for point, (slot, address, size) in locations.items():
    assert slot == tp * point["dp"] + point["tp"]
    assert dict(point) == address and size == grid.sizes
    print(address, "→ slot", slot)

# %% [markdown]
"""
## Ask one column to report its rank

An integer selection removes its axis. A one-element Python slice retains it and rebases its local coordinates to zero. Both views reach exactly the same actors. The coordinate returned by `current_rank()` belongs to the message's view. Reusing it as a global checkpoint key after slicing can silently overwrite another shard.
"""

# %% Compare two views of the same actors
column = grid.slice(tp=1)
band = grid.slice(tp=slice(1, 2))
for view in (column, band):
    print("View", view.sizes, "· region", view.region)
    result = await view.locate.call()
    for point, (slot, address, size) in result.items():
        assert slot == address["dp"] * tp + 1
        print("  original", slot, "→ local", address)
await column.initialized
await band.initialized
assert list(map(str, column.actor_addrs())) == list(map(str, band.actor_addrs()))

# %% [markdown]
"""
## Separate live handles from snapshots

An actor mesh view addresses live state. A `ValueMesh` indexes an earlier response. Rename the tensor axis and advance only lane 1. Compare the same values before and after the write, then repeat this cell to see which state persists. [ValueMesh selection](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L1208-L1257) maps the original rank to the local result index.
"""

# %% Mutate through a renamed view
before = await grid.advance.call(0)
await grid.rename(tp="lane").slice(lane=1).advance.call(1)
after = await grid.advance.call(0)
diffs = []
for point, value in after.items():
    old = before.item(**dict(point))
    diffs.append(value - old)
    assert value - old == int(point["tp"] == 1)
print("Before", list(before.values()))
print("After ", list(after.values()))
viz({f"Slot {i}": change for i, change in enumerate(diffs)})

# %% [markdown]
"""
## When can we flatten?

A dense row spans adjacent slots. A column skips over other ranks. Monarch's [flatten check](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/shape.py#L173-L205) rejects strides that would change membership, ignoring strides on singleton axes. If you need a dense array of selected values, gather those values explicitly.
"""

# %% Test three invalid layouts
print("Dense row", list(after.slice(dp=0).flatten("rank").values()))
for case, operation in [
    ("sparse column", lambda: column.flatten("rank")),
    ("invalid factor", lambda: workers.split(slot=("a", "b"), b=slots + 1)),
    ("missing dimension", lambda: grid.slice(pp=0)),
]:
    try:
        operation()
    except (ValueError, TypeError) as error:
        print(case, "→", error)
    else:
        raise AssertionError(f"Unexpectedly accepted {case}")

# %% [markdown]
"""
## Build a collective plan

For a tensor-parallel reduction, hold dp fixed and enumerate tp. For gradient synchronization of corresponding shards, hold tp fixed and enumerate dp. Check both partitions before constructing collectives in the native trainer. A valid plan covers every slot exactly once per partition. That check alone cannot ensure all members invoke collectives in the same order.
"""

# %% Check the membership of every group
for fixed in ("dp", "tp"):
    groups = []
    for index in range(grid.size(fixed)):
        group = locations.slice(**{fixed: index})
        members = [slot for slot, _, _ in group.values()]
        groups.append(members)
    print("Fixed", fixed, groups)
    assert sorted(i for g in groups for i in g) == list(range(slots))
