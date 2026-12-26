# %% [markdown]
"""
# Multicast, routing and reductions

A call to 64 ranks has 64 logical recipients. How many relays participate, and how many values travel back toward the caller? Build a small routing tree using the native bounded fanout rule. Compare a reduction that returns one statistic with a batch that preserves every rank. Finish with a live actor experiment.

## Partition the mesh

A tile is a rectangular region with a root at its first coordinate. [BoundedFanout](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_cast/src/tile.rs#L409-L482) groups remaining ranks by the first axis on which they differ from the root. Each axis of size greater than one needs at least one group. Extra groups go to earlier axes first. [Intervals](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_cast/src/tile.rs#L542-L599) give leftover points to the earliest groups.

The Python model uses dense, nonempty Cartesian tiles. The second cell checks its edges against the compiled Rust tiler in the browser. Change the requested fanout to 1 on a 2 by 4 tile. The effective minimum is still two.
"""

# %% Build disjoint child tiles
from itertools import product


def grid(*shape):
    return tuple(tuple(range(n)) for n in shape)


def root(tile):
    return tuple(axis[0] for axis in tile)


def children(tile, fanout):
    active = [i for i, axis in enumerate(tile) if len(axis) > 1]
    spare = max(0, fanout - len(active))
    for i in active:
        axis = tile[i]
        groups = min(len(axis) - 1, spare + 1)
        spare -= groups - 1
        base, extra = divmod(len(axis) - 1, groups)
        start = 1
        for j in range(groups):
            stop = start + base + (j < extra)
            prefix = tuple(a[:1] for a in tile[:i])
            yield prefix + (axis[start:stop],) + tile[i + 1 :]
            start = stop


tile = grid(2, 4)
pieces = list(children(tile, 1))
points = [root(tile)]
for piece in pieces:
    print("Child rooted at", root(piece), list(product(*piece)))
    points.extend(product(*piece))
assert len(pieces) == 2 and sorted(points) == list(product(*tile))
assert [p[0] for p in children(grid(8), 2)] == [(1, 2, 3, 4), (5, 6, 7)]

# %% [markdown]
"""
## Which ranks need a relay?

[Actor mesh materialization](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/actor_mesh.rs#L1549-L1630) builds a routing domain lazily and caches it in actor-local state. Terminal singleton children become direct destinations of their parent relay. This saves routing nodes while retaining every destination. A direct destination can still live on a different host.

Model each relay as a list of direct destinations and a list of child relays. The four-rank assertion mirrors the example in the Rust source.
"""


# %% Collapse terminal relays and check coverage
def routing(tile, fanout):
    direct, relays = [root(tile)], []
    for child in children(tile, fanout):
        if all(len(axis) == 1 for axis in child):
            direct.append(root(child))
        else:
            relays.append(routing(child, fanout))
    return direct, relays


def walk(node, depth=0):
    direct, relays = node
    yield depth, direct
    for child in relays:
        yield from walk(child, depth + 1)


example = routing(grid(4), 2)
assert list(walk(example)) == [(0, [(0,), (3,)]), (1, [(1,), (2,)])]
for shape in [(1,), (4,), (2, 4), (3, 2, 5)]:
    for cap in (1, 2, 5):
        domain = grid(*shape)
        tree = routing(domain, cap)
        covered = [point for _, direct in walk(tree) for point in direct]
        assert sorted(covered) == list(product(*domain))
    print(shape, "with fanout", cap, "has", len(list(walk(tree))), "relays")

import monarch

core = getattr(monarch, "browser_wasm", None)
if core is not None:
    # Parent indices in row-major rank order, with -1 at the root.
    parents = [-1] * 8

    def edges(tile):
        r, c = root(tile)
        for child in children(tile, 2):
            i, j = root(child)
            parents[4 * i + j] = 4 * r + c
            edges(child)

    edges(grid(2, 4))
    for policy, name in enumerate(("bounded", "block", "bisection")):
        assert core.cast_plan(2, 4, policy, 2) == 8
        route = [core.cast_parent(i) for i in range(8)]
        print("Rust", name, route)
        if policy == 0:
            assert route == parents

# %% [markdown]
"""
## Model the return traffic

For handler messages [CastTree::forward](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_cast/src/cast_actor.rs#L1380-L1422) can split eligible reply ports into proxies. Replies combine as they flow up the tree. Control replies go straight back to the origin. [Multipart messages](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/message.rs#L9) expose embedded port representations to Rust so a relay can rewrite them without unpickling arbitrary Python objects.

Count payload bytes across **relay-to-relay edges only**. Assume one 8-byte value per rank, no compression and an ideal scalar sum per subtree. A rank at depth d contributes 8d bytes if all values are preserved. A scalar sum uses eight bytes per edge. Both cases exclude the origin link, individual actor deliveries, headers, retries and setup. These figures measure logical traffic in a model. They cannot predict physical network bandwidth.
"""

# %% Compare reduction costs as fanout changes
costs = {}
for cap in (2, 4, 8, 16):
    levels = list(walk(routing(grid(64), cap)))
    edges = len(levels) - 1
    batch_bytes = sum(8 * d * len(local) for d, local in levels)
    sum_bytes = 8 * edges
    assert sum_bytes <= batch_bytes
    print(
        "Fanout", cap, "relay edges", edges, "deepest relay", max(d for d, _ in levels)
    )
    costs[f"All · {cap}"] = batch_bytes
    costs[f"Sum · {cap}"] = sum_bytes
print("Bytes", costs)
viz(costs)

# %% [markdown]
"""
## A reducer must survive a change of topology

Taking the mean of child means gives each subtree equal weight even when their sizes differ. Pass a pair of sufficient statistics instead. Integer addition gives an exact associative combine operation here. Floating-point addition can produce different rounding under different groupings.
"""

# %% Break a naive reduction on unequal branches
from statistics import mean

samples = [2, 3, 5, 7, 11, 13, 17, 19]
groups = [samples[:1]] + [
    [samples[i] for i in piece[0]] for piece in children(grid(len(samples)), 2)
]
naive = mean(mean(g) for g in groups)
partials = [(sum(g), len(g)) for g in groups]
weighted = sum(s for s, _ in partials) / sum(n for _, n in partials)
print("Subtree totals and counts", partials)
print("Mean of means", naive, "true mean", weighted)
assert naive != weighted == mean(samples)

# %% [markdown]
"""
## Ordering across overlapping routes

The [cast invariants](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_cast/src/cast_actor.rs#L10-L38) require disjoint coverage and per-destination ordering from one sender. The [sender allocates sequences](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_cast/src/cast_actor.rs#L410) before fanout. Rank 1 can therefore see three messages while its neighbors see two. Fanout can partially fail. There is no global transaction across recipients.

At a lower layer a [network session](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net.rs#L1306) uses numbered messages and acknowledgements. Those numbers concern the transport session. The actor sequence concerns a particular recipient, and the RPC correlation ID matches a request with responses.

Send without awaiting between calls. This exercises the observable ordering rule on the current backend. The browser runs the actors locally and does not send network frames.
"""

# %% Check per-recipient order across a slice
from monarch.actor import Actor, endpoint, this_host


class Journal(Actor):
    def __init__(self):
        self.entries = []

    @endpoint
    def record(self, value):
        self.entries.append(value)
        return tuple(self.entries)


journals = this_host().spawn_procs({"worker": 3}).spawn("journal", Journal)
first = journals.record.call("all")
middle = journals.slice(worker=1).record.call_one("one")
last = journals.record.call("end")
await first
await middle
logs = await last
for worker in range(3):
    entries = logs.item(worker=worker)
    print(worker, entries)
    expected = ("all", "one", "end") if worker == 1 else ("all", "end")
    assert entries == expected
