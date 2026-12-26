# %% [markdown]
"""
# When can a gradient leave the compute stream?

A gradient can be reduced as soon as its last contribution arrives. Waiting for the entire backward pass leaves the communication stream idle. Starting too early can corrupt storage that another operation still needs.

The native `grad_generator` can expose gradients incrementally and restore the mesh and stream context for backward work. Here we compute a derivative explicitly, verify it, then schedule three modeled gradient transfers. All times are input parameters in milliseconds.
"""

# %% Differentiate two unequal shards
samples = [[(1, 2), (2, 4), (4, 7)], [(3, 5)]]
w = 1.3


def mean_loss(weight):
    errors = [(weight * x - y) ** 2 for shard in samples for x, y in shard]
    return sum(errors) / (2 * len(errors))


def local_gradient(shard):
    return sum((w * x - y) * x for x, y in shard), len(shard)


parts = list(map(local_gradient, samples))
grad = sum(g for g, n in parts) / sum(n for g, n in parts)
biased = sum(g / n for g, n in parts) / len(parts)
h = 1e-5
numeric = (mean_loss(w + h) - mean_loss(w - h)) / (2 * h)
print(
    f"Weighted {grad:.5f}    finite difference {numeric:.5f}    mean of means {biased:.5f}"
)
assert abs(grad - numeric) < 1e-7 and abs(grad - biased) > 1e-3

# %% [markdown]
"""
## Establish an order across streams

In the native stream API, `alias, handle = comm.borrow(t, mutable=True)` allows writes through the borrowed alias. The original stream loses access until `handle.drop()` inserts a dependency back to it. A read-only borrow allows reads on both sides and forbids writes. Dropping a borrow orders device work. It need not block the controller until the operation finishes.

This small ownership checker represents one outstanding borrow. Flip the mode to see which accesses become unsafe.
"""


# %% Enumerate allowed accesses
def allowed(mode, owner, write):
    if mode == "returned":
        return owner
    if mode == "mutable":
        return not owner
    return not write


for mode in ("read-only", "mutable", "returned"):
    accesses = [
        f"{who} {op}"
        for who in ("home", "comm")
        for op in ("read", "write")
        if allowed(mode, who == "home", op == "write")
    ]
    print(mode.ljust(10), " · ".join(accesses))
assert not allowed("mutable", True, False)
assert not allowed("read-only", False, True)

# %% [markdown]
"""
## Locate the critical path

Backward produces gradients in output-to-input order. Our two streams each run one operation at a time. For a mutable reduction, the communication stream waits for the gradient. Returning storage to the home stream too soon can force the **next unrelated layer** to wait for the reduction. Delaying those return dependencies is safe here because each layer owns distinct storage.

The model assumes identical rank order and readiness on all ranks. On a real collective the last participant can move the start time. Native Monarch also provides `Simulator` for studying stream schedules without measuring a GPU.
"""

# %% Schedule three layers and compare strategies
layers = [("head", 3, 4), ("block", 6, 5), ("embed", 4, 3)]


def schedule(strategy, delay=None):
    compute = 0
    comm = 0
    trace = []
    for layer, backward, reduction in layers:
        compute += backward
        ready = max(compute, (delay or {}).get(layer, 0))
        launch = sum(b for _, b, _ in layers) if strategy == "serial" else 0
        start = max(ready, comm, launch)
        comm = start + reduction
        trace.append((layer, compute, start, comm))
        if strategy == "return now":
            compute = comm
    return max(compute, comm), trace


times = {s: schedule(s)[0] for s in ("serial", "return now", "overlap")}
print("Modeled step time (ms)")
viz(times)
for layer, ready, start, end in schedule("overlap")[1]:
    print(f"{layer:6}    grad ready {ready:2}    reduce [{start}, {end})")

# %% Find the price of a late rank
base, rows = schedule("overlap")
delayed, late_rows = schedule("overlap", {"block": 14})
print("Trace after delaying one rank", late_rows)
print(f"Additional time {delayed - base} ms")
bounds = [
    sum(b for _, b, _ in layers) + layers[-1][2],
    layers[0][1] + sum(r for _, _, r in layers),
]
print("Simple lower bound", max(bounds), "ms")
assert max(bounds) <= base <= times["serial"] and delayed >= base

# %% Check a buffer reuse deadline
reuse = 7
returned = late_rows[1][-1]
print("Can reuse block at", reuse, "ms?", reuse >= returned)
print("Required wait", max(0, returned - reuse), "ms")
print("Earliest safe update for all weights", max(row[-1] for row in late_rows), "ms")

# %% [markdown]
"""
## A boundary worth testing

Replacing distinct buffers with one flat bucket changes the hazard. If two views overlap, a return dependency on the first view can become necessary before the next backward write. In a real trace compare the final gradient producer, the enqueue of the reduction and the last stream dependency that delays the optimizer. Controller submission time alone cannot identify that dependency.
"""
