# %% [markdown]
"""
# What runs when you write x.add_(1)?

There are two questions behind an expression on a distributed tensor. What **shape, dtype and aliases** should the controller return to Python? Which **worker values** must exist before the operator can run? In Monarch's tensor engine, an active device mesh changes Torch dispatch. A fake execution can answer the first question while a command with remote references answers the second.

Build a tiny dispatcher for one vector per shard. These are Python lists on actors. This exercise separates shape inference, ordering and value retrieval without loading PyTorch into WebAssembly.
"""

# %% Infer a result without reading the shards
shape = (4,)
commands = []
metadata = {"x": shape}
last_write = {"x": "input"}


def record(op, src, dst, scalar):
    if op not in ("mul", "add_") or (src == dst) != (op == "add_"):
        raise ValueError("Only add_ can reuse storage in this subset")
    output = metadata[src]
    commands.append((op, src, dst, scalar))
    print(f"{len(commands)}. {dst} ← {op}({src}, {scalar}) after {last_write[src]}")
    metadata[dst] = output
    last_write[dst] = len(commands)


record("mul", "x", "y", 2)
record("add_", "x", "x", 1)
record("mul", "x", "z", 2)
print("Controller metadata", metadata)

# %% [markdown]
"""
## Send references and commands

Each actor owns its own array storage. An in-place update changes the object behind a handle. A previously computed product has independent storage. The little graph above records the last writer. The worker executes the commands in order, which also protects earlier readers from later writes. Try moving the second command to the front in the next cell.

Native dispatch handles nested outputs, special operators and mutation tracking. It can group sends within a coalescing scope. An operation that needs to read a remote value would break this separation, so native fetches are disallowed during coalescing.
"""

# %% Run one batch per rank
from monarch.actor import Actor, current_rank, endpoint, this_host


class VectorStore(Actor):
    def __init__(self, width):
        start = current_rank()["tp"] * width
        self.data = {"x": list(range(start, start + width))}

    @endpoint
    def apply(self, batch):
        for op, src, dst, k in batch:
            x = self.data[src]
            if op == "mul":
                self.data[dst] = [v * k for v in x]
            elif op == "add_":
                x[:] = [v + k for v in x]
            else:
                raise KeyError(op)
        return {key: (len(value),) for key, value in self.data.items()}

    @endpoint
    def fetch(self, key):
        return self.data[key]


stores = this_host().spawn_procs({"tp": 3})
shards = stores.spawn("dispatch", VectorStore, shape[0])
reports = await shards.apply.call(commands)
assert all(report == metadata for report in reports.values())
print("Shapes agree on all ranks. No element values returned yet.")

# %% Fetch exactly one shard
chosen = 1
shard = shards.slice(tp=chosen)
before = await shard.fetch.call_one("y")
after = await shard.fetch.call_one("z")
print("2x before mutation", before)
print("2x after mutation ", after)
assert all(b + 2 == a for b, a in zip(before, after, strict=True))

# %% [markdown]
"""
## What would a metadata check miss?

Move the mutation before the first product. The shape check still passes. The numerical oracle fails. This is a write-after-read hazard. Resolving the latest producer of each input alone cannot prevent it.

In native code, `fetch_shard` defaults to the origin when no coordinate is supplied. One shard can be enough for a scalar replicated by a reduction. A partitioned tensor requires explicit reconstruction.
"""

# %% Prove that shapes alone miss a bug
bad = [commands[1], commands[0], commands[2]]
fresh = stores.spawn("reordered", VectorStore, shape[0])
report = await fresh.apply.call(bad)
corrupt = await fresh.slice(tp=chosen).fetch.call_one("y")
print("Same metadata", report.slice(tp=chosen).item() == metadata)
print("Reordered product", corrupt, "expected", before)
assert report.slice(tp=chosen).item() == metadata and corrupt != before

# %% Check the entire partition
pieces = await shards.fetch.call("z")
flat = [v for part in pieces.values() for v in part]
assert flat == [2 * (i + 1) for i in range(len(flat))]
print("Logical FP32 payload in bytes, excluding framing and serialization")
viz({"One rank": len(after) * 4, "All ranks": len(flat) * 4})
await stores.stop()
