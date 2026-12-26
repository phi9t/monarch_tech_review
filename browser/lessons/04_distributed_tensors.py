# %% [markdown]
"""
# Distributed tensors

Split a matrix multiplication over two mesh dimensions. Data-parallel ranks own rows. Tensor-parallel ranks split the input features. Each actor runs a NumPy kernel on its local shard. Which dimension needs a sum?
"""

# %% Place the shards
import numpy as np
from monarch.actor import Actor, current_rank, endpoint, this_host

X = [[1, 2, 3, 4], [2, 1, 0, 3], [3, 1, 1, 0], [0, 2, 2, 1]]
w = [1, 3, -2, 4]
dp, tp = 2, 2


class Shard(Actor):
    def __init__(self, X, w, dp, tp):
        p = current_rank()
        self.rows = list(range(p["dp"], len(X), dp))
        cols = range(p["tp"], len(w), tp)
        self.x = X[np.ix_(self.rows, list(cols))]
        self.w = w[list(cols)]

    @endpoint
    def matvec(self):
        return list(zip(self.rows, (self.x @ self.w).tolist(), strict=True))


if "mesh" in globals():
    await mesh.stop()
mesh = this_host().spawn_procs({"dp": dp, "tp": tp})
shards = mesh.spawn("shards", Shard, np.asarray(X), np.asarray(w), dp, tp)
partials = await shards.matvec.call()
for p, pairs in partials.items():
    print(dict(p), "→", pairs)

# %% [markdown]
"""
## Reduce over features

Fix one `dp` coordinate and add the partial dot products across `tp`. A real all-reduce leaves each participant with the same answer. We compute the sum explicitly at the controller to make every contribution visible. Try `tp = 3` for an uneven split.
"""
# %% Reconstruct the output vector
out = [0] * len(X)
for d in range(dp):
    group = partials.slice(dp=d)
    for pairs in group.values():
        for i, value in pairs:
            out[i] += value
reference = [sum(a * b for a, b in zip(row, w)) for row in X]
print("Distributed", out)
print("Local      ", reference)
assert out == reference
viz({f"Row {i}": y for i, y in enumerate(out)})

# %% [markdown]
"""
## Separate a layout change from a transfer

Flattening a mesh changes its address space. It does not reshuffle tensor storage. Check the rank order and choose a single partial to inspect. Native Monarch uses `mesh.activate()` to dispatch PyTorch operations and `monarch.inspect` to materialize a remote result. Here each rank slices a copy of the inputs before computing. Chapter 35 sends only each rank's assigned rows and uses NumPy’s operator dispatch.
"""
# %% Inspect one result
flat = partials.flatten("rank")
for point, data in flat.items():
    print(dict(point), data)
print("Origin", partials.item(dp=0, tp=0))

# %% [markdown]
"""
## Find a memory limit safely

Double the batch size until the largest activation shard exceeds a budget. This is an arithmetic model of one FP32 activation. Gradients, optimizer state, workspaces and allocator fragmentation would lower a real limit.
"""
# %% Estimate a per-rank batch ceiling
from math import ceil

budget = 64 * 1024**2
features = 4096
batch_size = 1
while ceil(batch_size / dp) * ceil(features / tp) * 4 <= budget:
    batch_size *= 2
print("Largest fitting power of two", batch_size // 2)
print("First over budget", batch_size)
