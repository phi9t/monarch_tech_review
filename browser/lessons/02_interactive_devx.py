# %% [markdown]
"""
# Interactive distributed jobs

Hold a mesh open while you change the training step. The workers remember how often they ran. The controller can spot a bad partition without resubmitting the job.
"""

# %% Map ranks to data
from monarch.actor import Actor, current_rank, current_size, endpoint, this_host

world = 3
samples = [1, 2, 3, 4, 5, 6, 7, 8]


class Replica(Actor):
    def __init__(self):
        self.rank = current_rank()["dp"]
        self.size = current_size()["dp"]
        self.calls = 0

    @endpoint
    def step(self, xs, weight):
        self.calls += 1
        shard = xs[self.rank :: self.size]
        # Target y = 2x. Loss per item is (wx − y)² / 2.
        grad = sum((weight * x - 2 * x) * x for x in shard)
        return self.rank, self.calls, shard, grad


host = this_host()
pool = host.spawn_procs({"dp": world})
replicas = pool.spawn("train", Replica)
batch = await replicas.step.call(samples, 0.0)
for rank, count, xs, grad in batch.values():
    print(f"rank {rank} · shard {xs} · gradient sum {grad}")

# %% [markdown]
"""
## Find the reduction bug

This is single-program, multiple-data execution. Each rank runs identical code on a different shard. Eight examples divided over three ranks produce unequal batch sizes. Averaging three local means now gives the smaller shard disproportionate influence. Compare both reductions to a single-controller calculation, then try nine examples.
"""
# %% Compare two gradient reductions
parts = list(batch.values())
local_means = [g / len(xs) for _, _, xs, g in parts if xs]
equal_rank = sum(local_means) / len(local_means)
weighted = sum(g for _, _, _, g in parts) / len(samples)
reference = sum(-2 * x * x for x in samples) / len(samples)
viz(
    {
        "Equal ranks": abs(equal_rank),
        "Weighted": abs(weighted),
        "Reference": abs(reference),
    }
)
print("Signed gradients", equal_rank, weighted, reference)
assert abs(weighted - reference) < 1e-9

# %% [markdown]
"""
## Reuse the workers

Change the learning rate and rerun this cell. The parameter starts at zero each time. The actors keep counting. With a sufficiently large step, even a correct reduction will diverge.
"""
# %% Train a one-parameter model
lr = 0.03
w = 0.0
for step in range(6):
    rows = list((await replicas.step.call(samples, w)).values())
    w -= lr * sum(row[3] for row in rows) / len(samples)
    print(f"step {step} · calls per worker {rows[0][1]} · w = {w:.6f}")

# %% [markdown]
"""
## How this maps to torchrun

In the native notebook, `SPMDActor` prepares the rendezvous address and rank environment for `train.py`. A persistent job lets you launch another experiment on the same allocation. Here the controller performs an explicit Python reduction. In DDP, the gradient collective runs in the workers. Inspect just one replica to check the assignment before scaling out.
"""
# %% Probe one rank
selected = world - 1
print(await replicas.slice(dp=selected).step.call_one(samples, w))
