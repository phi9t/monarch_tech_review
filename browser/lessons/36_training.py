# %% [markdown]
"""
# Distributed training with PyTorch and JAX

Fit a curve on two CPU workers. Each worker keeps its own parameters, differentiates a local loss and applies the same reduced gradient. A separate full-batch model checks every step.

Use **Workers** in a recent desktop Chromium with WebAssembly memory64. The first training cell for each framework downloads its CPU packages and may take a few minutes. Use HTTPS or localhost. The worker reports **published** for Vaso’s locked packages and **local** for archives supplied by the site builder. Run the earlier cells once, then rerun either training cell independently. Local mode and exported Python kernels can read the exercise but cannot launch these browser processes.
"""

# %% Split a regression problem into unequal shards
import asyncio
import math

import monarch
from monarch.actor import Actor, endpoint, this_host

workers = getattr(monarch, "backend", None) == "workers"
if workers:
    from monarch_ml import Model, program

steps, rate = 24, 0.42
xs = [i / 8 for i in range(-8, 9)]
rows = [[x, x * x, 1.0] for x in xs]
labels = [1.5 * x - 0.75 * x * x + 0.25 for x in xs]
split = 9
shards = [list(range(split)), list(range(split, len(rows)))]
assert all(shards) and sorted(i for shard in shards for i in shard) == list(
    range(len(rows))
)
print("Rows per worker", list(map(len, shards)))
if not workers:
    print("Select Workers in the browser notebook to train.")

# %% [markdown]
"""
## Write the model once per framework

Each factory runs inside its worker's separate 64-bit Python interpreter. Keep imports inside the function and pass inputs explicitly. The returned functions close over real tensors. Only the small loss, gradient and parameter values cross back to the actor.

The PyTorch version clears the accumulated gradient before each backward pass. Both models compute the **sum** of squared errors on their own rows.
"""


# %% Differentiate with PyTorch autograd
def torch_model(features, targets):
    import torch

    x, y = torch.tensor(features), torch.tensor(targets)
    w = torch.zeros(x.shape[1], requires_grad=True)

    def gradient():
        w.grad = None
        loss = (x @ w - y).square().sum()
        loss.backward()
        return loss.item(), w.grad.tolist()

    def update(grad, lr):
        with torch.no_grad():
            w.add_(torch.tensor(grad), alpha=-lr)
        return w.tolist()

    return {"gradient": gradient, "update": update}


# %% JIT the JAX loss and its gradient
def jax_model(features, targets):
    import jax
    import jax.numpy as jnp

    x, y = jnp.asarray(features), jnp.asarray(targets)
    w = jnp.zeros(x.shape[1])

    def objective(params, inputs, labels):
        return jnp.square(inputs @ params - labels).sum()

    differentiate = jax.jit(jax.value_and_grad(objective))

    def gradient():
        loss, grad = differentiate(w, x, y)
        return float(loss), grad.tolist()

    def update(grad, lr):
        nonlocal w
        w = w - lr * jnp.asarray(grad)
        return w.tolist()

    return {"gradient": gradient, "update": update}


# %% [markdown]
"""
## Keep the optimizer step on the replicas

Monarch owns the process mesh and actor mailboxes. Each replica holds a handle to a worker-local model. A second actor on rank zero can own a different model in the same interpreter.
"""


# %% Bind a persistent model to each actor
class Replica(Actor):
    @endpoint
    async def setup(self, spec, x, y):
        self.count = len(y)
        self.model = await Model.open(spec, x, y)
        return (
            monarch.worker_id,
            self.model.version,
            self.model.source,
            self.model.commit,
        )

    @endpoint
    async def gradient(self):
        loss, grad = await self.model.call("gradient")
        return self.count, loss, grad

    @endpoint
    async def update(self, grad, lr):
        return await self.model.call("update", grad, lr)

    async def __cleanup__(self, exc):
        if hasattr(self, "model"):
            await self.model.close()


# %% [markdown]
"""
## Reduce on rank zero

The reducer calls its local replica and the peer over a MessageChannel. It waits for **both** replies before broadcasting an update. The reference actor takes a separate step on all 17 examples. It never contributes to the distributed update.

Try averaging the two local means instead. The shorter shard will have too much influence and the reference check should fail on the first step.
"""


# %% Check synchrony and compare against a full batch
class Reducer(Actor):
    @endpoint
    async def step(self, replicas, reference, lr):
        parts = list((await replicas.gradient.call()).values())
        count = sum(n for n, _, _ in parts)
        loss = sum(s for _, s, _ in parts) / count
        grad = [
            sum(column) / count
            for column in zip(*(g for _, _, g in parts), strict=True)
        ]
        weights = list((await replicas.update.call(grad, lr)).values())
        assert len(weights) == len(parts) == 2 and weights[0] == weights[1]

        n, total, dense = await reference.gradient.call_one()
        assert count == n
        dense_grad = [g / n for g in dense]
        dense_w = await reference.update.call_one(dense_grad, lr)
        actual = [loss, *grad, *weights[0]]
        expected = [total / n, *dense_grad, *dense_w]
        assert all(math.isfinite(x) for x in actual + expected)
        error = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
        assert error < 2e-5, (actual, expected)
        return loss, weights[0], error


# %% Start a fresh pair of processes and release them on exit
async def train(framework, factory):
    if not workers:
        print("Select Workers in the browser notebook to train.")
        return
    spec = program(framework, factory)
    pool = this_host().spawn_procs({"replica": 2})
    try:
        replicas = pool.spawn("train", Replica)
        root = pool.slice(replica=0)
        reference = root.spawn("reference", Replica)
        reducer = root.spawn("reducer", Reducer)

        async def place(rank, indices):
            replica = replicas.slice(replica=rank)
            return await replica.setup.call_one(
                spec, [rows[i] for i in indices], [labels[i] for i in indices]
            )

        info = await asyncio.gather(*(place(i, ids) for i, ids in enumerate(shards)))
        pids = [item[0] for item in info]
        assert len(set(pids)) == 2 and min(pids) > 0
        assert info[0][1:] == info[1][1:]
        _, version, source, commit = info[0]
        print(framework, version, "· workers", pids, "· Vaso", commit[:8], source)
        assert await reference.setup.call_one(spec, rows, labels) == info[0]

        history = []
        for _ in range(steps):
            history.append(await reducer.step.call_one(replicas, reference, rate))
        losses = [step[0] for step in history]
        assert losses[-1] < losses[0]
        print(
            f"{steps} updates · mean loss before step 1 and {steps}:",
            f"{losses[0]:.6f} → {losses[-1]:.6f}",
        )
        print("Final coefficients", history[-1][1])
        print("Max full-batch error", max(step[2] for step in history))
        viz(
            {
                f"Step {i + 1}": loss
                for i, loss in enumerate(losses)
                if i % 4 == 0 or i == steps - 1
            }
        )
        return history
    finally:
        await pool.stop()


# %% [markdown]
"""
## Run both frameworks

The plots show pre-update mean squared error. Expand **Rust / Wasm** and inspect the message trace for each run. The two meshes run sequentially to release the first framework's memory before loading the second.
"""

# %% Train with PyTorch
torch_history = await train("torch", torch_model)

# %% Train with JAX
jax_history = await train("jax", jax_model)

# %% Compare every loss and parameter
if workers:
    gap = max(
        abs(a - b)
        for (pt, w, _), (jx, v, _) in zip(torch_history, jax_history, strict=True)
        for a, b in zip([pt, *w], [jx, *v], strict=True)
    )
    assert gap < 2e-5, gap
    print("PyTorch and JAX agree across", steps, "updates · max difference", gap)
    print("Target coefficients", [1.5, -0.75, 0.25])
