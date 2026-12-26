# %% [markdown]
"""
# Capstone · Did the trainer commit?

At training step 810, three rollout workers report success. One loaded yesterday's policy. After the batch is repaired, the controller loses the trainer's acknowledgement. Can we resume without skipping examples or applying the gradient twice?

Run a small Bernoulli policy on an actor mesh, trace the bad contribution, replay one shard and recover a learner from its saved state. The calls and gradient arithmetic run here. The lost reply is a controlled omission at the application boundary. A Python dictionary stands in for transactional storage.
"""

# %% Generate an uneven rollout batch and record receipts
from math import exp, isclose

from monarch.actor import Actor, current_rank, endpoint, this_host


class Sampler(Actor):
    def __init__(self, versions, examples):
        self.rank = current_rank().rank
        self.version = versions[self.rank]
        self.examples = examples[self.rank]

    @endpoint
    def collect(self, attempt):
        return {
            "attempt": attempt,
            "shard": self.rank,
            "policy": self.version,
            "samples": self.examples,
        }

    @endpoint
    def reload(self, version):
        self.version = version
        return self.version


# Deterministic replay tape. Each example is (trajectory ID, action, advantage).
tape = {
    0: [("a", 1, 2.0)],
    1: [("b", 0, -1.0), ("c", 1, 0.5)],
    2: [("d", 1, 0.5), ("e", 0, -0.5), ("f", 1, 1.0), ("g", 0, -1.5)],
}
policy, weight = 810, 0.0
versions = {0: policy, 1: policy - 1, 2: policy}


async def collect(versions, tape):
    pool = this_host().spawn_procs({"shard": len(tape)})
    try:
        samplers = pool.spawn("samplers", Sampler, versions, tape)
        replies = await samplers.collect.call("initial")
        return {p["shard"]: value for p, value in replies.items()}
    finally:
        await pool.stop()


batch = await collect(versions, tape)
print("Policy read by shard", {i: item["policy"] for i, item in batch.items()})
assert set(batch) == set(tape)

# %% [markdown]
"""
## Separate transport success from data validity

A completed handler can return stale data. The application receipts above carry a logical attempt, policy version and shard. They form a minimal application trace. In a native run, associate them with receiver IDs through structured logs and `events.message_id`. Use `messages.correlation_id` to find the rest of the same fan-out.

The sampler reads from a fixed replay tape so the calculation is reproducible. In production, generate fresh trajectories under the loaded policy and record the actual checkpoint identity. Changing a stale batch's label would silently introduce off-policy samples.
"""


# %% Decide which contributions have to be regenerated
def audit(records, manifest, required):
    problems = {}
    for i, expected in manifest.items():
        row = records.get(i)
        if row is None or row["shard"] != i:
            problems[i] = "missing or misrouted"
        elif row["policy"] != required:
            problems[i] = "stale policy"
        elif [x[0] for x in row["samples"]] != [x[0] for x in expected]:
            problems[i] = "wrong trajectories"
    for i in records.keys() - manifest.keys():
        problems[i] = "unexpected shard"
    return problems


issues = audit(batch, tape, policy)
print("Reject the batch. Repair", issues)
assert issues == {1: "stale policy"}
assert audit({0: batch[0]}, tape, policy)[2] == "missing or misrouted"

# %% [markdown]
"""
## Limit the retry to the suspect coordinate

Reconnect to a replacement pool and address only the flagged slice. The actor sets the version after a simulated reload. A real loader would verify checkpoint contents before acknowledging the change. Keep the original accepted samples. This strategy assumes the rollouts are independently reproducible and no collective is waiting on the discarded worker.
"""


# %% Replay the selected coordinate and check the complete manifest
async def repair(records, suspects):
    updated = records.copy()
    pool = this_host().spawn_procs({"shard": len(tape)})
    try:
        workers = pool.spawn("replacement", Sampler, versions, tape)
        for rank in suspects:
            one = workers.slice(shard=rank)
            loaded = await one.reload.call_one(policy)
            assert loaded == policy
            updated[rank] = await one.collect.call_one("repair")
    finally:
        await pool.stop()
    return updated


valid = await repair(batch, issues)
assert not audit(valid, tape, policy)
ids = [id_ for row in valid.values() for id_, _, _ in row["samples"]]
assert len(ids) == len(set(ids))
print("Source by shard", {k: r["attempt"] for k, r in valid.items()})

# %% [markdown]
"""
## Check the reduction before committing

Let the probability of action one be `sigmoid(w)`. For a fixed advantage, the derivative of the negative advantage-weighted log probability is `(sigmoid(w) - action) * advantage`. We want the mean over trajectories. The ranks returned unequal counts. An unweighted mean of each rank's mean gives the smallest shard too much influence.
"""

# %% Compare two reductions against a numerical gradient
from math import log

p = 1 / (1 + exp(-weight))
parts = {i: [(p - a) * adv for _, a, adv in row["samples"]] for i, row in valid.items()}
naive = sum(sum(v) / len(v) for v in parts.values()) / len(parts)
gradient = sum(map(sum, parts.values())) / sum(map(len, parts.values()))


def loss(w):
    prob = 1 / (1 + exp(-w))
    terms = [
        -adv * log(prob if a else 1 - prob)
        for row in tape.values()
        for _, a, adv in row
    ]
    return sum(terms) / len(terms)


eps = 1e-5
reference = (loss(weight + eps) - loss(weight - eps)) / (2 * eps)
print(
    f"Rank mean {naive:.6f} · sample mean {gradient:.6f} · finite difference {reference:.6f}"
)
assert isclose(gradient, reference, abs_tol=1e-8)
assert not isclose(naive, reference)

# %% [markdown]
"""
## Lose the acknowledgement after the write

A native `Future.get(timeout=...)` on an ordinary endpoint can time out while the operation continues. Keep the original future if possible. Query the committed state before retrying. The behavior of a `@returns_future` body driven by `get` differs. See [timeout semantics](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/future.py#L137-L151).

The learner records the request key, payload, resulting version and weight together. It checks the recorded request **before** rejecting a stale base version. The controller deliberately ignores the first successful reply and saves only an independent snapshot. This creates the same uncertainty for recovery logic without interrupting the runtime.
"""


# %% Commit once and discard the normal acknowledgement
class Learner(Actor):
    def __init__(self, checkpoint):
        self.state = checkpoint

    @endpoint
    def apply(self, key, payload):
        state = self.state
        prior = state["ledger"].get(key)
        if prior is not None:
            return "duplicate" if prior == payload else "conflict"
        base, grad, rate = payload
        if base != state["version"]:
            return "stale"
        self.state = {
            "version": base + 1,
            "weight": state["weight"] - rate * grad,
            "ledger": {**state["ledger"], key: payload},
        }
        return "committed"

    @endpoint
    def snapshot(self):
        return self.state


start = {"version": policy, "weight": weight, "ledger": {}}
key = ("run-7", policy, tuple(sorted(ids)))
payload = (policy, gradient, 0.25)
pool = this_host().spawn_procs({"learner": 1})
try:
    trainer = pool.spawn("trainer", Learner, start)
    await trainer.apply.call_one(key, payload)
    saved = await trainer.snapshot.call_one()
finally:
    await pool.stop()
print("Observed version after uncertain reply", saved["version"])
assert saved["version"] == policy + 1
assert saved["ledger"][key] == payload

# %% [markdown]
"""
## Prove the recovered state

Reconstruct the learner on a new process. Try the same update twice, then reuse the key with a different gradient and send the old version under a new key. Which attempts should change the model?
"""

# %% Recover, reject conflicting writes and verify the final objective
pool = this_host().spawn_procs({"learner": 1})
try:
    trainer = pool.spawn("restored", Learner, saved)
    attempts = [
        (key, payload),
        (key, payload),
        (key, (policy, -gradient, 0.25)),
        ("new", payload),
    ]
    decisions = [await trainer.apply.call_one(k, body) for k, body in attempts]
    final = await trainer.snapshot.call_one()
finally:
    await pool.stop()
print("Recovery decisions", decisions)
assert decisions == ["duplicate", "duplicate", "conflict", "stale"]
assert final == saved and len(final["ledger"]) == 1
assert isclose(final["weight"], weight - payload[2] * reference, abs_tol=1e-8)
assert loss(final["weight"]) < loss(weight)
print("Ready for policy", final["version"], "· weight", round(final["weight"], 6))
viz({"loss before": loss(weight), "loss after": loss(final["weight"])})

# %% [markdown]
"""
The terminal check verifies one update against an independent numerical derivative. It cannot prove durability. For actual training, persist the optimizer, model, policy generation, RNG state, input cursor and replay ledger under one committed checkpoint manifest. Fence the old learner before enabling the replacement. With concurrent writers, a Python assignment cannot substitute for an atomic conditional write in shared storage.

Follow [endpoint dispatch](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/endpoint.py#L84-L134), [ValueMesh coordinates](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L1248-L1268) and [actor shutdown](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2379-L2408). Try moving the ledger lookup below the version check. The final weight can stay correct while the retry contract breaks.
"""
