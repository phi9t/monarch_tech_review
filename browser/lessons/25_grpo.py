# %% [markdown]
"""
# Audit a GRPO update across actors

A rollout crosses several boundaries before it becomes a weight update. Which policy sampled the action? Which other responses shared its prompt? Did a replay step recompute the old log probability? A wrong answer to any of these can change the gradient without changing a single shape.

Monarch's actor example splits generation, scoring, replay and learning. Its actor–tensor engine example keeps tensor operations within an activated mesh in one actor. Here two scorer actors produce deterministic groups, then we differentiate a two-action version of the clipped objective by hand. The inputs are a fixed fixture so reruns can expose small numerical discrepancies.
"""

# %% Preserve the sampling policy in the rollout
from math import exp, log
from statistics import mean, stdev

from monarch.actor import Actor, current_rank, endpoint, this_host


def probability(theta):
    return 1 / (1 + exp(-theta))


class Group(Actor):
    def __init__(self):
        self.prompt = current_rank()["prompt"]

    @endpoint
    def score(self, version, old_theta):
        actions = [[1, 0, 1, 1], [0, 0, 1, 0]][self.prompt]
        rewards = [[1, 0, 1, 0], [1, 1, 0, 1]][self.prompt]
        p = probability(old_theta)
        logps = [log(p if a else 1 - p) for a in actions]
        return version, actions, rewards, logps


procs = this_host().spawn_procs({"prompt": 2})
scorers = procs.spawn("groups", Group)
batch = list((await scorers.score.call(7, 0.0)).values())
for row in batch:
    print(row)

# %% [markdown]
"""
## Remove prompt difficulty

The pinned tensor-engine example subtracts each group's mean reward before a second normalization across all centered samples, using sample standard deviation and a small epsilon. This differs from scaling each group independently. Try multiplying the second group's rewards by ten. A group with identical rewards provides zero relative signal.
"""

# %% Build the training records
centered = [r - mean(rewards) for _, _, rewards, _ in batch for r in rewards]
scale = stdev(centered) + 1e-8
advantages = [(v - mean(centered)) / scale for v in centered]
samples = [
    (a, lp)
    for _, actions, _, logps in batch
    for a, lp in zip(actions, logps, strict=True)
]
print("Group-centered rewards", centered)
print("Advantages", [round(x, 3) for x in advantages])
assert abs(sum(advantages)) < 1e-8

# %% [markdown]
"""
## Which terms have a gradient?

For action `a` and probability `p = sigmoid(θ)` the score is `a − p`. The derivative of the importance ratio is therefore `ratio × (a − p)`. Clipping stops a favorable increase when the advantage is positive and the ratio exceeds the upper bound. For a negative advantage it stops a favorable decrease below the lower bound. The other direction still contributes.

Use the full Bernoulli KL to a fixed reference. Differentiating `KL(p || q)` with respect to the current logit gives `p(1 − p)(θ − θ_ref)`. Keep the reference fixed while perturbing θ.
"""


# %% Compute the objective and analytic derivative
def objective(theta, records=samples, ref=-0.2, eps=0.2, beta=0.1):
    p, q = probability(theta), probability(ref)
    losses, derivatives = [], []
    masked = 0
    for (a, old_logp), adv in zip(records, advantages, strict=True):
        ratio = exp(log(p if a else 1 - p) - old_logp)
        raw = ratio * adv
        clipped = max(1 - eps, min(1 + eps, ratio)) * adv
        losses.append(-min(raw, clipped))
        masked += clipped < raw
        derivatives.append(0 if clipped < raw else -raw * (a - p))
    kl = p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))
    return (
        mean(losses) + beta * kl,
        mean(derivatives) + beta * p * (1 - p) * (theta - ref),
        masked,
    )


for theta in (-0.9, 0.0, 0.6):
    print("θ", theta, "→ loss, derivative, masked", objective(theta))

# %% Verify on both sides of clipping
h = 1e-5
for theta in (-0.9, 0.0, 0.6):
    analytic = objective(theta)[1]
    numeric = (objective(theta + h)[0] - objective(theta - h)[0]) / (2 * h)
    print(f"θ={theta:4.1f}  analytic {analytic:+.7f}  numeric {numeric:+.7f}")
    assert abs(analytic - numeric) < 1e-8

# %% [markdown]
"""
## Catch a stale-policy bug

Replace the logged behavior probability with the current probability just once. The ratio becomes one at the evaluation point and the clipping mask disappears. A worker that has dropped the original metadata cannot reconstruct it from the current model.
"""

# %% Compare the correct and corrupted updates
theta = 0.6
p = probability(theta)
rebuilt = [(a, log(p if a else 1 - p)) for a, _ in samples]
loss, grad, masked = objective(theta)
wrong = objective(theta, rebuilt)
print("True vs recomputed mask", masked, wrong[2])
viz({"True gradient": grad, "Rebuilt old": wrong[1]})
assert masked > 0 and wrong[2] == 0 and abs(grad - wrong[1]) > 0.01


# %% Admit a version, step once, and fence old rollouts
def admit(batch, current, max_lag=1):
    versions = {version for version, *_ in batch}
    return len(versions) == 1 and 0 <= current - min(versions) <= max_lag


assert admit(batch, 8) and not admit(batch, 9)
new_theta = theta - 0.1 * grad
print("Loss", loss, "→", objective(new_theta)[0])
assert objective(new_theta)[0] < loss
await procs.stop()

# %% [markdown]
"""
A finite-difference check validates the derivative of the function you supplied. It cannot catch a bad replay record when both calculations use the same wrong record. Keep the version check and the gradient check separate. A real learner also needs a token mask, a reduction convention for unequal lengths and a policy for rollouts in flight when a snapshot changes.
"""
