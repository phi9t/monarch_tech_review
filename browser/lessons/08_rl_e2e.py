# %% [markdown]
"""
# Train a policy with actors

Will a generator learn when to make a second tool call? Train a small categorical policy on the repository's Zorplex tasks. Run it once with a barrier and once with generation overlapping the previous batch's update. Both runs start from the same weights and random seeds.

Here the model chooses a tool strategy for each question type. The native notebook learns token probabilities in a language model. Both need sampled actions, rewards and the version of the policy that generated each action.
"""

# %% Define the action space and the reward
import asyncio
from math import exp
from random import Random
from statistics import mean

from monarch.actor import Actor, current_rank, endpoint, this_host, this_proc

from zorplex_rl import get_spec

tasks = ("simple", "compositional")
actions = ("guess zero", "one lookup", "add two")


def episode(spec, task, action):
    words = task.metadata.get("words") or [task.metadata["word"]]
    requested = (words * 2)[:action]
    text = "".join(f"LOOKUP[{word}]\n" for word in requested)
    answer = sum(spec.execute_tool(c) for c in spec.parse_tool_calls(text))
    text += f"[ANSWER] {answer}"
    result = spec.evaluate(task, text)
    reward = float(result.is_correct) + 0.2 * ("[ANSWER]" in text)
    reward -= 0.1 * max(0, len(result.tool_calls) - 2)
    return reward, text


example = get_spec("compositional")
question = example.generate_task()
print(question.question)
for i, label in enumerate(actions):
    reward, response = episode(example, question, i)
    print(f"{label:12} {reward:.1f}   {' '.join(response.split())}")

# %% [markdown]
"""
## Record the probability used to sample

A generator receives an immutable snapshot of the current policy. It samples one action and stores the behavior probability alongside the reward. Replay keeps batches in a FIFO queue. The actual inputs are Python values small enough to send in the actor message.
"""

# %% Implement the generator and replay actors
from collections import deque


class Generator(Actor):
    def __init__(self):
        rank = current_rank()["worker"]
        self.rng = Random(71 + rank)
        self.specs = [get_spec(name, seed=42 + rank) for name in tasks]
        self.step = rank

    @endpoint
    async def sample(self, snapshot):
        version, policy = snapshot
        context = self.step % len(tasks)
        self.step += 1
        p = policy[context]
        action = self.rng.choices(range(len(p)), weights=p)[0]
        spec = self.specs[context]
        task = spec.generate_task()
        reward, _ = episode(spec, task, action)
        return context, action, reward, version, p[action]


class Replay(Actor):
    def __init__(self):
        self.batches = deque()

    @endpoint
    def push(self, batch):
        self.batches.append(batch)

    @endpoint
    def pop(self):
        return self.batches.popleft()


print("Sample fields    context, action, reward, version, behavior probability")

# %% [markdown]
"""
## Differentiate the policy

For a sampled action a, the log-probability gradient is one_hot(a) minus the current probabilities. Multiply by reward minus a fixed baseline and take an ascent step. This one-decision task allows an exact importance ratio of current to behavior probability, as long as both policies have full support. Try disabling the correction.
"""


# %% Train from a frozen batch
def softmax(row):
    weights = [exp(x - max(row)) for x in row]
    return tuple(x / sum(weights) for x in weights)


class Trainer(Actor):
    def __init__(self, rate, correct):
        self.version = 0
        self.logits = [[0.0] * len(actions) for _ in tasks]
        self.rate = rate
        self.correct = correct

    @endpoint
    def snapshot(self):
        return self.version, tuple(softmax(row) for row in self.logits)

    @endpoint
    def update(self, batch):
        probs = [softmax(row) for row in self.logits]
        lag = []
        for context, action, reward, version, behavior in batch:
            p = probs[context]
            lag.append(self.version - version)
            ratio = p[action] / behavior if self.correct else 1.0
            scale = self.rate * ratio * (reward - 0.7) / len(batch)
            for j in range(len(actions)):
                self.logits[context][j] += scale * ((action == j) - p[j])
        self.version += 1
        return mean(row[2] for row in batch), mean(lag)


print("Initial action probabilities", softmax([0.0] * len(actions)))

# %% [markdown]
"""
## Compare two schedules

The pipelined loop requests the next batch using the last published snapshot **before** updating the trainer. The barrier loop takes a fresh snapshot **after** every update. Both consume every batch once. The pipeline is bounded to one batch ahead and still waits for all ranks inside a batch. The fully asynchronous native example allows independent generator progress.
"""


# %% Wire the actors together
async def run(mode, steps=32, rate=1.5, correct=True):
    procs = this_host().spawn_procs({"worker": 4})
    generators = procs.spawn(f"{mode}_generators", Generator)
    trainer = this_proc().spawn(f"{mode}_trainer", Trainer, rate, correct)
    replay = this_proc().spawn(f"{mode}_replay", Replay)

    async def generate(snapshot):
        rows = await generators.sample.call(snapshot)
        await replay.push.call_one(list(rows.values()))

    snapshot = await trainer.snapshot.call_one()
    await generate(snapshot)
    history = []
    for step in range(steps):
        batch = await replay.pop.call_one()
        if mode == "pipeline" and step + 1 < steps:
            update, _ = await asyncio.gather(
                trainer.update.call_one(batch), generate(snapshot)
            )
        else:
            update = await trainer.update.call_one(batch)
        history.append(update)
        snapshot = await trainer.snapshot.call_one()
        if mode == "barrier" and step + 1 < steps:
            await generate(snapshot)
    return snapshot[1], history


runs = {}
for mode in ("barrier", "pipeline"):
    policy, history = await run(mode)
    runs[mode] = policy
    rewards, lags = zip(*history)
    blocks = [mean(rewards[i : i + 8]) for i in range(0, len(rewards), 8)]
    print(
        f"{mode:9} mean lag {mean(lags):.2f}   reward per 8 steps",
        *(round(value, 2) for value in blocks),
    )

# %% [markdown]
"""
## Evaluate without sampling noise

Enumerate all three actions on fresh tasks. Weight their measured success by the learned probabilities. This measures expected task accuracy, excluding the format bonus. Set the learning rate to zero in the previous cell as a control.
"""


# %% Evaluate the learned policies
def evaluate(policy):
    scores = []
    for name, probabilities in zip(tasks, policy):
        spec = get_spec(name, seed=2026)
        for _ in range(32):
            task = spec.generate_task()
            scores.append(
                sum(
                    p * spec.evaluate(task, episode(spec, task, i)[1]).is_correct
                    for i, p in enumerate(probabilities)
                )
            )
    return round(100 * mean(scores), 2)


baseline = [softmax([0.0] * len(actions)) for _ in tasks]
for mode, policy in runs.items():
    for name, p in zip(tasks, policy):
        print(f"{mode:9} {name:13} {actions[p.index(max(p))]:12} {max(p):.1%}")
viz(
    {
        f"{label} · accuracy %": evaluate(p)
        for label, p in {"initial": baseline, **runs}.items()
    }
)

# %% [markdown]
"""
A higher reward on one seed says little about throughput. This experiment measures policy updates and lag in the browser. For performance on real workers, inspect the native generator timeline, replay depth, weight transfer latency and end-to-end task scores together.
"""
