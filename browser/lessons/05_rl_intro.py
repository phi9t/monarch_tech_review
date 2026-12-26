# %% [markdown]
"""
# When one rollout takes twice as long

A policy can answer immediately, call a tool, or get stuck calling it. Score a real Zorplex task from this repository. Then replay the same workload with and without a barrier between training steps.
"""

# %% Inspect the task generator
from zorplex_rl import TASK_SPECS, get_spec

for name in TASK_SPECS:
    print(f"{name:15} {get_spec(name).generate_task().question}")

spec = get_spec("compositional", seed=42)
task = spec.generate_task()
left, right = task.metadata["words"]
print("\n", task.question)
for word in [left, right]:
    call = spec.parse_tool_calls(f"LOOKUP[{word}]")[0]
    print(f"LOOKUP[{word}] → {spec.execute_tool(call)}")

# %% [markdown]
"""
## Grade the trajectory

The compositional task asks for a sum. A tool result is injected by the environment. Only the model's own output belongs in the policy loss. The evaluator can recover a bare number, so measure format separately from correctness.

Try replacing the agent's answer with the first lookup result. What does the format bonus pay even when the arithmetic is wrong?
"""


# %% Test four response patterns
def judge(response):
    result = spec.evaluate(task, response)
    formatted = "[ANSWER]" in response
    extra = max(0, len(result.tool_calls) - 2)
    return float(result.is_correct) + 0.2 * formatted - 0.1 * extra


tools = f"LOOKUP[{left}]\nLOOKUP[{right}]\n"
answer = sum(spec.execute_tool(c) for c in spec.parse_tool_calls(tools))
responses = {
    "Guess": "[ANSWER] 0",
    "Bare number": tools + str(answer),
    "Repeated calls": tools * 3 + f"[ANSWER] {answer}",
    "Two calls": tools + f"[ANSWER] {answer}",
}
viz({name: round(judge(text), 2) for name, text in responses.items()})

# %% [markdown]
"""
## Make the stragglers reproducible

Here a rank represents one generator. Each returns a **modeled** time in milliseconds per rollout. Edit the tail probability or the extra delay. Both schedules below consume exactly this set of samples.
"""

# %% Draw one trace per rank
from random import Random

from monarch.actor import Actor, current_rank, endpoint, this_host


class Generator(Actor):
    @endpoint
    def trace(self, rounds, tail, penalty):
        rng = Random(120 + current_rank().rank)
        return [20 + penalty * (rng.random() < tail) for _ in range(rounds)]


pool = this_host().spawn_procs({"worker": 4}).spawn("generators", Generator)
traces = await pool.trace.call(rounds=12, tail=0.15, penalty=90)
times = [row for _, row in traces.items()]
for i, row in enumerate(times):
    print(f"rank {i}", *row)

# %% [markdown]
"""
## Count the idle time and the policy lag

In the synchronous run each generator waits for its peers and the optimizer. In the asynchronous run each generator takes the newest completed snapshot, pays the copy cost and starts again. One trainer consumes a FIFO queue, one full batch at a time.

A rollout's lag is the number of updates completed between its snapshot and the start of its training step. Even a fast rollout can wait behind old samples in replay.
"""

# %% Replay the schedules in virtual milliseconds
from bisect import bisect_right
from statistics import mean

train_ms, copy_ms = 24, 3
batch = len(times)
sync = sum(max(group) + train_ms + copy_ms for group in zip(*times))

arrivals = []
for rank, row in enumerate(times):
    start = 0
    for duration in row:
        finish = start + copy_ms + duration
        arrivals.append((finish, rank, start))
        start = finish

arrivals.sort()
completed, lag = [], []
trainer_free = 0
for i in range(0, len(arrivals), batch):
    samples = arrivals[i : i + batch]
    train_start = max(trainer_free, samples[-1][0])
    for _, _, snapshot_at in samples:
        version = bisect_right(completed, snapshot_at)
        lag.append(len(completed) - version)
    trainer_free = train_start + train_ms
    completed.append(trainer_free)

for mode, elapsed in [("Barrier", sync), ("FIFO", trainer_free)]:
    idle = elapsed - len(completed) * train_ms
    print(f"{mode:8} elapsed {elapsed} ms, trainer idle {idle} ms")
print(f"FIFO policy lag   mean {mean(lag):.2f}, max {max(lag)} updates")
viz({"Barrier · ms": sync, "FIFO · ms": trainer_free})

# %% [markdown]
"""
Try setting the penalty to zero and rerun the trace and replay. Any remaining gain comes from overlap. Next, increase training time to 100 ms. Does the learner keep up? Chapter 08 looks at the effect of stale samples on an actual policy update.
"""
