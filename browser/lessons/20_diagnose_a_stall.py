# %% [markdown]
"""
# The job is alive. Why is step 42 stuck?

Three rollout actors respond to every probe. Throughput has fallen to zero. Should you restart the whole allocation? Compare progress, command status, stack samples and logs, then test a recovery that tolerates a duplicate delivery.

The rollout and recovery use live actor calls. The dashboard, stack and log examples are synthetic incident evidence. The exercise keeps every request bounded so you can rerun it without hanging a worker.
"""

# %% Reproduce a stalled rollout without blocking the notebook
from monarch.actor import Actor, current_rank, endpoint, this_host


class Rollout(Actor):
    def __init__(self, checkpoint):
        self.rank = current_rank().rank
        self.step, self.tokens = checkpoint[self.rank]

    @endpoint
    def advance(self, target, available):
        if target == self.step + 1 and self.rank in available:
            self.tokens += available[self.rank]
            self.step = target
        return self.rank, (self.step, self.tokens)


async def replay(checkpoint, requests):
    procs = this_host().spawn_procs({"replica": len(checkpoint)})
    try:
        workers = procs.spawn("rollout", Rollout, checkpoint)
        observations = []
        for target, available in requests:
            results = await workers.advance.call(target, available)
            observations.append(dict(results.values()))
        return observations
    finally:
        await procs.stop()


base = {i: (41, 1024) for i in range(3)}
shards = {0: 32, 1: 64}
first, retry = await replay(base, [(42, shards), (42, shards)])
stuck = {rank for rank, (step, _) in retry.items() if step < 42}
print("Responding ranks", sorted(retry), "· waiting for", stuck)
viz({f"rank {rank}": n - base[rank][1] for rank, (_, n) in retry.items()})
assert retry == first and stuck == {2}

# %% [markdown]
"""
## Establish scope before intervening

On a native job call `job.enable_telemetry(TelemetryConfig(include_dashboard=True))` before connecting. Open `state.dashboard_url`. Check **Overview** freshness, identify workload failures, then use **Topology** to map a waiting rank to a process and physical host. Inspect its handler transitions in **Explorer** and the CPU, RAM and GPU sample times in **Resources**. A running actor can return unchanged application state indefinitely.

**Executions** records `monarch exec` invocations. These have their own heartbeat and outcome. The direct `advance.call` above creates no execution record. The next fixture models an operator running three independent diagnostic commands. Heartbeats normally arrive every ten seconds. After 45 seconds without one, an unfinished invocation becomes Unknown. A delayed heartbeat cannot undo a recorded final outcome.
"""


# %% Distinguish loss of evidence from a failed command
def command_state(now, heartbeat, final=None):
    if final is not None:
        return final
    return "Unknown" if now - heartbeat >= 45 else "Running"


samples = [
    ("inventory", 99, "Succeeded"),
    ("inspect input", 40, None),
    ("check disk", 100, "Failed"),
]
states = {name: command_state(100, when, final) for name, when, final in samples}
print(states)
assert states["inspect input"] == "Unknown"
assert states["check disk"] == "Failed"
assert command_state(100, 99) == "Running"

# %% [markdown]
"""
The missing command may still be running. Look for rank results, return codes and output paths. Exit 137 is consistent with SIGKILL. Check scheduler events and memory pressure before declaring an out-of-memory failure. Preserve history before tearing down the sidecar. It may be the only surviving record of an earlier command failure.

## Get a second observation

For the live mesh view, enable `job.enable_admin()` if you only need administration. Use the host and port from `state.admin_url`, for example `monarch-tui --addr 127.0.0.1:1729`. Navigate with `j` and `k`, expand with `Tab`, inspect handler counts and the flight recorder, then press `p` twice a few seconds apart. The target needs `py-spy` on its PATH or `PYSPY_BIN` and adequate process inspection permissions.

In a real collective, many ranks might sit at the same wait while the missing participant is still reading data. Our bounded actor exercise models this dependency. The next samples illustrate what separate blocking training loops might show.
"""

# %% Compare two stack snapshots with the input manifest
stacks = [
    {0: "all_reduce", 1: "all_reduce", 2: "next_batch"},
    {0: "all_reduce", 1: "all_reduce", 2: "next_batch"},
]
stable = {i: frame for i, frame in stacks[0].items() if stacks[1].get(i) == frame}
peers = {rank for rank, frame in stable.items() if frame == "all_reduce"}
missing = set(base) - shards.keys()
suspects = {i for i in missing & stuck if stable.get(i) == "next_batch"}
print("Waiting peers", peers, "· inspect input first on", suspects)
assert suspects == {2} and not peers & suspects

# %% [markdown]
"""
## Build a timeline that the logs support

Before spawning a native ProcMesh, use `monarch.config.configure(enable_log_forwarding=True)`. Then `await procs.logging_option(stream_to_client=True, aggregate_window_sec=None)` streams individual lines. A sync flush covers messages already enqueued ahead of each process's barrier. The forwarding path preserves order within a child stream. stdout, stderr and other workers can interleave.

Attach step, rank and an application sequence number to each line. Try swapping two stdout entries from rank 2 and compare that with moving only the stderr entry.
"""

# %% Find a gap without imposing a global clock
lines = [
    (2, "stdout", 1, "request shard 42"),
    (0, "stdout", 1, "wait for peers"),
    (2, "stderr", 1, "input delayed"),
    (2, "stdout", 3, "retry lookup"),
]


def anomalies(records):
    previous, issues = {}, []
    for rank, channel, seq, _ in records:
        key = (rank, channel)
        if key in previous and seq != previous[key] + 1:
            issues.append((key, previous[key], seq))
        previous[key] = seq
    return issues


print("Stream, previous, observed", anomalies(lines))
assert anomalies(lines) == [((2, "stdout"), 1, 3)]
assert anomalies(lines) == anomalies([lines[2], lines[0], lines[1], lines[3]])

# %% [markdown]
"""
A gap identifies missing evidence in this sample. Inspect the original worker file and the producer's sequence convention before blaming the forwarding path.

For a controlled reproduction, place `breakpoint()` before the lookup in the native handler. Run `monarch debug` from another terminal on the client host. Use `list` to find stopped actors and `attach rollout 2` to inspect the input key. If multiple ranks are paused, `cast rollout ranks(0,1) n` steps both. Pausing ranks can trigger collective or supervision timeouts. Prefer stack snapshots during a live incident.

## Repair and verify

Assume the input manifest confirms the omitted shard. Recover the saved per-rank state on fresh workers. First send a future step out of order, then supply the missing input, and finally simulate a lost acknowledgement by sending the request again. Predict the token count after each operation.
"""

# %% Replay the missing step and prove that duplicates have no effect
restored = {**shards, 2: 48}
early, repaired, duplicate = await replay(
    retry, [(44, restored), (42, restored), (42, restored)]
)
assert early == retry
assert repaired == duplicate
assert set(repaired) == set(base)
for rank, (step, tokens) in repaired.items():
    assert step == 42 and tokens == base[rank][1] + restored[rank]
print("Completed step", min(s for s, _ in repaired.values()))
print("New tokens", sum(n - base[r][1] for r, (_, n) in repaired.items()))

# %% [markdown]
"""
The controller's dictionary stands in for a durable checkpoint. The per-rank guard handles this particular ordered stream with immutable input per step. An actual rollout service must persist the progress marker with its output, distinguish conflicting payloads and fence any still-running old writer. A collective trainer may need to restore **all ranks** at a common checkpoint and recreate the process group.

Read [dashboard and invocation history](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/monarch-dashboard.md#L48-L155), [mesh administration](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/admin-tui.md#L35-L91), [log ordering](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/books/hyperactor-mesh-book/src/logging/ordering.md#L1-L20) and [debugger sessions](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/examples/debugging.py#L82-L187).
"""
