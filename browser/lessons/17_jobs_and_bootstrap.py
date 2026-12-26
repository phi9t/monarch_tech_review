# %% [markdown]
"""
# From allocation to a useful worker

An allocator reports two hosts. A trainer wants four processes. A fifth process should load data. Which of those counts tells us whether we can take a training step? Work through the boundaries between a job specification, a connected HostMesh, a ProcMesh and a functioning actor.

The planning cells use in-memory inventory. The probe cells run Monarch endpoint code. No scheduler allocation, shell or remote mount is created in the browser.
"""

# %% Budget processes by role
from math import prod

hosts = {"trainers": 2, "loaders": 1}
per_host = {"trainers": {"gpu": 2}, "loaders": {"cpu": 1}}


def plan(hosts, layouts):
    assert hosts.keys() == layouts.keys()
    counts = {}
    for name, count in hosts.items():
        dims = layouts[name]
        assert "hosts" not in dims, "Host axes and process axes must be disjoint"
        assert count > 0 and all(size > 0 for size in dims.values())
        counts[name] = count * prod(dims.values())
    return counts


counts = plan(hosts, per_host)
print("Host slots", sum(hosts.values()), "· process slots", sum(counts.values()))
viz(counts)

# %% [markdown]
"""
## Which resources are real?

`LocalJob(hosts=["trainers", "loaders"])` names the same local host twice. `ProcessJob({"trainers": 2, "loaders": 1})` starts three local worker subprocesses listening on Unix sockets. Both expose named host meshes. Neither reserves a GPU. Native `state.trainers.spawn_procs(per_host={"gpu": 2})` appends a dimension to the trainer mesh. A label alone cannot bind a process to an accelerator.

SlurmJob and PBSJob hand allocation to their batch schedulers. KubernetesJob can discover existing pods by labels. Supplying `ImageSpec` or a pod template instead requests operator-managed provisioning via a MonarchMesh custom resource. A TorchX `AppDef` is another path for SPMD workloads, covered next.

Compare the [job interface](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/api/monarch.job.rst), [local subprocess bootstrap](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/process.py#L103-L188) and [Kubernetes modes](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/kubernetes.py#L273-L324).
"""


# %% Decide whether to reuse a ProcessJob allocation
# A dry run of the connection branches. This never touches the scheduler.
def connection(request, cached=None, already_attached=False):
    if already_attached:
        return "use current allocation"
    if cached is None or not cached["active"]:
        return "apply"
    if cached["meshes"] == request and cached["pids_live"]:
        return "reuse " + cached["apply_id"]
    return "attempt stale teardown, remove cache, apply"


snapshot = {
    "apply_id": "job-A",
    "meshes": hosts.copy(),
    "active": True,
    "pids_live": True,
}
larger = {**hosts, "trainers": hosts["trainers"] + 1}
for description, spec, cache in [
    ("cold", hosts, None),
    ("same shape", hosts, snapshot),
    ("resize", larger, snapshot),
    ("lost worker", hosts, {**snapshot, "pids_live": False}),
]:
    print(f"{description:12} {connection(spec, cache)}")
assert connection(hosts, snapshot) == "reuse job-A"
assert connection(larger, snapshot) != connection(hosts, snapshot)

# %% [markdown]
"""
## Reconnecting is a lifecycle decision

`JobTrait.apply()` creates an allocation and a new `apply_id` when none is attached. Calling `state()` on an unapplied job first checks the cache, by default `.monarch/job_state.pkl`. For an active cached ProcessJob, `can_run` checks the job type, mesh counts and live worker PIDs. It does not check every environment variable. A changed model revision can still land on the same processes.

A mismatched active cache can trigger best-effort teardown of the old job and removal of its state file. Give independent experiments separate cache paths. `state(cached_path=None)` skips disk lookup and saving. It still uses an already attached allocation. `dump` and `job_load` serialize job metadata with pickle. Only use trusted state files. Training weights, optimizer state and dataset cursors require separate checkpoints.

Read [connection and cache handling](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/job.py#L609-L782) and the [specific ProcessJob compatibility test](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/process.py#L233-L268).
"""

# %% Detect a stale deployment before admitting traffic
from monarch.actor import Actor, current_rank, endpoint, this_host


class Readiness(Actor):
    def __init__(self, installed):
        p = current_rank()
        self.slot = (p["node"], p["device"])
        self.version = installed[self.slot]

    @endpoint
    def probe(self):
        return self.slot, self.version


async def check_rollout(installed, shape):
    procs = this_host().spawn_procs(shape)
    try:
        workers = procs.spawn("readiness", Readiness, installed)
        await workers.initialized
        return dict((await workers.probe.call()).values())
    finally:
        await procs.stop()


# Simulate two small hosts on one machine. These numbers are logical coordinates.
shape = {"node": 2, "device": 2}
expected = {(n, d): "r17" for n in range(2) for d in range(2)}
deployed = {**expected, (1, 0): "r16"}
observed = await check_rollout(deployed, shape)
bad = {k for k in expected if observed.get(k) != expected[k]}
print("Block rollout at", bad, "· agents reported", observed)
assert bad == {(1, 0)}

# %% [markdown]
"""
## Separate bootstrap failures from application readiness

A worker running `run_worker_loop_forever` listens for clients. `attach_to_workers` accepts worker addresses or futures. A bare channel address discovers the service identity. An explicit ProcAddr fixes that identity, so check it after a restart. Wait for `host_mesh.initialized` to detect attachment failure.

A native `bootstrap_command` callable runs on the controller once per coordinate, before spawning. The optional `bootstrap` function runs in each child. A `proc_bind` list configures CPU or NUMA binding and must have one entry per process **on each host**. `await workers.initialized` checks the actor mesh. The probe then checks that Python code can handle a request with the expected deployment. A production probe could verify a tokenizer ID, checkpoint step and a small forward pass.

Use [worker attachment](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/bootstrap.py#L204-L266) and [process spawning](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/host_mesh.py#L109-L207) to isolate the first failed phase.
"""

# %% Reconcile the desired version and check completeness
repaired = deployed.copy()
for slot in bad:
    repaired[slot] = expected[slot]
final = await check_rollout(repaired, shape)
assert final == expected
print(f"Admit {len(final)} workers at revision {set(final.values())}")

# %% [markdown]
"""
## The lifetime of code and data

Native `job.remote_mount` exposes a client directory on workers. `job.gather_mount` brings remote directories back to a local view, with `$SUBDIR` available for per-host coordinates. Declare them before `state()` so the connection phase can apply them. A mount changes what workers see. Previously imported modules and an existing actor's state can still be stale.

For a disposable local rehearsal, create `ProcessJob`, call `job.state(cached_path=None)` and run a probe on the returned mesh. Release child processes with `await procs.stop()`. The allocation owner calls `job.kill()` at the end of the full experiment. An attached client that merely finishes a probe should leave shared allocations intact. Review [mount direction and reconnect behavior](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/job.py#L784-L842).
"""
