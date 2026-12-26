# %% [markdown]
"""
# How ranks find one another

A healthy actor mesh can still hang during process-group setup. Reconstruct the rank environment, inject a duplicate device assignment, and distinguish a broken rendezvous route from a slow observer.

These cells execute actors and a small connectivity model. They leave the actual process environment untouched and perform no network or NCCL operations.
"""

# %% Derive rank variables from the actor mesh
from math import prod

from monarch.actor import Actor, current_rank, current_size, endpoint, this_host


class Placement(Actor):
    @endpoint
    def ranks(self):
        point, sizes = current_rank(), current_size()
        local_axis = tuple(sizes)[-1]
        width, world = sizes[local_axis], prod(sizes.values())
        return {
            "RANK": point.rank,
            "LOCAL_RANK": point[local_axis],
            "LOCAL_WORLD_SIZE": width,
            "GROUP_RANK": point.rank // width,
            "GROUP_WORLD_SIZE": (world + width - 1) // width,
            "WORLD_SIZE": world,
        }


nodes, devices = 2, 2
procs = this_host().spawn_procs({"node": nodes, "device": devices})
try:
    probe = procs.spawn("placement", Placement)
    rows = list((await probe.ranks.call()).values())
finally:
    await procs.stop()
for row in rows:
    print(row)
assert sorted(r["RANK"] for r in rows) == list(range(nodes * devices))

# %% [markdown]
"""
## What the launcher assumes

[SPMDActor](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/spmd/actor.py#L66-L134) uses the final mesh axis as the process index within a host. Its role is `rank`, with role rank and size equal to global rank and size. Our two nodes are logical axes on one machine. In a real job the GPU dimension must agree with process placement and each worker's visible devices.

Change the process mesh to `{"node": 2, "replica": 2, "device": 2}` and update the expected world size. The formula will then produce four groups. Reconcile that with the actual host inventory before passing local ranks to PyTorch.
"""


# %% Audit a single-process-per-device contract
def placement_errors(layout, host_count, devices_per_host):
    expected = {(n, d) for n in range(host_count) for d in range(devices_per_host)}
    assigned = [(r["GROUP_RANK"], r["LOCAL_RANK"]) for r in layout]
    seen = set(assigned)
    duplicates = len(assigned) - len(seen)
    return duplicates, sorted(expected - seen), sorted(seen - expected)


defective = [r.copy() for r in rows]
defective[-1]["LOCAL_RANK"] = defective[-2]["LOCAL_RANK"]
for sample in [rows, defective]:
    dup, missing, extra = placement_errors(sample, nodes, devices)
    print(f"duplicate count {dup} · missing {missing} · unexpected {extra}")
assert placement_errors(rows, nodes, devices) == (0, [], [])
assert placement_errors(defective, nodes, devices)[0] == 1

# %% [markdown]
"""
## Three network paths

The controller must deliver actor messages. Every rank must reach the same rendezvous store. The process group must then establish its collective transport. Success on one path establishes little about the others.

On native hosts, `await setup_torch_elastic_env_async(procs)` from `monarch.spmd` selects the all-zero coordinate to get a hostname and free port. To override it, supply **both** `master_addr` and `master_port`. The helper populates the environment. The training program still calls `torch.distributed.init_process_group`. Check hostname resolution, routing and actual listener reachability from each worker's network namespace.
"""

# %% Inject a store-only routing failure
master = ("trainer-0", 29500)
rank_to_host = {r["RANK"]: r["GROUP_RANK"] for r in rows}
paths = {rank: {"controller": True, "store": master} for rank in rank_to_host}
for rank, host in rank_to_host.items():
    if host == 1:
        paths[rank]["store"] = None  # a worker-side route is missing
assert all(path["controller"] for path in paths.values())
blocked = [r for r, path in paths.items() if path["store"] != master]
print("Actor calls succeed. Ranks unable to reach the store", blocked)
assert set(blocked) == {r for r, host in rank_to_host.items() if host == 1}

# %% [markdown]
"""
## Why an override can look ignored

Process-wide config resolves each key separately. Test overrides win, then environment, runtime, file, client snapshot and defaults. `monarch.config.configure` writes the runtime layer. Compare `get_runtime_config()` to `get_global_config()` on the worker. A value inherited from the controller can lose to a worker file or environment setting.

For a duration, `get_duration("actor_monitor_request_timeout")` returns a timedelta. `configured(...)` temporarily changes process-wide settings, which also affects other threads. The code below models layer selection in seconds rather than changing a running worker.
"""

# %% Resolve a conflict between controller and worker settings
precedence = ["TestOverride", "Env", "Runtime", "File", "ClientOverride", "Default"]


def effective(layers):
    name = next(k for k in precedence if k in layers)
    return name, layers[name]


settings = {"Default": 20, "ClientOverride": 14, "File": 18, "Runtime": 12, "Env": 25}
source, seconds = effective(settings)
print("Runtime requested", settings["Runtime"], "· effective", source, seconds)
print(
    "Without environment", effective({k: v for k, v in settings.items() if k != "Env"})
)
assert effective({"ClientOverride": 14, "File": 18}) == ("File", 18)

# %% [markdown]
"""
## Leave time for supervision

The native 0.8.1 monitor reads its request timeout at spawn. A request timeout can fail the observer while the remote actor remains alive. The monitor's delivery-progress timeout is a distinct stall detector. Neither sets a PyTorch collective timeout.

The following budget uses the documented two-second initial delay and five-second keepalive interval. The default request timeout is 20 seconds and the data supervision window is 30. Leave room for scheduling and delivery. A negative margin violates the guidance. A positive margin alone cannot rule out a stall.
"""

# %% Check the supervision margin
initial_delay, keepalive, window = 2, 5, 30


def margin(request):
    return window - (initial_delay + keepalive + request)


for label, request in [
    ("Default", 20),
    ("Requested", settings["Runtime"]),
    ("Effective", seconds),
]:
    print(f"{label:10} {margin(request):+d} s of slack")
assert margin(20) == 3
assert margin(23) == 0

# %% [markdown]
"""
## Launch or reuse a job

`monarch.job.spmd.serve` accepts a single-node torchrun argument list or a TorchX AppDef. For multi-node runs, the AppDef and scheduler provide the allocation. The implementation retains the original arguments and starts worker loops. Each `run_spmd()` builds a new process mesh and calls the SPMD actors, so reuse of the job need not imply reuse of in-process training state.

Follow the [rendezvous helper](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/spmd/__init__.py#L47-L70), [TorchX launch](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/spmd.py#L202-L382), [run_spmd](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/spmd.py#L584-L599), [Rust layer priorities](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_config/src/global.rs#L68-L112) and [monitor guidance](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/config/__init__.py#L128-L150).
"""
