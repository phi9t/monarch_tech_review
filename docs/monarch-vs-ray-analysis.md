# Monarch 0.8.1 and Ray

How do you address a group of workers, detect a failed rank, and publish a new
model without confusing versions? This review follows one group of workers
from creation to teardown.

| Source | Scope |
| --- | --- |
| [Monarch v0.8.1](https://github.com/meta-pytorch/monarch/tree/v0.8.1) at [a976946](https://github.com/meta-pytorch/monarch/commit/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb) | The native package and submodule pinned by this repository |
| [Ray 25da710](https://github.com/ray-project/ray/tree/25da7108abbec7606e8e0ce057e3a5d22421850f) | The historical source snapshot retained from the original review. Check your installed Ray version before applying these details. |

The comparison covers API behavior. It makes no throughput or latency claims.
[Open the browser lessons](https://phi9t.github.io/monarch_tech_review/) for the
local exercises. For the real runtime, use the [native notebooks](../notebooks/).
The Monarch snippets in sections 1–6 share a synchronous Python session.
With an active event loop, use `await future` in place of `future.get()`.
Hardware requirements for the last two examples are listed separately.

## Table of Contents

1. [Actor Abstraction](#1-actor-abstraction)
2. [Topology — Meshes vs Flat Handles](#2-topology--meshes-vs-flat-handles)
3. [Control Plane Messaging](#3-control-plane-messaging)
4. [Message Ordering Guarantees](#4-message-ordering-guarantees)
5. [Supervision and Fault Tolerance](#5-supervision-and-fault-tolerance)
6. [Data Plane — RDMA vs Object Store](#6-data-plane--rdma-vs-object-store)
7. [Distributed Tensors and Training](#7-distributed-tensors-and-training)
8. [Interactive DevX (Single Controller)](#8-interactive-devx-single-controller)
9. [Design Philosophy Summary](#9-design-philosophy-summary)

## 1. Actor Abstraction

### Monarch

A process mesh gives actors a place to live. Each actor owns a separate
counter. An endpoint call can address a single member, a slice or the group.

```python
from monarch.actor import Actor, Channel, current_rank, endpoint, this_host

class Counter(Actor):
    def __init__(self):
        self.count = 0

    @endpoint
    def add(self, delta: int) -> int:
        self.count += delta
        return self.count

    @endpoint
    def state(self) -> tuple[int, int]:
        return current_rank().rank, self.count

    @endpoint
    def report(self, port) -> None:
        port.send(self.count)

procs = this_host().spawn_procs({"dp": 2, "tp": 2})
workers = procs.spawn("counters", Counter)
workers.initialized.get()
print(workers.actor_class.__name__, workers.region)
assert len(workers.actor_addrs()) == 4

first = workers.slice(dp=0, tp=0)
assert first.add.call_one(1).get() == 1
```

[Monarch 0.8.0](https://github.com/meta-pytorch/monarch/releases/tag/v0.8.0)
made direct spawning the default. Waiting for `initialized` establishes native
routability. To confirm a model has loaded, wait for an explicit Python
readiness endpoint. [0.8.1](https://github.com/meta-pytorch/monarch/releases/tag/v0.8.1)
added `actor_class`, `region` and `actor_addrs()`. The last returns addresses
in rank order after native initialization. These names are reserved on meshes.

Read the [actor contract](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2338),
[mesh introspection](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2771)
and [public exports](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/actor/__init__.py).

### Ray

A remote class produces an individual actor handle. The driver can keep the
same logical coordinates in a dictionary. The scheduler chooses placement
subject to the requested resources and scheduling strategy.

```python
import ray

@ray.remote
class RayCounter:
    def __init__(self):
        self.count = 0

    def add(self, delta):
        self.count += delta
        return self.count

    def state(self):
        return self.count

    def steps(self, n):
        for _ in range(n):
            yield self.add(1)

pool = {(dp, tp): RayCounter.remote() for dp in range(2) for tp in range(2)}
assert ray.get(pool[0, 0].add.remote(1)) == 1
```

See [Ray's remote class](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py#L1201) and
[actor handle](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py#L1886).

## 2. Topology — Meshes vs Flat Handles

### Monarch

The labels `dp` and `tp` describe a logical grid. They do not reserve GPUs or
configure PyTorch process groups. A slice addresses an existing group. A
`ValueMesh` associates each reply with its coordinates.

```python
row = workers.slice(dp=1)
assert sorted(row.add.call(3).get().values()) == [3, 3]
states = workers.state.call().get()
for point, state in states.items():
    print(point, state)
assert sorted(count for _, count in states.values()) == [0, 1, 3, 3]
```

The runtime has [tree-based multicast](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_cast/src/cast_actor.rs#L514).
Tree depth alone says little about end-to-end cost. Collecting N distinct
outputs still requires handling N outputs. If a caller only needs a summary,
reduce the data before returning it.

See [HostMesh.spawn_procs](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/host_mesh.py#L109),
[ProcMesh.spawn](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/proc_mesh.py#L436),
[mesh transforms](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/shape.py#L91) and
[ValueMesh](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L1141).

### Ray

The driver decides how to select a row and associate replies with keys.

```python
row_refs = {k: worker.add.remote(3) for k, worker in pool.items() if k[0] == 1}
row_values = dict(zip(row_refs, ray.get(list(row_refs.values()))))
assert row_values == {(1, 0): 3, (1, 1): 3}
```

A [placement group](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/util/placement_group.py#L146) reserves resource
bundles. The application still needs to map handles to logical ranks.

## 3. Control Plane Messaging

### Monarch

Choose the endpoint operation according to who should reply.

| Operation | Result |
| --- | --- |
| `call_one` | A future for one result. Select exactly one actor first. |
| `choose` | A future from one uniformly sampled actor. Selection ignores load. |
| `call` | A future for a coordinate-indexed `ValueMesh`. |
| `stream` | An ordinary iterator of futures, one slot per reply. Observe each future to consume a reply. |
| `broadcast` | No reply. Returning from this method does not confirm delivery. |

```python
print(workers.state.choose().get())
for reply in workers.state.stream():
    print(reply.get())

port, receiver = Channel.open()
first.report.call_one(port).get()
assert receiver.recv().get() == 1
```

For multiple messages from one actor, pass it a sending port and arrange a
count or completion signal. The mesh reply iterator above collects replies
from different actors. See [endpoint semantics](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/endpoint.py#L84),
[channels](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L1419) and
[Hyperactor mailboxes](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/mailbox.rs).

### Ray

An ordinary remote call returns an `ObjectRef`. A generator method can
stream multiple results from one invocation. This distinction matters
when comparing it with Monarch's one-reply-per-rank iterator.

```python
refs = [worker.state.remote() for worker in pool.values()]
ready, pending = ray.wait(refs, num_returns=1)
print(ray.get(ready))
for ref in pool[0, 0].steps.remote(3):
    print(ray.get(ref))
```

See [generator return handling](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py#L538)
and [ray.wait](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/_private/worker.py#L3074).

## 4. Message Ordering Guarantees

### Monarch

The example sends updates from one caller to one actor, followed by a
read through an ordinary endpoint. The read acts as an observable check
on the preceding updates.

```python
for delta in (2, 3, 4):
    first.add.broadcast(delta)
assert first.state.call_one().get()[1] == 10
```

[Hyperactor sequencing](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/ordering.rs#L262) tracks the
sender and receiver. Independent senders do not share a global order.
Ordinary endpoints serialize handling. Two
[`@concurrent_endpoint` calls](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/concurrent.py#L287)
from the same source begin in order but may finish in either order after
suspension. A regular endpoint queued after a concurrent endpoint can run
before the latter's task starts. Use an explicit reply dependency when
completion order matters.

### Ray

The historical [Ray actor options](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py#L1796)
default to ordered execution for synchronous, single-concurrency actors.
Async actors and actors with `max_concurrency > 1` use out-of-order
execution in this snapshot. Neither model gives a global order across
independent clients. Sequence numbers or idempotency keys help when the
application retries a state-changing request.

## 5. Supervision and Fault Tolerance

### Monarch

A request with a reply can return an application exception to its caller.
An unhandled child failure follows the ownership chain. The owner of the
original mesh receives supervision events even if a different actor has
a slice. Healthy ranks may remain usable through a slice that excludes
the failed ones.

```python
from monarch.actor import ClientHooks, MeshFailure, set_client_hooks

class ReportFailures(ClientHooks):
    def __supervise__(self, failure: MeshFailure) -> bool:
        print(failure)
        return False  # Preserve the client's default failure handling.

set_client_hooks(ReportFailures())
try:
    assert len(list(workers.state.call().get().values())) == 4
finally:
    set_client_hooks(None)
    procs.stop().get()
```

This script shows installation and reset on a fresh client. The hook runs
on the client actor thread. The [failure notebook](../notebooks/03_fault_tolerance.py)
triggers a child crash and waits for the supervisor. A truthy return
acknowledges handling. Recovery still requires the application to restore or
replace failed state. TorchFT provides a separate training quorum mechanism.

See [actor supervision](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2474),
[root-client hooks](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2879)
and [hook installation](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L3040).

### Ray

A restart policy can recreate an actor after process death. The constructor
must reload any state that should survive. Task retries can repeat side
effects, so checkpointing and deduplication remain application concerns.

```python
restartable = RayCounter.options(max_restarts=3, max_task_retries=0).remote()
try:
    print(ray.get(restartable.state.remote()))
except ray.exceptions.RayActorError as failure:
    print(failure)
```

See [restart and task retry options](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py#L1394)
and [actor lifecycle management](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/gcs/gcs_actor_manager.cc).

## 6. Data Plane — RDMA vs Object Store

### Monarch

Pass a buffer handle through an endpoint and pull the bytes into a local
allocation. This example uses ordinary CPU memory and verifies the payload.
It runs on the TCP fallback as well as compatible ibverbs hosts.

```python
from monarch.rdma import RDMAAction, RDMABuffer, get_rdma_backend

class Publisher(Actor):
    @endpoint
    def publish(self):
        self.weights = bytearray([1, 2, 3, 4])
        self.handle = RDMABuffer(memoryview(self.weights))
        return self.handle

class Reader(Actor):
    @endpoint
    def pull(self, handle):
        local = bytearray(handle.size())
        plan = RDMAAction()
        plan.read_remote(dst=memoryview(local), src=handle)
        plan.submit().get()
        return list(local)

backend = get_rdma_backend()
print(backend)
if backend != "none":
    pair = this_host().spawn_procs({"side": 2})
    try:
        publisher = pair.slice(side=0).spawn("publisher", Publisher)
        reader = pair.slice(side=1).spawn("reader", Reader)
        handle = publisher.publish.call_one().get()
        assert reader.pull.call_one(handle).get() == [1, 2, 3, 4]
    finally:
        pair.stop().get()
```

The equivalent single read is `handle.read_into(memoryview(local)).get()`.
Keep the backing storage alive and stable until all readers finish.
A circular buffer needs a reuse rule, such as acknowledging each reader
before overwriting its slot. Model packing, device copies and synchronization
still count toward step time.

Monarch 0.8.1 reports `ibverbs`, `tcp` or `none`. Its ibverbs implementation
covers Mellanox and EFA. A TCP result validates the buffer API only. Check
the transport and hardware before drawing conclusions about one-sided
transfers. Manager initialization is cached per process mesh, with a separate
weak cache for local memory handles.

See [transport selection and initialization](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/rdma/rdma.py#L144),
[buffer reads](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/rdma/rdma.py#L445),
[batched transfers](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/rdma/rdma.py#L515),
[the native manager](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_rdma/src/rdma_manager_actor.rs#L140)
and [ibverbs primitives](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_rdma/src/backend/ibverbs/primitives.rs).

### Ray

A producer can return a snapshot and pass its object reference to a
consumer. Passing a top-level reference lets Ray resolve the dependency
without fetching the entire value into the driver.

```python
@ray.remote
def snapshot():
    return bytes([1, 2, 3, 4])

@ray.remote
def load(weights):
    return list(weights)

assert ray.get(load.remote(snapshot.remote())) == [1, 2, 3, 4]
```

Both examples pass a small reference through the driver. The important
difference is what that reference identifies. A Ray object is a published
value. A Monarch buffer can expose memory that the producer later mutates.
Ray also has [method-level tensor transport](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py#L437)
and [collective groups](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/util/collective/collective.py#L71).
A useful benchmark should compare equal payloads, equivalent consistency
requirements and the cost of producing a snapshot.

## 7. Distributed Tensors and Training

### Monarch

With a compatible native tensor engine and two CUDA devices, activate a
process mesh and sum the replicas. The result of `reduce` is a new tensor.

```python
import monarch
import torch
from monarch.actor import this_host

mesh = this_host().spawn_procs({"gpu": 2})
try:
    with mesh.activate():
        values = torch.ones(3, 4, device="cuda")
        total = values.reduce("gpu", reduction="sum")
    local = monarch.inspect(total, gpu=0)
    assert torch.all(local == 2).item()
finally:
    mesh.stop().get()
```

See [activation](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/proc_mesh.py#L593),
[reduction semantics](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/common/tensor.py#L211),
[inspection](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/fetch.py#L51) and
[native collectives](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_tensor_worker/src/comm.rs).

### Ray

In [Ray Train](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/train/torch/torch_trainer.py#L11),
the training function runs on each worker. PyTorch's process groups and
parallel wrappers implement the chosen training algorithm. For example,
use `ray.train.torch.prepare_model(model)` in a distributed worker to
prepare a model for DDP. A gradient all-reduce in DDP has different
semantics from the explicit sum of local tensors above.

## 8. Interactive DevX (Single Controller)

Both frameworks support a notebook as the driver. With Ray, keep handles
across cells and call methods on them. With Monarch, keep a mesh across
cells and choose which dimensions to address. For a torchrun-style script,
Monarch also offers a job interface.

The following native example starts in the repository root and requires
TorchX, torchrun and two CUDA devices. The command-list form is single-node.
For a multi-node allocation supply a TorchX AppDef and put the name on it.

```python
from pathlib import Path
from monarch.job.spmd import serve

job = serve(
    ["torchrun", "--nproc-per-node=2", "--standalone",
     str(Path("notebooks/train.py").resolve())],
    scheduler="local_cwd",
    name="ddp-review",
)
try:
    job.run_spmd()
    # Run again on the allocated hosts after editing the training script.
    job.run_spmd()
finally:
    job.kill()
```

Each [run_spmd invocation](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/spmd.py#L584)
creates a new process mesh on the allocated workers. Persist checkpoints
explicitly when training state must carry over. The lower-level public
import is `from monarch.spmd import SPMDActor`. See
[serve](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/spmd.py#L202),
[SPMDActor](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/spmd/actor.py#L27)
and [job cleanup](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/job.py#L774).

## 9. Design Philosophy Summary

| Decision | Monarch | Ray snapshot |
| --- | --- | --- |
| Address a subset | Slice a named actor mesh | Select keys in a collection of handles |
| Wait for a group | Observe the returned ValueMesh or consume each reply future | Use ray.get or ray.wait on references |
| Recover a worker | Handle a supervision event and implement the recovery policy | Configure restarts and restore state in the constructor |
| Publish weights | Define buffer ownership, transport and slot lifetime | Publish a value or configure a tensor transport |
| Test the choice | Measure result size, read completion and failed-rank recovery | Measure result size, object lifetime and restart behavior |

For async RL, instrument the version used to generate each sample, the
trainer's version when it consumes the sample, and the time until new
weights become visible. A high generator throughput can coexist with
stale trajectories. The [end-to-end notebook](../notebooks/08_rl_e2e.py)
is a starting point for this experiment.

## Source Reference Index

The Monarch links above use the release tag. The links below preserve
the original review's Ray revision for reproducibility.

### Ray Sources (ray-project/ray @ `25da710`)

| File | Key Items |
|------|-----------|
| [`python/ray/actor.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/actor.py) | `ActorClass` (L1201), `remote()` (L1356), `ActorHandle` (L1886), `_remote()` (L1511), `ActorMethod._remote()` (L802), `max_restarts` (L1394), `tensor_transport` (L1921), `_ray_allow_out_of_order_execution` (L1937) |
| [`python/ray/exceptions.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/exceptions.py) | `RayActorError` (L332), `ActorDiedError` (L371) |
| [`python/ray/_private/worker.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/_private/worker.py) | `ray.get()` (L2858), `ray.wait()` (L3074) |
| [`python/ray/includes/object_ref.pxi`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/includes/object_ref.pxi) | `ObjectRef` (L37) |
| [`python/ray/util/placement_group.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/util/placement_group.py) | `PlacementGroup` (L42), `placement_group()` (L146) |
| [`python/ray/util/collective/collective.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/util/collective/collective.py) | `GroupManager` (L71) |
| [`python/ray/util/collective/collective_group/nccl_collective_group.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/util/collective/collective_group/nccl_collective_group.py) | NCCL backend |
| [`python/ray/train/torch/torch_trainer.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/train/torch/torch_trainer.py) | `TorchTrainer` (L11) |
| [`python/ray/train/trainer.py`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/python/ray/train/trainer.py) | `TrainingIterator` (L36) |
| [`src/ray/core_worker/core_worker.h`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/core_worker/core_worker.h) | C++ CoreWorker (L167) |
| [`src/ray/core_worker/actor_handle.h`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/core_worker/actor_handle.h) | C++ ActorHandle (L34), `allow_out_of_order_execution` (L51) |
| [`src/ray/gcs/gcs_server.h`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/gcs/gcs_server.h) | GCS server (L98) |
| [`src/ray/gcs/gcs_actor_manager.h`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/gcs/gcs_actor_manager.h) | GCS actor lifecycle (L93) |
| [`src/ray/gcs/gcs_actor_manager.cc`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/gcs/gcs_actor_manager.cc) | Actor restart logic (2032 lines) |
| [`src/ray/raylet/node_manager.h`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/raylet/node_manager.h) | Raylet NodeManager (L70) |
| [`src/ray/raylet/placement_group_resource_manager.h`](https://github.com/ray-project/ray/blob/25da7108abbec7606e8e0ce057e3a5d22421850f/src/ray/raylet/placement_group_resource_manager.h) | C++ PG resource manager (L49) |

### Notebook References (this repo)

| Notebook | Concepts |
|----------|----------|
| [`notebooks/01_history_and_vision.py`](../notebooks/01_history_and_vision.py) | Actor model, PingPong, meshes, Ports, message ordering |
| [`notebooks/02_interactive_devx.py`](../notebooks/02_interactive_devx.py) | Single controller, SPMD, `serve()`, interactive development |
| [`notebooks/03_fault_tolerance.py`](../notebooks/03_fault_tolerance.py) | Supervision trees, `__supervise__`, TorchFT |
| [`notebooks/04_distributed_tensors.py`](../notebooks/04_distributed_tensors.py) | Mesh reshape, distributed tensor ops, reduce, inspect |
| [`notebooks/07_rdma_weight_sync.py`](../notebooks/07_rdma_weight_sync.py) | RDMABuffer, buffer lifetime and weight versions |
| [`notebooks/07b_weight_sync_deep_dive.py`](../notebooks/07b_weight_sync_deep_dive.py) | ibverbs, TCP fallback, RDMAAction, queue pairs |
