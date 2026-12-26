# %% [markdown]
"""
# Hyperactor from the inside

What does a sender need to reach one actor? Follow an address into a typed port and the receiver's mailbox. The channel example sends real Python messages. The remaining cells model the corresponding Rust types and decision points in Python.

## Identity and location

An [ActorId](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/id.rs#L595-L642) combines a process identity and an actor UID. A port ID adds a port within that actor. An [ActorAddr](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/addr.rs#L317) adds routing location. For ordinary instances a friendly label can recur while a fresh UID distinguishes incarnations. Singleton IDs deliberately use label-based identity.

Model an ordinary restart at a reused location. A lookup by label alone would silently deliver an old request to the new instance.
"""

# %% Separate an actor ID from its route
from typing import NamedTuple


class Identity(NamedTuple):
    proc: str
    uid: int


class Address(NamedTuple):
    actor: Identity
    location: str


old = Address(Identity("p1", 401), "host-a")
new = Address(Identity("p1", 402), "host-a")
live = {"scorer": new}
print("Old", old, "Current", live["scorer"])
assert old.location == new.location and old.actor != new.actor
assert old.actor != Identity("p2", 401)

# %% [markdown]
"""
## What a typed reference guarantees

[ActorRef<A>](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/ref_.rs#L49-L99) holds an address plus a phantom type. Rust only permits `port::<M>()` when the actor supports `RemoteHandles<M>` and the message satisfies `RemoteMessage`. The resulting `PortRef<M>` names a handler port. Calling `attest` on a raw address puts responsibility for that type claim on the caller. A downcast to a local handle requires the actor to reside in the caller's proc.

This model checks type compatibility dynamically so you can trigger the equivalent of a rejected binding. Even a compatible binding can point to a dead actor.
"""


# %% Test protocol and liveness independently
def route(destination, message, handlers):
    if message not in handlers:
        return "unsupported message type"
    if destination not in live.values():
        return "stale reference"
    return "eligible for delivery"


protocol = {"Score", "Reset"}
outcomes = [
    route(new, "Score", protocol),
    route(new, "Train", protocol),
    route(old, "Score", protocol),
]
print(outcomes)
assert len(set(outcomes)) == 3

# %% [markdown]
"""
## Two return paths

[Mailbox::open_port](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/mailbox.rs#L1842-L1886) allocates a numbered port and a sequenced, unbounded queue. Senders can share the port. Its receiver stays with the consumer. This contrasts with a method's stable type-based handler port. An unbounded queue means a slow reader can accumulate messages. A high-volume service needs explicit limits on outstanding work.

Give every actor the same Python channel. Each sends a progress message and separately returns a value through the endpoint reply path. Match by request and rank since the two paths can be observed in different orders.
"""

# %% Reconcile a channel with a batch result
import asyncio

from monarch.actor import Actor, Channel, current_rank, endpoint, this_host


class Reporter(Actor):
    @endpoint
    def report(self, request, port):
        rank = current_rank()["worker"]
        port.send((request, rank))
        return request, rank, rank * rank


count = 3
workers = this_host().spawn_procs({"worker": count}).spawn("reporter", Reporter)
progress, inbox = Channel.open()
results = await workers.report.call("step-4", progress)
events = [await asyncio.wait_for(inbox.recv(), timeout=10) for _ in range(count)]
print("Channel arrival order", events)
print("Endpoint results", list(results.values()))
assert sorted(events) == sorted((req, r) for req, r, _ in results.values())

# %% [markdown]
"""
## How long can an envelope circulate?

A [MessageEnvelope](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/mailbox.rs#L496-L547) includes a sender, destination port address, payload, headers, delivery failure history and a TTL. A relay can inspect routing metadata without constructing a Python value. At the checked [post boundary](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/mailbox.rs#L1080), zero expires the envelope. Otherwise the budget decreases by one before forwarding to the unchecked implementation.

Treat each arrow in a route as one checked post. This TTL counts hops. A stalled handler can consume time without spending a hop.
"""


# %% Find the last reachable mailbox
def follow(next_hop, ttl):
    node, trace = "A", ["A"]
    while node in next_hop:
        if ttl == 0:
            return "expired", trace
        ttl -= 1
        node = next_hop[node]
        trace.append(node)
    return "arrived", trace


straight = {"A": "B", "B": "C"}
loop = {**straight, "C": "A"}
for budget in range(4):
    print(budget, follow(straight, budget), follow(loop, budget))
assert follow(straight, 2)[0] == "arrived"
assert follow(straight, 1)[0] == "expired"
assert len(follow(loop, 8)[1]) == 9

# %% [markdown]
"""
## Delivered, processing or done?

A transport acknowledgement concerns delivery. For evidence of application completion, make the handler return a result after the relevant work. The [ActorStatus](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/actor.rs#L887-L915) enum distinguishes initialization, idle time, processing with start time and optional handler metadata, draining, and termination. `Client` means the caller drives its mailboxes manually. `Unknown` indicates missing status information.

Replay sampled status reports. Real observations may skip intermediate states. Only `Stopped` and `Failed` are terminal here. The mesh controller in chapter 16 uses a different test when reconciling resources.
"""

# %% Detect unfinished shutdown from observed status
terminal = {"Stopped", "Failed"}
prefix = ["Created", "Initializing", "Idle", "Processing"]
traces = {
    "clean": prefix + ["Idle", "Stopping", "Stopped"],
    "draining": prefix + ["Stopping"],
    "fault": prefix + ["Failed"],
    "manual": ["Client"],
}
finished = set()
for name, statuses in traces.items():
    if statuses[-1] in terminal:
        finished.add(name)
    print(name, "→".join(statuses), "terminal", name in finished)
assert finished == {"clean", "fault"}
