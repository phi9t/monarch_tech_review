# %% [markdown]
"""
# Remote failure detection and supervision

A caller can receive an endpoint exception, a sender can learn that an envelope failed, and a mesh owner can hear that an actor died. These observations carry different evidence. Start with a real actor, model the Rust controller's decisions under delayed updates, then enforce a recovery policy at a write destination.

## An exception with a working reply path

A request can fail while its actor remains able to serve the next request. Here the caller receives an `ActorError` and the actor preserves a count of attempted requests. An exception does not roll back state already changed by the endpoint.
"""

# %% Check for state after a failed request
from monarch.actor import Actor, ActorError, endpoint, this_proc


class Decoder(Actor):
    def __init__(self):
        self.attempts = 0

    @endpoint
    def decode(self, text):
        self.attempts += 1
        return int(text), self.attempts


decoder = this_proc().spawn("decoder", Decoder)
try:
    await decoder.decode.call_one("bad")
except ActorError as error:
    print("Received a reply carrying", error.exception)
else:
    raise AssertionError("The bad payload should fail")
reply = await decoder.decode.call_one("8")
print("Next result and attempts", reply)
assert reply == (8, 2)

# %% [markdown]
"""
## When delivery itself fails

Hyperactor [classifies delivery failures](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/mailbox.rs#L282-L407) as `InvalidReference`, `Undeliverable` or `Expired`. A stale process incarnation, unbound handler, stopped actor or protocol mismatch identifies a bad destination. A transport fault or a vanished port receiver belongs to the second class. Exhausting the envelope's hop budget belongs to the third.

A returned envelope can carry a chain of failures. Preserve the first cause when reporting an incident. A later failed return hop can obscure it. This Python model maps the first record to a diagnostic action. A transport fault alone leaves the application outcome uncertain.
"""


# %% Diagnose the root failure and preserve the full chain
def diagnose(chain):
    kind, reason = chain[0]
    if kind == "InvalidReference":
        return "check binding and actor incarnation"
    if kind == "Expired":
        return "inspect the forwarding route"
    if kind == "Undeliverable" and reason == "PortGone":
        return "check receiver lifetime"
    return "reconcile the request before retrying"


incidents = [
    [("InvalidReference", "ActorStopped"), ("Undeliverable", "PortGone")],
    [("Expired", "TTL")],
    [("Undeliverable", "Transport")],
    [("Undeliverable", "PortGone")],
]
for incident in incidents:
    print(incident, "→", diagnose(incident))
assert diagnose(incidents[0]) != diagnose(incidents[0][1:])

# %% [markdown]
"""
## Who handles it?

The [root client's hooks](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L2879-L2948) can override handling of a delivery event as a whole or specialize by failure kind. `_handle_delivery_failure_event` takes precedence over kind-specific hooks. Return true only when the application has handled the event. False leaves the default behavior in place. Native hooks run on the client actor's thread. Protect mutable state shared with the main thread.

Supervision follows ownership. A controller can report a member's failure to the owning actor. An unhandled [MeshFailure](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/supervision.rs#L71-L122) can fail that owner in turn, wrapping the original event. The next controller reports the new failure with its own attribution. Record the event subject separately from the reporting controller.

## Reconcile streams and polls

A controller receives live state updates and periodically polls for state. A delayed poll response might describe a rank before its latest transition. [HealthState::maybe_update](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/mesh_controller.rs#L132-L159) compares generations per rank. A newer observation of the same state advances the stored generation even though the method returns false. Equal generations may change the state.

Once a rank enters a [terminating resource state](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/resource.rs#L92-L127), that controller entry freezes. This includes `Stopping`, even though an actor can still be draining. The model uses names only and omits error details and timeout durations.
"""

# %% Replay late and duplicate status reports
terminating = {"Stopping", "Stopped", "Failed", "Timeout"}


def maybe_update(state, rank, status, generation):
    if rank in state:
        old, previous = state[rank]
        if old in terminating or previous > generation:
            return False
        changed = old != status
    else:
        changed = True
    state[rank] = (status, generation)
    return changed


health = {}
reports = [
    ("stream", 0, "Running", 3),
    ("poll", 0, "Running", 5),
    ("stream", 0, "Failed", 4),
    ("stream", 1, "Initializing", 1),
    ("poll", 1, "Running", 1),
    ("stream", 1, "Stopping", 2),
    ("poll", 1, "Stopped", 3),
]
for source, rank, status, gen in reports:
    changed = maybe_update(health, rank, status, gen)
    print(source, rank, status, gen, "changed", changed, "stored", health[rank])
assert health == {0: ("Running", 5), 1: ("Stopping", 2)}

# %% [markdown]
"""
## What a heartbeat proves

The [controller](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/mesh_controller.rs#L286-L357) sends failures to the owner, and both failures and clean stops to subscribers. An empty heartbeat reaches subscribers after a [processed poll](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/mesh_controller.rs#L752-L790) when no notification was emitted and no rank is terminating. A heartbeat shows that the monitor ran. It offers no evidence that a training step advanced. Silence also occurs during shutdown.
"""


# %% Predict heartbeat suppression for a processed poll
def after_poll(statuses, did_notify):
    flags = [s in terminating for s, _ in statuses.values()]
    heartbeat = not did_notify and not any(flags)
    reschedule = not all(flags)
    return heartbeat, reschedule


healthy = {0: ("Running", 5), 1: ("Running", 2)}
down = {0: ("Failed", 6), 1: ("Stopping", 2)}
for snapshot in (healthy, health, down):
    print(snapshot, "heartbeat and reschedule", after_poll(snapshot, False))
assert after_poll(healthy, True) == (False, True)
assert after_poll(health, False) == (False, True)
assert after_poll(down, False) == (False, False)

# %% [markdown]
"""
## Limit the impact to the affected slice

A [late subscriber](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_mesh/src/mesh_controller.rs#L958-L987) can receive a latched event containing the accumulated affected ranks. Sending one combined set avoids losing earlier ranks when updates coalesce. In a `MeshFailure`, an empty rank list means the entire mesh. Keep this separate from the heartbeat's absent event.
"""


# %% Find which ranks a subscriber must reconcile
def affected(watched, event):
    if event is None:
        return set()
    ranks = event["crashed_ranks"]
    return watched.intersection(ranks) if ranks else watched.copy()


watched = {2, 3}
for ranks in ([0], [0, 3], []):
    print("Reported", ranks, "affected", affected(watched, {"crashed_ranks": ranks}))
assert affected(watched, None) == set()
assert affected(watched, {"crashed_ranks": []}) == watched

# %% [markdown]
"""
## Fence a delayed writer

Suppose an owner replaces an unreachable worker. The old worker might still have a write in flight. Give each ownership term a monotonically increasing token. Advance the accepted term at the sink before authorizing the replacement. A stale request must be refused even if its payload looks valid.

This last actor implements an application policy. The token is independent of the controller's observation generation. A production sink needs durable, atomic checks and a trusted authority for advancing ownership. Repeated requests inside one term still need their own idempotency strategy.
"""


# %% Reject an update from the previous owner
class Sink(Actor):
    def __init__(self):
        self.term, self.value = 1, None

    @endpoint
    def advance(self, term):
        self.term = max(self.term, term)
        return self.term

    @endpoint
    def write(self, term, value):
        accepted = term == self.term
        if accepted:
            self.value = value
        return accepted, self.value


sink = this_proc().spawn("sink", Sink)
assert await sink.write.call_one(1, "initial") == (True, "initial")
assert await sink.advance.call_one(2) == 2
assert await sink.advance.call_one(1) == 2
print("Replacement", await sink.write.call_one(2, "fresh"))
late = await sink.write.call_one(1, "obsolete")
print("Delayed request", late)
assert late == (False, "fresh")
