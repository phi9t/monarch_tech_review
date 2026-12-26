# %% [markdown]
"""
# Follow one send across three processes

An actor call returns three values. A trace query reports twelve rows. Did the handler run four times per worker? Reproduce the call, then reconstruct the trace from a small native recording.

The first cell runs here. The next three cells use selected rows captured from the same workload on **torchmonarch 0.8.1** on one Linux host. IDs have short aliases and times are microseconds relative to the send. They describe one native run, independent of any edits you make or timing in your browser.
"""

# %% Send one request to three shards
import logging

from monarch.actor import Actor, current_rank, endpoint, this_host


class Batch(Actor):
    @endpoint
    def cost(self, x):
        rank = current_rank().rank
        logging.getLogger("lab").warning("ops_lab=%s", rank)
        return rank, x + rank


procs = this_host().spawn_procs({"shard": 3})
try:
    batch = procs.spawn("ops_lab", Batch)
    replies = dict((await batch.cost.call(7)).values())
    print("Reply by rank", replies)
    assert replies == {0: 7, 1: 8, 2: 9}
finally:
    await procs.stop()

# %% [markdown]
"""
## Capture the native rows

The recording used a fresh `LocalJob` with `job.enable_telemetry(TelemetryConfig(host_metrics_interval_secs=0, gpu_metrics_interval_secs=0), mesh_admin_config=MeshAdminConfig(admin_addr="127.0.0.1:0"))` before `state = job.state(cached_path=None)`. Import those classes from `monarch.job`. Spawn the processes on `state.hosts`, allow time for export and read `state.query_engine_client.query(sql)["rows"]` while the job is live. Poll for the expected IDs with a deadline. Always release a disposable job with `job.kill()`.

Start with `SELECT m.id, m.correlation_id, s.status, s.timestamp_us FROM messages m JOIN message_status_events s ON s.message_id = m.id WHERE m.endpoint = 'cost' ORDER BY s.timestamp_us`. Filter to one send if the endpoint ran repeatedly.

`sent_messages.id` identifies one outbound send. Multiple receiver rows in `messages` can share that `correlation_id`. Each receiver has its own `messages.id`. A sender span can have a correlation ID with no received message. Inspect [span and event fields](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_telemetry_schema/src/lib.rs#L96-L145) and [message fields](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_telemetry_schema/src/lib.rs#L209-L277).
"""

# %% Count the rows produced by two different joins
from collections import namedtuple

Message = namedtuple("Message", "id correlation_id to_actor_id endpoint")
Span = namedtuple("Span", "name actor message_id correlation_id timestamp_us")
Event = namedtuple("Event", "actor message_id timestamp_us")
send = {"id": "S", "timestamp_us": 0}
messages = [Message(f"M{i}", send["id"], f"A{i}", "cost") for i in range(3)]
spans = [Span("call", "client", None, "S", -352529)]
spans += [
    Span("python_user_span", f"proc{i}", f"M{i}", "S", stamp)
    for i, stamp in enumerate([987, 427, 694])
]
events = [Event(f"proc{i}", f"M{i}", stamp) for i, stamp in enumerate([1111, 557, 808])]
pairs = [
    (m, s) for m in messages for s in spans if m.correlation_id == s.correlation_id
]
matched = [(m, s) for m, s in pairs if m.id == s.message_id]
print("Correlation only", len(pairs), "· receiver-specific", len(matched))
for message, span in matched:
    logs = [e.timestamp_us for e in events if e.message_id == message.id]
    print(message.to_actor_id, span.name, span.timestamp_us, "logged at", logs)
assert (len(pairs), len(matched)) == (12, 3)

# %% [markdown]
"""
## Which clock are we reading?

`messages.to_actor_id` joins to `actors.id`. The strings in `spans.actor` and `events.actor` instead join to `actors.full_name`, abbreviated here as `proc0` through `proc2`. A handler may create many nested spans and many events. Aggregate by message before counting calls.

The caller span began about 353 ms before the recorded send. That interval precedes receiver activity and needs separate investigation. Within each worker, compare the transitions from **queued** to **active** to **complete**. The active interval includes runtime work around the Python handler. The final receiver completion still excludes the trip back to the caller.
"""

# %% Split the queue wait from the active interval
Status = namedtuple("Status", "message_id status timestamp_us")
transitions = ("queued", "active", "complete")
observed = [(530, 697, 1204), (274, 293, 766), (527, 574, 899)]
statuses = [
    Status(f"M{i}", phase, t)
    for i, stamps in enumerate(observed)
    for phase, t in zip(transitions, stamps)
]


def intervals(rows, message_id):
    stamps = {r.status: r.timestamp_us for r in rows if r.message_id == message_id}
    if not all(k in stamps for k in transitions):
        return None
    queued, active, complete = (stamps[k] for k in transitions)
    assert queued <= active <= complete
    return active - queued, complete - active


durations = {m.id: intervals(statuses, m.id) for m in messages}
for key, (wait, active) in durations.items():
    print(f"{key} waited {wait:3} µs · active {active:3} µs")
viz({key: active for key, (_, active) in durations.items()})
assert durations["M0"] == (167, 507)

# %% [markdown]
"""
## The missing tail

The host-local telemetry service receives Arrow batches over a Unix socket. Distributed queries use DataFusion to scan the participating hosts. Delivery is best effort. An overloaded queue, a missing host or expired rows can change the apparent slowest receiver. On separate machines, clock skew can also distort a subtraction across hosts.

Remove one completion from the recording. What would a query restricted to successful observations have reported?
"""

# %% Detect when the slowest observation disappears
partial = [s for s in statuses if not (s.message_id == "M0" and s.status == "complete")]


def report(rows):
    samples = [intervals(rows, m.id) for m in messages]
    valid = [v[1] for v in samples if v is not None]
    print(
        f"{len(valid)}/{len(samples)} complete · observed max", max(valid, default=None)
    )
    return max(valid) if valid and len(valid) == len(samples) else None


assert report(statuses) == 507
assert report(partial) is None

# %% [markdown]
"""
## Measure throughput without counting a request twice

For native instrumentation, import `get_meter` from `monarch.actor`, create `requests = get_meter().create_counter("batch.requests")` once, then call `requests.add(1, {"outcome": "ok"})`. The process-wide provider has independent readers for job-local data and an optional external OTLP endpoint. The latter uses `OTEL_EXPORTER_OTLP_ENDPOINT`.

Job-local `metric_sums` uses **delta** intervals. Group by resource, scope, name, unit and attributes before combining compatible intervals. Keep the typed numeric column. Counter deltas can be added. Gauges represent sampled values. Combining histograms requires compatible bucket boundaries. The next example uses invented counts for one resource, scope and instrument.
"""

# %% Compare interval totals and series cardinality
# Each row is (interval number, outcome, counter delta).
deltas = [(0, "ok", 16), (0, "retry", 2), (1, "ok", 24), (1, "retry", 1)]
totals = {key: sum(v for _, k, v in deltas if k == key) for key in ("ok", "retry")}
print("Counts", totals)
bounded = len(totals)
unique_attempts = sum(totals.values())
print("Series by outcome", bounded, "· by unique attempt ID", unique_attempts)
assert totals == {"ok": 40, "retry": 3}
assert bounded < unique_attempts

# %% [markdown]
"""
## Keep a trace for review

During the workload, use `monarch profile "$TELEMETRY_URL" --time 2s --output /tmp/new.pftrace` with `state.telemetry_url` and a fresh output name. In Perfetto follow one caller's arrows to all handler tracks. Look for delayed entry, long active intervals and caller-side gaps separately.

For longer analysis, set `TelemetryConfig(persist_dir=...)` before launch. Preserve the per-host frame files under the apply ID. With a matching build, inspect `monarch query --dir "$ROOT/$ID" 'SHOW TABLES'`. In-memory expiry and on-disk lifetime differ. A clean shutdown cannot restore frames dropped earlier.

Read [distributed SQL](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/distributed-telemetry.md#L137-L220), [metric export](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/metrics.md#L46-L127), [profiling](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/profiling.md#L31-L109) and [persistent frames](https://github.com/meta-pytorch/monarch/blob/v0.8.1/docs/source/telemetry-persistence.md#L34-L103).
"""
