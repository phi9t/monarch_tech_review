# %% [markdown]
"""
# What survived the telemetry pipeline?

Estimate a tail percentile, recover a span's active time and test the effect of an interrupted file write. The goal is to understand exactly which conclusions survive partial data.

This lab uses a second **native 0.8.1 CPU capture** of the three-shard `Batch.cost` workload from chapter 19. We saved selected measurements and frame lengths, removing machine names and identifiers. All analysis runs in Python here. The original Arrow batches stay outside this notebook.

## Record enough to replay

On a fresh native `LocalJob` call `enable_telemetry` with `TelemetryConfig(persist_dir=root, host_metrics_interval_secs=0, gpu_metrics_interval_secs=0)` before connecting. Here we disabled resource sampling to isolate actor traffic. For saturation studies keep samplers on and record their intervals. Use `client_persist_dir` when the controller needs its own storage path.

Each actor constructed `self.reads = get_meter().create_histogram("lab.tokens")` using `monarch.actor.get_meter`. For each value below it executed `self.reads.record(amount, {"operation": "decode"})`. After two seconds for periodic collection, we queried the job, stopped the processes, then closed the allocation and read the persisted data.
"""

# %% Reconcile three native histogram rows with the workload
values = {i: [3, 8, 15 + i, 28, 111 + i] for i in range(3)}
# Projections of metric_histograms sorted by sum_f64. The bucket vectors matched.
bounds = [0, 5, 10, 25, 50, 75, 100, 250, 500, 750, 1000, 2500, 5000, 7500, 10000]
counts = [0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
rows = [
    {
        "temporality": "delta",
        "count": 5,
        "sum_f64": total,
        "bounds": bounds.copy(),
        "buckets": counts.copy(),
    }
    for total in [165.0, 167.0, 169.0]
]
raw = sorted(x for seq in values.values() for x in seq)
assert sum(r["sum_f64"] for r in rows) == sum(raw)
assert sum(r["count"] for r in rows) == len(raw)
print("Measurements", len(raw), "· mean tokens", sum(raw) / len(raw))

# %% [markdown]
"""
## Bound a percentile

Use `SELECT name, temporality, count, sum_f64, bounds_json, bucket_counts_json FROM metric_histograms WHERE name = 'lab.tokens'`. Parse the two JSON arrays. OpenTelemetry explicit buckets include the upper boundary and have one overflow bucket. Combining compatible delta rows across workers gives a workload distribution. Check instrument identity, dimensions and collection windows before adding counts. A cumulative export on a different reader would require different handling.

The external OTLP path exports independently. Connecting both readers to monitoring infrastructure and summing the two copies can double-count the workload. Compare [the exporter](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_telemetry/src/metrics_table.rs#L200-L248) with [the stored schema](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_telemetry_schema/src/lib.rs#L305-L355).
"""

# %% Merge buckets before estimating p95
from math import ceil, inf


def percentile_range(samples, q):
    assert 0 < q <= 1
    edges = samples[0]["bounds"]
    merged = [0] * (len(edges) + 1)
    for row in samples:
        assert row["temporality"] == "delta" and edges == row["bounds"]
        assert sum(row["buckets"]) == row["count"]
        merged = [a + b for a, b in zip(merged, row["buckets"], strict=True)]
    target = ceil(q * sum(merged))
    assert target > 0
    for i, count in enumerate(merged):
        target -= count
        if target <= 0:
            return ([-inf] + edges)[i], (edges + [inf])[i]


q = 0.95
low, high = percentile_range(rows, q)
exact = raw[ceil(q * len(raw)) - 1]
print(f"Histogram gives ({low}, {high}] · exact from inputs {exact}")
assert low < exact <= high

# %% [markdown]
"""
## A span can leave and re-enter

For the captured `cost` messages, the offline query joined `spans s JOIN span_events e ON e.process_id = s.process_id AND e.id = s.id`. Restrict `s.message_id` to `messages.id` for the endpoint and order events within each span by time. The next rows are offsets in microseconds from `s.timestamp_us` for three `python_user_span` records, in message ID order.

The span's lifetime includes gaps outside its entered intervals. Entered time can itself include waits. Neither quantity directly measures GPU kernel duration.
"""

# %% Distinguish entered time from elapsed lifetime
offsets = [(22, 271, 319), (28, 264, 277), (1, 156, 157)]


def entered(events):
    start, active = None, 0
    for event, stamp in events:
        if event == "enter" and start is None:
            start = stamp
        elif event == "exit" and start is not None:
            active += stamp - start
            start = None
        elif event == "close" and start is None:
            return active, stamp
        else:
            return None
    return None


series = [list(zip(("enter", "exit", "close"), times)) for times in offsets]
for seq in series:
    print("Entered and lifetime in µs", entered(seq))
viz({f"span {i}": entered(seq)[0] for i, seq in enumerate(series)})
assert entered(series[0]) == (249, 319)
assert entered(series[0][1:]) is None

# %% [markdown]
"""
This calculator assumes one sequence of non-overlapping intervals per span. Concurrent entries require more information. A missing enter invalidates the pair. Before averaging, measure how many complete groups survive.

Suppose a periodic sampler takes one observation per millisecond while a short handler runs every millisecond. The next model shifts only the sampling phase. It illustrates a pitfall of interpreting sparse resource samples or stack snapshots as exact utilization.
"""

# %% Show phase bias in a synthetic periodic workload
period, busy = 1000, 150


def observed_busy(interval, phase, n=1000):
    return sum((phase + k * interval) % period < busy for k in range(n)) / n


for step in (1000, 997):
    samples = [observed_busy(step, phase) for phase in (0, 500)]
    print("Interval in µs", step, "· sampled busy fractions", samples)
assert observed_busy(1000, 0) == 1 and observed_busy(1000, 500) == 0
assert observed_busy(997, 0) == busy / period

# %% [markdown]
"""
## Read the last segment

For this capture `monarch query --dir "$ROOT/$ID" 'SHOW TABLES'` reported one clean collector with 7,131 rows across 119 frames, including the end marker. Its segment was 1,286,609 bytes. The final ten frame lengths follow. Each envelope stores a big-endian 16-bit name length, UTF-8 table name, big-endian 32-bit payload length and the payload.

The model substitutes zeros for each Arrow payload. It tests **framing only**. Native readback also validates the payload. The final control frame is named `__end` with zero payload.
"""

# %% Rebuild the measured tail with opaque placeholder bytes
from struct import pack, unpack_from

tail = [
    ("metric_histograms", 25480),
    ("metric_sums", 28936),
    ("actor_status_events", 1544),
    ("events", 19912),
    ("message_status_events", 1800),
    ("messages", 1928),
    ("sent_messages", 1800),
    ("span_events", 8712),
    ("spans", 4680),
    ("__end", 0),
]


def frame(name, length):
    key = name.encode()
    return pack(">H", len(key)) + key + pack(">I", length) + bytes(length)


data = b"".join(frame(*entry) for entry in tail)
print("Tail begins at byte", 1286609 - len(data), "· tail bytes", len(data))
assert len(frame("__end", 0)) == 11

# %% [markdown]
"""
## Distinguish an interrupted frame from an interrupted job

Cut exactly eleven bytes to remove only the close marker. Then cut twelve. How many complete data frames survive in each case? A genuine reader stops at the first damaged frame within a segment. Scanning for a plausible header inside arbitrary payload bytes could invent records.
"""


# %% Measure loss at three different cut points
def inspect_tail(buf):
    pos, names = 0, []
    while pos < len(buf):
        if pos + 2 > len(buf):
            break
        n = unpack_from(">H", buf, pos)[0]
        boundary = pos + 2 + n
        if not 1 <= n <= 256 or boundary + 4 > len(buf):
            break
        name = buf[pos + 2 : boundary].decode()
        size = unpack_from(">I", buf, boundary)[0]
        end = boundary + 4 + size
        if end > len(buf) or size > 16 * 1024**2 or (not size and name != "__end"):
            break
        names.append(name)
        pos = end
    return len(names), names[-1:] == ["__end"], len(buf) - pos


for cut in [0, 11, 12]:
    print(
        "Removed bytes",
        cut,
        "· frames, clean, torn bytes",
        inspect_tail(data[: len(data) - cut]),
    )
assert inspect_tail(data) == (10, True, 0)
assert inspect_tail(data[:-11]) == (9, False, 0)
assert inspect_tail(data[:-12]) == (8, False, 4690)

# %% [markdown]
"""
The writer's 200 ms flush and 5 s sync intervals are scheduling defaults. They cannot bound data loss. A full 10,000-batch queue can drop data even when the final marker survives. Collect each root once, replay with the writing build and inspect the summary for every collector. Use `monarch dashboard open "$ROOT/$ID" --port 0` to inspect the offline data.

Follow the [writer queue](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_distributed_telemetry/src/persist.rs#L41-L128), [frame reader](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_telemetry_schema/src/frame.rs#L92-L135), [Arrow decoder](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_telemetry_schema/src/frame_log.rs#L157-L232) and [offline engine](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/job/persisted_telemetry.py#L112-L131).
"""
