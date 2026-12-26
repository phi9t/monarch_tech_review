# %% [markdown]
"""
# From Python to the wire

Follow a batch call through the Python descriptor, Rust sender, serialized payload, reply port and result mesh. Run the actor examples on the browser backend. The buffer and reference experiments below are Python models of specific native implementation choices.

## One request, several replies

An endpoint descriptor binds a method to a target mesh. On native Monarch, [call_batch_future](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/endpoint.rs#L1126-L1208) captures the calling actor and target extent, assigns a correlation ID, opens a reduction port and starts collecting responses. The correlation ID identifies the request across ranks. The coordinates distinguish replies to that request. Dropping the future does not cancel work already dispatched.
"""

# %% Inspect rank-indexed replies
from monarch.actor import Actor, current_rank, endpoint, this_host, this_proc


class Scorer(Actor):
    def __init__(self):
        self.rank = current_rank()["worker"]

    @endpoint
    def score(self, data, *, bias=0):
        data.append(self.rank)
        return sum(data) + bias


scorers = this_host().spawn_procs({"worker": 3}).spawn("scorer", Scorer)
batch = [3, 5]
pending = scorers.score.call(batch, bias=10)
scores = await pending
print("Caller still owns", batch)
for point, value in scores.items():
    print(point, value)
assert batch == [3, 5]
assert scores.item(worker=2) == sum(batch) + 2 + 10

# %% [markdown]
"""
## Where a call can fail

The [Rust endpoint sender](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/endpoint.rs#L1468-L1545) calls back into Python. [_create_endpoint_message](https://github.com/meta-pytorch/monarch/blob/v0.8.1/python/monarch/_src/actor/actor_mesh.py#L938-L1009) binds arguments against the method signature and packs positional and keyword arguments with a cloudpickle-based serializer. The Rust [PythonMessage](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/actor.rs#L369-L377) carries a kind, a multipart payload and a separate vector of mesh references. For an ordinary call, `CallMethod` holds the method specifier, optional reply port and optional correlation ID.

On the [receiving side](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/actor.rs#L647-L726), the direct path attaches the cast rank to the reply route. An indirect call can retrieve tensor-related local state from a broker using a one-use port and rebuild the argument layout. A method name alone cannot tell a relay how to unpack those arguments.

Binding checks the argument list. An annotation by itself does not validate a payload. Passing a positional value to a keyword-only argument should fail before the worker computes a score.
"""

# %% Put the bias in the wrong slot
try:
    await scorers.score.call(batch, 10)
except TypeError as error:
    print("Signature rejected the call", error)
else:
    raise AssertionError("Expected a keyword-only argument error")

# %% [markdown]
"""
## What gets copied?

A pickle writer can issue thousands of tiny writes. Each independent fragment costs metadata and traversal time. [Buffer::write](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/buffers.rs#L154-L182) batches small writes and flushes pending bytes before retaining a large fragment. The default threshold is 256 bytes. An immutable Python bytes object can keep its backing storage. Mutable inputs need a snapshot. This saving concerns the serialization buffer alone. A transport can still copy the bytes again.

Model the boundary by changing the threshold. The sum of fragment sizes must stay constant. Watch which writes can keep their original owners.
"""


# %% Model a segmented serialization buffer
def fragments(writes, threshold):
    parts, small = [], bytearray()
    for chunk in writes:
        if len(chunk) < threshold:
            small.extend(chunk)
            continue
        if small:
            parts.append(bytes(small))
            small.clear()
        parts.append(chunk if isinstance(chunk, bytes) else bytes(chunk))
    if small:
        parts.append(bytes(small))
    return parts


immutable = b"X" * 256
editable = bytearray(b"Y" * 512)
writes = [b"a", b"b", immutable, editable, b"c", b"d"]
expected = b"".join(writes)
for limit in (1, 256, 257, 1024):
    parts = fragments(writes, limit)
    print(
        limit, [len(p) for p in parts], "retained", any(p is immutable for p in parts)
    )
    assert b"".join(parts) == expected
frozen = fragments(writes, 256)
editable[0] = 0
assert b"".join(frozen) == expected

# %% [markdown]
"""
## Passing an actor inside a reply

A handle returned by an endpoint still addresses the same remote state. Try changing the rank in the slice. The directory does not need to know the methods of the object it returns.
"""


# %% Round-trip an actor mesh through a dictionary
class Directory(Actor):
    @endpoint
    def lookup(self, mesh):
        return {"route": mesh}


directory = this_proc().spawn("directory", Directory)
entry = await directory.lookup.call_one(scorers)
selected = 1
via_directory = await entry["route"].slice(worker=selected).score.call_one(batch)
print("Routed score", via_directory)
assert via_directory == sum(batch) + selected

# %% [markdown]
"""
## Equal bytes can mean different things

Native [reference serialization](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/pickle.rs#L9-L84) places indexed references alongside the pickle body. In multipart encoding each actor, proc or host mesh occupies a [typed part](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/actor.rs#L262-L281). A [pending message](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/pickle.rs#L639) can carry holes until the sender resolves those slots. Measuring only the body omits this table. Comparing only the body can collapse two different routes into one.

The model below replaces the actual wire encoding with one slot index. Group adjacent identical payloads as a relay might. An unsafe grouping silently reroutes rank 2. A safe implementation can also simply decline to merge payloads carrying references.
"""

# %% Demonstrate a bad coalescing rule
from itertools import groupby

replies = [(b"slot0", ("east",)), (b"slot0", ("east",)), (b"slot0", ("west",))]


def expand_runs(records, key):
    result = []
    for _, members in groupby(records, key):
        run = list(members)
        route = run[0][1][0]
        result.extend([route] * len(run))
    return result


unsafe = expand_runs(replies, lambda record: record[0])
safe = expand_runs(replies, lambda record: record)
print("Body only", unsafe)
print("Body and table", safe)
assert unsafe != safe and safe == ["east", "east", "west"]

# %% [markdown]
"""
## Receiving the result

The [reply overlay](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/actor.rs#L166-L196) stores rank ranges as keys and result or exception payloads as values. Adjacent ranks can share a run without losing their coordinates.

The [native response collector](https://github.com/meta-pytorch/monarch/blob/v0.8.1/monarch_hyperactor/src/endpoint.rs#L525-L588) can defer decoding ordinary Python values until access. A batch with side references requires eager decoding of the runs in the caller's context. A port needs the correct sender identity even if another task later observes the result. This is why reading a single rank from a large batch can have very different decoding costs depending on the value types. To avoid dispatching to unwanted ranks, slice the actor mesh before calling it.
"""
