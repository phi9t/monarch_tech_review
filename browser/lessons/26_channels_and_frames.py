# %% [markdown]
"""
# Channels, framing and reconnects

Chapter 15 looked at routes across a mesh. Now zoom in on a single native channel between two points. Reconstruct byte boundaries, lose an acknowledgement and replay the session. All cells here work on local bytes or modeled queues. They open no sockets. The framing cells reproduce the header layout at v0.8.1 with short stand-ins for serialized bodies. In the browser, the compiled Rust header writers and receive decisions run alongside the Python model.

## What the channel promises

[Tx and Rx](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel.rs#L477-L525) carry a particular message type. A sender can `post` and ignore completion, `try_post` for a receipt, or await `send` for delivery. A receiver consumes with `recv`. A broken receiver must be discarded. A graceful `join` flushes pending acknowledgements. The Python `Channel.open()` examples in earlier chapters expose actor ports at a different layer.

## The connection preamble

A [LinkInit](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net.rs#L119-L195) precedes framing on this native stream path. Its magic selects simplex or duplex operation. The next eight bytes carry a big-endian session ID. The final byte identifies the physical stream within the session. A replacement connection can resume the same session. A multiplexing listener can select a protocol before reading any application payload.
"""

# %% Read and write the 13-byte preamble
import struct

import monarch

core = getattr(monarch, "browser_wasm", None)
preamble = struct.Struct(">4sQB")
protocols = {b"SMP\0": "simplex", b"DPX\0": "duplex"}


def read_init(data):
    magic, session, stream = preamble.unpack(data)
    if magic not in protocols:
        raise ValueError("unknown protocol")
    return protocols[magic], session, stream


session_id = 0x0102030405060708
for magic, mode in protocols.items():
    header = preamble.pack(magic, session_id, 0)
    print(header.hex(" "), read_init(header))
    if core is not None:
        protocol = int(mode == "duplex")
        hi, lo = divmod(session_id, 2**32)
        assert header == bytes(
            core.wire_link_byte(protocol, hi, lo, 0, i) for i in range(13)
        )
    assert len(header) == 13
    assert read_init(header) == (mode, session_id, 0)

# %% [markdown]
"""
## A byte stream can split anywhere

[FrameReader](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net/framed.rs#L25-L110) reads a one-byte tag and a seven-byte big-endian body length. Simplex uses tag 0. Duplex uses tags 0 and 1 to distinguish logical channels going in opposite directions. A tag identifies a logical channel independently of the stream ID.

A read can return part of a header, a partial body or multiple frames. The native reader keeps partial progress across cancellation. This model retains incomplete input between calls and copies bytes for clarity.
"""


# %% Split two frames at every possible byte
def frame(tag, body):
    header = bytes([tag]) + len(body).to_bytes(7, "big")
    if core is not None:
        hi, lo = divmod(len(body), 2**32)
        compiled = bytes(core.wire_frame_byte(tag, hi, lo, i) for i in range(8))
        assert compiled == header
        return compiled + body
    return header + body


def feed(buffer, chunk, limit=32):
    buffer.extend(chunk)
    frames = []
    while len(buffer) >= 8:
        size = int.from_bytes(buffer[1:8], "big")
        if size > limit:
            raise ValueError("frame too large")
        if len(buffer) < 8 + size:
            break
        frames.append((buffer[0], bytes(buffer[8 : 8 + size])))
        del buffer[: 8 + size]
    return frames


messages = [(0, b"work"), (1, b"reply")]
wire = b"".join(frame(*m) for m in messages)
for cut in range(len(wire) + 1):
    pending = bytearray()
    output = feed(pending, wire[:cut]) + feed(pending, wire[cut:])
    assert output == messages and not pending
print("Verified", len(wire) + 1, "split positions", output)

# %% [markdown]
"""
## When to discard the reader

A clean EOF is possible at a frame boundary. EOF inside a frame means truncation. A length above the configured limit is fatal as soon as the header is complete. Guessing at the next boundary would risk treating payload bytes as a header. The 32-byte cap in this experiment is deliberately tiny.
"""


# %% Distinguish partial input from an invalid length
def finish(data):
    buffer = bytearray()
    frames = feed(buffer, data)
    if buffer:
        raise EOFError("incomplete frame")
    return frames


for packet, expected in [
    (wire[:3], EOFError),
    (wire[:-1], EOFError),
    (frame(0, bytes(33))[:8], ValueError),
]:
    try:
        finish(packet)
    except expected as error:
        print(len(packet), "bytes →", error)
    else:
        raise AssertionError("Expected the reader to fail")
assert finish(b"") == [] and finish(wire) == messages

# %% [markdown]
"""
## Sequence numbers and lost acknowledgements

The single-stream [receiver loop](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net/session.rs#L795-L884) decodes multipart bincode frames. It advances its expected sequence after placing a message on the delivery queue. It ignores older sequences. A forward gap is a sequence error. A fresh receiver expecting zero sees a nonzero first message as an unknown session.

The receiver can batch acknowledgements by time or message count. On reconnect it can immediately acknowledge the previously delivered prefix. [Ack(k)](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net/session.rs#L641-L678) lets the sender complete receipts through sequence k, inclusive. Handler execution may still be pending.
"""


# %% Replay after an acknowledgement disappears
def accept(expected, seq):
    if core is not None:
        assert 0 <= expected < 2**32 and 0 <= seq < 2**32
        code = core.wire_accept(expected, seq)
        assert 0 <= code <= 3
        return expected + (code == 0), (
            "deliver",
            "duplicate",
            "UnknownSession",
            "SequenceError",
        )[code]
    if seq < expected:
        return expected, "duplicate"
    if seq > expected:
        return expected, "UnknownSession" if expected == 0 else "SequenceError"
    return expected + 1, "deliver"


unacked = [0, 1, 2]
unsent = [3, 4]
expected, delivered = 0, []
for attempt in (unacked, unacked + unsent):
    for seq in attempt:
        expected, action = accept(expected, seq)
        print(seq, action)
        if action == "deliver":
            delivered.append(seq)
ack = expected - 1
remaining = [seq for seq in unacked + unsent if seq > ack]
print("Cumulative ack", ack, "remaining", remaining)
assert delivered == list(range(5)) and not remaining
assert accept(0, 2)[1] == "UnknownSession"
assert accept(1, 2)[1] == "SequenceError"
if core is not None:
    # Multi-stream acknowledgements advance only over a contiguous prefix.
    arrivals = [2, 0, 2, 1, 4, 3]
    packed = sum(seq << (4 * i) for i, seq in enumerate(arrivals))
    progress = [core.wire_watermark(packed, n) for n in range(len(arrivals) + 1)]
    print("Rust contiguous prefix (-1 means empty)", progress)
    assert progress == [-1, -1, 0, 0, 2, 2, 4]

# %% [markdown]
"""
## Reconnection has limits

On a recoverable I/O error the [ordered sender](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net.rs#L852-L929) backs off and prepends outstanding messages to the outbox, retaining sequence order. Rejection, a closed receiver or an unknown session can terminate this route. A sender cannot infer durable application state from the disappearance of session memory.

Compare two recoveries. Losing only the connection leaves a receiver able to suppress duplicates. Losing the session itself removes that evidence. Replay starting at zero can now look like fresh work. Applications need their own durable request IDs when repeating a side effect is costly.
"""


# %% Compare a resumed session with a fresh receiver
def replay(next_seq, retransmit):
    actions = []
    for seq in retransmit:
        next_seq, action = accept(next_seq, seq)
        actions.append(action)
        if action in {"UnknownSession", "SequenceError"}:
            break
    return actions


resumed = replay(3, [0, 1, 2, 3])
fresh = replay(0, [0, 1, 2, 3])
print("Resumed", resumed, "fresh", fresh)
assert resumed.count("deliver") == 1 and fresh.count("deliver") == 4
assert replay(0, [2, 3]) == ["UnknownSession"]

# %% [markdown]
"""
## Flow control and memory

The [send loop](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net/session.rs#L1369-L1468) handles acknowledgements, the oldest outstanding timeout, write progress and new application messages. Completing a write moves a message to the unacknowledged queue. The application-facing queue in this path is unbounded, so limiting in-flight work at the producer matters. A separate [unordered multi-stream path](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/channel/net.rs#L523-L555) distributes serialization across writers. The single-stream gap rule above does not describe that path.

Add an application limit of W outstanding receipts. Assume fixed-size messages, an ideal link, one acknowledgement round trip per window and no overlapping batches. Compare payload retained by a full window to its idealized throughput. This is a capacity calculation, independent of any measured Monarch performance.
"""

# %% Trade memory for outstanding work
payload_kib = 64
round_trip_ms = 8
rates = {}
for window in (1, 4, 16, 64):
    mib = payload_kib * window / 1024
    rates[str(window)] = mib * 1000 / round_trip_ms
    print(window, "receipts retain", mib, "MiB of payload")
print("Ideal MiB/s by window", rates)
viz(rates)
assert rates["64"] == 64 * rates["1"]
