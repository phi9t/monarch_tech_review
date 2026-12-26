# %% [markdown]
"""
# From sharded training weights to fused inference weights

Two runtimes can disagree about parameter names, strides and parallelism even when they implement exactly the same model. A plain broadcast does not tell the receiver how to interpret the bytes. [WeightBridge](https://github.com/meta-pytorch/monarch/tree/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/examples/weightbridge) is a separate example project in the Monarch tree. It uses common checkpoint coordinates to connect the layouts.

The control plane uses ZMQ and sequence flags. The metadata plane exchanges layout and buffer information at connect time with Gloo. The data plane uses one-sided writes across nodes and can use CUDA IPC locally. We build and validate a small transfer plan with local arrays. The failure injection and publication gate below are application tests, with no hardware transfers.
"""

# %% Probe the receiver layout with checkpoint coordinates
keys = [(proj, head) for proj in "qkv" for head in range(4)]


def fuse(state, rank):
    return [state[proj, head] for head in (rank, rank + 2) for proj in "qkv"]


sentinels = {key: i for i, key in enumerate(keys)}
wanted = {rank: [keys[i] for i in fuse(sentinels, rank)] for rank in range(2)}
print("Fused output order", wanted)
assert sorted(k for row in wanted.values() for k in row) == sorted(keys)

# %% [markdown]
"""
## Compile the plan once

A probe reveals what the receiver's loader actually did. Here it interleaves Q, K and V and chooses alternating heads. The trainer stores contiguous pairs of heads and replicates K. One source per destination element is enough. The mapping can be reused across updates **only while** the layout, addresses and registration lifetimes remain valid.

The sentinel trick assumes the loader preserves coordinate labels. A lossy quantizer or a reduction can destroy them. Such transformations require an explicit adapter or a separate proof of the mapping.
"""

# %% Choose one source for each destination offset
owned = {
    r: [key for key in keys if key[1] // 2 == r or key[0] == "k"] for r in range(2)
}
plan = {}
for dst, row in wanted.items():
    for offset, key in enumerate(row):
        candidates = [r for r, store in owned.items() if key in store]
        src = min(candidates, key=lambda r: r != dst)
        plan.setdefault((src, dst), []).append((owned[src].index(key), offset))
print("Routes (source, destination) → (read, write) offsets")
for route, offsets in sorted(plan.items()):
    print(route, offsets)
count = sum(map(len, plan.values()))
print(
    "Logical BF16 bytes",
    2 * count,
    "vs all source copies",
    2 * sum(map(len, owned.values())),
)
assert count == len(keys)

# %% [markdown]
"""
## Separate the data write from its signal

A flag is evidence only if the sender orders all corresponding data before it. Store a version next to each local value so the oracle can detect stale data even in a full buffer. In a real deployment the protocol must establish visibility with the transport's ordering mechanisms. A Python integer cannot establish GPU visibility.
"""


# %% Replay an interrupted transfer
def update(version, skip=None, false_signal=False):
    state = {key: version * 100 + i for i, key in enumerate(keys)}
    packed = {r: [state[k] for k in row] for r, row in owned.items()}
    stage = {r: [None] * len(row) for r, row in wanted.items()}
    flags = {}
    for (src, dst), copies in plan.items():
        if (src, dst) != skip:
            for i, j in copies:
                stage[dst][j] = (version, packed[src][i])
        if (src, dst) != skip or false_signal:
            flags[src, dst] = version
    signaled = all(flags.get(pair) == version for pair in plan)
    valid = all(
        row == [(version, x) for x in fuse(state, r)] for r, row in stage.items()
    )
    return stage, signaled, valid


for broken in (False, True):
    stage, ready, correct = update(8, skip=(1, 0), false_signal=broken)
    print("Signal ready", ready, "oracle agrees", correct, "rank 0", stage[0])
    assert ready == broken and not correct

# %% Publish only complete, fresh versions
active, _, _ = update(7)
live = 7
for v, missing in [(8, (1, 0)), (8, None), (7, None), (9, None)]:
    incoming, ready, valid = update(v, missing)
    if ready and valid and v > live:
        live, active = v, incoming
    print("Offered", v, "missing", missing, "serving", live)
    assert {stamp for row in active.values() for stamp, _ in row} == {live}
assert live == 9

# %% Test a mapping bug independent of delivery
row = list(active[0])
row[0], row[1] = row[1], row[0]
print("All version checks pass", all(v == live for v, _ in row))
print("Coordinate check passes", row == active[0])
assert row != active[0]

# %% [markdown]
"""
## What to validate before accepting a new layout

A sequence test catches missing or stale writes. A coordinate test catches a wrong fused order. An end-to-end check can compare next-token logits on a fixed input after both runtimes load the same checkpoint. Use separate tolerances for numerical conversion and transport integrity. The latter should preserve every byte the sender intended to write.
"""
