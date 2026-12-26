# %% [markdown]
"""
# Which replica should serve the next token?

A process mesh determines where code runs. A router decides which actor gets each request. Those decisions interact when two replicas share a device, a queue or a failure domain. The upstream GPU sharing example maps a rank to `CUDA_VISIBLE_DEVICES` during bootstrap. Logical device zero is the first device visible to that process.

This chapter models placement and replays an inference workload on ordinary Python actors. It launches neither CUDA nor SGLang. Device capacities, work units and cache savings are illustrative.
"""

# %% Separate logical IDs from physical placement
visible = {0: [4, 7], 1: [7, 4]}
logical = {0: 0, 1: 1}
placements = {p: visible[p][local] for p, local in logical.items()}
print("Process → physical GPU", placements)
if len(set(placements.values())) != len(placements):
    print("Collision. Check launch visibility before using exclusive process mode.")

# %% [markdown]
"""
## What fits during a handoff?

Separate processes normally have separate CUDA contexts and allocators. Serializing the work can still leave two copies of weights and reserved memory resident. An allocator cap only covers what that allocator manages. Co-located actors in one process can share a context, but a process crash now takes both down. GPU compute mode and the framework's support for sharing both matter.
"""

# %% Compute peak memory in GiB
capacity = 80
weights = [31, 30]
working = [12, 11]
overhead_per_process = 2
fixed = sum(weights) + len(weights) * overhead_per_process
peaks = {
    "Together": fixed + sum(working),
    "Turns": fixed + max(working),
    "Turns + held pool": fixed + max(working) + 6,
}
viz(peaks)
for plan, peak in peaks.items():
    print(f"{plan:18} {capacity - peak:+d} GiB spare")

# %% [markdown]
"""
## Replay a burst with three policies

The SGLang example offers round robin, least loaded with ties going to the least recently picked replica, and session affinity with least-loaded fallback. Here load is queued work, and a cache hit saves six units of prefill. Simultaneous arrivals give each replica one serial queue. Distinct requests can reuse an earlier prefix on the same queue.

A replica's cache key includes the weight version in this exercise. Reusing a KV cache after a model update can silently invalidate the output. Production admission control also needs to track active decodes and memory pressure.
"""

# %% Give each replica a prefix cache
from monarch.actor import Actor, endpoint, this_host


class PrefixCache(Actor):
    def __init__(self):
        self.prefixes = set()

    @endpoint
    def admit(self, session, version, decode):
        key = (session, version)
        hit = key in self.prefixes
        self.prefixes.add(key)
        return hit, decode + (0 if hit else 6)


serving = this_host().spawn_procs({"replica": 2})
requests = [
    ("A", 1, 2),
    ("B", 1, 3),
    ("A", 1, 12),
    ("A", 1, 8),
    ("A", 1, 5),
    ("C", 1, 1),
    ("D", 1, 1),
    ("A", 2, 4),
]


# %% Compare work saved against the longest queue
async def replay(policy, traffic):
    pool = serving.spawn("route_" + policy, PrefixCache)
    load = [0, 0]
    last = [-1, -1]
    pinned = {}
    hits = 0
    route = []
    for i, (session, version, decode) in enumerate(traffic):
        least = min(range(2), key=lambda r: (load[r], last[r]))
        if policy == "round":
            r = i % 2
        elif policy == "sticky" and session in pinned:
            r = pinned[session]
        else:
            r = pinned[session] = least
            last[r] = i
        target = pool.slice(replica=r)
        hit, work = await target.admit.call_one(session, version, decode)
        load[r] += work
        hits += hit
        route.append(str(r) + ("*" if hit else ""))
    print(f"{policy:7}  {' '.join(route)}  hits={hits}  work={load}")
    await pool.stop()
    return max(load)


print("Replica index · * means cache hit")
viz({name: await replay(name, requests) for name in ("round", "least", "sticky")})

# %% Prove version isolation on one replica
fixture = serving.spawn("cache-check", PrefixCache).slice(replica=0)
result = [await fixture.admit.call_one("turn", v, 1) for v in (7, 7, 8)]
print("Cold, reuse, new weights", result)
assert result == [(False, 7), (True, 1), (False, 7)]
await serving.stop()

# %% [markdown]
"""
Try increasing the third request's decode length. A policy can minimize total prefill and still produce a longer tail. When a replica disappears, dropping its session mapping is necessary. The replacement must rebuild the prefix or import a validated compatible snapshot.
"""
