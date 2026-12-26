# %% [markdown]
"""
# Actors and messages

A controller sends one message. Four workers change their own state. Change `width`, run the cell and follow each reply in the mesh inspector.
"""

# %% Send the first message
from monarch.actor import Actor, current_rank, endpoint, this_host

width = 4


class Player(Actor):
    def __init__(self):
        self.seat = current_rank()["seat"]
        self.hits = 0

    @endpoint
    def ping(self, message):
        self.hits += 1
        return f"Seat {self.seat} · {message} · hit {self.hits}"


if "procs" in globals():
    await procs.stop()
procs = this_host().spawn_procs({"seat": width})
players = procs.spawn("players", Player)
replies = await players.ping.call("hello")
for reply in replies.values():
    print(reply)

# %% [markdown]
"""
## From tensors to actors

Monarch began as a way to drive distributed tensor operations from one Python controller. The same machinery can send work to any stateful Python object. A **host** supplies resources, a **process mesh** gives them coordinates, and an **actor mesh** gives each coordinate an object with endpoints. Hyperactor handles messaging in native Monarch. In Workers mode, each process rank has its own Python interpreter. Hyperactor frames carry calls between workers and a Tokio mailbox releases each request to the Python actor.

`call` sends to everyone and yields a `ValueMesh` indexed by coordinates. `call_one` needs exactly one destination. Slice the mesh twice and predict which counters change. Run this cell again to see state persist.
"""
# %% Play ping-pong
for turn in range(4):
    seat = turn % width
    target = players.slice(seat=seat)
    print(await target.ping.call_one("ping" if turn % 2 == 0 else "pong"))

# %% [markdown]
"""
## Inspect the live mesh

Monarch 0.8.1 exposes `actor_class`, `region` and rank-ordered `actor_addrs()`. Use these to check placement before debugging an endpoint. Workers mode assigns a Hyperactor address with a process identity and an actor identity. Compare the printed addresses and the process labels in the inspector.
"""
# %% Check placement
print(players.actor_class.__name__, players.region)
for address in players.actor_addrs():
    print(address)

# %% [markdown]
"""
## When do you wait?

Issue two requests before awaiting either. Default endpoints process messages sequentially for each actor. The second reply from any seat must therefore include one more hit than the first, even when you wait for the second batch first.
"""
# %% Observe mailbox order
first = players.ping.call("first")
second = players.ping.call("second")
later = await second
earlier = await first
for (_, a), (_, b) in zip(earlier.items(), later.items()):
    print(a, "→", b)

# %% [markdown]
"""
## Send a return address

A port lets an actor direct a reply to a different recipient. Give every seat the same port, then collect exactly one message per seat. Unlike a mesh result, the channel exposes arrival order. A tree can reduce native broadcast depth to logarithmic in the worker count, but a controller that reads every individual reply still consumes linear data.
"""
# %% Collect replies on a channel
from monarch.actor import Channel


class Reporter(Actor):
    @endpoint
    def report(self, port):
        port.send(current_rank()["seat"])


port, receiver = Channel.open()
reporters = procs.spawn("reporters", Reporter)
reporters.report.broadcast(port)
arrivals = [await receiver.recv() for _ in range(width)]
assert sorted(arrivals) == list(range(width))
print("Arrival order", arrivals)
