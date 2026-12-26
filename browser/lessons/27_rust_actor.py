# %% [markdown]
"""
# Build a Rust actor

Implement a seat reservation protocol. Two clients can request the same seat. Only one may hold it, and a release from somebody else must leave the owner intact. Work through a complete Hyperactor binary in three pieces, then run its Python equivalent against a state machine.

The browser executes Python. The first three cells assemble Rust source for a native build. They do not compile Rust or load a native extension. The design follows the pinned [derive example](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/example/derive.rs#L23-L89).

## Start with a protocol

`Handler` derives a handler trait for the message enum. `HandleClient` and `RefClient` implement generated client methods on local handles and remote-capable references. Serde handles serialization and `Named` supplies a type name. The final `#[reply]` field makes a variant a request. The generated client opens a one-use port and waits for its result. Without that field a variant is one-way.

We use a one-way release followed by an explicit owner query. In production, include a reservation ID if one client could release and reacquire the same seat before an old request arrives.
"""

# %% Define the Rust input and reply types
rust_protocol = """use async_trait::async_trait;
use hyperactor as reference;
use hyperactor::{Actor, Context, HandleClient, Handler, RefClient};
use serde::{Deserialize, Serialize};
use typeuri::Named;

#[derive(Handler, HandleClient, RefClient, Debug, Serialize, Deserialize, Named)]
enum Booking {
    Reserve(String, #[reply] reference::OncePortRef<bool>),
    Release(String),
    Owner(#[reply] reference::OncePortRef<Option<String>>),
}
"""
print(rust_protocol)

# %% [markdown]
"""
## Implement the generated trait

`impl Actor` opts into default lifecycle behavior. The [handle attribute](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_macros/src/lib.rs#L1112) connects `Booking` messages to `BookingHandler`. Each method gets mutable access to this actor's state. The context supplies capabilities such as opening ports or sending messages. Here all transitions are local. The handler returns the requested value and the generated dispatcher takes care of the reply.

`Ok(false)` is a successful RPC with a rejected reservation. Returning a handler error for an occupied seat would mix a normal business outcome with failure handling.
"""

# %% Implement the seat state machine in Rust
rust_handler = """#[derive(Debug, Default)]
struct Seat(Option<String>);

impl Actor for Seat {}

#[async_trait]
#[hyperactor::handle(Booking)]
impl BookingHandler for Seat {
    async fn reserve(&mut self, _cx: &Context<Self>, who: String) -> anyhow::Result<bool> {
        if self.0.is_some() {
            return Ok(false);
        }
        self.0 = Some(who);
        Ok(true)
    }

    async fn release(&mut self, _cx: &Context<Self>, who: String) -> anyhow::Result<()> {
        if self.0.as_ref() == Some(&who) {
            self.0 = None;
        }
        Ok(())
    }

    async fn owner(&mut self, _cx: &Context<Self>) -> anyhow::Result<Option<String>> {
        Ok(self.0.clone())
    }
}
"""
print(rust_handler)

# %% [markdown]
"""
## Expose a behavior and bind a reference

`behavior!` defines the protocol surface independently of the concrete state type. [ActorHandle::bind](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/src/actor.rs#L1028-L1067) produces a typed reference when the actor supports the behavior. The handle retains local lifecycle operations such as status observation. The reference can travel in a message. Both paths here reach one actor in the same proc.

The [generated clients](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor_macros/src/lib.rs#L935-L979) supply the reply ports behind `reserve` and `owner`. Awaiting the generated one-way `release` method alone provides no application result. The later query from the same client checks what happened.
"""

# %% Assemble a complete native binary and its checks
rust_main = """hyperactor::behavior!(SeatApi, Booking,);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    hyperactor::initialize_with_current_runtime();
    let seat = hyperactor::spawn(Seat::default());
    let api: reference::ActorRef<SeatApi> = seat.bind();
    let client = hyperactor::client("box-office");

    assert!(seat.reserve(&client, "Ada".into()).await?);
    assert!(!api.reserve(&client, "Lin".into()).await?);
    api.release(&client, "Lin".into()).await?;
    assert_eq!(seat.owner(&client).await?.as_deref(), Some("Ada"));
    seat.release(&client, "Ada".into()).await?;
    assert_eq!(api.owner(&client).await?, None);
    assert!(api.reserve(&client, "Lin".into()).await?);
    println!("Current owner {:?}", seat.owner(&client).await?);
    Ok(())
}
"""
rust_source = f"{rust_protocol}\n{rust_handler}\n{rust_main}"
print(rust_source)

# %% [markdown]
"""
## Try the same transitions in Python

For a native checkout of v0.8.1, save the assembled source as `hyperactor/src/bin/seat.rs` and run `cargo +nightly run -p hyperactor --bin seat` from the upstream workspace with its [nightly toolchain](https://github.com/meta-pytorch/monarch/blob/v0.8.1/README.md#L139-L142) and dependencies. The [bundled example](https://github.com/meta-pytorch/monarch/blob/v0.8.1/hyperactor/Cargo.toml#L12-L26) is also available as `cargo +nightly run -p hyperactor --bin hyperactor_example_derive`.

Here the Python actor exposes three endpoints. Use `broadcast` to send a release with no result future. Python actor meshes do not enforce the Rust behavior trait. The shared contract is the sequence of state transitions and replies.
"""

# %% Implement and test the same contract in Python
from monarch.actor import Actor, endpoint, this_proc


class Seat(Actor):
    def __init__(self):
        self.holder = None

    @endpoint
    def reserve(self, who):
        if self.holder is not None:
            return False
        self.holder = who
        return True

    @endpoint
    def release(self, who):
        if who == self.holder:
            self.holder = None

    @endpoint
    def owner(self):
        return self.holder


seat = this_proc().spawn("seat", Seat)
assert await seat.reserve.call_one("Ada")
assert not await seat.reserve.call_one("Lin")
seat.release.broadcast("Lin")
assert await seat.owner.call_one() == "Ada"
seat.release.broadcast("Ada")
assert await seat.owner.call_one() is None
assert await seat.reserve.call_one("Lin")
print("Current owner", await seat.owner.call_one())

# %% [markdown]
"""
## Test the invariant under contention

Ask several clients to reserve an empty seat before observing any result. A valid run must have exactly one winner, and that winner must match the owner. The test places no requirement on which client wins. The caller uses distinct names to represent contenders in this exercise.
"""

# %% Submit a burst and inspect the winner
import asyncio

contenders = ["Ada", "Lin", "Jo", "Sam"]
race = this_proc().spawn("race", Seat)
attempts = [race.reserve.call_one(person) for person in contenders]
answers = await asyncio.gather(*attempts)
winners = [who for who, ok in zip(contenders, answers) if ok]
print("Reservations", dict(zip(contenders, answers)))
assert winners == [await race.owner.call_one()] and len(winners) == 1

# %% [markdown]
"""
## Check a longer trace

Use a set of reservation holders as an independent oracle. Compare results and state after every operation. Change the random seed or deliberately break the release check in the actor and rerun from its definition to see which step exposes the discrepancy. This tests the Python contract. Compiling and running the binary tests the Rust implementation.
"""

# %% Compare each transition with a set-based oracle
import random

rng = random.Random(31)
test_seat = this_proc().spawn("trace", Seat)
holders = set()
steps = 32
for step in range(steps):
    who = rng.choice(contenders)
    if rng.choice([True, False]):
        granted = await test_seat.reserve.call_one(who)
        assert granted == (not holders), (step, who, holders)
        if granted:
            holders.add(who)
    else:
        test_seat.release.broadcast(who)
        holders.discard(who)
    observed = await test_seat.owner.call_one()
    assert observed == next(iter(holders), None), (step, observed, holders)
print("Verified", steps, "transitions. Final owner", observed)
