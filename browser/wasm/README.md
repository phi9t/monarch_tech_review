# Rust components in the browser

Open [Actors and messages in Workers mode](https://phi9t.github.io/monarch_tech_review/?backend=workers#01). The first cell creates four process ranks and calls one Python actor on each. Expand **Rust / Wasm** under the output. **Port IDs**, **Hyperactor frames** and **Process health** count calls through the JavaScript bridge, including queries. The **Tokio deliveries** counter tracks handler tickets released by the receivers across the controller and its process workers.

Try [Process isolation](https://phi9t.github.io/monarch_tech_review/#33) to see a Python module attribute shared by two actors on one process and invisible on another. Send an actor reference to a peer and receive a reply on a separate port. In [Kill a process mid-call](https://phi9t.github.io/monarch_tech_review/#34), terminate a worker after a mutation, observe the rejected request, then restore the last acknowledged value in a fresh process.

Chapters start in **Workers** mode. Switch to **Local** and repeat chapter 33 to compare the results. Changing modes restarts Python. Local mode keeps all ranks in one interpreter and still uses the Rust mailbox and mesh code. To inspect its counters directly, run [Hyperactor in WebAssembly](https://phi9t.github.io/monarch_tech_review/?backend=local#31). Three actors receiving four messages each should produce twelve admissions and twelve completions.

[Tokio on a browser thread](https://phi9t.github.io/monarch_tech_review/#32) walks through the async receiver, a browser timer, partial reads and writes, and a separate demonstration with two integer mailboxes. The [portability audit](PORTABILITY.md) explains which upstream dependencies require host services.

## How a call crosses workers

1. The tab starts a controller worker. [worker.js](../worker.js) compiles the embedded Rust module, instantiates it without host imports, checks the ABI and loads Pyodide from jsDelivr. The controller has process ID 0.
2. In Workers mode, `this_host().spawn_procs(...)` launches a dedicated Web Worker for each process rank. Each worker instantiates the same compiled `WebAssembly.Module` with fresh memory, a Tokio runtime and a separate Pyodide interpreter. Actors on the same process share that interpreter. [processes.js](../processes.js) connects each new worker to the controller and every existing worker with a `MessageChannel`. A call between two workers travels directly over their paired ports.
3. An import of NumPy or the [row adapter](../../src/monarch_numpy/rows.py) in a cell enables the Pyodide package. Requests carry the dependency flag so already-running workers can load NumPy before unpickling values. [runtime.py](../runtime.py) uses cloudpickle to serialize user code and arguments. Actor and port references carry identifiers back to their owners. Rust formats a Hyperactor `PortId` and frames the payload. JavaScript transfers a copied `ArrayBuffer` alongside the destination, actor key and request ID. The receiving Rust instance checks the frame sequence for that direction, parses and checks the destination and decodes one frame. Duplicates are ignored and a gap closes the failed peer. MessageChannel is ordered, so gaps indicate a broken transport.
4. The destination assigns a fresh local ticket for each actor call. Its Tokio receiver releases tickets in order. Python runs the selected handler and returns the ticket in a `finally` block. The response travels over the same channel. JavaScript matches the pending call by request ID, peer and actor key. Python unpacks the result or raises the returned exception.

Run only trusted code and accept payloads only from trusted participants. Deserializing Python objects can execute code. Workers isolate Python state, and code in the notebook can communicate across workers.

## Build

From a repository checkout with Python 3.11+, Git, and a Rust compiler with the matching standard library for `wasm32-unknown-unknown`, run the following.

```bash
git submodule update --init third_party/monarch
rustup toolchain install 1.90.0 --profile minimal --target wasm32-unknown-unknown
(cd browser && RUSTUP_TOOLCHAIN=1.90.0 python3 -m wasm.compile_core)
python3 browser/build.py
node browser/wasm/check.mjs
python3 browser/check_processes.py
python3 browser/check_browser.py --chapters 01 09 11 15 26 30 31 32 33 34
```

For the complete CPU and browser acceptance run, use [the repository verifier](../../README.md#build-and-test). Both browser checks require Playwright with Chromium. The [Node checks](check.mjs) exercise the compiled ABI, including frame boundaries, malformed addresses and stale health updates. The [browser check](../check_browser.py) runs the notebook through its public controls.

For a standalone compiler set `RUSTC` to the executable and, if necessary, `MONARCH_WASM_SYSROOT` to a matching target sysroot. The build runs the host unit tests before building the WebAssembly library. The self-contained Cargo workspace locks Tokio 1.54.1, bytes 1.12.1 and pin-project-lite 0.2.19. Cargo downloads missing dependencies on the first build.

The build script extracts the pinned upstream code into Cargo’s output directory. Keep the generated [binary](../../docs/monarch.wasm) and [build record](build.json) together. The HTML build verifies the source and binary digests, then embeds the bytes. A UI-only edit can reuse this verified build.

## How Tokio yields to the browser

The Wasm target supports a single-threaded Tokio runtime with selected features. We use `rt`, `sync` and `io-util`. Each mailbox has a persistent task awaiting `SequencedReceiver::recv`. Submitting a handler ticket adds one ordered envelope followed by a direct control envelope. A gap can hold the handler ticket, but the control message still completes a oneshot with the ready batch. A synchronous Rust call drives only that local exchange. Waiting in `block_on` for the next JavaScript callback would deadlock the worker.

For browser events the [clock adapter](src/clock.rs) starts a task and returns a handle after the first poll. The worker arms a host timer and returns a Promise. When JavaScript regains control at or after the deadline it signals the waiting task and drives the ready completion. Cancellation removes a waiting handle. A stale signal cannot complete it again. No Tokio time driver, blocking thread pool, or OS network driver is enabled.

## Code compiled from Monarch

| Subsystem | Code from the pinned [Monarch revision](https://github.com/meta-pytorch/monarch/tree/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb) | Browser adaptation |
| --- | --- | --- |
| [Mailbox](src/mail.rs) | [ordering.rs](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/ordering.rs) sequence keys and single-send stamping, [sequenced.rs](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/sequenced.rs) receiver, ring, spillover and duplicate handling | One ordered session per actor mailbox, integer addresses and payload tickets. A Rust ready queue allows one active ticket per mailbox. |
| [Mesh](src/mesh.rs) | [Slice](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/ndslice/src/slice.rs) and selected Extent, Point and coordinate operations from view.rs | Names remain in Python. The bridge passes ordinal dimensions and checks nonnegative signed 32-bit indices. Each view must be read synchronously before loading another. |
| [Cast](src/routing.rs) | hyperactor_cast/src/tile.rs tilers, interval selection and policy dispatch | Chapter 15 builds parent maps for dense 2D meshes up to 4,096 ranks. It compares Rust's bounded fanout against Python and also runs block partitioning and bisection. Local calls fan out directly. |
| [Channel](src/wire.rs) | hyperactor/src/channel/net.rs header writer, net/framed.rs frame layout and net/session.rs ordered receive branches and AckWatermark | Chapter 26 passes decoded sequence numbers or field values. Acknowledgement tests pack up to eight 4-bit values. This exercise omits async I/O and tracing. The adapter assumes successful queue insertion. |
| [Addresses](src/identity.rs) | [ProcId, ActorId, PortId](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/id.rs), [Port](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/port.rs), [ID parser](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/parse/id.rs), lexer and parse errors | The adapter builds instance IDs from the process ID and actor key. The process generation stays at 1 because the controller never recycles IDs within a session. The request ID selects an ephemeral port. The recipient compares parsed identities. Display labels are metadata. |
| [Transport](src/packet.rs) | [FrameReader and FrameWrite](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/channel/net/framed.rs) and [the tagged stream multiplexer](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/channel/net/session.rs#L57-L325) | Each transfer carries one frame with an eight-byte header. The first byte is the tag and the other seven encode the big-endian length. Tags 1, 2 and 3 identify requests, replies and transport errors. Ordinary Python exceptions travel inside replies. |
| [Process health](src/health.rs) | [Status](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor_mesh/src/resource.rs#L77-L155) and [HealthState](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor_mesh/src/mesh_controller.rs#L99-L168) rank map, `maybe_update`, `any_terminating` and `all_terminating` | The controller uses process IDs as rank keys. Older generations are ignored. An unchanged status can still advance its generation. The first terminating status, including `Stopping`, freezes the entry. JavaScript owns the error details and notifies peers. |
| [Framing exercise](src/duplex.rs) | The same asynchronous frame reader and writer | Chapter 32 uses a bounded Tokio duplex stream to test partial progress and cancellation. Both framing paths reject lengths that overflow a 32-bit address. |
| [Isolated peer exercise](../peers.js) | The same compiled Tokio-backed mailbox | Chapter 32 sends integer pairs over a MessageChannel. These short-lived workers have their own counters and do not start Python. |

The `extract_*.py` scripts record the selected source ranges, verify the pinned input files by SHA-256 and apply the adaptations before Cargo compiles the code. [Identity extraction](extract_identity.py) uses owned strings in place of `SmolStr` and removes native derives. [Framing extraction](extract_duplex.py) checks lengths before narrowing to Wasm's 32-bit `usize`. [Health extraction](extract_health.py) omits native subscriber and owner ports. The browser supplies the integer handles and synchronous buffer access in [src](src/).

The HTML includes the upstream BSD license, the [Rust dependency licenses](THIRD_PARTY.txt) and the license from the [vendored cloudpickle archive](../vendor/cloudpickle.zip). The generated Python module also includes the upstream license. CPython tests and the downloadable Jupyter notebook use the local Python implementation.

This build compiles selected Monarch code, with browser-specific adapters around it. The native Python extension, OS processes, sockets, distributed recovery, Torch execution, CUDA, NCCL and RDMA remain outside this build. The Rust program shown in chapter 27 is a separate native example.
