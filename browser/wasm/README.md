# Rust components in the browser

Open [the Rust lab](https://phi9t.github.io/monarch_tech_review/#31) and choose **Run chapter**. In the last actor experiment, three actors each receive four messages. The compiled module counts twelve admissions and completions. Change either factor and check the new product. Expand **Rust / Wasm** beneath a cell for counts of calls through the JavaScript bridge, including getters. These counts measure different things.

For the asynchronous path, open [Tokio in the browser](https://phi9t.github.io/monarch_tech_review/#32). The lab runs the Hyperactor receiver, a host timer, fragmented reads and writes, and two isolated worker mailboxes. The [portability audit](PORTABILITY.md) distinguishes the code we compiled from the services that would need different implementations.

## Build

From a repository checkout with Python 3.11+, Git, and a Rust compiler with the matching standard library for `wasm32-unknown-unknown`, run the following.

```bash
git submodule update --init third_party/monarch
rustup toolchain install 1.90.0 --profile minimal --target wasm32-unknown-unknown
(cd browser && RUSTUP_TOOLCHAIN=1.90.0 python3 -m wasm.compile_core)
python3 browser/build.py
node browser/wasm/check.mjs
python3 browser/check_browser.py --chapters 01 09 11 15 26 30 31 32
```

The last two commands need Node and Playwright with Chromium respectively. For a standalone compiler set `RUSTC` to the executable and, if necessary, `MONARCH_WASM_SYSROOT` to a matching target sysroot. The compiler runs the host unit tests before building the WebAssembly library. The self-contained Cargo workspace locks Tokio 1.54.1, bytes 1.12.1 and pin-project-lite 0.2.19. Cargo downloads missing dependencies on the first build. The build script extracts the pinned upstream code into Cargo’s output directory. Keep the generated [binary](../../docs/monarch.wasm) and [build record](build.json) together. The HTML build verifies the source and binary digests, then embeds the bytes. A UI-only edit can reuse this verified build.

## Giving the browser back its thread

The Wasm target supports a single-threaded Tokio runtime with selected features. We use `rt`, `sync` and `io-util`. Each mailbox has a persistent task awaiting `SequencedReceiver::recv`. Submitting a handler ticket adds one ordered envelope followed by a direct control envelope. A gap can hold the handler ticket, but the control message still completes a oneshot with the ready batch. A synchronous Rust call drives only that local exchange. Waiting in `block_on` for the next JavaScript callback would deadlock the worker.

For browser events the [clock adapter](src/clock.rs) starts a task and returns a handle after the first poll. The worker arms a host timer and returns a Promise. When JavaScript regains control at or after the deadline it signals the waiting task and drives the ready completion. Cancellation removes a waiting handle. A stale signal cannot complete it again. No Tokio time driver, blocking thread pool, or OS network driver is enabled.

## Execution

The main notebook worker owns the Python and Rust WebAssembly instances. Pyodide runs the Python kernel. [worker.js](../worker.js) loads the Rust module with no host imports, validates the ABI and exposes integer functions through `js.monarchWasm`. It counts calls by family. [runtime.py](../runtime.py) keeps Python objects, asynchronous tasks, reply futures, exceptions and UI events. The browser requires the compiled module. The pure Python implementation supports CPython tests and the downloadable Jupyter file.

| Subsystem | Code from the pinned [Monarch revision](https://github.com/meta-pytorch/monarch/tree/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb) | Browser adaptation |
| --- | --- | --- |
| [Mailbox](src/mail.rs) | [ordering.rs](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/ordering.rs) sequence keys and single-send stamping, [sequenced.rs](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/sequenced.rs) receiver, ring, spillover and duplicate handling | One ordered session per actor mailbox, integer addresses and payload tickets. A Rust ready queue allows one active ticket. Python wakes the selected handler and returns the ticket in a finally block. |
| [Mesh](src/mesh.rs) | [Slice](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/ndslice/src/slice.rs) and selected Extent, Point and coordinate operations from view.rs | Names remain in Python. The bridge passes ordinal dimensions and checks nonnegative signed 32-bit indices. Each view must be read synchronously before loading another. |
| [Cast](src/routing.rs) | hyperactor_cast/src/tile.rs tilers, interval selection and policy dispatch | Chapter 15 builds parent maps for dense 2D meshes up to 4,096 ranks. It compares Rust's bounded fanout against Python and also runs block partitioning and bisection. Local calls fan out directly. |
| [Channel](src/wire.rs) | hyperactor/src/channel/net.rs header writer, net/framed.rs frame layout and net/session.rs ordered receive branches and AckWatermark | Chapter 26 passes decoded sequence numbers or field values. Acknowledgement tests pack up to eight 4-bit values. Async I/O and tracing are omitted. The adapter assumes successful queue insertion. |
| [Async framing](src/duplex.rs) | FrameReader and FrameWrite from hyperactor/src/channel/net/framed.rs | Chapter 32 replaces the network with a bounded Tokio duplex stream, retains partial progress and checks the wire length before casting to a 32-bit address. |
| [Peer workers](../peers.js) | The same compiled Tokio-backed mailbox | Each explicitly requested worker instantiates its own Wasm memory. A MessageChannel carries integer pairs. Python handlers remain in the primary worker. |

Each `extract_*.py` records the exact source ranges, checked file digests and edits. The generator drops dependency-specific derives and imports. The glue replaces transport types with small local handles, counts duplicate warnings and uses standard-library containers. The upstream BSD license is embedded in the page and in the generated Python module. The page also includes the [dependency licenses](THIRD_PARTY.txt).

The compiled path covers the local operations listed above. It does not start a native Hyperactor process, load PyO3, run Tokio network tasks, or provide GPU kernels, collectives or RDMA. It cannot establish multi-host fault tolerance, throughput or process isolation. The Rust program shown in chapter 27 is a separate native example.
