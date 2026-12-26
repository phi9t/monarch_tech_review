# Which parts of Monarch run in a browser?

**Tokio can run on the browser worker. The full CPU-only Monarch extension still needs operating-system services.** This audit uses [Monarch 0.8.1](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/Cargo.lock#L8678-L8688), Tokio 1.54.1 and the Rust target `wasm32-unknown-unknown`. See the [build and implementation notes](README.md) for the components included in the notebook.

## Two independent build blockers

1. [Hyperactor's manifest](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/Cargo.toml#L57-L76) requests Tokio's `full` feature. This enables networking, processes and signals. [Tokio's Wasm support](https://docs.rs/tokio/1.54.1/tokio/#wasm-support) permits a narrower selection. Every dependency that enables `full` must be removed or changed for a browser build. [Cargo combines feature requests](https://doc.rust-lang.org/cargo/reference/features.html#feature-unification) for the same library in the target graph.
2. Hyperactor [imports Unix file descriptors](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/channel.rs#L17-L20) unconditionally. Even its [in-process transport](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/channel/local.rs#L146-L161) creates a Unix socket pair. Selecting local delivery alone still reaches this code.

## Design choices by subsystem

| Subsystem | Native requirement | Browser design |
| --- | --- | --- |
| Tasks and mailboxes | [Ordered receiver](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/sequenced.rs#L219-L294) backed by Tokio channels | Use a current-thread runtime and `sync`. Return control to the host when waiting on Python or JavaScript. |
| Timeouts | [Clock and deadline logic](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/time.rs#L14-L60) | A timer feature can compile even when its clock traps. Use a host timer to wake the task, check the deadline against a monotonic host clock and discard cancelled wakeups. |
| Streams | [TCP and Unix listeners](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/channel/net.rs#L1154-L1190) | `io-util` supports bounded in-memory byte streams through `tokio::io::duplex`. Workers transfer one Hyperactor frame at a time over [MessagePort](https://developer.mozilla.org/en-US/docs/Web/API/MessagePort). A remote WebSocket transport would need a compatible server. |
| Worker lifecycle | [Child spawner](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/child_process.rs#L41-L68) and [mesh bootstrap](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor_mesh/src/bootstrap.rs#L67-L81) | Workers mode starts a dedicated Web Worker and Pyodide interpreter per process rank. Local mode shares the controller interpreter. Both use the compiled Rust receiver. |
| Python binding | [PyO3 and its async runtime](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_hyperactor/Cargo.toml#L40-L50) | Pyodide runs selected upstream Python classes. Remote calls use cloudpickle for payloads and references for actors and ports. A direct extension would require [a Pyodide-compatible build](https://pyodide.org/en/stable/development/building-packages.html) targeting its Emscripten ABI. |
| Tensor engine | [Default extension features](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_extension/Cargo.toml#L55-L62), [Torch API calls](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/torch-sys2/src/lib.rs#L18-L54) and [Python dispatcher](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/python/monarch/common/tensor.py#L30-L35) | [The NumPy adapter](../../src/monarch_numpy/rows.py) executes real CPU array operations on workers. The native PyTorch dispatcher still needs compatible Torch operators, storage and dispatch semantics even with GPU features disabled. |
| Telemetry | [Unix-domain ingestion](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_distributed_telemetry/src/socket_ingest.rs#L32-L47) and [file persistence](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_distributed_telemetry/src/persist.rs#L16-L27) | Keep event processing local. Worker messages and browser storage can replace those native endpoints when persistence is needed. |

## Worker lifecycle and transport limits

[The controller](../processes.js) assigns process IDs once per kernel session. Process 0 owns the notebook. Each new worker gets a port to the controller and one to every other live worker. With `n` child workers, this creates `n(n + 1) / 2` channels. The current limit is eight live children, or 36 channels at capacity. The 12-bit process field allows 4,095 launches before a kernel restart. The per-process resource counter occupies the low 20 bits of an actor or port key.

The controller records startup, readiness and exit at generations 1, 2 and 3 in [Hyperactor's health table](src/health.rs). A 60-second host timer covers startup. Each graceful shutdown request also has a 60-second timeout. On `await procs.stop()`, Python requests shutdown and the controller terminates the worker after the request finishes. A crash, forced termination or startup timeout disconnects the worker. The controller tells the surviving peers to close their ports and reject outstanding calls to that worker. [Python](../runtime.py) raises `monarch.WorkerLost` for a lost peer. Endpoint exceptions normally return to the caller as Python exceptions.

The health table prevents a late readiness report from reviving a dead worker. It retains terminal entries for the session. The browser has no continuous heartbeat, automatic restart or replay of in-flight requests. An actor blocking its interpreter can stall other actors in that worker. Restarting the kernel discards the whole session.

[The packet adapter](src/packet.rs) accepts a single complete frame per transfer, with up to 8 MiB of serialized payload plus an eight-byte header. It rejects truncated, oversized and concatenated frames. JavaScript copies bytes into and out of instance-owned Wasm buffers and transfers the resulting `ArrayBuffer`. Addresses and request metadata travel alongside the frame. Link setup, readiness, health notifications, traces and counter updates use separate JavaScript control messages.

This reuses Hyperactor's framing and ID grammar. A native peer would still need the session handshake, native message serialization and compatible protocol services. The notebook has no transport-level credit window, session resumption or cross-host delivery. A payload limit bounds one message and leaves the number of outstanding messages to the application.

## Standalone portability probes

These isolated probes distinguish compile-time rejection from runtime failure. They target Rust 1.90.0 with the standard Wasm sysroot. They do not constitute a full workspace build.

| Probe | Observation |
| --- | --- |
| Compile [Tokio's feature guard](https://github.com/tokio-rs/tokio/blob/tokio-1.54.1/tokio/src/lib.rs#L503-L516) under the Wasm target | `rt`, `sync` and `io-util` together passed. Enabling any one of `fs`, `io-std`, `net`, `process`, `rt-multi-thread` or `signal` caused a compile error. |
| Compile Hyperactor's two unguarded file descriptor imports | Rust reported E0433 because the target lacks `std::os::unix`. |
| Call standalone Rust exports with `panic=abort` in Chromium 161.0.8219.4 | `Instant::now()` and `std::thread::spawn` each trapped. `std::fs::read(".")` returned `ErrorKind::Unsupported`. |

The [Rust target documentation](https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-unknown.html) explains the missing host services. Tokio also documents Emscripten suspension through JavaScript Promise Integration and experimental WASI networking. Both require different host integration. Neither gives this browser worker Unix process management.
