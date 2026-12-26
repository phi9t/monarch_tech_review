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
| Streams | [TCP and Unix listeners](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/channel/net.rs#L1154-L1190) | `io-util` supports bounded in-memory byte streams through `tokio::io::duplex`. For separate workers, pass transferable buffers over [MessagePort](https://developer.mozilla.org/en-US/docs/Web/API/MessagePort) with explicit flow control. A remote WebSocket transport would need a compatible server. |
| Worker lifecycle | [Child spawner](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/child_process.rs#L41-L68) and [mesh bootstrap](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor_mesh/src/bootstrap.rs#L67-L81) | A logical rank can share an interpreter. For independent heaps and failure isolation, start a worker per runtime, then exchange serialized messages and explicit shutdown acknowledgements. |
| Python binding | [PyO3 and its async runtime](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_hyperactor/Cargo.toml#L40-L50) | Keep Python objects in Pyodide and pass identifiers through the JavaScript bridge. A direct extension would require [a Pyodide-compatible build](https://pyodide.org/en/stable/development/building-packages.html) targeting its Emscripten ABI. |
| Tensor engine | [Default extension features](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_extension/Cargo.toml#L55-L62), [Torch API calls](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/torch-sys2/src/lib.rs#L18-L54) and [Python dispatcher](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/python/monarch/common/tensor.py#L30-L35) | Geometry and sharding plans can execute independently. Actual CPU tensor execution requires compatible Torch operators, storage and dispatch semantics, even with GPU features disabled. |
| Telemetry | [Unix-domain ingestion](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_distributed_telemetry/src/socket_ingest.rs#L32-L47) and [file persistence](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/monarch_distributed_telemetry/src/persist.rs#L16-L27) | Keep event processing local. Worker messages and browser storage can replace those native endpoints when persistence is needed. |

## What was tested

These isolated probes distinguish compile-time rejection from runtime failure. They target Rust 1.90.0 with the standard Wasm sysroot. They do not constitute a full workspace build.

| Probe | Observation |
| --- | --- |
| Compile [Tokio's feature guard](https://github.com/tokio-rs/tokio/blob/tokio-1.54.1/tokio/src/lib.rs#L503-L516) under the Wasm target | `rt`, `sync` and `io-util` together passed. Enabling any one of `fs`, `io-std`, `net`, `process`, `rt-multi-thread` or `signal` caused a compile error. |
| Compile Hyperactor's two unguarded file descriptor imports | Rust reported E0433 because the target lacks `std::os::unix`. |
| Call standalone Rust exports with `panic=abort` in Chromium 161.0.8219.4 | `Instant::now()` and `std::thread::spawn` each trapped. `std::fs::read(".")` returned `ErrorKind::Unsupported`. |

The [Rust target documentation](https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-unknown.html) explains the missing host services. Tokio also documents Emscripten suspension through JavaScript Promise Integration and experimental WASI networking. Both require different host integration. Neither gives this browser worker Unix process management.
