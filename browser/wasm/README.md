# Rust components in the browser

Open [the Rust lab](https://phi9t.github.io/monarch_tech_review/#31) and choose **Run chapter**. In the last actor experiment, three actors each receive four messages. The compiled module counts twelve admissions and completions. Change either factor and check the new product. Expand **Rust / Wasm** beneath a cell for counts of calls through the JavaScript bridge, including getters. These counts measure different things.

## Build

From a repository checkout with Python 3.11+, Git, and a Rust compiler with the matching standard library for `wasm32-unknown-unknown`, run the following.

```bash
git submodule update --init third_party/monarch
rustup toolchain install 1.90.0 --profile minimal --target wasm32-unknown-unknown
(cd browser && RUSTUP_TOOLCHAIN=1.90.0 python3 -m wasm.compile_core)
python3 browser/build.py
node browser/wasm/check.mjs
python3 browser/check_browser.py --chapters 01 09 11 15 26 30 31
```

The last two commands need Node and Playwright with Chromium respectively. For a standalone compiler set `RUSTC` to the executable and, if necessary, `MONARCH_WASM_SYSROOT` to a matching target sysroot. The compiler runs the host unit tests before building the WebAssembly library. It requires no Cargo workspace or third-party crate downloads. Keep the generated [binary](../../docs/monarch.wasm) and [build record](build.json) together. The HTML build verifies the source and binary digests, then embeds the bytes. A UI-only edit can reuse this verified build.

## Execution

One worker owns two WebAssembly instances. Pyodide runs the Python kernel. [worker.js](../worker.js) loads the Rust module with no host imports, validates the ABI and exposes integer functions through `js.monarchWasm`. It counts calls by family. [runtime.py](../runtime.py) keeps Python objects, asynchronous tasks, reply futures, exceptions and UI events. The browser requires the compiled module. The pure Python implementation supports CPython tests and the downloadable Jupyter file.

| Subsystem | Code from the pinned [Monarch revision](https://github.com/meta-pytorch/monarch/tree/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb) | Browser adaptation |
| --- | --- | --- |
| [Mailbox](src/mail.rs) | [ordering.rs](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/ordering.rs) sequence keys and single-send stamping, [sequenced.rs](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/hyperactor/src/sequenced.rs) receiver, ring, spillover and duplicate handling | One ordered session per actor mailbox, integer addresses and payload tickets. A Rust ready queue allows one active ticket. Python wakes the selected handler and returns the ticket in a finally block. |
| [Mesh](src/mesh.rs) | [Slice](https://github.com/meta-pytorch/monarch/blob/a9769462fdd922e2ef5c5b74ffab9e90a9b787eb/ndslice/src/slice.rs) and selected Extent, Point and coordinate operations from view.rs | Names remain in Python. The bridge passes ordinal dimensions and checks nonnegative signed 32-bit indices. Each view must be read synchronously before loading another. |
| [Cast](src/routing.rs) | hyperactor_cast/src/tile.rs tilers, interval selection and policy dispatch | Chapter 15 builds parent maps for dense 2D meshes up to 4,096 ranks. It compares Rust's bounded fanout against Python and also runs block partitioning and bisection. Local calls fan out directly. |
| [Channel](src/wire.rs) | hyperactor/src/channel/net.rs header writer, net/framed.rs frame layout and net/session.rs ordered receive branches and AckWatermark | Chapter 26 passes decoded sequence numbers or field values. Acknowledgement tests pack up to eight 4-bit values. Async I/O and tracing are omitted. The adapter assumes successful queue insertion. |

Each `extract_*.py` records the exact source ranges, checked file digests and edits. The generator drops dependency-specific derives and imports. The glue replaces transport types with small local handles, counts duplicate warnings and uses standard-library containers. The upstream BSD license is embedded in the page and in the generated Python module.

The compiled path covers the synchronous operations listed above. It does not start a native Hyperactor process, load PyO3, run Tokio network tasks, or provide GPU kernels, collectives or RDMA. It cannot establish multi-host fault tolerance, throughput or process isolation. The Rust program shown in chapter 27 is a separate native example.
