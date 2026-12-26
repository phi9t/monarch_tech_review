# Monarch technical review

**[Open the executable notebook](https://phi9t.github.io/monarch_tech_review/)** · [Native marimo lessons](notebooks/) · [Monarch and Ray](docs/monarch-vs-ray-analysis.md)

Change `width = 4` to `width = 2` in the first cell and press **Shift + Enter**. The mesh inspector will show two actors and eight events. Scrub through the trace to see which messages were enqueued before either actor replied.

The **37 chapters** contain **194 editable Python cells**. **Run chapter** restarts Python and runs the cells in order. **Ctrl/⌘ + Enter** runs one cell without moving. Add a scratch cell to query live objects. **Stop** terminates the worker even during an infinite loop. Edits stay in this browser when local storage is available. The **.ipynb** download includes your edits, the pure Python transport and the Zorplex tasks for a fresh Python 3.11+ Jupyter kernel. The compiled Rust path runs in the browser edition.

You can also [download index.html](https://github.com/phi9t/monarch_tech_review/raw/refs/heads/main/docs/index.html) and open it in a current browser. The notebook loads the pinned Pyodide 314.0.8 distribution from jsDelivr, so leave network access enabled. Code runs locally in Web Workers. Only run code you trust.

## Where to start

- To train with PyTorch and JAX, open [36 · Distributed training](https://phi9t.github.io/monarch_tech_review/#36). Compare the two-worker optimizer with a full-batch run after every step.
- To run real CPU array kernels, open [35 · NumPy on a mesh](https://phi9t.github.io/monarch_tech_review/#35). Place an uneven row split once, compute `np.tanh(x @ weight + bias)`, then compare actor-side sums with dense NumPy.
- To test process isolation, open [33 · Process isolation](https://phi9t.github.io/monarch_tech_review/#33). Write a module global on one rank, read it from a colocated actor and relay a call and a receipt through two different channels.
- To lose a worker mid-request, open [34 · Worker failure and recovery](https://phi9t.github.io/monarch_tech_review/#34). Kill it after an uncommitted update, verify the sibling survives and rebuild from a checkpoint.
- To test Tokio in a browser, open [32 · Tokio on a browser thread](https://phi9t.github.io/monarch_tech_review/#32). Wake a Rust task from JavaScript, cancel partial reads and inspect two independent workers. See [what still needs a host](browser/wasm/PORTABILITY.md).
- To run the Rust receiver directly, open [31 · Hyperactor in WebAssembly](https://phi9t.github.io/monarch_tech_review/#31). Inject gaps, replay duplicates, then check all 12 normal handler admissions and completions. Expand **Rust / Wasm** below a cell to see its calls into the compiled module.
- To inspect the runtime itself, open [30 · How Monarch runs in this tab](https://phi9t.github.io/monarch_tech_review/#30). Compare the same rank and process-identity probe in WebAssembly and native Python.
- For an end-to-end debugging problem, open [29 · Did the trainer commit?](https://phi9t.github.io/monarch_tech_review/#29). Change which sampler holds stale weights. Check the repaired gradient against a finite difference and retry the update after losing the acknowledgement.
- For a code walkthrough, start with [13 · Python to Rust](https://phi9t.github.io/monarch_tech_review/#13). Choose **Source tour** to follow the endpoint from Python through the native call and the pending message. Continue to chapters 14–16 to follow routing and supervision.
- For training systems, compare [22 · Gradient overlap](https://phi9t.github.io/monarch_tech_review/#22) with [25 · GRPO](https://phi9t.github.io/monarch_tech_review/#25). Then use [19 · Distributed telemetry](https://phi9t.github.io/monarch_tech_review/#19) to distinguish one send from three receiver executions.

**[Search lessons and API](https://phi9t.github.io/monarch_tech_review/#api)** (Ctrl/⌘ + K) indexes the original lesson text, code, readings and 567 pinned source entries. Try [Endpoint.stream](https://phi9t.github.io/monarch_tech_review/#api/monarch.actor.Endpoint.stream) or [mesh_orphan_timeout](https://phi9t.github.io/monarch_tech_review/#api/mesh_orphan_timeout). The index includes 170 export names from 20 Python module export lists, 217 selected class members, 56 configuration fields, 104 guides and 20 examples. An export can be a re-export, experimental feature or declaration with no target at this revision. The **Port** filter lists the 21 actor names exported by the browser runtime. It does not imply full method or transport parity.

## What executes

The browser uses **CPython compiled to WebAssembly** and the **Monarch 0.8.1 Python actor frontend**. [The port builder](browser/port.py) extracts upstream definitions from the pinned submodule, including `Actor`, `ActorMesh`, `@endpoint`, mesh operations, result access, signature checks, errors and client hooks. [The worker](browser/worker.js) also instantiates [a second WebAssembly module](docs/monarch.wasm) compiled from pinned Rust code. Mesh rank conversion and selection, Hyperactor sequence assignment and receiver reordering execute in Rust. [The Python adapter](browser/runtime.py) owns handler tasks and serializes Python values. [The worker transport](browser/processes.js) uses Hyperactor's Rust port identities, parser, tagged frames and mesh health transitions. Tokio 1.54.1 drives an upstream Hyperactor receiver task per mailbox. The Rust queue selects which handler runs next. The cast and channel exercises call the compiled algorithms directly. [Build details and limitations](browser/wasm/README.md) describe each boundary.

### Run NumPy on actor ranks

A cell that imports NumPy or the [row binding](src/monarch_numpy/rows.py) triggers a lazy NumPy 2.4.6 download from the [Pyodide 314.0.8 distribution](https://pyodide.org/en/stable/usage/packages-in-pyodide.html). Workers load the package before unpickling array messages. Kernels execute inside the receiving interpreter. An ordinary endpoint can send and receive real ndarrays. Serialized frames still have an 8 MiB limit.

```python
import numpy as np
from monarch.actor import this_host
from monarch_numpy.rows import shard_rows

pool = this_host().spawn_procs({"row": 2})
try:
    x = await shard_rows(pool, np.arange(21, dtype=np.float32).reshape(7, 3))
    scores = np.tanh(x @ np.eye(3, dtype=np.float32) + 0.5)
    print(await np.sum(scores, axis=0))  # Only one vector returns per rank
    print(await scores.gather())         # Materialize all seven rows
finally:
    await pool.stop()
```

Each plan has one two-dimensional numeric input split across a one-dimensional process mesh. Unary ufuncs, scalar or feature-vector arithmetic and a replicated right-hand matrix preserve the row layout. The binding infers shape and dtype from a zero-row input. Each evaluation replays the plan against the original blocks. `await x.stop()` invalidates related expressions. Implicit conversion and mutation are refused. See [the supported operations](src/monarch_numpy/rows.py). PyTorch and JAX do not ship with this Pyodide runtime. This NumPy adapter does not implement autograd, XLA, or Monarch's PyTorch dispatcher.

### PyTorch and JAX in Monarch workers

Open [36 · Distributed training](https://phi9t.github.io/monarch_tech_review/#36), choose **Workers** and press **Run chapter** in a current desktop Chromium with WebAssembly memory64. On a cold start, allow a few minutes for downloads from jsDelivr and Prefix. Closing the chapter or pressing Stop terminates the workers. The exported Jupyter notebook and Local mode keep the code readable and skip browser-only execution.

[Each actor](browser/lessons/36_training.py) runs in Pyodide. On the first `Model.open`, [the worker](browser/wasm64.js) loads an additional PyJS 7.1.0 memory64 Python interpreter in that same Web Worker. Write an ordinary self-contained Python factory in a cell. On the controller, `program("torch", factory)` captures its source. Inside an endpoint, `await Model.open(spec, features, targets)` constructs a persistent model. The factory returns named functions such as `gradient` and `update`. Use `await model.call("gradient")` to invoke one and `await model.close()` for cleanup. Pass small finite JSON values between interpreters. Tensors and autodiff state remain in the model's heap. Use a fresh mesh to switch frameworks.

The lab assigns 9 examples to one worker and 8 to the other. PyTorch uses backward and JAX uses JIT with value-and-grad. A reducer actor on rank zero sums local gradients, divides once by 17 and sends the result to both replicas over Monarch. A separate full-batch model checks loss, gradient and parameters after each step. This is synchronous CPU data parallelism within one tab. It uses actor calls for the reduction and requires no training server, GPU, NCCL or native process group.

#### Choose the framework archives

Pages uses [19 SHA-256 pins](browser/vaso.json) from the [Vaso Wasm64 lock](https://github.com/phi9t/vaso/tree/219a43ece0b01f558bbaf9f146e6d04346dffefa/foundry/native/wasm64). These are published Emscripten packages, including PyTorch 2.15.0a0 and JAX 0.11.2.dev20260824. The JS bootstrap and base Python come from the PyJS npm distribution. Each training cell reports the imported version, worker IDs, lock revision and archive origin.

For local builds, follow the linked Vaso instructions to build both families and run `foundry/build.sh --wasm64 browser --built --rootfs "$rootfs"`. Keep the build receipts. From this repository, with `VASO` pointing to that checkout and `VASO_ESTATE_ROOT` to its build estate, run

```bash
python3 browser/vaso.py --lock "$VASO/foundry/native/wasm64/pixi.lock"
out="$VASO_ESTATE_ROOT/vaso/wasm64/out"
uv run --script browser/verify.py --install-browser --chapters 36 --vaso-out "$out"
python3 browser/build.py --vaso-out "$out" --destination build/wasm64
python3 -m http.server 8000 --bind 127.0.0.1 --directory build/wasm64
```

Open [the local lab](http://127.0.0.1:8000/#36). The builder stages exactly one archive each for libtorch, pytorch, jaxlib and jax, hashes the staged files and leaves the remaining dependencies pinned. A missing or ambiguous archive fails the build. The **local** label identifies file origin. Only the build receipts establish how those files were produced. The committed Pages bundle stays on the published pins.

### Choose a process backend

**Workers** is the default. It gives every rank of `this_host().spawn_procs(...)` a dedicated Worker with its own Pyodide, module cache, Tokio runtime and Wasm memory. `this_proc().spawn(...)` stays in the caller's interpreter. The controller transfers a compiled WebAssembly.Module at boot and connects each pair of processes with a MessageChannel. Actor calls, replies and explicit port messages go directly to the destination. Hyperactor frames carry trusted cloudpickle payloads. The browser envelope and Python codec are specific to this port. Keep the page and notebook code trusted.

The **Local** option runs logical ranks in the controller for lower memory use. The header selector restarts the kernel and preserves edits. Append `?backend=workers` or `?backend=local` before the chapter fragment to override defaults. In Workers mode, create process meshes on the controller. A session supports eight live process workers and 8 MiB per serialized message. Reuse the pool, call `await pool.stop()` when done, or use **Run chapter** for a clean session. Worker IDs belong to the kernel and are independent of OS PIDs.

The published `torchmonarch` wheels use native bindings. The port implements the subset used in the lessons. Use `await` for pending results. Worker termination and recovery are browser operations. Native scheduling, transport interoperability, serialization costs and hardware performance require a host. The trace shows event order and retains up to 5,000 events per cell. Chapters 04 and 35 run NumPy kernels. The network and quorum exercises model cluster services with local buffers. Use **Native notebook** for the full marimo lessons in chapters 01–08. Chapters 09–29 include 63 guided Python and Rust excerpts under **Source tour**. These readings are extracted from the pinned checkout. The chapter 27 example is a separate Rust application for native builds. The browser loads its own precompiled Rust components. The timing and histogram fixtures in chapters 19 and 28 are projections from real CPU runs. The chapters identify modeled protocols and synthetic data separately.

| Chapter | Experiment |
| --- | --- |
| [01 · Actors](https://phi9t.github.io/monarch_tech_review/#01) | Slice a mesh, inspect rank-ordered addresses and collect channel replies. |
| [02 · Interactive jobs](https://phi9t.github.io/monarch_tech_review/#02) | Reuse workers and catch a biased gradient reduction on uneven shards. |
| [03 · Recovery](https://phi9t.github.io/monarch_tech_review/#03) | Lose an acknowledgement, retry, then catch a broadcast failure with `ClientHooks`. |
| [04 · Tensors](https://phi9t.github.io/monarch_tech_review/#04) | Rebuild a sharded matrix product and check it against a local oracle. |
| [05 · Rollouts](https://phi9t.github.io/monarch_tech_review/#05) | Score Zorplex answers and compare two schedules with simulated durations. |
| [06 · Services](https://phi9t.github.io/monarch_tech_review/#06) | Route requests, quarantine unhealthy replicas and probe for recovery. |
| [07 · Weight sync](https://phi9t.github.io/monarch_tech_review/#07) | Pin a snapshot during wraparound and re-shard rows into columns. |
| [07b · RDMA](https://phi9t.github.io/monarch_tech_review/#07b) | Compare registration and copy plans with local byte buffers. |
| [08 · Training](https://phi9t.github.io/monarch_tech_review/#08) | Train a categorical tool-use policy with generator, replay and trainer actors. |

## Advanced chapters

| Chapter | Experiment |
| --- | --- |
| [09 · Mesh algebra](https://phi9t.github.io/monarch_tech_review/#09) | Split and flatten dimension labels and catch a stride-dependent remap. |
| [10 · Messages](https://phi9t.github.io/monarch_tech_review/#10) | Compare streaming, collecting, choosing a responder and cancelling an observation. |
| [11 · Ownership](https://phi9t.github.io/monarch_tech_review/#11) | Handle a fatal child failure, restore state and fence off the previous generation. |
| [12 · Concurrency](https://phi9t.github.io/monarch_tech_review/#12) | Force a lost update and bound the number of in-flight requests. |
| [13 · Dispatch](https://phi9t.github.io/monarch_tech_review/#13) | Follow an endpoint call through serialization and the Python-to-Rust boundary. |
| [14 · Hyperactor](https://phi9t.github.io/monarch_tech_review/#14) | Distinguish a handle, a typed reference and a mailbox port. |
| [15 · Multicast](https://phi9t.github.io/monarch_tech_review/#15) | Construct and check a forwarding tree for overlapping selections. |
| [16 · Supervision](https://phi9t.github.io/monarch_tech_review/#16) | Reconcile delayed health reports and examine a failure detector. |
| [17 · Bootstrap](https://phi9t.github.io/monarch_tech_review/#17) | Compare a cached allocation with a fresh deployment and reject a stale worker. |
| [18 · Rendezvous](https://phi9t.github.io/monarch_tech_review/#18) | Audit SPMD rank assignments, store reachability and configuration precedence. |
| [19 · Telemetry](https://phi9t.github.io/monarch_tech_review/#19) | Join three native receiver records to their spans without inflating the counts. |
| [20 · Stall diagnosis](https://phi9t.github.io/monarch_tech_review/#20) | Use incomplete execution history to isolate the first missing event. |
| [21 · Tensor dispatch](https://phi9t.github.io/monarch_tech_review/#21) | Reorder an in-place mutation and catch two equal shapes with different values. |
| [22 · Streams](https://phi9t.github.io/monarch_tech_review/#22) | Check a gradient, then move a borrow dependency and measure the modeled critical path. |
| [23 · Serving](https://phi9t.github.io/monarch_tech_review/#23) | Place replicas on devices and compare round robin, least loaded and sticky routing. |
| [24 · WeightBridge](https://phi9t.github.io/monarch_tech_review/#24) | Map trainer shards to a fused QKV layout and inject an early ready flag. |
| [25 · GRPO](https://phi9t.github.io/monarch_tech_review/#25) | Verify the clipped objective and KL derivative with a two-sided finite difference. |
| [26 · Channels](https://phi9t.github.io/monarch_tech_review/#26) | Split frames at every byte and replay messages across a reconnect. |
| [27 · Rust](https://phi9t.github.io/monarch_tech_review/#27) | Assemble a Hyperactor reservation service and run its Python counterpart against an oracle. |
| [28 · Observability](https://phi9t.github.io/monarch_tech_review/#28) | Reconstruct histogram bounds and truncate a modeled telemetry segment. |
| [29 · Capstone](https://phi9t.github.io/monarch_tech_review/#29) | Replay one stale shard and recover a committed update after a lost reply. |
| [30 · Browser port](https://phi9t.github.io/monarch_tech_review/#30) | Inspect the loaded module, count distinct processes and trace a copied payload. |
| [31 · Rust in WebAssembly](https://phi9t.github.io/monarch_tech_review/#31) | Inject sequence gaps and duplicate deliveries, then verify that real actor calls enter the compiled receiver. |
| [32 · Tokio](https://phi9t.github.io/monarch_tech_review/#32) | Observe a receiver task on a normal actor call, wake parked tasks, fragment a frame and send work to two peer workers. |
| [33 · Workers](https://phi9t.github.io/monarch_tech_review/#33) | Probe interpreter isolation, send a mesh and a reply port to a peer, and check a binary payload. |
| [34 · Failure](https://phi9t.github.io/monarch_tech_review/#34) | Terminate a worker with a pending call, verify a sibling and reject the stale address after recovery. |
| [35 · NumPy](https://phi9t.github.io/monarch_tech_review/#35) | Run a sharded affine layer with real NumPy ufuncs and compare partial reductions to dense execution. |
| [36 · Distributed training](https://phi9t.github.io/monarch_tech_review/#36) | Train on two uneven shards with PyTorch autograd and JAX JIT, and compare all 24 SGD updates. |

## Native notebooks

The native track pins [Monarch v0.8.1](https://github.com/meta-pytorch/monarch/releases/tag/v0.8.1) in both PyPI and [third_party/monarch](third_party/monarch). It uses Python 3.11+ and PyTorch 2.15.0. Actors work on CPU. The larger demos require the hardware and model access described in their cells. CUDA, ibverbs, and the slower model-training paths need separate validation.

```bash
git clone https://github.com/phi9t/monarch_tech_review.git
cd monarch_tech_review
git submodule update --init third_party/monarch
uv sync
uv run marimo edit notebooks/01_history_and_vision.py
```

### Zephyr container mode

On Zephyr infra, use the wrappers below to enforce `.venv` on Spack Python with system site-packages and avoid installing upstream Torch wheels:

- `./scripts/zephyr_shell.sh` defaults to snapshot image `sygaldry/zephyr:spack`.
- Override image when needed, e.g. `./scripts/zephyr_shell.sh --image sygaldry/zephyr:base`.

```bash
./scripts/zephyr_uv_sync.sh
./scripts/zephyr_uv_run.sh marimo edit notebooks/01_history_and_vision.py
```

## Running the Notebooks

### Cursor / VS Code (native marimo UI)

You can edit these `.py` notebooks inside **Cursor** or **VS Code** with the official [marimo extension](https://marketplace.visualstudio.com/items?itemName=marimo-team.vscode-marimo) ([announcement](https://marimo.io/blog/vscode)). After opening the repo:

1. Install workspace recommendations when prompted (or install **`marimo-team.vscode-marimo`** and **`ms-python.python`** manually).
2. Run **Python: Select Interpreter** and choose `.venv` (create it with `uv sync` or `./scripts/zephyr_uv_sync.sh` inside Zephyr).
3. Open a file under `notebooks/`, then use the marimo control in the editor toolbar to open the notebook view.

Zephyr still provides the canonical CUDA/torch stack: use `./scripts/zephyr_shell.sh` and `./scripts/zephyr_uv_run.sh` when you need container-matched PyTorch; the IDE extension runs against whichever interpreter you select.

### Option 1: Interactive mode (recommended)

This opens the notebook in your browser with live editing:

```bash
# Run a specific notebook
uv run marimo edit notebooks/01_history_and_vision.py

# Or run any notebook
uv run marimo edit notebooks/08_rl_e2e.py
```

On Zephyr infra, prefer:

```bash
./scripts/zephyr_uv_run.sh marimo edit notebooks/01_history_and_vision.py
```

### Option 2: App mode (read-only)

This runs the notebook as a read-only app:

```bash
uv run marimo run notebooks/01_history_and_vision.py
```

### Option 3: Export to HTML

```bash
uv run marimo export html notebooks/01_history_and_vision.py -o output.html
```

On Zephyr infra:

```bash
./scripts/zephyr_uv_run.sh marimo export html notebooks/01_history_and_vision.py -o output.html
```

## Build and test

From a checkout with Git, uv, Node, Chromium system dependencies and outbound access to jsDelivr and Prefix, verify the published artifacts and run every browser chapter with one command. This uses a separate Python 3.12 environment and leaves the project's Torch stack alone.

```bash
git submodule update --init third_party/monarch
uv run --script browser/verify.py --install-browser
```

Omit `--install-browser` after the first run. To focus on tensors and transport, add `--chapters 04 33 34 35 36`. The [verifier](browser/verify.py) first checks the committed Python, frontend, embedded payload, redirects, and Rust receipt against their sources. It then runs Ruff, Python tests, Node Wasm tests, and Chromium against a loopback server. It exercises suspended calls, worker shutdown, Local mode and the downloaded NumPy notebook even on a focused run. The verifier does not rebuild stale files. `python3 browser/build.py --check` runs just the source and artifact checks.

Regenerate the Pages bundle after changing the lessons, upstream pin, Zorplex tasks or UI. The HTML build reads the submodule and the checked-in WebAssembly module and requires only Python 3.11+. After a Rust change or pin update, [rebuild the module](browser/wasm/README.md) first. Every native notebook has a matching file under [browser/lessons](browser/lessons/). Keep the advanced chapter names in [build.py](browser/build.py), line ranges in [tours.py](browser/tours.py) and the source index in [catalog.py](browser/catalog.py) in sync with the pin. Run `python -m pytest browser/test_catalog.py` after updating. Each `# %%` block is a separate cell. A chapter shares one Python namespace.

```bash
./scripts/export_html.sh
python3 browser/port.py --check
python3 browser/test_runtime.py
uv run --no-project --with numpy==2.4.6 python browser/test_runtime.py --lessons
uv run python browser/test_runtime.py --native
uv run python browser/test_runtime.py --native --lessons
uv run --script browser/verify.py --chapters 04 33 34 35 36
```

The same nine labs also passed against the 26 December 2026 nightly. Check compatibility in a separate environment without changing the stable pin.

```bash
uv run --no-project --with numpy==2.4.6 --with torchmonarch==0.9.0.dev20261226 python browser/test_runtime.py --native --native-version 0.9.0.dev20261226 --lessons
```

Commit the generated [docs](docs/) with the sources. The existing GitHub Pages workflow deploys that directory on pushes to main. Previous chapter URLs redirect to the matching lab. To exercise all nine native notebooks through marimo export and interactive launch, use the validation script. It writes standalone native snapshots to `build/native/` to keep Pages intact.

```bash
./scripts/zephyr_uv_run.sh python scripts/validate_tutorials.py --mode all
./scripts/zephyr_uv_run.sh pytest
```

## Sources

This review builds on the [GPU Mode Monarch presentation](https://github.com/allenwang28/monarch-gpu-mode). See the [Monarch documentation](https://meta-pytorch.org/monarch/) and [upstream release history](https://github.com/meta-pytorch/monarch/releases). The generated [Python frontend](docs/monarch.py) includes Meta's BSD license.
