# Monarch technical review

**[Open the executable notebook](https://phi9t.github.io/monarch_tech_review/)** · [Native marimo lessons](notebooks/) · [Monarch and Ray](docs/monarch-vs-ray-analysis.md)

Change `width = 4` to `width = 2` in the first cell and press **Shift + Enter**. The mesh inspector will show two actors and eight events. Scrub through the trace to see which messages were enqueued before either actor replied.

The nine chapters contain 39 editable Python cells. **Run chapter** restarts Python and runs the cells in order. **Ctrl/⌘ + Enter** runs one cell without moving. Add a scratch cell to query live objects. **Stop** terminates the worker even during an infinite loop. Edits stay in this browser when local storage is available. The **.ipynb** download includes your edits, the Python transport and the Zorplex tasks for a fresh Python 3.11+ Jupyter kernel.

You can also [download index.html](https://github.com/phi9t/monarch_tech_review/raw/refs/heads/main/docs/index.html) and open it in a current browser. The notebook loads the pinned Pyodide 314.0.8 distribution from jsDelivr, so leave network access enabled. Code runs locally in a Web Worker. Only run code you trust.

## What executes

The browser uses **CPython compiled to WebAssembly** and the **Monarch 0.8.1 Python actor frontend**. [The port builder](browser/port.py) extracts upstream definitions from the pinned submodule, including `Actor`, `ActorMesh`, `@endpoint`, mesh operations, result access, signature checks, errors and client hooks. [The browser transport](browser/runtime.py) implements the underlying operations with asyncio mailboxes, copied Python messages and logical ranks in a single interpreter. Changing an endpoint changes the code that executes.

The published `torchmonarch` wheels use native bindings. The port implements the subset used in the lessons. Use `await` for pending results. It does not reproduce process isolation, native fault termination, scheduling, serialization costs or hardware performance. The trace shows event order and retains up to 5,000 events per cell. The browser's tensor, network and quorum exercises use explicit arithmetic and local buffers. Use **Native notebook** to read the corresponding full lesson and open its marimo source for real processes, PyTorch, CUDA, NCCL or RDMA.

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

Regenerate the Pages bundle after changing the lessons, upstream pin, Zorplex tasks or UI. The build reads the submodule and requires only Python 3.11+. Every native notebook has a matching file under [browser/lessons](browser/lessons/). Each `# %%` block is a separate cell. A chapter shares one Python namespace.

```bash
./scripts/export_html.sh
python3 browser/port.py --check
python3 browser/test_runtime.py
python3 browser/test_runtime.py --lessons
uv run python browser/test_runtime.py --native
uv run python browser/test_runtime.py --native --lessons
uv run --no-project --with playwright playwright install chromium
uv run --no-project --with playwright python browser/check_browser.py
```

The same nine labs also passed against the 26 December 2026 nightly. Check compatibility in a separate environment without changing the stable pin.

```bash
uv run --no-project --with torchmonarch==0.9.0.dev20261226 python browser/test_runtime.py --native --native-version 0.9.0.dev20261226 --lessons
```

Commit the generated [docs](docs/) with the sources. The existing GitHub Pages workflow deploys that directory on pushes to main. Previous chapter URLs redirect to the matching lab. To exercise all nine native notebooks through marimo export and interactive launch, use the validation script. It writes standalone native snapshots to `build/native/` to keep Pages intact.

```bash
./scripts/zephyr_uv_run.sh python scripts/validate_tutorials.py --mode all
./scripts/zephyr_uv_run.sh pytest
```

## Sources

This review builds on the [GPU Mode Monarch presentation](https://github.com/allenwang28/monarch-gpu-mode). See the [Monarch documentation](https://meta-pytorch.org/monarch/) and [upstream release history](https://github.com/meta-pytorch/monarch/releases). The generated [Python frontend](docs/monarch.py) includes Meta's BSD license.
