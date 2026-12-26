# Repository Guidelines

## Project Structure & Module Organization
- `third_party/monarch`: Git submodule for **[Monarch](https://github.com/meta-pytorch/monarch)** sources (pinned to release **v0.8.1**). Run `git submodule update --init --recursive` after clone. The Python package is still **`torchmonarch`** from PyPI at the same version.
- `notebooks/`: Primary marimo notebooks (`01_...py` through `08_...py`) for the presentation flow; keep filenames numeric and topic-based (example: `09_new_topic.py`).
- `src/`: Reusable Python modules.
- `src/monarch_utils/`: service registry and routing utilities.
- `src/zorplex_rl/`: Zorplex task specs and evaluation logic.
- `src/rl_primitives.py`: shared RL dataclasses used across notebooks.
- `scripts/`: operational scripts (`export_html.sh`, benchmark/eval runners, sanity tests).
- `src/monarch_numpy/rows.py` owns row placement, supported NumPy operations, explicit materialization and reductions. Keep CPython exports, Pyodide workers and native checks aligned when changing this binding.
- `browser/`: browser UI, worker, actor transport and ordered lab cells. Keep a corresponding lab for each native notebook. Advanced labs pair with upstream readings in `browser/tours.py`. Check the index, readings and lesson metadata when changing the pin. Rebuild and verify `docs/monarch.wasm` with the instructions in `browser/wasm/README.md` when the Rust sources change.
- `docs/`: the generated browser notebook, chapter redirects and Monarch port. Edit their sources in `browser/`. The Monarch–Ray comparison is maintained directly.
- `.vscode/`: committed [`extensions.json`](.vscode/extensions.json) and [`settings.json`](.vscode/settings.json) (marimo + Python defaults for Cursor/VS Code); other paths under `.vscode/` stay gitignored.

## Bumping Monarch (`torchmonarch` + submodule)

When aligning this repo with a new **Monarch release** (example: PyPI `torchmonarch==0.8.1` and git tag `v0.8.1` on [meta-pytorch/monarch](https://github.com/meta-pytorch/monarch)):

1. Set **`torchmonarch==<version>`** in [`pyproject.toml`](pyproject.toml). Adjust **`torch==...`** only if release notes or Zephyr Spack require it; keep Zephyr’s rule of not installing conflicting CUDA wheels in `.venv`.
2. In **`third_party/monarch`**: `git fetch origin && git checkout <tag>` (detached HEAD at release commit).
3. **Hygiene**: In `notebooks/` and `scripts/` (excluding `third_party/`), avoid `monarch._src` in presentation code; use **`is_ibverbs_available()`** / **`get_rdma_backend()`** instead of deprecated **`is_rdma_available()`** where RDMA capability is checked. For HF-heavy notebooks (**`05`**, **`08`**), set **`MONARCH_PRESENTATION_OFFLINE_HF=1`** only when you rely on a pre-populated HuggingFace cache (otherwise leave unset so exports and first runs can download).
4. Extend [`tests/monarch/test_capability_guards.py`](tests/monarch/test_capability_guards.py) if notebooks import new symbols.
5. On Zephyr: **`./scripts/zephyr_uv_sync.sh`** then **`./scripts/zephyr_uv_run.sh pytest`** (and GPU-marked tests as available).
6. Regenerate GitHub Pages artifacts: **`./scripts/export_html.sh`** (or **`./scripts/zephyr_uv_run.sh`** … per [`CLAUDE.md`](CLAUDE.md)).

## Zephyr Container Infra Workflow
- Execute repository commands through Zephyr container infra, not directly on the host.
- Open an interactive container shell with `./scripts/zephyr_shell.sh` (defaults to snapshot image `sygaldry/zephyr:spack`).
- Override image if needed with `./scripts/zephyr_shell.sh --image sygaldry/zephyr:base`.
- Initialize/update the project venv with `./scripts/zephyr_uv_sync.sh`.
- Run all repo commands through `./scripts/zephyr_uv_run.sh ...` (example: `./scripts/zephyr_uv_run.sh pytest`).
- Use `.codex/skills/zephyr-launch-validate/scripts/launch_and_validate.sh` to launch notebooks with validation in one step.
- Do not install upstream PyTorch/CUDA wheel packages in `.venv`; rely on Zephyr-provided packages from `/opt/spack_store/view`.

## Build, Test, and Development Commands
- `./scripts/zephyr_shell.sh`: open interactive Zephyr container shell with this repo mounted.
- `./scripts/zephyr_uv_sync.sh`: sync `.venv` while reusing Zephyr-provided packages.
- `./scripts/zephyr_uv_run.sh marimo edit notebooks/01_history_and_vision.py`: open notebook in interactive edit mode.
- `./scripts/zephyr_uv_run.sh marimo run notebooks/01_history_and_vision.py`: run notebook as read-only app.
- `./scripts/export_html.sh` rebuilds the portable notebook using the checked-out Monarch source. Run `python browser/build.py --check` before a rebuild to identify stale committed artifacts. Run `uv run --script browser/verify.py --install-browser` for the CPU-only release checks, including both backends, actual worker loss, a notebook export and all lessons. See the README for prerequisites. Native marimo validation writes to `build/native` by default.
- `./scripts/zephyr_uv_run.sh pytest`: run Python tests and script-based test files.
- `./scripts/zephyr_uv_run.sh ruff check .` and `./scripts/zephyr_uv_run.sh ruff format .`: lint and format code.

## Coding Style & Naming Conventions
- Target Python 3.11+; use 4-space indentation and type hints for reusable code in `src/` and `scripts/`.
- Keep notebook filenames prefixed with ordered numbers (`01_`, `02_`, ...).
- Prefer small, composable functions in `src/`; keep notebook cells focused on one concept.
- Run `ruff check` and `ruff format` before opening a PR.

## Testing Guidelines
- Framework: `pytest`.
- Test files should be named `test_*.py` (existing examples in `scripts/`).
- For GPU-dependent paths (e.g., Zorplex benchmark), include lightweight sanity checks that fail fast with clear messages when GPU/runtime requirements are missing.
- Before submitting, run `./scripts/zephyr_uv_run.sh pytest` and any touched script directly (example: `./scripts/zephyr_uv_run.sh scripts/run_zorplex_eval.py --task simple`).

## Commit & Pull Request Guidelines
- Commit messages in this repo are short, imperative, and lower-case (examples: `add nav`, `rerun export`, `notebooks updates`).
- Keep commits focused (code vs. exported `docs/` changes should be easy to review).
- PRs should include: what changed, why it changed, impacted notebooks/modules, and screenshots or HTML diffs when presentation output changes.
- Link related issues/tasks and list exact verification commands you ran.
