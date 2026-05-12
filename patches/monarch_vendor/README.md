# Vendoring `third_party/monarch`

The submodule stays at an **upstream tag** (`v0.4.1` per [AGENTS.md](../../AGENTS.md)). **No mandatory source patches** are required for:

- Exploring actors with the PyPI **`torchmonarch==0.4.1`** wheel in `third_party/monarch/.venv` (see `./scripts/build_vendored_monarch_without_tensor_engine.sh`).
- Presentation notebooks using **`torchmonarch`** from PyPI in the repo root environment.

During development we **did not retain** edits under `third_party/monarch/`; a brief experiment with **`setup.py` RUSTFLAGS** was reverted upstream-style so the submodule matches the tagged tree.

Incidental tooling (npm/yarn touching `monarch_dashboard/frontend` lockfiles) is **not** part of vendoring — reset with:

```bash
git submodule update --init --recursive
cd third_party/monarch && git checkout -- .
```

If you see **`pathspec … did not match any file(s)`** from `git submodule update --init …`, Git does not yet know `third_party/monarch` as a submodule (missing remote entry in `.git/config`). Typical fixes:

- **Fresh clone**: `git clone --recurse-submodules <repository-url>`
- **Existing repo**: ensure [`.gitmodules`](../../.gitmodules) matches your checkout, then:

  ```bash
  git submodule init
  git submodule update --init --recursive
  ```

Older Git versions may reject `git submodule update --init PATH`; use **`--recursive`** **without** a path to sync all submodule entries listed in `.gitmodules`.

## Optional patches

Patches in `optional/` tweak OSS build ergonomics **after** checkout.

[`apply_optional_patches.sh`](../../scripts/vendor_monarch/apply_optional_patches.sh) prefers `git apply` for `0001-…`; if the diff rejects (upstream drift **or overlay already applied**), it **`grep`s for idempotency** and otherwise runs **[`setup_rust_threads_overlay.py`](../../scripts/vendor_monarch/setup_rust_threads_overlay.py)** (exact string swap of the `rustflags = ["-Zthreads=16", …]` line). Regenerate **`0001-…`** from a clean `v0.4.1` tree if that line disappears in a bumped Monarch pin.

| Patch | Purpose |
|-------|---------|
| [`optional/0001-setup-py-monarch-rust-threads.patch`](optional/0001-setup-py-monarch-rust-threads.patch) | Lets `MONARCH_RUST_THREADS` override `-Zthreads` in `setup.py` (default remains `16`) for setuptools-rust / flaky proc-macro builds. |

Apply all optional patches:

```bash
./scripts/vendor_monarch/apply_optional_patches.sh
```

## Source build reminders

Upstream: `USE_TENSOR_ENGINE=0 uv sync` in `third_party/monarch/` (Rust nightly matching `third_party/monarch/rust-toolchain`, protobuf, CMake, ninja, …; see Monarch `README.md`).

### Source builds and `zvariant`

On several hosts the **editable** setuptools-rust step fails compiling **crates.io `zvariant` 5.11.x** alongside **`zbus`**, typically with errors like **`E0463`** / “can't find crate for `zvariant_derive`” or follow-on “cannot determine resolution for the import” / **`#[zvariant(...)]`** not found. Those come from rustc’s resolution of **`extern crate self as zvariant`** interacting with **`zvariant_derive`** helper attributes (not from `USE_TENSOR_ENGINE=0` alone).

Mitigations maintained in-repo:

| Goal | Command / knob |
|------|----------------|
| **Reliable Monarch import for actors / labs** | `MONARCH_VENDOR_WHEEL_ONLY=1 ./scripts/build_vendored_monarch_without_tensor_engine.sh` (pins `torchmonarch` version from repo root **`pyproject.toml`**) |
| **Force editable source; fail if compile breaks** | `MONARCH_REQUIRE_SOURCE=1 ./scripts/build_vendored_monarch_without_tensor_engine.sh` |
| **(Optional) Tune `-Zthreads` in `setup.py` before compiling** | `MONARCH_APPLY_SETUP_OVERLAY=1` plus optional **`MONARCH_RUST_THREADS=1`** (uses [`setup_rust_threads_overlay.py`](../../scripts/vendor_monarch/setup_rust_threads_overlay.py)); dirty `setup.py` until `git checkout -- setup.py` in the submodule |

Track upstream Monarch / dbus2 toolchain fixes; regenerate optional patches after bumping `third_party/monarch` pins.
