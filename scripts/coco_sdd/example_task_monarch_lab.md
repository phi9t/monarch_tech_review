# Task: tighten vendored Monarch local workflow + actor lab docs

## Requirements

1. `./scripts/build_vendored_monarch_without_tensor_engine.sh` documents or supports a one-command fast path (`MONARCH_VENDOR_WHEEL_ONLY=1`) consistent with Zephyr isolation notes.
2. `examples/vendor_monarch/actor_this_proc_lab.py` stays runnable via `third_party/monarch/.venv` after that script succeeds.
3. Do not regress `ruff check` on touched Python files.

## Acceptance criteria

- Running `./scripts/build_vendored_monarch_without_tensor_engine.sh` with `MONARCH_VENDOR_WHEEL_ONLY=1` installs torchmonarch 0.8.1 in `third_party/monarch/.venv` and imports `monarch.actor` successfully.
- No edits under `third_party/monarch/` unless absolutely required (prefer repo-owned scripts/examples).
