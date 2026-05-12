"""Minimal Monarch actor probe using `this_proc()` (same-process actor).

Run after preparing the Monarch project environment (see repo root scripts):

    # Preferred: source install without tensor_engine (may fall back to wheel on failure)
    ./scripts/build_vendored_monarch_without_tensor_engine.sh

    # Or invoke the lab with the submodule's uv project:
    uv run --project third_party/monarch python examples/vendor_monarch/actor_this_proc_lab.py

    USE_TENSOR_ENGINE=0 uv run --project third_party/monarch \\
        python examples/vendor_monarch/actor_this_proc_lab.py

Keep the presentation repo's root `.venv` (Zephyr / Spack torch) separate from
`third_party/monarch/.venv` when hacking on vendored Monarch.
"""

from __future__ import annotations

from monarch.actor import Actor, endpoint, this_proc


class Counter(Actor):
    def __init__(self, v: int) -> None:
        self._v = v

    @endpoint
    def value(self) -> int:
        return self._v

    @endpoint
    def bump(self) -> None:
        self._v += 1


def main() -> None:
    proc = this_proc()
    counter = proc.spawn("counter", Counter, 7)
    assert counter.value.call_one().get() == 7
    counter.bump.call_one().get()
    assert counter.value.call_one().get() == 8
    print("this_proc Counter ok:", counter.value.call_one().get())

    # Heavier pattern (multi-proc mesh): see upstream getting_started.py.
    # Spawning `this_host().spawn_procs(...)` starts child processes and is not
    # required for this single-process exploration.
    if False:  # pragma: no cover - documentation-only branch
        from monarch.actor import this_host

        mesh = this_host().spawn_procs(per_host={"gpus": 2})
        counters: Counter = mesh.spawn("counters", Counter, 0)
        counters.bump.broadcast()
        mesh.stop().get()


if __name__ == "__main__":
    main()
