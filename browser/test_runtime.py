"""Run the same behavioral checks on the browser port and native torchmonarch.

python browser/test_runtime.py
python browser/test_runtime.py --native
python browser/test_runtime.py --lessons
python browser/test_runtime.py --native --lessons
"""

import argparse
import ast
import asyncio
import linecache
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_browser_actor_runtime():
    # The port installs a module named monarch in its own interpreter. Never
    # replace the native runtime in a test runner that imports other suites.
    subprocess.run([sys.executable, __file__], check=True, timeout=30)


def test_browser_lessons():
    subprocess.run([sys.executable, __file__, "--lessons"], check=True, timeout=90)


async def check(native, lessons=False, native_version="0.8.1"):
    if lessons:
        src = str(ROOT / "src")
        sys.path.insert(0, src)
        # Native worker interpreters must also import the repository's Zorplex tasks.
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, (src, os.getenv("PYTHONPATH")))
        )
    if not native:
        sys.path.insert(0, str(ROOT / "docs"))
        import monarch

        events = []
        monarch.set_trace(events.append)
    else:
        from importlib.metadata import version

        import monarch

        assert version("torchmonarch") == native_version, version("torchmonarch")
        assert not hasattr(monarch, "set_trace"), "Browser port imported in native mode"
    if lessons:
        await run_lessons()
        return
    from monarch.actor import (
        Actor,
        ActorError,
        Channel,
        ClientHooks,
        current_rank,
        current_size,
        endpoint,
        set_client_hooks,
        this_host,
        this_proc,
    )

    class Replica(Actor):
        def __init__(self):
            self.index = current_rank()["worker"]
            self.total = 0

        @endpoint
        async def locate(self):
            return self.index, dict(current_rank()), current_size()

        @endpoint
        async def add(self, payload):
            prior = self.total
            await asyncio.sleep(0)
            self.total = prior + payload.pop()
            return self.total

        @endpoint
        async def fail(self):
            raise ValueError("deliberate")

        @endpoint
        async def notify(self, port):
            port.send(self.index)

    class Forward(Actor):
        @endpoint
        async def send(self, replica):
            return await replica.add.call_one([4])

    procs = this_host().spawn_procs({"worker": 2})
    replicas = procs.spawn("replicas", Replica)
    forward = this_proc().spawn("forward", Forward)
    try:
        await replicas.initialized
        assert replicas.actor_class is Replica
        assert str(replicas.region) == "worker=2/1"
        assert len(replicas.actor_addrs()) == 2
        last = replicas.slice(worker=1)
        locations = await replicas.locate.call()
        assert [(dict(p), v) for p, v in locations.items()] == [
            ({"worker": i}, (i, {"worker": i}, {"worker": 2})) for i in range(2)
        ]
        assert locations.item(worker=1) == locations.slice(worker=1).item()
        assert locations.flatten("gpu").item(gpu=1)[0] == 1
        grid = locations.split(worker=("dp", "tp"), dp=1)
        assert grid.sizes == {"dp": 1, "tp": 2}
        assert grid.rename(tp="replica").item(dp=0, replica=1)[0] == 1
        try:
            await replicas.locate.call_one()
        except ValueError:
            pass
        else:
            raise AssertionError("call_one accepted a two-rank mesh")
        assert {(await reply)[0] for reply in replicas.locate.stream()} == {0, 1}
        assert await last.locate.call_one() == (1, {}, {})
        assert (await replicas.locate.choose())[1:] == ({}, {})

        # Both ranks receive private snapshots, and each rank processes
        # the messages in send order even when the first invocation yields.
        payload = [2]
        first = replicas.add.call(payload)
        payload[0] = 100
        second = replicas.add.call([3])
        assert list((await second).values()) == [5, 5]
        assert list((await first).values()) == [2, 2]
        assert list((await first).values()) == [2, 2]
        assert payload == [100]
        try:
            await last.fail.call_one()
        except ActorError as error:
            assert isinstance(error.exception, ValueError)
        else:
            raise AssertionError("Expected a failed call")
        assert await forward.send.call_one(last) == 9
        assert list((await replicas.add.call([1])).values()) == [6, 10]
        port, receiver = Channel.open()
        ignored = receiver.recv()
        await replicas.notify.call(port)
        assert sorted([await receiver.recv(), await receiver.recv()]) == [0, 1]

        del ignored
        if not native:
            # Native root supervision can interrupt a live interpreter.
            failures = []

            class Capture(ClientHooks):
                def __supervise__(self, failure):
                    failures.append(failure.report())
                    return True

            set_client_hooks(Capture())
            try:
                last.fail.broadcast()
                for _ in range(20):
                    if failures:
                        break
                    await asyncio.sleep(0)
                assert len(failures) == 1 and "deliberate" in failures[0]
                assert await replicas.slice(worker=0).add.call_one([1]) == 7
            finally:
                set_client_hooks(None)
            assert {"send", "start", "reply", "error", "spawn"} == {
                event["phase"] for event in events
            }
    finally:
        await forward.stop()
        await replicas.stop()
        await procs.stop()


async def run_lessons():
    """Exercise the same ordered cells on either backend, without the UI."""
    from build import parse_lesson

    for path in sorted((ROOT / "browser/lessons").glob("[0-9]*.py")):
        charts = []
        scope = {"__name__": "__main__", "viz": charts.append}
        for cell in parse_lesson(path):
            if cell["markdown"]:
                continue
            name = f"{path.name} ({cell['title']})"
            text = cell["source"]
            linecache.cache[name] = (len(text), None, text.splitlines(True), name)
            code = compile(text, name, "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            result = eval(code, scope)
            if result is not None:
                await result
        print("PASS", path.stem, charts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--lessons", action="store_true")
    parser.add_argument(
        "--native-version",
        default="0.8.1",
        help="Expected installed torchmonarch version for --native",
    )
    args = parser.parse_args()

    async def main():
        await asyncio.wait_for(
            check(args.native, args.lessons, args.native_version), timeout=90
        )

    asyncio.run(main())
    print(
        "Native" if args.native else "Browser",
        "lessons passed" if args.lessons else "actor checks passed",
    )
