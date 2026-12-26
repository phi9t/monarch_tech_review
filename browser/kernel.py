"""Notebook protocol for the Pyodide worker."""

import contextlib
import io
import json
import linecache
import math
import traceback

import monarch
from js import monarchProcesses
from pyodide.code import eval_code_async, find_imports

events = []
charts = []


def trace(event):
    if len(events) < 5000:
        events.append(event)


def viz(values):
    """Show a bar chart of finite values inline with the cell."""
    pairs = [(str(k), float(v)) for k, v in values.items()]
    if not all(math.isfinite(v) for _, v in pairs):
        raise ValueError("Chart values must be finite")
    charts.append(pairs)


class Output(io.StringIO):
    def write(self, s):
        if self.tell() < 65536:
            super().write(s[: 65536 - self.tell()])
        return len(s)


if monarch.worker_id:
    monarch.set_trace(lambda event: monarchProcesses.event(json.dumps(event)))
else:
    monarch.set_trace(trace)
scope = {"__name__": "__main__", "viz": viz}


async def run_cell(source, number):
    charts.clear()
    events.clear()
    out = Output()
    error = ""
    name = f"<cell {number}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            if {"numpy", "monarch_numpy"}.intersection(find_imports(source)):
                await monarchProcesses.requireNumpy()
            value = await eval_code_async(source, globals=scope, filename=name)
            if value is not None:
                scope["_"] = value
                print(repr(value))
        except BaseException as exc:  # noqa: BLE001 - a cell must not terminate the kernel
            tb = exc.__traceback__
            while tb and not tb.tb_frame.f_code.co_filename.startswith("<cell "):
                tb = tb.tb_next
            error = "".join(traceback.format_exception(type(exc), exc, tb))[-10000:]
    output = out.getvalue()
    if len(output) == 65536:
        output += "\n[output truncated]"
    return json.dumps(
        {"text": output, "error": error, "events": events, "charts": charts}
    )


run_cell  # noqa: B018 - py.runPython returns this callable to the worker
