"""Test the notebook model protocol without importing either ML framework."""

import asyncio
import json
import pickle
import sys
from types import SimpleNamespace

import ml_kernel
import pytest
from monarch_ml import Model, program


def accumulator(start):
    def add(x):
        nonlocal start
        start += x
        return start

    return {"add": add, "invalid": lambda: float("inf")}


def test_independent_models_and_failures(monkeypatch):
    async def bridge(name, request):
        assert name == "torch"
        result = json.loads(ml_kernel._dispatch(request))
        return json.dumps({"result": result, "source": "local", "commit": "test"})

    monkeypatch.setitem(sys.modules, "js", SimpleNamespace(monarchML=bridge))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="probe"))

    async def exercise():
        spec = program("torch", accumulator)
        left = await Model.open(spec, 4)
        right = await Model.open(spec, 7)
        assert (left.version, left.source, left.commit) == ("probe", "local", "test")
        with pytest.raises(TypeError, match="process-local"):
            pickle.dumps(left)
        assert await left.call("add", 2) == 6
        assert await left.call("add", 3) == 9
        with pytest.raises(RuntimeError, match="KeyError"):
            await left.call("no_such_method")
        with pytest.raises(ValueError, match="JSON"):
            await left.call("add", float("nan"))
        with pytest.raises(RuntimeError, match="JSON"):
            await left.call("invalid")
        await left.close()
        with pytest.raises(RuntimeError, match="KeyError"):
            await left.call("add", 3)
        assert await right.call("add", 1) == 8
        await right.close()

    asyncio.run(exercise())
