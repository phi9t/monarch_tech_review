"""Monarch Python actors with a Rust/Wasm core and a portable asyncio fallback.

Generate docs/monarch.py with port.py. Only that assembled file is executable.
Processes are logical slots in one interpreter. Rust handles browser geometry
and mailbox ordering. Python owns handler tasks, object copies and replies.
"""

# This is a template. Imports, annotations and references to injected classes
# are resolved in the assembled module by port.py.
# ruff: noqa: F401, F821, UP035
from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import itertools
import logging
import math
import operator
import random
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from pprint import pformat
from textwrap import indent
from traceback import TracebackException
from types import ModuleType, SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Concatenate,
    Dict,
    Generic,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    ParamSpec,
    Protocol,
    Self,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    overload,
)
from weakref import WeakSet, finalize

# This file is also loaded with exec() in a dedicated Pyodide namespace.
__name__ = "monarch.actor"
actor = sys.modules[__name__] = ModuleType(__name__)
monarch = sys.modules["monarch"] = ModuleType("monarch")
monarch.actor = actor
monarch.__version__ = "0.8.1+browser"
if "__file__" in globals():  # The standalone Jupyter export runs directly from memory.
    monarch.__file__ = actor.__file__ = __file__

# Emscripten runs the compiled Rust path. Ordinary CPython and exported Jupyter
# notebooks run without a JS host and keep an independent Python implementation.
_wasm = None
if sys.platform == "emscripten":
    from js import monarchWasm as _wasm

    if _wasm.monarch_abi() != 1:
        raise ImportError("Incompatible Monarch WebAssembly module")
monarch.browser_wasm = _wasm

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


class MethodSpecifier:
    class Init:
        pass

    @dataclass
    class ReturnsResponse:
        name: str

    class ExplicitPort(ReturnsResponse):
        pass


class ActorKind:
    SYNC = "sync"
    ASYNC = "async"


def _integer(value):
    value = operator.index(value)
    if not 0 <= value <= 2**31 - 1:
        raise OverflowError("The Wasm mesh requires nonnegative signed 32-bit indices")
    return value


def _checked(value):
    if value < 0:
        raise ValueError("Rust rejected the mesh shape or index")
    return value


def _load_mesh(sizes, strides=None, offset=0, coords=None):
    # This per-worker scratch view must be read synchronously, without yielding.
    args = [
        (
            _integer(n),
            _integer(0 if strides is None else strides[i]),
            _integer(0 if coords is None else coords[i]),
        )
        for i, n in enumerate(sizes)
    ]
    _checked(_wasm.mesh_reset(_integer(offset)))
    for dim in args:
        _checked(_wasm.mesh_axis(*dim))
    return _checked(_wasm.mesh_dense() if strides is None else _wasm.mesh_build())


@dataclass
class NDSlice:
    offset: int
    sizes: Sequence[int]
    strides: Sequence[int]

    def __len__(self):
        return math.prod(self.sizes)

    def nditem(self, coords):
        if any(i < 0 or i >= n for i, n in zip(coords, self.sizes, strict=True)):
            raise IndexError("index out of range")
        if _wasm is not None:
            _load_mesh(self.sizes, self.strides, self.offset, coords)
            return _checked(_wasm.mesh_location())
        return self.offset + sum(i * s for i, s in zip(coords, self.strides))


class Extent(dict):
    def __init__(self, labels, sizes):
        super().__init__(zip(labels, sizes, strict=True))


class Point(Mapping):
    def __init__(self, rank, extent):
        self.rank = rank
        self.extent = extent
        if _wasm is not None:
            _load_mesh(extent.values())
            _checked(_wasm.mesh_coordinates(_integer(rank)))
            self._coords = {
                k: _checked(_wasm.mesh_coord(i)) for i, k in enumerate(extent)
            }
            return
        self._coords = {}
        for key in reversed(extent):
            rank, self._coords[key] = divmod(rank, extent[key])

    def __len__(self):
        return len(self.extent)

    def size(self, label):
        return self.extent[label]

    def __iter__(self):
        return iter(self.extent)

    def __getitem__(self, key):
        return self._coords[key]

    def __repr__(self):
        return "{" + ", ".join(f"{k!r}: {self[k]}/{self.size(k)}" for k in self) + "}"


@dataclass
class Shape:
    labels: list[str]
    ndslice: NDSlice

    @classmethod
    def dense(cls, dimensions):
        sizes = list(dimensions.values())
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Each dimension must have a positive integer size")
        if _wasm is not None:
            _load_mesh(sizes)
            strides = [_checked(_wasm.mesh_stride(i)) for i in range(len(sizes))]
        else:
            strides = [math.prod(sizes[i + 1 :]) for i in range(len(sizes))]
        return cls(list(dimensions), NDSlice(0, sizes, strides))

    @property
    def region(self):
        return self

    @property
    def extent(self):
        return Extent(self.labels, self.ndslice.sizes)

    def __str__(self):
        prefix = f"{self.ndslice.offset}+" if self.ndslice.offset else ""
        return prefix + ",".join(
            f"{label}={size}/{stride}"
            for label, size, stride in zip(
                self.labels, self.ndslice.sizes, self.ndslice.strides
            )
        )

    def ranks(self):
        if _wasm is not None:
            s = self.ndslice
            length = _load_mesh(s.sizes, s.strides, s.offset)
            # Another mesh can become active between two calls to next().
            yield from [_checked(_wasm.mesh_get(i)) for i in range(length)]
            return
        for coords in itertools.product(*(range(n) for n in self.ndslice.sizes)):
            yield self.ndslice.nditem(coords)

    def at(self, label, index):
        return self.select(label, index)

    def select(self, label, selector):
        axis = self.labels.index(label)
        labels = list(self.labels)
        sizes = list(self.ndslice.sizes)
        strides = list(self.ndslice.strides)
        if _wasm is not None:
            if isinstance(selector, slice):
                bounds = tuple(_integer(n) for n in selector.indices(sizes[axis]))
                _load_mesh(sizes, strides, self.ndslice.offset)
                _checked(_wasm.mesh_select(axis, *bounds))
            else:
                index = _integer(selector)
                _load_mesh(sizes, strides, self.ndslice.offset)
                _checked(_wasm.mesh_at(axis, index))
                del labels[axis]
            dims = range(len(labels))
            return Shape(
                labels,
                NDSlice(
                    _checked(_wasm.mesh_offset()),
                    [_checked(_wasm.mesh_size(i)) for i in dims],
                    [_checked(_wasm.mesh_stride(i)) for i in dims],
                ),
            )
        stride = strides[axis]
        if isinstance(selector, slice):
            indices = range(sizes[axis])[selector]
            if indices.step < 0:
                raise ValueError("Negative strides are unsupported")
            start = indices.start
            sizes[axis] = len(indices)
            strides[axis] *= indices.step
        else:
            start = operator.index(selector)
            del labels[axis], sizes[axis], strides[axis]
        return Shape(
            labels, NDSlice(self.ndslice.offset + start * stride, sizes, strides)
        )


# INSERT MONARCH DEFINITIONS


_FrontendValueMesh = ValueMesh


class ValueMesh(_FrontendValueMesh):
    """Supply the storage operations implemented by Rust in native Monarch."""

    def __init__(self, shape, values):
        self._view = shape
        self._data = values

    @property
    def _shape(self):
        return self._view

    def __len__(self):
        return len(self._data)

    def get(self, rank):
        return self._data[rank]

    def values(self):
        return iter(self._data)


class Future(Generic[R]):
    """Share an eager task without cancelling it when one waiter leaves."""

    def __init__(self, task):
        self._task = task
        self._start = None

    @classmethod
    def _lazy(cls, start):
        result = cls(None)
        result._start = start
        return result

    def _observe(self):
        if self._task is None:
            self._task = asyncio.ensure_future(self._start())
            self._start = None
        return self._task

    @classmethod
    def _from_handle(cls, handle):
        return cls(asyncio.ensure_future(handle))

    def __await__(self):
        return asyncio.shield(self._observe()).__await__()

    def as_asyncio(self):
        return asyncio.shield(self._observe())

    def get(self, *args, **kwargs):
        if not self._observe().done():
            raise RuntimeError(
                "Use await in the browser. Blocking would stop the event loop."
            )
        return self._task.result()


class Port(Generic[R]):
    def __init__(self, queue, once):
        self._queue = queue
        self._once = once
        self._sent = False

    def __deepcopy__(self, memo):
        return self

    def send(self, obj):
        if self._once and self._sent:
            raise RuntimeError("This one-shot port already sent its message")
        self._queue.put_nowait(deepcopy(obj))
        self._sent = True


class PortReceiver(Generic[R]):
    def __init__(self, queue):
        self._queue = queue

    def recv(self):
        return Future._lazy(self._queue.get)


class Channel(Generic[R]):
    @staticmethod
    def open(once=False):
        queue = asyncio.Queue()
        return Port(queue, once), PortReceiver(queue)


def set_trace(callback):
    global _trace
    _trace = callback


_trace = None
_message_ids = itertools.count(1)
_actor_ids = itertools.count(1)
RootClientActor = SimpleNamespace(_hooks=ClientHooks())
_context = contextvars.ContextVar("actor_context")


def context():
    return _context.get(_client)


@dataclass
class MeshFailure:
    address: str
    error: Exception

    def report(self):
        return f"{self.address}: {self.error}"


async def _invoke(method, *args, **kwargs):
    result = method(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


class _RustQueue:
    """Hold Python futures here and let Rust pick the next handler by ID."""

    def __init__(self):
        self.handle = _wasm.mail_open()
        if self.handle < 1:
            raise RuntimeError("Mailbox allocation failed")
        self.waiters = {}
        finalize(self, _wasm.mail_close, self.handle)

    def wake(self):
        chosen = _wasm.mail_claim(self.handle)
        if chosen < 0:
            raise RuntimeError("Mailbox is closed")
        if chosen:
            self.waiters.pop(chosen).set_result(None)

    def reserve(self, message):
        # Both allocations are synchronous. Stamp before the task can yield.
        msg = _integer(message)
        seq = _wasm.mail_sequence(self.handle)
        gate = asyncio.get_running_loop().create_future()
        if _wasm.mail_admit(self.handle, seq, msg) < 0:
            raise RuntimeError("Cannot enqueue the message")
        self.waiters[msg] = gate
        self.wake()
        return self.turn(msg, gate)

    @asynccontextmanager
    async def turn(self, message, gate):
        try:
            await asyncio.shield(gate)
            yield
        finally:
            # Even an interrupted waiter must release its ticket in order.
            if not gate.done():
                gate.add_done_callback(lambda _: self.finish(message))
            else:
                self.finish(message)

    def finish(self, message):
        if _wasm.mail_complete(self.handle, message) != 1:
            raise RuntimeError("Invalid mailbox completion")
        self.wake()


class _Mailbox:
    """Each rank gets an independent serial queue, shared by all of its slices."""

    def __init__(self, name, point, proc, Class, args, kwargs):
        self.name = name
        self.point = point
        self.proc = proc
        self.actor_id = f"browser://{name}/{next(_actor_ids)}"
        self.owner = context().actor_instance
        self.queue = _RustQueue() if _wasm is not None else asyncio.Lock()
        self.stopped = False
        self.actor = None
        self._event("spawn", "", 0)
        self.ready = asyncio.create_task(self._init(Class, *deepcopy((args, kwargs))))

    def _as_rust(self):
        return self

    async def _hook(self, hook, arg):
        token = _context.set(
            SimpleNamespace(actor_instance=self, message_rank=self.point)
        )
        try:
            return await _invoke(hook, arg)
        finally:
            _context.reset(token)

    def _event(self, phase, method, message):
        if _trace is not None:
            _trace(
                {
                    "phase": phase,
                    "actor": self.name,
                    "rank": dict(self.point),
                    "endpoint": method,
                    "id": message,
                }
            )

    async def _init(self, Class, args, kwargs):
        _context.set(SimpleNamespace(actor_instance=self, message_rank=self.point))
        try:
            self.actor = Class(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - init failures go to the owner
            await self.fail(exc)

    async def fail(self, exc):
        await self.stop(exc)
        failure = MeshFailure(self.actor_id, exc)
        owner = self.owner
        while owner is not _client.actor_instance:
            hook = getattr(owner.actor, "__supervise__", None)
            if _is_user_override(hook) and await owner._hook(hook, failure):
                return
            await owner.stop(exc)
            owner = owner.owner
        token = _context.set(_client)
        try:
            if not await _invoke(RootClientActor._hooks.__supervise__, failure):
                # A failed root is visible without killing the notebook kernel.
                print("Unhandled supervision event:", failure.report(), file=sys.stderr)
        finally:
            _context.reset(token)

    async def stop(self, exc=None):
        if self.stopped:
            return
        self.stopped = True
        hook = getattr(self.actor, "__cleanup__", None)
        if _is_user_override(hook):
            await self._hook(hook, exc)

    def dispatch(self, method, rank, message, args, kwargs, broadcast):
        turn = self.queue.reserve(message) if _wasm is not None else self.queue
        return self._run(turn, method, rank, message, args, kwargs, broadcast)

    async def _run(self, turn, method, rank, message, args, kwargs, broadcast):
        async with turn:
            await self.ready
            _context.set(SimpleNamespace(actor_instance=self, message_rank=rank))
            self._event("start", method, message)
            try:
                if self.stopped:
                    raise RuntimeError(f"{self.actor_id} is stopped")
                fn = getattr(type(self.actor), method)._method
                result = await _invoke(fn, self.actor, *args, **kwargs)
                response = deepcopy(result) if not broadcast else None
            except Exception as exc:
                self._event("error", method, message)
                error = ActorError(exc, f"Actor call {self.name}.{method} failed.")
                if not broadcast:
                    raise error from exc
                await self.fail(error)
            else:
                self._event("reply", method, message)
                return response


class PythonActorMesh:
    """Counterpart to the mesh handle used by upstream ActorMesh."""

    def __init__(self, slots):
        self.slots = slots

    def new_with_region(self, region):
        return PythonActorMesh({i: self.slots[i] for i in region.ranks()})

    def actor_addrs(self):
        return [slot.actor_id for slot in self.slots.values()]

    async def initialized(self):
        await asyncio.gather(*(slot.ready for slot in self.slots.values()))

    async def stop(self, instance, reason):
        await self.initialized()
        await asyncio.gather(*(slot.stop() for slot in self.slots.values()))


class ActorEndpoint:
    def __init__(self, inner, method, shape, name, signature, proc_mesh, propagator):
        self.inner = inner
        self.method = method
        self.shape = shape
        self.signature = signature

    def _dispatch(self, args, kwargs, *, choose=False, broadcast=False):
        _check_endpoint_arguments(self.method, self.signature, args, kwargs)
        slots = list(self.inner.slots.values())
        extent = self.shape.extent
        if choose:
            slots = [random.choice(slots)]
            extent = Extent([], [])
        pending = []
        for i, slot in enumerate(slots):
            message = next(_message_ids)
            slot._event("send", self.method.name, message)
            coro = slot.dispatch(
                self.method.name,
                Point(i, extent),
                message,
                *deepcopy((args, kwargs)),
                broadcast,
            )
            pending.append(asyncio.create_task(coro))
        return pending

    def call(self, *args, **kwargs):
        tasks = self._dispatch(args, kwargs)

        async def collect():
            return ValueMesh(self.shape, await asyncio.gather(*tasks))

        return Future._from_handle(collect())

    def call_one(self, *args, **kwargs):
        if len(self.inner.slots) != 1:
            raise ValueError(
                f"call_one requires exactly 1 actor, but mesh has {len(self.inner.slots)}"
            )
        return Future(self._dispatch(args, kwargs)[0])

    def choose(self, *args, **kwargs):
        return Future(self._dispatch(args, kwargs, choose=True)[0])

    def broadcast(self, *args, **kwargs):
        for task in self._dispatch(args, kwargs, broadcast=True):
            _in_flight.add(task)
            task.add_done_callback(_in_flight.discard)

    def stream(self, *args, **kwargs):
        tasks = self._dispatch(args, kwargs)
        arrivals = asyncio.Queue()
        for task in tasks:
            task.add_done_callback(arrivals.put_nowait)

        async def next_reply():
            task = await arrivals.get()
            return task.result()

        return (Future._lazy(next_reply) for _ in tasks)


_in_flight = set()


class ProcMesh(MeshTrait):
    def __init__(self, shape, slots=None):
        self._shape = shape
        # Kernel sessions may spawn new actors on every cell execution. Keep
        # references alive via mesh handles, without pinning abandoned cells.
        self._slots = (
            slots if slots is not None else {i: WeakSet() for i in shape.ranks()}
        )
        self.host_mesh = HostMesh()

    @property
    def _ndslice(self):
        return self._shape.ndslice

    @property
    def _labels(self):
        return self._shape.labels

    def _new_with_shape(self, shape):
        return ProcMesh(shape, self._slots)

    def spawn(self, name, Class, *args, **kwargs):
        if any(rank not in self._slots for rank in self._shape.ranks()):
            raise RuntimeError("Cannot spawn on a stopped process")
        interface = _MeshInterface.of(Class)
        if any(
            isinstance(ep.specifier, MethodSpecifier.ExplicitPort)
            for ep in interface.endpoints
        ):
            raise NotImplementedError(
                "Use Channel.open() for explicit replies in the browser"
            )
        inspect.signature(Class).bind(*args, **kwargs)
        slots = {}
        shape = Shape.dense(self.sizes)
        for i, rank in enumerate(self._shape.ranks()):
            point = Point(i, shape.extent)
            proc = self.slice(**point)
            slot = _Mailbox(name, point, proc, Class, args, kwargs)
            self._slots[rank].add(slot)
            slots[i] = slot
        return ActorMesh(interface, name, PythonActorMesh(slots), shape, self)

    def stop(self):
        async def close():
            for rank in self._shape.ranks():
                for slot in list(self._slots.pop(rank, ())):
                    await slot.ready
                    await slot.stop()

        return Future._from_handle(close())


class HostMesh:
    def spawn_procs(self, per_host=None, *, name=None):
        return ProcMesh(Shape.dense(per_host or {}))


# References pass through the transport by identity. All other payloads copy
# independently at send time, including nested lists and constructor arguments.
def _keep_reference(self, memo):
    return self


ActorMesh.__deepcopy__ = _keep_reference
ProcMesh.__deepcopy__ = _keep_reference
_client = SimpleNamespace(
    actor_instance=SimpleNamespace(
        actor_id="browser://client",
        proc=ProcMesh(Shape.dense({})),
        _as_rust=lambda: None,
    ),
    message_rank=Point(0, Extent([], [])),
)
monarch.set_trace = set_trace
actor.__all__ = (
    "Actor",
    "ActorError",
    "Channel",
    "ClientHooks",
    "Endpoint",
    "Future",
    "HostMesh",
    "MeshFailure",
    "Point",
    "Port",
    "PortReceiver",
    "ProcMesh",
    "ValueMesh",
    "context",
    "current_actor_name",
    "current_rank",
    "current_size",
    "endpoint",
    "set_client_hooks",
    "this_host",
    "this_proc",
)
for _name in actor.__all__:
    setattr(actor, _name, globals()[_name])
