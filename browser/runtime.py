"""Monarch Python actors with a Rust/Wasm core and a portable asyncio fallback.

Generate docs/monarch.py with port.py. Only that assembled file is executable.
Workers mode gives process ranks separate interpreters. Local mode runs all
actors on the controller. Both use Rust for geometry and mailbox ordering.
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
from weakref import WeakSet, WeakValueDictionary, finalize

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
_processes = None
if _wasm is not None:
    from js import monarchProcesses

    if monarchProcesses.enabled:
        _processes = monarchProcesses
_pid = _processes.id if _processes else 0
monarch.worker_id = _pid
monarch.backend = "workers" if _processes else "local"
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

    def __reduce__(self):
        if not hasattr(self, "_key"):
            self._key = _resource_id()
        _resources[self._key] = self
        return _import_port, (_pid, self._key, self._once)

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
        port, receiver = Port(queue, once), PortReceiver(queue)
        if _processes:
            port._key = _resource_id()
            finalize(receiver, _resources.pop, port._key, None)
        return port, receiver


def set_trace(callback):
    global _trace
    _trace = callback


_trace = None
_message_ids = itertools.count(1)
_actor_ids = itertools.count(1)
_resources = {}
_owners = {}


def _resource_id():
    index = next(_actor_ids)
    if index >= (1 << 20):
        raise RuntimeError("Actor ID exhausted. Restart this kernel.")
    return (_pid << 20) | index


def _address(pid, key, name):
    if _processes:
        return _processes.address(pid, key, 0)
    return f"browser://{name}/{key}"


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

    def __init__(self, name, point, proc, Class, args, kwargs, key=None):
        self.name = name
        self.point = point
        self.proc = proc
        self.key = key or _resource_id()
        self.actor_id = _address(_pid, self.key, name)
        self.owner = context().actor_instance
        self.queue = _RustQueue() if _wasm is not None else asyncio.Lock()
        self.stopped = False
        self.actor = None
        self._event("spawn", "", 0)
        self.ready = asyncio.create_task(self._init(Class, *deepcopy((args, kwargs))))

    def __reduce__(self):
        if not self.stopped:
            _resources[self.key] = self
        return _import_actor, (_pid, self.key, self.name, self.point)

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
                    "worker": getattr(self, "pid", _pid),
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
        await self._notify_owner(self, failure)

    @staticmethod
    async def _notify_owner(child, failure):
        while True:
            if hasattr(child, "creator"):
                await _request(child.creator, child.key, "failure", failure)
                return
            else:
                owner = child.owner
            if owner is _client.actor_instance:
                break
            hook = getattr(owner.actor, "__supervise__", None)
            if _is_user_override(hook) and await owner._hook(hook, failure):
                return
            await owner.stop(failure.error)
            child = owner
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
        _resources.pop(self.key, None)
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
            _background(task)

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


def _background(task):
    def completed(done):
        _in_flight.discard(done)
        if not done.cancelled() and (error := done.exception()) is not None:
            print("Undelivered actor message:", error, file=sys.stderr)

    _in_flight.add(task)
    task.add_done_callback(completed)


class ProcMesh(MeshTrait):
    def __init__(self, shape, slots=None, workers=None):
        self._shape = shape
        self._workers = workers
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
        return ProcMesh(shape, self._slots, self._workers)

    def __reduce__(self):
        routes = self._workers or {i: _pid for i in self._slots}
        return _import_procs, (self._shape, routes)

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
            target = self._workers[rank] if self._workers else _pid
            if target == _pid:
                slot = _Mailbox(name, point, proc, Class, args, kwargs)
            else:
                slot = _RemoteMailbox(target, _resource_id(), name, point)
                _owners[slot.key] = (target, context().actor_instance)
                slot.ready = asyncio.create_task(
                    _request(
                        target,
                        slot.key,
                        "spawn",
                        name,
                        point,
                        Class,
                        *deepcopy((args, kwargs)),
                    )
                )
            self._slots[rank].add(slot)
            slots[i] = slot
        return ActorMesh(interface, name, PythonActorMesh(slots), shape, self)

    def stop(self):
        async def close():
            async def close_rank(rank):
                slots = self._slots.pop(rank, ())
                target = self._workers[rank] if self._workers else _pid
                if target == _pid:
                    for slot in list(slots):
                        await slot.ready
                        await slot.stop()
                elif _pid:
                    raise RuntimeError("Stop process workers on the controller")
                elif _wasm.health_status(target) in (1, 2):
                    try:
                        await asyncio.wait_for(
                            _request(target, 0, "shutdown"), timeout=60
                        )
                    except TimeoutError:
                        _processes.terminate(target, 6, "shutdown timed out")
                        raise
                    except BaseException:
                        _processes.terminate(target, 5, "shutdown failed")
                        raise
                    else:
                        _processes.terminate(target, 4, "stopped")

            await asyncio.gather(*(close_rank(i) for i in self._shape.ranks()))

        return Future._from_handle(close())


class HostMesh:
    def spawn_procs(self, per_host=None, *, name=None):
        shape = Shape.dense(per_host or {})
        if not _processes:
            return ProcMesh(shape)
        workers = {}
        try:
            for rank in shape.ranks():
                workers[rank] = _processes.launch()
        except Exception:
            for pid in workers.values():
                _processes.terminate(pid, 4, "rolled back")
            raise
        return ProcMesh(shape, workers=workers)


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


# Cloudpickle imports adapter types and helpers by module name. Only user-defined
# classes, functions and values travel by value, never browser event loops.
class WorkerLost(RuntimeError):
    pass


_dependencies = contextvars.ContextVar("spawn_dependencies", default=None)


def _pack(value):
    # A forwarded handle may beat its spawn on a different MessageChannel.
    # Snapshot first and await only the referenced spawns before transmission.
    ready = set()
    token = _dependencies.set(ready)
    try:
        data = cloudpickle.dumps(value)
    finally:
        _dependencies.reset(token)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Hyperactor payload exceeds 8 MiB")
    return data, ready


async def _prepared(data, ready):
    if ready:
        await asyncio.gather(*(asyncio.shield(task) for task in ready))
    return to_js(data)


async def _request(pid, key, op, *args):
    return await _transmit(pid, key, _pack((op, args)))


_send_locks = WeakValueDictionary()


async def _transmit(pid, key, packed):
    # Waiting for a forwarded spawn must not let a later send overtake it.
    # Drop the send lock before waiting for the reply, including reentrant RPC.
    lock = _send_locks.setdefault((pid, key), asyncio.Lock())
    try:
        async with lock:
            payload = await _prepared(*packed)
            pending = _processes.request(pid, key, payload)
        response = await pending
    except JsException as exc:
        if _processes.is_dead(pid):
            raise WorkerLost(str(exc)) from None
        raise RuntimeError(str(exc)) from None
    ok, value = cloudpickle.loads(response.to_py())
    if not ok:
        raise value
    return value


class _RemoteMailbox:
    _event = _Mailbox._event

    def __init__(self, pid, key, name, point):
        self.pid, self.key, self.name, self.point = pid, key, name, point
        self.actor_id = _address(pid, key, name)
        self.ready = asyncio.get_running_loop().create_future()
        self.ready.set_result(None)

    def __reduce__(self):
        ready = _dependencies.get()
        if ready is not None:
            ready.add(self.ready)
        return _import_actor, (self.pid, self.key, self.name, self.point)

    async def stop(self):
        await self.ready
        await _request(self.pid, self.key, "stop")
        _owners.pop(self.key, None)

    async def dispatch(self, method, rank, message, args, kwargs, broadcast):
        await self.ready
        return await _request(
            self.pid, self.key, "call", method, rank, args, kwargs, broadcast
        )


def _import_actor(pid, key, name, point):
    if pid == _pid:
        if key not in _resources:
            raise RuntimeError(f"Actor {key} is stopped")
        return _resources[key]
    return _RemoteMailbox(pid, key, name, point)


def _actor_mesh_reduce(mesh):
    return _unpickle_actor_mesh, (
        mesh.actor_class,
        mesh._mesh_name,
        mesh._inner,
        mesh._shape,
        mesh._proc_mesh,
    )


def _import_procs(shape, routes):
    return ProcMesh(shape, workers=routes)


class _RemotePort(Port):
    def __init__(self, pid, key, once):
        self._pid, self._key, self._once, self._sent = pid, key, once, False

    def __reduce__(self):
        return _import_port, (self._pid, self._key, self._once)

    def send(self, obj):
        if self._once and self._sent:
            raise RuntimeError("This one-shot port already sent its message")
        packed = _pack(("send", (obj,)))
        _background(asyncio.create_task(_transmit(self._pid, self._key, packed)))
        self._sent = True


def _import_port(pid, key, once):
    if pid == _pid:
        return _resources[key]
    return _RemotePort(pid, key, once)


async def _serve(sender, key, op, args):
    if op == "spawn":
        name, point, cls, ctor, kwargs = args
        if key in _resources:
            raise RuntimeError("Duplicate actor address")
        proc = _client.actor_instance.proc
        box = _Mailbox(name, point, proc, cls, ctor, kwargs, key)
        box.creator = sender
        proc._slots[0].add(box)
        _resources[key] = box
        await box.ready
    elif op == "shutdown":
        await _client.actor_instance.proc.stop()
        if _in_flight:
            await asyncio.gather(*list(_in_flight), return_exceptions=True)
    elif op == "failure":
        _, owner = _owners.pop(key)
        await _Mailbox._notify_owner(SimpleNamespace(owner=owner), *args)
    elif op == "send":
        port = _resources[key]
        port.send(*args)
        if port._once:
            del _resources[key]
    elif op == "stop":
        if key in _resources:
            await _resources[key].stop()
    elif op == "call":
        if key not in _resources:
            raise RuntimeError(f"Actor {key} is stopped")
        method, rank, pos, kw, broadcast = args
        # Sender-local counters overlap. Reserve a fresh ticket on the receiver.
        return await _resources[key].dispatch(
            method, rank, next(_message_ids), pos, kw, broadcast
        )
    else:
        raise ValueError(f"Unknown worker operation {op!r}")


async def _receive(sender, key, payload):
    token = _context.set(_client)
    try:
        op, args = cloudpickle.loads(payload.to_py())
        result = await _serve(sender, key, op, args)
        return await _prepared(*_pack((True, result)))
    except BaseException as exc:  # noqa: BLE001 - return failures over the channel
        try:
            response = cloudpickle.dumps((False, exc))
        except Exception:  # noqa: BLE001 - the original error may be unpicklable
            response = cloudpickle.dumps((False, RuntimeError(str(exc))))
    finally:
        _context.reset(token)
    return to_js(response)


def _drop_process(pid):
    for key, (target, _) in list(_owners.items()):
        if target == pid:
            del _owners[key]


def _terminate_process(mesh):
    if _pid or not mesh._workers:
        raise RuntimeError("Terminate a worker process from the controller")
    for rank in mesh._shape.ranks():
        _processes.terminate(mesh._workers[rank])


if _processes:
    import json

    import cloudpickle
    from pyodide.ffi import JsException, to_js

    ActorMesh.__reduce__ = _actor_mesh_reduce
    for _key, _value in list(globals().items()):
        if getattr(_value, "__module__", None) == __name__:
            setattr(actor, _key, _value)
    monarch._drop_process = _drop_process
    monarch._receive = _receive
    monarch.WorkerLost = WorkerLost
    monarch.terminate_process = _terminate_process
