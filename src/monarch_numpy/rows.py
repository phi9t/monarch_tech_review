"""A small NumPy binding for 2-D matrices placed across Monarch actor ranks.

One contiguous row block lives on each rank. Arithmetic builds a sequence
of pure operations. Only gather() or sum() sends it to the actors. Each
evaluation starts with the resident input, so no intermediate handles leak.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np
from monarch.actor import Actor, ProcMesh, endpoint
from numpy.lib.mixins import NDArrayOperatorsMixin
from numpy.typing import NDArray

_BINARY = (np.add, np.subtract, np.multiply, np.true_divide, np.maximum, np.minimum)
_UNARY = (np.negative, np.absolute, np.exp, np.tanh, np.square, np.sqrt)


def _numeric(array: NDArray) -> None:
    if array.dtype.kind not in "iufc":
        raise TypeError("Only numeric arrays can be sharded")


@dataclass(frozen=True)
class _Step:
    name: str
    operand: NDArray | int | float | complex | None
    reverse: bool

    def apply(self, block: NDArray) -> NDArray:
        function = getattr(np, self.name)
        if self.operand is None:
            return function(block)
        return (
            function(self.operand, block)
            if self.reverse
            else function(block, self.operand)
        )


class _Rows(Actor):
    @endpoint
    def put(self, block: NDArray) -> None:
        self.block = block

    @endpoint
    def evaluate(
        self, steps: tuple[_Step, ...], reduce: bool, axis: int | None
    ) -> NDArray:
        value = self.block
        for step in steps:
            value = step.apply(value)
        if reduce:
            return np.asarray(np.sum(value, axis=axis))
        return value


@dataclass(frozen=True, eq=False)
class RowMatrix(NDArrayOperatorsMixin):
    """A plan referencing one actor mesh. The caller owns the process mesh."""

    _actors: Any
    shape: tuple[int, int]
    dtype: np.dtype
    _steps: tuple[_Step, ...] = ()

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Remote values require await matrix.gather()")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if (
            method != "__call__"
            or kwargs
            or sum(isinstance(x, RowMatrix) for x in inputs) != 1
        ):
            return NotImplemented
        reverse = inputs[0] is not self
        operand = None
        if ufunc in _BINARY or ufunc is np.matmul:
            constant = inputs[0 if reverse else 1]
            operand = np.array(constant, copy=True)
            _numeric(operand)
            if ufunc is np.matmul:
                if reverse or operand.ndim != 2:
                    raise ValueError("Use a 2-D right operand for row-sharded matmul")
            elif operand.ndim > 1:
                raise ValueError(
                    "Elementwise constants must be scalars or feature vectors"
                )
            elif type(constant) in (int, float, complex):
                operand = constant  # preserve NumPy's Python scalar promotion
        elif ufunc not in _UNARY:
            return NotImplemented
        step = _Step(ufunc.__name__, operand, reverse)
        # A zero-row matrix checks feature shapes and promotion without fetching rows.
        sample = step.apply(np.empty((0, self.shape[1]), dtype=self.dtype))
        return RowMatrix(
            self._actors,
            (self.shape[0], sample.shape[1]),
            sample.dtype,
            self._steps + (step,),
        )

    async def gather(self) -> NDArray:
        """Materialize in rank order, independent of reply order."""
        parts = await self._actors.evaluate.call(self._steps, False, None)
        return np.concatenate(list(parts.values()), axis=0)

    async def sum(self, axis=None, *, out=None):
        """Reduce rows on actors, then combine one partial per rank."""
        if axis not in (0, None) or out is not None:
            raise ValueError("Only axis=0 or axis=None and no out are supported")
        parts = await self._actors.evaluate.call(self._steps, True, axis)
        return np.sum(np.stack(list(parts.values())), axis=0)

    async def stop(self) -> None:
        """Release the input and invalidate every expression sharing it."""
        await self._actors.stop()


async def shard_rows(
    mesh: ProcMesh, array: NDArray, *, name: str = "rows"
) -> RowMatrix:
    """Send only the destination's rows to each rank of a one-dimensional mesh."""
    data = np.asarray(array)
    if data.ndim != 2 or len(mesh.sizes) != 1:
        raise ValueError("Expected a 2-D array and a one-dimensional process mesh")
    _numeric(data)
    ((dimension, count),) = mesh.sizes.items()
    blocks = np.array_split(data, count, axis=0)
    actors = mesh.spawn(name, _Rows)
    try:
        await asyncio.gather(
            *(
                actors.slice(**{dimension: i}).put.call_one(np.ascontiguousarray(part))
                for i, part in enumerate(blocks)
            )
        )
    except BaseException:
        await actors.stop()
        raise
    return RowMatrix(actors, data.shape, data.dtype)
