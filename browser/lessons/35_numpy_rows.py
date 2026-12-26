# %% [markdown]
"""
# NumPy on a Monarch mesh

Use ordinary NumPy expressions to control a row-sharded matrix. The browser loads NumPy when a cell imports it. The Python binding in [monarch_numpy.rows](https://github.com/phi9t/monarch_tech_review/blob/main/src/monarch_numpy/rows.py) also runs against native Monarch. NumPy executes the kernels on CPU. The binding handles a small set of array operations and leaves gradients to your code.

Start two processes before importing NumPy. Then try three processes and seven rows. Which rank gets the extra row?
"""

# %% Allocate the process mesh
from monarch.actor import this_host

if "pool" in globals():
    await pool.stop()
width = 2
pool = this_host().spawn_procs({"row": width})
print("Process mesh", pool.sizes)

# %% [markdown]
"""
## Scatter once

Start from a noncontiguous view. Each rank receives a contiguous block of rows. The actor keeps that block until you stop the mesh. The transport copies array values, so changing the source after placement should leave the distributed result alone.
"""
# %% Put real ndarrays on actors
import numpy as np

from monarch_numpy.rows import shard_rows

features = np.arange(42, dtype=np.float32).reshape(7, 6)[:, ::2] / 16
view = features[:, ::-1]
reference = view.copy()
if globals().get("previous_pool") is pool:
    await x.stop()
x = await shard_rows(pool, view)
previous_pool = pool
view.fill(-1)
recovered = await x.gather()
np.testing.assert_array_equal(recovered, reference)
print("NumPy", np.__version__, "·", recovered.dtype, recovered.shape)
print("Rows per rank", [len(block) for block in np.array_split(reference, width)])

# %% [markdown]
"""
## Dispatch a NumPy expression

`@`, `+` and `np.tanh` invoke NumPy's ufunc protocol. The binding checks shapes and data types using a zero-row array, then records the operations. Only `await prediction.gather()` sends the plan to the actors. The weights and bias are small replicated constants. Activations stay local until the gather.
"""
# %% Evaluate an affine layer and activation
weight = np.array([[0.25, -0.5], [-0.75, 0.5], [0.625, 0.125]], dtype=np.float32)
bias = np.array([0.10, -0.25], dtype=np.float32)
prediction = np.tanh(x @ weight + bias)
print("Planned output", prediction.shape, prediction.dtype)
actual = await prediction.gather()
expected = np.tanh(reference @ weight + bias)
np.testing.assert_allclose(actual, expected, atol=1e-6)
assert actual.dtype == expected.dtype == prediction.dtype
assert not np.shares_memory(recovered, reference)
print("Largest absolute error", np.max(np.abs(actual - expected)))
viz({f"Row {i}": float(row[0]) for i, row in enumerate(actual)})

# %% [markdown]
"""
## Reduce without gathering all the rows

For each column, compute the mean squared distance from a target. Averaging per-rank means would overweight the shorter rank. Sum the residual squares on each actor, combine the partial vectors, then divide once by the global row count. The second evaluation reuses the input and recomputes the expression.
"""
# %% Compare an uneven reduction with a dense oracle
target = np.array([0.75, -0.25], dtype=np.float32)
squared = np.square(prediction - target)
loss = (await np.sum(squared, axis=0)) / x.shape[0]
baseline = np.mean(np.square(expected - target), axis=0)
np.testing.assert_allclose(loss, baseline, rtol=2e-6, atol=1e-7)
np.testing.assert_allclose(
    await np.sum(squared), np.sum(np.square(expected - target)), rtol=2e-6
)
print("Column losses", loss)
print("Partial sums match dense NumPy")

# %% [markdown]
"""
## Check the boundary

The binding supports a single row-sharded input, 2-D right matrix products, selected unary functions, elementwise operations with scalars or feature vectors, and sums over rows or all entries. It rejects implicit materialization, mutation through `out=` and unsupported layouts. Actor endpoints can use the wider NumPy API directly. Native Monarch's PyTorch tensor dispatch, JAX tracing, autograd and GPU collectives remain separate.
"""
# %% Reject an invalid layout and release storage
try:
    np.asarray(prediction)
except TypeError as error:
    print(error)
else:
    raise AssertionError("Implicit materialization should fail")
try:
    x @ np.ones((4, 2))
except ValueError:
    print("Invalid contraction rejected")
else:
    raise AssertionError("Invalid feature shape reached a worker")
await pool.stop()
print("Array workers stopped")
