r"""Select a numerical namespace from native arrays.

[`array_namespace(x)`][tsdm.backend2.kernels.array_namespace] accepts a single
array or a nested Python container whose arrays all use the same backend. It
ignores auxiliary data, selects a backend lazily, and keeps values in their
native representation.
For NumPy and PyTorch, it also exposes the Array API operations supplied by
`array-api-compat`.

The common interface includes `full_like`, `zeros_like`, and `ones_like`.
They accept native dtypes such as `xp.data_types.int16` and preserve the input
dtype by default. Use `astype(x, dtype)` to cast an existing array.
Every backend groups numeric and boolean dtypes under `xp.data_types`. NumPy,
pandas, Polars, and PyArrow also expose durations and timezone-naive timestamps
in milliseconds (`_ms`), microseconds (`_us`), and nanoseconds (`_ns`). pandas,
Polars, and PyArrow expose UTC timestamps with the suffix `_utc`. Series with
Arrow-backed values select `pandas.arrow`. Plain and nullable NumPy-backed
series select `pandas.numpy`. Index labels can use either storage family.
Fixed-point decimal members use the backend's maximum precision for that type
and a scale of zero.

The `where(condition, x, y)` kernel selects values from `x` at true
positions and from `y` at false positions. A null condition produces a
null result at that position, using the result dtype's missing-value
representation. Branches may be native arrays or scalars supported by
the backend. In pandas, the condition supplies the output index. Series
branches are looked up by label, and a missing label in the selected branch
produces a missing result.

`clip(x, min, max)` clamps values to optional scalar or array bounds.
Array bounds broadcast by position. The result preserves the input dtype
and preserves nulls in the input array. Null bounds leave that side
unbounded, and NaNs propagate at positions with a non-null input.

`between(x, min, max)` and `outside(x, min, max)` return boolean masks
for an interval with inclusive bounds. Use `above` and `below` for strict
bounds. Both masks exclude missing values in `x`.

`concat(arrays, axis=0)` joins arrays along an existing axis. The tabular
backends require compatible input dtypes and support axis zero. pandas
preserves input index labels.
`split(x, indices, axis=0)` partitions an array at the given positions and
returns a tuple of pieces. Tabular arrays support axis zero.

The `DataTypes` predicates `supports_null(dtype)` and `supports_nan(dtype)`
report which missing values a registered dtype can represent. Both accept
registered names and are also available directly on each backend namespace.
`supports_nan` includes temporal NaT where `isnan` recognizes it.

`isnan(x)` detects NaNs and native NaTs and propagates stored nulls.

The `is_null` kernel identifies
stored nulls and returns all false for ordinary NumPy arrays and PyTorch
tensors. For pandas, null detection follows the dtype's representation.
For example, NumPy-backed float series store missing values as NaNs.

`drop_null(x)` and `drop_nan(x)` filter one-dimensional arrays.
`drop_null` removes stored nulls. `drop_nan` removes floating-point and
complex NaNs and temporal NaTs on backends that represent them separately.

`remove_outliers` filters values outside scalar bounds from one-dimensional
arrays. With `drop=False`, it replaces those values with missing values.

`array_equal` compares whole arrays and returns a Python bool. Matching nulls
compare equal. Set `equal_nan=True` to also match NaNs and temporal NaTs.
NumPy uses its native `array_equal` dtype rules. Series and Arrow arrays
apply their native metadata rules. See the
[equality table][tsdm.backend2.abstract.ArrayAPI_Checked.array_equal].
The `nanmax`, `nanmean`, `nanmin`, and `nanstd` extensions skip NaNs and
accept the keyword arguments `axis` and `keepdims`. NumPy and PyTorch reduce
all axes by default. An empty axis tuple reduces over each element independently,
and `keepdims=True` retains each reduced axis with length one. The pandas,
Polars, and PyArrow backends also skip nulls and reduce the whole input to a
native scalar for any of the supported axes `None`, `()`, `0`, and `(0,)`.
They raise `ValueError` for other axes or `keepdims=True`. The `nanstd` variance
denominator is the number of observations minus `correction`, which defaults
to zero.

Example:
    Given a supported numeric array `x`, divide it by its maximum absolute value.

    ```python
    from tsdm.backend2 import array_namespace

    xp = array_namespace(x)
    normalized = x / xp.nanmax(xp.abs(x))
    ```
"""

__all__ = [
    "abstract",
    "dispatch",
    "numpy",
    "pandas",
    "polars",
    "pyarrow",
    "torch",
]

from . import abstract, common, dispatch
from .common import *  # ruff: ignore[F403]
from .dispatch import *  # ruff: ignore[F403]
lazy from . import numpy, pandas, polars, pyarrow, torch

__all__ += dispatch.__all__
__all__ += common.__all__
