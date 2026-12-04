r"""Select a numerical namespace from a native array.

`array_namespace(x)` provides a common interface for NumPy arrays, PyTorch
tensors, pandas and Polars series, and PyArrow arrays. It selects a backend
lazily and keeps values in their native representation.
For NumPy and PyTorch, it also exposes the Array API operations supplied by
`array-api-compat`.

The common interface includes `full_like`, `zeros_like`, and `ones_like`.
They accept dtype attributes such as `xp.int16` and `xp.bool` and preserve
the input dtype by default. Use `astype(x, dtype)` to cast an existing array.
The pandas, Polars, and PyArrow namespaces expose nullable numeric and
temporal dtypes through `DataType`. The pandas
dtype attributes prefer Arrow and use nullable pandas equivalents when
available as a fallback. Durations and timestamps support milliseconds
(`_ms`), microseconds (`_us`), and nanoseconds (`_ns`). Timestamps ending
in `_utc` use UTC. Other timestamps are timezone-naive. Fixed-point decimal
members use the backend's maximum precision for that type and a scale of zero.

The `where(condition, x, y)` kernel selects values from `x` at true
positions and from `y` at false positions. A null condition produces a
null result at that position, using the result dtype's missing-value
representation. Branches may be native arrays or scalars supported by
the backend. In pandas, a missing condition label after index alignment
also produces a missing result.

`clip(x, min, max)` clamps values to optional scalar or array bounds.
Array bounds broadcast by position. The result preserves the input dtype
and propagates NaNs and, on tabular arrays, nulls.

`concat(arrays, axis=0)` joins arrays along an existing axis. The tabular
backends require compatible input dtypes and support axis zero. pandas
preserves input index labels.
`split(x, indices, axis=0)` partitions an array at the given positions
and supports axis zero for tabular arrays.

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
[equality table][tsdm.backend2.protocols.ArrayEqualityProto].
The `nanmax`, `nanmean`, `nanmin`, and `nanstd` extensions reduce the entire
input, skipping NaNs. `nanstd` uses the number of observations minus
`correction` as the variance denominator. The default correction of zero
gives the population standard deviation. NumPy and PyTorch return
zero-dimensional arrays. The series and Arrow backends return their native
reduction scalars and skip nulls as well.

Example:
    Given a supported numeric array `x`, divide it by its maximum absolute value.

    ```python
    from tsdm.backend2 import array_namespace

    xp = array_namespace(x)
    normalized = x / xp.nanmax(xp.abs(x))
    ```
"""

__all__ = [
    "kernels",
    "pandas",
    "polars",
    "numpy",
    "pyarrow",
    "torch",
]

from . import kernels
from .kernels import *  # ruff: ignore[F403]
lazy from . import numpy, pandas, polars, pyarrow, torch

__all__ += kernels.__all__
