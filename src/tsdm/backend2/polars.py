r"""Common numerical operations on Polars series.

The `data_types` namespace groups native Polars dtypes, such as
`data_types.float32` and `data_types.timestamp_ms_utc`.
"""

__all__ = [
    # types
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    # namespaces
    "data_types",
    # kernels
    "abs",
    "array_equal",
    "astype",
    "clip",
    "concat",
    "drop_nan",
    "drop_null",
    "full_like",
    "is_nan",
    "is_null",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "ones_like",
    "remove_outliers",
    "split",
    "where",
    "zeros_like",
]

from builtins import bool as boolean
from collections.abc import Sequence
from itertools import chain, pairwise
from math import sqrt
from operator import gt, lt
from typing import Any, Never

import polars as pl
from polars import Series

from . import _polars_dtypes as data_types
from ._polars_dtypes import *  # ruff: ignore[F403]
from .protocols import Axis, SeriesNamespace
from .universal import (
    _validate_outlier_bounds,
    _validate_tabular_reduction,
)

__all__ += data_types.__all__

type Scalar = Any
type DType = pl.DataType | type[pl.DataType]
type Device = Never
type Namespace = SeriesNamespace[Series, Scalar | None, DType, Device, Scalar]

abs = Series.abs  # ruff: ignore[A001]
is_null = Series.is_null
is_nan = Series.is_nan
drop_null = Series.drop_nulls
drop_nan = Series.drop_nans


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))


def __dir__() -> list[str]:
    return __all__


def astype(
    x: Series,
    dtype: DType,
    /,
    *,
    copy: boolean = True,
    device: Device | None = None,
) -> Series:
    r"""Cast a series while preserving its name."""
    if not copy or device is not None:
        raise NotImplementedError("Polars astype requires copy=True and device=None.")

    return x.cast(dtype)


def concat(arrays: Sequence[Series], /, *, axis: int | None = 0) -> Series:
    r"""Concatenate series in order, retaining the first series' name."""
    if axis != 0:
        raise ValueError(f"Polars concat requires axis=0, got {axis!r}.")
    return pl.concat(arrays)


def split(
    x: Series, indices: Series | list[int], /, *, axis: int | None = 0
) -> list[Series]:
    r"""Split a series by position, retaining its name."""
    if axis != 0:
        raise ValueError(f"Polars split requires axis=0, got {axis!r}.")
    points = chain((0,), indices, (len(x),))
    return [x[start:stop] for start, stop in pairwise(points)]


def nanmax(
    x: Series, /, *, axis: Axis = None, keepdims: boolean = False
) -> Scalar | None:
    r"""Return the Polars maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.max()


def nanmin(
    x: Series, /, *, axis: Axis = None, keepdims: boolean = False
) -> Scalar | None:
    r"""Return the Polars minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.min()


def nanmean(
    x: Series, /, *, axis: Axis = None, keepdims: boolean = False
) -> Scalar | None:
    r"""Return the Polars mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.drop_nans().mean()


def nanstd(
    x: Series,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: boolean = False,
) -> Scalar | None:
    r"""Return the Polars standard deviation, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = x.drop_nans()
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return x.std(ddof=int(correction))

    estimate = x.std(ddof=0)
    count = len(x) - x.null_count()
    dof = count - correction
    return None if estimate is None else estimate * sqrt(count / dof)


def full_like(
    x: Series,
    fill_value: Scalar | None,
    /,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
) -> Series:
    r"""Fill a series with a scalar, retaining its length, name, and default dtype."""
    if device is not None:
        raise NotImplementedError("Polars full_like requires device=None.")

    dtype = x.dtype if dtype is None else dtype
    value = pl.lit(fill_value, dtype=dtype)
    return pl.repeat(value, len(x), dtype=dtype, eager=True).rename(x.name)


def zeros_like(
    x: Series, /, *, dtype: DType | None = None, device: Device | None = None
) -> Series:
    r"""Create a series of zeros with the original length and name."""
    return full_like(x, 0, dtype=dtype, device=device)


def ones_like(
    x: Series, /, *, dtype: DType | None = None, device: Device | None = None
) -> Series:
    r"""Create a series of ones with the original length and name."""
    return full_like(x, 1, dtype=dtype, device=device)


def clip(
    x: Series,
    /,
    min: Series | Scalar | None = None,  # ruff: ignore[A002]
    max: Series | Scalar | None = None,  # ruff: ignore[A002]
) -> Series:
    r"""Clamp a series to broadcastable bounds while preserving its name."""
    if min is None and max is None:
        return x

    values = pl.lit(x)
    for bound, compare in ((min, lt), (max, gt)):
        if bound is None:
            continue
        limit = pl.lit(bound, dtype=x.dtype)
        update = compare(values, limit)
        if x.dtype.is_float():
            # Polars orders NaN above finite values, so an upper bound can
            # replace an input NaN. Ignore that comparison for NaN inputs
            # and select NaN bounds explicitly. Nulls take precedence below.
            update = (~values.is_nan() & update) | limit.is_nan()
        values = (
            pl.when(values.is_null() | limit.is_null())
            .then(None)
            .when(update)
            .then(limit)
            .otherwise(values)
        )
    return pl.select(values.alias(x.name)).to_series()


def where(
    cond: Series,
    x: Series | Scalar | None,
    y: Series | Scalar | None,
    /,
) -> Series:
    r"""Select `x` for true, `y` for false, and null for a null condition.

    Take the result name from the first series among `x`, `y`, and `condition`.
    """
    name = next(s.name for s in (x, y, cond) if isinstance(s, Series))

    predicate = pl.lit(cond)
    result = pl.when(predicate).then(pl.lit(x)).when(~predicate).then(pl.lit(y))
    return pl.select(result.alias(name)).to_series()


def remove_outliers(
    x: Series,
    /,
    *,
    drop: boolean = True,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: boolean | None,
    upper_inclusive: boolean | None,
) -> Series:
    r"""Filter or replace outliers while retaining the series name."""
    if not isinstance(x, Series):
        raise TypeError(f"Expected a Polars Series, got {type(x)}.")
    if lower_bound is None and upper_bound is None:
        return x
    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    outliers = zeros_like(x, dtype=pl.Boolean)
    for bound, compare in (
        (lower_bound, Series.lt if lower_inclusive else Series.le),
        (upper_bound, Series.gt if upper_inclusive else Series.ge),
    ):
        if bound is not None:
            outliers = outliers | compare(x, bound)
    if x.dtype.is_float():
        # Polars orders NaN above finite bounds.
        outliers = outliers & ~x.is_nan()
    outliers = outliers.fill_null(value=False)
    return x.filter(~outliers) if drop else x.set(outliers, None)


def array_equal(x: Series, y: Series, /, *, equal_nan: boolean = False) -> boolean:
    r"""Compare series values, matching nulls and optionally NaNs.

    Compare NaN positions separately, then compare the remaining values with
    native null-aware equality.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if not (x.dtype.is_float() or y.dtype.is_float()):
        return x.equals(y, null_equal=True)

    x_mask, y_mask = (
        s.is_not_nan().fill_null(value=True)
        if s.dtype.is_float()
        else ones_like(s, dtype=pl.Boolean)
        for s in (x, y)
    )
    return (
        x_mask.equals(y_mask)
        and (equal_nan or x_mask.all())
        and x.filter(x_mask).equals(y.filter(y_mask), null_equal=True)
    )
