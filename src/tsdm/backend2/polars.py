r"""Common numerical operations on Polars series."""
# ruff: file-ignore[F822]

__all__ = [
    "DataType",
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

from collections.abc import Callable, Sequence
from enum import Enum
from itertools import chain, pairwise
from math import sqrt
from operator import gt, lt
from typing import Any, Literal, overload

import polars as pl
from polars import Series

from .protocols import Axis
from .universal import (
    _validate_outlier_bounds,
    _validate_tabular_reduction,
)

__all__ += [
    "abs",
    # data types
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float32", "float64",
    "duration_ms", "duration_us", "duration_ns",
    "timestamp_ms", "timestamp_us", "timestamp_ns",
    "timestamp_ms_utc", "timestamp_us_utc", "timestamp_ns_utc"
]  # fmt: skip


type PolarsDtype = pl.DataType | type[pl.DataType]

is_null = Series.is_null
is_nan = Series.is_nan
drop_null = Series.drop_nulls
drop_nan = Series.drop_nans


def __dir__() -> list[str]:
    return __all__


@overload
def __getattr__(name: Literal["abs"], /) -> Callable[[Series], Series]: ...
@overload
def __getattr__(name: str, /) -> PolarsDtype: ...
def __getattr__(name: str, /) -> object:
    if name == "abs":
        return Series.abs
    try:
        return DataType[name].value
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


class DataType(Enum):
    r"""Nullable numeric and temporal dtypes available in Polars series."""

    bool = pl.Boolean
    int8 = pl.Int8
    int16 = pl.Int16
    int32 = pl.Int32
    int64 = pl.Int64
    int128 = pl.Int128
    uint8 = pl.UInt8
    uint16 = pl.UInt16
    uint32 = pl.UInt32
    uint64 = pl.UInt64
    uint128 = pl.UInt128
    float16 = pl.Float16
    float32 = pl.Float32
    float64 = pl.Float64
    decimal = pl.Decimal()
    duration_ms = pl.Duration("ms")
    duration_us = pl.Duration("us")
    duration_ns = pl.Duration("ns")
    timestamp_ms = pl.Datetime("ms")
    timestamp_us = pl.Datetime("us")
    timestamp_ns = pl.Datetime("ns")
    timestamp_ms_utc = pl.Datetime("ms", time_zone="UTC")
    timestamp_us_utc = pl.Datetime("us", time_zone="UTC")
    timestamp_ns_utc = pl.Datetime("ns", time_zone="UTC")


def astype(
    x: Series, dtype: PolarsDtype, /, *, copy: bool = True, device: str | None = None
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


def nanmax(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Any | None:
    r"""Return the Polars maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.max()


def nanmin(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Any | None:
    r"""Return the Polars minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.min()


def nanmean(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Any | None:
    r"""Return the Polars mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.drop_nans().mean()


def nanstd(
    x: Series,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: bool = False,
) -> Any | None:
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
    x: Series, fill_value: object, /, *, dtype: PolarsDtype | None = None
) -> Series:
    r"""Fill a series with a scalar, retaining its length, name, and default dtype."""
    dtype = x.dtype if dtype is None else dtype
    value = pl.lit(fill_value, dtype=dtype)
    return pl.repeat(value, len(x), dtype=dtype, eager=True).rename(x.name)


def zeros_like(x: Series, /, *, dtype: PolarsDtype | None = None) -> Series:
    r"""Create a series of zeros with the original length and name."""
    return full_like(x, 0, dtype=dtype)


def ones_like(x: Series, /, *, dtype: PolarsDtype | None = None) -> Series:
    r"""Create a series of ones with the original length and name."""
    return full_like(x, 1, dtype=dtype)


def clip(
    x: Series,
    /,
    min: Series | float | None = None,  # noqa: A002
    max: Series | float | None = None,  # noqa: A002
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


def where(condition: Series, x: object, y: object, /) -> Series:
    r"""Select `x` for true, `y` for false, and null for a null condition.

    Take the result name from the first series among `x`, `y`, and `condition`.
    """
    name = next(s.name for s in (x, y, condition) if isinstance(s, Series))

    predicate = pl.lit(condition)
    result = pl.when(predicate).then(pl.lit(x)).when(~predicate).then(pl.lit(y))
    return pl.select(result.alias(name)).to_series()


def remove_outliers(
    x: Series,
    /,
    *,
    drop: bool = True,
    lower_bound: Any | None,
    upper_bound: Any | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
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


def array_equal(x: Series, y: Series, /, *, equal_nan: bool = False) -> bool:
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
