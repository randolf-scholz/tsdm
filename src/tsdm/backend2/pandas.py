r"""Common numerical operations on pandas series."""
# ruff: file-ignore[F822]

__all__ = [
    "DataType",
    "NumpyDataType",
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
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from pandas import Series
from pandas.api.types import is_object_dtype, pandas_dtype
from pandas.api.typing import NAType
from pandas.api.typing.aliases import Dtype, DtypeObj, Scalar as PandasScalarType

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

type PandasScalar = PandasScalarType | NAType


def __dir__() -> list[str]:
    return __all__


@overload
def __getattr__(name: Literal["abs"], /) -> Callable[[Series], Series]: ...
@overload
def __getattr__(name: str, /) -> DtypeObj: ...
def __getattr__(name: str, /) -> object:
    if name == "abs":
        return Series.abs
    try:
        return DataType[name].value
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


class DataType(Enum):
    r"""Nullable numeric and temporal dtypes, via Arrow backend."""

    bool = pandas_dtype("bool[pyarrow]")
    int8 = pandas_dtype("int8[pyarrow]")
    int16 = pandas_dtype("int16[pyarrow]")
    int32 = pandas_dtype("int32[pyarrow]")
    int64 = pandas_dtype("int64[pyarrow]")
    uint8 = pandas_dtype("uint8[pyarrow]")
    uint16 = pandas_dtype("uint16[pyarrow]")
    uint32 = pandas_dtype("uint32[pyarrow]")
    uint64 = pandas_dtype("uint64[pyarrow]")
    float32 = pandas_dtype("float32[pyarrow]")
    float64 = pandas_dtype("float64[pyarrow]")

    duration_ms = pandas_dtype("duration[ms][pyarrow]")
    duration_us = pandas_dtype("duration[us][pyarrow]")
    duration_ns = pandas_dtype("duration[ns][pyarrow]")
    timestamp_ms = pandas_dtype("timestamp[ms][pyarrow]")
    timestamp_us = pandas_dtype("timestamp[us][pyarrow]")
    timestamp_ns = pandas_dtype("timestamp[ns][pyarrow]")
    timestamp_ms_utc = pandas_dtype("timestamp[ms, tz=UTC][pyarrow]")
    timestamp_us_utc = pandas_dtype("timestamp[us, tz=UTC][pyarrow]")
    timestamp_ns_utc = pandas_dtype("timestamp[ns, tz=UTC][pyarrow]")


class NumpyDataType(Enum):
    r"""Nullable numeric and temporal dtypes, via numpy backend."""

    bool = pandas_dtype("boolean")
    int8 = pandas_dtype("Int8")
    int16 = pandas_dtype("Int16")
    int32 = pandas_dtype("Int32")
    int64 = pandas_dtype("Int64")
    uint8 = pandas_dtype("UInt8")
    uint16 = pandas_dtype("UInt16")
    uint32 = pandas_dtype("UInt32")
    uint64 = pandas_dtype("UInt64")
    float32 = pandas_dtype("Float32")
    float64 = pandas_dtype("Float64")

    duration_ms = pandas_dtype("timedelta64[ms]")
    duration_us = pandas_dtype("timedelta64[us]")
    duration_ns = pandas_dtype("timedelta64[ns]")
    timestamp_ms = pandas_dtype("datetime64[ms]")
    timestamp_us = pandas_dtype("datetime64[us]")
    timestamp_ns = pandas_dtype("datetime64[ns]")
    timestamp_ms_utc = pandas_dtype("datetime64[ms, UTC]")
    timestamp_us_utc = pandas_dtype("datetime64[us, UTC]")
    timestamp_ns_utc = pandas_dtype("datetime64[ns, UTC]")


@pd.option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def astype(
    x: Series, dtype: Dtype, /, *, copy: bool = True, device: str | None = None
) -> Series:
    r"""Cast a series while preserving its index and name."""
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    return x.astype(dtype)


@pd.option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def concat(arrays: Sequence[Series], /, *, axis: int | None = 0) -> Series:
    r"""Concatenate series in order, preserving their index labels."""
    if axis != 0:
        raise ValueError(f"pandas concat requires axis=0, got {axis!r}.")
    return pd.concat(arrays)


def split(
    x: Series, indices: Series | list[int], /, *, axis: int | None = 0
) -> list[Series]:
    r"""Split a series by position, preserving its index labels."""
    if axis != 0:
        raise ValueError(f"pandas split requires axis=0, got {axis!r}.")
    points = chain((0,), indices, (len(x),))
    return [x.iloc[start:stop] for start, stop in pairwise(points)]


@pd.option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def full_like(
    x: Series, fill_value: PandasScalar | None, /, *, dtype: Dtype | None = None
) -> Series:
    r"""Fill a series with a scalar, preserving its index, name, and default dtype.

    An explicit `dtype` overrides the input dtype. Reject incompatible fill values.
    """
    dtype = x.dtype if dtype is None else pandas_dtype(dtype)
    # construct one-element series.
    s = Series([fill_value], dtype=dtype)

    # Interpret integers as counts of the target temporal unit.
    is_exception = (
        dtype.kind in {"m", "M"}
        and pd.api.types.is_integer(fill_value)
        and fill_value == s.astype("int64").item()
    )

    # pandas still does funny business like unsafe casting, so we validate ourselves.
    # XREF: https://github.com/pandas-dev/pandas/issues/45588
    if (
        s.dtype != dtype
        or pd.isna(fill_value) != pd.isna(s.item())
        or (not pd.isna(fill_value) and not is_exception and fill_value != s.item())
    ):
        raise ValueError(f"Cannot represent {fill_value!r} as {dtype}")

    return Series(s.array.repeat(len(x)), index=x.index, name=x.name, copy=False)


def zeros_like(x: Series, /, *, dtype: Dtype | None = None) -> Series:
    r"""Create a series of zeros with the original index and name."""
    return full_like(x, 0, dtype=dtype)


def ones_like(x: Series, /, *, dtype: Dtype | None = None) -> Series:
    r"""Create a series of ones with the original index and name."""
    return full_like(x, 1, dtype=dtype)


@pd.option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def clip(
    x: Series,
    /,
    min: Series | PandasScalar | None = None,  # noqa: A002
    max: Series | PandasScalar | None = None,  # noqa: A002
) -> Series:
    r"""Clamp a series to broadcastable bounds by position.

    Preserve the input name and use the index of the first series with the
    broadcast length, considering `x` first, then `min`, then `max`.
    """
    if min is None and max is None:
        return x

    arrays = [a for a in (x, min, max) if isinstance(a, Series)]
    (size,) = np.broadcast_shapes(*(a.shape for a in arrays))
    index = next(a.index for a in arrays if len(a) == size)

    values = x
    if len(x) != size:
        values = Series(x.array.repeat(size), index=index, name=x.name, copy=False)

    for bound, compare in ((min, Series.lt), (max, Series.gt)):
        if bound is None:
            continue
        if isinstance(bound, Series):
            data = bound.array if len(bound) == size else bound.array.repeat(size)
            limit = Series(data, index=index, copy=False)
        else:
            limit = Series(bound, index=index, dtype=x.dtype)

        update = compare(values, limit)
        # Select null and NaN bounds, while preserving nulls already in values.
        update = update.fillna(value=True) | (limit != limit).fillna(value=False)
        values = values.mask(update & ~values.isna(), limit)
    return values


def where(
    condition: Series,
    x: Series | PandasScalar | None,
    y: Series | PandasScalar | None,
    /,
) -> Series:
    r"""Select `x` for true, `y` for false, and a missing value for a null condition.

    Align by index and take the result index and name from the first series
    among `x`, `y`, and `condition`. Missing condition labels also produce missing
    results. NumPy-backed integer and boolean results use nullable pandas dtypes
    when the aligned condition contains missing values.
    """
    replace_when = not isinstance(x, Series) and isinstance(y, Series)
    base, other = (y, x) if replace_when else (x, y)
    if not isinstance(base, Series):
        base = Series(base, index=condition.index, name=condition.name)
    else:
        condition = condition.reindex(base.index)

    missing = condition.isna()
    result = base.mask(condition.eq(replace_when).fillna(value=False), other)
    if (
        isinstance(result.dtype, np.dtype)
        and result.dtype.kind in "biu"
        and missing.any()
    ):
        result = result.convert_dtypes()
    return result.mask(missing)


def is_nan(x: Series, /) -> Series:
    r"""Detect floating-point NaNs and temporal NaTs, excluding stored nulls."""
    if x.dtype.kind in "fcmM":  # float, complex, duration, timestamp
        return (x != x).fillna(value=False).astype(DataType.bool.value)
    if is_object_dtype(x.dtype):
        raise NotImplementedError
    return zeros_like(x, dtype=DataType.bool.value)


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls while excluding NaNs and NaTs."""
    return x.isna() & ~is_nan(x)


def drop_null(x: Series, /) -> Series:
    r"""Remove stored nulls, retaining NaNs and NaTs."""
    return x[~is_null(x)]


def drop_nan(x: Series, /) -> Series:
    r"""Remove NaNs and NaTs, retaining stored nulls."""
    return x[~is_nan(x)]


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
    r"""Filter or mask outliers while retaining the series index and name."""
    if not isinstance(x, Series):
        raise TypeError(f"Expected a pandas Series, got {type(x)}.")
    if is_object_dtype(x.dtype):
        raise NotImplementedError("remove_outliers requires a non-object dtype.")
    if lower_bound is None and upper_bound is None:
        return x

    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    outliers = zeros_like(x, dtype=DataType.bool.value)
    for bound, compare in (
        (lower_bound, Series.lt if lower_inclusive else Series.le),
        (upper_bound, Series.gt if upper_inclusive else Series.ge),
    ):
        if bound is not None:
            outliers = outliers | compare(x, bound)
    outliers = outliers.fillna(value=False)

    if drop:
        return x[~outliers]
    if isinstance(x.dtype, np.dtype) and x.dtype.kind in "iu" and outliers.any():
        # Nullable integers can store the replacement without rounding other values.
        x = x.convert_dtypes()
    return x.mask(outliers)


def array_equal(x: Series, y: Series, /, *, equal_nan: bool = False) -> bool:
    r"""Compare series indexes, dtypes, and values, optionally matching NaNs and NaTs.

    Compare NaN and NaT positions separately, then compare the remaining values
    with pandas' native null-aware equality.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.dtype != y.dtype or not x.index.equals(y.index):
        return False

    x_mask, y_mask = ~is_nan(x), ~is_nan(y)
    return (
        x_mask.equals(y_mask)
        and (equal_nan or bool(x_mask.all()))
        and x[x_mask].equals(y[y_mask])
    )


def nanmax(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> PandasScalar:
    r"""Return the pandas maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(is_nan(x)).max(skipna=True)


def nanmin(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> PandasScalar:
    r"""Return the pandas minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(is_nan(x)).min(skipna=True)


def nanmean(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> PandasScalar:
    r"""Return the pandas mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(is_nan(x)).mean(skipna=True)


def nanstd(
    x: Series,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: bool = False,
) -> PandasScalar:
    r"""Return the pandas standard deviation, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = x.mask(is_nan(x))
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return x.std(skipna=True, ddof=int(correction))

    estimate = x.std(skipna=True, ddof=0)
    count = x.count()
    dof = count - correction
    return estimate * sqrt(count / dof)
