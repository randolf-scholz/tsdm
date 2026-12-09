r"""Common numerical operations on Polars series.

The `data_types` namespace groups native Polars dtypes, such as
`data_types.float32` and `data_types.timestamp_ms_utc`.
"""
# ruff: file-ignore[FBT003]

__all__ = [
    # types
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    # kernels
    "abs",
    "array_equal",
    "asarray",
    "astype",
    "between",
    "broadcast_arrays",
    "broadcast_to",
    "clip",
    "concat",
    "drop_nan",
    "drop_null",
    "full_like",
    "get_dtype",
    "is_null",
    "isfinite",
    "isinf",
    "isnan",
    "item",
    "masked_replace",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "ones_like",
    "outside",
    "remove_outliers",
    "result_type",
    "safe_cast",
    "select_outliers",
    "shape",
    "split",
    "supports_nan",
    "supports_null",
    "to_list",
    "where",
    "zeros_like",
]

from collections.abc import Sequence
from datetime import datetime, timedelta
from itertools import pairwise
from math import sqrt
from operator import ge, gt, le, lt
from typing import Any, Never, overload

import polars as pl
from polars import Series

from tsdm.backend2.common import (
    BroadcastError,
    DTypeError,
    ShapeError,
    UnsafeCastError,
    _broadcast_length,
    _lookup_dtype,
    _validate_interval_bounds,
    _validate_outlier_bounds,
    _validate_tabular_reduction,
)
from tsdm.backend2.protocols import (
    ArrayAPI_Extension,
    Axis,
    ExtendedDataTypes,
    PyScalar,
)

from . import data_types

type DType = pl.DataType
type Device = Never
type Scalar = Any | None

type Namespace = ArrayAPI_Extension[
    Series,
    Scalar,
    DType,
    Device,
    ExtendedDataTypes[DType],
]

type DTypeArg = pl.DataType | type[pl.DataType]


abs = Series.abs  # ruff: ignore[A001]
is_null = Series.is_null
drop_null = Series.drop_nulls
drop_nan = Series.drop_nans


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Series | DTypeArg | str, /) -> DType: ...
def get_dtype(arg: Series | DTypeArg | str | None, /) -> DType | None:
    r"""Resolve a Polars dtype from a series, dtype, or name."""
    match arg:
        case None:
            return None
        case Series(dtype=dtype):
            return dtype
        case str(name):
            if (dtype := _lookup_dtype(data_types, name)) is not None:
                return dtype
            candidate = getattr(pl.datatypes, name, None)
        case _:
            candidate = arg

    match candidate:
        case pl.DataType():
            return candidate
        case type() as cls if issubclass(cls, pl.DataType):
            try:
                return cls()
            except TypeError, ValueError:
                pass
        case _:
            pass

    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def supports_null(_dtype: DType, /) -> bool:
    r"""Return true for Polars series dtypes."""
    return True


def supports_nan(dtype: DType, /) -> bool:
    r"""Detect floating-point dtypes."""
    return dtype.is_float()


def isnan(x: Series, /) -> Series:
    r"""Detect NaNs while preserving stored nulls."""
    if supports_nan(x.dtype):
        return x.is_nan()
    return x.is_null().replace(True, None)


def isfinite(x: Series, /) -> Series:
    r"""Detect finite values while preserving stored nulls."""
    if x.dtype.is_temporal():
        return x.is_not_null().replace(False, None)
    if x.dtype.is_decimal():
        # All Polars decimal values are within the finite Float64 range.
        x = x.cast(pl.Float64)
    return x.is_finite()


def isinf(x: Series, /) -> Series:
    r"""Detect infinities while preserving stored nulls."""
    if x.dtype.is_float():
        return x.is_infinite()
    return x.is_null().replace(True, None)


def asarray(
    obj: Any,
    /,
    *,
    name: str | None = None,
    dtype: DType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
) -> Series:
    r"""Convert input to a series using Polars' copy-on-write semantics."""
    if copy is not None or device is not None:
        raise NotImplementedError(
            "Polars asarray requires copy!=False and device=None."
        )
    return (
        Series(name, [obj], dtype=dtype, strict=True)
        if obj is None
        or isinstance(obj, (int, float, complex, str, bytes, datetime, timedelta))
        # HACK to deal with https://github.com/pola-rs/polars/issues/31439
        else Series(name, obj.to_list(), dtype=dtype, strict=True)
        if isinstance(obj, Series)
        else Series(name, obj, dtype=dtype, strict=True)
    )


def broadcast_arrays(*arrays: Series) -> tuple[Series, ...]:
    r"""Broadcast series to a common length, preserving each name and dtype."""
    size = _broadcast_length(arrays)
    return tuple(broadcast_to(array, (size,)) for array in arrays)


def broadcast_to(x: Series, /, shape: tuple[int, ...]) -> Series:
    r"""Broadcast a series to a one-dimensional shape, preserving its name and dtype."""
    match shape:
        case [size] if len(x) == size:
            return x

        case [size] if len(x) == 1 and size > 0:
            return x.new_from_index(0, size)

        case [0] if len(x) == 1:
            return x[:0]

        case _:
            raise BroadcastError(
                f"Cannot broadcast a series of shape {x.shape} to {shape}."
            )


def astype(
    x: Series,
    dtype: DType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast a series while preserving its name."""
    if not copy or device is not None:
        raise NotImplementedError("Polars astype requires copy=True and device=None.")

    return x.cast(dtype)


def safe_cast(
    x: Series,
    dtype: DType,
    /,
    *,
    same_value: bool = True,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast to the requested dtype and check that values are preserved."""
    if not copy or device is not None:
        raise NotImplementedError("Polars astype requires copy=True and device=None.")

    error = UnsafeCastError(f"Could not safely cast array[{x.dtype}] to {dtype}.")
    try:
        casted = x.cast(dtype, strict=True)
    except Exception as exc:
        raise error from exc

    if same_value:
        try:
            restored = casted.cast(x.dtype, strict=True)
        except Exception as exc:
            raise error from exc

        if not array_equal(x, restored, equal_nan=True):
            raise error

    return casted


def result_type(*arrays_and_dtypes: Series | DType) -> DType:
    r"""Returns the dtype that results from applying type promotion rules."""
    frames = [pl.LazyFrame(schema={"x": get_dtype(dt)}) for dt in arrays_and_dtypes]
    frame = pl.concat(frames, how="vertical_relaxed")
    return frame.collect_schema()["x"]


def concat(arrays: Sequence[Series], /, *, axis: int | None = 0) -> Series:
    r"""Concatenate series in order, retaining the first series' name."""
    if axis != 0:
        raise ValueError(f"Polars concat requires axis=0, got {axis!r}.")
    # NOTE: must convert to frame first because otherwise we run into
    #   ValueError: Series only supports 'vertical' concat strategy
    frames = [s.to_frame("x") for s in arrays]
    return pl.concat(frames, how="vertical_relaxed").to_series()


def item(x: Series, /) -> PyScalar:
    r"""Return the only element of the series as a python scalar."""
    try:
        return x.item()
    except ValueError:
        if (size := len(x)) != 1:
            raise ShapeError(f"Expected a single array element, got {size}.") from None
        raise


def to_list(x: Series, /) -> list[PyScalar]:
    r"""Return the series values as a python list."""
    return x.to_list()


def shape(x: Series, /) -> tuple[int]:
    r"""Return the shape of the series."""
    return x.shape


def split(
    x: Series, indices: Series | list[int], /, *, axis: int | None = 0
) -> tuple[Series, ...]:
    r"""Split a series by position, retaining its name."""
    if axis != 0:
        raise ValueError(f"Polars split requires axis=0, got {axis!r}.")
    points = (None, *indices, None)
    return tuple(x[start:stop] for start, stop in pairwise(points))


def nanmax(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar | None:
    r"""Return the Polars maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.max()


def nanmin(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar | None:
    r"""Return the Polars minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.min()


def nanmean(
    x: Series, /, *, axis: Axis = None, keepdims: bool = False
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
    keepdims: bool = False,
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
    /,
    fill_value: Scalar | None,
    *,
    dtype: DTypeArg | None = None,
    device: Device | None = None,
) -> Series:
    r"""Fill a series with a scalar, retaining its length, name, and default dtype."""
    if device is not None:
        raise NotImplementedError("Polars full_like requires device=None.")

    dtype = x.dtype if dtype is None else dtype
    value = pl.lit(fill_value, dtype=dtype)
    return pl.repeat(value, len(x), dtype=dtype, eager=True).rename(x.name)


def zeros_like(
    x: Series, /, *, dtype: DTypeArg | None = None, device: Device | None = None
) -> Series:
    r"""Create a series of zeros with the original length and name."""
    return full_like(x, 0, dtype=dtype, device=device)


def ones_like(
    x: Series, /, *, dtype: DTypeArg | None = None, device: Device | None = None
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
            # and select NaN bounds explicitly.
            update = (~values.is_nan() & update) | limit.is_nan()
        values = pl.when(values.is_not_null() & update).then(limit).otherwise(values)
    return pl.select(values.alias(x.name)).to_series()


def where(
    cond: Series,
    yes: Series | Scalar,
    no: Series | Scalar,
    /,
) -> Series:
    r"""Select `yes` for true, `no` for false, and null for a null condition.

    Preserve the name if the series branches have exactly one distinct name.
    Otherwise, return an unnamed series.
    """
    names = {s.name for s in (yes, no) if isinstance(s, Series)}
    name = names.pop() if len(names) == 1 else ""

    predicate = pl.lit(cond)
    result = pl.when(predicate).then(pl.lit(yes)).when(~predicate).then(pl.lit(no))
    return pl.select(result.alias(name)).to_series()


def masked_replace(x: Series, mask: Series, replacement: Series | Scalar, /) -> Series:
    r"""Replace true mask positions using a lossless cast to the input dtype."""
    other = asarray(replacement, dtype=x.dtype)
    other = broadcast_to(other, x.shape)
    keep = broadcast_to(~mask.fill_null(False), x.shape)
    return x.zip_with(keep, other)


def _nan_mask(s: Series | Scalar, /) -> pl.Expr:
    ser = s if isinstance(s, Series) else Series([s])
    if supports_nan(ser.dtype):
        return pl.lit(s).is_nan().fill_null(False)
    return pl.lit(False)


def _interval_mask(
    x: Series,
    /,
    min: Series | Scalar | None,  # ruff: ignore[A002]
    max: Series | Scalar | None,  # ruff: ignore[A002]
    *,
    above: Series | Scalar | None,
    below: Series | Scalar | None,
    inside: bool,
) -> Series:
    _validate_interval_bounds(min=min, max=max, above=above, below=below)

    values = pl.lit(x)
    has_nan = _nan_mask(x)
    valid = pl.lit(True)

    for bound, compare in ((min, ge), (max, le), (above, gt), (below, lt)):
        if bound is None:
            continue
        # NOTE: polars uses Kleene logic (null | True = True)
        # Null bounds leave that side unbounded. Input nulls are restored below.
        valid = valid & compare(values, bound).fill_null(True)
        has_nan = has_nan | _nan_mask(bound)

    result = (valid if inside else ~valid) & ~has_nan
    mask = pl.when(values.is_not_null()).then(result)
    return pl.select(mask).to_series()


def between(
    x: Series,
    /,
    min: Series | Scalar | None = None,  # ruff: ignore[A002]
    max: Series | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: Series | Scalar | None = None,
    below: Series | Scalar | None = None,
) -> Series:
    r"""Return a boolean mask of present values inside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=True)


def outside(
    x: Series,
    /,
    min: Series | Scalar | None = None,  # ruff: ignore[A002]
    max: Series | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: Series | Scalar | None = None,
    below: Series | Scalar | None = None,
) -> Series:
    r"""Return a boolean mask of present values outside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=False)


def select_outliers(
    x: Series,
    /,
    *,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> Series:
    r"""Select values outside the supplied scalar bounds."""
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
    return outliers.fill_null(False)


def remove_outliers(
    x: Series,
    /,
    *,
    drop: bool = True,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> Series:
    r"""Filter or replace outliers while retaining the series name."""
    if not isinstance(x, Series):
        raise TypeError(f"Expected a Polars Series, got {type(x)}.")
    if lower_bound is None and upper_bound is None:
        return x

    outliers = select_outliers(
        x,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )
    return x.filter(~outliers) if drop else x.set(outliers, None)


def array_equal(x: Series, y: Series, /, *, equal_nan: bool = False) -> bool:
    r"""Compare series values, matching nulls and optionally NaNs.

    Compare NaN positions separately, then compare the remaining values with
    native null-aware equality.

    See the [equality table][tsdm.backend2.protocols.ArrayAPI_Extension.array_equal].
    """
    if not (x.dtype.is_float() or y.dtype.is_float()):
        return x.equals(y, null_equal=True)

    x_mask, y_mask = (
        s.is_not_nan().fill_null(True)
        if s.dtype.is_float()
        else ones_like(s, dtype=pl.Boolean)
        for s in (x, y)
    )
    return (
        x_mask.equals(y_mask)
        and (equal_nan or x_mask.all())
        and x.filter(x_mask).equals(y.filter(y_mask), null_equal=True)
    )
