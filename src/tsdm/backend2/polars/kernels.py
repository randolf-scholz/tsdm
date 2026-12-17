r"""Common numerical operations on Polars series."""
# ruff: file-ignore[FBT003]

__all__ = [
    "abs",
    "allclose",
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
    "is_null",
    "isclose",
    "isfinite",
    "isinf",
    "isnan",
    "item",
    "masked_replace",
    "maximum",
    "minimum",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "ones_like",
    "outside",
    "safe_cast",
    "shape",
    "sign",
    "split",
    "to_list",
    "where",
    "zeros_like",
]

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from itertools import pairwise
from math import inf, sqrt
from operator import ge, gt, le, lt
from typing import Any

import polars as pl
from polars import Series

from tsdm.backend2.abstract import Axis, PyScalar
from tsdm.backend2.common import (
    BroadcastError,
    ShapeError,
    _broadcast_length,
    _validate_interval_bounds,
    _validate_tabular_reduction,
    _validate_tolerances,
    generic_array_equal,
    generic_safe_cast,
)

from .aliases import (
    DataType,
    DeviceType as Device,
    ScalarType as Scalar,
)
from .data_types import result_type, supports_nan

abs = Series.abs  # ruff: ignore[A001]
sign = Series.sign
is_null = Series.is_null
drop_null = Series.drop_nulls
drop_nan = Series.drop_nans


def _closeness_limbs(
    x: Series, base: Series, /
) -> tuple[Series, Series, Series | float]:
    r"""Split an operand into base-2⁶⁴ integer limbs and a fractional remainder."""
    if x.dtype.is_integer() or x.dtype == pl.Boolean:
        dtype = pl.UInt128 if x.dtype == pl.UInt128 else pl.Int128
        x, base = x.cast(dtype), base.cast(dtype)
        return (x // base).cast(pl.Int128), (x % base).cast(pl.Int128), 0.0

    x = x.cast(pl.Float64)
    high = (x / 2.0**64).cast(pl.Int128, strict=False)
    remainder = x - high.cast(pl.Float64) * 2.0**64
    low = remainder.cast(pl.Int128, strict=False)
    return high, low, remainder - low.cast(pl.Float64)


def isclose(
    x: Series,
    y: Series,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> Series:
    r"""Compare broadcast values, matching stored nulls and optionally NaNs."""
    _validate_tolerances(rtol=rtol, atol=atol)
    x, y = broadcast_arrays(x, y)
    a, b = x.cast(pl.Float64), y.cast(pl.Float64)
    distance = (a - b).abs()
    if {x.dtype, y.dtype} & {pl.Int64(), pl.UInt64(), pl.Int128(), pl.UInt128()}:
        # Subtract with integer limbs before converting the difference to float.
        base = pl.repeat(2**64, 1, dtype=pl.Int128, eager=True)
        x_hi, x_lo, x_fraction = _closeness_limbs(x, base)
        y_hi, y_lo, y_fraction = _closeness_limbs(y, base)
        low = x_lo - y_lo
        high = x_hi - y_hi + low // base
        low = low % base
        # Give both limbs the same sign so conversion cannot erase a small difference.
        adjust = ((high < 0) & (low != 0)).cast(pl.Int128)
        precise = (
            (high + adjust).cast(pl.Float64) * 2.0**64
            + (low - adjust * base).cast(pl.Float64)
            + (x_fraction - y_fraction)
        )
        # Large floating operands can lie outside the integer limb range.
        use_limbs = (a.abs() <= 2.0**130) & (b.abs() <= 2.0**130)
        distance = precise.abs().zip_with(use_limbs, distance)
    elif x.dtype.is_decimal() and y.dtype.is_decimal():
        distance = (x - y).abs().cast(pl.Float64)

    close = distance <= atol
    if rtol == inf:
        close = close | (b != 0)
    elif rtol:
        reference = b.abs()
        relative = distance <= rtol * reference
        scaled = (a * 0.25 - b * 0.25).abs() <= rtol * (b * 0.25).abs()
        close = close | relative.zip_with(distance.is_finite(), scaled)

    finite = a.is_finite() & b.is_finite()
    close = (finite & close) | (a.is_infinite() & (a == b))
    if equal_nan:
        close = close | (a.is_nan() & b.is_nan())
    return (close.fill_null(False) | (x.is_null() & y.is_null())).rename(x.name)


def allclose(
    x: Series,
    y: Series,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> bool:
    r"""Return whether all broadcast values compare close."""
    return isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan).all()


def astype(
    x: Series,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast a series while preserving its name."""
    if not copy or device is not None:
        raise NotImplementedError("Polars astype requires copy=True and device=None.")

    return x.cast(dtype, strict=False)


def safe_cast(
    x: Series,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast to the requested dtype and check that values are preserved."""
    if not copy or device is not None:
        raise NotImplementedError("Polars astype requires copy=True and device=None.")

    return generic_safe_cast(
        x,
        x.dtype,
        dtype,
        copy=copy,
        device=device,
        cast_fn=lambda series, target, **_: series.cast(target, strict=True),
        equal_fn=_equal_values,
        cast_failed=pl.exceptions.InvalidOperationError,
        cast_unsupported=NotImplementedError,
        equal_unsupported=NotImplementedError,
    )


def _equal_values(
    x: Series,
    y: Series,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    # Series.equals compares NaN True.
    if equal_nan:
        return x.equals(y, null_equal=True)

    return x.equals(y, null_equal=True) and not (isnan(x) | isnan(y)).any()


def array_equal(
    x: Series,
    y: Series,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    r"""Compare series values, matching nulls and optionally NaNs.

    Compare NaN positions separately, then compare the remaining values with
    native null-aware equality.

    See the [equality table][tsdm.backend2.abstract.ArrayAPI_Checked.array_equal].
    """
    if len(x) != len(y):
        return False

    return generic_array_equal(
        x,
        y,
        x_dtype=x.dtype,
        y_dtype=y.dtype,
        equal_nan=equal_nan,
        result_type_fn=result_type,
        cast_fn=safe_cast,
        equal_fn=_equal_values,
    )


def isnan(x: Series, /) -> Series:
    r"""Detect NaNs while preserving stored nulls."""
    if supports_nan(x.dtype):
        return x.is_nan()
    return x.is_null().replace(True, None)


def isfinite(x: Series, /) -> Series:
    r"""Detect finite values while preserving stored nulls."""
    if x.dtype.is_float():
        return x.is_finite()
    return x.is_not_null().replace(False, None)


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
    dtype: DataType | None = None,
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
    dtype: DataType | None = None,
    device: Device | None = None,
) -> Series:
    r"""Fill a series with a scalar, retaining its length, name, and default dtype."""
    if device is not None:
        raise NotImplementedError("Polars full_like requires device=None.")

    dtype = x.dtype if dtype is None else dtype
    value = pl.lit(fill_value, dtype=dtype)
    return pl.repeat(value, len(x), dtype=dtype, eager=True).rename(x.name)


def zeros_like(
    x: Series, /, *, dtype: DataType | None = None, device: Device | None = None
) -> Series:
    r"""Create a series of zeros with the original length and name."""
    return full_like(x, 0, dtype=dtype, device=device)


def ones_like(
    x: Series, /, *, dtype: DataType | None = None, device: Device | None = None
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


def _elementwise_extremum(
    x1: Series | Scalar,
    x2: Series | Scalar,
    /,
    *,
    compare: Callable[[pl.Expr, pl.Expr], pl.Expr],
    skip_nulls: bool,
    skip_nans: bool,
) -> Series:
    reference = x1 if isinstance(x1, Series) else x2
    if not isinstance(reference, Series):
        raise TypeError("At least one operand must be a Series.")

    def as_operand(value: Series | Scalar, /) -> Series:
        if isinstance(value, Series):
            return value
        dtype = reference.dtype
        if dtype == pl.Null or (isinstance(value, float) and not dtype.is_float()):
            return asarray(value, name=reference.name)
        return asarray(value, dtype=dtype, name=reference.name)

    a, b = as_operand(x1), as_operand(x2)
    dtype = result_type(a, b)
    a, b = broadcast_arrays(a.cast(dtype), b.cast(dtype))
    left, right = pl.lit(a), pl.lit(b)

    take_left = compare(left, right)
    if supports_nan(dtype):
        # Polars orders NaN above non-NaN values. Handle both NaN cases explicitly.
        left_nan, right_nan = left.is_nan(), right.is_nan()
        take_left = (take_left & ~(left_nan | right_nan)) | (
            right_nan if skip_nans else left_nan
        )

    selected = pl.when(take_left).then(left).otherwise(right)
    fallback = pl.coalesce(left, right) if skip_nulls else None
    result = pl.when(left.is_not_null() & right.is_not_null()).then(selected)
    name = a.name if a.name == b.name else ""
    return pl.select(result.otherwise(fallback).alias(name)).to_series()


def maximum(
    x1: Series | Scalar,
    x2: Series | Scalar,
    /,
    *,
    skip_nulls: bool = False,
    skip_nans: bool = False,
) -> Series:
    r"""Return the broadcast element-wise maximum."""
    return _elementwise_extremum(
        x1, x2, compare=ge, skip_nulls=skip_nulls, skip_nans=skip_nans
    )


def minimum(
    x1: Series | Scalar,
    x2: Series | Scalar,
    /,
    *,
    skip_nulls: bool = False,
    skip_nans: bool = False,
) -> Series:
    r"""Return the broadcast element-wise minimum."""
    return _elementwise_extremum(
        x1, x2, compare=le, skip_nulls=skip_nulls, skip_nans=skip_nans
    )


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
