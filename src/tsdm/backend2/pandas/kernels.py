r"""Common numerical operations on pandas series."""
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
    "clip",
    "concat",
    "drop_nan",
    "drop_null",
    "full_like",
    "is_nan",
    "is_null",
    "item",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "ones_like",
    "outside",
    "remove_outliers",
    "select_outliers",
    "shape",
    "split",
    "supports_nan",
    "supports_null",
    "where",
    "zeros_like",
]


from collections.abc import Sequence
from functools import reduce
from itertools import pairwise
from math import sqrt
from operator import ge, gt, le, lt, or_
from typing import Any, Never
from warnings import deprecated

import numpy as np
import pandas as pd
from pandas import Series
from pandas.api.extensions import ExtensionDtype
from pandas.api.types import is_object_dtype, pandas_dtype
from pandas.api.typing import NaTType, NAType
from pandas.api.typing.aliases import Dtype as PandasDtype, Scalar as PandasScalarType

from tsdm.backend2.protocols import ArrayAPI_Extension, Axis, ExtendedDataTypes
from tsdm.backend2.universal import (
    _validate_interval_bounds,
    _validate_outlier_bounds,
    _validate_tabular_reduction,
)

from . import data_types_arrow

type Scalar = PandasScalarType | NAType | NaTType
type DType = PandasDtype
type Device = Never
type Namespace = ArrayAPI_Extension[
    Series, Scalar, DType, Scalar | None, Device, ExtendedDataTypes[DType]
]

abs = Series.abs  # ruff: ignore[A001]


@pd.option_context("future.distinguish_nan_and_na", True)
def asarray(
    obj: Any,
    /,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
) -> Series:
    r"""Convert input to a series, preserving series index labels and name."""
    if device is not None:
        raise NotImplementedError(
            "pandas asarray requires copy!=False and device=None."
        )

    if obj is None or obj is pd.NA:
        # None: pandas creates zero element series, wrap in list
        obj = [obj]
        # pd.NA: pandas has no storage agnostic "null" dtype.
        dtype = dtype if dtype is not None else data_types_arrow.null
    if obj is pd.NaT and dtype is None:
        # pd.NaT: used as NaN value for both datetime and timedelta.
        raise ValueError(f"Explicit dtype required for singleton '{obj}'.")

    return Series(obj, dtype=dtype, copy=copy)


def _broadcast_to(s: Series, index: pd.Index, /) -> Series:
    r"""Broadcast a series to a validated shared index."""
    match s:
        # indices identical
        case expanded if s.index is index:
            pass

        # index are already equal by value, fix name and dtype.
        case _ if s.index.equals(index):
            expanded = s.set_axis(index)

        # expand singleton
        case _ if len(s) == 1:
            expanded = Series(
                s.array.repeat(len(index)),
                index=index,
                dtype=s.dtype,
                name=s.name,
                copy=False,
            )

        # reindex to target index, inserting nulls as needed
        case _:
            if not s.index.is_unique:
                raise ValueError(
                    "Cannot broadcast a series with ambiguous duplicate labels."
                )
            # Every source row must be represented, even if the target repeats some labels.
            positions = set(s.index.get_indexer(index))
            if len(positions - {-1}) != len(s):
                raise ValueError(
                    "Cannot broadcast a series with labels outside the shared index."
                )
            if -1 in positions and not supports_null(s.dtype):
                raise ValueError(
                    f"Cannot broadcast {s.dtype}: dtype does not support nulls."
                )
            expanded = s.reindex(index)

    return expanded


def broadcast_arrays(*series: Series) -> tuple[Series, ...]:
    r"""Broadcast series to the index of the first longest series.

    Repeat singleton values and align other nonempty series by label while
    preserving each dtype. Fill absent labels with nulls when the dtype
    supports them. Empty series broadcast with empty series and singletons
    to length zero.

    Raises:
        ValueError: If a non-singleton has labels outside the shared index,
            a series with duplicate labels needs reindexing, filling absent
            labels requires an unsupported null, or an empty series is paired
            with a series longer than one.
    """
    [has_empty] = {a.empty for a in series if len(a) != 1} or {False}
    select = min if has_empty else max
    index = select((a.index for a in series), key=len, default=0)
    return tuple(_broadcast_to(a, index) for a in series)


@pd.option_context("future.distinguish_nan_and_na", True)
def astype(
    x: Series, dtype: DType, /, *, copy: bool = True, device: Device | None = None
) -> Series:
    r"""Cast a series while preserving its index and name."""
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    return x.astype(dtype)


@pd.option_context("future.distinguish_nan_and_na", True)
def concat(arrays: Sequence[Series], /, *, axis: int | None = 0) -> Series:
    r"""Concatenate series in order, preserving their index labels."""
    if axis != 0:
        raise ValueError(f"pandas concat requires axis=0, got {axis!r}.")
    return pd.concat(arrays)


def item(x: Series, /) -> Scalar:
    r"""Return the only element of the series."""
    return x.item()


def shape(x: Series, /) -> tuple[int, ...]:
    r"""Return the shape of the series."""
    return x.shape


def split(
    x: Series, indices: Series | list[int], /, *, axis: int | None = 0
) -> tuple[Series, ...]:
    r"""Split a series by position, preserving its index labels."""
    if axis != 0:
        raise ValueError(f"pandas split requires axis=0, got {axis!r}.")
    points = (None, *indices, None)
    return tuple(x[start:stop] for start, stop in pairwise(points))


@pd.option_context("future.distinguish_nan_and_na", True)
def full_like(
    x: Series,
    /,
    fill_value: Scalar | None,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
    name: str | None = None,
) -> Series:
    r"""Fill a series with a scalar, preserving its index and default dtype.

    An explicit `dtype` overrides the input dtype. Reject incompatible fill values.
    """
    if device is not None:
        raise NotImplementedError("pandas full_like requires device=None.")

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

    return Series(s.array.repeat(len(x)), index=x.index, copy=False, name=name)


def zeros_like(
    x: Series,
    /,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
    name: str | None = None,
) -> Series:
    r"""Create a series of zeros with the original index."""
    return full_like(x, 0, dtype=dtype, device=device, name=name)


def ones_like(
    x: Series,
    /,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
    name: str | None = None,
) -> Series:
    r"""Create a series of ones with the original index."""
    return full_like(x, 1, dtype=dtype, device=device, name=name)


def _broadcast(
    x: Series, /, *bounds: Series | Scalar | None
) -> tuple[Series, *tuple[Series | None, ...]]:
    r"""Broadcast all operands by position to the first full-length index.

    Preserves the name and dtype of all Series arguments exactly.
    After broadcasting, all Series have identical index.

    Raises:
        ValueError: if the the arguments are not broadcastable.
    """

    def as_limit(bound: Series | Scalar | None, /) -> Series | None:
        if bound is None or isinstance(bound, Series):
            return bound
        if isinstance(x.dtype, pd.CategoricalDtype) and bound in x.cat.categories:
            return asarray(bound, dtype=x.dtype)

        limit = asarray(bound)
        # Arrow can promote mixed signed and unsigned arrays to signed int64.
        # TODO: get rid of magic condition.
        if x.dtype.kind == "u" and limit.dtype.kind == "i" and limit.item() >= 0:
            return limit.astype("uint64")
        return limit

    limits = tuple(as_limit(bound) for bound in bounds)
    arrays = [array for array in (x, *limits) if array is not None]
    (size,) = np.broadcast_shapes(*(array.shape for array in arrays))
    index = next(array.index for array in arrays if len(array) == size)

    def align(array: Series, /) -> Series:
        if array.index is index:
            return array
        data = array.array if len(array) == size else array.array.repeat(size)
        return Series(data, index=index, name=array.name, copy=False)

    return align(x), *(align(limit) if limit is not None else None for limit in limits)


@pd.option_context("future.distinguish_nan_and_na", True)
def clip(
    x: Series,
    /,
    min: Series | Scalar | None = None,  # ruff: ignore[A002]
    max: Series | Scalar | None = None,  # ruff: ignore[A002]
) -> Series:
    r"""Clamp a series to broadcastable bounds by position.

    Preserve the input name and use the index of the first series with the
    broadcast length, considering `x` first, then `min`, then `max`.
    """
    if min is None and max is None:
        return x

    # Note: Series([pd.Na]) gets object dtype for some reason.
    min = None if (min is None or min is pd.NA) else asarray(min)
    max = None if (max is None or max is pd.NA) else asarray(max)

    # I wish python had proper maybe monad support.
    arrays = (x, min, max)
    result = iter(broadcast_arrays(*(a for a in arrays if a is not None)))
    values, *limits = [None if a is None else next(result) for a in arrays]

    for limit, compare in zip(limits, (lt, gt), strict=True):
        if limit is None:
            continue

        update = compare(values, limit).fillna(False)
        if supports_nan(limit.dtype):
            update = update | is_nan(limit)
        values = values.mask(update & values.notna(), limit)
    return values


def where(
    condition: Series,
    x: Series | Scalar | None,
    y: Series | Scalar | None,
    /,
) -> Series:
    r"""Select `x` for true, `y` for false, and a missing value for a null condition.

    Broadcasts `x` and `y` and `condition` to a shared index.
    The result will carry over the name of `x` if `x` is a Series, else `y`, else None.

    Missing condition labels produce missing results.
    NumPy-backed integer and bool results use nullable pandas dtypes
    when the aligned condition contains missing values.
    """
    replace_when = not isinstance(x, Series) and isinstance(y, Series)
    base, other = (y, x) if replace_when else (x, y)
    if not isinstance(base, Series):
        base = Series(base, index=condition.index)
    else:
        condition = condition.reindex(base.index)

    missing = condition.isna()
    result = base.mask(condition.eq(replace_when).fillna(False), other)
    if (
        isinstance(result.dtype, np.dtype)
        and result.dtype.kind in "biu"  # TODO: get rid of magic condition
        and missing.any()
    ):
        result = result.convert_dtypes()
    return result.mask(missing)


def supports_null(dtype: DType | str, /) -> bool:
    r"""Detect dtypes that can represent a pandas null without promotion."""
    dtype = pandas_dtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return True
    if isinstance(dtype, pd.SparseDtype):
        return dtype.kind not in "fcmM" and bool(pd.isna(dtype.fill_value))
    return (
        isinstance(dtype, ExtensionDtype)
        and dtype.kind not in "mM"
        and dtype._can_hold_na  # noqa: SLF001
    )


def supports_nan(dtype: DType | str, /) -> bool:
    r"""Detect numeric NaNs and native temporal NaTs in pandas dtypes."""
    dtype = pandas_dtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.kind == "f"
    return dtype.kind in "fcmM"  # float, complex, duration, timestamp


def is_nan(x: Series, /) -> Series:
    r"""Detect floating-point NaNs and temporal NaTs, excluding stored nulls."""
    if supports_nan(x.dtype):
        return (x != x).fillna(False)
    if is_object_dtype(x.dtype):
        raise NotImplementedError
    return Series(data=False, index=x.index)


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls while excluding NaNs and NaTs."""
    return x.isna() & ~is_nan(x)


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
    bool_type = (x[:0] == x[:0]).dtype
    values, *bounds = _broadcast(x, min, max, above, below)
    has_nan = is_nan(values)
    valid = Series(True, index=values.index, dtype=bool_type)

    for bound, compare in zip(bounds, (ge, le, gt, lt), strict=True):
        if bound is None:
            continue
        # Null bounds leave that side unbounded. Restore input nulls below.
        valid = valid & compare(values, bound).fillna(True)
        has_nan = has_nan | is_nan(bound)

    result = (valid if inside else ~valid) & ~has_nan
    return result.mask(is_null(values))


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


def drop_null(x: Series, /) -> Series:
    r"""Remove stored nulls, retaining NaNs and NaTs."""
    return x[~is_null(x)]


def drop_nan(x: Series, /) -> Series:
    r"""Remove NaNs and NaTs, retaining stored nulls."""
    return x[~is_nan(x)]


@deprecated("use between instead")
def select_outliers(
    x: Series,
    /,
    *,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> Series:
    r"""Select outliers by position, preserving the series index and name."""
    if lower_bound is None and upper_bound is None:
        return zeros_like(x, dtype="bool")

    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    comparisons = (
        (lower_bound, Series.lt if lower_inclusive else Series.le),
        (upper_bound, Series.gt if upper_inclusive else Series.ge),
    )
    masks = (compare(x, bound) for bound, compare in comparisons if bound is not None)
    return reduce(or_, masks).fillna(False)


@deprecated("use between instead")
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
    r"""Filter or mask outliers while retaining the series index and name."""
    if not isinstance(x, Series):
        raise TypeError(f"Expected a pandas Series, got {type(x)}.")
    if is_object_dtype(x.dtype):
        raise NotImplementedError("remove_outliers requires a non-object dtype.")
    if lower_bound is None and upper_bound is None:
        return x

    outliers = select_outliers(
        x,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )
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

    See the [equality table][tsdm.backend2.protocols.ArrayAPI_Extension.array_equal].
    """
    if x.dtype != y.dtype or not x.index.equals(y.index):
        return False

    x_mask, y_mask = ~is_nan(x), ~is_nan(y)
    return (
        x_mask.equals(y_mask)
        and (equal_nan or bool(x_mask.all()))
        and x[x_mask].equals(y[y_mask])
    )


def nanmax(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar:
    r"""Return the pandas maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(is_nan(x)).max(skipna=True)


def nanmin(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar:
    r"""Return the pandas minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(is_nan(x)).min(skipna=True)


def nanmean(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar:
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
) -> Scalar:
    r"""Return the pandas standard deviation, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = x.mask(is_nan(x))
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return x.std(skipna=True, ddof=int(correction))

    estimate = x.std(skipna=True, ddof=0)
    count = x.count()
    dof = count - correction
    return estimate * sqrt(count / dof)
