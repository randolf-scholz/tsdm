r"""Common numerical operations on pandas series."""
# ruff: file-ignore[FBT003]

__all__ = [
    # kernels
    "abs",
    "array_equal",
    "between",
    "clip",
    "concat",
    "drop_nan",
    "drop_null",
    "full_like",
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
    "safe_cast",
    "shape",
    "split",
    "to_list",
    "where",
    "zeros_like",
]

from collections.abc import Sequence
from itertools import pairwise
from math import sqrt
from operator import ge, gt, le, lt

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pandas import Series
from pandas.api.types import pandas_dtype
from pandas.core.dtypes.common import is_object_dtype

from tsdm.backend2 import generic_safe_cast
from tsdm.backend2.abstract import Axis, PyScalar
from tsdm.backend2.common import (
    ShapeError,
    UnsafeCastError,
    _validate_interval_bounds,
    _validate_tabular_reduction,
    generic_array_equal,
    map_optional,
)
from tsdm.backend2.dtypes import DTypeError

from .aliases import Device, DType, ScalarType as Scalar
from .common import (
    DTypeBackend,
    _is_nullable,
    _to_nullable,
    broadcast_arrays,
    broadcast_to,
    supports_nan,
)
from .overrides import asarray, result_type
lazy from .numpy import DataTypes as NumpyTypes
lazy from .numpy_nullable import DataTypes as NullableNumpyTypes
lazy from .pyarrow import DataTypes as ArrowTypes

abs = Series.abs  # ruff: ignore[A001]


def _select_dtype_backend(
    arg: Series | DType, /
) -> type[ArrowTypes | NullableNumpyTypes | NumpyTypes]:
    if isinstance(arg, str):
        match DTypeBackend(arg):
            case DTypeBackend.ARROW:
                return ArrowTypes
            case DTypeBackend.NUMPY:
                return NullableNumpyTypes

    dtype = arg.dtype if isinstance(arg, Series) else arg

    if is_object_dtype(dtype):
        raise DTypeError("pandas object dtype is unsupported.")
    match getattr(dtype, "storage", None):
        case "pyarrow":
            return ArrowTypes
        case "numpy":
            return NullableNumpyTypes
        case _ if isinstance(dtype, np.dtype):
            return NumpyTypes
        case _:
            raise DTypeError(f"Unsupported dtype: {dtype}")


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls while excluding NaNs and NaTs."""
    nan_mask = isnan(x)
    return nan_mask.isna().astype(nan_mask.dtype)


def isnan(x: Series, /) -> Series:
    r"""Detect floating-point NaNs and temporal NaTs while preserving stored nulls."""
    return x != x
    dtype_backend = _select_dtype_backend(x)

    if supports_nan(x.dtype):
        return (x != x).astype(dtype_backend.bool)

    mask = asarray(
        False,
        dtype=dtype_backend.bool,
        dtype_backend=dtype_backend,
        index=x.index,
        name=x.name,
    )
    return mask.mask(x.isna())


def isfinite(x: Series, /) -> Series:
    r"""Detect finite values while preserving stored nulls and index labels."""
    dtype_backend = _select_dtype_backend(x)

    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        finite = (
            pc.if_else(pc.is_valid(arrow), True, None)
            if pa.types.is_temporal(arrow.type)
            else pc.is_finite(arrow)
        )
        return asarray(
            finite,
            dtype=dtype_backend.bool,
            dtype_backend=dtype_backend,
            index=x.index,
            name=x.name,
        )
    return np.isfinite(x).astype(dtype_backend.bool)


def isinf(x: Series, /) -> Series:
    r"""Detect infinities while preserving stored nulls and index labels."""
    dtype_backend = _select_dtype_backend(x)

    if x.dtype.kind not in "fc":
        nulls = is_null(x)
        return nulls.mask(nulls)

    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        infinite = (
            pc.is_inf(arrow)
            if pa.types.is_floating(arrow.type)
            else pc.if_else(pc.is_valid(arrow), False, None)
        )
        return asarray(
            infinite,
            dtype=dtype_backend.bool,
            dtype_backend=dtype_backend,
            index=x.index,
            name=x.name,
        )
    return np.isinf(x).astype(dtype_backend.bool)


def _equal_values(x: Series, y: Series, /, *, equal_nan: bool) -> bool:
    r"""Compare values of identically indexed series using native operations."""
    # Compare stored nulls and NaNs separately.
    x_null = is_null(x)
    y_null = is_null(y)

    if (x_null != y_null).any():
        return False

    if not equal_nan:
        return bool((x[~x_null] == y[~y_null]).all())

    x_nan = isnan(x).fillna(False)
    y_nan = isnan(y).fillna(False)

    if not (x_nan == y_nan).all():
        return False

    valid = ~(x_null | x_nan)
    return bool((x[valid] == y[valid]).all())


def safe_cast(
    x: Series,
    dtype: DType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast to the requested dtype and check that values are preserved."""
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    return generic_safe_cast(
        x,
        x.dtype,
        dtype,
        copy=copy,
        device=device,
        cast_fn=lambda series, target, **_: series.astype(target),
        equal_fn=_equal_values,
        cast_failed=ValueError,
        cast_unsupported=(TypeError, NotImplementedError),
        equal_unsupported=NotImplementedError,
    )


def array_equal(
    x: Series,
    y: Series,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    r"""Compare series indexes, dtypes, and values, optionally matching NaNs and NaTs.

    Compare NaN and NaT positions separately, then compare the remaining values
    with pandas' native null-aware equality.

    See the [equality table][tsdm.backend2.abstract.ArrayAPI_Checked.array_equal].
    """
    if len(x) != len(y):
        return False

    # pandas specific conditions
    if not x.index.equals(y.index):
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


@pd.option_context("future.distinguish_nan_and_na", True)
def concat(arrays: Sequence[Series], /, *, axis: int | None = 0) -> Series:
    r"""Concatenate series in order, preserving their index labels."""
    if axis != 0:
        raise ValueError(f"pandas concat requires axis=0, got {axis!r}.")
    return pd.concat(arrays)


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
        raise UnsafeCastError(f"Cannot represent {fill_value!r} as {dtype}")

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


def _as_bound(arg: Series | Scalar | None, x: Series, /) -> Series | None:
    if arg is None or arg is pd.NA:
        return None
    if isinstance(arg, Series):
        return arg
    return asarray(arg, index=x.index, dtype_backend=_select_dtype_backend(x))


@pd.option_context("future.distinguish_nan_and_na", True)
def clip(
    x: Series,
    /,
    min: Series | Scalar | None = None,  # ruff: ignore[A002]
    max: Series | Scalar | None = None,  # ruff: ignore[A002]
) -> Series:
    r"""Clamp a series using scalar bounds or bounds aligned by index.

    Preserve the input name and use the shared index from `broadcast_arrays`.
    A scalar bound applies to every row. `None` and `pd.NA` leave that side
    unbounded.
    """
    values, lower, upper = map_optional(
        broadcast_arrays, x, _as_bound(min, x), _as_bound(max, x)
    )

    for limit, compare in [(lower, lt), (upper, gt)]:
        if limit is None:
            continue

        update = compare(values, limit).fillna(False)
        if supports_nan(limit.dtype):
            update = update | isnan(limit).fillna(False)
        values = values.mask(update & values.notna(), limit)
    return values


@pd.option_context("future.distinguish_nan_and_na", True)
def where(cond: Series, yes: Series | Scalar, no: Series | Scalar, /) -> Series:
    r"""Select `yes` for true, `no` for false, and a missing value for a null condition.

    The result takes its index and order from `cond`. Look up Series branches
    by label and broadcast scalar branches. A missing label in the selected
    branch produces a missing value. Use the common name of the Series
    branches, or `None` if their names differ or both branches are scalars.
    """
    dtype_backend = _select_dtype_backend(cond)

    def align(branch: Series, /) -> Series:
        if not _is_nullable(branch.dtype):
            branch = _to_nullable(branch, dtype_backend=dtype_backend)
        return branch.reindex(cond.index)

    match yes, no:
        case Series(), Series():
            left = align(yes)
            right = align(no)
            values = pd.concat([left, right])

            # select from the second half where cond is False
            n = len(cond)
            offsets = n * (~cond).fillna(False).astype(int)
            indices = np.arange(n) + offsets

            # Propagate missing conditions.
            return values.iloc[indices].mask(cond.isna())

        case Series(), scalar:
            left = align(yes)
            return left.where(cond, scalar).mask(cond.isna())

        case scalar, Series():
            right = align(no)
            return right.where(~cond, scalar).mask(cond.isna())

        case _:
            if yes is None or yes is pd.NA:
                right = asarray(no, index=cond.index, dtype_backend=dtype_backend)
                left = asarray(
                    yes,
                    index=cond.index,
                    dtype=right.dtype,
                    dtype_backend=dtype_backend,
                )
            else:
                left = asarray(yes, index=cond.index, dtype_backend=dtype_backend)
                dtype = left.dtype if no is None or no is pd.NA else None
                right = asarray(
                    no, index=cond.index, dtype=dtype, dtype_backend=dtype_backend
                )
            return where(cond, left, right)


@pd.option_context("future.distinguish_nan_and_na", True)
def masked_replace(x: Series, mask: Series, replacement: Series | Scalar, /) -> Series:
    r"""Replace masked elements by position, preserving the index and dtype."""
    other = asarray(
        replacement,
        dtype_backend=_select_dtype_backend(x),
        index=x.index,
        dtype=x.dtype,
    )
    other = broadcast_to(other, x.index)
    # mask: null=keep, true=replace, false=keep
    # where:           true=keep, false=replace
    keep = broadcast_to(~mask.fillna(False), x.index)
    return x.where(keep, other)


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

    bounds = tuple(_as_bound(arg, x) for arg in (min, max, above, below))

    # broadcast the bounds
    values, lower, upper, above, below = map_optional(broadcast_arrays, x, *bounds)
    assert values is not None  # for type checking
    nan_mask = isnan(values)
    has_nan = nan_mask.fillna(False)
    valid = Series(True, index=values.index, dtype=(x[:0] == x[:0]).dtype)

    for bound, compare in [(lower, ge), (upper, le), (above, gt), (below, lt)]:
        if bound is None:
            continue

        # Null bounds leave that side unbounded. Restore input nulls below.
        valid = valid & compare(values, bound).fillna(True)
        has_nan = has_nan | isnan(bound).fillna(False)

    result = (valid if inside else ~valid) & ~has_nan
    return result.astype(valid.dtype).mask(nan_mask.isna())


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
    return x[~isnan(x).fillna(False)]


def nanmax(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar:
    r"""Return the pandas maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(isnan(x)).max(skipna=True)


def nanmin(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar:
    r"""Return the pandas minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(isnan(x)).min(skipna=True)


def nanmean(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar:
    r"""Return the pandas mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.mask(isnan(x)).mean(skipna=True)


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
    x = x.mask(isnan(x))
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return x.std(skipna=True, ddof=int(correction))

    estimate = x.std(skipna=True, ddof=0)
    count = x.count()
    dof = count - correction
    return estimate * sqrt(count / dof)
