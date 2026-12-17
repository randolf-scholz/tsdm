r"""Common numerical operations on pandas series."""
# ruff: file-ignore[FBT003]

__all__ = [
    "abs",
    "allclose",
    "between",
    "clip",
    "concat",
    "drop_nan",
    "drop_null",
    "full_like",
    "isclose",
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
    "shape",
    "split",
    "to_list",
    "where",
    "zeros_like",
]

from collections.abc import Callable, Sequence
from itertools import pairwise
from math import inf, sqrt
from operator import ge, gt, le, lt
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray
from pandas import Series
from pandas.api.types import pandas_dtype
from pandas.core.dtypes.common import is_object_dtype
from pandas.core.dtypes.dtypes import BaseMaskedDtype

from tsdm.backend2.abstract import Axis, PyScalar
from tsdm.backend2.common import (
    ShapeError,
    UnsafeCastError,
    _validate_interval_bounds,
    _validate_tabular_reduction,
    _validate_tolerances,
    map_optional,
)
from tsdm.backend2.dtypes import DataTypesMeta, DTypeError

from .aliases import (
    DataType,
    DeviceType as Device,
    DTypeBackend,
    ScalarType as Scalar,
)
from .common import (
    asarray,
    astype,
    broadcast_arrays,
    broadcast_to,
    is_null,
    isnan,
    result_type,
    supports_nan,
    supports_null,
)
lazy from .numpy import DataTypes as NumpyTypes
lazy from .numpy_nullable import DataTypes as NullableNumpyTypes
lazy from .pyarrow import DataTypes as ArrowTypes

abs = Series.abs  # ruff: ignore[A001]


def _select_dtype_backend(
    arg: Series | DataType, /
) -> type[ArrowTypes | NullableNumpyTypes | NumpyTypes]:
    if isinstance(arg, str):
        match DTypeBackend(arg):
            case DTypeBackend.ARROW:
                return ArrowTypes
            case DTypeBackend.NUMPY:
                return NullableNumpyTypes

    dtype = arg.dtype if isinstance(arg, Series) else arg

    if isinstance(dtype, BaseMaskedDtype):
        return NullableNumpyTypes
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


def _numeric_buffer(x: Series, /) -> tuple[NDArray, NDArray[np.bool_]]:
    dtype = x.dtype
    if isinstance(dtype, np.dtype):
        return x.to_numpy(), np.zeros(len(x), dtype=np.bool_)

    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        if pa.types.is_decimal(arrow.type) or pa.types.is_null(arrow.type):
            return pc.cast(arrow, pa.float64()).to_numpy(), x.isna().to_numpy()

    buffer = x.to_numpy(
        dtype=dtype.numpy_dtype, na_value=False if dtype.kind == "b" else 0
    )
    return buffer, x.isna().to_numpy()


def isclose(
    x: Series,
    y: Series,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> Series:
    r"""Compare label-aligned values, matching stored nulls and optionally NaNs."""
    _validate_tolerances(rtol=rtol, atol=atol)
    x, y = broadcast_arrays(x, y)
    x_values, x_null = _numeric_buffer(x)
    y_values, y_null = _numeric_buffer(y)
    numeric_dtype = np.result_type(x_values.dtype, y_values.dtype, np.float64)
    if any(
        values.dtype.kind in "iu" and values.itemsize == 8
        for values in (x_values, y_values)
    ):
        numeric_dtype = np.result_type(numeric_dtype, np.longdouble)
    a = x_values.astype(numeric_dtype, copy=False)
    b = y_values.astype(numeric_dtype, copy=False)

    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        finite = np.isfinite(a) & np.isfinite(b)
        distance = np.abs(a - b)
        if (
            isinstance(x.dtype, pd.ArrowDtype)
            and isinstance(y.dtype, pd.ArrowDtype)
            and pa.types.is_decimal(x.dtype.pyarrow_dtype)
            and pa.types.is_decimal(y.dtype.pyarrow_dtype)
        ):
            distance = (x - y).abs().astype(pd.ArrowDtype(pa.float64())).to_numpy()
        close = distance <= atol
        if rtol == inf:
            close = close | (b != 0)
        elif rtol:
            reference = np.abs(b)
            relative = distance <= rtol * reference
            overflow = finite & (np.isinf(distance) | np.isinf(reference))
            if overflow.any():
                lhs, rhs = a[overflow] * 0.25, b[overflow] * 0.25
                relative[overflow] = np.abs(lhs - rhs) <= rtol * np.abs(rhs)
            close = close | relative

    close = (~finite & (a == b)) | (finite & close)
    if equal_nan:
        close = close | (np.isnan(a) & np.isnan(b))
    close = np.where(x_null | y_null, x_null & y_null, close)
    dtype = (
        ArrowTypes.bool
        if isinstance(x.dtype, pd.ArrowDtype)
        else NullableNumpyTypes.bool
    )
    return Series(close, index=x.index, dtype=dtype, name=x.name)


def allclose(
    x: Series,
    y: Series,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> bool:
    r"""Return whether all label-aligned values compare close."""
    return bool(isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan).all())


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
    dtype: DataType | None = None,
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
    dtype: DataType | None = None,
    device: Device | None = None,
    name: str | None = None,
) -> Series:
    r"""Create a series of zeros with the original index."""
    return full_like(x, 0, dtype=dtype, device=device, name=name)


def ones_like(
    x: Series,
    /,
    *,
    dtype: DataType | None = None,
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
def _elementwise_extremum(
    x1: Series | Scalar,
    x2: Series | Scalar,
    /,
    *,
    compare: Callable[[Series, Series], Series],
    skip_nulls: bool,
    skip_nans: bool,
) -> Series:
    reference = x1 if isinstance(x1, Series) else x2
    if not isinstance(reference, Series):
        raise TypeError("At least one operand must be a Series.")
    if skip_nulls and any(value is None or value is pd.NA for value in (x1, x2)):
        return reference

    backend = cast("DataTypesMeta[DataType]", _select_dtype_backend(reference))
    null_dtype = backend.get("null")

    def as_operand(value: Series | Scalar, /) -> Series:
        if isinstance(value, Series):
            return value

        dtype = reference.dtype
        if value is not None and value is not pd.NA:
            promoted = (
                np.result_type(value)
                if null_dtype is not None and dtype == null_dtype
                else np.result_type(getattr(dtype, "numpy_dtype", dtype), value)
            )
            dtype = backend[promoted.name]
        return asarray(
            value,
            dtype=dtype,
            index=reference.index,
            name=reference.name,
            dtype_backend=backend,
        )

    a, b = as_operand(x1), as_operand(x2)
    dtype = result_type(a, b, dtype_backend=backend)
    left, right = broadcast_arrays(
        astype(a, dtype, dtype_backend=backend),
        astype(b, dtype, dtype_backend=backend),
    )
    name = left.name if left.name == right.name else None
    if null_dtype is not None and dtype == null_dtype:
        return left.rename(name)

    take_left = compare(left, right).fillna(False)
    if supports_nan(dtype):
        # IEEE comparisons with a NaN are false. Select the non-NaN or NaN side.
        take_left = take_left | isnan(right if skip_nans else left).fillna(False)

    if supports_null(dtype):
        left_null, right_null = left.isna(), right.isna()
        take_left = (
            (take_left & ~left_null) | right_null
            if skip_nulls
            else (take_left | left_null) & ~right_null
        )

    return left.where(take_left, right).rename(name)


def maximum(
    x1: Series | Scalar,
    x2: Series | Scalar,
    /,
    *,
    skip_nulls: bool = False,
    skip_nans: bool = False,
) -> Series:
    r"""Return the label-aligned element-wise maximum."""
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
    r"""Return the label-aligned element-wise minimum."""
    return _elementwise_extremum(
        x1, x2, compare=le, skip_nulls=skip_nulls, skip_nans=skip_nans
    )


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
        if not supports_null(branch.dtype):
            raise TypeError("@TODO")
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
