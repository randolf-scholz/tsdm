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
from functools import reduce
from itertools import pairwise
from math import sqrt
from operator import ge, gt, le, lt, or_
from typing import Any, Never, cast, overload
from warnings import deprecated

import numpy as np
import pandas as pd
from pandas import Index, Series
from pandas.api.extensions import ExtensionDtype
from pandas.api.types import is_object_dtype, pandas_dtype
from pandas.api.typing import NaTType, NAType
from pandas.api.typing.aliases import (
    Dtype as PandasDtypeArg,
    DtypeObj as PandasDtype,
    Scalar as PandasScalarType,
)
from pandas.core.dtypes.cast import find_common_type

from tsdm.backend2.common import (
    BroadcastError,
    DTypeError,
    ShapeError,
    UnsafeCastError,
    _validate_interval_bounds,
    _validate_outlier_bounds,
    _validate_tabular_reduction,
    map_optional,
)
from tsdm.backend2.protocols import (
    ArrayAPI_Extension,
    Axis,
    ExtendedDataTypes,
    PyScalar,
)
lazy from tsdm.backend2.pyarrow.kernels import (
    isfinite as arrow_isfinite,
    isinf as arrow_isinf,
)

from . import data_types_arrow, data_types_numpy

type Scalar = PandasScalarType | NAType | NaTType | None
type DType = PandasDtype
type Device = Never

type Namespace = ArrayAPI_Extension[
    Series,
    Scalar,
    DType,
    Device,
    ExtendedDataTypes[DType],
]


type DTypeArg = PandasDtypeArg


abs = Series.abs  # ruff: ignore[A001]


def _get_dtypes(dtype: DType, /) -> ExtendedDataTypes[DType]:
    r"""Return the dtype catalog for a pandas storage family."""
    if is_object_dtype(dtype):
        raise DTypeError("pandas Series with object dtype are unsupported.")
    if getattr(dtype, "storage", None) == "pyarrow":
        return data_types_arrow
    return data_types_numpy


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Series | DTypeArg | str, /) -> DType: ...
def get_dtype(arg: Series | DTypeArg | str | None, /) -> DType | None:
    r"""Resolve a pandas dtype from a series, dtype specification, or native name."""
    match arg:
        case None:
            return None
        case Series():
            return arg.dtype
        case _:
            try:
                return pandas_dtype(arg)
            except (TypeError, ValueError) as exc:
                raise DTypeError(f"Could not resolve dtype from {arg!r}.") from exc


def _is_nullable(dtype: DType, /) -> bool:
    r"""Check if the given dtype is nullable."""
    dtype = pandas_dtype(dtype)
    return getattr(dtype, "na_value", None) is pd.NA


def _to_nullable(s: Series, /) -> Series:
    r"""Convert a Series to nullable."""
    if _is_nullable(s.dtype):
        return s
    return s if _is_nullable(s.dtype) else s.convert_dtypes(dtype_backend="pyarrow")


def array_equal(x: Series, y: Series, /, *, equal_nan: bool = False) -> bool:
    r"""Compare series indexes, dtypes, and values, optionally matching NaNs and NaTs.

    Compare NaN and NaT positions separately, then compare the remaining values
    with pandas' native null-aware equality.

    See the [equality table][tsdm.backend2.protocols.ArrayAPI_Extension.array_equal].
    """
    # NOTE: pd.Series.equals always compares both NaN as equal and Null as equal
    if not x.index.equals(y.index):
        return False

    x_mask, y_mask = ~isnan(x).fillna(False), ~isnan(y).fillna(False)
    return (
        x_mask.equals(y_mask)
        and (equal_nan or bool(x_mask.all()))
        and x[x_mask].equals(y[y_mask])
    )


@pd.option_context("future.distinguish_nan_and_na", True)
def asarray(
    obj: Any,
    /,
    *,
    name: str | None = None,
    index: Index | None = None,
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
        # None: pandas creates zero element series
        obj = pd.NA
        # pd.NA: pandas has no storage agnostic "null" dtype.
        dtype = dtype if dtype is not None else data_types_arrow.null
    if obj is pd.NaT and dtype is None:
        # pd.NaT: used as NaN value for both datetime and timedelta.
        raise DTypeError(f"Explicit dtype required for singleton '{obj}'.")
    if isinstance(obj, Series) and index is not None:
        obj = Series(obj, dtype=dtype, copy=copy, name=name)
        return broadcast_to(obj, index)
    return Series(obj, dtype=dtype, copy=copy, index=index, name=name)


@pd.option_context("future.distinguish_nan_and_na", True)
def astype(
    x: Series, dtype: DType, /, *, copy: bool = True, device: Device | None = None
) -> Series:
    r"""Cast a series while preserving its index and name."""
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    return x.astype(dtype)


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
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    error = UnsafeCastError(f"Could not safely cast array[{x.dtype}] to {dtype}.")
    try:
        casted = x.astype(dtype)
    except Exception as exc:
        raise error from exc

    if same_value:
        try:
            restored = casted.astype(x.dtype)
        except Exception as exc:
            raise error from exc

        if not array_equal(x, restored, equal_nan=True):
            raise error

    return casted


def _assert_broadcastable(x: Series, index: Index):
    if not x.index.is_unique:
        raise BroadcastError(
            "Cannot broadcast a series with ambiguous duplicate labels."
        )
    # Every source row must be represented, even if the target repeats some labels.
    positions = set(x.index.get_indexer(index))
    if len(positions - {-1}) != len(x):
        raise BroadcastError("Cannot broadcast to series with missing indices.")
    if -1 in positions and not supports_null(x.dtype):
        msg = f"Cannot broadcast Series[{x.dtype}]: dtype does not support nulls."
        if supports_nan(x.dtype):
            msg += f"\nNote: {x.dtype} supports NaN / NaT, but not nulls."
        raise DTypeError(msg)


def broadcast_to(x: Series, /, shape: tuple[int, ...] | Index) -> Series:
    r"""Broadcast a series to a target index or one-dimensional shape.

    An explicit index aligns every series by label, including singletons.
    The target must include every source label and may repeat labels. New
    labels receive nulls if the dtype supports them. Reindexing requires a
    unique source index.

    A shape tuple with the current length preserves the original index. A
    singleton broadcast to a larger length repeats its value and index label.
    A singleton broadcast to `(0,)` becomes empty.
    """
    match shape:
        case Index() as index:
            pass

        case [size] if len(x) == size:
            return x

        case [size] if len(x) == 1 and size > 0:
            return x.repeat(size)

        case [0] if len(x) == 1:
            return x.iloc[:0]

        case _:
            raise BroadcastError(f"Cannot broadcast a series<{x.shape}> to {shape}.")

    match x:
        # indices identical
        case expanded if x.index is index:
            pass

        # Replace equivalent indexes and preserve the type of an empty target.
        case _ if x.index.equals(index):
            expanded = x.set_axis(index)

        # reindex to target index, inserting nulls as needed
        case _:
            _assert_broadcastable(x, index)
            expanded = x.reindex(index)

    return expanded


def broadcast_arrays[*Ts](*series: *Ts) -> tuple[*Ts]:
    r"""Broadcast series to the index of the first longest series.

    Align all series by label, including singletons, while preserving each
    dtype. Fill absent labels with nulls when the dtype supports them.

    Raises:
        BroadcastError: If a series has labels outside the shared index, a series
            with duplicate labels needs reindexing, or an empty series is paired
            with a nonempty series.
        DTypeError: If filling absent labels requires an unsupported null.
    """
    series = cast("tuple[Series, ...]", series)  # TODO: upper bound on TypeVarTuple
    empty_flags = {a.empty for a in series if len(a) != 1} or {False}
    if len(empty_flags) != 1:
        raise BroadcastError(
            "Cannot broadcast an empty series with a series of length greater than one."
        )
    [has_empty] = empty_flags
    select = min if has_empty else max
    index = select((a.index for a in series), key=len, default=())
    return tuple(broadcast_to(a, index) for a in series)


def result_type(*arrays_and_dtypes: Series | DType) -> DType:
    r"""Returns the dtype that results from applying type promotion rules."""
    return find_common_type([get_dtype(dt) for dt in arrays_and_dtypes])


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

    def _parse(arg: Series | Scalar | None) -> Series | None:
        return (
            None if (arg is None or arg is pd.NA)
            else arg if isinstance(arg, Series)
            else asarray(arg, index=x.index)
        )  # fmt: skip

    values, lower, upper = map_optional(broadcast_arrays, x, _parse(min), _parse(max))

    for limit, compare in [(lower, lt), (upper, gt)]:
        if limit is None:
            continue

        update = compare(values, limit).fillna(False)
        if supports_nan(limit.dtype):
            update = update | isnan(limit).fillna(False)
        values = values.mask(update & values.notna(), limit)
    return values


def where(cond: Series, yes: Series | Scalar, no: Series | Scalar, /) -> Series:
    r"""Select `yes` for true, `no` for false, and a missing value for a null condition.

    The result takes its index and order from `cond`. Look up Series branches
    by label and broadcast scalar branches. A missing label in the selected
    branch produces a missing value. Use the common name of the Series
    branches, or `None` if their names differ or both branches are scalars.
    """
    match yes, no:
        case Series(), Series():
            left = _to_nullable(yes).reindex(cond.index)
            right = _to_nullable(no).reindex(cond.index)
            values = pd.concat([left, right])

            # select from the second half where cond is False
            n = len(cond)
            offsets = n * (~cond).fillna(False).astype(int)
            indices = np.arange(n) + offsets

            # Propagate missing conditions.
            return values.iloc[indices].mask(cond.isna())

        case Series(), scalar:
            left = _to_nullable(yes).reindex(cond.index)
            return left.where(cond, scalar).mask(cond.isna())

        case scalar, Series():
            right = _to_nullable(no).reindex(cond.index)
            return right.where(~cond, scalar).mask(cond.isna())

        case _:  # all Null
            left = asarray(yes, index=cond.index)
            right = asarray(no, index=cond.index)
            return where(cond, left, right)


@pd.option_context("future.distinguish_nan_and_na", True)
def masked_replace(x: Series, mask: Series, replacement: Series | Scalar, /) -> Series:
    r"""Replace masked elements by position, preserving the index and dtype."""
    other = asarray(replacement, index=x.index, dtype=x.dtype)
    other = broadcast_to(other, x.index)
    # mask: null=keep, true=replace, false=keep
    # where:           true=keep, false=replace
    keep = broadcast_to(~mask.fillna(False), x.index)
    return x.where(keep, other)


def supports_null(dtype: DType | str, /) -> bool:
    r"""Detect dtypes that can represent a pandas null without promotion."""
    dtype = pandas_dtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return True
    if isinstance(dtype, pd.SparseDtype):
        return dtype.kind not in "fcmM" and bool(pd.isna(dtype.fill_value))
    return (
        isinstance(dtype, ExtensionDtype)
        and not isinstance(dtype, pd.PeriodDtype)
        and dtype.kind not in "mM"
        and dtype._can_hold_na  # noqa: SLF001
    )


def supports_nan(dtype: DType | str, /) -> bool:
    r"""Detect numeric NaNs and native temporal NaTs in pandas dtypes."""
    dtype = pandas_dtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.kind == "f"
    return dtype.kind in "fcmM" or isinstance(dtype, pd.PeriodDtype)


def isnan(x: Series, /) -> Series:
    r"""Detect floating-point NaNs and temporal NaTs while preserving stored nulls."""
    dtype = _get_dtypes(x.dtype).bool
    if supports_nan(x.dtype):
        return (x != x).astype(dtype)

    mask = asarray(False, index=x.index, dtype=dtype, name=x.name)
    return mask.mask(x.isna())


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls while excluding NaNs and NaTs."""
    nan_mask = isnan(x)
    return nan_mask.isna().astype(nan_mask.dtype)


def isfinite(x: Series, /) -> Series:
    r"""Detect finite values while preserving stored nulls and index labels."""
    dtype = _get_dtypes(x.dtype).bool
    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        finite = arrow_isfinite(values.__arrow_array__())
        return asarray(finite, index=x.index, dtype=dtype, name=x.name)
    finite = x.notna() if isinstance(x.dtype, pd.PeriodDtype) else np.isfinite(x)
    return finite.astype(dtype)


def isinf(x: Series, /) -> Series:
    r"""Detect infinities while preserving stored nulls and index labels."""
    if x.dtype.kind not in "fc":
        nulls = is_null(x)
        return nulls.mask(nulls)

    dtype = _get_dtypes(x.dtype).bool
    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        infinite = arrow_isinf(values.__arrow_array__())
        return asarray(infinite, index=x.index, dtype=dtype, name=x.name)
    return np.isinf(x).astype(dtype)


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

    def _parse(arg: Series | Scalar | None) -> Series | None:
        return (
            None if (arg is None or arg is pd.NA)
            else arg if isinstance(arg, Series)
            else asarray(arg, index=x.index)
        )  # fmt: skip

    # convert scalars to series aligned with x
    parsed = tuple(_parse(z) for z in (x, min, max, above, below))

    # broadcast the bounds
    values, lower, upper, above, below = map_optional(broadcast_arrays, *parsed)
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
        raise DTypeError("remove_outliers requires a non-object dtype.")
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
