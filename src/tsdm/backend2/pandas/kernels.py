r"""Common numerical operations on pandas series."""
# ruff: file-ignore[FBT003]

__all__ = [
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
    "result_type",
    "safe_cast",
    "shape",
    "split",
    "supports_nan",
    "supports_null",
    "to_list",
    "where",
    "zeros_like",
]

from collections.abc import Sequence
from copy import deepcopy
from itertools import pairwise
from math import sqrt
from operator import ge, gt, le, lt
from typing import Any, cast, overload

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pandas import Index, Series
from pandas.api.extensions import ExtensionDtype
from pandas.api.types import is_object_dtype, is_scalar, pandas_dtype
from pandas.core.dtypes.cast import find_common_type

from tsdm.backend2.abstract import Axis, PyScalar
from tsdm.backend2.common import (
    BroadcastError,
    ShapeError,
    UnsafeCastError,
    _validate_interval_bounds,
    _validate_tabular_reduction,
    generic_array_equal,
    generic_safe_cast,
    map_optional,
)
from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind

from .aliases import (
    Device,
    DType,
    DTypeArg,
    DTypeBackend,
    DTypeBackendArg,
    ScalarType as Scalar,
)
lazy from .arrow.data_types import DataTypes as ArrowDataTypes
lazy from .numpy.data_types import DataTypes as NumPyDataTypes

abs = Series.abs  # ruff: ignore[A001]


DEFAULT_BACKEND = DTypeBackend.ARROW


def _get_dtype_backend(dtype: DType, /) -> DTypeBackend:
    r"""Identify the storage family of an existing dtype."""
    if is_object_dtype(dtype):
        raise DTypeError("pandas object dtype is unsupported.")
    if getattr(dtype, "storage", None) == "pyarrow":
        return DTypeBackend.ARROW
    return DTypeBackend.NUMPY


def _select_backend(dtype_backend: DTypeBackendArg, /) -> DataTypesMeta[DType]:
    if isinstance(dtype_backend, DataTypesMeta):
        return dtype_backend
    match DTypeBackend(dtype_backend):
        case DTypeBackend.ARROW:
            return ArrowDataTypes
        case DTypeBackend.NUMPY:
            return NumPyDataTypes


@overload
def get_dtype(arg: None, /, *, dtype_backend: DTypeBackendArg | None = None) -> None: ...
@overload
def get_dtype(
    arg: Series | DTypeArg, /, *, dtype_backend: DTypeBackendArg | None = None
) -> DType: ...
def get_dtype(
    arg: Series | DTypeArg | None,
    /,
    *,
    dtype_backend: DTypeBackendArg | None = None,
) -> DType | None:
    r"""Resolve a pandas dtype, using the given registry for shorthand names."""
    match arg:
        case None:
            return None
        case Series(dtype=dtype):
            return dtype
        case str(name) if dtype_backend is not None:
            dtypes = _select_backend(dtype_backend)
            if (dtype := dtypes.get(name)) is not None:
                return dtype
            if getattr(dtypes, name, ...) is None:
                raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
        case _:
            pass

    try:
        return pandas_dtype(arg)
    except (TypeError, ValueError) as exc:
        raise DTypeError(f"Could not resolve dtype from {arg!r}.") from exc


_ARROW_KINDS = {
    pa.null().id: Kind.NULL,
    pa.string_view().id: Kind.STRING,
    pa.binary().id: Kind.BYTES,
    pa.binary(1).id: Kind.BYTES,
    pa.large_binary().id: Kind.BYTES,
    pa.binary_view().id: Kind.BYTES,
    pa.date32().id: Kind.EMPTY,
    pa.date64().id: Kind.EMPTY,
}


def _get_kind(dtype: DType, /) -> Kind:
    if isinstance(dtype, pd.StringDtype):
        return Kind.STRING
    if isinstance(dtype, pd.ArrowDtype):
        if (kind := _ARROW_KINDS.get(dtype.pyarrow_dtype.id)) is not None:
            return kind
    try:
        return Kind(dtype.kind)
    except ValueError:
        return Kind.EMPTY


def isdtype(
    dtype: DType,
    kind: DType | str | tuple[DType | str, ...],
    *,
    dtype_backend: DTypeBackendArg,
) -> bool:
    r"""Match dtypes and registry aliases by equality, with named kinds taking precedence."""
    dtype_kind = _get_kind(dtype)
    backend = _select_backend(dtype_backend)

    targets = kind if isinstance(kind, tuple) else (kind,)
    for target in targets:
        if isinstance(target, str):
            try:
                target_kind = Kind(target)  # pyrefly: ignore[bad-argument-type]
            except ValueError:
                if (alias := backend.get(target)) is None:
                    raise
                matches = dtype == alias
            else:
                matches = bool(dtype_kind & target_kind)
        else:
            matches = dtype == target
        if matches:
            return True
    return False


def result_type(*arrays_and_dtypes: Series | DType) -> DType:
    r"""Return the common dtype for operands from a single pandas dtype catalog."""
    dtypes = [get_dtype(dt) for dt in arrays_and_dtypes]
    backends = {_get_dtype_backend(dtype) for dtype in dtypes}

    if len(backends) > 1:
        raise DTypeError(f"Cannot mix pandas dtype catalogs: {dtypes}.")
    kinds = {_get_kind(dtype) for dtype in dtypes} - {Kind.NULL}

    if {Kind.BOOL} < kinds <= {Kind.BOOL, Kind.INT, Kind.UINT, Kind.FLOAT, Kind.COMPLEX}:
        dtypes = [dtype for dtype in dtypes if dtype.kind != "b"]

    result_dtype = find_common_type(dtypes)
    if is_object_dtype(result_dtype):
        raise DTypeError(f"Pandas found no supported common dtype for {dtypes!r}.")
    return result_dtype


def _is_nullable(dtype: DType, /) -> bool:
    r"""Check if the given dtype is nullable."""
    dtype = pandas_dtype(dtype)
    return getattr(dtype, "na_value", None) is pd.NA


def _to_nullable(s: Series, /, *, dtype_backend: DTypeBackend) -> Series:
    r"""Convert a Series to nullable."""
    if isinstance(s.dtype, np.dtype) and s.dtype.kind == "f":
        # Preserve integral-valued floats and the distinction between NaN and null.
        if dtype_backend is DTypeBackend.ARROW:
            return s.astype(pd.ArrowDtype(pa.from_numpy_dtype(s.dtype)))
        if (dtype := _select_backend(dtype_backend).get(s.dtype.name)) is not None:
            return s.astype(dtype)
    return s.convert_dtypes(dtype_backend=dtype_backend.value)


@pd.option_context("future.distinguish_nan_and_na", True)
def astype(
    x: Series, dtype: DType, /, *, copy: bool = True, device: Device | None = None
) -> Series:
    r"""Cast a series while preserving its index and name.

    Cast between Arrow dtypes using PyArrow directly.
    """
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    if (  # fmt
        isinstance(target_dtype := get_dtype(dtype), pd.ArrowDtype)
        and isinstance(values := x.array, pd.arrays.ArrowExtensionArray)
    ):
        casted = values.__arrow_array__().cast(target_dtype.pyarrow_dtype, safe=False)
        result = Series(casted, dtype=target_dtype, index=x.index, name=x.name)
        result.attrs = deepcopy(x.attrs)
        result.flags.allows_duplicate_labels = x.flags.allows_duplicate_labels
        return result

    return x.astype(dtype)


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
def asarray(
    obj: Any,
    /,
    *,
    name: str | None = None,
    index: Index | None = None,
    dtype: DType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
    dtype_backend: DTypeBackend | None = None,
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
        backend = _select_backend(dtype_backend)
        dtype = dtype if dtype is not None else backend.null
    if obj is pd.NaT and dtype is None:
        # pd.NaT: used as NaN value for both datetime and timedelta.
        raise DTypeError(f"Explicit dtype required for singleton '{obj}'.")
    if isinstance(obj, Series) and index is not None:
        obj = Series(obj, dtype=dtype, copy=copy, name=name)
        return broadcast_to(obj, index)
    return Series(obj, dtype=dtype, copy=copy, index=index, name=name)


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


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls while excluding NaNs and NaTs."""
    nan_mask = isnan(x)
    return nan_mask.isna().astype(nan_mask.dtype)


def isnan(x: Series, /) -> Series:
    r"""Detect floating-point NaNs and temporal NaTs while preserving stored nulls."""
    target_dtype = _get_dtype_backend(x.dtype)["bool"]
    if supports_nan(x.dtype):
        return (x != x).astype(target_dtype)

    mask = asarray(False, index=x.index, dtype=target_dtype, name=x.name)
    return mask.mask(x.isna())


def isfinite(x: Series, /) -> Series:
    r"""Detect finite values while preserving stored nulls and index labels."""
    target_dtype = _get_dtype_backend(x.dtype)["bool"]
    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        finite = (
            pc.if_else(pc.is_valid(arrow), True, None)
            if pa.types.is_temporal(arrow.type)
            else pc.is_finite(arrow)
        )
        return asarray(finite, index=x.index, dtype=target_dtype, name=x.name)
    return np.isfinite(x).astype(target_dtype)


def isinf(x: Series, /) -> Series:
    r"""Detect infinities while preserving stored nulls and index labels."""
    if x.dtype.kind not in "fc":
        nulls = is_null(x)
        return nulls.mask(nulls)

    target_dtype = _get_dtype_backend(x.dtype)["bool"]
    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        infinite = (
            pc.is_inf(arrow)
            if pa.types.is_floating(arrow.type)
            else pc.if_else(pc.is_valid(arrow), False, None)
        )
        return asarray(infinite, index=x.index, dtype=target_dtype, name=x.name)
    return np.isinf(x).astype(target_dtype)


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

    dtype_backend = _get_dtype_backend(x.dtype)

    def _parse(arg: Series | Scalar | None) -> Series | None:
        return (
            None if (arg is None or arg is pd.NA)
            else arg if isinstance(arg, Series)
            else asarray(arg, index=x.index, dtype_backend=dtype_backend)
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
