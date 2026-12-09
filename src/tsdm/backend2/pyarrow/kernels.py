r"""Common numerical operations on PyArrow arrays."""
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

import datetime as dt
from collections.abc import Callable, Sequence
from itertools import pairwise
from math import sqrt
from typing import Any, Never, cast, overload

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import Array, ChunkedArray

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

# Arrow converts Python values, including nested values, to scalars of the target dtype.
type Scalar = Any | pa.Scalar | None
type DType = pa.DataType
type Device = Never

type Namespace = ArrayAPI_Extension[
    Array,
    Scalar,
    DType,
    Device,
    ExtendedDataTypes[pa.DataType],
]

type DTypeArg = pa.DataType | str


abs: Callable[[Array], Array] = pc.abs  # ruff: ignore[A001]
where: Callable[[Array, Array | Scalar, Array | Scalar], Array] = pc.if_else
is_null: Callable[[Array], pa.BooleanArray] = pc.is_null
drop_null = Array.drop_null


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Array | DTypeArg | str, /) -> DType: ...
def get_dtype(arg: Array | DTypeArg | str | None, /) -> DType | None:
    r"""Resolve a PyArrow dtype from an array, dtype, or name."""
    match arg:
        case None | pa.DataType():
            return arg
        case Array(type=dtype) | ChunkedArray(type=dtype):
            return dtype
        case str(name):
            if (dtype := _lookup_dtype(data_types, name)) is not None:
                return dtype
            try:
                return pa.type_for_alias(name)
            except ValueError:
                pass
        case _:
            pass
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def supports_null(_dtype: DType, /) -> bool:
    r"""Return true for PyArrow array dtypes."""
    return True


def supports_nan(dtype: DType, /) -> bool:
    r"""Detect floating-point dtypes, accepting Arrow type aliases."""
    if isinstance(dtype, str):
        dtype = pa.type_for_alias(dtype)
    return pa.types.is_floating(dtype)


@overload
def isfinite(x: Array, /) -> pa.BooleanArray: ...
@overload
def isfinite(x: ChunkedArray, /) -> ChunkedArray: ...
def isfinite(x: Array | ChunkedArray, /) -> pa.BooleanArray | ChunkedArray:
    r"""Detect finite values while preserving stored nulls."""
    if pa.types.is_temporal(x.type):
        return pc.if_else(pc.is_valid(x), True, None)
    return pc.is_finite(x)


@overload
def isinf(x: Array, /) -> pa.BooleanArray: ...
@overload
def isinf(x: ChunkedArray, /) -> ChunkedArray: ...
def isinf(x: Array | ChunkedArray, /) -> pa.BooleanArray | ChunkedArray:
    r"""Detect infinities while preserving stored nulls."""
    if pa.types.is_floating(x.type):
        return pc.is_inf(x)
    return pc.if_else(pc.is_valid(x), False, None)


@overload
def isnan(x: Array, /) -> pa.BooleanArray: ...
@overload
def isnan(x: ChunkedArray, /) -> ChunkedArray: ...
def isnan(x: Array | ChunkedArray, /) -> pa.BooleanArray | ChunkedArray:
    r"""Detect NaNs while preserving stored nulls."""
    if supports_nan(x.type):
        return pc.is_nan(x)
    return pc.if_else(pc.is_valid(x), False, None)


def array_equal(x: Array, y: Array, /, *, equal_nan: bool = False) -> bool:
    r"""Compare Arrow arrays, optionally matching NaNs in floating-point arrays.

    Compare null positions separately from NaN positions. Other Arrow types
    use the native equality rules.

    See the [equality table][tsdm.backend2.protocols.ArrayAPI_Extension.array_equal].
    """
    if len(x) != len(y):
        return False

    equal = pc.equal(x, y)
    if equal_nan:
        equal = pc.or_(equal, pc.and_(isnan(x), isnan(y)))
    equal = pc.coalesce(equal, pc.and_(is_null(x), is_null(y)))
    assert equal.null_count == 0
    return pc.all(equal, min_count=0).as_py()


def asarray(
    obj: Any,
    /,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
) -> Array:
    r"""Convert input to an Arrow array, combining any chunks."""
    if copy is not None or device is not None:
        raise NotImplementedError(
            "PyArrow asarray requires copy!=False and device=None."
        )
    return (
        # FIXME: https://github.com/apache/arrow/issues/55985
        # FIXME: https://github.com/apache/arrow/issues/36202
        #   pa.array can silenty truncate data.
        pa.array([obj], type=dtype, from_pandas=False, safe=True)
        if obj is None  # ruff: ignore[SIM101]
        or isinstance(obj, (int, float, complex, str, bytes))
        or isinstance(obj, (dt.date, dt.datetime, dt.time, dt.timedelta))
        or isinstance(obj, pa.Scalar)
        else pa.array(obj, type=dtype, from_pandas=False, safe=True)
    )


def astype(
    x: Array,
    dtype: DType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Array:
    r"""Cast a CPU array to the requested Arrow type."""
    if not copy or device is not None:
        raise NotImplementedError("PyArrow astype requires copy=True and device=None.")
    if not x.is_cpu:
        raise ValueError("PyArrow casting requires a CPU array.")

    if isinstance(dtype, str):
        dtype = pa.type_for_alias(dtype)
    if x.type == dtype:
        return x.copy_to(pa.default_cpu_memory_manager())
    return x.cast(dtype)


def safe_cast(
    x: Array,
    dtype: DType,
    /,
    *,
    same_value: bool = True,
    copy: bool = True,
    device: Device | None = None,
) -> Array:
    r"""Cast to the requested dtype and check that values are preserved."""
    if not copy or device is not None:
        raise NotImplementedError("PyArrow astype requires copy=True and device=None.")

    error = UnsafeCastError(f"Could not safely cast array[{x.type}] to {dtype}.")
    try:
        casted = x.cast(dtype, safe=True)
    except Exception as exc:
        raise error from exc

    if same_value:
        try:
            restored = casted.cast(x.type, safe=True)
        except Exception as exc:
            raise error from exc

        if not array_equal(x, restored, equal_nan=True):
            raise error

    return casted


def broadcast_arrays(*arrays: Array) -> tuple[Array, ...]:
    r"""Broadcast arrays to a common length, preserving each Arrow type."""
    size = _broadcast_length(arrays)
    return tuple(broadcast_to(array, (size,)) for array in arrays)


def broadcast_to(x: Array, /, shape: tuple[int, ...]) -> Array:
    r"""Broadcast an Arrow array to a one-dimensional shape, preserving its type."""
    match shape:
        case [size] if len(x) == size:
            return x

        case [size] if len(x) == 1 and size > 0:
            return pa.repeat(x[0], size)

        case [0] if len(x) == 1:
            return x[:0]

        case _:
            raise BroadcastError(
                f"Cannot broadcast an array of shape {(len(x),)} to {shape}."
            )


def result_type(*arrays_and_dtypes: Array | DType) -> DType:
    r"""Returns the dtype that results from applying type promotion rules."""
    schemas = [pa.schema({"x": get_dtype(arg)}) for arg in arrays_and_dtypes]
    schema = pa.unify_schemas(schemas, promote_options="permissive")
    return schema[0].type


def concat(arrays: Sequence[Array], /, *, axis: int | None = 0) -> Array:
    r"""Concatenate arrays of the same Arrow type in order."""
    if axis != 0:
        raise ValueError(f"PyArrow concat requires axis=0, got {axis!r}.")
    # NOTE: pa.concat(arrays) does not support type promotion...
    tables = [pa.table({"x": arr}) for arr in arrays]
    table = pa.concat_tables(tables, promote_options="permissive")
    return table["x"].combine_chunks()


def item(x: Array, /) -> PyScalar:
    r"""Return the only element of the array as a python scalar."""
    if (size := len(x)) != 1:
        raise ShapeError(f"Expected a single array element, got {size}.")
    return x[0].as_py()


def to_list(x: Array, /) -> list[PyScalar]:
    r"""Return the array values as a python list."""
    return x.to_pylist()


def shape(x: Array, /) -> tuple[int]:
    r"""Return the length of the array as a one-element tuple."""
    return (len(x),)


def split(
    x: Array, indices: Array | list[int], /, *, axis: int | None = 0
) -> tuple[Array, ...]:
    r"""Split an array at the given positions."""
    if axis != 0:
        raise ValueError(f"PyArrow split requires axis=0, got {axis!r}.")
    points = (None, *indices, None)
    return tuple(x[start:stop] for start, stop in pairwise(points))


def masked_replace(x: Array, mask: Array, replacement: Array | Scalar, /) -> Array:
    r"""Replace true mask positions using a lossless cast to the input type."""
    other = asarray(replacement, dtype=x.type)
    other = broadcast_to(other, (len(x),))
    # Note: replace with mask replaces x with null when mask is null
    mask = mask.fill_null(False)
    mask = broadcast_to(mask, (len(x),))
    return pc.replace_with_mask(x, mask, other)


def drop_nan(x: Array, /) -> Array:
    r"""Remove NaNs from a floating-point array, retaining stored nulls."""
    if not pa.types.is_floating(x.type):
        return x
    keep = pc.fill_null(pc.invert(isnan(x)), fill_value=True)
    return x.filter(keep)


def full_like(
    x: Array,
    /,
    fill_value: Scalar | None,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
) -> Array:
    r"""Fill an array with a scalar, retaining its length and default dtype."""
    if device is not None:
        raise NotImplementedError("PyArrow full_like requires device=None.")
    if dtype is None:
        dtype = x.type
    if isinstance(dtype, str):
        dtype = pa.type_for_alias(dtype)
    if isinstance(fill_value, pa.Scalar):
        return pa.repeat(fill_value.cast(dtype), len(x))
    if dtype == data_types.bool and fill_value is not None:
        fill_value = bool(fill_value)
    scalar = pa.scalar(fill_value, type=dtype)
    return pa.repeat(scalar, len(x))


def zeros_like(
    x: Array, /, *, dtype: DType | None = None, device: Device | None = None
) -> Array:
    r"""Create an array of zeros with the original length."""
    return full_like(x, 0, dtype=dtype, device=device)


def ones_like(
    x: Array, /, *, dtype: DType | None = None, device: Device | None = None
) -> Array:
    r"""Create an array of ones with the original length."""
    return full_like(x, 1, dtype=dtype, device=device)


def clip(
    x: Array,
    /,
    min: Array | Scalar | None = None,  # ruff: ignore[A002]
    max: Array | Scalar | None = None,  # ruff: ignore[A002]
) -> Array:
    r"""Clamp an array to broadcastable bounds."""
    # convert to scalar for broadcasting if necessary
    values: Array | pa.Scalar = (
        x[0]
        if len(x) == 1
        and (
            (isinstance(min, Array) and len(min) != 1)
            or (isinstance(max, Array) and len(max) != 1)
        )
        else x
    )
    is_floating = pa.types.is_floating(x.type)

    for bound, compare in ((min, pc.less), (max, pc.greater)):
        if bound is None:
            continue
        match bound:
            case Array() if len(bound) == 1:
                limit = bound[0]
            case Array():
                limit = bound
            case pa.Scalar():
                limit = bound.cast(x.type)
            case _:
                limit = pa.scalar(bound, type=x.type)

        update = compare(values, limit)
        if is_floating:
            update = pc.or_(update, pc.is_nan(limit))
        values = pc.if_else(pc.fill_null(update, fill_value=False), limit, values)

    # A non-singleton array bound broadcasts a scalar input back to an array.
    return cast("Array", values)


def _nan_mask(x: Array | pa.Scalar, /) -> pa.BooleanArray | pa.BooleanScalar:
    return pc.and_not(pc.is_null(x, nan_is_null=True), pc.is_null(x))


def _interval_mask(
    x: Array,
    /,
    min: Array | Scalar | None,  # ruff: ignore[A002]
    max: Array | Scalar | None,  # ruff: ignore[A002]
    *,
    above: Array | Scalar | None,
    below: Array | Scalar | None,
    inside: bool,
) -> pa.BooleanArray:
    _validate_interval_bounds(min=min, max=max, above=above, below=below)

    # Arrow broadcasts scalars, so unbox singleton arrays before comparing.
    values = x[0] if len(x) == 1 else x
    has_nan = _nan_mask(values)
    valid = pa.scalar(True, type=pa.bool_())

    for bound, compare in (
        (min, pc.greater_equal),
        (max, pc.less_equal),
        (above, pc.greater),
        (below, pc.less),
    ):
        if bound is None:
            continue

        limits = asarray(bound)
        limit = limits[0] if len(limits) == 1 else limits
        has_nan = pc.or_(has_nan, _nan_mask(limit))

        # Null bounds leave that side unbounded. Restore input nulls below.
        matches = compare(values, limit)
        valid = pc.and_(valid, pc.fill_null(matches, fill_value=True))

    result = pc.and_not(valid if inside else pc.invert(valid), has_nan)
    mask = pc.if_else(pc.is_valid(values), result, None)
    return cast("pa.BooleanArray", asarray(mask))


def between(
    x: Array,
    /,
    min: Array | Scalar | None = None,  # ruff: ignore[A002]
    max: Array | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: Array | Scalar | None = None,
    below: Array | Scalar | None = None,
) -> pa.BooleanArray:
    r"""Return a boolean mask of present values inside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=True)


def outside(
    x: Array,
    /,
    min: Array | Scalar | None = None,  # ruff: ignore[A002]
    max: Array | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: Array | Scalar | None = None,
    below: Array | Scalar | None = None,
) -> pa.BooleanArray:
    r"""Return a boolean mask of present values outside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=False)


def select_outliers(
    x: Array,
    /,
    *,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> pa.BooleanArray:
    r"""Select values outside the supplied scalar bounds."""
    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
        greater=pc.greater,
    )
    outliers = zeros_like(x, dtype=pa.bool_())
    for bound, compare in (
        (lower_bound, pc.less if lower_inclusive else pc.less_equal),
        (upper_bound, pc.greater if upper_inclusive else pc.greater_equal),
    ):
        if bound is not None:
            outliers = pc.or_(outliers, compare(x, bound))
    return pc.fill_null(outliers, fill_value=False)


def remove_outliers(
    x: Array,
    /,
    *,
    drop: bool = True,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> Array:
    r"""Filter outliers from an array or replace them with nulls."""
    if not isinstance(x, Array):
        raise TypeError(f"Expected a PyArrow Array, got {type(x)}.")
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
        return x.filter(pc.invert(outliers))
    keep = where(outliers, None, pa.scalar(value=True))
    return x.filter(keep, null_selection_behavior="emit_null")


def nanmax(x: Array, /, *, axis: Axis = None, keepdims: bool = False) -> pa.Scalar:
    r"""Return the Arrow maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(isnan(x), None, x)
    return pc.max(x, skip_nulls=True).as_py()


def nanmin(x: Array, /, *, axis: Axis = None, keepdims: bool = False) -> pa.Scalar:
    r"""Return the Arrow minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(isnan(x), None, x)
    return pc.min(x, skip_nulls=True).as_py()


def nanmean(x: Array, /, *, axis: Axis = None, keepdims: bool = False) -> pa.Scalar:
    r"""Return the Arrow mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(isnan(x), None, x)
    return pc.mean(x, skip_nulls=True).as_py()


def nanstd(
    x: Array,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: bool = False,
) -> pa.Scalar:
    r"""Return the Arrow standard deviation, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(isnan(x), None, x)
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return pc.stddev(x, skip_nulls=True, ddof=int(correction))

    # float ddof not supported. Instead, compute the
    # max-likelihood estimate (ddof=0) and rescale it
    estimate = pc.stddev(x, skip_nulls=True, ddof=0)
    count = len(x) - x.null_count
    dof = count - correction
    scale = pa.scalar(sqrt(count / dof), type=estimate.type)
    return pc.multiply(estimate, scale).as_py()
