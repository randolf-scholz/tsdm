r"""Common numerical operations on PyArrow arrays."""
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

import datetime as dt
from collections.abc import Callable, Sequence
from itertools import pairwise
from math import inf, sqrt
from typing import Any, cast, overload

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import Array, ChunkedArray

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
from .data_types import DataTypes, result_type, supports_nan

abs: Callable[[Array], Array] = pc.abs  # ruff: ignore[A001]
where: Callable[[Array, Array | Scalar, Array | Scalar], Array] = pc.if_else
is_null: Callable[[Array], pa.BooleanArray] = pc.is_null
drop_null = Array.drop_null


def _closeness_parts(x: Array, /) -> tuple[Array, Array | None]:
    r"""Convert to float64 and retain any integer rounding error."""
    if x.type not in (pa.int64(), pa.uint64()):
        return x.cast(pa.float64()), None

    high = pc.shift_right(x, pa.scalar(32, type=x.type))
    low = pc.bit_wise_and(x, pa.scalar(0xFFFFFFFF, type=x.type))
    upper = pc.multiply(high.cast(pa.float64()), 2.0**32)
    lower = low.cast(pa.float64())
    rounded = pc.add(upper, lower)
    return rounded, pc.subtract(lower, pc.subtract(rounded, upper))


def isclose(
    x: Array,
    y: Array,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> pa.BooleanArray:
    r"""Compare broadcast values, matching stored nulls and optionally NaNs."""
    _validate_tolerances(rtol=rtol, atol=atol)
    x, y = broadcast_arrays(x, y)

    a, a_error = _closeness_parts(x)
    b, b_error = _closeness_parts(y)
    difference = pc.subtract(a, b)
    if a_error is not None or b_error is not None:
        correction = pc.subtract(
            0.0 if a_error is None else a_error, 0.0 if b_error is None else b_error
        )
        difference = pc.add(difference, correction)
    distance = pc.abs(difference)
    if pa.types.is_decimal(x.type) and pa.types.is_decimal(y.type):
        # Decimal subtraction retains the stored fixed-point difference.
        distance = pc.abs(pc.subtract(x, y)).cast(pa.float64())
    close = pc.less_equal(distance, atol)
    if rtol == inf:
        close = pc.or_(close, pc.not_equal(b, 0))
    elif rtol:
        reference = pc.abs(b)
        relative = pc.less_equal(distance, pc.multiply(reference, rtol))
        # Scale the difference and reference when subtraction overflows.
        xs, ys = pc.multiply(a, 0.25), pc.multiply(b, 0.25)
        scaled = pc.less_equal(
            pc.abs(pc.subtract(xs, ys)),
            pc.multiply(pc.abs(ys), rtol),
        )
        close = pc.or_(close, pc.if_else(pc.is_finite(distance), relative, scaled))

    finite = pc.and_(pc.is_finite(a), pc.is_finite(b))
    close = pc.if_else(finite, close, pc.equal(a, b))
    if equal_nan:
        close = pc.or_(close, pc.and_(pc.is_nan(a), pc.is_nan(b)))
    return pc.fill_null(close, pc.and_(x.is_null(), y.is_null()))


def allclose(
    x: Array,
    y: Array,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> bool:
    r"""Return whether all broadcast values compare close."""
    return pc.all(
        isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan), min_count=0
    ).as_py()


@overload
def isfinite(x: Array, /) -> pa.BooleanArray: ...
@overload
def isfinite(x: ChunkedArray, /) -> ChunkedArray: ...
def isfinite(x: Array | ChunkedArray, /) -> pa.BooleanArray | ChunkedArray:
    r"""Detect finite values while preserving stored nulls."""
    if pa.types.is_floating(x.type):
        return pc.is_finite(x)
    return pc.if_else(pc.is_valid(x), True, None)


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
        return x.is_nan()
    return pc.if_else(x.is_null(), None, False)


def sign[A: (Array, ChunkedArray)](x: A, /) -> A:
    r"""Return the sign, retaining the input dtype for integer arrays."""
    return pc.sign(x).cast(x.type)


def astype(
    x: Array,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Array:
    r"""Cast a CPU array to the requested Arrow type."""
    if not copy or device is not None:
        raise NotImplementedError("PyArrow astype requires copy=True and device=None.")

    return x.cast(dtype, safe=False)


def safe_cast(
    x: Array,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Array:
    r"""Cast to the requested dtype and check that values are preserved."""
    if not copy or device is not None:
        raise NotImplementedError("PyArrow astype requires copy=True and device=None.")

    return generic_safe_cast(
        x,
        x.type,
        dtype,
        copy=copy,
        device=device,
        cast_fn=lambda array, target, **_: array.cast(target, safe=True),
        equal_fn=_equal_values,
        cast_failed=pa.ArrowInvalid,
        cast_unsupported=pa.ArrowNotImplementedError,
        equal_unsupported=pa.ArrowNotImplementedError,
    )


def _equal_values(
    x: Array,
    y: Array,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    # pc.equal returns null for null and compares NaN False.
    same = pc.equal(x, y)  # null for null position

    if equal_nan:
        same = pc.or_(same, pc.and_(isnan(x), isnan(y)))

    same = same.fill_null(pc.and_(x.is_null(), y.is_null()))
    assert same.null_count == 0
    return bool(pc.all(same, min_count=0))


def array_equal(
    x: Array,
    y: Array,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    r"""Compare Arrow arrays, optionally matching NaNs in floating-point arrays.

    Compare null positions separately from NaN positions. Other Arrow types
    use the native equality rules.

    See the [equality table][tsdm.backend2.abstract.ArrayAPI_Checked.array_equal].
    """
    if len(x) != len(y):
        return False

    return generic_array_equal(
        x,
        y,
        x_dtype=x.type,
        y_dtype=y.type,
        equal_nan=equal_nan,
        result_type_fn=result_type,
        cast_fn=safe_cast,
        equal_fn=_equal_values,
    )


def asarray(
    obj: Any,
    /,
    *,
    dtype: DataType | None = None,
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
    dtype: DataType | None = None,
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
    if dtype == DataTypes.bool and fill_value is not None:
        fill_value = bool(fill_value)
    scalar = pa.scalar(fill_value, type=dtype)
    return pa.repeat(scalar, len(x))


def zeros_like(
    x: Array, /, *, dtype: DataType | None = None, device: Device | None = None
) -> Array:
    r"""Create an array of zeros with the original length."""
    return full_like(x, 0, dtype=dtype, device=device)


def ones_like(
    x: Array, /, *, dtype: DataType | None = None, device: Device | None = None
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
            update = pc.or_(update, pc.is_nan(limit))  # also works for scalars
        values = pc.if_else(pc.fill_null(update, fill_value=False), limit, values)

    # A non-singleton array bound broadcasts a scalar input back to an array.
    return cast("Array", values)


def _elementwise_extremum(
    x1: Array | Scalar,
    x2: Array | Scalar,
    /,
    *,
    compare: Callable[[Array, Array], pa.BooleanArray],
    skip_nulls: bool,
    skip_nans: bool,
) -> Array:
    def as_scalar_array(value: Scalar, dtype: DataType, /) -> Array:
        if (
            dtype == pa.null()
            or isinstance(value, pa.Scalar)
            or (isinstance(value, float) and not pa.types.is_floating(dtype))
        ):
            return asarray(value)
        return asarray(value, dtype=dtype)

    match x1, x2:
        case Array(), Array():
            a, b = x1, x2
        case Array(), scalar2:
            a, b = x1, as_scalar_array(scalar2, x1.type)
        case scalar1, Array():
            a, b = as_scalar_array(scalar1, x2.type), x2
        case scalar1, scalar2:
            raise TypeError("At least one operand must be an Arrow array.")

    dtype = result_type(a, b)
    # Promotion can round integers to floats, but must never wrap an integer.
    options = pc.CastOptions(dtype, allow_float_truncate=True)
    left, right = broadcast_arrays(
        pc.cast(a, options=options), pc.cast(b, options=options)
    )
    if dtype == pa.null():
        return left

    take_left = compare(left, right)
    if supports_nan(dtype):
        # IEEE comparisons with a NaN are false. Arrow's OR preserves nulls.
        take_left = pc.or_(take_left, pc.is_nan(right if skip_nans else left))
    result = pc.if_else(take_left, left, right)
    return pc.coalesce(result, left, right) if skip_nulls else result


def maximum(
    x1: Array | Scalar,
    x2: Array | Scalar,
    /,
    *,
    skip_nulls: bool = False,
    skip_nans: bool = False,
) -> Array:
    r"""Return the broadcast element-wise maximum."""
    return _elementwise_extremum(
        x1, x2, compare=pc.greater_equal, skip_nulls=skip_nulls, skip_nans=skip_nans
    )


def minimum(
    x1: Array | Scalar,
    x2: Array | Scalar,
    /,
    *,
    skip_nulls: bool = False,
    skip_nans: bool = False,
) -> Array:
    r"""Return the broadcast element-wise minimum."""
    return _elementwise_extremum(
        x1, x2, compare=pc.less_equal, skip_nulls=skip_nulls, skip_nans=skip_nans
    )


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
