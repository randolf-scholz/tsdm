r"""Common numerical operations on PyArrow arrays."""

__all__ = [
    # types
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    # namespace
    "data_types",
    # kernels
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


from builtins import bool as boolean
from collections.abc import Callable, Sequence
from itertools import chain, pairwise
from math import sqrt
from typing import Any, Never, cast

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import Array

from . import _pyarrow_dtypes as data_types
from ._pyarrow_dtypes import *  # ruff: ignore[F403]
from .protocols import Axis, SeriesNamespace
from .universal import _validate_outlier_bounds, _validate_tabular_reduction

__all__ += ["abs"]
__all__ += data_types.__all__

# Arrow converts Python values, including nested values, to scalars of the target dtype.
type Scalar = Any
type DType = pa.DataType | str
type Device = Never
type Namespace = SeriesNamespace[Array, pa.Scalar, DType, Device, Scalar]


abs: Callable[[Array], Array] = pc.abs  # ruff: ignore[A001]
where: Callable[[Array, Array | Scalar | None, Array | Scalar | None], Array] = (
    pc.if_else
)
is_nan: Callable[[Array], pa.BooleanArray] = pc.is_nan
is_null: Callable[[Array], pa.BooleanArray] = pc.is_null
drop_null = Array.drop_null


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))


def __dir__() -> list[str]:
    return __all__


def astype(
    x: Array,
    dtype: DType,
    /,
    *,
    copy: boolean = True,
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


def concat(arrays: Sequence[Array], /, *, axis: int | None = 0) -> Array:
    r"""Concatenate arrays of the same Arrow type in order."""
    if axis != 0:
        raise ValueError(f"PyArrow concat requires axis=0, got {axis!r}.")
    return pa.concat_arrays(arrays)


def split(
    x: Array, indices: Array | list[int], /, *, axis: int | None = 0
) -> list[Array]:
    r"""Split an array at the given positions."""
    if axis != 0:
        raise ValueError(f"PyArrow split requires axis=0, got {axis!r}.")
    if isinstance(indices, Array):
        indices = indices.to_pylist()
    points = chain((0,), indices, (len(x),))
    return [x[start:stop] for start, stop in pairwise(points)]


def drop_nan(x: Array, /) -> Array:
    r"""Remove NaNs from a floating-point array, retaining stored nulls."""
    if not pa.types.is_floating(x.type):
        return x
    keep = pc.fill_null(pc.invert(is_nan(x)), fill_value=True)
    return x.filter(keep)


def full_like(
    x: Array,
    fill_value: Scalar | None,
    /,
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
        fill_value = boolean(fill_value)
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
        values = pc.if_else(update, limit, values)

    # A non-singleton array bound broadcasts a scalar input back to an array.
    return cast("Array", values)


def remove_outliers(
    x: Array,
    /,
    *,
    drop: boolean = True,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: boolean | None,
    upper_inclusive: boolean | None,
) -> Array:
    r"""Filter outliers from an array or replace them with nulls."""
    if not isinstance(x, Array):
        raise TypeError(f"Expected a PyArrow Array, got {type(x)}.")
    if lower_bound is None and upper_bound is None:
        return x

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
    outliers = pc.fill_null(outliers, fill_value=False)
    if drop:
        return x.filter(pc.invert(outliers))
    keep = where(outliers, None, pa.scalar(value=True))
    return x.filter(keep, null_selection_behavior="emit_null")


def array_equal(x: Array, y: Array, /, *, equal_nan: boolean = False) -> boolean:
    r"""Compare Arrow arrays, optionally matching NaNs in floating-point arrays.

    Compare null positions separately from NaN positions. Other Arrow types
    use the native equality rules.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.equals(y):
        return True
    if not equal_nan or x.type != y.type or not pa.types.is_floating(x.type):
        return False

    x_nan, y_nan = pc.is_nan(x), pc.is_nan(y)
    x_val, y_val = pc.if_else(x_nan, None, x), pc.if_else(y_nan, None, y)
    return x_val.equals(y_val) and x_nan.equals(y_nan)


def nanmax(x: Array, /, *, axis: Axis = None, keepdims: boolean = False) -> pa.Scalar:
    r"""Return the Arrow maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(x.is_nan(), None, x)
    return pc.max(x, skip_nulls=True)


def nanmin(x: Array, /, *, axis: Axis = None, keepdims: boolean = False) -> pa.Scalar:
    r"""Return the Arrow minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(x.is_nan(), None, x)
    return pc.min(x, skip_nulls=True)


def nanmean(x: Array, /, *, axis: Axis = None, keepdims: boolean = False) -> pa.Scalar:
    r"""Return the Arrow mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(x.is_nan(), None, x)
    return pc.mean(x, skip_nulls=True)


def nanstd(
    x: Array,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: boolean = False,
) -> pa.Scalar:
    r"""Return the Arrow standard deviation, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = pc.if_else(x.is_nan(), None, x)
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return pc.stddev(x, skip_nulls=True, ddof=int(correction))

    # float ddof not supported. Instead, compute the
    # max-likelihood estimate (ddof=0) and rescale it
    estimate = pc.stddev(x, skip_nulls=True, ddof=0)
    count = len(x) - x.null_count
    dof = count - correction
    scale = pa.scalar(sqrt(count / dof), type=estimate.type)
    return pc.multiply(estimate, scale)
