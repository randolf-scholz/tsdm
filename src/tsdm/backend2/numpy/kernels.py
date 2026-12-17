r"""NumPy Array API namespace with TSDM extensions."""

__all__ = [
    "allclose",
    "array_equal",
    "between",
    "drop_nan",
    "drop_null",
    "is_null",
    "isclose",
    "item",
    "masked_replace",
    "nanmax",  # thin wrapper that always returns NDArray
    "nanmean",  # thin wrapper that always returns NDArray
    "nanmin",  # thin wrapper that always returns NDArray
    "nanstd",  # thin wrapper that always returns NDArray
    "outside",
    "safe_cast",
    "split",
    "to_list",
]

from collections.abc import Sequence
from math import inf
from operator import ge, gt, le, lt
from typing import Any, SupportsIndex

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.abstract import Axis, PyScalar
from tsdm.backend2.common import (
    ShapeError,
    UnsafeCastError,
    _validate_interval_bounds,
    _validate_tolerances,
    generic_array_equal,
)

from .aliases import (
    DataType,
    DeviceType as Device,
    ScalarType as Scalar,
)
from .data_types import result_type


def isclose(
    x: NDArray,
    y: NDArray,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> NDArray[np.bool_]:
    r"""Compare broadcast values using the larger of the two tolerances."""
    _validate_tolerances(rtol=rtol, atol=atol)
    x, y = np.broadcast_arrays(x, y)

    dtype = np.result_type(x.dtype, y.dtype, np.float64)
    if any(a.dtype.kind in "iu" and a.itemsize == 8 for a in (x, y)):
        # The extended significand holds every signed or unsigned 64-bit integer.
        dtype = np.result_type(dtype, np.longdouble)
    x, y = x.astype(dtype, copy=False), y.astype(dtype, copy=False)

    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        finite = np.isfinite(x) & np.isfinite(y)
        distance = np.abs(x - y)
        close = distance <= atol
        if rtol == inf:
            close = close | (y != 0)
        elif rtol:
            reference = np.abs(y)
            relative = distance <= rtol * reference
            overflow = finite & (np.isinf(distance) | np.isinf(reference))
            if np.any(overflow):
                # Scale both magnitudes before performing overflow-prone arithmetic.
                xs, ys = x[overflow] * 0.25, y[overflow] * 0.25
                relative = np.asarray(relative)
                relative[overflow] = np.abs(xs - ys) <= rtol * np.abs(ys)
            close = close | relative

    close = (x == y) | (finite & close)
    if equal_nan:
        close = close | (np.isnan(x) & np.isnan(y))
    return np.asarray(close)


def allclose(
    x: NDArray,
    y: NDArray,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> bool:
    r"""Return whether all broadcast values compare close."""
    return bool(isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan).all())


def safe_cast(
    x: NDArray,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> NDArray:
    r"""Cast to the requested dtype and check that values are preserved."""
    if device is not None:
        raise NotImplementedError("NumPy safe_cast requires device=None.")

    try:
        casted = x.astype(dtype, copy=copy, casting="same_value")
    except (ValueError, TypeError) as exc:
        raise UnsafeCastError(f"Failed to cast ndarray[{x.dtype}] to {dtype}.") from exc

    return casted


def array_equal(
    x: NDArray,
    y: NDArray,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    if x.shape != y.shape:
        return False

    return generic_array_equal(
        x,
        y,
        x_dtype=x.dtype,
        y_dtype=y.dtype,
        equal_nan=equal_nan,
        result_type_fn=result_type,
        cast_fn=safe_cast,
        equal_fn=np.array_equal,
    )


def item(x: NDArray, /) -> PyScalar:
    r"""Return the only element of the array as a python scalar."""
    try:
        return x.item()
    except ValueError:
        if (size := x.size) != 1:
            raise ShapeError(f"Expected a single array element, got {size}.") from None
        raise


def to_list(x: NDArray, /) -> PyScalar | list[PyScalar] | list[list[Any]]:
    r"""Return a scalar for shape `()` or a possibly nested python list."""
    return x.tolist()


def split[S: np.generic](
    x: NDArray[S],
    indices: NDArray | Sequence[SupportsIndex] | SupportsIndex,
    /,
    *,
    axis: int = 0,
) -> tuple[NDArray[S], ...]:
    r"""Split an array into a tuple of views along an axis."""
    return tuple(np.split(x, indices, axis=axis))


def is_null(x: NDArray, /) -> NDArray[np.bool_]:
    return np.zeros_like(x, dtype=np.bool_)


def masked_replace[T: np.generic](
    x: NDArray[T], mask: NDArray[np.bool_], replacement: NDArray | Scalar, /
) -> NDArray[T]:
    r"""Replace masked elements with values that can be cast losslessly."""
    values = np.asarray(replacement)
    converted = values.astype(x.dtype, casting="same_value", copy=False)
    # NumPy's same-value casting still permits ordinary truth-value conversion.
    if x.dtype == np.bool_ and not np.array_equal(
        values, converted.astype(values.dtype)
    ):
        raise UnsafeCastError(f"Cannot represent the replacement as {x.dtype}.")

    result = x.copy()
    np.copyto(
        result,
        np.broadcast_to(converted, x.shape),
        where=np.broadcast_to(mask, x.shape),
        casting="no",
    )
    return result


def _interval_mask(
    x: NDArray,
    /,
    min: NDArray | Scalar | None,  # ruff: ignore[A002]
    max: NDArray | Scalar | None,  # ruff: ignore[A002]
    *,
    above: NDArray | Scalar | None,
    below: NDArray | Scalar | None,
    inside: bool,
) -> NDArray[np.bool_]:
    _validate_interval_bounds(min=min, max=max, above=above, below=below)

    valid = np.ones_like(x, dtype=np.bool_)
    has_nan = np.isnan(x)

    for bound, compare in ((min, ge), (max, le), (above, gt), (below, lt)):
        if bound is None:
            continue

        valid = valid & compare(x, bound)
        has_nan = has_nan | np.isnan(np.asarray(bound, device=x.device))

    return (valid if inside else ~valid) & ~has_nan


def between(
    x: NDArray,
    /,
    min: NDArray | Scalar | None = None,  # ruff: ignore[A002]
    max: NDArray | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: NDArray | Scalar | None = None,
    below: NDArray | Scalar | None = None,
) -> NDArray[np.bool_]:
    r"""Return a boolean mask of present values inside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=True)


def outside(
    x: NDArray,
    /,
    min: NDArray | Scalar | None = None,  # ruff: ignore[A002]
    max: NDArray | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: NDArray | Scalar | None = None,
    below: NDArray | Scalar | None = None,
) -> NDArray[np.bool_]:
    r"""Return a boolean mask of present values outside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=False)


def drop_null[S: np.generic](x: NDArray[S], /) -> NDArray[S]:
    r"""Return a one-dimensional array unchanged."""
    if x.ndim != 1:
        raise ShapeError("drop_null requires a one-dimensional array.")
    return x


def drop_nan[S: np.generic](x: NDArray[S], /) -> NDArray[S]:
    r"""Remove floating-point NaNs and temporal NaTs."""
    if x.ndim != 1:
        raise ShapeError("drop_nan requires a one-dimensional array.")
    return x[~np.isnan(x)] if x.dtype.kind in "fcmM" else x


def nanmax[S: np.number | np.datetime64 | np.timedelta64](
    x: NDArray[S], /, *, axis: Axis = None, keepdims: bool = False
) -> NDArray[S]:
    r"""Return the maximum along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanmax(x, axis=axis, keepdims=keepdims), dtype=x.dtype)


def nanmin[S: np.number | np.datetime64 | np.timedelta64](
    x: NDArray[S], /, *, axis: Axis = None, keepdims: bool = False
) -> NDArray[S]:
    r"""Return the minimum along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanmin(x, axis=axis, keepdims=keepdims), dtype=x.dtype)


def nanmean(
    x: NDArray[np.number | np.timedelta64],
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
) -> NDArray[np.inexact]:
    r"""Return the mean along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanmean(x, axis=axis, keepdims=keepdims))


def nanstd(
    x: NDArray[np.number],  # not timedelta, because squared units.
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: bool = False,
) -> NDArray[np.floating]:
    r"""Return the standard deviation along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanstd(x, axis=axis, ddof=correction, keepdims=keepdims))
