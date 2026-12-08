r"""NumPy Array API namespace with TSDM extensions."""

__all__ = [
    # types
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    # kernels
    "between",
    "drop_nan",
    "drop_null",
    "get_dtype",
    "is_null",
    "is_nan",
    "item",
    "masked_replace",
    "nanmax",  # thin wrapper that always returns NDArray
    "nanmean",  # thin wrapper that always returns NDArray
    "nanmin",  # thin wrapper that always returns NDArray
    "nanstd",  # thin wrapper that always returns NDArray
    "outside",
    "remove_outliers",
    "safe_cast",
    "select_outliers",
    "split",
    "supports_nan",
    "supports_null",
    "to_list",
]

from collections.abc import Sequence
from operator import ge, gt, le, lt
from typing import Any, Literal, SupportsIndex, overload

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.common import (
    DTypeError,
    ShapeError,
    UnsafeCastError,
    _lookup_dtype,
    _validate_interval_bounds,
    _validate_outlier_bounds,
)
from tsdm.backend2.protocols import (
    ArrayAPI_Extension,
    Axis,
    ExtendedDataTypes,
    PyScalar,
)

from . import data_types

type Array[T: np.generic = Any] = NDArray[T]
type Scalar = Any
type DType = np.dtype
type Device = Literal["cpu"]

type Namespace = ArrayAPI_Extension[
    Array,
    Scalar,
    DType,
    Device,
    ExtendedDataTypes[DType],
]

type DTypeArg = DType


def safe_cast(
    x: NDArray,
    dtype: DType,
    /,
    *,
    same_value: bool = True,
    copy: bool = True,
    device: Device | None = None,
) -> NDArray:
    r"""Cast to the requested dtype and check that values are preserved."""
    if device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    casting = "same_value" if same_value else "unsafe"
    error = UnsafeCastError(f"Could not safely cast array[{x.dtype}] to {dtype}.")
    try:
        y = x.astype(dtype, copy=copy, casting=casting)
    except Exception as exc:
        raise error from exc

    if not same_value and x.dtype.kind in {"f", "c"} and y.dtype.kind in {"f", "c"}:
        # check for overflow and underflow ( finite -> inf and finite -> 0 )
        if not np.all(
            ((x.real == 0.0) == (y.real == 0.0))
            & (np.isfinite(x.real) == np.isfinite(y.real))
            & ((x.imag == 0.0) == (y.imag == 0.0))
            & ((np.isfinite(x.imag)) == (np.isfinite(y.imag)))
        ).item():
            raise error

    elif same_value or dtype != np.bool_:
        try:
            restored = y.astype(x.dtype, copy=copy, casting="same_value")
        except Exception as exc:
            raise error from exc

        if not np.array_equal(x, restored, equal_nan=True):
            raise error

    return y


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


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: NDArray | DTypeArg | str, /) -> DType: ...
def get_dtype(arg: NDArray | DTypeArg | str | None, /) -> DType | None:
    r"""Resolve a NumPy dtype from an array, dtype, or name."""
    match arg:
        case None | np.dtype():
            return arg
        case np.ndarray():
            return arg.dtype
        case str(name):
            if (dtype := _lookup_dtype(data_types, name)) is not None:
                return dtype
            try:
                return np.dtype(name)
            except TypeError, ValueError:
                pass
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def supports_null(_dtype: DType, /) -> bool:
    r"""Return false for ordinary NumPy array dtypes."""
    return False


def supports_nan(dtype: DType, /) -> bool:
    r"""Detect floating-point, complex, and temporal dtypes."""
    return np.dtype(dtype).kind in "fcmM"


def is_nan(x: NDArray, /) -> NDArray[np.bool_]:
    r"""Detect NaNs and NaTs, with an all-false mask for other dtypes."""
    if supports_nan(x.dtype):
        return np.isnan(x)
    return np.zeros_like(x, dtype=np.bool_)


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
    has_nan = is_nan(x)

    for bound, compare in ((min, ge), (max, le), (above, gt), (below, lt)):
        if bound is None:
            continue

        valid = valid & compare(x, bound)
        has_nan = has_nan | is_nan(np.asarray(bound, device=x.device))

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


def select_outliers(
    x: NDArray,
    /,
    *,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> NDArray[np.bool_]:
    r"""Select values outside the supplied scalar bounds."""
    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    outliers = np.zeros_like(x, dtype=np.bool_)
    for bound, compare in (
        (lower_bound, lt if lower_inclusive else le),
        (upper_bound, gt if upper_inclusive else ge),
    ):
        if bound is not None:
            outliers = outliers | compare(x, bound)
    return outliers


def remove_outliers(
    x: NDArray,
    /,
    *,
    drop: bool = True,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> NDArray:
    r"""Filter outliers from a one-dimensional array or replace them with NaN or NaT."""
    if x.ndim != 1:
        raise ShapeError("remove_outliers requires a one-dimensional array.")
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
    missing = np.array("NaT", dtype=x.dtype) if x.dtype.kind in "mM" else np.nan
    return np.where(outliers, missing, x)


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
