r"""NumPy Array API namespace with TSDM extensions."""

__all__ = [
    # types
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    # namespaces
    "data_types",
    # kernels
    "array_equal",
    "drop_nan",
    "drop_null",
    "is_nan",
    "is_null",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "remove_outliers",
    "split",
]

import builtins
from collections import Counter
from operator import ge, gt, le, lt
from typing import TYPE_CHECKING, Any, Literal
from warnings import warn as _warn

if TYPE_CHECKING:
    from array_api_compat.numpy import *  # ruff: ignore[F403]

from collections.abc import Callable

import array_api_compat.numpy as xp
import numpy as np
from numpy.typing import DTypeLike, NDArray

from . import _numpy_dtypes as data_types
from .protocols import ArrayAPI_Extension, Axis
from .universal import _validate_outlier_bounds

__all__ += xp.__all__

type Scalar = Any
type DType = DTypeLike
type Device = Literal["cpu"]
type Namespace = ArrayAPI_Extension[NDArray, NDArray, DType, Scalar]

array_equal = np.array_equal
is_nan: Callable[[NDArray], NDArray[np.bool_]] = np.isnan
split = np.split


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


def __getattr__(name: str, /) -> Any:
    return getattr(xp, name)


def is_null(x: NDArray, /) -> NDArray[np.bool_]:
    return np.zeros_like(x, dtype=np.bool_)


def drop_null[S: np.generic](x: NDArray[S], /) -> NDArray[S]:
    r"""Return a one-dimensional array unchanged."""
    if x.ndim != 1:
        raise ValueError("drop_null requires a one-dimensional array.")
    return x


def drop_nan[S: np.generic](x: NDArray[S], /) -> NDArray[S]:
    r"""Remove floating-point NaNs and temporal NaTs."""
    if x.ndim != 1:
        raise ValueError("drop_nan requires a one-dimensional array.")
    return x[~is_nan(x)] if x.dtype.kind in "fcmM" else x


def remove_outliers(
    x: NDArray,
    /,
    *,
    drop: builtins.bool = True,
    lower_bound: Scalar | None,
    upper_bound: Scalar | None,
    lower_inclusive: builtins.bool | None,
    upper_inclusive: builtins.bool | None,
) -> NDArray:
    r"""Filter outliers from a one-dimensional array or replace them with NaN or NaT."""
    if x.ndim != 1:
        raise ValueError("remove_outliers requires a one-dimensional array.")
    if lower_bound is None and upper_bound is None:
        return x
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
    if drop:
        return x[~outliers]
    missing = np.array("NaT", dtype=x.dtype) if x.dtype.kind in "mM" else np.nan
    return np.where(outliers, missing, x)


def nanmax[S: np.number](
    x: NDArray[S], /, *, axis: Axis = None, keepdims: builtins.bool = False
) -> NDArray[S]:
    r"""Return the maximum along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanmax(x, axis=axis, keepdims=keepdims), dtype=x.dtype)


def nanmin[S: np.number](
    x: NDArray[S], /, *, axis: Axis = None, keepdims: builtins.bool = False
) -> NDArray[S]:
    r"""Return the minimum along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanmin(x, axis=axis, keepdims=keepdims), dtype=x.dtype)


def nanmean[S: np.number](
    x: NDArray[S], /, *, axis: Axis = None, keepdims: builtins.bool = False
) -> NDArray[S]:
    r"""Return the mean along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanmean(x, axis=axis, keepdims=keepdims))


def nanstd[S: np.number](
    x: NDArray[S],
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: builtins.bool = False,
) -> NDArray[np.floating]:
    r"""Return the standard deviation along the selected axes, ignoring NaNs."""
    return np.asarray(np.nanstd(x, axis=axis, ddof=correction, keepdims=keepdims))


def _check_for_duplicate() -> None:
    op_count = Counter(__all__)
    duplicates = sorted(name for name, count in op_count.items() if count > 1)
    if duplicates:
        _warn(
            f"Duplicate exports in {__name__}: {', '.join(duplicates)}",
            RuntimeWarning,
            stacklevel=2,
        )


_check_for_duplicate()
