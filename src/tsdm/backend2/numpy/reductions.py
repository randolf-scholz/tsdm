r"""Reductions of NumPy arrays.

Kept apart from the other kernels because `all` and `any` shadow the builtins.
Kernel modules must not import this one, and should reduce with native operations.

`all` and `any` extend the utility functions of the Python Array API standard.
`nanmax`, `nanmean`, `nanmin`, and `nanstd` are TSDM extensions that skip NaNs,
modeled on its statistical functions `max`, `mean`, `min`, and `std`.

References:
    - [Array API utility functions](https://data-apis.org/array-api/latest/API_specification/utility_functions.html)
    - [Array API statistical functions](https://data-apis.org/array-api/latest/API_specification/statistical_functions.html)
"""

__all__ = [
    "all",
    "any",
    "nanmax",  # thin wrapper that always returns NDArray
    "nanmean",  # thin wrapper that always returns NDArray
    "nanmin",  # thin wrapper that always returns NDArray
    "nanstd",  # thin wrapper that always returns NDArray
]

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.abstract import Axis


def all(  # ruff: ignore[A001]
    x: NDArray,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,  # ruff: ignore[ARG001]
) -> NDArray[np.bool_]:
    r"""Test whether all elements are nonzero. NumPy arrays have no nulls."""
    return np.asarray(np.all(x, axis=axis, keepdims=keepdims))


def any(  # ruff: ignore[A001]
    x: NDArray,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,  # ruff: ignore[ARG001]
) -> NDArray[np.bool_]:
    r"""Test whether any element is nonzero. NumPy arrays have no nulls."""
    return np.asarray(np.any(x, axis=axis, keepdims=keepdims))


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
