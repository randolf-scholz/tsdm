r"""Reductions of pandas series.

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
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
]

from math import sqrt

from pandas import Series

from tsdm.backend2.abstract import Axis
from tsdm.backend2.common import _validate_tabular_reduction

from .aliases import ScalarType as Scalar
from .common import isnan
from .shared_kernels import zeros_like


def all(  # ruff: ignore[A001]
    x: Series,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,
) -> Scalar:
    r"""Test whether all elements are nonzero, using Kleene logic for nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return (x != zeros_like(x)).all(skipna=skip_nulls)


def any(  # ruff: ignore[A001]
    x: Series,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,
) -> Scalar:
    r"""Test whether any element is nonzero, using Kleene logic for nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return (x != zeros_like(x)).any(skipna=skip_nulls)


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
