r"""Reductions of Polars series.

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

from polars import Series

from tsdm.backend2.abstract import Axis
from tsdm.backend2.common import _validate_tabular_reduction

from .aliases import ScalarType as Scalar
from .kernels import zeros_like


def all(  # ruff: ignore[A001]
    x: Series,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,
) -> bool | None:
    r"""Test whether all elements are nonzero, using Kleene logic for nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return (x != zeros_like(x)).all(ignore_nulls=skip_nulls)


def any(  # ruff: ignore[A001]
    x: Series,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,
) -> bool | None:
    r"""Test whether any element is nonzero, using Kleene logic for nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return (x != zeros_like(x)).any(ignore_nulls=skip_nulls)


def nanmax(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar | None:
    r"""Return the Polars maximum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.max()


def nanmin(x: Series, /, *, axis: Axis = None, keepdims: bool = False) -> Scalar | None:
    r"""Return the Polars minimum, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.min()


def nanmean(
    x: Series, /, *, axis: Axis = None, keepdims: bool = False
) -> Scalar | None:
    r"""Return the Polars mean, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    return x.drop_nans().mean()


def nanstd(
    x: Series,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: bool = False,
) -> Scalar | None:
    r"""Return the Polars standard deviation, ignoring NaNs and nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    x = x.drop_nans()
    if correction.is_integer():  # also captures 0.0, 1.0, etc.
        return x.std(ddof=int(correction))

    estimate = x.std(ddof=0)
    count = len(x) - x.null_count()
    dof = count - correction
    return None if estimate is None else estimate * sqrt(count / dof)
