r"""Reductions of PyArrow arrays.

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

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import Array

from tsdm.backend2.abstract import Axis
from tsdm.backend2.common import _validate_tabular_reduction

from .kernels import isnan, zeros_like


def all(  # ruff: ignore[A001]
    x: Array,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,
) -> bool | None:
    r"""Test whether all elements are nonzero, using Kleene logic for nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    nonzero = pc.not_equal(x, zeros_like(x))
    return pc.all(nonzero, skip_nulls=skip_nulls, min_count=0).as_py()


def any(  # ruff: ignore[A001]
    x: Array,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,
) -> bool | None:
    r"""Test whether any element is nonzero, using Kleene logic for nulls."""
    _validate_tabular_reduction(axis, keepdims=keepdims)
    nonzero = pc.not_equal(x, zeros_like(x))
    return pc.any(nonzero, skip_nulls=skip_nulls, min_count=0).as_py()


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
