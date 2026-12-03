r"""Shared kernels for Array API backends."""

__all__ = ["equals"]

from collections.abc import Callable
from operator import gt
from typing import Any

from array_api_compat import array_namespace

from .kernels import StandardArray


def _validate_outlier_bounds(
    *,
    lower_bound: Any | None,
    upper_bound: Any | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
    greater: Callable[[Any, Any], object] = gt,
) -> None:
    if (
        lower_bound is not None
        and upper_bound is not None
        and greater(lower_bound, upper_bound)
    ):
        raise ValueError(
            f"Lower bound {lower_bound} is greater than upper bound {upper_bound}."
        )
    if lower_bound is not None and not isinstance(lower_inclusive, bool):
        raise ValueError("Invalid combination of lower_bound and lower_inclusive.")
    if upper_bound is not None and not isinstance(upper_inclusive, bool):
        raise ValueError("Invalid combination of upper_bound and upper_inclusive.")


def equals[A: StandardArray](x: A, y: A, /, *, equal_nan: bool = False) -> bool:
    r"""Compare array shapes and values, optionally matching NaNs.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.shape != y.shape:
        return False

    xp = array_namespace(x, y)
    equal = xp.equal(x, y)
    floating = ("real floating", "complex floating")
    if equal_nan and xp.isdtype(x.dtype, floating) and xp.isdtype(y.dtype, floating):
        x_nan, y_nan = xp.isnan(x), xp.isnan(y)
        equal = xp.where(x_nan | y_nan, x_nan & y_nan, equal)
    return bool(xp.all(equal))
