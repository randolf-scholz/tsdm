r"""Shared validation for backend kernels."""

__all__ = []

from collections.abc import Callable
from operator import gt
from typing import Any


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
