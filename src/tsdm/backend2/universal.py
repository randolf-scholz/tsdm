r"""Shared helpers for backend kernels."""

__all__ = []

from collections.abc import Callable
from operator import gt
from typing import Any

from .protocols import Axis


def _validate_interval_bounds(
    *,
    min: object,  # ruff: ignore[A002]
    max: object,  # ruff: ignore[A002]
    above: object,
    below: object,
) -> None:
    if min is not None and above is not None:
        raise ValueError("Supply at most one of min and above.")
    if max is not None and below is not None:
        raise ValueError("Supply at most one of max and below.")


def _validate_tabular_reduction(axis: Axis, /, *, keepdims: bool) -> None:
    if keepdims:
        raise ValueError("Tabular reductions require keepdims=False.")
    if axis is None or (type(axis) is int and axis == 0):
        return
    if isinstance(axis, tuple) and (
        not axis or (len(axis) == 1 and type(axis[0]) is int and axis[0] == 0)
    ):
        return
    raise ValueError(f"Expected axis to be None, (), 0, or (0,), got {axis!r}.")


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
