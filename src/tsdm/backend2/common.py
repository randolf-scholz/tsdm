r"""Shared helpers for backend kernels."""

__all__ = [
    "BroadcastError",
    "DTypeError",
    "ShapeError",
    "UnsafeCastError",
    "map_optional",
]

from collections.abc import Callable, Iterable, Sized
from operator import gt
from typing import Any, Protocol

from .protocols import Axis, StandardDataTypes


class BroadcastError(ValueError):
    r"""An array cannot broadcast to the required shape or index."""


class DTypeError(TypeError):
    r"""A dtype cannot be resolved or is unsupported by the operation."""


class ShapeError(ValueError):
    r"""An array has an incompatible shape, rank, or number of elements."""


class UnsafeCastError(ValueError):
    r"""A conversion would lose information required by the operation."""


class _VariadicMap[T](Protocol):
    r"""A callable that accepts a variable number of arguments of type T and returns a tuple of T."""

    # TODO: this should be def[*Ts: T](self, args: *Ts) -> tuple[*Ts]
    def __call__(self, *args: T) -> tuple[T, ...]: ...


def map_optional[*Ts](fn: _VariadicMap[Any], /, *args: *Ts) -> tuple[*Ts]:
    r"""Apply a type- and cardinality-preserving function, retaining None.

    Examples:
        >>> def increment(*xs):
        ...     return tuple(x + 1 for x in xs)
        >>> map_optional(increment, 1, None, 3)
        (2, None, 4)
    """
    result = iter(fn(*(x for x in args if x is not None)))
    return tuple(None if x is None else next(result) for x in args)  # type: ignore


def _broadcast_length(arrays: Iterable[Sized], /) -> int:
    r"""Resolve a common length for positional broadcasting of one-dimensional arrays."""
    lengths = ({len(array) for array in arrays} - {1}) or {1}
    if len(lengths) != 1:
        raise BroadcastError(f"Cannot broadcast arrays with lengths {sorted(lengths)}.")
    return lengths.pop()


def _lookup_dtype[DType](
    data_types: StandardDataTypes[DType], name: str, /
) -> DType | None:
    r"""Resolve an exported dtype, raising for explicitly unsupported names."""
    try:
        dtype = getattr(data_types, name)
    except AttributeError:
        return None
    if dtype is None or name not in data_types.__all__:
        raise DTypeError(f"data type {name} is explicitly marked as unsupported.")
    return dtype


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
