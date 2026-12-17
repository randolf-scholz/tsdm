r"""Shared helpers for backend kernels."""

__all__ = [
    # exceptions
    "BroadcastError",
    "ShapeError",
    "UnsafeCastError",
    # types
    "CastFn",
    "EqualFn",
    # functions
    "generic_array_equal",
    "generic_safe_cast",
    "map_optional",
]

import logging
from collections.abc import Callable, Iterable, Sized
from operator import gt
from typing import Any, Literal, Protocol

from .abstract import Axis


class BroadcastError(ValueError):
    r"""An array cannot broadcast to the required shape or index."""


class ShapeError(ValueError):
    r"""An array has an incompatible shape, rank, or number of elements."""


class UnsafeCastError(ValueError):
    r"""A conversion would lose information required by the operation."""


class _VariadicMap[T](Protocol):
    r"""A callable that accepts a variable number of arguments of type T and returns a tuple of T."""

    # TODO: this should be def[*Ts: T](self, args: *Ts) -> tuple[*Ts]
    def __call__(self, *args: T) -> tuple[T, ...]: ...


class EqualFn[ArrayT](Protocol):
    r"""Compare arrays with a specified NaN equality policy."""

    def __call__(self, x: ArrayT, y: ArrayT, /, *, equal_nan: bool) -> bool: ...


class CastFn[ArrayT, DTypeT, DeviceT](Protocol):
    r"""Cast arrays to a specified dtype."""

    def __call__(
        self,
        x: ArrayT,
        dtype: DTypeT,
        /,
        *,
        copy: bool = True,
        device: DeviceT | None = None,
    ) -> ArrayT: ...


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


def _validate_tolerances(*, rtol: float, atol: float) -> None:
    if not (rtol >= 0 and atol >= 0):
        raise ValueError("Closeness tolerances must be nonnegative.")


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


def _cast_msg(
    reason: Literal[
        "cast_unsupported",
        "cast_unsafe",
        "cast_failed",
        "equal_unsupported",
    ],
    cls: type,
    src: object,
    tgt: object,
    /,
) -> str:
    pkg = cls.__module__.partition(".")[0]
    name = cls.__name__
    match reason:
        case "cast_unsupported":
            return f"{pkg}: casting {name}[{src}] to {tgt} unsupported."
        case "cast_failed":
            return f"{pkg}: Failed to cast {name}[{src}] to {tgt}."
        case "cast_unsafe":
            return f"{pkg}: Casting {name}[{src}] to {tgt} did not preserve values."
        case "equal_unsupported":
            return f"{pkg}: Failed to compare {name}[{src}] with {tgt}."
        case _:
            raise ValueError(f"Invalid reason: {reason}")


def _make_exc[E: Exception](
    kind: type[E],
    msg: str,
    origin: Exception | None = None,
    /,
) -> E:
    error = kind(msg)
    if origin is not None:
        error.add_note(f"from {type(origin).__name__}: {origin!s}")
    return error


def generic_array_equal[ArrayT, DTypeT](
    x: ArrayT,
    y: ArrayT,
    /,
    *,
    x_dtype: DTypeT,
    y_dtype: DTypeT,
    equal_nan: bool,
    result_type_fn: Callable[[ArrayT, ArrayT], DTypeT],
    cast_fn: Callable[[ArrayT, DTypeT], ArrayT],
    equal_fn: EqualFn[ArrayT],
) -> bool:
    r"""Compare values after the caller has checked shapes and any required labels.

    Promote differing dtypes through checked casts.
    A cast that raises `UnsafeCastError` makes the arrays unequal.
    """
    if x_dtype == y_dtype:
        return equal_fn(x, y, equal_nan=equal_nan)

    try:
        common_dtype = result_type_fn(x, y)
    except Exception as exc:
        cls = type(x)
        pkg = cls.__module__.partition(".")[0]
        typ = cls.__name__
        msg = f"{pkg}: could not determine common dtype for {typ}[{x_dtype}] and {typ}[{y_dtype}]"
        error = RuntimeError(msg)
        error.add_note(f"from {type(exc).__name__}: {exc!s}")
        raise error from exc
    else:
        # todo: check if the result kind changes from exact (integral/bool)
        #  to inexact (float/complex). in that case, raise NotImplementedError.
        pass

    try:
        x = cast_fn(x, common_dtype)
        y = cast_fn(y, common_dtype)
    except UnsafeCastError:
        return False

    return equal_fn(x, y, equal_nan=equal_nan)


def generic_safe_cast[ArrayT, DTypeT, DeviceT](
    x: ArrayT,
    src_type: DTypeT,
    tgt_type: DTypeT,
    /,
    *,
    copy: bool,
    device: DeviceT | None,
    cast_fn: CastFn[ArrayT, DTypeT, DeviceT],
    equal_fn: EqualFn[ArrayT],
    cast_failed: type[Exception] | tuple[type[Exception], ...],
    cast_unsupported: type[Exception] | tuple[type[Exception], ...],
    equal_unsupported: type[Exception] | tuple[type[Exception], ...],
) -> ArrayT:
    r"""Check value preservation directly and by casting back to the source dtype.

    Both exception arguments accept a single exception class or a tuple of classes.
    An empty tuple matches no exceptions.
    Cast failures raise `UnsafeCastError` in either direction. Unsupported casts
    raise `NotImplementedError` on the forward cast and are logged on the reverse
    cast, where the direct comparison has already passed.
    """
    # cast to the target dtype
    try:
        casted = cast_fn(x, tgt_type, copy=copy, device=device)
    except cast_unsupported as exc:
        msg = _cast_msg("cast_unsupported", type(x), src_type, tgt_type)
        err = _make_exc(NotImplementedError, msg, exc)
        raise err from exc
    except cast_failed as exc:
        msg = _cast_msg("cast_failed", type(x), src_type, tgt_type)
        err = _make_exc(UnsafeCastError, msg, exc)
        raise err from exc

    # validate the result
    try:
        equal = equal_fn(x, casted, equal_nan=True)
    except equal_unsupported as exc:
        msg = _cast_msg("equal_unsupported", type(x), src_type, tgt_type)
        err = _make_exc(NotImplementedError, msg, exc)
        raise err from exc
    else:
        if not equal:
            msg = _cast_msg("cast_unsafe", type(x), src_type, tgt_type)
            err = _make_exc(UnsafeCastError, msg)
            raise err

    # A signedness change can round-trip even when the cast changes values.
    # validate by round-tripping.
    try:
        roundtripped = cast_fn(casted, src_type, copy=copy, device=device)
    except cast_unsupported:
        msg = _cast_msg("cast_unsupported", type(casted), tgt_type, src_type)
        logging.getLogger(__name__).exception(msg)
    except cast_failed as exc:
        msg = _cast_msg("cast_failed", type(casted), tgt_type, src_type)
        err = _make_exc(UnsafeCastError, msg, exc)
        raise err from exc
    else:
        # we only validate roundtrip if the back-cast is supported.
        try:
            equal = equal_fn(x, roundtripped, equal_nan=True)
        except equal_unsupported:
            msg = _cast_msg("equal_unsupported", type(x), src_type, tgt_type)
            logging.getLogger(__name__).exception(msg)
        else:
            if not equal:
                msg = _cast_msg("cast_unsafe", type(casted), tgt_type, src_type)
                raise UnsafeCastError(msg)

    return casted
