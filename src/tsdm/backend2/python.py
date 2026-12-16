r"""Pseudo backend with plain python kernels."""

__all__ = [
    "Array",
    "DType",
    "Device",
    "DtypeName",
    "Scalar",
    # kernels
    "array_equal",
    "astype",
    "is_finite",
    "is_inf",
    "is_nan",
    "is_null",
]

import datetime as dt
from cmath import isfinite, isinf, isnan
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Never

type Array = list[Scalar]
type Scalar = (
    None  # null
    | bool | int | float | complex  # numeric
    | dt.datetime | dt.timedelta  # temporal
    | str
)  # fmt: skip
type DType = type[Scalar]
type Device = Never
type DtypeName = str


def _cast_null(arg: object, /) -> None:
    if arg is not None:
        raise ValueError("Cannot convert non-null value to null.")


def _with_null(fn):
    return lambda x: None if x is None else fn(x)


_DTYPES_CONSTRUCTORS: Mapping[str, Callable[[Any], Scalar]] = {
    **dict.fromkeys(["null"], _cast_null),
    **dict.fromkeys(["bool"], _with_null(bool)),
    **dict.fromkeys(["str"], _with_null(str)),
    **dict.fromkeys(["u8", "u16", "u32", "u64"], _with_null(int)),
    **dict.fromkeys(["i8", "i16", "i32", "i64"], _with_null(int)),
    **dict.fromkeys(["f16", "f32", "f64"], _with_null(float)),
    **dict.fromkeys(["c32", "c64", "c128"], _with_null(complex)),
}


def astype(values: Sequence[Scalar], /, *, dtype: DtypeName) -> list[Scalar]:
    r"""Convert values with the Python scalar constructor for a numeric dtype.

    The array constructor applies the target dtype's width and precision.
    """
    convert = _DTYPES_CONSTRUCTORS[dtype]
    return [convert(value) for value in values]


def is_null(arg: list[Scalar], /) -> list[bool]:
    r"""Detect Python None and pandas NA."""
    return [value is None for value in arg]


def is_nan(arg: list[Scalar], /) -> list[None | bool]:
    r"""Detect NaNs and NaTs while preserving stored nulls."""
    return [
        None if value is None else bool(value != value)  # pyrefly: ignore[unnecessary-type-conversion]
        for value in arg
    ]


def is_finite(arg: list[Scalar], /) -> list[bool | None]:
    r"""Check finiteness while preserving stored nulls."""
    return [
        None
        if value is None
        else bool(value == value)  # detect NaNs # pyrefly: ignore[unnecessary-type-conversion]
        and (not isinstance(value, (float, complex)) or isfinite(value))
        for value in arg
    ]


def is_inf(arg: list[Scalar], /) -> list[bool | None]:
    return [
        None
        if value is None
        else (False if not isinstance(value, (float, complex)) else isinf(value))
        for value in arg
    ]


def _eq(x: Scalar, y: Scalar, /) -> bool:
    r"""Compare scalars of the same type, matching NaNs component by component."""
    # assert type(x) is type(y)
    return (
        x == y
        or (isinstance(x, float) and isinstance(y, float) and isnan(x) and isnan(y))
        or (
            isinstance(x, (float, complex))
            and isinstance(y, (float, complex))
            and _eq(x.real, y.real)
            and _eq(x.imag, y.imag)
        )
    )


def array_equal(xs: list, ys: list, /) -> bool:
    r"""Check that corresponding Python elements have the same type and value."""
    return (
        len(xs) == len(ys)
        and all(
            isinstance(x, type(y)) or isinstance(y, type(x))
            for x, y in zip(xs, ys, strict=True)
        )
        and all(_eq(x, y) for x, y in zip(xs, ys, strict=True))
    )
