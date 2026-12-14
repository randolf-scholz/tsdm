r"""Casting cases."""

__all__ = [
    "CAST_FIXTURES_TRUE_POSITIVES",
    "CAST_FIXTURES_TRUE_NEGATIVES",
    "Casting",
    "CastingCase",
]

from collections.abc import Sequence
from enum import Flag, auto
from math import inf, nan
from typing import ClassVar, Final, NamedTuple, Self

from tsdm.backend2.abstract import PyScalar

from .backends import Backend
from .dtypes import DtypeName, DTypes, get_dtype
from .reference import py_astype


class Casting(Flag):
    r"""Rejection rules ordered by inclusion.

    `NONE` enables zero rules, and `ALL` enables every rule.
    A cast is rejected when its rule mask overlaps the policy mask.
    """

    # Collections
    ASTYPE_OPTIONS: ClassVar[Casting]
    ASARRAY_OPTIONS: ClassVar[Casting]
    SAFE_ASARRAY_OPTIONS: ClassVar[Casting]
    SAFE_CAST_OPTIONS: ClassVar[Casting]
    SAME_KIND_OPTIONS: ClassVar[Casting]

    # switches
    NONE = 0  # no rules enabled.

    BOOL_FROM_NONBINARY = auto()  # flags i8(2) -> b1(True)

    UINT_TO_UINT_OVERFLOW = auto()  # flags u16(1000) -> u8(232)
    UINT_TO_INT_OVERFLOW = auto()  # flags u8(255) -> i8(-1)

    INT_TO_UINT_UNDERFLOW = auto()  # flags i8(-1) -> u8(255)
    INT_TO_UINT_OVERFLOW = auto()  # flags i32(1000) -> u8(232)
    INT_TO_INT_OVERFLOW = auto()  # flags i32(1000) -> i8(-24)
    INT_TO_INT_UNDERFLOW = auto()  # flags i32(-1000) -> i8(24)
    INT_TO_FLOAT_OVERFLOW = auto()  # flags i32(100_000) -> f16(INF)
    INT_TO_FLOAT_TRUNCATION = auto()  # flags i32(2**24 +1) -> f32(1.6777216e+07)

    FLOAT_TO_INT_INVALID = auto()  # flags f32(INF), f(NaN) -> i32(-2147483648)
    FLOAT_TO_INT_TRUNCATION = auto()  # flags f32(1.4) -> i32(1)
    FLOAT_TO_FLOAT_OVERFLOW = auto()  # flags f64(1e40) -> INF
    FLOAT_TO_FLOAT_UNDERFLOW = auto()  # flags f64(1e-50) -> f32(0)
    FLOAT_TO_FLOAT_ROUNDING = auto()  # flags f64(1.1) -> f32(1.1)

    COMPLEX_TO_COMPLEX_ROUNDING = auto()  # flags c128(0.0 + 1.1j) -> c64(0.0 + 1.1j)
    COMPLEX_TO_FLOAT_ROUNDING = auto()  # flags c128(1.1 + 0.0j) -> f32(1.1)
    COMPLEX_TO_FLOAT_TRUNCATION = auto()  # flags c64(1.0j) -> f32(0.0)

    SAME_KIND = auto()  # flags x.dtype.kind != y.dtype.kind
    SAME_VALUE = auto()  # flags any(x != y) (up to null/NaN)

    ALL = -1  # all rules enabled

    def __contains__(self, other: Self | None) -> bool:
        return False if other is None else super().__contains__(other)


Casting.SAME_KIND_OPTIONS = (
    Casting.SAME_KIND
    | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
    # | Casting.UINT_TO_UINT_OVERFLOW  # flags u16(1000) -> u8(232)
    | Casting.UINT_TO_INT_OVERFLOW  # flags u8(255) -> i8(-1)
    # int conversions
    | Casting.INT_TO_UINT_UNDERFLOW  # flags i8(-1) -> u8(255)
    | Casting.INT_TO_UINT_OVERFLOW  # flags i32(1000) -> u8(232)
    # | Casting.INT_TO_INT_OVERFLOW  # flags i32(1000) -> i8(-24)
    # | Casting.INT_TO_INT_UNDERFLOW  # flags i32(-1000) -> i8(24)
    | Casting.INT_TO_FLOAT_OVERFLOW  # flags i32(100_000) -> f16(INF)
    | Casting.INT_TO_FLOAT_TRUNCATION  # flags i32(2**24 +1) -> f32(1.6777216e+07)
    # float conversions
    | Casting.FLOAT_TO_INT_INVALID  # flags f32(INF), f(NaN) -> i32(-2147483648)
    | Casting.FLOAT_TO_INT_TRUNCATION  # flags f32(1.4) -> i32(1)
    # | Casting.FLOAT_TO_FLOAT_OVERFLOW  # flags f64(1e40) -> INF
    # | Casting.FLOAT_TO_FLOAT_UNDERFLOW  # flags f64(1e-50) -> f32(0)
    # | Casting.FLOAT_TO_FLOAT_ROUNDING  # flags f64(1.1) -> f32(1.1)
    # | Casting.COMPLEX_TO_COMPLEX_ROUNDING  # flags c128(0.0 + 1.1j) -> c64(0.0 + 1.1j)
    | Casting.COMPLEX_TO_FLOAT_ROUNDING  # flags c128(1.1 + 0.0j) -> f32(1.1)
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


Casting.ASTYPE_OPTIONS = (
    Casting.NONE
    # | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
    # | Casting.UINT_TO_UINT_OVERFLOW  # flags u16(1000) -> u8(232)
    # | Casting.UINT_TO_INT_OVERFLOW  # flags u8(255) -> i8(-1)
    # int conversions
    # | Casting.INT_TO_UINT_UNDERFLOW  # flags i8(-1) -> u8(255)
    # | Casting.INT_TO_UINT_OVERFLOW  # flags i32(1000) -> u8(232)
    # | Casting.INT_TO_INT_OVERFLOW  # flags i32(1000) -> i8(-24)
    # | Casting.INT_TO_INT_UNDERFLOW  # flags i32(-1000) -> i8(24)
    # | Casting.INT_TO_FLOAT_OVERFLOW  # flags i32(100_000) -> f16(INF)
    # | Casting.INT_TO_FLOAT_TRUNCATION  # flags i32(2**24 +1) -> f32(1.6777216e+07)
    # float conversions
    # | Casting.FLOAT_TO_INT_INVALID  # flags f32(INF), f(NaN) -> i32(-2147483648)
    # | Casting.FLOAT_TO_INT_TRUNCATION  # flags f32(1.4) -> i32(1)
    # | Casting.FLOAT_TO_FLOAT_OVERFLOW  # flags f64(1e40) -> INF
    # | Casting.FLOAT_TO_FLOAT_UNDERFLOW  # flags f64(1e-50) -> f32(0)
    # | Casting.FLOAT_TO_FLOAT_ROUNDING  # flags f64(1.1) -> f32(1.1)
    # | Casting.COMPLEX_TO_COMPLEX_ROUNDING  # flags c128(0.0 + 1.1j) -> c64(0.0 + 1.1j)
    # | Casting.COMPLEX_TO_FLOAT_ROUNDING  # flags c128(1.1 + 0.0j) -> f32(1.1)
    # | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)
Casting.ASARRAY_OPTIONS = (
    Casting.NONE
    # | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
    # | Casting.UINT_TO_UINT_OVERFLOW  # flags u16(1000) -> u8(232)
    # | Casting.UINT_TO_INT_OVERFLOW  # flags u8(255) -> i8(-1)
    # int conversions
    # | Casting.INT_TO_UINT_UNDERFLOW  # flags i8(-1) -> u8(255)
    # | Casting.INT_TO_UINT_OVERFLOW  # flags i32(1000) -> u8(232)
    # | Casting.INT_TO_INT_OVERFLOW  # flags i32(1000) -> i8(-24)
    # | Casting.INT_TO_INT_UNDERFLOW  # flags i32(-1000) -> i8(24)
    # | Casting.INT_TO_FLOAT_OVERFLOW  # flags i32(100_000) -> f16(INF)
    # | Casting.INT_TO_FLOAT_TRUNCATION  # flags i32(2**24 +1) -> f32(1.6777216e+07)
    # float conversions
    # | Casting.FLOAT_TO_INT_INVALID  # flags f32(INF), f(NaN) -> i32(-2147483648)
    # | Casting.FLOAT_TO_INT_TRUNCATION  # flags f32(1.4) -> i32(1)
    # | Casting.FLOAT_TO_FLOAT_OVERFLOW  # flags f64(1e40) -> INF
    # | Casting.FLOAT_TO_FLOAT_UNDERFLOW  # flags f64(1e-50) -> f32(0)
    # | Casting.FLOAT_TO_FLOAT_ROUNDING  # flags f64(1.1) -> f32(1.1)
    # | Casting.COMPLEX_TO_COMPLEX_ROUNDING  # flags c128(0.0 + 1.1j) -> c64(0.0 + 1.1j)
    # | Casting.COMPLEX_TO_FLOAT_ROUNDING  # flags c128(1.1 + 0.0j) -> f32(1.1)
    # | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


Casting.SAFE_ASARRAY_OPTIONS = (
    Casting.NONE
    # | Casting.SAME_KIND  # allow conversions between kinds
    # | Casting.SAME_VALUE  # allow ordinary floating-point rounding
    | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
    | Casting.UINT_TO_UINT_OVERFLOW  # flags u16(1000) -> u8(232)
    | Casting.UINT_TO_INT_OVERFLOW  # flags u8(255) -> i8(-1)
    # int conversions
    | Casting.INT_TO_UINT_UNDERFLOW  # flags i8(-1) -> u8(255)
    | Casting.INT_TO_UINT_OVERFLOW  # flags i32(1000) -> u8(232)
    | Casting.INT_TO_INT_OVERFLOW  # flags i32(1000) -> i8(-24)
    | Casting.INT_TO_INT_UNDERFLOW  # flags i32(-1000) -> i8(24)
    | Casting.INT_TO_FLOAT_OVERFLOW  # flags i32(100_000) -> f16(INF)
    | Casting.INT_TO_FLOAT_TRUNCATION  # flags i32(2**24 +1) -> f32(1.6777216e+07)
    # float conversions
    | Casting.FLOAT_TO_INT_INVALID  # flags f32(INF), f(NaN) -> i32(-2147483648)
    | Casting.FLOAT_TO_INT_TRUNCATION  # flags f32(1.4) -> i32(1)
    | Casting.FLOAT_TO_FLOAT_OVERFLOW  # flags f64(1e40) -> INF
    | Casting.FLOAT_TO_FLOAT_UNDERFLOW  # flags f64(1e-50) -> f32(0)
    # | Casting.FLOAT_TO_FLOAT_ROUNDING  # flags f64(1.1) -> f32(1.1)
    # | Casting.COMPLEX_TO_COMPLEX_ROUNDING  # flags c128(0.0 + 1.1j) -> c64(0.0 + 1.1j)
    # | Casting.COMPLEX_TO_FLOAT_ROUNDING  # flags c128(1.1 + 0.0j) -> f32(1.1)
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


Casting.SAFE_CAST_OPTIONS = (
    Casting.SAME_VALUE
    | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
    | Casting.UINT_TO_UINT_OVERFLOW  # flags u16(1000) -> u8(232)
    | Casting.UINT_TO_INT_OVERFLOW  # flags u8(255) -> i8(-1)
    # int conversions
    | Casting.INT_TO_UINT_UNDERFLOW  # flags i8(-1) -> u8(255)
    | Casting.INT_TO_UINT_OVERFLOW  # flags i32(1000) -> u8(232)
    | Casting.INT_TO_INT_OVERFLOW  # flags i32(1000) -> i8(-24)
    | Casting.INT_TO_INT_UNDERFLOW  # flags i32(-1000) -> i8(24)
    | Casting.INT_TO_FLOAT_OVERFLOW  # flags i32(100_000) -> f16(INF)
    | Casting.INT_TO_FLOAT_TRUNCATION  # flags i32(2**24 +1) -> f32(1.6777216e+07)
    # float conversions
    | Casting.FLOAT_TO_INT_INVALID  # flags f32(INF), f(NaN) -> i32(-2147483648)
    | Casting.FLOAT_TO_INT_TRUNCATION  # flags f32(1.4) -> i32(1)
    | Casting.FLOAT_TO_FLOAT_OVERFLOW  # flags f64(1e40) -> INF
    | Casting.FLOAT_TO_FLOAT_UNDERFLOW  # flags f64(1e-50) -> f32(0)
    | Casting.FLOAT_TO_FLOAT_ROUNDING  # flags f64(1.1) -> f32(1.1)
    | Casting.COMPLEX_TO_COMPLEX_ROUNDING  # flags c128(0.0 + 1.1j) -> c64(0.0 + 1.1j)
    | Casting.COMPLEX_TO_FLOAT_ROUNDING  # flags c128(1.1 + 0.0j) -> f32(1.1)
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)

assert Casting.ASTYPE_OPTIONS in Casting.SAFE_CAST_OPTIONS


class CastingCase(NamedTuple):
    r"""Typed cast input and the rejection rule it exercises, if any.

    `None` marks a cast that violates none of the rules.
    For lossy casts, `expected_values` records an unchecked NumPy result
    for use as a comparison operand.
    """

    name: str
    source_dtype: DtypeName
    source_values: list[PyScalar]
    target_dtype: DtypeName
    expected_values: list[PyScalar]
    rule: Casting | None

    def __str__(self) -> str:
        return self.name


_CAST_FIXTURES_TRUE_POSITIVES: Final[Sequence[CastingCase]] = [
    # boolean conversion (lossy)
    CastingCase("bool-from-i8-nonbinary",   "i8", [      2], "bool", [True], Casting.BOOL_FROM_NONBINARY),
    CastingCase("bool-from-u8-nonbinary",   "u8", [      2], "bool", [True], Casting.BOOL_FROM_NONBINARY),
    CastingCase("bool-from-f32-nonbinary", "f32", [   -0.5], "bool", [True], Casting.BOOL_FROM_NONBINARY),
    CastingCase("bool-from-c64-nonbinary", "c64", [ 1 + 2j], "bool", [True], Casting.BOOL_FROM_NONBINARY),
    # unsigned integer conversion (lossy)
    CastingCase("u32-to-i32-overflow",   "u32", [    2**31],  "i32", [    -2**31], Casting.UINT_TO_INT_OVERFLOW),
    CastingCase("u32-to-u8-overflow",    "u32", [     1000],   "u8", [       232], Casting.UINT_TO_UINT_OVERFLOW),
    # signed integer conversion (lossy)
    CastingCase("i32-to-i8-overflow",    "i32", [      128],   "i8", [      -128], Casting.INT_TO_INT_OVERFLOW),
    CastingCase("i32-to-i8-underflow",   "i32", [     -129],   "i8", [       127], Casting.INT_TO_INT_UNDERFLOW),
    CastingCase("i32-to-u32-underflow",  "i32", [       -1],  "u32", [ 2**32 - 1], Casting.INT_TO_UINT_UNDERFLOW),
    CastingCase("i32-to-u8-overflow",    "i32", [     1000],   "u8", [       232], Casting.INT_TO_UINT_OVERFLOW),
    CastingCase("i32-to-f16-overflow",   "i32", [  100_000],  "f16", [       inf], Casting.INT_TO_FLOAT_OVERFLOW),
    CastingCase("i64-to-f64-truncation", "i32", [2**24 + 1],  "f32", [   2.0**24], Casting.INT_TO_FLOAT_TRUNCATION),
    # float conversions (lossy)
    CastingCase("f32-to-i32-inf",        "f32", [      inf],  "i32", [    -2**31], Casting.FLOAT_TO_INT_INVALID),
    CastingCase("f32-to-i32-nan",        "f32", [      nan],  "i32", [    -2**31], Casting.FLOAT_TO_INT_INVALID),
    CastingCase("f32-to-i32-truncation", "f32", [      1.5],  "i32", [         1], Casting.FLOAT_TO_INT_TRUNCATION),
    CastingCase("f64-to-f32-overflow",   "f64", [     1e40],  "f32", [       inf], Casting.FLOAT_TO_FLOAT_OVERFLOW),
    CastingCase("f64-to-f32-underflow",  "f64", [    1e-50],  "f32", [       0.0], Casting.FLOAT_TO_FLOAT_UNDERFLOW),
    CastingCase("f64-to-f32-rounding",   "f64", [1.1], "f32", [1.100000023841858], Casting.FLOAT_TO_FLOAT_ROUNDING),
    # complex conversion (lossy)
    CastingCase("c64-to-f32-truncation", "c64", [   1 + 2j],  "f32", [       1.0], Casting.COMPLEX_TO_FLOAT_TRUNCATION),
]  # fmt: skip


_CAST_FIXTURES_TRUE_NEGATIVES: Final[Sequence[CastingCase]] = [
    CastingCase(
        f"{source}-to-{target}",
        source,
        py_astype(values, dtype=source),
        target,
        py_astype(values, dtype=target),
        None
    )
    for source, values, targets in [
        ("null", [None], DTypes.NULL | DTypes.NUMERIC),
        ("bool", [False, True], DTypes.NUMERIC),
        ("u8",   [0, 1], DTypes.NUMERIC),
        ("u16",  [0, 1], DTypes.NUMERIC),
        ("u32",  [0, 1], DTypes.NUMERIC),
        ("u64",  [0, 1], DTypes.NUMERIC),
        ("i8",   [0, 1], DTypes.NUMERIC),
        ("i16",  [0, 1], DTypes.NUMERIC),
        ("i32",  [0, 1], DTypes.NUMERIC),
        ("i64",  [0, 1], DTypes.NUMERIC),
        ("f32",  [     0.0, 1.0], DTypes.BOOL | DTypes.INTEGRAL),
        ("f32",  [nan, 0.0, 1.0], DTypes.FLOATING),
        ("f64",  [     0.0, 1.0], DTypes.BOOL | DTypes.INTEGRAL),
        ("f64",  [nan, 0.0, 1.0], DTypes.FLOATING),
        ("c64",  [     0.0, 1.0], DTypes.BOOL | DTypes.INTEGRAL),
        ("c64",  [nan, 0.0, 1.0], DTypes.FLOATING),
        ("c128", [     0.0, 1.0], DTypes.BOOL | DTypes.INTEGRAL),
        ("c128", [nan, 0.0, 1.0], DTypes.FLOATING),
    ]
    for target in targets
]  # fmt: skip


CAST_FIXTURES_TRUE_POSITIVES: Final[Sequence[tuple[Backend, CastingCase]]] = [
    (backend, case)
    for backend in Backend
    for case in _CAST_FIXTURES_TRUE_POSITIVES
    if get_dtype(backend, case.source_dtype) is not None
    and get_dtype(backend, case.target_dtype) is not None
]

CAST_FIXTURES_TRUE_NEGATIVES: Final[Sequence[tuple[Backend, CastingCase]]] = [
    (backend, case)
    for backend in Backend
    for case in _CAST_FIXTURES_TRUE_NEGATIVES
    if get_dtype(backend, case.source_dtype) is not None
    and get_dtype(backend, case.target_dtype) is not None
]
