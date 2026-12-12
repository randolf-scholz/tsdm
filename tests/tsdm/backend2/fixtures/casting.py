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


class Casting(Flag):
    r"""Rejection rules ordered by inclusion.

    `NONE` enables zero rules, and `ALL` enables every rule.
    A cast is rejected when its rule mask overlaps the policy mask.
    """

    # Collections
    ASTYPE_OPTIONS: ClassVar[Casting]
    ASARRAY_OPTIONS: ClassVar[Casting]
    SAFE_CAST_OPTIONS: ClassVar[Casting]
    SAME_VALUE_OPTIONS: ClassVar[Casting]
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

    COMPLEX_TO_FLOAT_TRUNCATION = auto()  # flags c64(1.0j) -> f32(0.0)

    SAME_KIND = auto()  # flags x.dtype.kind != y.dtype.kind
    SAME_VALUE = auto()  # flags any(x != y) (up to null/NaN)

    ALL = -1  # all rules enabled

    def __contains__(self, other: Self | None) -> bool:
        return False if other is None else super().__contains__(other)


Casting.ASTYPE_OPTIONS = (
    Casting.NONE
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
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)
Casting.ASARRAY_OPTIONS = Casting.ASTYPE_OPTIONS


Casting.SAFE_CAST_OPTIONS = (
    Casting.NONE
    # | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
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
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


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
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


Casting.SAFE_CAST_OPTIONS = (
    Casting.NONE
    # | Casting.BOOL_FROM_NONBINARY  # flags i8(2) -> b1(True)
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
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


Casting.SAME_VALUE_OPTIONS = (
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
    | Casting.COMPLEX_TO_FLOAT_TRUNCATION  # flags c64(1.0j) -> f32(0.0)
)


class CastingCase(NamedTuple):
    r"""Typed cast input and the rejection rule it exercises, if any.

    `None` marks a cast that violates none of the rules.
    """

    name: str
    values: list[PyScalar]
    source_dtype: DtypeName
    target_dtype: DtypeName
    rule: Casting | None

    def __str__(self) -> str:
        return self.name


_CAST_FIXTURES_TRUE_POSITIVES: Final[Sequence[CastingCase]] = [
    # boolean conversion (lossy)
    CastingCase("bool-from-i8-nonbinary", [       2],   "i8", "bool", Casting.BOOL_FROM_NONBINARY),
    CastingCase("bool-from-u8-nonbinary", [       2],   "u8", "bool", Casting.BOOL_FROM_NONBINARY),
    CastingCase("bool-from-f32-nonbinary", [    -0.5],  "f32", "bool", Casting.BOOL_FROM_NONBINARY),
    CastingCase("bool-from-c64-nonbinary", [      2j],  "c64", "bool", Casting.BOOL_FROM_NONBINARY),
    # unsigned integer conversion (lossy)
    CastingCase("u32-to-i32-overflow",   [   2**31],  "u32",  "i32", Casting.UINT_TO_INT_OVERFLOW),
    CastingCase("u32-to-u8-overflow",    [    1000],  "u32",   "u8", Casting.UINT_TO_UINT_OVERFLOW),
    # signed integer conversion (lossy)
    CastingCase("i32-to-i8-overflow",    [     128],  "i32",   "i8", Casting.INT_TO_INT_OVERFLOW),
    CastingCase("i32-to-i8-underflow",   [    -129],  "i32",   "i8", Casting.INT_TO_INT_UNDERFLOW),
    CastingCase("i32-to-u32-underflow",  [      -1],  "i32",  "u32", Casting.INT_TO_UINT_UNDERFLOW),
    CastingCase("i32-to-u8-overflow",    [    1000],  "i32",   "u8", Casting.INT_TO_UINT_OVERFLOW),
    CastingCase("i32-to-f16-overflow",   [ 100_000],  "i32",  "f16", Casting.INT_TO_FLOAT_OVERFLOW),
    CastingCase("i64-to-f64-truncation", [2**24 +1],  "i32",  "f32", Casting.INT_TO_FLOAT_TRUNCATION),
    # float conversions (lossy)
    CastingCase("f32-to-i32-inf",        [     inf],  "f32",  "i32", Casting.FLOAT_TO_INT_INVALID),
    CastingCase("f32-to-i32-nan",        [     nan],  "f32",  "i32", Casting.FLOAT_TO_INT_INVALID),
    CastingCase("f32-to-i32-truncation", [     1.5],  "f32",  "i32", Casting.FLOAT_TO_INT_TRUNCATION),
    CastingCase("f64-to-f32-overflow",   [    1e40],  "f64",  "f32", Casting.FLOAT_TO_FLOAT_OVERFLOW),
    CastingCase("f64-to-f32-rounding",   [     1.1],  "f64",  "f32", Casting.FLOAT_TO_FLOAT_ROUNDING),
    CastingCase("f64-to-f32-underflow",  [   1e-50],  "f64",  "f32", Casting.FLOAT_TO_FLOAT_UNDERFLOW),
    # complex conversion (lossy)
    CastingCase("c64-to-f32-truncation", [  1 + 2j],  "c64",  "f32", Casting.COMPLEX_TO_FLOAT_TRUNCATION),
]  # fmt: skip


_CAST_FIXTURES_TRUE_NEGATIVES: Final[Sequence[CastingCase]] = [
    # boolean conversion (safe)
    *(CastingCase(f"bool-to-{typ}", [False, True], "bool", typ, None) for typ in DTypes.NUMERIC),
    # unsigned integer conversion (safe)
    *(CastingCase(f"u8-to-{typ}", [0, 1], "u8", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"u16-to-{typ}", [0, 1], "u16", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"u32-to-{typ}", [0, 1], "u32", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"u64-to-{typ}", [0, 1], "u64", typ, None) for typ in DTypes.NUMERIC),
    # signed integer conversion (safe)
    *(CastingCase(f"i8-to-{typ}", [0, 1], "i8", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"i16-to-{typ}", [0, 1], "i16", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"i32-to-{typ}", [0, 1], "i32", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"i64-to-{typ}", [0, 1], "i64", typ, None) for typ in DTypes.NUMERIC),
    # float conversion (safe)
    *(CastingCase(f"f32-to-{typ}", [     0.0, 1.0], "f32", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"f32-to-{typ}", [     0.0, 1.0], "f32", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"f32-to-{typ}", [nan, 0.0, 1.0], "f32", typ, None) for typ in DTypes.FLOATING),
    *(CastingCase(f"f64-to-{typ}", [     0.0, 1.0], "f64", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"f64-to-{typ}", [     0.0, 1.0], "f64", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"f64-to-{typ}", [nan, 0.0, 1.0], "f64", typ, None) for typ in DTypes.FLOATING),
    # complex conversion (safe)
    *(CastingCase(f"c64-to-{typ}", [     0.0, 1.0], "c64", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"c64-to-{typ}", [     0.0, 1.0], "c64", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"c64-to-{typ}", [nan, 0.0, 1.0], "c64", typ, None) for typ in DTypes.FLOATING),
    *(CastingCase(f"c128-to-{typ}", [     0.0, 1.0], "c128", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"c128-to-{typ}", [     0.0, 1.0], "c128", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"c128-to-{typ}", [nan, 0.0, 1.0], "c128", typ, None) for typ in DTypes.FLOATING),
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
