r"""Casting cases."""

__all__ = [
    "CAST_CASES",
    "CAST_FIXTURES",
    "Casting",
    "CastingCase",
]

from collections.abc import Sequence
from enum import Flag, auto
from math import nan
from typing import ClassVar, Final, NamedTuple, Self

from tsdm.backend2.abstract import PyScalar

from .backends import Backend
from .dtypes import DtypeName, DTypes, get_dtype


class Casting(Flag):
    r"""Rejection rules ordered by inclusion.

    `NONE` enables zero rules, and `ALL` enables every rule.
    A cast is rejected when its rule mask overlaps the policy mask.
    """

    # switches
    NONE = 0  # no rules enabled.

    UNSIGNED_OVERFLOW = auto()  # flags u16(1000) -> u8(232)
    UNSIGNED_UNDERFLOW = auto()  # flags i8(-1) -> u8(255)
    INTEGER_OVERFLOW = auto()  # flags i32(1000) -> i8(-24)
    INTEGER_UNDERFLOW = auto()  # flags i32(-1000) -> i8(24)
    FLOAT_TRUNCATION = auto()  # flags f32(1.4) -> i32(1)
    FLOAT_OVERFLOW = auto()  # flags f64(1e40) -> INF
    FLOAT_UNDERFLOW = auto()  # flags f64(1e-50) -> f32(0)
    FLOAT_ROUNDING = auto()  # flags f64(1.1) -> f32(1.1)
    COMPLEX_TRUNCATION = auto()  # flags c64(1.0j) -> f32(0.0)
    BOOL_NON_BINARY = auto()  # flags i8(2) -> b1(True)

    SAME_KIND = auto()  # flags x.dtype.kind != y.dtype.kind
    SAME_VALUE = auto()  # flags any(x != y) (up to null/NaN)

    ALL = -1  # all rules enabled

    def __contains__(self, other: Self | None) -> bool:
        return False if other is None else super().__contains__(other)

    def resolve(self) -> Casting:
        r"""Include the specific rejection rules implied by the generic checks.

        `SAME_KIND` includes losses that always cross dtype kinds. For
        losses that can also occur within one kind, the source and target
        dtypes determine whether that rule applies.
        """
        resolved = self
        if self.SAME_KIND in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
            )
        if self.SAME_VALUE in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
                | self.UNSIGNED_OVERFLOW
                | self.INTEGER_OVERFLOW
                | self.INTEGER_UNDERFLOW
                | self.FLOAT_OVERFLOW
                | self.FLOAT_UNDERFLOW
                | self.FLOAT_ROUNDING
            )
        return resolved

    ASTYPE_OPTIONS: ClassVar[Casting]
    ASARRAY_OPTIONS: ClassVar[Casting]
    SAFE_CAST_OPTIONS: ClassVar[Casting]
    SAME_VALUE_OPTIONS: ClassVar[Casting]


Casting.ASTYPE_OPTIONS = Casting.resolve(
    Casting.UNSIGNED_OVERFLOW
    | Casting.UNSIGNED_UNDERFLOW
    | Casting.INTEGER_OVERFLOW
    | Casting.INTEGER_UNDERFLOW
    | Casting.FLOAT_TRUNCATION
    # | Casting.FLOAT_OVERFLOW
    # | Casting.FLOAT_UNDERFLOW
    # | Casting.FLOAT_ROUNDING
    | Casting.COMPLEX_TRUNCATION
    # | Casting.BOOL_NON_BINARY
)
Casting.ASARRAY_OPTIONS = Casting.ASTYPE_OPTIONS
Casting.SAFE_CAST_OPTIONS = Casting.resolve(
    Casting.ASTYPE_OPTIONS | Casting.FLOAT_OVERFLOW | Casting.FLOAT_UNDERFLOW
)
Casting.SAME_VALUE_OPTIONS = Casting.resolve(
    Casting.ASTYPE_OPTIONS | Casting.SAME_VALUE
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


CAST_FIXTURES: Final[Sequence[CastingCase]] = [
    CastingCase("i32-to-u32-negative"  , [      -1],  "i32",  "u32", Casting.UNSIGNED_UNDERFLOW),
    CastingCase("u16-to-u8-overflow"   , [    1000],  "u16",   "u8", Casting.UNSIGNED_OVERFLOW),
    CastingCase("i32-to-i8-overflow"   , [     128],  "i32",   "i8", Casting.INTEGER_OVERFLOW),
    CastingCase("i32-to-i8-underflow"  , [    -129],  "i32",   "i8", Casting.INTEGER_UNDERFLOW),
    CastingCase("u32-to-i32-overflow"  , [   2**31],  "u32",  "i32", Casting.INTEGER_OVERFLOW),
    CastingCase("f64-to-f32-overflow"  , [    1e40],  "f64",  "f32", Casting.FLOAT_OVERFLOW),
    CastingCase("f64-to-f32-underflow" , [   1e-50],  "f64",  "f32", Casting.FLOAT_UNDERFLOW),
    CastingCase("i64-to-f64-rounding"  , [2**53 +1],  "i64",  "f64", Casting.FLOAT_ROUNDING),
    CastingCase("f64-to-f32-rounding"  , [     1.1],  "f64",  "f32", Casting.FLOAT_ROUNDING),
    CastingCase("f32-to-i32-truncation", [     1.5],  "f32",  "i32", Casting.FLOAT_TRUNCATION),
    CastingCase("c64-to-f32-truncation", [  1 + 2j],  "c64",  "f32", Casting.COMPLEX_TRUNCATION),
    CastingCase("i8-to-bool-nonbinary" , [       2],   "i8", "bool", Casting.BOOL_NON_BINARY),
    CastingCase("u8-to-bool-nonbinary" , [       2],   "u8", "bool", Casting.BOOL_NON_BINARY),
    CastingCase("f32-to-bool-nonbinary", [    -0.5],  "f32", "bool", Casting.BOOL_NON_BINARY),
    CastingCase("c64-to-bool-nonbinary", [      2j],  "c64", "bool", Casting.BOOL_NON_BINARY),
    CastingCase("i64-to-f64-exact"     , [   2**53],  "i64",  "f64", Casting.SAME_KIND),
    # boolean conversion
    *(CastingCase(f"bool-to-{typ}", [False, True], "bool", typ, None) for typ in DTypes.NUMERIC),
    # unsigned integer conversion
    *(CastingCase(f"u8-to-{typ}", [0, 1], "u8", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"u16-to-{typ}", [0, 1], "u16", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"u32-to-{typ}", [0, 1], "u32", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"u64-to-{typ}", [0, 1], "u64", typ, None) for typ in DTypes.NUMERIC),
    # signed integer conversion
    *(CastingCase(f"i8-to-{typ}", [0, 1], "i8", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"i16-to-{typ}", [0, 1], "i16", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"i32-to-{typ}", [0, 1], "i32", typ, None) for typ in DTypes.NUMERIC),
    *(CastingCase(f"i64-to-{typ}", [0, 1], "i64", typ, None) for typ in DTypes.NUMERIC),
    # float conversion
    *(CastingCase(f"f32-to-{typ}", [     0.0, 1.0], "f32", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"f32-to-{typ}", [     0.0, 1.0], "f32", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"f32-to-{typ}", [nan, 0.0, 1.0], "f32", typ, None) for typ in DTypes.FLOATING),
    *(CastingCase(f"f64-to-{typ}", [     0.0, 1.0], "f64", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"f64-to-{typ}", [     0.0, 1.0], "f64", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"f64-to-{typ}", [nan, 0.0, 1.0], "f64", typ, None) for typ in DTypes.FLOATING),
    # complex conversion
    *(CastingCase(f"c64-to-{typ}", [     0.0, 1.0], "c64", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"c64-to-{typ}", [     0.0, 1.0], "c64", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"c64-to-{typ}", [nan, 0.0, 1.0], "c64", typ, None) for typ in DTypes.FLOATING),
    *(CastingCase(f"c128-to-{typ}", [     0.0, 1.0], "c128", typ, None) for typ in DTypes.BOOL),
    *(CastingCase(f"c128-to-{typ}", [     0.0, 1.0], "c128", typ, None) for typ in DTypes.INTEGRAL),
    *(CastingCase(f"c128-to-{typ}", [nan, 0.0, 1.0], "c128", typ, None) for typ in DTypes.FLOATING),
]  # fmt: skip


CAST_CASES: Final[Sequence[tuple[Backend, CastingCase]]] = [
    (backend, case)
    for backend in Backend
    for case in CAST_FIXTURES
    if get_dtype(backend, case.source_dtype) is not None
    and get_dtype(backend, case.target_dtype) is not None
]
