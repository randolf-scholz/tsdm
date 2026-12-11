r"""Casting cases."""

__all__ = ["CAST_CASES", "CAST_FIXTURES", "Casting"]

from collections.abc import Mapping
from enum import Flag, auto
from math import nan
from typing import ClassVar, Final, NamedTuple, Self

from tsdm.backend2.abstract import PyScalar

from .backends import Backend
from .dtypes import DtypeName, get_dtype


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


class Case(NamedTuple):
    r"""Typed cast input and the rejection rule it exercises, if any.

    `None` marks a cast that violates none of the rules.
    """

    values: list[PyScalar]
    source_dtype: DtypeName
    target_type: DtypeName
    rule: Casting | None


CAST_FIXTURES: Final[Mapping[str, Case]] = frozendict({
    "i32-to-u32-negative"   : Case([      -1],  "i32",  "u32", Casting.UNSIGNED_UNDERFLOW),
    "u16-to-u8-overflow"    : Case([    1000],  "u16",   "u8", Casting.UNSIGNED_OVERFLOW),
    "i32-to-i8-overflow"    : Case([     128],  "i32",   "i8", Casting.INTEGER_OVERFLOW),
    "i32-to-i8-underflow"   : Case([    -129],  "i32",   "i8", Casting.INTEGER_UNDERFLOW),
    "u32-to-i32-overflow"   : Case([   2**31],  "u32",  "i32", Casting.INTEGER_OVERFLOW),
    "f64-to-f32-overflow"   : Case([    1e40],  "f64",  "f32", Casting.FLOAT_OVERFLOW),
    "f64-to-f32-underflow"  : Case([   1e-50],  "f64",  "f32", Casting.FLOAT_UNDERFLOW),
    "i64-to-f64-rounding"   : Case([2**53 +1],  "i64",  "f64", Casting.FLOAT_ROUNDING),
    "f64-to-f32-rounding"   : Case([     1.1],  "f64",  "f32", Casting.FLOAT_ROUNDING),
    "f32-to-i32-truncation" : Case([     1.5],  "f32",  "i32", Casting.FLOAT_TRUNCATION),
    "c64-to-f32-truncation" : Case([  1 + 2j],  "c64",  "f32", Casting.COMPLEX_TRUNCATION),
    "i8-to-bool-nonbinary"  : Case([       2],   "i8", "bool", Casting.BOOL_NON_BINARY),
    "u8-to-bool-nonbinary"  : Case([       2],   "u8", "bool", Casting.BOOL_NON_BINARY),
    "f32-to-bool-nonbinary" : Case([    -0.5],  "f32", "bool", Casting.BOOL_NON_BINARY),
    "c64-to-bool-nonbinary" : Case([      2j],  "c64", "bool", Casting.BOOL_NON_BINARY),
    "i64-to-f64-exact"      : Case([   2**53],  "i64",  "f64", Casting.SAME_KIND),
    # boolean conversion
    "bool-to-u8"            : Case([False, True], "bool",   "u8", Casting.SAME_KIND),
    "bool-to-u16"           : Case([False, True], "bool",  "u16", Casting.SAME_KIND),
    "bool-to-u32"           : Case([False, True], "bool",  "u32", Casting.SAME_KIND),
    "bool-to-u64"           : Case([False, True], "bool",  "u64", Casting.SAME_KIND),
    "bool-to-i8"            : Case([False, True], "bool",   "i8", Casting.SAME_KIND),
    "bool-to-i16"           : Case([False, True], "bool",  "i16", Casting.SAME_KIND),
    "bool-to-i32"           : Case([False, True], "bool",  "i32", Casting.SAME_KIND),
    "bool-to-i64"           : Case([False, True], "bool",  "i64", Casting.SAME_KIND),
    "bool-to-f32"           : Case([False, True], "bool",  "f32", Casting.SAME_KIND),
    "bool-to-f64"           : Case([False, True], "bool",  "f64", Casting.SAME_KIND),
    "bool-to-c64"           : Case([False, True], "bool",  "c64", Casting.SAME_KIND),
    "bool-to-c128"          : Case([False, True], "bool", "c128", Casting.SAME_KIND),
    # boolean conversion
    "u8-to-bool"            : Case([    0,    1],   "u8", "bool", Casting.SAME_KIND),
    "u16-to-bool"           : Case([    0,    1],  "u16", "bool", Casting.SAME_KIND),
    "u32-to-bool"           : Case([    0,    1],  "u32", "bool", Casting.SAME_KIND),
    "u64-to-bool"           : Case([    0,    1],  "u64", "bool", Casting.SAME_KIND),
    "i8-to-bool"            : Case([    0,    1],   "i8", "bool", Casting.SAME_KIND),
    "i16-to-bool"           : Case([    0,    1],  "i16", "bool", Casting.SAME_KIND),
    "i32-to-bool"           : Case([    0,    1],  "i32", "bool", Casting.SAME_KIND),
    "i64-to-bool"           : Case([    0,    1],  "i64", "bool", Casting.SAME_KIND),
    "f32-to-bool"           : Case([  0.0,  1.0],  "f32", "bool", Casting.SAME_KIND),
    "f64-to-bool"           : Case([  0.0,  1.0],  "f64", "bool", Casting.SAME_KIND),
    "c64-to-bool"           : Case([  0.0,  1.0],  "c64", "bool", Casting.SAME_KIND),
    "c128-to-bool"          : Case([  0.0,  1.0], "c128", "bool", Casting.SAME_KIND),
    # safe cases
    "i8-to-i16-widening"    : Case([       7],   "i8",  "i16", None),
    "f32-to-f64-nan"        : Case([     nan],  "f32",  "f64", None),
    "f64-to-f32-nan"        : Case([     nan],  "f64",  "f32", None),
})  # fmt: skip


CAST_CASES: Final[dict[tuple[Backend, str], Case]] = {
    (backend, name): case
    for backend in Backend
    for name, case in CAST_FIXTURES.items()
    if get_dtype(backend, case.source_dtype) is not None
    and get_dtype(backend, case.target_type) is not None
}
