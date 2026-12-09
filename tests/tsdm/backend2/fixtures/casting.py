__all__ = [
    "CastingOption",
    "CAST_CASES",
    "SAFE_CAST",
    "SAFE_CAST_SAME_VALUE",
    "ASARRAY_OPTIONS",
    "ASTYPE_OPTIONS",
    "Case",
]

from collections.abc import Mapping
from enum import Flag, auto
from math import nan
from typing import Any, Final, NamedTuple

from tsdm.backend2.protocols import PyScalar

from .backends import Backend
from .reference import make_array

type Array = Any
type DtypeName = str
type Dtype = Any


class CastingOption(Flag):
    # switches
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

    NEVER = 0  # flags nothing

    def resolve(self) -> CastingOption:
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


class Case(NamedTuple):
    r"""Typed cast input and the single rule it exercises.

    `NEVER` marks a cast that violates none of the rules.
    """

    value: PyScalar | list[PyScalar]
    source_dtype: DtypeName
    target_type: DtypeName
    expected: CastingOption

    def materialize(self, backend: Backend) -> list:
        values = self.value if isinstance(self.value, list) else [self.value]
        return make_array(values, backend, dtype=self.source_dtype)


C = CastingOption
ASTYPE_OPTIONS = (
    C.UNSIGNED_OVERFLOW
    | C.UNSIGNED_UNDERFLOW
    | C.INTEGER_OVERFLOW
    | C.INTEGER_UNDERFLOW
    | C.FLOAT_TRUNCATION
    # | C.FLOAT_OVERFLOW
    # | C.FLOAT_UNDERFLOW
    # | C.FLOAT_ROUNDING
    | C.COMPLEX_TRUNCATION
    # | C.BOOL_NON_BINARY
).resolve()
ASARRAY_OPTIONS = ASTYPE_OPTIONS.resolve()
SAFE_CAST = ASTYPE_OPTIONS | C.FLOAT_OVERFLOW | C.FLOAT_UNDERFLOW
SAFE_CAST_SAME_VALUE = (ASTYPE_OPTIONS | C.SAME_VALUE).resolve()

CAST_CASES: Final[Mapping[str, Case]] = frozendict({
    "i32-to-u32-negative"   : Case(-1, "i32", "u32", C.UNSIGNED_UNDERFLOW),
    "u16-to-u8-overflow"    : Case(1000, "u16", "u8", C.UNSIGNED_OVERFLOW),
    "i32-to-i8-overflow"    : Case(128, "i32", "i8", C.INTEGER_OVERFLOW),
    "i32-to-i8-underflow"   : Case(-129, "i32", "i8", C.INTEGER_UNDERFLOW),
    "u32-to-i32-overflow"   : Case(2 ** 31, "u32", "i32", C.INTEGER_OVERFLOW),
    "f64-to-f32-overflow"   : Case(1e40, "f64", "f32", C.FLOAT_OVERFLOW),
    "f64-to-f32-underflow"  : Case(1e-50, "f64", "f32", C.FLOAT_UNDERFLOW),
    "i64-to-f64-rounding"   : Case(2 ** 53 + 1, "i64", "f64", C.FLOAT_ROUNDING),
    "f64-to-f32-rounding"   : Case(1.1, "f64", "f32", C.FLOAT_ROUNDING),
    "f32-to-i32-truncation" : Case(1.5, "f32", "i32", C.FLOAT_TRUNCATION),
    "c64-to-f32-truncation" : Case(1 + 2j, "c64", "f32", C.COMPLEX_TRUNCATION),
    "i8-to-bool-nonbinary"  : Case(2, "i8", "bool", C.BOOL_NON_BINARY),
    "u8-to-bool-nonbinary"  : Case(2, "u8", "bool", C.BOOL_NON_BINARY),
    "f32-to-bool-nonbinary" : Case(-0.5, "f32", "bool", C.BOOL_NON_BINARY),
    "c64-to-bool-nonbinary" : Case(2j, "c64", "bool", C.BOOL_NON_BINARY),
    "i64-to-f64-exact"      : Case(2 ** 53, "i64", "f64", C.SAME_KIND),
    "bool-to-i8"            : Case(True, "bool", "i8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-u8"            : Case(True, "bool", "u8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-f32"           : Case(True, "bool", "f32", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-c64"           : Case(True, "bool", "c64", C.SAME_KIND),  # ruff: ignore[FBT003]
    "i8-to-i16-widening"    : Case(7, "i8", "i16", C.NEVER),
    "f32-to-f64-nan"        : Case(nan, "f32", "f64", C.NEVER),
    "f64-to-f32-nan"        : Case(nan, "f64", "f32", C.NEVER),
})  # fmt: skip
del C
