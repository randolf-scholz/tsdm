r"""Data Type utilities.

References:
    https://data-apis.org/array-api/latest/API_specification/type_promotion.html
"""

__all__ = [
    "AbstractDType",
    "Kind",
    "DTypeKind",
    "DataTypes",
    "result_type",
]

from enum import Enum, Flag, StrEnum, auto
from typing import ClassVar, Literal, NamedTuple

type TimeUnit = Literal["ns", "us", "ms", "s"]


class Kind(Flag):
    r"""Data Type Kinds as defined by the Array API standard.

    References:
        - [Array Api `array_api.is_dtype`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isdtype.html)
    """

    EMPTY = 0

    NULL = auto()  # added by us
    BOOL = auto()
    INT = auto()
    UINT = auto()
    FLOAT = auto()
    COMPLEX = auto()
    STRING = auto()  # added by us
    BYTES = auto()  # added by us
    DURATION = auto()  # added by us
    TIMESTAMP = auto()  # added by us

    INTEGRAL = INT | UINT
    FLOATING = FLOAT | COMPLEX  # added by us
    NUMERIC = INTEGRAL | FLOATING
    TEMPORAL = DURATION | TIMESTAMP  #  added by us

    ANY = -1


# add aliases
[] = filter(None, (  # filter(None, iterable) discards falsy values, including None
    *(kind._add_value_alias_(alias) for alias in aliases)  # pyrefly: ignore[not-a-type]
    for kind, *aliases in (
        # Atomic kinds
        (Kind.NULL, "null", "n"),
        (Kind.BOOL, "bool", "b"),
        (Kind.INT, "signed integer", "int", "i"),
        (Kind.UINT, "unsigned integer", "uint", "u"),
        (Kind.FLOAT, "real floating", "float", "f"),
        (Kind.COMPLEX, "complex floating", "complex", "c"),
        (Kind.STRING, "string", "str", "T", "U"),
        (Kind.BYTES, "bytes", "S"),
        (Kind.DURATION, "duration", "m"),
        (Kind.TIMESTAMP, "timestamp", "M"),
        # Composite kinds
        (Kind.INTEGRAL, "integral"),
        (Kind.FLOATING, "floating"),
        (Kind.NUMERIC, "numeric"),
        (Kind.TEMPORAL, "temporal"),
    )
))  # fmt: skip


class DTypeKind(StrEnum):
    r"""Data type kinds."""

    NUMERIC: ClassVar[frozenset[DTypeKind]]
    INTEGRAL: ClassVar[frozenset[DTypeKind]]
    FLOATING: ClassVar[frozenset[DTypeKind]]
    TEMPORAL: ClassVar[frozenset[DTypeKind]]

    # added by us
    null = "n"

    # numeric
    BOOL = "b"

    UINT = "u"
    INT = "i"

    FLOAT = "f"
    COMPLEX = "c"

    # temporal
    DURATION = "m"
    TIMESTAMP = "M"

    # strings
    STRING = "U"

    # unsupported
    # BYTES = "S"
    # VOID = "V"
    # OBJECT = "O"


DTypeKind.NUMERIC = frozenset({
    DTypeKind.BOOL,
    DTypeKind.INT,
    DTypeKind.UINT,
    DTypeKind.FLOAT,
    DTypeKind.COMPLEX,
})
DTypeKind.INTEGRAL = frozenset({
    DTypeKind.INT,
    DTypeKind.UINT,
})
DTypeKind.FLOATING = frozenset({
    DTypeKind.FLOAT,
    DTypeKind.COMPLEX,
})
DTypeKind.TEMPORAL = frozenset({
    DTypeKind.DURATION,
    DTypeKind.TIMESTAMP,
})


class AbstractDType(NamedTuple):
    r"""Abstract data type."""

    kind: DTypeKind | Literal["n", "b", "u", "i", "f", "c", "m", "M", "U"]
    size: int = 1
    unit: str | None = None

    def __le__(self, other: object) -> bool:
        # XREF: https://data-apis.org/array-api/latest/_images/dtype_promotion_lattice.png
        if not isinstance(other, type(self)):
            return NotImplemented

        match self.kind:
            case "n":
                return True
            case "b":
                return other.kind == "b"
            case "U":
                return other.kind == "U"
            case "m":
                return other.kind == "m" and (
                    (self.unit == "ms" and other.unit in {"ms", "us", "ns"})
                    or (self.unit == "us" and other.unit in {"us", "ns"})
                    or ((self.unit == "ns") and other.unit == "ns")
                )
            case "M":
                return other.kind == "M" and (
                    (self.unit == "ms" and other.unit in {"ms", "us", "ns"})
                    or (self.unit == "us" and other.unit in {"us", "ns"})
                    or ((self.unit == "ns") and other.unit == "ns")
                )
            case "u":
                return (  # fmt
                    (other.kind == "u" and self.size <= other.size)
                    or (other.kind == "i" and self.size <= 2 * other.size)
                )
            case "i":
                return other.kind == "i" and self.size <= other.size
            case "f":
                return (  # fmt
                    (other.kind == "f" and self.size <= other.size)
                    or (other.kind == "c" and self.size <= 2 * other.size)
                )
            case "c":
                return other.kind == "c" and self.size <= other.size
            case _:
                raise ValueError


def result_type(*dtypes: AbstractDType) -> AbstractDType:
    r"""Return the result type of a binary operation on the given dtypes."""
    types = {*dtypes}
    kinds = {dtype.kind for dtype in types}

    if "n" in kinds:
        kinds.discard("n")
        types = {dtype for dtype in types if dtype.kind != "n"}

    if not types:
        return AbstractDType("n")

    if len(types) == 1:
        return types.pop()

    if len(kinds) == 1:
        match kind := kinds.pop():
            case "U":
                return AbstractDType("U")
            case "m":
                units = {dtype.unit for dtype in types}
                score = {"ns": 0, "us": 1, "ms": 2, "s": 3}
                unit = min(units, key=score.get)  # type: ignore
                size = max(dtype.size for dtype in types)
                return AbstractDType("m", size, unit=unit)
            case "M":
                units = {dtype.unit for dtype in types}
                score = {"ns": 0, "us": 1, "ms": 2, "s": 3}
                unit = min(units, key=score.get)  # type: ignore
                size = max(dtype.size for dtype in types)
                return AbstractDType("M", size, unit=unit)
            case ("b" | "u" | "i" | "f" | "c") as typ:
                size = max(dtype.size for dtype in types)
                return AbstractDType(typ, size)
            case _:
                raise TypeError(f"unsupported dtype kind: {kind!r}")

    if "m" in kinds or "U" in kinds or "M" in kinds:
        raise ValueError(f"Cannot combine dtypes of {kinds=}")

    assert kinds <= DTypeKind.NUMERIC

    if "c" in kinds:
        # upcast everything to int
        assert kinds <= {"c", "f", "i", "u", "b"}
        factor = {"c": 1, "f": 2, "i": 4, "u": 4, "b": 1}
        size = max(factor[d.kind] * d.size for d in dtypes)
        return AbstractDType("c", size)

    if "f" in kinds:
        # upcast everything to float
        assert kinds <= {"f", "i", "u", "b"}
        factor = {"f": 1, "i": 2, "u": 2, "b": 1}
        size = max(factor[d.kind] * d.size for d in dtypes)
        return AbstractDType("f", size)

    if "i" in kinds:
        # upcast everything to int
        assert kinds <= {"i", "u", "b"}
        factor = {"i": 1, "u": 2, "b": 1}
        size = max(factor[d.kind] * d.size for d in dtypes)
        return AbstractDType("i", size)

    if "u" in kinds:
        # upcast everything to uint
        assert kinds <= {"u", "b"}
        factor = {"u": 1, "b": 1}
        size = max(factor[d.kind] * d.size for d in dtypes)
        return AbstractDType("i", size)

    if "b" in kinds:
        # upcast everything to bool
        assert kinds <= {"b"}
        factor = {"b": 1}
        size = max(factor[d.kind] * d.size for d in dtypes)
        return AbstractDType("b", size)

    assert kinds == set()
    raise RuntimeError("Unreachable state reached.")


class DataTypes(AbstractDType, Enum):
    r"""Extended Array API default data types."""

    # extra types
    null = AbstractDType("n")
    string = AbstractDType("U")

    # Array API default types
    bool = AbstractDType("b")
    u8 = AbstractDType("u", 1)
    u16 = AbstractDType("u", 2)
    u32 = AbstractDType("u", 4)
    u64 = AbstractDType("u", 8)
    u128 = AbstractDType("u", 16)

    i8 = AbstractDType("i", 1)
    i16 = AbstractDType("i", 2)
    i32 = AbstractDType("i", 4)
    i64 = AbstractDType("i", 8)
    i128 = AbstractDType("i", 16)

    f16 = AbstractDType("f", 2)
    f32 = AbstractDType("f", 4)
    f64 = AbstractDType("f", 8)

    c32 = AbstractDType("c", 4)
    c64 = AbstractDType("c", 8)
    c128 = AbstractDType("c", 16)

    # temporal types
    duration_ms = AbstractDType("m", 8, "ms")
    duration_us = AbstractDType("m", 8, "us")
    duration_ns = AbstractDType("m", 8, "ns")
    timestamp_ms = AbstractDType("M", 8, "ms")
    timestamp_us = AbstractDType("M", 8, "us")
    timestamp_ns = AbstractDType("M", 8, "ns")
