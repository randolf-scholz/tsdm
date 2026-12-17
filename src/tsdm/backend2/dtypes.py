r"""Data Type utilities.

References:
    https://data-apis.org/array-api/latest/API_specification/type_promotion.html
"""

__all__ = [
    "AbstractDType",
    "DTypeError",
    "DataTypes",
    "DataTypesMeta",
    "Kind",
    "datatype",
    "result_type",
]

from collections.abc import Iterator
from datetime import datetime, timedelta
from enum import Enum, EnumType, Flag, auto
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Never

from .abstract import NumericalDataTypeNamespace


class DTypeError(TypeError):
    r"""A dtype cannot be resolved or is unsupported by the operation."""


def _lookup_dtype[Array, DType](
    data_types: NumericalDataTypeNamespace[Array, DType], name: str, /
) -> DType | None:
    r"""Resolve an exported dtype, raising for explicitly unsupported names."""
    try:
        dtype = getattr(data_types, name)
    except AttributeError:
        return None
    if dtype is None or name not in data_types:
        raise DTypeError(f"data type {name} is explicitly marked as unsupported.")
    return dtype


if TYPE_CHECKING:

    class _KindMeta(EnumType):
        def __call__(cls, value: Kind | str) -> Kind: ...

else:
    _KindMeta = EnumType


class Kind(Flag, metaclass=_KindMeta):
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
    BINARY = auto()  # added by us
    DURATION = auto()  # added by us
    TIMESTAMP = auto()  # added by us

    INTEGRAL = INT | UINT
    FLOATING = FLOAT | COMPLEX  # added by us
    NUMERIC = INTEGRAL | FLOATING
    TEMPORAL = DURATION | TIMESTAMP  # added by us

    ANY = -1


del _KindMeta

# add aliases
[] = filter(None, (  # filter(None, iterable) discards falsy values, including None
    *(kind._add_value_alias_(alias) for alias in aliases)  # pyrefly: ignore[not-a-type]
    for kind, *aliases in (
        # Atomic kinds
        (Kind.NULL, None, "null", "n"),
        (Kind.BOOL, bool, "bool", "b"),
        (Kind.INT, int, "signed integer", "int", "i"),
        (Kind.UINT, "unsigned integer", "uint", "u"),
        (Kind.FLOAT, float, "real floating", "float", "f"),
        (Kind.COMPLEX, complex, "complex floating", "complex", "c"),
        (Kind.STRING, str, "string", "str", "T", "U"),
        (Kind.BINARY, bytes, "bytes", "S"),
        (Kind.DURATION, timedelta, "duration", "m"),
        (Kind.TIMESTAMP, datetime, "timestamp", "M"),
        # Composite kinds
        (Kind.INTEGRAL, "integral"),
        (Kind.FLOATING, "floating"),
        (Kind.NUMERIC, "numeric"),
        (Kind.TEMPORAL, "temporal"),
    )
))  # fmt: skip


class datatype[T](NamedTuple):
    r"""Record type for DataType registry."""

    dtype: T
    kind: Kind
    aliases: tuple[str, ...] = ()

    def __get__(self, instance: object | None, owner: type, /) -> T:
        # this alloes INT = DTypeEntry(int, Kind.INT) to return `int`
        return self.dtype


class DataTypesMeta[T](type):
    r"""Metaclass for data types.

    Invariants:
        The first alias of each registered dtype is its first class attribute name.
        Each registry key identifies exactly one record.
    """

    RECORDS: Final[frozendict[T, datatype[T]]]
    REGISTRY: Final[frozendict[T | str, datatype[T]]]
    DTYPES_BY_KIND: Final[frozendict[Kind, frozenset[T]]]

    def __init__(
        cls, name: str, bases: tuple[type, ...], namespace: dict[str, object], /
    ) -> None:
        super().__init__(name, bases, namespace)

        aliases_by_dtype: dict[T, tuple[datatype[T], list[str]]] = {}
        for attr_name, value in namespace.items():
            match value:
                case datatype(dtype=dtype) as record:
                    original, aliases = aliases_by_dtype.setdefault(dtype, (record, []))
                    if original != record:
                        raise TypeError(f"Conflicting declarations for {dtype!r}.")
                    aliases.append(attr_name)
                case _:
                    continue

        cls.RECORDS = frozendict({
            dtype: datatype(dtype, entry.kind, (*aliases, *entry.aliases))
            for dtype, (entry, aliases) in aliases_by_dtype.items()
        })

        # collect all dtypes by kind
        dtypes_by_kind = {kind: set[T]() for kind in Kind}
        for dtype, record in cls.RECORDS.items():
            for kind in record.kind:
                dtypes_by_kind[kind].add(dtype)

        cls.DTYPES_BY_KIND = frozendict({
            kind: frozenset(dtypes) for kind, dtypes in dtypes_by_kind.items()
        })

        registry: dict[T | str, datatype[T]] = {**cls.RECORDS}
        for record in cls.RECORDS.values():
            for key in record.aliases:
                if registry.setdefault(key, record) is not record:
                    raise TypeError(f"Conflicting declarations for dtype {key!r}.")
        cls.REGISTRY = frozendict(registry)

    def __call__(cls, /) -> Never:
        raise TypeError("Cannot instantiate DTypeRegistry.")

    def __len__(cls) -> int:
        return len(cls.RECORDS)

    def __iter__(cls) -> Iterator[T]:
        return iter(cls.RECORDS)

    def __reversed__(cls) -> Iterator[T]:
        return reversed(cls.RECORDS)

    def __contains__(cls, dtype: object, /) -> bool:
        return dtype in cls.RECORDS

    def __getitem__(cls, key: T | str, /) -> T:
        try:
            return cls.REGISTRY[key].dtype
        except KeyError:
            raise DTypeError(f"Could not resolve dtype from {key!r}.") from None

    def get(cls, key: T | str, /) -> T | None:
        if (record := cls.REGISTRY.get(key)) is not None:
            return record.dtype
        return None

    def canonical_name(cls, key: T | str, /) -> str:
        r"""Return the first class attribute name of a registered dtype."""
        try:
            return cls.REGISTRY[key].aliases[0]
        except KeyError:
            raise DTypeError(f"Could not resolve dtype from {key!r}.") from None

    def get_kind(cls, key: T | str, /) -> Kind:
        try:
            return cls.REGISTRY[key].kind
        except KeyError:
            raise DTypeError(f"Could not resolve dtype from {key!r}.") from None

    def by_kind(cls, kind: Kind | str, /) -> frozenset[T]:
        r"""Yield all data types that match the given Kind."""
        return frozenset(*cls.DTYPES_BY_KIND[k] for k in Kind(kind))  # pyrefly: ignore[not-a-type,bad-return]

    def isdtype(
        cls,
        /,
        dtype: T | str,
        kind: T | (Kind | str) | tuple[T | (Kind | str), ...],
    ) -> bool:
        r"""Match a registered dtype against dtypes or kinds.

        Args:
            dtype: A native dtype or a dtype name or alias resolved through the registry.
            kind: A native dtype compared by equality, a `Kind` flag, a kind
                name such as `integral`, or a tuple of these targets. Strings
                are resolved through `Kind`. A tuple matches if any entry matches.

        Raises:
            DTypeError: If `dtype` is absent from the registry.
            ValueError: If a string target is an unknown kind name.
        """
        if (record := cls.REGISTRY.get(dtype)) is None:
            raise DTypeError(f"Could not resolve dtype from {dtype!r}.")

        targets = kind if isinstance(kind, tuple) else (kind,)
        for target in targets:
            if isinstance(target, (str, Kind)):
                if record.kind & Kind(target):
                    return True
            elif record.dtype == target:
                return True
        return False


class AbstractDType(NamedTuple):
    r"""Abstract data type."""

    kind: Literal["n", "b", "u", "i", "f", "c", "m", "M", "U"]
    size: int = 1
    unit: Literal["s", "ms", "us", "ns"] | None = None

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
                    (self.unit == "s" and other.unit in {"s", "ms", "us", "ns"})
                    or (self.unit == "ms" and other.unit in {"ms", "us", "ns"})
                    or (self.unit == "us" and other.unit in {"us", "ns"})
                    or ((self.unit == "ns") and other.unit == "ns")
                )
            case "M":
                return other.kind == "M" and (
                    (self.unit == "s" and other.unit in {"s", "ms", "us", "ns"})
                    or (self.unit == "ms" and other.unit in {"ms", "us", "ns"})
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

    assert all(Kind(k) in Kind.NUMERIC for k in kinds)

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
