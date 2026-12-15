r"""Native dtype instances exposed by the Polars backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
]

from typing import Final, overload

import polars as pl
from polars import Series

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, DTypeError, Kind

from .aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[DType]):
    r"""Native Polars dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    null   =           DTypeEntry(pl.Null()    , Kind.NULL)
    string =           DTypeEntry(pl.String()  , Kind.STRING)
    bool   =           DTypeEntry(pl.Boolean() , Kind.BOOL)
    u8     = uint8   = DTypeEntry(pl.UInt8()   , Kind.UINT)
    u16    = uint16  = DTypeEntry(pl.UInt16()  , Kind.UINT)
    u32    = uint32  = DTypeEntry(pl.UInt32()  , Kind.UINT)
    u64    = uint64  = DTypeEntry(pl.UInt64()  , Kind.UINT)
    u128   = uint128 = DTypeEntry(pl.UInt128() , Kind.UINT)
    i8     = int8    = DTypeEntry(pl.Int8()    , Kind.INT)
    i16    = int16   = DTypeEntry(pl.Int16()   , Kind.INT)
    i32    = int32   = DTypeEntry(pl.Int32()   , Kind.INT)
    i64    = int64   = DTypeEntry(pl.Int64()   , Kind.INT)
    i128   = int128  = DTypeEntry(pl.Int128()  , Kind.INT)
    f16    = float16 = DTypeEntry(pl.Float16() , Kind.FLOAT)
    f32    = float32 = DTypeEntry(pl.Float32() , Kind.FLOAT)
    f64    = float64 = DTypeEntry(pl.Float64() , Kind.FLOAT)

    duration_ms  = DTypeEntry(pl.Duration("ms"), Kind.DURATION)
    duration_us  = DTypeEntry(pl.Duration("us"), Kind.DURATION)
    duration_ns  = DTypeEntry(pl.Duration("ns"), Kind.DURATION)
    timestamp_ms = DTypeEntry(pl.Datetime("ms"), Kind.TIMESTAMP)
    timestamp_us = DTypeEntry(pl.Datetime("us"), Kind.TIMESTAMP)
    timestamp_ns = DTypeEntry(pl.Datetime("ns"), Kind.TIMESTAMP)
    timestamp_ms_utc = DTypeEntry(pl.Datetime("ms", time_zone="UTC"), Kind.TIMESTAMP)
    timestamp_us_utc = DTypeEntry(pl.Datetime("us", time_zone="UTC"), Kind.TIMESTAMP)
    timestamp_ns_utc = DTypeEntry(pl.Datetime("ns", time_zone="UTC"), Kind.TIMESTAMP)
    # fmt: on

    c32 = complex32 = None
    c64 = complex64 = None
    c128 = complex128 = None

    BOOL: Final = frozenset({pl.Boolean()})
    UINT: Final = frozenset({u8, u16, u32, u64, u128})
    INT: Final = frozenset({i8, i16, i32, i64, i128})
    FLOAT: Final = frozenset({f16, f32, f64})
    COMPLEX: Final = frozenset({})

    INTEGRAL: Final = UINT | INT
    FLOATING: Final = FLOAT | COMPLEX
    NUMERIC: Final = INTEGRAL | FLOATING
    TEMPORAL: Final = frozenset({
        duration_ms, duration_us, duration_ns,
        timestamp_ms, timestamp_us, timestamp_ns,
        timestamp_ms_utc, timestamp_us_utc, timestamp_ns_utc,
    })  # fmt: skip


get_kind = DataTypes.get_kind


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Series | DTypeArg | str, /) -> DType: ...
def get_dtype(arg: Series | DTypeArg | str | None, /) -> DType | None:
    r"""Resolve a Polars dtype from a series, dtype, or name."""
    match arg:
        case None | pl.DataType():
            return arg
        case Series(dtype=dtype):
            return dtype
        case str(name):
            if (dtype := DataTypes.get(name)) is not None:
                return dtype
            if getattr(DataTypes, name, ...) is None:
                raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
            candidate = getattr(pl.datatypes, name, None)
        case _:
            candidate = arg

    if isinstance(candidate, type) and issubclass(candidate, pl.DataType):
        try:
            return candidate()
        except TypeError, ValueError:
            pass
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def isdtype(dtype: DTypeArg, kind: DTypeArg | str | tuple[DTypeArg | str, ...]) -> bool:
    r"""Check whether a dtype matches a dtype, registered alias, or named kind.

    Dtypes and aliases match by Polars dtype equality. Named kinds take
    precedence over aliases with the same name. A tuple matches any entry.
    """
    dtype_kind = get_kind(dtype.base_type())
    targets = kind if isinstance(kind, tuple) else (kind,)
    for target in targets:
        if isinstance(target, str):
            try:
                target_kind = Kind(target)  # pyrefly: ignore[bad-argument-type]
            except ValueError:
                if (alias := DataTypes.get(target)) is None:
                    raise
                matches = dtype == alias
            else:
                matches = bool(dtype_kind & target_kind)
        else:
            matches = dtype == target
        if matches:
            return True
    return False
