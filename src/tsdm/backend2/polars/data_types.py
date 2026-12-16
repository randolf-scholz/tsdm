r"""Native dtype instances exposed by the Polars backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
]

from typing import ClassVar, Final, overload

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
    null   = DTypeEntry(pl.Null()    , Kind.NULL)
    bool   = DTypeEntry(pl.Boolean() , Kind.BOOL)
    string = DTypeEntry(pl.String()  , Kind.STRING)
    binary = DTypeEntry(pl.Binary()  , Kind.BINARY)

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

    c32: ClassVar[None] = None
    c64: ClassVar[None] = None
    c128: ClassVar[None] = None
    complex32: ClassVar[None] = None
    complex64: ClassVar[None] = None
    complex128: ClassVar[None] = None

    BOOLS: Final = frozenset({bool})  # ruff: ignore[A003]
    UINTS: Final = frozenset({u8, u16, u32, u64, u128})
    INTS: Final = frozenset({i8, i16, i32, i64, i128})
    FLOATS: Final = frozenset({f16, f32, f64})
    CFLOATS: Final = frozenset({})
    DURATIONS: Final = frozenset({duration_ms, duration_us, duration_ns})
    TIMESTAMPS: Final = frozenset({timestamp_ms, timestamp_us, timestamp_ns})
    UTC_TIMESTAMPS: Final = frozenset({
        timestamp_ms_utc,
        timestamp_us_utc,
        timestamp_ns_utc,
    })

    INTEGRAL: Final = UINTS | INTS
    FLOATING: Final = FLOATS | CFLOATS
    NUMERIC: Final = INTEGRAL | FLOATING
    TEMPORAL: Final = DURATIONS | TIMESTAMPS | UTC_TIMESTAMPS

    @staticmethod
    @overload
    def get_dtype(arg: None, /) -> None: ...
    @staticmethod
    @overload
    def get_dtype(arg: Series | DTypeArg | str, /) -> DType: ...
    @staticmethod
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

    @staticmethod
    def result_type(*arrays_and_dtypes: Series | DType) -> DType:
        r"""Returns the dtype that results from applying type promotion rules."""
        frames = [
            pl.LazyFrame(schema={"x": DataTypes.get_dtype(dt)})
            for dt in arrays_and_dtypes
        ]
        frame = pl.concat(frames, how="vertical_relaxed")
        return frame.collect_schema()["x"]


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
