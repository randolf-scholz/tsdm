r"""Arrow-backed nullable dtypes exposed by the pandas backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
]

from typing import ClassVar, Final, overload

import pyarrow as pa
from pandas import ArrowDtype, Series

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, Kind
from tsdm.backend2.pandas import overrides
from tsdm.backend2.pandas.aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[ArrowDtype]):
    r"""Arrow-backed pandas dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    null   =           DTypeEntry(ArrowDtype(pa.null()),         Kind.NULL)
    string =           DTypeEntry(ArrowDtype(pa.large_string()), Kind.STRING)
    binary =           DTypeEntry(ArrowDtype(pa.large_binary()), Kind.BINARY)
    bool   =           DTypeEntry(ArrowDtype(pa.bool_()),        Kind.BOOL)

    u8     = uint8   = DTypeEntry(ArrowDtype(pa.uint8()),        Kind.UINT)
    u16    = uint16  = DTypeEntry(ArrowDtype(pa.uint16()),       Kind.UINT)
    u32    = uint32  = DTypeEntry(ArrowDtype(pa.uint32()),       Kind.UINT)
    u64    = uint64  = DTypeEntry(ArrowDtype(pa.uint64()),       Kind.UINT)
    i8     = int8    = DTypeEntry(ArrowDtype(pa.int8()),         Kind.INT)
    i16    = int16   = DTypeEntry(ArrowDtype(pa.int16()),        Kind.INT)
    i32    = int32   = DTypeEntry(ArrowDtype(pa.int32()),        Kind.INT)
    i64    = int64   = DTypeEntry(ArrowDtype(pa.int64()),        Kind.INT)
    f32    = float32 = DTypeEntry(ArrowDtype(pa.float32()),      Kind.FLOAT)
    f64    = float64 = DTypeEntry(ArrowDtype(pa.float64()),      Kind.FLOAT)

    duration_ms      = DTypeEntry(ArrowDtype(pa.duration("ms")),            Kind.DURATION)
    duration_us      = DTypeEntry(ArrowDtype(pa.duration("us")),            Kind.DURATION)
    duration_ns      = DTypeEntry(ArrowDtype(pa.duration("ns")),            Kind.DURATION)
    timestamp_ms     = DTypeEntry(ArrowDtype(pa.timestamp("ms")),           Kind.TIMESTAMP)
    timestamp_us     = DTypeEntry(ArrowDtype(pa.timestamp("us")),           Kind.TIMESTAMP)
    timestamp_ns     = DTypeEntry(ArrowDtype(pa.timestamp("ns")),           Kind.TIMESTAMP)
    timestamp_ms_utc = DTypeEntry(ArrowDtype(pa.timestamp("ms", tz="UTC")), Kind.TIMESTAMP)
    timestamp_us_utc = DTypeEntry(ArrowDtype(pa.timestamp("us", tz="UTC")), Kind.TIMESTAMP)
    timestamp_ns_utc = DTypeEntry(ArrowDtype(pa.timestamp("ns", tz="UTC")), Kind.TIMESTAMP)
    # fmt: on

    f16: ClassVar[None] = None
    c32: ClassVar[None] = None
    c64: ClassVar[None] = None
    c128: ClassVar[None] = None
    float16: ClassVar[None] = None
    complex32: ClassVar[None] = None
    complex64: ClassVar[None] = None
    complex128: ClassVar[None] = None

    BOOLS: Final = frozenset({bool})  # ruff: ignore[A003]
    UINTS: Final = frozenset({u8, u16, u32, u64})
    INTS: Final = frozenset({i8, i16, i32, i64})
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
    def get_dtype(arg: Series | DTypeArg, /) -> DType: ...
    @staticmethod
    def get_dtype(arg: Series | DTypeArg | None, /) -> DType | None:
        r"""Resolve a dtype using the Arrow-backed pandas namespace's aliases."""
        return overrides.get_dtype(arg, dtype_backend=DataTypes)

    @staticmethod
    def result_type(*arrays_and_dtypes: Series | DType) -> DType:
        return overrides.result_type(*arrays_and_dtypes, dtype_backend=DataTypes)


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
