r"""Native dtype instances exposed by the Polars backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
    "supports_nan",
    "supports_null",
]

import builtins
from typing import overload

import polars as pl
from polars import Series

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind, datatype

from .aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[DType]):
    r"""Native Polars dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    null   = datatype(pl.Null()    , Kind.NULL)
    bool   = datatype(pl.Boolean() , Kind.BOOL)
    string = datatype(pl.String()  , Kind.STRING)
    binary = datatype(pl.Binary()  , Kind.BINARY)

    u8   = uint8      = datatype(pl.UInt8()   , Kind.UINT)
    u16  = uint16     = datatype(pl.UInt16()  , Kind.UINT)
    u32  = uint32     = datatype(pl.UInt32()  , Kind.UINT)
    u64  = uint64     = datatype(pl.UInt64()  , Kind.UINT)
    u128 = uint128    = datatype(pl.UInt128() , Kind.UINT)
    i8   = int8       = datatype(pl.Int8()    , Kind.INT)
    i16  = int16      = datatype(pl.Int16()   , Kind.INT)
    i32  = int32      = datatype(pl.Int32()   , Kind.INT)
    i64  = int64      = datatype(pl.Int64()   , Kind.INT)
    i128 = int128     = datatype(pl.Int128()  , Kind.INT)
    f16  = float16    = datatype(pl.Float16() , Kind.FLOAT)
    f32  = float32    = datatype(pl.Float32() , Kind.FLOAT)
    f64  = float64    = datatype(pl.Float64() , Kind.FLOAT)
    c32  = complex32  = None
    c64  = complex64  = None
    c128 = complex128 = None

    duration_ms  = datatype(pl.Duration("ms"), Kind.DURATION)
    duration_us  = datatype(pl.Duration("us"), Kind.DURATION)
    duration_ns  = datatype(pl.Duration("ns"), Kind.DURATION)
    timestamp_ms = datatype(pl.Datetime("ms"), Kind.TIMESTAMP)
    timestamp_us = datatype(pl.Datetime("us"), Kind.TIMESTAMP)
    timestamp_ns = datatype(pl.Datetime("ns"), Kind.TIMESTAMP)
    timestamp_ms_utc = datatype(pl.Datetime("ms", time_zone="UTC"), Kind.TIMESTAMP)
    timestamp_us_utc = datatype(pl.Datetime("us", time_zone="UTC"), Kind.TIMESTAMP)
    timestamp_ns_utc = datatype(pl.Datetime("ns", time_zone="UTC"), Kind.TIMESTAMP)
    # fmt: on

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

    @staticmethod
    def supports_null(_dtype: DType | str, /) -> builtins.bool:
        r"""Return true for Polars series dtypes."""
        return True

    @staticmethod
    def supports_nan(dtype: DType | str, /) -> builtins.bool:
        r"""Detect floating-point dtypes."""
        return DataTypes[dtype].is_float()


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
supports_nan = DataTypes.supports_nan
supports_null = DataTypes.supports_null
