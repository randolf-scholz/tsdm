__all__ = [
    # types
    "Dtype",
    "DtypeName",
    "DTypes",
    # constants
    "NATIVE_DTYPES",
    "DTYPE_ALIASES",
    # functions
    "get_dtype",
]

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, ClassVar, Final

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch as pt

from .backends import Backend

type Dtype = Any
type DtypeName = str


class DTypes(StrEnum):
    bool = "bool"
    i8 = "i8"
    i16 = "i16"
    i32 = "i32"
    i64 = "i64"
    i128 = "i128"
    u8 = "u8"
    u16 = "u16"
    u32 = "u32"
    u64 = "u64"
    u128 = "u128"
    f16 = "f16"
    f32 = "f32"
    f64 = "f64"
    c32 = "c32"
    c64 = "c64"
    c128 = "c128"
    duration_ms = "duration_ms"
    duration_us = "duration_us"
    duration_ns = "duration_ns"
    timestamp_ms = "timestamp_ms"
    timestamp_us = "timestamp_us"
    timestamp_ns = "timestamp_ns"
    null = "null"
    string = "string"

    NULL: ClassVar[frozenset[DTypes]]
    BOOL: ClassVar[frozenset[DTypes]]
    STRING: ClassVar[frozenset[DTypes]]
    INTS: ClassVar[frozenset[DTypes]]
    FLOATS: ClassVar[frozenset[DTypes]]
    UINTS: ClassVar[frozenset[DTypes]]
    COMPLEX: ClassVar[frozenset[DTypes]]
    DURATIONS: ClassVar[frozenset[DTypes]]
    TIMESTAMPS: ClassVar[frozenset[DTypes]]

    INTEGRAL: ClassVar[frozenset[DTypes]]
    FLOATING: ClassVar[frozenset[DTypes]]
    NUMERIC: ClassVar[frozenset[DTypes]]
    TEMPORAL: ClassVar[frozenset[DTypes]]


DTypes.NULL = frozenset({DTypes.null})
DTypes.STRING = frozenset({DTypes.string})

DTypes.BOOL = frozenset({DTypes.bool})
DTypes.INTS = frozenset({DTypes.i8, DTypes.i16, DTypes.i32, DTypes.i64})
DTypes.UINTS = frozenset({DTypes.u8, DTypes.u16, DTypes.u32, DTypes.u64})
DTypes.FLOATS = frozenset({DTypes.f16, DTypes.f32, DTypes.f64})
DTypes.COMPLEX = frozenset({DTypes.c32, DTypes.c64, DTypes.c128})

DTypes.FLOATING = DTypes.FLOATS | DTypes.COMPLEX
DTypes.INTEGRAL = DTypes.UINTS | DTypes.INTS
DTypes.NUMERIC = DTypes.BOOL | DTypes.INTEGRAL | DTypes.FLOATING

DTypes.DURATIONS = frozenset({
    DTypes.duration_ms,
    DTypes.duration_us,
    DTypes.duration_ns,
})
DTypes.TIMESTAMPS = frozenset({
    DTypes.timestamp_ms,
    DTypes.timestamp_us,
    DTypes.timestamp_ns,
})
DTypes.TEMPORAL = DTypes.DURATIONS | DTypes.TIMESTAMPS


# Define sample dtypes with native libraries so the backend code under test
# cannot influence fixture construction.
NATIVE_DTYPES: Final[Mapping[Backend, Mapping[DtypeName, Dtype | None]]] = frozendict({
    Backend.numpy: frozendict({
        "bool": np.dtype(np.bool_),
        "i8": np.dtype(np.int8),
        "i16": np.dtype(np.int16),
        "i32": np.dtype(np.int32),
        "i64": np.dtype(np.int64),
        "u8": np.dtype(np.uint8),
        "u16": np.dtype(np.uint16),
        "u32": np.dtype(np.uint32),
        "u64": np.dtype(np.uint64),
        "f16": np.dtype(np.float16),
        "f32": np.dtype(np.float32),
        "f64": np.dtype(np.float64),
        "c32": None,
        "c64": np.dtype(np.complex64),
        "c128": np.dtype(np.complex128),
        "duration_ms": np.dtype("timedelta64[ms]"),
        "duration_us": np.dtype("timedelta64[us]"),
        "duration_ns": np.dtype("timedelta64[ns]"),
        "timestamp_ms": np.dtype("datetime64[ms]"),
        "timestamp_us": np.dtype("datetime64[us]"),
        "timestamp_ns": np.dtype("datetime64[ns]"),
        "null": None,
        "string": np.dtype(np.str_),
    }),
    Backend.torch: frozendict({
        "bool": pt.bool,
        "i8": pt.int8,
        "i16": pt.int16,
        "i32": pt.int32,
        "i64": pt.int64,
        "u8": pt.uint8,
        "u16": pt.uint16,
        "u32": pt.uint32,
        "u64": pt.uint64,
        "f16": pt.float16,
        "f32": pt.float32,
        "f64": pt.float64,
        "c32": None,
        "c64": pt.complex64,
        "c128": pt.complex128,
    }),
    Backend.pandas_numpy: frozendict({
        "bool": np.dtype(np.bool_),
        "string": np.dtype(np.str_),
        "binary": np.dtype(np.bytes_),
        "u8": np.dtype(np.uint8),
        "u16": np.dtype(np.uint16),
        "u32": np.dtype(np.uint32),
        "u64": np.dtype(np.uint64),
        "i8": np.dtype(np.int8),
        "i16": np.dtype(np.int16),
        "i32": np.dtype(np.int32),
        "i64": np.dtype(np.int64),
        "f16": np.dtype(np.float16),
        "f32": np.dtype(np.float32),
        "f64": np.dtype(np.float64),
        "c64": np.dtype(np.complex64),
        "c128": np.dtype(np.complex128),
        "duration_ms": np.dtype("timedelta64[ms]"),
        "duration_us": np.dtype("timedelta64[us]"),
        "duration_ns": np.dtype("timedelta64[ns]"),
        "timestamp_ms": np.dtype("datetime64[ms]"),
        "timestamp_us": np.dtype("datetime64[us]"),
        "timestamp_ns": np.dtype("datetime64[ns]"),
    }),
    Backend.pandas_numpy_nullable: frozendict({
        "bool": pd.BooleanDtype(),
        "i8": pd.Int8Dtype(),
        "i16": pd.Int16Dtype(),
        "i32": pd.Int32Dtype(),
        "i64": pd.Int64Dtype(),
        "u8": pd.UInt8Dtype(),
        "u16": pd.UInt16Dtype(),
        "u32": pd.UInt32Dtype(),
        "u64": pd.UInt64Dtype(),
        "f16": None,
        "f32": pd.Float32Dtype(),
        "f64": pd.Float64Dtype(),
        "c32": None,
        "c64": None,
        "c128": None,
        # "duration_ms": np.dtype("timedelta64[ms]"),
        # "duration_us": np.dtype("timedelta64[us]"),
        # "duration_ns": np.dtype("timedelta64[ns]"),
        # "timestamp_ms": np.dtype("datetime64[ms]"),
        # "timestamp_us": np.dtype("datetime64[us]"),
        # "timestamp_ns": np.dtype("datetime64[ns]"),
        # "timestamp_ms_utc": pd.DatetimeTZDtype(unit="ms", tz="UTC"),
        # "timestamp_us_utc": pd.DatetimeTZDtype(unit="us", tz="UTC"),
        # "timestamp_ns_utc": pd.DatetimeTZDtype(unit="ns", tz="UTC"),
        "null": None,
        "string": pd.StringDtype(storage="python"),
    }),
    Backend.pandas_pyarrow: frozendict({
        "bool": pd.ArrowDtype(pa.bool_()),
        "i8": pd.ArrowDtype(pa.int8()),
        "i16": pd.ArrowDtype(pa.int16()),
        "i32": pd.ArrowDtype(pa.int32()),
        "i64": pd.ArrowDtype(pa.int64()),
        "u8": pd.ArrowDtype(pa.uint8()),
        "u16": pd.ArrowDtype(pa.uint16()),
        "u32": pd.ArrowDtype(pa.uint32()),
        "u64": pd.ArrowDtype(pa.uint64()),
        "f32": pd.ArrowDtype(pa.float32()),
        "f64": pd.ArrowDtype(pa.float64()),
        "f16": None,
        "c32": None,
        "c64": None,
        "c128": None,
        "duration_ms": pd.ArrowDtype(pa.duration("ms")),
        "duration_us": pd.ArrowDtype(pa.duration("us")),
        "duration_ns": pd.ArrowDtype(pa.duration("ns")),
        "timestamp_ms": pd.ArrowDtype(pa.timestamp("ms")),
        "timestamp_us": pd.ArrowDtype(pa.timestamp("us")),
        "timestamp_ns": pd.ArrowDtype(pa.timestamp("ns")),
        "timestamp_ms_utc": pd.ArrowDtype(pa.timestamp("ms", tz="UTC")),
        "timestamp_us_utc": pd.ArrowDtype(pa.timestamp("us", tz="UTC")),
        "timestamp_ns_utc": pd.ArrowDtype(pa.timestamp("ns", tz="UTC")),
        "null": pd.ArrowDtype(pa.null()),
        "string": pd.ArrowDtype(pa.large_string()),
    }),
    Backend.polars: frozendict({
        "bool": pl.Boolean(),
        "i8": pl.Int8(),
        "i16": pl.Int16(),
        "i32": pl.Int32(),
        "i64": pl.Int64(),
        "u8": pl.UInt8(),
        "u16": pl.UInt16(),
        "u32": pl.UInt32(),
        "u64": pl.UInt64(),
        "f16": pl.Float16(),
        "f32": pl.Float32(),
        "f64": pl.Float64(),
        "c32": None,
        "c64": None,
        "c128": None,
        "duration_ms": pl.Duration("ms"),
        "duration_us": pl.Duration("us"),
        "duration_ns": pl.Duration("ns"),
        "timestamp_ms": pl.Datetime("ms"),
        "timestamp_us": pl.Datetime("us"),
        "timestamp_ns": pl.Datetime("ns"),
        "timestamp_ms_utc": pl.Datetime("ms", time_zone="UTC"),
        "timestamp_us_utc": pl.Datetime("us", time_zone="UTC"),
        "timestamp_ns_utc": pl.Datetime("ns", time_zone="UTC"),
        "null": pl.Null(),
        "string": pl.String(),
        "int128": pl.Int128(),
        "uint128": pl.UInt128(),
    }),
    Backend.pyarrow: frozendict({
        "bool": pa.bool_(),
        "i8": pa.int8(),
        "i16": pa.int16(),
        "i32": pa.int32(),
        "i64": pa.int64(),
        "u8": pa.uint8(),
        "u16": pa.uint16(),
        "u32": pa.uint32(),
        "u64": pa.uint64(),
        "f32": pa.float32(),
        "f64": pa.float64(),
        "f16": None,
        "c32": None,
        "c64": None,
        "c128": None,
        "duration_ms": pa.duration("ms"),
        "duration_us": pa.duration("us"),
        "duration_ns": pa.duration("ns"),
        "timestamp_ms": pa.timestamp("ms"),
        "timestamp_us": pa.timestamp("us"),
        "timestamp_ns": pa.timestamp("ns"),
        "timestamp_ms_utc": pa.timestamp("ms", tz="UTC"),
        "timestamp_us_utc": pa.timestamp("us", tz="UTC"),
        "timestamp_ns_utc": pa.timestamp("ns", tz="UTC"),
        "null": pa.null(),
        "string": pa.string(),
    }),
})
DTYPE_ALIASES: Final = frozendict({
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "int128": "i128",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "uint128": "u128",
    "float16": "f16",
    "float32": "f32",
    "float64": "f64",
    "complex32": "c32",
    "complex64": "c64",
    "complex128": "c128",
})


def get_dtype(backend: Backend, name: DtypeName, /) -> Dtype | None:
    alias = DTYPE_ALIASES.get(name, name)
    dtypes = NATIVE_DTYPES[backend]
    return dtypes.get(alias)
