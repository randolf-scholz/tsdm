r"""Native dtype instances exposed by the Polars backend."""

__all__ = [
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64",
    "complex32", "complex64", "complex128",
    # aliases
    "i8", "i16", "i32", "i64",
    "u8", "u16", "u32", "u64",
    "f16", "f32", "f64",
    "c32", "c64", "c128",
    # temporal types
    "duration_ms", "duration_us", "duration_ns",
    "timestamp_ms", "timestamp_us", "timestamp_ns",
    "timestamp_ms_utc", "timestamp_us_utc", "timestamp_ns_utc",
    # extra types
    "null", "string", "uint128", "int128", "u128", "i128"
]  # fmt: skip

import polars as pl

# Array API default types
bool = pl.Boolean()  # ruff: ignore[A001]
int8 = i8 = pl.Int8()
int16 = i16 = pl.Int16()
int32 = i32 = pl.Int32()
int64 = i64 = pl.Int64()
uint8 = u8 = pl.UInt8()
uint16 = u16 = pl.UInt16()
uint32 = u32 = pl.UInt32()
uint64 = u64 = pl.UInt64()
float16 = f16 = pl.Float16()  # provisional, may lack support
float32 = f32 = pl.Float32()
float64 = f64 = pl.Float64()
complex32 = c32 = None
complex64 = c64 = None
complex128 = c128 = None

# temporal types
duration_ms = pl.Duration("ms")
duration_us = pl.Duration("us")
duration_ns = pl.Duration("ns")
timestamp_ms = pl.Datetime("ms")
timestamp_us = pl.Datetime("us")
timestamp_ns = pl.Datetime("ns")
timestamp_ms_utc = pl.Datetime("ms", time_zone="UTC")
timestamp_us_utc = pl.Datetime("us", time_zone="UTC")
timestamp_ns_utc = pl.Datetime("ns", time_zone="UTC")

# extra types
null = pl.Null()
string = pl.String()
int128 = i128 = pl.Int128()
uint128 = u128 = pl.UInt128()

del pl
