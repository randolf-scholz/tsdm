r"""Native dtype instances exposed by the Polars backend."""

__all__ = [
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float32", "float64",
    # temporal types
    "duration_ms", "duration_us", "duration_ns",
    "timestamp_ms", "timestamp_us", "timestamp_ns",
    "timestamp_ms_utc", "timestamp_us_utc", "timestamp_ns_utc",
    # extra types
    "null", "string", "float16", "uint128", "int128"
]  # fmt: skip

import polars as pl

# Array API default types
bool = pl.Boolean()  # ruff: ignore[A001]
int8 = pl.Int8()
int16 = pl.Int16()
int32 = pl.Int32()
int64 = pl.Int64()
uint8 = pl.UInt8()
uint16 = pl.UInt16()
uint32 = pl.UInt32()
uint64 = pl.UInt64()
float32 = pl.Float32()
float64 = pl.Float64()
complex64 = None
complex128 = None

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
float16 = pl.Float16()
int128 = pl.Int128()
uint128 = pl.UInt128()

del pl
