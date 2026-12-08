r"""Native dtypes exposed by the PyArrow backend."""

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
    "null", "string"
]  # fmt: skip

import pyarrow as pa

# Array API default types
bool = pa.bool_()  # ruff: ignore[A001]
int8 = i8 = pa.int8()
int16 = i16 = pa.int16()
int32 = i32 = pa.int32()
int64 = i64 = pa.int64()
uint8 = u8 = pa.uint8()
uint16 = u16 = pa.uint16()
uint32 = u32 = pa.uint32()
uint64 = u64 = pa.uint64()
float16 = f16 = None  # pa.float16() is provisional and lacks support
float32 = f32 = pa.float32()
float64 = f64 = pa.float64()
complex32 = c32 = None
complex64 = c64 = None
complex128 = c128 = None

# temporal types
duration_ms = pa.duration("ms")
duration_us = pa.duration("us")
duration_ns = pa.duration("ns")
timestamp_ms = pa.timestamp("ms")
timestamp_us = pa.timestamp("us")
timestamp_ns = pa.timestamp("ns")
timestamp_ms_utc = pa.timestamp("ms", tz="UTC")
timestamp_us_utc = pa.timestamp("us", tz="UTC")
timestamp_ns_utc = pa.timestamp("ns", tz="UTC")

# extra types
null = pa.null()
string = pa.string()

del pa
