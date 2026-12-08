r"""Native dtypes exposed by the PyArrow backend."""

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
    "null", "string", "float16",
]  # fmt: skip

import pyarrow as pa

# Array API default types
bool = pa.bool_()  # ruff: ignore[A001]
int8 = pa.int8()
int16 = pa.int16()
int32 = pa.int32()
int64 = pa.int64()
uint8 = pa.uint8()
uint16 = pa.uint16()
uint32 = pa.uint32()
uint64 = pa.uint64()
float32 = pa.float32()
float64 = pa.float64()
complex64 = None
complex128 = None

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
float16 = pa.float16()

del pa
