r"""Arrow-backed nullable dtypes exposed by the pandas backend."""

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
    "null", "string",
]  # fmt: skip

from pandas.api.types import pandas_dtype

# Array API default types
bool = pandas_dtype("bool[pyarrow]")  # ruff: ignore[A001]
int8 = i8 = pandas_dtype("int8[pyarrow]")
int16 = i16 = pandas_dtype("int16[pyarrow]")
int32 = i32 = pandas_dtype("int32[pyarrow]")
int64 = i64 = pandas_dtype("int64[pyarrow]")
uint8 = u8 = pandas_dtype("uint8[pyarrow]")
uint16 = u16 = pandas_dtype("uint16[pyarrow]")
uint32 = u32 = pandas_dtype("uint32[pyarrow]")
uint64 = u64 = pandas_dtype("uint64[pyarrow]")
float16 = f16 = None
float32 = f32 = pandas_dtype("float32[pyarrow]")
float64 = f64 = pandas_dtype("float64[pyarrow]")
complex32 = c32 = None
complex64 = c64 = None
complex128 = c128 = None

# temporal types
duration_ms = pandas_dtype("duration[ms][pyarrow]")
duration_us = pandas_dtype("duration[us][pyarrow]")
duration_ns = pandas_dtype("duration[ns][pyarrow]")
timestamp_ms = pandas_dtype("timestamp[ms][pyarrow]")
timestamp_us = pandas_dtype("timestamp[us][pyarrow]")
timestamp_ns = pandas_dtype("timestamp[ns][pyarrow]")
timestamp_ms_utc = pandas_dtype("timestamp[ms, tz=UTC][pyarrow]")
timestamp_us_utc = pandas_dtype("timestamp[us, tz=UTC][pyarrow]")
timestamp_ns_utc = pandas_dtype("timestamp[ns, tz=UTC][pyarrow]")

# extra types
null = pandas_dtype("null[pyarrow]")
string = pandas_dtype("large_string[pyarrow]")

del pandas_dtype
