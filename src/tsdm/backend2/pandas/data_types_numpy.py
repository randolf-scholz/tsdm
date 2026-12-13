r"""NumPy-backed dtypes exposed by the pandas backend."""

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
bool = pandas_dtype("boolean")  # ruff: ignore[A001]
int8 = i8 = pandas_dtype("Int8")
int16 = i16 = pandas_dtype("Int16")
int32 = i32 = pandas_dtype("Int32")
int64 = i64 = pandas_dtype("Int64")
uint8 = u8 = pandas_dtype("UInt8")
uint16 = u16 = pandas_dtype("UInt16")
uint32 = u32 = pandas_dtype("UInt32")
uint64 = u64 = pandas_dtype("UInt64")
float16 = f16 = None
float32 = f32 = pandas_dtype("Float32")
float64 = f64 = pandas_dtype("Float64")
complex32 = c32 = None
complex64 = c64 = None  # there is no nullable Complex64
complex128 = c128 = None  # there is no nullable Complex128

# temporal types
duration_ms = pandas_dtype("timedelta64[ms]")
duration_us = pandas_dtype("timedelta64[us]")
duration_ns = pandas_dtype("timedelta64[ns]")
timestamp_ms = pandas_dtype("datetime64[ms]")
timestamp_us = pandas_dtype("datetime64[us]")
timestamp_ns = pandas_dtype("datetime64[ns]")
timestamp_ms_utc = pandas_dtype("datetime64[ms, UTC]")
timestamp_us_utc = pandas_dtype("datetime64[us, UTC]")
timestamp_ns_utc = pandas_dtype("datetime64[ns, UTC]")

# extra types
string = pandas_dtype("string[python]")
null = None

del pandas_dtype
