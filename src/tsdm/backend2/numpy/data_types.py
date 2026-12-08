r"""Native numeric, boolean, and temporal dtypes exposed by the NumPy backend."""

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
    # extra types
    "null", "string",
]  # fmt: skip

import numpy as np

# Array API default types
bool = np.dtype(np.bool_)  # ruff: ignore[A001]
int8 = i8 = np.dtype(np.int8)
int16 = i16 = np.dtype(np.int16)
int32 = i32 = np.dtype(np.int32)
int64 = i64 = np.dtype(np.int64)
uint8 = u8 = np.dtype(np.uint8)
uint16 = u16 = np.dtype(np.uint16)
uint32 = u32 = np.dtype(np.uint32)
uint64 = u64 = np.dtype(np.uint64)
float16 = f16 = np.dtype(np.float16)  # provisional, may lack support
float32 = f32 = np.dtype(np.float32)
float64 = f64 = np.dtype(np.float64)
complex32 = c32 = None
complex64 = c64 = np.dtype(np.complex64)
complex128 = c128 = np.dtype(np.complex128)

# temporal types
duration_ms = np.dtype("timedelta64[ms]")
duration_us = np.dtype("timedelta64[us]")
duration_ns = np.dtype("timedelta64[ns]")
timestamp_ms = np.dtype("datetime64[ms]")
timestamp_us = np.dtype("datetime64[us]")
timestamp_ns = np.dtype("datetime64[ns]")

# extra types
null = None
string = np.dtype(np.str_)

del np
