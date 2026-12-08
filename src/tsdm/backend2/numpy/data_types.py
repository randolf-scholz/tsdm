r"""Native numeric, boolean, and temporal dtypes exposed by the NumPy backend."""

__all__ = [
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64",
    "complex64", "complex128",
    # temporal types
    "duration_ms", "duration_us", "duration_ns",
    "timestamp_ms", "timestamp_us", "timestamp_ns",
    # extra types
    "null", "string",
]  # fmt: skip

import numpy as np

# Array API default types
bool = np.dtype(np.bool_)  # ruff: ignore[A001]
int8 = np.dtype(np.int8)
int16 = np.dtype(np.int16)
int32 = np.dtype(np.int32)
int64 = np.dtype(np.int64)
uint8 = np.dtype(np.uint8)
uint16 = np.dtype(np.uint16)
uint32 = np.dtype(np.uint32)
uint64 = np.dtype(np.uint64)
float16 = np.dtype(np.float16)
float32 = np.dtype(np.float32)
float64 = np.dtype(np.float64)
complex64 = np.dtype(np.complex64)
complex128 = np.dtype(np.complex128)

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
