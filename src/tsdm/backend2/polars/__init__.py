r"""Common numerical operations on Polars series.

The `DataTypes` registry groups native Polars dtypes, such as
`DataTypes.float32` and `DataTypes.timestamp_ms_utc`.
"""

__all__ = ["aliases", "data_types", "kernels", "reductions"]

from typing import TYPE_CHECKING

from . import aliases, data_types, kernels, reductions
from .aliases import *  # ruff: ignore[F403]
from .data_types import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]
from .reductions import *  # ruff: ignore[F403]

__all__ += aliases.__all__
__all__ += data_types.__all__
__all__ += [
    "null", "string", "binary",
    # Array API datatypes
    "bool",
    "uint8", "uint16", "uint32", "uint64", "uint128",
    "int8", "int16", "int32", "int64", "int128",
    "float16", "float32", "float64",
    "complex32", "complex64", "complex128",
    # aliases
    "u8", "u16", "u32", "u64", "u128",
    "i8", "i16", "i32", "i64", "i128",
    "f16", "f32", "f64",
    "c32", "c64", "c128",
    # temporal types
    "duration_ms", "duration_us", "duration_ns",
    "timestamp_ms", "timestamp_us", "timestamp_ns",
    "timestamp_ms_utc", "timestamp_us_utc", "timestamp_ns_utc",
]  # fmt: skip
__all__ += kernels.__all__
__all__ += reductions.__all__

if not TYPE_CHECKING:
    __all__ = list(dict.fromkeys(__all__))
del TYPE_CHECKING

# fmt: off
null   = data_types.DataTypes.null
bool   = data_types.DataTypes.bool  # ruff: ignore[A001]
string = data_types.DataTypes.string
binary = data_types.DataTypes.binary

u8   = uint8      = data_types.DataTypes.u8
u16  = uint16     = data_types.DataTypes.u16
u32  = uint32     = data_types.DataTypes.u32
u64  = uint64     = data_types.DataTypes.u64
u128 = uint128    = data_types.DataTypes.u128
i8   = int8       = data_types.DataTypes.i8
i16  = int16      = data_types.DataTypes.i16
i32  = int32      = data_types.DataTypes.i32
i64  = int64      = data_types.DataTypes.i64
i128 = int128     = data_types.DataTypes.i128
f16  = float16    = data_types.DataTypes.f16
f32  = float32    = data_types.DataTypes.f32
f64  = float64    = data_types.DataTypes.f64
c32  = complex32  = data_types.DataTypes.c32
c64  = complex64  = data_types.DataTypes.c64
c128 = complex128 = data_types.DataTypes.c128

duration_ms       = data_types.DataTypes.duration_ms
duration_us       = data_types.DataTypes.duration_us
duration_ns       = data_types.DataTypes.duration_ns
timestamp_ms      = data_types.DataTypes.timestamp_ms
timestamp_us      = data_types.DataTypes.timestamp_us
timestamp_ns      = data_types.DataTypes.timestamp_ns
timestamp_ms_utc  = data_types.DataTypes.timestamp_ms_utc
timestamp_us_utc  = data_types.DataTypes.timestamp_us_utc
timestamp_ns_utc  = data_types.DataTypes.timestamp_ns_utc
# fmt: on


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))
