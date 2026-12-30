r"""NumPy Array API namespace with TSDM extensions."""

__all__ = ["aliases", "data_types", "kernels", "reductions"]

from typing import TYPE_CHECKING

import array_api_compat.numpy as xp
from array_api_compat.numpy import *  # ruff: ignore[F403]

if TYPE_CHECKING:
    # array-api-compat clones these exports dynamically.
    from numpy import (
        abs as abs,  # ruff: ignore[A004]]
        broadcast_arrays as broadcast_arrays,
        broadcast_to as broadcast_to,
        isfinite as isfinite,
        isinf as isinf,
        isnan as isnan,
        result_type as result_type,
        shape as shape,
        where as where,
    )

from . import aliases, data_types, kernels, reductions
from .aliases import *  # ruff: ignore[F403]
from .data_types import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]
from .reductions import *  # ruff: ignore[F403]

__all__ += aliases.__all__
__all__ += data_types.__all__
__all__ += [
    "string", "binary",
    # Array API datatypes
    "bool",
    "uint8", "uint16", "uint32", "uint64",
    "int8", "int16", "int32", "int64",
    "float16", "float32", "float64",
    "complex32", "complex64", "complex128",
    # aliases
    "u8", "u16", "u32", "u64",
    "i8", "i16", "i32", "i64",
    "f16", "f32", "f64",
    "c32", "c64", "c128",
    # temporal types
    "duration_ms", "duration_us", "duration_ns",
    "timestamp_ms", "timestamp_us", "timestamp_ns",
]  # fmt: skip
__all__ += kernels.__all__
__all__ += reductions.__all__
__all__ += xp.__all__

if not TYPE_CHECKING:
    # de-duplicate __all__  (we override nanmean, nanmax, etc.)
    __all__ = list(dict.fromkeys(__all__))
del TYPE_CHECKING, xp

# fmt: off
# Keep the module-level dtype exports backed by the registry.
bool   = data_types.DataTypes.bool  # ruff: ignore[A001]
binary = data_types.DataTypes.binary
string = data_types.DataTypes.string

u8   = uint8      = data_types.DataTypes.u8
u16  = uint16     = data_types.DataTypes.u16
u32  = uint32     = data_types.DataTypes.u32
u64  = uint64     = data_types.DataTypes.u64
i8   = int8       = data_types.DataTypes.i8
i16  = int16      = data_types.DataTypes.i16
i32  = int32      = data_types.DataTypes.i32
i64  = int64      = data_types.DataTypes.i64
f16  = float16    = data_types.DataTypes.f16
f32  = float32    = data_types.DataTypes.f32
f64  = float64    = data_types.DataTypes.f64
c32  = complex32  = data_types.DataTypes.c32
c64  = complex64  = data_types.DataTypes.c64
c128 = complex128 = data_types.DataTypes.c128

duration_ms  = data_types.DataTypes.duration_ms
duration_us  = data_types.DataTypes.duration_us
duration_ns  = data_types.DataTypes.duration_ns
timestamp_ms = data_types.DataTypes.timestamp_ms
timestamp_us = data_types.DataTypes.timestamp_us
timestamp_ns = data_types.DataTypes.timestamp_ns
# fmt: on


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))
