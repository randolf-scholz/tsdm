r"""Namespace for nullable NumPy-backed pandas series."""

__all__ = ["aliases", "data_types"]

from typing import TYPE_CHECKING

from tsdm.backend2.pandas import common, reductions, shared_kernels
from tsdm.backend2.pandas.common import *  # ruff: ignore[F403]
from tsdm.backend2.pandas.reductions import *  # ruff: ignore[F403]
from tsdm.backend2.pandas.shared_kernels import *  # ruff: ignore[F403]

from . import aliases, data_types, kernels
from .aliases import *  # ruff: ignore[F403]
from .data_types import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]

__all__ += aliases.__all__
__all__ += data_types.__all__
__all__ += [
    "string",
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
    # extra aliases
    "boolean",
    "Uint8", "Uint16", "Uint32", "Uint64",
    "Int8", "Int16", "Int32", "Int64",
    "Float16", "Float32", "Float64",
    "Complex32", "Complex64", "Complex128",
]  # fmt: skip
__all__ += kernels.__all__
__all__ += common.__all__
__all__ += shared_kernels.__all__
__all__ += reductions.__all__

if not TYPE_CHECKING:
    __all__ = list(dict.fromkeys(__all__))
del TYPE_CHECKING, shared_kernels, reductions, common

# fmt: off
bool = boolean = data_types.DataTypes.bool  # ruff: ignore[A001]

u8   = uint8      = Uint8      = data_types.DataTypes.u8
u16  = uint16     = Uint16     = data_types.DataTypes.u16
u32  = uint32     = Uint32     = data_types.DataTypes.u32
u64  = uint64     = Uint64     = data_types.DataTypes.u64
i8   = int8       = Int8       = data_types.DataTypes.i8
i16  = int16      = Int16      = data_types.DataTypes.i16
i32  = int32      = Int32      = data_types.DataTypes.i32
i64  = int64      = Int64      = data_types.DataTypes.i64
f16  = float16    = Float16    = data_types.DataTypes.f16
f32  = float32    = Float32    = data_types.DataTypes.f32
f64  = float64    = Float64    = data_types.DataTypes.f64
c32  = complex32  = Complex32  = data_types.DataTypes.c32
c64  = complex64  = Complex64  = data_types.DataTypes.c64
c128 = complex128 = Complex128 = data_types.DataTypes.c128

string = data_types.DataTypes.string
# fmt: on


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this namespace by its module name."""
    return __import__, (__name__, None, None, ("",))
