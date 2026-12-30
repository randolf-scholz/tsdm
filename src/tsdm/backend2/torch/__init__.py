r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = ["aliases", "data_types", "kernels", "reductions"]

from typing import TYPE_CHECKING

import array_api_compat.torch as xp
from array_api_compat.torch import *  # ruff: ignore[F403]

if TYPE_CHECKING:
    # array-api-compat clones these exports dynamically.
    from torch import (
        abs as abs,  # ruff: ignore[A004]
        full_like as full_like,
        isfinite as isfinite,
        isinf as isinf,
        isnan as isnan,
        ones_like as ones_like,
        zeros_like as zeros_like,
    )


from . import aliases, data_types, kernels, reductions
from .aliases import *  # ruff: ignore[F403]
from .data_types import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]
from .reductions import *  # ruff: ignore[F403]

__all__ += aliases.__all__
__all__ += data_types.__all__
__all__ += [
    "u8",    "u16",    "u32",    "u64",
    "i8",    "i16",    "i32",    "i64",
    "f16",   "f32",    "f64",
    "c32",   "c64",   "c128",
]  # fmt: skip
__all__ += kernels.__all__
__all__ += reductions.__all__
__all__ += xp.__all__

if not TYPE_CHECKING:
    # de-duplicate __all__  (we override nanmean, split, etc.)
    __all__ = list(dict.fromkeys(__all__))
del TYPE_CHECKING, xp

# fmt: off
# export the Rust aliases
bool = data_types.DataTypes.bool  # ruff: ignore[A001]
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
# fmt: on


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))
