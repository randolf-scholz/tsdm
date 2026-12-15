r"""Native numeric, boolean, and temporal dtypes exposed by the NumPy backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
]

import builtins
from typing import overload

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, DTypeError, Kind


class DataTypes(metaclass=DataTypesMeta[np.dtype]):
    r"""Native numeric, boolean, string, and temporal NumPy dtypes.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    bool =              DTypeEntry(np.dtype(np.bool_),         Kind.BOOL)
    u8   = uint8      = DTypeEntry(np.dtype(np.uint8),         Kind.UINT)
    u16  = uint16     = DTypeEntry(np.dtype(np.uint16),        Kind.UINT)
    u32  = uint32     = DTypeEntry(np.dtype(np.uint32),        Kind.UINT)
    u64  = uint64     = DTypeEntry(np.dtype(np.uint64),        Kind.UINT)
    i8   = int8       = DTypeEntry(np.dtype(np.int8),          Kind.INT)
    i16  = int16      = DTypeEntry(np.dtype(np.int16),         Kind.INT)
    i32  = int32      = DTypeEntry(np.dtype(np.int32),         Kind.INT)
    i64  = int64      = DTypeEntry(np.dtype(np.int64),         Kind.INT)
    f16  = float16    = DTypeEntry(np.dtype(np.float16),       Kind.FLOAT)
    f32  = float32    = DTypeEntry(np.dtype(np.float32),       Kind.FLOAT)
    f64  = float64    = DTypeEntry(np.dtype(np.float64),       Kind.FLOAT)
    c64  = complex64  = DTypeEntry(np.dtype(np.complex64),     Kind.COMPLEX)
    c128 = complex128 = DTypeEntry(np.dtype(np.complex128),    Kind.COMPLEX)

    duration_ms       = DTypeEntry(np.dtype("timedelta64[ms]"), Kind.DURATION)
    duration_us       = DTypeEntry(np.dtype("timedelta64[us]"), Kind.DURATION)
    duration_ns       = DTypeEntry(np.dtype("timedelta64[ns]"), Kind.DURATION)
    timestamp_ms      = DTypeEntry(np.dtype("datetime64[ms]"),  Kind.TIMESTAMP)
    timestamp_us      = DTypeEntry(np.dtype("datetime64[us]"),  Kind.TIMESTAMP)
    timestamp_ns      = DTypeEntry(np.dtype("datetime64[ns]"),  Kind.TIMESTAMP)
    string            = DTypeEntry(np.dtype(np.str_),           Kind.STRING)
    # fmt: on


get_kind = DataTypes.get_kind


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: NDArray | np.dtype | np.generic | str, /) -> np.dtype: ...
def get_dtype(arg: NDArray | np.dtype | np.generic | str | None, /) -> np.dtype | None:
    r"""Resolve a NumPy dtype from an array, scalar, dtype, or name."""
    match arg:
        case None | np.dtype():
            return arg
        case np.ndarray(dtype=dtype) | np.generic(dtype=dtype):
            return dtype
        case str(name):
            if (dtype := DataTypes.get(name)) is not None:
                return dtype
            if getattr(DataTypes, name, ...) is None:
                raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
            try:
                return np.dtype(name)
            except TypeError, ValueError:
                pass
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


type _DTypeSpec = np.dtype | type[np.generic]


def isdtype(
    dtype: _DTypeSpec, kind: _DTypeSpec | str | tuple[_DTypeSpec | str, ...]
) -> builtins.bool:
    r"""Check whether a dtype matches a dtype, registered alias, or named kind.

    Dtypes and aliases match by equality. Named kinds such as `string` take
    precedence over aliases with the same name. A tuple matches any entry.
    """
    dtype = np.dtype(dtype)
    try:
        dtype_kind = Kind(dtype.kind)  # pyrefly: ignore[bad-argument-type]
    except ValueError:
        dtype_kind = Kind.EMPTY

    targets = kind if isinstance(kind, tuple) else (kind,)
    for target in targets:
        if isinstance(target, str):
            try:
                target_kind = Kind(target)  # pyrefly: ignore[bad-argument-type]
            except ValueError:
                if (alias := DataTypes.get(target)) is None:
                    raise
                matches = dtype == alias
            else:
                matches = builtins.bool(dtype_kind & target_kind)
        else:
            matches = dtype == target
        if matches:
            return True
    return False
