r"""NumPy-backed dtypes exposed by the pandas backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
]

from typing import ClassVar, Final, overload

import numpy as np
from pandas import Series

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, Kind
from tsdm.backend2.pandas import overrides
from tsdm.backend2.pandas.aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[np.dtype]):
    r"""NumPy-backed pandas dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    bool   = DTypeEntry(np.dtype(np.bool_),  Kind.BOOL)
    string = DTypeEntry(np.dtype(np.str_),   Kind.STRING)
    binary = DTypeEntry(np.dtype(np.bytes_), Kind.BINARY)

    u8     = uint8      = DTypeEntry(np.dtype(np.uint8),      Kind.UINT)
    u16    = uint16     = DTypeEntry(np.dtype(np.uint16),     Kind.UINT)
    u32    = uint32     = DTypeEntry(np.dtype(np.uint32),     Kind.UINT)
    u64    = uint64     = DTypeEntry(np.dtype(np.uint64),     Kind.UINT)
    i8     = int8       = DTypeEntry(np.dtype(np.int8),       Kind.INT)
    i16    = int16      = DTypeEntry(np.dtype(np.int16),      Kind.INT)
    i32    = int32      = DTypeEntry(np.dtype(np.int32),      Kind.INT)
    i64    = int64      = DTypeEntry(np.dtype(np.int64),      Kind.INT)
    f16    = float16    = DTypeEntry(np.dtype(np.float16),    Kind.FLOAT)
    f32    = float32    = DTypeEntry(np.dtype(np.float32),    Kind.FLOAT)
    f64    = float64    = DTypeEntry(np.dtype(np.float64),    Kind.FLOAT)
    c64    = complex64  = DTypeEntry(np.dtype(np.complex64),  Kind.COMPLEX)
    c128   = complex128 = DTypeEntry(np.dtype(np.complex128), Kind.COMPLEX)

    duration_ms  = DTypeEntry(np.dtype("timedelta64[ms]"), Kind.DURATION)
    duration_us  = DTypeEntry(np.dtype("timedelta64[us]"), Kind.DURATION)
    duration_ns  = DTypeEntry(np.dtype("timedelta64[ns]"), Kind.DURATION)
    timestamp_ms = DTypeEntry(np.dtype("datetime64[ms]"),  Kind.TIMESTAMP)
    timestamp_us = DTypeEntry(np.dtype("datetime64[us]"),  Kind.TIMESTAMP)
    timestamp_ns = DTypeEntry(np.dtype("datetime64[ns]"),  Kind.TIMESTAMP)
    # fmt: on

    complex32: ClassVar[None] = None
    c32: ClassVar[None] = None

    BOOLS: Final = frozenset({bool})  # ruff: ignore[A003]
    UINTS: Final = frozenset({u8, u16, u32, u64})
    INTS: Final = frozenset({i8, i16, i32, i64})
    FLOATS: Final = frozenset({f16, f32, f64})
    CFLOATS: Final = frozenset({c64, c128})
    DURATIONS: Final = frozenset({duration_ms, duration_us, duration_ns})
    TIMESTAMPS: Final = frozenset({timestamp_ms, timestamp_us, timestamp_ns})

    INTEGRAL: Final = UINTS | INTS
    FLOATING: Final = FLOATS | CFLOATS
    NUMERIC: Final = INTEGRAL | FLOATING
    TEMPORAL: Final = DURATIONS | TIMESTAMPS

    @staticmethod
    @overload
    def get_dtype(arg: None, /) -> None: ...
    @staticmethod
    @overload
    def get_dtype(arg: Series | DTypeArg, /) -> DType: ...
    @staticmethod
    def get_dtype(arg: Series | DTypeArg | None, /) -> DType | None:
        r"""Resolve a dtype using the NumPy-backed pandas namespace's aliases."""
        return overrides.get_dtype(arg, dtype_backend=DataTypes)

    @staticmethod
    def result_type(*arrays_and_dtypes: Series | DType) -> DType:
        return overrides.result_type(*arrays_and_dtypes, dtype_backend=DataTypes)


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
