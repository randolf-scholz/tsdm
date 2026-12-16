r"""NumPy-backed dtypes exposed by the pandas backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
]

from typing import ClassVar, Final, overload

import pandas as pd
from pandas import Series
from pandas.core.dtypes.dtypes import BaseMaskedDtype

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, Kind
from tsdm.backend2.pandas import overrides
from tsdm.backend2.pandas.aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[BaseMaskedDtype]):
    r"""NumPy-backed pandas dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    bool   = DTypeEntry(pd.BooleanDtype(), Kind.BOOL)
    string = DTypeEntry(pd.StringDtype(storage="python"), Kind.STRING)

    u8     = uint8   = DTypeEntry(pd.UInt8Dtype(),   Kind.UINT)
    u16    = uint16  = DTypeEntry(pd.UInt16Dtype(),  Kind.UINT)
    u32    = uint32  = DTypeEntry(pd.UInt32Dtype(),  Kind.UINT)
    u64    = uint64  = DTypeEntry(pd.UInt64Dtype(),  Kind.UINT)
    i8     = int8    = DTypeEntry(pd.Int8Dtype(),    Kind.INT)
    i16    = int16   = DTypeEntry(pd.Int16Dtype(),   Kind.INT)
    i32    = int32   = DTypeEntry(pd.Int32Dtype(),   Kind.INT)
    i64    = int64   = DTypeEntry(pd.Int64Dtype(),   Kind.INT)
    f32    = float32 = DTypeEntry(pd.Float32Dtype(), Kind.FLOAT)
    f64    = float64 = DTypeEntry(pd.Float64Dtype(), Kind.FLOAT)
    # fmt: on

    f16: ClassVar[None] = None
    c32: ClassVar[None] = None
    c64: ClassVar[None] = None
    c128: ClassVar[None] = None
    float16: ClassVar[None] = None
    complex32: ClassVar[None] = None
    complex64: ClassVar[None] = None
    complex128: ClassVar[None] = None

    BOOLS: Final = frozenset({bool})  # ruff: ignore[A003]
    UINTS: Final = frozenset({u8, u16, u32, u64})
    INTS: Final = frozenset({i8, i16, i32, i64})
    FLOATS: Final = frozenset({f16, f32, f64})
    CFLOATS: Final = frozenset({})

    INTEGRAL: Final = UINTS | INTS
    FLOATING: Final = FLOATS | CFLOATS
    NUMERIC: Final = INTEGRAL | FLOATING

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
