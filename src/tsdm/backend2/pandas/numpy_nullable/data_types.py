r"""NumPy-backed dtypes exposed by the pandas backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
    "supports_nan",
    "supports_null",
]

import builtins
from typing import overload

import pandas as pd
from pandas import Series
from pandas.core.dtypes.dtypes import BaseMaskedDtype

from tsdm.backend2.dtypes import DataTypesMeta, Kind, datatype
from tsdm.backend2.pandas import common
from tsdm.backend2.pandas.aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[BaseMaskedDtype]):
    r"""NumPy-backed pandas dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    bool = boolean = datatype(pd.BooleanDtype(), Kind.BOOL)

    u8   = uint8      = Uint8      = datatype(pd.UInt8Dtype(),   Kind.UINT)
    u16  = uint16     = Uint16     = datatype(pd.UInt16Dtype(),  Kind.UINT)
    u32  = uint32     = Uint32     = datatype(pd.UInt32Dtype(),  Kind.UINT)
    u64  = uint64     = Uint64     = datatype(pd.UInt64Dtype(),  Kind.UINT)
    i8   = int8       = Int8       = datatype(pd.Int8Dtype(),    Kind.INT)
    i16  = int16      = Int16      = datatype(pd.Int16Dtype(),   Kind.INT)
    i32  = int32      = Int32      = datatype(pd.Int32Dtype(),   Kind.INT)
    i64  = int64      = Int64      = datatype(pd.Int64Dtype(),   Kind.INT)
    f16  = float16    = Float16    = None
    f32  = float32    = Float32    = datatype(pd.Float32Dtype(), Kind.FLOAT)
    f64  = float64    = Float64    = datatype(pd.Float64Dtype(), Kind.FLOAT)
    c32  = complex32  = Complex32  = None
    c64  = complex64  = Complex64  = None
    c128 = complex128 = Complex128 = None

    string = datatype(pd.StringDtype(storage="python"), Kind.STRING, ("string[python]",))
    # fmt: on

    @staticmethod
    @overload
    def get_dtype(arg: None, /) -> None: ...
    @staticmethod
    @overload
    def get_dtype(arg: Series | DTypeArg, /) -> DType: ...
    @staticmethod
    def get_dtype(arg: Series | DTypeArg | None, /) -> DType | None:
        r"""Resolve a dtype using the NumPy-backed pandas namespace's aliases."""
        return common.get_dtype(arg, dtype_backend=DataTypes)

    @staticmethod
    def result_type(*arrays_and_dtypes: Series | DType) -> DType:
        return common.result_type(*arrays_and_dtypes, dtype_backend=DataTypes)

    @staticmethod
    def supports_null(dtype: DType | str, /) -> builtins.bool:
        r"""Return whether the dtype can store a pandas null."""
        return common.supports_null(DataTypes[dtype])

    @staticmethod
    def supports_nan(dtype: DType | str, /) -> builtins.bool:
        r"""Return whether the dtype can store a NaN or native NaT."""
        return common.supports_nan(DataTypes[dtype])


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
supports_nan = DataTypes.supports_nan
supports_null = DataTypes.supports_null
