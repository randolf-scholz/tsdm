r"""Native numeric and boolean dtypes exposed by the PyTorch backend.

References:
    - [Array API data types](https://data-apis.org/array-api/latest/API_specification/data_types.html)
    - [Array API data type functions](https://data-apis.org/array-api/latest/API_specification/data_type_functions.html)
"""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
    "supports_nan",
    "supports_null",
]

from typing import overload

import torch as pt
from array_api_compat.torch import result_type
from torch import Tensor

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind, datatype

from .aliases import DataType


class DataTypes(metaclass=DataTypesMeta[DataType]):
    r"""Native numeric and boolean dtypes exposed by the PyTorch backend."""

    # Array API default types
    # fmt: off
    bool =                        datatype( pt.bool      , Kind.BOOL    )
    u8   = uint8      =           datatype( pt.uint8     , Kind.UINT    )
    u16  = uint16     =           datatype( pt.uint16    , Kind.UINT    )
    u32  = uint32     =           datatype( pt.uint32    , Kind.UINT    )
    u64  = uint64     =           datatype( pt.uint64    , Kind.UINT    )
    i8   = int8       =           datatype( pt.int8      , Kind.INT     )
    i16  = int16      = short   = datatype( pt.int16     , Kind.INT     )
    i32  = int32      = int     = datatype( pt.int32     , Kind.INT     )
    i64  = int64      = long    = datatype( pt.int64     , Kind.INT     )
    f16  = float16    = half    = datatype( pt.float16   , Kind.FLOAT   )
    f32  = float32    = single  = datatype( pt.float32   , Kind.FLOAT   )
    f64  = float64    = double  = datatype( pt.float64   , Kind.FLOAT   )
    c32  = complex32  = chalf   = datatype( pt.complex32 , Kind.COMPLEX )
    c64  = complex64  = cfloat  = datatype( pt.complex64 , Kind.COMPLEX )
    c128 = complex128 = cdouble = datatype( pt.complex128, Kind.COMPLEX )
    # fmt: on

    # extra types (excluded for now)
    # bfloat16 = bf16 = torch.bfloat16
    # bcomplex32 = bc32 = torch.bcomplex32
    #
    # float8_e4m3fn = f8_e4m3fn = torch.float8_e4m3fn
    # float8_e5m2 = f8_e5m2 = torch.float8_e5m2
    # float8_e4m3fnuz = f8_e4m3fnuz = torch.float8_e4m3fnuz
    # float8_e5m2fnuz = f8_e5m2fnuz = torch.float8_e5m2fnuz
    # float8_e8m0fnu = f8_e8m0fnu = torch.float8_e8m0fnu
    # float4_e2m1fn_x2 = f4_e2m1fn_x2 = torch.float4_e2m1fn_x2


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Tensor | DataType | str, /) -> DataType: ...
def get_dtype(arg: Tensor | DataType | str | None, /) -> DataType | None:
    r"""Resolve a PyTorch dtype from a tensor, dtype, or name."""
    match arg:
        case None | pt.dtype():
            return arg
        case Tensor():
            return arg.dtype
        case str(name):
            name = name.removeprefix("torch.")

            if (dtype := DataTypes.get(name)) is not None:
                return dtype

            if isinstance(dtype := getattr(pt, name, None), pt.dtype):
                return dtype
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def supports_null(_dtype: DataType | str, /) -> bool:
    r"""Return false for PyTorch tensor dtypes."""
    return False


def supports_nan(dtype: DataType | str, /) -> bool:
    r"""Detect floating-point and complex dtypes with a NaN representation."""
    if isinstance(dtype, str):
        dtype = DataTypes[dtype]
    return dtype.is_complex or (
        dtype.is_floating_point and dtype != pt.float4_e2m1fn_x2
    )


get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype


def _get_kind_consistent(arg: DataType) -> Kind:
    if arg is pt.bool:
        return Kind.BOOL
    if arg.is_complex:
        return Kind.COMPLEX
    if arg.is_floating_point:
        return Kind.FLOAT
    if arg.is_signed:
        assert arg in (pt.int8, pt.int16, pt.int32, pt.int64)
        return Kind.INT
    assert arg in (pt.uint8, pt.uint16, pt.uint32, pt.uint64)
    return Kind.UINT
