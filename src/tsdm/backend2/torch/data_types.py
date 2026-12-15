r"""Native numeric and boolean dtypes exposed by the PyTorch backend.

Contains native numeric and boolean dtypes exposed by the PyTorch backend.

"""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
]

from typing import Final, overload

import torch as pt
from torch import Tensor

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, DTypeError, Kind

from .aliases import DType


class DataTypes(metaclass=DataTypesMeta[DType]):
    r"""Native numeric and boolean dtypes exposed by the PyTorch backend."""

    # Array API default types
    # fmt: off
    bool =                        DTypeEntry( pt.bool      , Kind.BOOL    )
    u8   = uint8                = DTypeEntry( pt.uint8     , Kind.UINT    )
    u16  = uint16               = DTypeEntry( pt.uint16    , Kind.UINT    )
    u32  = uint32               = DTypeEntry( pt.uint32    , Kind.UINT    )
    u64  = uint64               = DTypeEntry( pt.uint64    , Kind.UINT    )
    i8   = int8                 = DTypeEntry( pt.int8      , Kind.INT     )
    i16  = int16      = short   = DTypeEntry( pt.int16     , Kind.INT     )
    i32  = int32      = int     = DTypeEntry( pt.int32     , Kind.INT     )
    i64  = int64      = long    = DTypeEntry( pt.int64     , Kind.INT     )
    f16  = float16    = half    = DTypeEntry( pt.float16   , Kind.FLOAT   )
    f32  = float32    = single  = DTypeEntry( pt.float32   , Kind.FLOAT   )
    f64  = float64    = double  = DTypeEntry( pt.float64   , Kind.FLOAT   )
    c32  = complex32  = chalf   = DTypeEntry( pt.complex32 , Kind.COMPLEX )
    c64  = complex64  = cfloat  = DTypeEntry( pt.complex64 , Kind.COMPLEX )
    c128 = complex128 = cdouble = DTypeEntry( pt.complex128, Kind.COMPLEX )
    # fmt: on

    BOOL: Final = frozenset({pt.bool})
    UINT: Final = frozenset({u8, u16, u32, u64})
    INT: Final = frozenset({i8, i16, i32, i64})
    FLOAT: Final = frozenset({f16, f32, f64})
    COMPLEX: Final = frozenset({c32, c64, c128})

    INTEGRAL: Final = UINT | INT
    FLOATING: Final = FLOAT | COMPLEX
    NUMERIC: Final = INTEGRAL | FLOATING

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


get_kind = DataTypes.get_kind


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Tensor | DType | str, /) -> DType: ...
def get_dtype(arg: Tensor | DType | str | None, /) -> DType | None:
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


def isdtype(dtype: DType, kind: (DType | str) | tuple[DType | str, ...]) -> bool:
    r"""Implements the `arary_api.isdtype` kernel."""
    targets = (kind,) if isinstance(kind, (pt.dtype, str)) else kind
    for target in targets:
        if isinstance(target, pt.dtype) and dtype == target:
            return True
        if DataTypes.get_kind(dtype) in Kind(target):
            return True
    return False


def _get_kind_consistent(arg: DType) -> Kind:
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
