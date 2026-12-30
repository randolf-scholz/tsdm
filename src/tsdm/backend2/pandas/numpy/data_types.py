r"""NumPy-backed dtypes exposed by the pandas backend.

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

from typing import ClassVar, overload

import numpy as np
from pandas import Series

from tsdm.backend2.dtypes import DataTypesMeta, Kind, datatype
from tsdm.backend2.pandas import common

from .aliases import DataType


class DataTypes(metaclass=DataTypesMeta[DataType]):
    r"""NumPy-backed pandas dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    c32: ClassVar[None]
    complex32: ClassVar[None]

    # fmt: off
    bool   = datatype( np.dtype(np.bool_) , Kind.BOOL   )
    string = datatype( np.dtype(np.str_)  , Kind.STRING )
    binary = datatype( np.dtype(np.bytes_), Kind.BINARY )

    u8   = uint8      = datatype( np.dtype(np.uint8)     , Kind.UINT    )
    u16  = uint16     = datatype( np.dtype(np.uint16)    , Kind.UINT    )
    u32  = uint32     = datatype( np.dtype(np.uint32)    , Kind.UINT    )
    u64  = uint64     = datatype( np.dtype(np.uint64)    , Kind.UINT    )
    i8   = int8       = datatype( np.dtype(np.int8)      , Kind.INT     )
    i16  = int16      = datatype( np.dtype(np.int16)     , Kind.INT     )
    i32  = int32      = datatype( np.dtype(np.int32)     , Kind.INT     )
    i64  = int64      = datatype( np.dtype(np.int64)     , Kind.INT     )
    f16  = float16    = datatype( np.dtype(np.float16)   , Kind.FLOAT   )
    f32  = float32    = datatype( np.dtype(np.float32)   , Kind.FLOAT   )
    f64  = float64    = datatype( np.dtype(np.float64)   , Kind.FLOAT   )
    c32  = complex32  = None
    c64  = complex64  = datatype( np.dtype(np.complex64) , Kind.COMPLEX )
    c128 = complex128 = datatype( np.dtype(np.complex128), Kind.COMPLEX )

    duration_ms  = datatype( np.dtype("timedelta64[ms]"), Kind.DURATION )
    duration_us  = datatype( np.dtype("timedelta64[us]"), Kind.DURATION )
    duration_ns  = datatype( np.dtype("timedelta64[ns]"), Kind.DURATION )
    timestamp_ms = datatype( np.dtype("datetime64[ms]"),  Kind.TIMESTAMP )
    timestamp_us = datatype( np.dtype("datetime64[us]"),  Kind.TIMESTAMP )
    timestamp_ns = datatype( np.dtype("datetime64[ns]"),  Kind.TIMESTAMP )
    # fmt: on


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Series | DataType | str, /) -> DataType: ...
def get_dtype(arg: Series | DataType | str | None, /) -> DataType | None:
    r"""Resolve a dtype using the NumPy-backed pandas namespace's aliases."""
    return common.get_dtype(arg, dtype_backend=DataTypes)


def result_type(*arrays_and_dtypes: Series | DataType) -> DataType:
    return common.result_type(*arrays_and_dtypes, dtype_backend=DataTypes)


def supports_null(arg: DataType | str, /) -> bool:
    r"""Return whether the dtype can store a pandas null."""
    return common.supports_null(DataTypes[arg])


def supports_nan(arg: DataType | str, /) -> bool:
    r"""Return whether the dtype can store a NaN or native NaT."""
    return common.supports_nan(DataTypes[arg])


get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
