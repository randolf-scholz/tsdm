r"""Arrow-backed nullable dtypes exposed by the pandas backend.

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

import pyarrow as pa
from pandas import ArrowDtype, Series

from tsdm.backend2.dtypes import DataTypesMeta, Kind, datatype
from tsdm.backend2.pandas import common

from .aliases import DataType


class DataTypes(metaclass=DataTypesMeta[DataType]):
    r"""Arrow-backed pandas dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    f16: ClassVar[None]
    float16: ClassVar[None]
    c32: ClassVar[None]
    complex32: ClassVar[None]
    c64: ClassVar[None]
    complex64: ClassVar[None]
    c128: ClassVar[None]
    complex128: ClassVar[None]

    # fmt: off
    null   = datatype( ArrowDtype(pa.null())        , Kind.NULL  , aliases=("null[pyarrow]",) )
    bool   = datatype( ArrowDtype(pa.bool_())       , Kind.BOOL  , aliases=("bool[pyarrow]",) )
    string = datatype( ArrowDtype(pa.large_string()), Kind.STRING, aliases=("large_string[pyarrow]",) )
    binary = datatype( ArrowDtype(pa.large_binary()), Kind.BINARY, aliases=("large_binary[pyarrow]",) )

    u8   = uint8      = datatype( ArrowDtype(pa.uint8())  , Kind.UINT,  aliases=("uint8[pyarrow]"  ,) )
    u16  = uint16     = datatype( ArrowDtype(pa.uint16()) , Kind.UINT,  aliases=("uint16[pyarrow]" ,) )
    u32  = uint32     = datatype( ArrowDtype(pa.uint32()) , Kind.UINT,  aliases=("uint32[pyarrow]" ,) )
    u64  = uint64     = datatype( ArrowDtype(pa.uint64()) , Kind.UINT,  aliases=("uint64[pyarrow]" ,) )
    i8   = int8       = datatype( ArrowDtype(pa.int8())   , Kind.INT,   aliases=("int8[pyarrow]"   ,) )
    i16  = int16      = datatype( ArrowDtype(pa.int16())  , Kind.INT,   aliases=("int16[pyarrow]"  ,) )
    i32  = int32      = datatype( ArrowDtype(pa.int32())  , Kind.INT,   aliases=("int32[pyarrow]"  ,) )
    i64  = int64      = datatype( ArrowDtype(pa.int64())  , Kind.INT,   aliases=("int64[pyarrow]"  ,) )
    f16  = float16    = None
    f32  = float32    = datatype( ArrowDtype(pa.float32()), Kind.FLOAT, aliases=("float32[pyarrow]",) )
    f64  = float64    = datatype( ArrowDtype(pa.float64()), Kind.FLOAT, aliases=("float64[pyarrow]",) )
    c32  = complex32  = None
    c64  = complex64  = None
    c128 = complex128 = None

    duration_ms      = datatype( ArrowDtype(pa.duration("ms")),  Kind.DURATION, aliases=("duration[ms][pyarrow]",) )
    duration_us      = datatype( ArrowDtype(pa.duration("us")),  Kind.DURATION, aliases=("duration[us][pyarrow]",) )
    duration_ns      = datatype( ArrowDtype(pa.duration("ns")),  Kind.DURATION, aliases=("duration[ns][pyarrow]",) )
    timestamp_ms     = datatype( ArrowDtype(pa.timestamp("ms")), Kind.TIMESTAMP, aliases=("timestamp[ms][pyarrow]",) )
    timestamp_us     = datatype( ArrowDtype(pa.timestamp("us")), Kind.TIMESTAMP, aliases=("timestamp[us][pyarrow]",) )
    timestamp_ns     = datatype( ArrowDtype(pa.timestamp("ns")), Kind.TIMESTAMP, aliases=("timestamp[ns][pyarrow]",) )
    timestamp_ms_utc = datatype( ArrowDtype(pa.timestamp("ms", tz="UTC")), Kind.TIMESTAMP )
    timestamp_us_utc = datatype( ArrowDtype(pa.timestamp("us", tz="UTC")), Kind.TIMESTAMP )
    timestamp_ns_utc = datatype( ArrowDtype(pa.timestamp("ns", tz="UTC")), Kind.TIMESTAMP )
    # fmt: on


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Series | DataType | str, /) -> DataType: ...
def get_dtype(arg: Series | DataType | str | None, /) -> DataType | None:
    r"""Resolve a dtype using the Arrow-backed pandas namespace's aliases."""
    return common.get_dtype(arg, dtype_backend=DataTypes)


def result_type(*arrays_and_dtypes: Series | DataType) -> DataType:
    return common.result_type(*arrays_and_dtypes, dtype_backend=DataTypes)


def supports_null(dtype: DataType | str, /) -> bool:
    r"""Return whether the dtype can store a pandas null."""
    return common.supports_null(DataTypes[dtype])


def supports_nan(dtype: DataType | str, /) -> bool:
    r"""Return whether the dtype can store a NaN or native NaT."""
    return common.supports_nan(DataTypes[dtype])


get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
