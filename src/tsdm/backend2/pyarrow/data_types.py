r"""Native dtypes exposed by the PyArrow backend.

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
from pyarrow import Array, ChunkedArray

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind, datatype

from .aliases import DataType


class DataTypes(metaclass=DataTypesMeta[DataType]):
    r"""Native PyArrow dtypes and their aliases.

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
    null   = datatype(pa.null(),   Kind.NULL)
    bool   = datatype(pa.bool_(),  Kind.BOOL)
    binary = datatype(pa.binary(), Kind.BINARY)
    string = datatype(pa.string(), Kind.STRING)

    u8   = uint8      = datatype(pa.uint8(),   Kind.UINT)
    u16  = uint16     = datatype(pa.uint16(),  Kind.UINT)
    u32  = uint32     = datatype(pa.uint32(),  Kind.UINT)
    u64  = uint64     = datatype(pa.uint64(),  Kind.UINT)
    i8   = int8       = datatype(pa.int8(),    Kind.INT)
    i16  = int16      = datatype(pa.int16(),   Kind.INT)
    i32  = int32      = datatype(pa.int32(),   Kind.INT)
    i64  = int64      = datatype(pa.int64(),   Kind.INT)
    f16  = float16    = None
    f32  = float32    = datatype(pa.float32(), Kind.FLOAT)
    f64  = float64    = datatype(pa.float64(), Kind.FLOAT)
    c32  = complex32  = None
    c64  = complex64  = None
    c128 = complex128 = None

    duration_ms      = datatype(pa.duration("ms"),            Kind.DURATION)
    duration_us      = datatype(pa.duration("us"),            Kind.DURATION)
    duration_ns      = datatype(pa.duration("ns"),            Kind.DURATION)
    timestamp_ms     = datatype(pa.timestamp("ms"),           Kind.TIMESTAMP)
    timestamp_us     = datatype(pa.timestamp("us"),           Kind.TIMESTAMP)
    timestamp_ns     = datatype(pa.timestamp("ns"),           Kind.TIMESTAMP)
    timestamp_ms_utc = datatype(pa.timestamp("ms", tz="UTC"), Kind.TIMESTAMP)
    timestamp_us_utc = datatype(pa.timestamp("us", tz="UTC"), Kind.TIMESTAMP)
    timestamp_ns_utc = datatype(pa.timestamp("ns", tz="UTC"), Kind.TIMESTAMP)
    # fmt: on


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Array | ChunkedArray | DataType | str, /) -> DataType: ...
def get_dtype(arg: Array | ChunkedArray | DataType | str | None, /) -> DataType | None:
    r"""Resolve a PyArrow dtype from an array, dtype, or name."""
    match arg:
        case None | pa.DataType():
            return arg
        case Array(type=dtype) | ChunkedArray(type=dtype):
            return dtype
        case str(name):
            if (dtype := DataTypes.get(name)) is not None:
                return dtype
            if getattr(DataTypes, name, ...) is None:
                raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
            try:
                return pa.type_for_alias(name)
            except ValueError:
                pass
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def result_type(*arrays_and_dtypes: Array | DataType) -> DataType:
    r"""Return the common dtype, promoting booleans to integers or supported floats."""
    dtypes = [DataTypes[get_dtype(arg)] for arg in arrays_and_dtypes]

    if (
        # Arrow can cast booleans to these types even though schema merging rejects them.
        pa.bool_() in dtypes
        and (non_boolean := [d for d in dtypes if d != pa.bool_() and d != pa.null()])
        and all(
            pa.types.is_integer(dtype) or pa.types.is_floating(dtype)
            for dtype in non_boolean
        )
    ):
        dtypes = non_boolean

    schemas = [pa.schema({"x": dtype}) for dtype in dtypes]
    schema = pa.unify_schemas(schemas, promote_options="permissive")
    return schema[0].type


def supports_null(_dtype: DataType | str, /) -> bool:
    r"""Return true for PyArrow array dtypes."""
    return True


def supports_nan(dtype: DataType | str, /) -> bool:
    r"""Detect floating-point dtypes."""
    if isinstance(dtype, str):
        dtype = DataTypes[dtype]
    return pa.types.is_floating(dtype)


get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
