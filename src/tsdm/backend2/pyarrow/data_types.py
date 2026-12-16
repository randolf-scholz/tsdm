r"""Native dtypes exposed by the PyArrow backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
]

from typing import ClassVar, Final, overload

import pyarrow as pa
from pyarrow import Array, ChunkedArray

from tsdm.backend2.dtypes import DataTypesMeta, DTypeEntry, DTypeError, Kind

from .aliases import DType, DTypeArg


class DataTypes(metaclass=DataTypesMeta[DType]):
    r"""Native PyArrow dtypes and their aliases.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    null   = DTypeEntry(pa.null(),   Kind.NULL)
    bool   = DTypeEntry(pa.bool_(),  Kind.BOOL)
    binary = DTypeEntry(pa.binary(), Kind.BINARY)
    string = DTypeEntry(pa.string(), Kind.STRING)

    u8     = uint8   = DTypeEntry(pa.uint8(),   Kind.UINT)
    u16    = uint16  = DTypeEntry(pa.uint16(),  Kind.UINT)
    u32    = uint32  = DTypeEntry(pa.uint32(),  Kind.UINT)
    u64    = uint64  = DTypeEntry(pa.uint64(),  Kind.UINT)
    i8     = int8    = DTypeEntry(pa.int8(),    Kind.INT)
    i16    = int16   = DTypeEntry(pa.int16(),   Kind.INT)
    i32    = int32   = DTypeEntry(pa.int32(),   Kind.INT)
    i64    = int64   = DTypeEntry(pa.int64(),   Kind.INT)
    f32    = float32 = DTypeEntry(pa.float32(), Kind.FLOAT)
    f64    = float64 = DTypeEntry(pa.float64(), Kind.FLOAT)

    duration_ms      = DTypeEntry(pa.duration("ms"),            Kind.DURATION)
    duration_us      = DTypeEntry(pa.duration("us"),            Kind.DURATION)
    duration_ns      = DTypeEntry(pa.duration("ns"),            Kind.DURATION)
    timestamp_ms     = DTypeEntry(pa.timestamp("ms"),           Kind.TIMESTAMP)
    timestamp_us     = DTypeEntry(pa.timestamp("us"),           Kind.TIMESTAMP)
    timestamp_ns     = DTypeEntry(pa.timestamp("ns"),           Kind.TIMESTAMP)
    timestamp_ms_utc = DTypeEntry(pa.timestamp("ms", tz="UTC"), Kind.TIMESTAMP)
    timestamp_us_utc = DTypeEntry(pa.timestamp("us", tz="UTC"), Kind.TIMESTAMP)
    timestamp_ns_utc = DTypeEntry(pa.timestamp("ns", tz="UTC"), Kind.TIMESTAMP)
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
    DURATIONS: Final = frozenset({duration_ms, duration_us, duration_ns})
    TIMESTAMPS: Final = frozenset({timestamp_ms, timestamp_us, timestamp_ns})
    UTC_TIMESTAMPS: Final = frozenset({
        timestamp_ms_utc,
        timestamp_us_utc,
        timestamp_ns_utc,
    })

    INTEGRAL: Final = UINTS | INTS
    FLOATING: Final = FLOATS | CFLOATS
    NUMERIC: Final = INTEGRAL | FLOATING
    TEMPORAL: Final = DURATIONS | TIMESTAMPS | UTC_TIMESTAMPS

    @staticmethod
    @overload
    def get_dtype(arg: None, /) -> None: ...
    @staticmethod
    @overload
    def get_dtype(arg: Array | ChunkedArray | DTypeArg, /) -> DType: ...
    @staticmethod
    def get_dtype(arg: Array | ChunkedArray | DTypeArg | None, /) -> DType | None:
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

    @staticmethod
    def result_type(*arrays_and_dtypes: Array | DType) -> DType:
        r"""Return the common dtype, promoting booleans to integers or supported floats."""
        dtypes = [DataTypes.get_dtype(arg) for arg in arrays_and_dtypes]

        if (
            # Arrow can cast booleans to these types even though schema merging rejects them.
            pa.bool_() in dtypes
            and (
                non_boolean := [d for d in dtypes if d != pa.bool_() and d != pa.null()]
            )
            and all(
                pa.types.is_integer(dtype) or pa.types.is_floating(dtype)
                for dtype in non_boolean
            )
        ):
            dtypes = non_boolean

        schemas = [pa.schema({"x": dtype}) for dtype in dtypes]
        schema = pa.unify_schemas(schemas, promote_options="permissive")
        return schema[0].type


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
