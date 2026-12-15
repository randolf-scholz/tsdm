r"""Native dtypes exposed by the PyArrow backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
]

from typing import Final, overload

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
    null   =           DTypeEntry(pa.null(),    Kind.NULL)
    string =           DTypeEntry(pa.string(),  Kind.STRING)
    bool   =           DTypeEntry(pa.bool_(),   Kind.BOOL)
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

    duration_ms      = DTypeEntry(pa.duration("ms"),             Kind.DURATION)
    duration_us      = DTypeEntry(pa.duration("us"),             Kind.DURATION)
    duration_ns      = DTypeEntry(pa.duration("ns"),             Kind.DURATION)
    timestamp_ms     = DTypeEntry(pa.timestamp("ms"),            Kind.TIMESTAMP)
    timestamp_us     = DTypeEntry(pa.timestamp("us"),            Kind.TIMESTAMP)
    timestamp_ns     = DTypeEntry(pa.timestamp("ns"),            Kind.TIMESTAMP)
    timestamp_ms_utc = DTypeEntry(pa.timestamp("ms", tz="UTC"),  Kind.TIMESTAMP)
    timestamp_us_utc = DTypeEntry(pa.timestamp("us", tz="UTC"),  Kind.TIMESTAMP)
    timestamp_ns_utc = DTypeEntry(pa.timestamp("ns", tz="UTC"),  Kind.TIMESTAMP)
    # fmt: on

    f16 = float16 = None
    c32 = complex32 = None
    c64 = complex64 = None
    c128 = complex128 = None

    BOOL: Final = frozenset({pa.bool_()})
    UINT: Final = frozenset({u8, u16, u32, u64})
    INT: Final = frozenset({i8, i16, i32, i64})
    FLOAT: Final = frozenset({f16, f32, f64})
    COMPLEX: Final = frozenset({})

    INTEGRAL: Final = UINT | INT
    FLOATING: Final = FLOAT | COMPLEX
    NUMERIC: Final = INTEGRAL | FLOATING
    TEMPORAL: Final = frozenset({
        duration_ms, duration_us, duration_ns,
        timestamp_ms, timestamp_us, timestamp_ns,
        timestamp_ms_utc, timestamp_us_utc, timestamp_ns_utc,
    })  # fmt: skip


get_kind = DataTypes.get_kind


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Array | ChunkedArray | DTypeArg, /) -> DType: ...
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


def isdtype(dtype: DType, kind: DTypeArg | tuple[DTypeArg, ...]) -> bool:
    r"""Check whether a dtype matches a dtype, registered alias, or named kind.

    Dtypes and aliases match by Arrow dtype equality. Named kinds take
    precedence over aliases with the same name. A tuple matches any entry.
    """
    dtype_kind = get_kind(dtype)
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
                matches = bool(dtype_kind & target_kind)
        else:
            matches = dtype == target
        if matches:
            return True
    return False
