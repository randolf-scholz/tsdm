r"""Common numerical operations on PyArrow arrays."""

__all__ = [
    "DataType",
    "abs",
    "equals",
    "full_like",
    "is_null",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "ones_like",
    "where",
    "zeros_like",
]

from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc


class DataType(Enum):
    r"""Nullable numeric and temporal dtypes available in PyArrow arrays."""

    bool = pa.bool_()
    int8 = pa.int8()
    int16 = pa.int16()
    int32 = pa.int32()
    int64 = pa.int64()
    uint8 = pa.uint8()
    uint16 = pa.uint16()
    uint32 = pa.uint32()
    uint64 = pa.uint64()
    float16 = pa.float16()
    float32 = pa.float32()
    float64 = pa.float64()
    duration_ms = pa.duration("ms")
    duration_us = pa.duration("us")
    duration_ns = pa.duration("ns")
    timestamp_ms = pa.timestamp("ms")
    timestamp_us = pa.timestamp("us")
    timestamp_ns = pa.timestamp("ns")
    timestamp_ms_utc = pa.timestamp("ms", tz="UTC")
    timestamp_us_utc = pa.timestamp("us", tz="UTC")
    timestamp_ns_utc = pa.timestamp("ns", tz="UTC")


if not TYPE_CHECKING:
    __all__ += list(DataType.__members__)


def __getattr__(name: str, /) -> pa.DataType:
    if name == "abs":
        return pc.abs
    try:
        return DataType[name].value
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return __all__


where: Callable[[pa.Array, object, object], pa.Array] = pc.if_else
# abs: Callable[[pa.Array], pa.Array] = pc.abs
is_nan: Callable[[pa.Array], pa.BooleanArray] = pc.is_nan
is_null: Callable[[pa.Array], pa.BooleanArray] = pc.is_null


def full_like(
    x: pa.Array, fill_value: object, /, *, dtype: pa.DataType | str | None = None
) -> pa.Array:
    r"""Fill an array with a scalar, retaining its length and default dtype."""
    if dtype is None:
        dtype = x.type
    if isinstance(dtype, str):
        dtype = pa.type_for_alias(dtype)
    if isinstance(fill_value, pa.Scalar):
        return pa.repeat(fill_value.cast(dtype), len(x))
    if dtype == DataType.bool.value and fill_value is not None:
        fill_value = bool(fill_value)
    scalar = pa.scalar(fill_value, type=dtype)
    return pa.repeat(scalar, len(x))


def zeros_like(x: pa.Array, /, *, dtype: pa.DataType | str | None = None) -> pa.Array:
    r"""Create an array of zeros with the original length."""
    return full_like(x, 0, dtype=dtype)


def ones_like(x: pa.Array, /, *, dtype: pa.DataType | str | None = None) -> pa.Array:
    r"""Create an array of ones with the original length."""
    return full_like(x, 1, dtype=dtype)


def equals(x: pa.Array, y: pa.Array, /, *, equal_nan: bool = False) -> bool:
    r"""Compare Arrow arrays, optionally matching NaNs in floating-point arrays.

    Compare null positions separately from NaN positions. Other Arrow types
    use the native equality rules.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.equals(y):
        return True
    if not equal_nan or x.type != y.type or not pa.types.is_floating(x.type):
        return False

    x_nan, y_nan = pc.is_nan(x), pc.is_nan(y)
    return x_nan.equals(y_nan) and pc.if_else(x_nan, None, x).equals(
        pc.if_else(y_nan, None, y)
    )


def nanmax(x: pa.Array, /) -> pa.Scalar:
    r"""Return the Arrow maximum, ignoring NaNs and nulls."""
    x = pc.if_else(x.is_nan(), None, x)
    return pc.max(x, skip_nulls=True)


def nanmin(x: pa.Array, /) -> pa.Scalar:
    r"""Return the Arrow minimum, ignoring NaNs and nulls."""
    x = pc.if_else(x.is_nan(), None, x)
    return pc.min(x, skip_nulls=True)


def nanmean(x: pa.Array, /) -> pa.Scalar:
    r"""Return the Arrow mean, ignoring NaNs and nulls."""
    x = pc.if_else(x.is_nan(), None, x)
    return pc.mean(x, skip_nulls=True)


def nanstd(x: pa.Array, /, *, correction: int = 0) -> pa.Scalar:
    r"""Return the Arrow standard deviation, ignoring NaNs and nulls."""
    x = pc.if_else(x.is_nan(), None, x)
    return pc.stddev(x, skip_nulls=True, ddof=correction)
