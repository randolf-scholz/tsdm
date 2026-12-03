r"""Common numerical operations on Polars series."""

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

from enum import Enum
from typing import TYPE_CHECKING

import polars as pl

type PolarsDtype = pl.DataType | type[pl.DataType]


class DataType(Enum):
    r"""Nullable numeric and temporal dtypes available in Polars series."""

    bool = pl.Boolean
    int8 = pl.Int8
    int16 = pl.Int16
    int32 = pl.Int32
    int64 = pl.Int64
    int128 = pl.Int128
    uint8 = pl.UInt8
    uint16 = pl.UInt16
    uint32 = pl.UInt32
    uint64 = pl.UInt64
    uint128 = pl.UInt128
    float16 = pl.Float16
    float32 = pl.Float32
    float64 = pl.Float64
    decimal = pl.Decimal()
    duration_ms = pl.Duration("ms")
    duration_us = pl.Duration("us")
    duration_ns = pl.Duration("ns")
    timestamp_ms = pl.Datetime("ms")
    timestamp_us = pl.Datetime("us")
    timestamp_ns = pl.Datetime("ns")
    timestamp_ms_utc = pl.Datetime("ms", time_zone="UTC")
    timestamp_us_utc = pl.Datetime("us", time_zone="UTC")
    timestamp_ns_utc = pl.Datetime("ns", time_zone="UTC")


if not TYPE_CHECKING:
    __all__ += list(DataType.__members__)


def __getattr__(name: str, /) -> PolarsDtype:
    try:
        return DataType[name].value
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return __all__


abs = pl.Series.abs  # ruff: ignore[A001]
is_null = pl.Series.is_null
is_nan = pl.Series.is_nan
nanmax = pl.Series.max
nanmin = pl.Series.min


def nanmean(x: pl.Series, /) -> float | None:
    r"""Return the Polars mean, ignoring NaNs and nulls."""
    return x.drop_nans().mean()


def nanstd(x: pl.Series, /, *, correction: int = 0) -> float | None:
    r"""Return the Polars standard deviation, ignoring NaNs and nulls."""
    return x.drop_nans().std(ddof=correction)


def full_like(
    x: pl.Series, fill_value: object, /, *, dtype: PolarsDtype | None = None
) -> pl.Series:
    r"""Fill a series with a scalar, retaining its length, name, and default dtype."""
    dtype = x.dtype if dtype is None else dtype
    value = pl.lit(fill_value, dtype=dtype)
    return pl.repeat(value, len(x), dtype=dtype, eager=True).rename(x.name)


def zeros_like(x: pl.Series, /, *, dtype: PolarsDtype | None = None) -> pl.Series:
    r"""Create a series of zeros with the original length and name."""
    return full_like(x, 0, dtype=dtype)


def ones_like(x: pl.Series, /, *, dtype: PolarsDtype | None = None) -> pl.Series:
    r"""Create a series of ones with the original length and name."""
    return full_like(x, 1, dtype=dtype)


def where(condition: pl.Series, x: object, y: object, /) -> pl.Series:
    r"""Select `x` for true, `y` for false, and null for a null condition.

    Take the result name from the first series among `x`, `y`, and `condition`.
    """
    name = next(s.name for s in (x, y, condition) if isinstance(s, pl.Series))

    predicate = pl.lit(condition)
    result = pl.when(predicate).then(pl.lit(x)).when(~predicate).then(pl.lit(y))
    return pl.select(result.alias(name)).to_series()


def equals(x: pl.Series, y: pl.Series, /, *, equal_nan: bool = False) -> bool:
    r"""Compare series values, matching nulls and optionally NaNs.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    return x.equals(y) and (equal_nan or not x.dtype.is_float() or not x.is_nan().any())
