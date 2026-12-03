r"""Common numerical operations on pandas series."""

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
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_complex_dtype,
    is_float_dtype,
    is_object_dtype,
    pandas_dtype,
)
from pandas.api.typing import NAType
from pandas.api.typing.aliases import Dtype, DtypeObj, Scalar

type PandasScalar = Scalar | NAType


def _nullable_dtype(arrow_name: str, numpy_name: str, /) -> DtypeObj:
    r"""Resolve an Arrow dtype with a nullable NumPy-backed fallback."""
    try:
        return pd.ArrowDtype.construct_from_string(f"{arrow_name}[pyarrow]")
    except ImportError:
        return pandas_dtype(numpy_name)


class DataType(Enum):
    r"""Nullable numeric and temporal dtypes, with Arrow preferred."""

    bool = _nullable_dtype("bool", "boolean")
    int8 = _nullable_dtype("int8", "Int8")
    int16 = _nullable_dtype("int16", "Int16")
    int32 = _nullable_dtype("int32", "Int32")
    int64 = _nullable_dtype("int64", "Int64")
    uint8 = _nullable_dtype("uint8", "UInt8")
    uint16 = _nullable_dtype("uint16", "UInt16")
    uint32 = _nullable_dtype("uint32", "UInt32")
    uint64 = _nullable_dtype("uint64", "UInt64")
    float32 = _nullable_dtype("float32", "Float32")
    float64 = _nullable_dtype("float64", "Float64")

    duration_ms = _nullable_dtype("duration[ms]", "timedelta64[ms]")
    duration_us = _nullable_dtype("duration[us]", "timedelta64[us]")
    duration_ns = _nullable_dtype("duration[ns]", "timedelta64[ns]")
    timestamp_ms = _nullable_dtype("timestamp[ms]", "datetime64[ms]")
    timestamp_us = _nullable_dtype("timestamp[us]", "datetime64[us]")
    timestamp_ns = _nullable_dtype("timestamp[ns]", "datetime64[ns]")
    timestamp_ms_utc = _nullable_dtype("timestamp[ms, tz=UTC]", "datetime64[ms, UTC]")
    timestamp_us_utc = _nullable_dtype("timestamp[us, tz=UTC]", "datetime64[us, UTC]")
    timestamp_ns_utc = _nullable_dtype("timestamp[ns, tz=UTC]", "datetime64[ns, UTC]")


if not TYPE_CHECKING:
    __all__ += list(DataType.__members__)


def __getattr__(name: str, /) -> DtypeObj:
    try:
        return DataType[name].value
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return __all__


abs = pd.Series.abs  # ruff: ignore[A001]


def full_like(
    x: pd.Series[Any], fill_value: PandasScalar | None, /, *, dtype: Dtype | None = None
) -> pd.Series:
    r"""Fill a series with a scalar, retaining its index, name, and default dtype."""
    dtype = x.dtype if dtype is None else dtype
    if fill_value is None:
        values = pd.array([None], dtype=dtype).repeat(len(x))
        return pd.Series(values, index=x.index, name=x.name)
    return pd.Series(fill_value, index=x.index, name=x.name, dtype=dtype)


def zeros_like(x: pd.Series[Any], /, *, dtype: Dtype | None = None) -> pd.Series:
    r"""Create a series of zeros with the original index and name."""
    return full_like(x, 0, dtype=dtype)


def ones_like(x: pd.Series[Any], /, *, dtype: Dtype | None = None) -> pd.Series:
    r"""Create a series of ones with the original index and name."""
    return full_like(x, 1, dtype=dtype)


def where(
    condition: pd.Series[Any],
    x: pd.Series[Any] | PandasScalar | None,
    y: pd.Series[Any] | PandasScalar | None,
    /,
) -> pd.Series:
    r"""Select `x` for true, `y` for false, and a missing value for a null condition.

    Align by index and take the result index and name from the first series
    among `x`, `y`, and `condition`. Missing condition labels also produce missing
    results. NumPy-backed integer and boolean results use nullable pandas dtypes
    when the aligned condition contains missing values.
    """
    replace_when = not isinstance(x, pd.Series) and isinstance(y, pd.Series)
    base, other = (y, x) if replace_when else (x, y)
    if not isinstance(base, pd.Series):
        base = pd.Series(base, index=condition.index, name=condition.name)
    else:
        condition = condition.reindex(base.index)

    missing = condition.isna()
    result = base.mask(condition.eq(replace_when).fillna(value=False), other)
    if (
        isinstance(result.dtype, np.dtype)
        and result.dtype.kind in "biu"
        and missing.any()
    ):
        result = result.convert_dtypes()
    return result.mask(missing)


def is_nan(x: pd.Series[Any], /) -> pd.Series:
    r"""Detect NaNs, excluding nulls."""
    if is_float_dtype(x.dtype) or is_complex_dtype(x.dtype):
        return (x != x).fillna(value=False).astype(DataType.bool.value)
    if is_object_dtype(x.dtype):
        raise NotImplementedError
    return zeros_like(x, dtype=DataType.bool.value)


def is_null(x: pd.Series[Any], /) -> pd.Series:
    r"""Detect stored missing values, excluding floating-point NaNs."""
    return x.isna() & ~is_nan(x)


def equals(x: pd.Series[Any], y: pd.Series[Any], /, *, equal_nan: bool = False) -> bool:
    r"""Compare series indexes, dtypes, and values with optional NaN equality.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.dtype != y.dtype or not x.index.equals(y.index):
        return False

    x_null, y_null = is_null(x), is_null(y)
    equal = x.eq(y)
    if equal_nan:
        equal = equal | (is_nan(x) & is_nan(y))
    equal = equal.where(~(x_null | y_null), x_null & y_null)
    return bool(equal.fillna(value=False).all())


def nanmax(x: pd.Series[Any], /) -> PandasScalar:
    r"""Return the pandas maximum, ignoring NaNs and nulls."""
    return x.max(skipna=True)


def nanmin(x: pd.Series[Any], /) -> PandasScalar:
    r"""Return the pandas minimum, ignoring NaNs and nulls."""
    return x.min(skipna=True)


def nanmean(x: pd.Series[Any], /) -> PandasScalar:
    r"""Return the pandas mean, ignoring NaNs and nulls."""
    return x.mask(is_nan(x)).mean(skipna=True)


def nanstd(x: pd.Series[Any], /, *, correction: int = 0) -> PandasScalar:
    r"""Return the pandas standard deviation, ignoring NaNs and nulls."""
    return x.mask(is_nan(x)).std(skipna=True, ddof=correction)
