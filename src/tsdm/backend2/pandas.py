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
from pandas.api.types import is_complex_dtype, is_float_dtype, is_object_dtype
from pandas.api.typing import NAType
from pandas.api.typing.aliases import Dtype, Scalar

type PandasScalar = Scalar | NAType


class DataType(Enum):
    r"""NumPy-backed numeric dtypes available in pandas series."""

    bool = np.dtype("bool")
    int8 = np.dtype("int8")
    int16 = np.dtype("int16")
    int32 = np.dtype("int32")
    int64 = np.dtype("int64")
    uint8 = np.dtype("uint8")
    uint16 = np.dtype("uint16")
    uint32 = np.dtype("uint32")
    uint64 = np.dtype("uint64")
    float16 = np.dtype("float16")
    float32 = np.dtype("float32")
    float64 = np.dtype("float64")
    if hasattr(np, "float96"):
        float96 = np.dtype(np.float96)
    if hasattr(np, "float128"):
        float128 = np.dtype(np.float128)
    complex64 = np.dtype("complex64")
    complex128 = np.dtype("complex128")
    if hasattr(np, "complex192"):
        complex192 = np.dtype(np.complex192)
    if hasattr(np, "complex256"):
        complex256 = np.dtype(np.complex256)


if not TYPE_CHECKING:
    __all__ += list(DataType.__members__)


def __getattr__(name: str, /) -> np.dtype:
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
    if isinstance(x, pd.Series):
        values, other, replace_when = x, y, False
    elif isinstance(y, pd.Series):
        values, other, replace_when = y, x, True
    else:
        values = pd.Series(x, index=condition.index, name=condition.name)
        other, replace_when = y, False

    condition = condition.reindex(values.index)
    replace = condition.eq(replace_when).fillna(value=False)
    result = values.mask(replace, other)
    missing = condition.isna()
    if not missing.any():
        return result
    if isinstance(result.dtype, np.dtype) and result.dtype.kind in "biu":
        result = result.convert_dtypes()
    return result.mask(missing)


def is_nan(x: pd.Series[Any], /) -> pd.Series:
    r"""Detect NaNs, excluding nulls."""
    if is_float_dtype(x.dtype) or is_complex_dtype(x.dtype):
        return (x != x).fillna(False)  # ruff: ignore[FBT003]
    if is_object_dtype(x.dtype):
        raise NotImplementedError
    return zeros_like(x, dtype=DataType.bool)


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
