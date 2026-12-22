r"""Kernels for the Arrow-backed pandas namespace."""

__all__ = [
    "array_equal",
    "asarray",
    "astype",
    "sign",
]

from typing import Any

import pyarrow.compute as pc
from pandas import Index, Series

from tsdm.backend2.common import generic_array_equal
from tsdm.backend2.pandas import common

from .aliases import DataType, DeviceType as Device
from .data_types import DataTypes, result_type


def asarray(
    obj: Any,
    /,
    *,
    name: str | None = None,
    index: Index | None = None,
    dtype: DataType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
) -> Series:
    r"""Convert input to a Series, using Arrow storage for dtype inference."""
    return common.asarray(
        obj,
        name=name,
        index=index,
        dtype=dtype,
        device=device,
        copy=copy,
        dtype_backend=DataTypes,
    )


def astype(
    x: Series,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast a Series, resolving dtype names through the Arrow registry."""
    return common.astype(
        x,
        dtype,
        copy=copy,
        device=device,
        dtype_backend=DataTypes,
    )


def sign(x: Series, /) -> Series:
    r"""Return the elementwise sign using the Series' Arrow storage."""
    array = x.array.__arrow_array__()
    signed = pc.sign(array).cast(array.type)
    result = Series(signed, dtype=x.dtype, index=x.index, name=x.name)
    return result.__finalize__(x)


def array_equal(
    x: Series,
    y: Series,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    r"""Compare series indexes, dtypes, and values, optionally matching NaNs and NaTs.

    Compare NaN and NaT positions separately, then compare the remaining values
    with pandas' native null-aware equality.

    See the [equality table][tsdm.backend2.abstract.ArrayAPI_Checked.array_equal].
    """
    if len(x) != len(y):
        return False

    # pandas specific conditions
    if not x.index.equals(y.index):
        return False

    return generic_array_equal(
        x,
        y,
        x_dtype=x.dtype,
        y_dtype=y.dtype,
        equal_nan=equal_nan,
        result_type_fn=result_type,
        cast_fn=common.safe_cast,
        equal_fn=common._equal_values,
    )
