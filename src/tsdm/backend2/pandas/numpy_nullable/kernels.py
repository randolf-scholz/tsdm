r"""Kernels for the NumPy-backed pandas namespace."""

__all__ = ["astype", "asarray", "sign"]

from typing import Any

import numpy as np
from pandas import Index, Series, option_context

from tsdm.backend2.pandas import common

from .aliases import DataType, DeviceType as Device
from .data_types import DataTypes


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
    r"""Convert input to a Series, using NumPy storage for dtype inference."""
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
    r"""Cast a Series, resolving dtype names through the NumPy registry."""
    return common.astype(
        x,
        dtype,
        copy=copy,
        device=device,
        dtype_backend=DataTypes,
    )


@option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def sign(x: Series, /) -> Series:
    r"""Return the elementwise sign, preserving NaNs and stored nulls."""
    return np.sign(x)
