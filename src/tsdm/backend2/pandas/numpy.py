r"""Numerical namespace for NumPy-backed pandas series."""

__all__ = ["data_types", "kernels"]

from typing import overload

from tsdm.backend2.common import _lookup_dtype

from . import data_types_numpy as data_types, kernels
from .data_types_numpy import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]

__all__ += kernels.__all__
__all__ += data_types.__all__


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: kernels.Series | kernels.DTypeArg | str, /) -> kernels.DType: ...
def get_dtype(
    arg: kernels.Series | kernels.DTypeArg | str | None, /
) -> kernels.DType | None:
    r"""Resolve a dtype using the NumPy-backed pandas namespace's names."""
    if isinstance(arg, str) and (dtype := _lookup_dtype(data_types, arg)) is not None:
        return dtype
    return kernels.get_dtype(arg)


def is_nan(x: kernels.Series, /) -> kernels.Series:
    r"""Detect NaNs and NaTs, returning a NumPy-backed nullable boolean mask."""
    return kernels.is_nan(x).astype(data_types.bool)


def is_null(x: kernels.Series, /) -> kernels.Series:
    r"""Detect stored nulls, returning a NumPy-backed nullable boolean mask."""
    return kernels.is_null(x).astype(data_types.bool)


def isfinite(x: kernels.Series, /) -> kernels.Series:
    r"""Detect finite values, returning a NumPy-backed nullable boolean mask."""
    return kernels.isfinite(x).astype(data_types.bool)


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this namespace by its module name."""
    return __import__, (__name__, None, None, ("",))
