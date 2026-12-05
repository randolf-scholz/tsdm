r"""Numerical namespace for NumPy-backed pandas series."""

__all__ = ["data_types", "kernels"]

from pandas import Series

from . import data_types_numpy as data_types, kernels
from .data_types_numpy import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]

__all__ += kernels.__all__
__all__ += data_types.__all__


def is_nan(x: Series, /) -> Series:
    r"""Detect NaNs and NaTs, returning a NumPy-backed nullable boolean mask."""
    return kernels.is_nan(x).astype(data_types.bool)


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls, returning a NumPy-backed nullable boolean mask."""
    return kernels.is_null(x).astype(data_types.bool)


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this namespace by its module name."""
    return __import__, (__name__, None, None, ("",))
