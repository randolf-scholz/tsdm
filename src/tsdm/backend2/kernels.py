# TODO: kernels we need:
# - where
# - nanmean, nanmax, nanmin, nanstd
# - clip
# - true_like, false_like
# - cast
r"""Dispatch backend-specific computational namespaces."""

__all__ = [
    # types
    "Array",
    "StandardArray",
    # functions
    "is_numpy_array",
    "is_torch_array",
    "is_pandas_series",
    "is_polars_series",
    # backend
    "array_namespace",
    "array_namespace_full",
]

import sys
from functools import lru_cache
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeIs, cast

from array_api_compat import is_numpy_array, is_torch_array

from .protocols import ArrayNamespace, FullArrayNamespace
lazy from . import (
    numpy as np_backend,
    pandas as pd_backend,
    polars as pl_backend,
    torch as torch_backend,
)

if TYPE_CHECKING:
    lazy import numpy as np
    lazy import pandas as pd
    lazy import polars as pl
    lazy import torch

    type StandardArray = np.ndarray[Any, Any] | torch.Tensor
    type Array = StandardArray | pd.Series[Any] | pl.Series


@lru_cache(maxsize=100)
def _issubclass_fast(cls: type, modname: str, clsname: str, /) -> bool:
    # adapted from array-api-compat
    if (mod := sys.modules.get(modname)) is None:
        return False
    return issubclass(cls, getattr(mod, clsname))


def is_pandas_series(x: object, /) -> TypeIs[pd.Series[Any]]:
    return _issubclass_fast(type(x), "pandas", "Series")


def is_polars_series(x: object, /) -> TypeIs[pl.Series]:
    return _issubclass_fast(type(x), "polars", "Series")


def _get_backend(x: object, /, *, full: bool = False) -> ModuleType:
    r"""Return the backend module associated with x."""
    if is_numpy_array(x):
        return np_backend
    if is_torch_array(x):
        return torch_backend

    if not full:
        if is_pandas_series(x):
            return pd_backend
        if is_polars_series(x):
            return pl_backend

    raise TypeError(f"Unsupported array type: {type(x)}")


def array_namespace[A: Array](x: A, /) -> ArrayNamespace[A]:
    r"""Return the common computational namespace."""
    return cast("ArrayNamespace[A]", _get_backend(x))


def array_namespace_full[A: StandardArray](x: A, /) -> FullArrayNamespace[A]:
    r"""Return the full Array API namespace with extensions."""
    return cast("FullArrayNamespace[A]", _get_backend(x, full=True))
