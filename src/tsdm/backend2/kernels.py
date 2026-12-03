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
    "is_pyarrow_array",
    # backend
    "array_namespace",
    "array_namespace_full",
]

import sys
from functools import lru_cache
from types import ModuleType
from typing import Any, TypeIs, cast, overload

from array_api_compat import is_numpy_array, is_torch_array
lazy import numpy as np
lazy import pandas as pd
lazy import polars as pl
lazy import pyarrow as pa
lazy import torch

from .protocols import ArrayNamespace, FullArrayNamespace, TabularArrayNamespace
lazy from . import (
    numpy as np_backend,
    pandas as pd_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as torch_backend,
)

type StandardArray = np.ndarray[Any, Any] | torch.Tensor
type TabularArray = pd.Series[Any] | pl.Series | pa.Array
type Array = StandardArray | TabularArray


@lru_cache(maxsize=100)
def _issubclass_fast(cls: type, modname: str, clsname: str, /) -> bool:
    # adapted from array-api-compat
    if (mod := sys.modules.get(modname)) is None:
        return False
    return issubclass(cls, getattr(mod, clsname))


def is_pandas_series(x: object, /) -> TypeIs[pd.Series[Any]]:
    r"""Return whether `x` is a pandas series without importing pandas."""
    return _issubclass_fast(type(x), "pandas", "Series")


def is_polars_series(x: object, /) -> TypeIs[pl.Series]:
    r"""Return whether `x` is a Polars series without importing Polars."""
    return _issubclass_fast(type(x), "polars", "Series")


def is_pyarrow_array(x: object, /) -> TypeIs[pa.Array]:
    r"""Return whether `x` is a PyArrow array without importing PyArrow."""
    return _issubclass_fast(type(x), "pyarrow", "Array")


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
        if is_pyarrow_array(x):
            return pa_backend

    raise TypeError(f"Unsupported array type: {type(x)}")


@overload
def array_namespace[A: TabularArray](x: A, /) -> TabularArrayNamespace[A]: ...
@overload
def array_namespace[A: Array](x: A, /) -> ArrayNamespace[A]: ...
def array_namespace[A: Array](x: A, /) -> ArrayNamespace[A]:
    r"""Return the common numerical namespace for one array.

    The array's type selects the backend. Operations use the backend's native
    array and scalar representations.

    Raises:
        TypeError: If `x` is an unsupported type.

    References:
        - <https://data-apis.org/array-api/latest/API_specification/index.html>
        - <https://data-apis.org/array-api-compat>
    """
    return cast("ArrayNamespace[A]", _get_backend(x))


def array_namespace_full[A: StandardArray](x: A, /) -> FullArrayNamespace[A]:
    r"""Return the NumPy or PyTorch Array API namespace with TSDM extensions.

    Raises:
        TypeError: If `x` is unsupported by the NumPy and PyTorch backends.
    """
    return cast("FullArrayNamespace[A]", _get_backend(x, full=True))
