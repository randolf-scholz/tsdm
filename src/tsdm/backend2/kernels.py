r"""Dispatch backend-specific computational namespaces."""

__all__ = [
    # functions
    "is_numpy_array",
    "is_torch_array",
    "is_pandas_series",
    "is_polars_series",
    "is_pyarrow_array",
    # backend
    "array_namespace",
]

import sys
from collections.abc import Callable
from functools import lru_cache
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol, TypeIs, cast, overload

from array_api_compat import is_numpy_array, is_torch_array
lazy import pandas as pd
lazy import polars as pl
lazy import pyarrow as pa
lazy import torch as pt
lazy from numpy.typing import NDArray

lazy from . import (
    numpy as np_backend,
    pandas as pd_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as pt_backend,
)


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


if TYPE_CHECKING:

    class _NamespaceDispatch[NP, PT, PL, PD, PA](Protocol):
        @overload
        def __call__(self, x: NDArray, /) -> NP: ...
        @overload
        def __call__(self, x: pt.Tensor, /) -> PT: ...
        @overload
        def __call__(self, x: pl.Series, /) -> PL: ...
        @overload
        def __call__(self, x: pd.Series, /) -> PD: ...
        @overload
        def __call__(self, x: pa.Array, /) -> PA: ...

    def _with_namespace_types[NP, PT, PL, PD, PA](
        _numpy: Callable[[], NP],
        _torch: Callable[[], PT],
        _polars: Callable[[], PL],
        _pandas: Callable[[], PD],
        _pyarrow: Callable[[], PA],
        /,
    ) -> Callable[
        [Callable[[object], ModuleType]], _NamespaceDispatch[NP, PT, PL, PD, PA]
    ]:
        def decorate(
            dispatch: Callable[[object], ModuleType], /
        ) -> _NamespaceDispatch[NP, PT, PL, PD, PA]:
            return cast("_NamespaceDispatch[NP, PT, PL, PD, PA]", dispatch)

        return decorate

    # HACK: as of late 2026 there is no generic ModuleType annotation, so we use this
    # workaround which gets type checkers to infer Module[backend] literals.
    @_with_namespace_types(
        lambda: np_backend,
        lambda: pt_backend,
        lambda: pl_backend,
        lambda: pd_backend,
        lambda: pa_backend,
    )
    def array_namespace(x: object, /) -> ModuleType: ...
else:
    # Display-only signatures collected by Griffe.
    type Module[T] = ModuleType

    @overload
    def array_namespace(x: "NDArray", /) -> Module["np_backend"]: ...  # ruff: ignore[UP037]
    @overload
    def array_namespace(x: "pt.Tensor", /) -> Module["pt_backend"]: ...  # ruff: ignore[UP037]
    @overload
    def array_namespace(x: "pl.Series", /) -> Module["pl_backend"]: ...  # ruff: ignore[UP037]
    @overload
    def array_namespace(x: "pd.Series", /) -> Module["pd_backend"]: ...  # ruff: ignore[UP037]
    @overload
    def array_namespace(x: "pa.Array", /) -> Module["pa_backend"]: ...  # ruff: ignore[UP037]
    def array_namespace(x: object, /) -> ModuleType:
        r"""Return the common numerical namespace for one array.

        The array's type selects the backend. Operations use the backend's native
        array and scalar representations. The NumPy and PyTorch namespaces also
        expose the Array API operations supplied by `array-api-compat`. Their type
        annotations accept any array dtype or shape supported by the backend.

        Raises:
            TypeError: If `x` is an unsupported type.

        References:
            - <https://data-apis.org/array-api/latest/API_specification/index.html>
            - <https://data-apis.org/array-api-compat>
        """
        if is_numpy_array(x):
            return np_backend
        if is_torch_array(x):
            return pt_backend
        if is_pandas_series(x):
            return pd_backend
        if is_polars_series(x):
            return pl_backend
        if is_pyarrow_array(x):
            return pa_backend

        raise TypeError(f"Unsupported array type: {type(x)}")
