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
from typing import TYPE_CHECKING, Any, Protocol, TypeIs, overload

from array_api_compat import is_numpy_array, is_torch_array
lazy import pandas as pd
lazy import polars as pl
lazy import pyarrow as pa
lazy import torch as pt
lazy from numpy.typing import NDArray

from .abstract import ArrayNamespace
from .dtypes import DTypeError
lazy from . import (
    numpy as np_backend,
    pandas as pd_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as pt_backend,
)


@lru_cache(maxsize=100)
def _issubclass_fast(cls: type, mod_name: str, cls_name: str, /) -> bool:
    # adapted from array-api-compat
    if (mod := sys.modules.get(mod_name)) is None:
        return False
    return issubclass(cls, getattr(mod, cls_name))


def is_pandas_series(x: object, /) -> TypeIs[pd.Series]:
    r"""Return whether `x` is a pandas series without importing pandas."""
    return _issubclass_fast(type(x), "pandas", "Series")


def is_polars_series(x: object, /) -> TypeIs[pl.Series]:
    r"""Return whether `x` is a Polars series without importing Polars."""
    return _issubclass_fast(type(x), "polars", "Series")


def is_pyarrow_array(x: object, /) -> TypeIs[pa.Array]:
    r"""Return whether `x` is a PyArrow array without importing PyArrow."""
    return _issubclass_fast(type(x), "pyarrow", "Array")


if TYPE_CHECKING:

    class _NamespaceDispatch[
        NUMPY,
        PANDAS_NUMPY,
        PANDAS_NUMPY_NULLABLE,
        PANDAS_PYARROW,
        POLARS,
        PYARROW,
        TORCH,
    ](Protocol):
        @overload
        def __call__(self, x: NDArray, /) -> NUMPY: ...
        @overload
        def __call__(self, x: pt.Tensor, /) -> TORCH: ...
        @overload
        def __call__(self, x: pl.Series, /) -> POLARS: ...
        @overload
        def __call__(self, x: pa.Array, /) -> PYARROW: ...
        @overload
        def __call__(
            self, x: pd.Series, /
        ) -> PANDAS_PYARROW | PANDAS_NUMPY | PANDAS_NUMPY_NULLABLE: ...
        @overload
        def __call__(self, x: object, /) -> ArrayNamespace[Any]: ...

    # ruff: ignore[ARG001]
    def _with_namespace_types[
        NUMPY,
        PANDAS_NUMPY,
        PANDAS_NUMPY_NULLABLE,
        PANDAS_PYARROW,
        POLARS,
        PYARROW,
        TORCH,
    ](
        *,
        numpy: Callable[[], NUMPY],
        pandas_numpy: Callable[[], PANDAS_NUMPY],
        pandas_numpy_nullable: Callable[[], PANDAS_NUMPY_NULLABLE],
        pandas_pyarrow: Callable[[], PANDAS_PYARROW],
        polars: Callable[[], POLARS],
        pyarrow: Callable[[], PYARROW],
        torch: Callable[[], TORCH],
    ) -> Callable[
        [Callable[[object], ModuleType]],
        _NamespaceDispatch[
            NUMPY,
            PANDAS_NUMPY,
            PANDAS_NUMPY_NULLABLE,
            PANDAS_PYARROW,
            POLARS,
            PYARROW,
            TORCH,
        ],
    ]:
        return lambda fn: fn  # type: ignore

    # HACK: as of late 2026 there is no generic ModuleType annotation, so we use this
    # workaround which gets type checkers to infer Module[backend] literals.
    @_with_namespace_types(
        numpy=lambda: np_backend,
        pandas_numpy=lambda: pd_backend.numpy,
        pandas_numpy_nullable=lambda: pd_backend.numpy_nullable,
        pandas_pyarrow=lambda: pd_backend.pyarrow,
        polars=lambda: pl_backend,
        pyarrow=lambda: pa_backend,
        torch=lambda: pt_backend,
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
    def array_namespace(
        x: "pd.Series",  # ruff: ignore[UP037]
        /,
    ) -> Module["pd_backend.pyarrow"] | Module["pd_backend.numpy_nullable"]: ...  # ruff: ignore[UP037]
    @overload
    def array_namespace(x: "pa.Array", /) -> Module["pa_backend"]: ...  # ruff: ignore[UP037]
    @overload
    def array_namespace(x: object, /) -> ArrayNamespace[Any]: ...
    def array_namespace(arg: object, /) -> ModuleType:
        r"""Return the common numerical namespace of the arrays in `arg`.

        `arg` can be a single array or an acyclic structure of nested Python
        containers.

        **Supported array types**

        - `numpy.ndarray`
        - `torch.Tensor`
        - `pandas.Series` with a non-object value dtype
        - `polars.Series`
        - `pyarrow.Array`

        **Container traversal**

        - Values of `dict` and `frozendict`.
        - Elements of `list`, `tuple`, `set`, and `frozenset`.

        Other values, including Python scalars and strings, are ignored.

        Operations use the selected backend's native array and scalar
        representations. A pandas series selects the Arrow or NumPy namespace
        based on its values' storage, regardless of its index dtype.
        The NumPy and PyTorch namespaces also expose the
        Array API operations supplied by `array-api-compat`. Their type
        annotations accept any array dtype or shape supported by the backend.

        Raises:
            DTypeError: If any pandas series has object dtype.
            TypeError: If no supported arrays are found or the arrays use multiple backends.

        References:
            - <https://data-apis.org/array-api/latest/API_specification/index.html>
            - <https://data-apis.org/array-api-compat>
        """
        namespaces = _get_namespaces(arg)
        if not namespaces:
            raise TypeError(f"Unsupported array type: {type(arg)}")
        if len(namespaces) == 1:
            return namespaces.pop()
        raise TypeError(f"Multiple namespaces for array inputs {namespaces}")


def _get_namespaces(arg: object) -> set:
    # return our extension
    if is_numpy_array(arg):
        return {np_backend}
    if is_torch_array(arg):
        return {pt_backend}
    if is_pandas_series(arg):
        if arg.dtype in pd_backend.pyarrow.DataTypes:
            return {pd_backend.pyarrow}
        if arg.dtype in pd_backend.numpy_nullable.DataTypes:
            return {pd_backend.numpy_nullable}
        if arg.dtype in pd_backend.numpy.DataTypes:
            return {pd_backend.numpy}
        raise DTypeError(f"Unsupported pandas Series dtype: {arg.dtype}")
    if is_polars_series(arg):
        return {pl_backend}
    if is_pyarrow_array(arg):
        return {pa_backend}
    # recurse on builtin containers:
    if isinstance(arg, (dict, frozendict)):
        return {*_get_namespaces(v) for v in arg.values()}  # pyrefly: ignore[invalid-annotation]
    if isinstance(arg, (list, tuple, set, frozenset)):
        return {*_get_namespaces(v) for v in arg}  # pyrefly: ignore[invalid-annotation]
    return {*()}
