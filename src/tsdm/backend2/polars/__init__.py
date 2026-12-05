r"""Common numerical operations on Polars series.

The `data_types` namespace groups native Polars dtypes, such as
`data_types.float32` and `data_types.timestamp_ms_utc`.
"""

__all__ = ["data_types", "kernels"]


from . import data_types, kernels
from .data_types import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]

__all__ += kernels.__all__
__all__ += data_types.__all__


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))
