r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = ["data_types", "kernels"]


import array_api_compat.torch as xp
from array_api_compat.torch import *  # ruff: ignore[F403]

from . import data_types, kernels
from .kernels import *  # ruff: ignore[F403]

__all__ += kernels.__all__
__all__ += xp.__all__
del xp


def __reduce_ex__(_protocol, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))


def _check_for_duplicate() -> None:
    op_count = {op: __all__.count(op) for op in set(__all__)}
    duplicates = sorted(name for name, count in op_count.items() if count > 1)
    if duplicates:
        print(f"Duplicate exports in {__name__}: {', '.join(duplicates)}")


_check_for_duplicate()
