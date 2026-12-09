r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = ["data_types", "kernels"]

from typing import TYPE_CHECKING

import array_api_compat.torch as xp
from array_api_compat.torch import *  # ruff: ignore[F403]

if TYPE_CHECKING:
    # array-api-compat clones these exports dynamically.
    from torch import (
        abs as abs,  # ruff: ignore[A004]
        full_like as full_like,
        isfinite as isfinite,
        isinf as isinf,
        isnan as isnan,
        ones_like as ones_like,
        zeros_like as zeros_like,
    )


from . import data_types, kernels
from .data_types import *  # ruff: ignore[F403]
from .kernels import *  # ruff: ignore[F403]

__all__ += data_types.__all__
__all__ += kernels.__all__
__all__ += xp.__all__

if not TYPE_CHECKING:
    # de-duplicate __all__  (we override nanmean, split, etc.)
    __all__ = list(dict.fromkeys(__all__))
del TYPE_CHECKING, xp


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))
