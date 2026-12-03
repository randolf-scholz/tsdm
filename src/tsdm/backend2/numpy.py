r"""NumPy Array API namespace with TSDM extensions."""

__all__ = ["equals", "is_null", "nanmax"]

from collections import Counter
from typing import TYPE_CHECKING, Any
from warnings import warn as _warn

if TYPE_CHECKING:
    from array_api_compat.numpy import *  # ruff: ignore[F403]

import array_api_compat.numpy as xp
import numpy as np
from numpy.typing import NDArray

from .universal import equals, is_null

__all__ += xp.__all__


def __getattr__(name: str, /) -> Any:
    return getattr(xp, name)


def __dir__() -> list[str]:
    return __all__


def nanmax[S: np.number | np.bool_](x: NDArray[S], /) -> NDArray[S]:
    r"""Return a zero-dimensional maximum, ignoring NaNs."""
    return np.asarray(np.nanmax(x), dtype=x.dtype)


def _check_for_duplicate() -> None:
    op_count = Counter(__all__)
    duplicates = sorted(name for name, count in op_count.items() if count > 1)
    if duplicates:
        _warn(
            f"Duplicate exports in {__name__}: {', '.join(duplicates)}",
            RuntimeWarning,
            stacklevel=2,
        )


_check_for_duplicate()
