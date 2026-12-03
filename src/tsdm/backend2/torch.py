r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = ["equals", "is_null", "nanmax"]


import math as _math
from collections import Counter
from typing import TYPE_CHECKING, Any
from warnings import warn as _warn

if TYPE_CHECKING:
    from array_api_compat.torch import *  # ruff: ignore[F403]

import array_api_compat.torch as xp
from torch import Tensor

from .universal import equals, is_null

__all__ += xp.__all__


def __getattr__(name: str, /) -> Any:
    return getattr(xp, name)


def __dir__() -> list[str]:
    return __all__


def nanmax(x: Tensor, /) -> Tensor:
    r"""Return a zero-dimensional maximum, ignoring NaNs.

    An all-NaN tensor yields NaN. The result remains on the input device.
    """
    if not x.is_floating_point():
        return x.amax()

    mask = x.isnan()
    result = x.masked_fill(mask, -_math.inf).amax()
    return result.masked_fill(mask.all(), _math.nan)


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
