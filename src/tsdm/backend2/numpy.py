r"""numpy kernel implementations."""

import array_api_compat.numpy as xp
from array_api_compat.numpy import *

__all__ = []
__all__ += xp.__all__

import numpy as np
from numpy.typing import NDArray


def nanmax[S: np.generic](x: NDArray[S], /) -> NDArray[S]:
    return np.asarray(np.nanmax(x), dtype=x.dtype)
