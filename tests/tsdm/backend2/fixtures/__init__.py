r"""Shared array factories and input data for backend tests."""

__all__ = ["dtypes", "casting", "backends", "samples"]


from . import backends, casting, dtypes, samples
from .backends import *  # ruff: ignore[F403]
from .dtypes import *  # ruff: ignore[F403]
from .samples import *  # ruff: ignore[F403]

__all__ += dtypes.__all__
__all__ += backends.__all__
__all__ += samples.__all__
