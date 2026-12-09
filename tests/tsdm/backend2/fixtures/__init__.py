r"""Shared array factories and input data for backend tests."""

__all__ = ["dtypes", "casting", "backends", "samples", "reference"]


from . import backends, casting, dtypes, reference, samples
from .backends import *  # ruff: ignore[F403]
from .dtypes import *  # ruff: ignore[F403]
from .reference import *  # ruff: ignore[F403]
from .samples import *  # ruff: ignore[F403]

__all__ += dtypes.__all__
__all__ += backends.__all__
__all__ += samples.__all__
__all__ += reference.__all__
