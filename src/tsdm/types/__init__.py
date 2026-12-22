r"""Type aliases, protocols, and runtime type checks for TSDM."""

__all__ = [
    # Submodules
    "aliases",
    "datasets",
]

from tsdm.typed_trinkets import types
from tsdm.typed_trinkets.types import *  # ruff: ignore[F403]

from . import aliases, datasets
from .aliases import *  # ruff: ignore[F403]
from .datasets import *  # ruff: ignore[F403]

__all__ += aliases.__all__
__all__ += datasets.__all__
__all__ += types.__all__
