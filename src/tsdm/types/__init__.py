r"""Type aliases, protocols, and runtime type checks for TSDM."""

__all__ = [
    # Submodules
    "aliases",
    "dataclass",
    "datasets",
    "namedtuple",
    "protocols",
    # Special
    "DataclassType",
    "NamedTupleType",
    "is_dataclass",
    "is_namedtuple",
]

from tsdm.typed_trinkets import (
    DataclassType,
    NamedTupleType,
    dataclass,
    is_dataclass,
    is_namedtuple,
    namedtuple,
)

from . import aliases, datasets, protocols
from .aliases import *  # ruff: ignore[F403]
from .datasets import *  # ruff: ignore[F403]
from .protocols import *  # ruff: ignore[F403]

__all__ += aliases.__all__
__all__ += protocols.__all__
__all__ += datasets.__all__
