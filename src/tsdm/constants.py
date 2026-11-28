r"""Constants used throughout the package."""

__all__ = [
    "EMPTY_MAP",
]

from collections.abc import Mapping
from typing import Any, Final, Never

EMPTY_MAP: Final[Mapping[Any, Never]] = frozendict()
r"""Immutable empty mapping for use as a default argument."""
