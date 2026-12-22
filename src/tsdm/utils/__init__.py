r"""Provides utility functions."""

__all__ = [
    # submodules
    "helpers",
    "remote",
    "timetools",
    "hooks",
    # classes
    "Interval",
    "LazyDict",
    "LazyValue",
    "decorator",
    "timer",
    "pretty_repr",
    "repr_compact",
    "repr_object",
]

from tsdm.typed_trinkets import timer

from . import helpers, hooks, remote, timetools
from .decorator import decorator
from .helpers import *  # ruff: ignore[F403]
from .interval import Interval
from .lazydict import LazyDict, LazyValue
from .pprint import pretty_repr, repr_compact, repr_object

__all__ += helpers.__all__
