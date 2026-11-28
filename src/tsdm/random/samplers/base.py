r"""Common interfaces and base implementation for samplers.

Samplers produce a finite sequence that defines a traversal of a data source.
Depending on the implementation, those values may be samples, keys, positions,
or time-window descriptions.
"""

__all__ = ["BaseSampler", "Sampler"]

from abc import abstractmethod
from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from numpy.random import Generator, default_rng


@runtime_checkable
class Sampler[T](Protocol):  # +T
    r"""Define the interface shared by all sampler implementations.

    This protocol is compatible in spirit with `torch.utils.data.Sampler` and
    additionally requires controls for shuffling and random-number generation.
    """

    # TODO: Use typing.ReadOnly (PEP 767)
    @property
    @abstractmethod
    def shuffle(self) -> bool: ...
    @property
    @abstractmethod
    def rng(self) -> Generator: ...

    @abstractmethod
    def __len__(self) -> int:
        r"""Return the number of values yielded by this sampler."""
        ...

    @abstractmethod
    def __iter__(self) -> Iterator[T]:
        r"""Iterate over the values selected from the data source."""
        ...


class BaseSampler[T]:
    r"""Provide common shuffle and random-generator state for samplers."""

    __slots__ = ("rng", "shuffle")

    shuffle: bool
    r"""Whether iteration order is randomized."""
    rng: Generator
    r"""Generator used when randomized iteration is enabled."""

    def __init__(
        self, *, shuffle: bool = False, rng: Generator | int | None = None
    ) -> None:
        self.shuffle = shuffle
        self.rng = default_rng(rng)

    @abstractmethod
    def __len__(self) -> int:
        r"""Return the number of values this sampler can yield."""
        ...

    @abstractmethod
    def __iter__(self) -> Iterator[T]:
        r"""Iterate over the values selected from the data source."""
        ...
