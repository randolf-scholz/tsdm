r"""Sampler for iterating over dataset items in random order."""

__all__ = ["RandomSampler"]

from collections.abc import Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Final

from numpy.random import Generator, default_rng

from tsdm.types import IndexableDataset, MapDataset
from tsdm.utils import pretty_repr

from .base import BaseSampler

type Dataset[V] = IndexableDataset[V] | MapDataset[Any, V]  # +V
r"""Type alias for a generic dataset."""


@pretty_repr
@dataclass(slots=True)
class RandomSampler[T](BaseSampler[T]):  # +T
    r"""Yield the items of a dataset once, optionally in a random order."""

    data: Final[Dataset[T]]

    _: KW_ONLY

    shuffle: bool = False
    r"""Whether to permute the dataset before yielding its items."""
    rng: Generator = field(default_factory=default_rng)
    r"""Generator used to create the optional permutation."""
    index: Sequence = field(init=False)

    def __init__(
        self,
        data: Dataset[T],
        /,
        *,
        shuffle: bool = False,
        rng: Generator | int | None = None,
    ) -> None:
        super().__init__(shuffle=shuffle, rng=rng)
        self.data = data
        match self.data:
            case MapDataset() as dataset:
                self.index = list(dataset.keys())
            case IndexableDataset() as dataset:
                self.index = range(len(dataset))
            case _:
                raise TypeError(f"Got unsupported data type {type(self.data)}.")

    @property
    def size(self) -> int:
        r"""Number of items yielded by the sampler."""
        return len(self)

    def __len__(self) -> int:
        return len(self.index)

    def __iter__(self) -> Iterator[T]:
        data = self.data
        index = self.index
        size = len(index)
        perm = self.rng.permutation(size).tolist() if self.shuffle else range(size)

        for n in perm:
            yield data[index[n]]
