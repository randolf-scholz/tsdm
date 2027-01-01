r"""Utilities for implementing samplers."""

__all__ = ["permute"]

from collections.abc import Iterator
from typing import Final

import numpy as np
from numpy.random import Generator, default_rng


def permute(size: int, /, seed: Generator | int) -> Iterator[int]:
    r"""Lazily yield the integers `0, …, size-1` in uniformly random order.

    Indices are drawn at random, using a bitmap to reject those already seen. Once at most
    $2²⁰$ indices remain, these are collected and shuffled, since rejections would become
    frequent. In particular, smaller sizes are shuffled directly, which gives the same
    order as `Generator.permutation(size)`.

    Memory usage is `size` bits plus a constant of a few MiB, compared to `64⋅size` bits
    for `Generator.permutation`.

    Args:
        size: Number of integers to permute.
        seed: Seed or generator used to draw the permutation. A passed generator is
            advanced while iterating, so it should not be used elsewhere in the meantime
            if reproducibility is required.
    """
    _BLOCK_SIZE: Final[int] = 4096  # Number of indices that are processed at once.
    _SHUFFLE_SIZE: Final[int] = 2**20  # Switch from rejection sampling to shuffling.

    rng = default_rng(seed)
    seen = np.zeros((size + 7) // 8, dtype=np.uint8)  # bitmap, least significant first
    num_left = size

    while num_left > _SHUFFLE_SIZE:
        draws = rng.integers(size, size=_BLOCK_SIZE)
        draws = draws[(seen[draws >> 3] >> (draws & 7)) & 1 == 0]
        # drop repetitions within the block, keeping the order of first occurrence
        _, first = np.unique(draws, return_index=True)
        draws = draws[np.sort(first)]
        np.bitwise_or.at(seen, draws >> 3, (1 << (draws & 7)).astype(np.uint8))
        num_left -= len(draws)
        yield from draws.tolist()

    # collect the remaining indices in ascending order, using the smallest possible dtype
    rest = np.empty(num_left, dtype=np.min_scalar_type(max(size - 1, 0)))
    filled = 0
    for start in range(0, size, 8 * _BLOCK_SIZE):
        count = min(8 * _BLOCK_SIZE, size - start)
        bits = np.unpackbits(
            seen[start // 8 :][:_BLOCK_SIZE], count=count, bitorder="little"
        )
        unseen = start + np.flatnonzero(bits == 0)
        rest[filled : filled + len(unseen)] = unseen
        filled += len(unseen)

    rng.shuffle(rest)
    for start in range(0, num_left, _BLOCK_SIZE):
        yield from rest[start : start + _BLOCK_SIZE].tolist()
