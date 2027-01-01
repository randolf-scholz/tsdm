r"""Test the sampler utilities."""

from collections import Counter
from itertools import islice

import numpy as np
import pytest
from numpy.random import default_rng

from tsdm.random.samplers.utils import permute


class TestPermute:
    r"""Test the lazy random permutation."""

    SMALL_SIZES = [0, 1, 2, 3, 7, 8, 9, 256, 257, 2**16 + 1, 2**20]
    r"""Sizes that are shuffled directly."""
    LARGE_SIZES = [2**20 + 1, 2**21 + 3]
    r"""Sizes that require rejection sampling."""

    @pytest.mark.parametrize("size", SMALL_SIZES + LARGE_SIZES)
    def test_is_permutation(self, size: int) -> None:
        actual = np.fromiter(permute(size, seed=0), dtype=np.int64)
        assert np.array_equal(np.sort(actual), np.arange(size))

    @pytest.mark.parametrize("size", SMALL_SIZES)
    def test_matches_numpy(self, size: int) -> None:
        expected = default_rng(0).permutation(size).tolist()
        assert list(permute(size, seed=0)) == expected

    def test_uniform(self) -> None:
        r"""All 24 orderings of 4 items should be equally frequent."""
        rng = default_rng(0)
        counts = Counter(tuple(permute(4, seed=rng)) for _ in range(24_000))
        assert len(counts) == 24
        assert all(850 < count < 1150 for count in counts.values())

    @pytest.mark.parametrize("size", [1000, 2**30])
    def test_seed(self, size: int) -> None:
        expected = list(islice(permute(size, seed=0), 1000))
        assert list(islice(permute(size, seed=0), 1000)) == expected
        assert list(islice(permute(size, seed=default_rng(0)), 1000)) == expected
        assert list(islice(permute(size, seed=1), 1000)) != expected

    def test_yields_python_integers(self) -> None:
        assert all(type(k) is int for k in permute(10, seed=0))
        assert all(type(k) is int for k in islice(permute(2**30, seed=0), 10))

    def test_negative_size(self) -> None:
        with pytest.raises(ValueError, match="negative dimensions"):
            list(permute(-1, seed=0))
