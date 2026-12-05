__all__ = [
    "TestNormalization",
    "TestSplitConcat",
]

from itertools import accumulate

import pytest

from tsdm.backend2 import array_namespace

from .fixtures import ARRAY_FACTORIES, STANDARD_FLOAT_DATA


class TestNormalization:
    EXPECTED = (0.0, 0.25, 1.0, float("nan"), -0.75)

    @staticmethod
    def normalize(x, /):
        r"""Normalize by maximum absolute value."""
        xp = array_namespace(x)
        return x / xp.nanmax(xp.abs(x))

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_normalize(self, case: str) -> None:
        r"""Exercise standard operations, extensions, and native division."""
        array = ARRAY_FACTORIES[case](STANDARD_FLOAT_DATA)
        expected = ARRAY_FACTORIES[case](self.EXPECTED)
        xp = array_namespace(array)
        result = self.normalize(array)
        assert not xp.array_equal(result, expected)
        assert xp.array_equal(result, expected, equal_nan=True)


class TestSplitConcat:
    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_split_after_concat(self, case: str) -> None:
        r"""Recover all original pieces, including empty ones, after concatenation."""
        array = ARRAY_FACTORIES[case](STANDARD_FLOAT_DATA)
        xp = array_namespace(array)
        parts = [array[:0], array[:2], array[2:2], array[2:4], array[4:]]
        indices = list(accumulate(len(part) for part in parts))[:-1]

        result = xp.split(xp.concat(parts), indices)
        assert isinstance(result, tuple)
        for actual, expected in zip(result, parts, strict=True):
            assert xp.array_equal(actual, expected, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_concat_after_split(self, case: str) -> None:
        r"""Recover the input from splits at endpoints, repeats, and negative positions."""
        array = ARRAY_FACTORIES[case](STANDARD_FLOAT_DATA)
        xp = array_namespace(array)
        native_indices = xp.astype(array[:2], xp.int64)

        for indices in ([], [0, 2, 2, len(array)], [-4, -1], native_indices):
            parts = xp.split(array, indices, axis=0)
            assert len(parts) == len(indices) + 1
            assert xp.array_equal(xp.concat(parts), array, equal_nan=True)
