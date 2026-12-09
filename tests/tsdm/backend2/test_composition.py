__all__ = [
    "TestNormalization",
    "TestSplitConcat",
]

from itertools import accumulate

import pandas as pd
import pytest

from tsdm.backend2 import array_namespace

from .fixtures import Backend, get_sample, make_array


class TestNormalization:
    VALUES = (0.0, 2.0, 8.0, float("nan"), -6.0)
    EXPECTED = (0.0, 0.25, 1.0, float("nan"), -0.75)

    @staticmethod
    def normalize(x, /):
        r"""Normalize by maximum absolute value."""
        xp = array_namespace(x)
        return x / xp.nanmax(xp.abs(x))

    @pytest.mark.parametrize("backend", Backend)
    def test_normalize(self, backend: Backend) -> None:
        r"""Exercise standard operations, extensions, and native division."""
        array = make_array(self.VALUES, backend, dtype="f64")
        expected = make_array(self.EXPECTED, backend, dtype="f64")
        xp = array_namespace(array)
        # Pandas arithmetic otherwise converts the stored NaN to a null.
        with pd.option_context("future.distinguish_nan_and_na", True):  # noqa: FBT003
            result = self.normalize(array)
        assert not xp.array_equal(result, expected)
        assert xp.array_equal(result, expected, equal_nan=True)


class TestSplitConcat:
    @pytest.mark.parametrize("backend", Backend)
    def test_split_after_concat(self, backend: Backend) -> None:
        r"""Recover all original pieces, including empty ones, after concatenation."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        parts = [array[:0], array[:2], array[2:2], array[2:4], array[4:]]
        indices = list(accumulate(len(part) for part in parts))[:-1]

        result = xp.split(xp.concat(parts), indices)
        assert isinstance(result, tuple)
        for actual, expected in zip(result, parts, strict=True):
            assert xp.array_equal(actual, expected, equal_nan=True)

    @pytest.mark.parametrize("backend", Backend)
    def test_concat_after_split(self, backend: Backend) -> None:
        r"""Recover the input from splits at endpoints, repeats, and negative positions."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        native_indices = make_array([0, 2], backend, dtype="i64")

        for indices in ([], [0, 2, 2, len(array)], [-4, -1], native_indices):
            parts = xp.split(array, indices, axis=0)
            assert len(parts) == len(indices) + 1
            assert xp.array_equal(xp.concat(parts), array, equal_nan=True)
