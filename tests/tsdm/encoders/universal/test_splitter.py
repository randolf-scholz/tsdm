r"""Test splitting and joining native arrays with explicit cut positions."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch

from tsdm.backend2 import array_namespace
from tsdm.encoders.universal import TensorConcatenator, TensorSplitter

ARRAYS = {
    "numpy": np.array([4, 1, 8, 3, 5], dtype=np.int16),
    "pandas": pd.Series(
        [4, 1, None, 3, 5],
        index=["e", "b", "b", "a", "c"],
        dtype="int16[pyarrow]",
        name="values",
    ),
    "polars": pl.Series("values", [4, 1, None, 3, 5], dtype=pl.Int16),
    "pyarrow": pa.array([4, 1, None, 3, 5], type=pa.int16()),
    "torch": torch.tensor([4, 1, 8, 3, 5], dtype=torch.int16),
}

MATRICES = {
    "numpy": np.arange(10, dtype=np.int16).reshape(2, 5),
    "torch": torch.arange(10, dtype=torch.int16).reshape(2, 5),
}


@pytest.mark.parametrize("case", ARRAYS)
def test_splitter_round_trip(case: str, tmp_path: Path) -> None:
    array = ARRAYS[case]
    xp = array_namespace(array)
    splitter = TensorSplitter()
    assert splitter.requires_fit
    splitter.fit((array[:2], [1]))
    assert not splitter.requires_fit

    path = tmp_path / "splitter.pkl"
    splitter.serialize(path)
    restored = TensorSplitter.deserialize(path)

    indices = [0, 1, 1, 4, 5]
    expected = [array[:0], array[:1], array[1:1], array[1:4], array[4:], array[5:]]
    parts = restored.encode((array, indices))
    assert isinstance(parts, tuple)
    for actual, piece in zip(parts, expected, strict=True):
        assert xp.array_equal(actual, piece)

    joined, cuts = restored.decode(parts)
    assert cuts == indices
    assert xp.array_equal(joined, array)
    if isinstance(array, pd.Series):
        pd.testing.assert_series_equal(joined, array)
    if isinstance(array, pl.Series):
        assert joined.name == array.name
        assert joined.dtype == array.dtype


@pytest.mark.parametrize("case", ARRAYS)
def test_concatenator_round_trip(case: str, tmp_path: Path) -> None:
    array = ARRAYS[case]
    xp = array_namespace(array)
    concatenator = TensorConcatenator()
    assert concatenator.requires_fit
    concatenator.fit([array[:2]])
    assert not concatenator.requires_fit

    path = tmp_path / "concatenator.pkl"
    concatenator.serialize(path)
    restored = TensorConcatenator.deserialize(path)

    parts = (array[:1], array[1:1], array[1:4], array[4:])
    encoded = restored.encode(parts)
    joined, indices = encoded
    assert indices == [1, 1, 4]
    assert xp.array_equal(joined, array)
    decoded_parts = restored.decode(encoded)
    assert isinstance(decoded_parts, tuple)
    for actual, expected in zip(decoded_parts, parts, strict=True):
        assert xp.array_equal(actual, expected)

    empty = array[:0]
    encoded = restored.encode((empty,))
    joined, indices = encoded
    assert indices == []
    assert xp.array_equal(joined, empty)
    (decoded,) = restored.decode(encoded)
    assert xp.array_equal(decoded, empty)


@pytest.mark.parametrize("case", MATRICES)
def test_inverse_along_last_axis(case: str) -> None:
    array = MATRICES[case]
    xp = array_namespace(array)
    splitter = TensorSplitter(axis=-1)
    splitter.fit((array[:, :2], [1]))
    concatenator = ~splitter
    assert not concatenator.requires_fit

    parts = (array[:, :2], array[:, 2:3], array[:, 3:])
    encoded = concatenator.encode(parts)
    joined, indices = encoded
    assert indices == [2, 3]
    assert joined.dtype == array.dtype
    assert joined.device == array.device
    assert xp.array_equal(joined, array)
    for actual, expected in zip((~concatenator).encode(encoded), parts, strict=True):
        assert xp.array_equal(actual, expected)
