r"""Test the RandomSampler."""

from collections import Counter
from collections.abc import Iterable
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tsdm.random.samplers import RandomSampler
from tsdm.types import IndexableDataset, MapDataset

PYTHON_STRINGS = ["foo", "bar", "baz", "qux", "quux", "quuz", "corge", "grault"]
MAPPED_STRINGS = {2 * k + 1: s for k, s in enumerate(PYTHON_STRINGS)}  # generic index
STRING_DATA = {
    "list"          : PYTHON_STRINGS,
    "tuple"         : tuple(PYTHON_STRINGS),
    "dict"          : MAPPED_STRINGS,
    "numpy"         : np.array(PYTHON_STRINGS, dtype=np.str_),
    "index"         : pd.Index(PYTHON_STRINGS, dtype="string"),
    "series"        : pd.Series(PYTHON_STRINGS, dtype="string"),
    "series-indexed": pd.Series(MAPPED_STRINGS, dtype="string"),
    "series-pyarrow": pd.Series(PYTHON_STRINGS, dtype="string[pyarrow]"),
}  # fmt: skip


def assert_shuffled(
    sampler: Iterable[object],
    expected: Iterable[object],
    /,
    *,
    num_samples: int = 4,
) -> None:
    r"""Check that the sampler produces varying permutations.

    Note: This can fail with a one in n!ᵏ⁻¹ chance,
        where k is the number of samples
        where n is the number of elements in the sampler.
    """
    counts = Counter(expected)
    samples = [tuple(sampler) for _ in range(num_samples)]

    assert all(Counter(sample) == counts for sample in samples)
    assert len(set(samples)) > 1


@pytest.mark.parametrize("name", STRING_DATA)
def test_string_data(name: str) -> None:
    data = STRING_DATA[name]
    sampler = RandomSampler(data, shuffle=True)
    assert len(sampler) == len(PYTHON_STRINGS)
    assert_shuffled(sampler, PYTHON_STRINGS)


def test_random_sampler_dict() -> None:
    r"""Test RandomSampler."""
    data: dict[int, object] = {
        0: 0,
        1: 1,
        2: 2,
        3: "a",
        4: "b",
        5: "c",
        6: None,
        7: int,
        8: float,
        9: Ellipsis,
    }

    sampler = RandomSampler(data, shuffle=True)
    assert_type(sampler, RandomSampler[object])
    assert len(sampler) == len(data) == 10
    assert_shuffled(sampler, data.values())


def test_random_sampler_list() -> None:
    r"""Test RandomSampler."""
    indices = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    sampler = RandomSampler(indices, shuffle=True)
    assert_type(sampler, RandomSampler[int])
    assert len(sampler) == len(indices) == 10
    assert_shuffled(sampler, indices)


def test_map_data_a() -> None:
    data: MapDataset[str, int] = {"x": 0, "y": 1}
    sampler = RandomSampler(data)
    assert_type(sampler, RandomSampler[int])
    # check that we can iterate over the values
    for val in sampler:
        assert isinstance(val, int)


def test_map_data_b() -> None:
    data: MapDataset[int, str] = {10: "foo", 11: "bar"}
    sampler = RandomSampler(data)
    assert_type(sampler, RandomSampler[str])
    # check that we can iterate over the values
    for val in sampler:
        assert isinstance(val, str)


def test_map_data_c() -> None:
    data: MapDataset[str, int] = {"a": 10, "b": 11, "c": 12}
    sampler = RandomSampler(data)
    assert_type(sampler, RandomSampler[int])
    # check that we can iterate over the values
    for val in sampler:
        assert isinstance(val, int)


def test_map_data_no_typehint() -> None:
    data = {10: "foo", 11: "bar"}
    sampler = RandomSampler(data)
    assert_type(sampler, RandomSampler[str])
    # check that we can iterate over the values
    for val in sampler:
        assert isinstance(val, str)


def test_seq_data() -> None:
    data: IndexableDataset[str] = ["foo", "bar"]
    sampler = RandomSampler(data)
    assert_type(sampler, RandomSampler[str])
    # check that we can iterate over the values
    for val in sampler:
        assert isinstance(val, str)


def test_seq_data_no_hint() -> None:
    data = ["foo", "bar"]
    sampler = RandomSampler(data)
    assert_type(sampler, RandomSampler[str])
    # check that we can iterate over the values
    for val in sampler:
        assert isinstance(val, str)


def test_numpy_data() -> None:
    data = np.array(["1", "2", "3"], dtype=np.str_)
    sampler = RandomSampler[np.str_](data)
    assert_type(sampler, RandomSampler[np.str_])
    # check that we can iterate over the values
    for val in sampler:
        assert_type(val, np.str_)
        assert isinstance(val, np.str_)
