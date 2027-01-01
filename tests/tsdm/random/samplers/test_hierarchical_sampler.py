r"""Test `module.class`."""

from collections.abc import Iterable

from tsdm.random.samplers import HierarchicalSampler, RandomSampler
from tsdm.types import SupportsKeysAndGetItem


def exhaust_iterable(obj: Iterable, /) -> None:
    for _ in obj:
        pass


def test_hierarchical_sampler() -> None:
    data = {
        "foo": [1, 2, 3, 4],
        "bar": [5, 6],
    }
    subsamplers = {
        key: RandomSampler(value, shuffle=True) for key, value in data.items()
    }
    sampler = HierarchicalSampler(data, subsamplers=subsamplers, shuffle=True)
    expected = [(outer, inner) for outer in data for inner in data[outer]]

    assert len(sampler) == len(expected)

    permutations = set()

    for _ in range(10):
        sample = list(sampler)
        assert sorted(sample) == sorted(expected)
        permutations.add(tuple(sample))

    assert len(permutations) > 1


def test_hierarchical_sampler_dict() -> None:
    r"""Dictionary conversion exposes subsamplers by their outer keys."""
    data = {"first": [1, 2], "second": [3]}
    subsamplers = {key: RandomSampler(group) for key, group in data.items()}
    sampler = HierarchicalSampler(data, subsamplers=subsamplers)

    assert dict(sampler) == subsamplers
    assert isinstance(sampler, SupportsKeysAndGetItem)
    assert list(sampler.keys()) == ["first", "second"]
    assert list(sampler) == [("first", 1), ("first", 2), ("second", 3)]
    assert len(sampler) == 3
