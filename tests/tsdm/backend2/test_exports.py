__all__ = [
    "test_array_api_extension_exports",
    "test_duplicate_all",
]

from collections import Counter

import pytest
from array_api_strict import __all__ as array_api_strict_all

import tsdm.backend2 as B

BACKENDS = {
    "numpy": B.numpy,
    "torch": B.torch,
    "pandas": B.pandas,
    "pandas-arrow": B.pandas.arrow,
    "pandas-numpy": B.pandas.numpy,
    "polars": B.polars,
    "pyarrow": B.pyarrow,
}


ARRAY_API = frozenset(array_api_strict_all)


@pytest.mark.parametrize("name", BACKENDS)
def test_duplicate_all(name: str) -> None:
    mod = BACKENDS[name]
    counts = Counter(mod.__all__)
    dups = sorted(name for name, count in counts.items() if count > 1)
    assert not dups, f"Duplicate exports in {__name__}: {', '.join(dups)}"


@pytest.mark.parametrize("backend", {"numpy": B.numpy, "torch": B.torch})
def test_array_api_extension_exports(backend: str) -> None:
    r"""Detect TSDM extension functions that use a standard Array API name."""
    mod = BACKENDS[backend]
    custom_kernels = set(mod.kernels.__all__)
    overlaps = sorted((custom_kernels & ARRAY_API) - {"Device", "Dtype", "Scalar"})
    message = f"{backend} extensions overlap with the Array API: {', '.join(overlaps)}"
    assert not overlaps, message
