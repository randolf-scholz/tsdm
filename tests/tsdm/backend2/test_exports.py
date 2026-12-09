__all__ = [
    "test_array_api_extension_exports",
    "test_duplicate_all",
]

from collections import Counter

import pytest
from array_api_strict import __all__ as array_api_strict_all

from .fixtures import Backend, get_namespace

ARRAY_API = frozenset(array_api_strict_all)


@pytest.mark.parametrize("backend", Backend)
def test_duplicate_all(backend) -> None:
    xp = get_namespace(backend)
    counts = Counter(vars(xp)["__all__"])
    dups = sorted(name for name, count in counts.items() if count > 1)
    assert not dups, f"Duplicate exports in {__name__}: {', '.join(dups)}"


@pytest.mark.parametrize("backend", Backend.IMPORTED)
def test_array_api_extension_exports(backend: Backend) -> None:
    r"""Detect TSDM extension functions that use a standard Array API name."""
    xp = get_namespace(backend)
    custom_kernels = set(xp.kernels.__all__)  # type: ignore
    overlaps = sorted((custom_kernels & ARRAY_API) - {"Device", "Dtype", "Scalar"})
    message = f"{backend} extensions overlap with the Array API: {', '.join(overlaps)}"
    assert not overlaps, message
