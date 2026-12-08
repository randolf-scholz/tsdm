__all__ = [
    "test_array_api_extension_exports",
    "test_duplicate_all",
]

from collections import Counter

import pytest
from array_api_strict import __all__ as array_api_strict_all

import tsdm.backend2 as B

from .namespaces import BACKENDS, Backend

ARRAY_API = frozenset(array_api_strict_all)
EXTENSIONS = {Backend.numpy: B.numpy, Backend.torch: B.torch}


@pytest.mark.parametrize("name", BACKENDS)
def test_duplicate_all(name: Backend) -> None:
    mod = BACKENDS[name]
    counts = Counter(vars(mod)["__all__"])
    dups = sorted(name for name, count in counts.items() if count > 1)
    assert not dups, f"Duplicate exports in {__name__}: {', '.join(dups)}"


@pytest.mark.parametrize("backend", EXTENSIONS)
def test_array_api_extension_exports(backend: Backend) -> None:
    r"""Detect TSDM extension functions that use a standard Array API name."""
    mod = EXTENSIONS[backend]
    custom_kernels = set(mod.kernels.__all__)
    overlaps = sorted((custom_kernels & ARRAY_API) - {"Device", "Dtype", "Scalar"})
    message = f"{backend} extensions overlap with the Array API: {', '.join(overlaps)}"
    assert not overlaps, message
