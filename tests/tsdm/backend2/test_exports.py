__all__ = [
    "test_array_api_extension_exports",
    "test_duplicate_all",
]

from collections import Counter

import pytest
from array_api_strict import __all__ as array_api_strict_all

from .fixtures import Backend

ARRAY_API = frozenset(array_api_strict_all)
# Standard kernels that TSDM extends with keywords (`skip_nulls`, `equal_nan`).
EXTENDED_KERNELS = frozenset({"all", "any", "equal", "not_equal"})


@pytest.mark.parametrize("backend", Backend)
def test_duplicate_all(backend) -> None:
    xp = backend.namespace
    counts = Counter(vars(xp)["__all__"])
    dups = sorted(name for name, count in counts.items() if count > 1)
    assert not dups, f"Duplicate exports in {__name__}: {', '.join(dups)}"


@pytest.mark.parametrize("backend", Backend.IMPORTED)
def test_array_api_extension_exports(backend: Backend) -> None:
    r"""Detect TSDM extension functions that use a standard Array API name."""
    xp = backend.namespace
    custom_kernels = {*xp.kernels.__all__, *xp.reductions.__all__}  # type: ignore
    allowed = EXTENDED_KERNELS | {"Device", "Dtype", "Scalar"}
    overlaps = sorted((custom_kernels & ARRAY_API) - allowed)
    message = f"{backend} extensions overlap with the Array API: {', '.join(overlaps)}"
    assert not overlaps, message
