from collections import Counter

import pytest

import tsdm.backend2 as B


@pytest.mark.parametrize("mod", [B.numpy, B.torch, B.pandas, B.polars, B.pyarrow])
def test_duplicate_all(mod) -> None:
    counts = Counter(mod.__all__)
    dups = sorted(name for name, count in counts.items() if count > 1)
    assert not dups, f"Duplicate exports in {__name__}: {', '.join(dups)}"
