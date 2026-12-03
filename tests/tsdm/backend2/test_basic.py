import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

from tsdm.backend2 import array_namespace

_DATA = [0.0, 2.0, float("nan"), -8.0]
_EXPECTED = [0.0, 0.25, float("nan"), -1.0]


ARRAYS = {
    "numpy": np.array(_DATA),
    "pandas": pd.Series(_DATA),
    "torch": torch.tensor(_DATA),
    "polars": pl.Series(_DATA),
}
EXPECTED = {
    "numpy": np.array(_EXPECTED),
    "pandas": pd.Series(_EXPECTED),
    "torch": torch.tensor(_EXPECTED),
    "polars": pl.Series(_EXPECTED),
}


def normalize(x, /):
    r"""Normalize by maximum absolute value."""
    xp = array_namespace(x)
    return x / xp.nanmax(xp.abs(x))


@pytest.mark.parametrize("case", ARRAYS)
def test_normalize(case: str) -> None:
    """This tests basic integration of array api.

    It checks 3 things:

    1. built-in array api like `xp.abs` is available.
    2. custom array api like `xp.nanmax` is available.
    3. operator forwarding works.
    """
    array = ARRAYS[case]
    expected = EXPECTED[case]
    result = normalize(array)
    # TODO: compare array to expected
