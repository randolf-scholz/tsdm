import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

from tsdm.backend2 import array_namespace

_DATA = [0.0, 2.0, float("nan"), 8.0]
_EXPECTED = [0.0, 0.25, float("nan"), 1.0]


ARRAYS = {
    "numpy": np.array(_DATA),
    "pandas": pd.Series(_DATA),
    "torch": torch.tensor(_DATA),
    "polars": pl.Series(_DATA),
}


def normalize(x, /):
    xp = array_namespace(x)
    return x / xp.nanmax(x)


@pytest.mark.parametrize("case", ARRAYS)
def test_normalize(case: str) -> None:
    array = ARRAYS[case]
    result = normalize(array)
    # compare array to expected
