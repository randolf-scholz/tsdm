import subprocess
import sys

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


TEST_LAZY_IMPORT = """
import sys
import tsdm.backend2

assert "torch" not in sys.modules
assert "numpy" not in sys.modules
assert "pandas" not in sys.modules
assert "polars" not in sys.modules
"""


def test_lazy_imports() -> None:
    r"""Ensure actual backends are not imported."""
    subprocess.run([sys.executable, "-c", TEST_LAZY_IMPORT], check=True)
