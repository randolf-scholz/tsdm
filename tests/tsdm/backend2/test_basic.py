import subprocess
import sys
from typing import assert_type

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch

from tsdm.backend2 import array_namespace

TEST_LAZY_IMPORT = """
import sys
import tsdm.backend2

assert "torch" not in sys.modules
assert "numpy" not in sys.modules
assert "pandas" not in sys.modules
assert "polars" not in sys.modules
assert "pyarrow" not in sys.modules
"""


def test_lazy_imports() -> None:
    r"""Ensure actual backends are not imported."""
    subprocess.run([sys.executable, "-c", TEST_LAZY_IMPORT], check=True)


class TestKernelAvailability:
    _DATA = [0.0, 2.0, float("nan"), -8.0]
    _EXPECTED = [0.0, 0.25, float("nan"), -1.0]

    ARRAYS = {
        "numpy": np.array(_DATA),
        "pandas": pd.Series(_DATA),
        "torch": torch.tensor(_DATA),
        "polars": pl.Series(_DATA),
        "pyarrow": pa.array(_DATA),
    }
    EXPECTED = {
        "numpy": np.array(_EXPECTED),
        "pandas": pd.Series(_EXPECTED),
        "torch": torch.tensor(_EXPECTED),
        "polars": pl.Series(_EXPECTED),
        "pyarrow": pa.array(_EXPECTED),
    }

    @staticmethod
    def normalize(x, /):
        r"""Normalize by maximum absolute value."""
        xp = array_namespace(x)
        return x / xp.nanmax(xp.abs(x))

    @pytest.mark.parametrize("case", ARRAYS)
    def test_normalize(self, case: str) -> None:
        r"""Exercise standard operations, extensions, and native division."""
        array = self.ARRAYS[case]
        expected = self.EXPECTED[case]
        xp = array_namespace(array)
        result = self.normalize(array)
        assert not xp.equals(result, expected)
        assert xp.equals(result, expected, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_equals_mismatch(self, case: str) -> None:
        r"""Reject differently shaped arrays and a NaN paired with a finite value."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        finite = array[:1]
        missing = array[2:3]
        assert not xp.equals(array, finite)
        assert not xp.equals(finite, missing)
        assert not xp.equals(finite, missing, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_boolean_creation(self, case: str) -> None:
        r"""Create boolean fills and distinguish input NaNs from nulls."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        zeros = xp.zeros_like(array, dtype=xp.bool)
        ones = xp.ones_like(array, dtype=xp.bool)
        for result, value in ((zeros, False), (ones, True)):
            dtype = result.type if isinstance(result, pa.Array) else result.dtype
            assert dtype == xp.bool
            assert list(map(bool, result)) == [value] * len(array)
        assert xp.equals(xp.is_null(array), zeros)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_full_like(self, case: str) -> None:
        r"""Fill a native array with a scalar and the requested dtype."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        result = xp.full_like(array, 7, dtype=xp.int16)
        dtype = result.type if isinstance(result, pa.Array) else result.dtype
        assert dtype == xp.int16
        assert list(map(int, result)) == [7] * len(array)

    NULLABLE = {
        "pandas": pd.Series([None, float("nan")], dtype=object),
        "pandas-arrow": pd.Series(
            pa.array([None, float("nan")]), dtype="float64[pyarrow]"
        ),
        "polars": pl.Series([None, float("nan")]),
        "pyarrow": pa.array([None, float("nan")]),
    }

    @pytest.mark.parametrize("case", NULLABLE)
    def test_nulls(self, case: str) -> None:
        r"""Nulls and NaNs have separate equality rules."""
        array = self.NULLABLE[case]
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [True, False]
        null, nan = array[:1], array[1:]
        assert xp.equals(null, null)
        assert not xp.equals(nan, nan)
        assert xp.equals(nan, nan, equal_nan=True)
        assert not xp.equals(null, nan, equal_nan=True)


class TestStaticTyping:
    def test_numpy(self) -> None:
        np_array = np.array([1, 2, 3])
        xp = array_namespace(np_array)
        assert_type(xp.abs(np_array), np.ndarray)
        assert_type(xp.equals(np_array, np_array), bool)

    def test_torch(self) -> None:
        torch_tensor = torch.tensor([1, 2, 3])
        xp = array_namespace(torch_tensor)
        assert_type(xp.abs(torch_tensor), torch.Tensor)

    def test_pandas(self) -> None:
        pd_series = pd.Series([1, 2, 3])
        xp = array_namespace(pd_series)
        assert_type(xp.abs(pd_series), pd.Series)

    def test_polars(self) -> None:
        pl_series = pl.Series([1, 2, 3])
        xp = array_namespace(pl_series)
        assert_type(xp.abs(pl_series), pl.Series)

    def test_pyarrow(self) -> None:
        pa_array = pa.array([1, 2, 3])
        xp = array_namespace(pa_array)
        assert_type(xp.abs(pa_array), pa.Array)
