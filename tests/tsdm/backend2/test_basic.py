import subprocess
import sys
from math import nan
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
    _DATA = [0.0, 2.0, 8.0, float("nan"), -6.0]
    _EXPECTED = [0.0, 0.25, 1.0, float("nan"), -0.75]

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

    REDUCTION_ARRAYS = {
        **ARRAYS,
        "pandas-arrow-float64": pd.Series(
            pa.array([*_DATA, None]), dtype="float64[pyarrow]"
        ),
        "pandas-arrow-float16": pd.Series(
            pa.array([*_DATA, None], type=pa.float16()),
            dtype=pd.ArrowDtype(pa.float16()),
        ),
        "polars": pl.Series([*_DATA, None]),
        "pyarrow": pa.array([*_DATA, None]),
        "pyarrow-float16": pa.array([*_DATA, None], type=pa.float16()),
    }

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    def test_nan_reductions(self, case: str) -> None:
        r"""Reduce over the observed values, using population variance."""
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)
        maximum = xp.nanmax(array)
        minimum = xp.nanmin(array)
        mean = xp.nanmean(array)
        std = xp.nanstd(array)
        assert float(maximum) == 8.0
        assert float(minimum) == -6.0
        assert float(mean) == 1.0
        assert float(std) == 5.0

        std_1 = xp.nanstd(array, correction=1)
        assert float(std_1) == pytest.approx((100 / (4 - 1)) ** 0.5)

    ARROW_BOOLEAN_ARRAYS = {
        "pandas-arrow": pd.Series([True, False, None], dtype="bool[pyarrow]"),
        "pyarrow": pa.array([True, False, None]),
    }

    @pytest.mark.parametrize("case", ARROW_BOOLEAN_ARRAYS)
    def test_arrow_boolean_nanstd(self, case: str) -> None:
        r"""Treat boolean values as zero and one for the standard deviation."""
        array = self.ARROW_BOOLEAN_ARRAYS[case]
        xp = array_namespace(array)
        std = xp.nanstd(array)
        assert float(std) == 0.5

    _NULL_DATA = pa.array([0.0, None, float("nan")], type=pa.float64())
    NULLABLE_FLOAT = {
        "pandas-numpy": pd.Series(_NULL_DATA, dtype=np.float64),
        "pandas-arrow": pd.Series(_NULL_DATA, dtype="float64[pyarrow]"),
        "polars": pl.Series(_NULL_DATA, dtype=pl.Float64),
        "pyarrow": pa.array(_NULL_DATA, type=pa.float64()),
    }

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_nullable_data(self, case: str) -> None:
        r"""Nulls and NaNs have separate equality rules."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        match case:
            case "pandas-numpy":
                expected_nan = [False, True, True]
                expected_null = [False, False, False]
            case _:
                expected_nan = [False, False, True]
                expected_null = [False, True, False]

        assert list(map(bool, xp.is_null(array))) == expected_null
        assert list(map(bool, xp.is_nan(array))) == expected_nan

    NAN_DATA = {
        "pandas-numpy": pd.Series([0.0, nan], dtype=np.float64),
        "pandas-arrow": pd.Series([0.0, nan], dtype="float64[pyarrow]"),
        "polars": pl.Series([0.0, nan], dtype=pl.Float64),
        "pyarrow": pa.array([0.0, nan], type=pa.float64()),
        "torch": torch.tensor([0.0, nan], dtype=torch.float64),
        "numpy": np.array([0.0, nan], dtype=np.float64),
    }

    @pytest.mark.parametrize("case", NAN_DATA)
    def test_floating_nan(self, case: str) -> None:
        array = self.NAN_DATA[case]
        xp = array_namespace(array)
        expected_nan = [False, True]
        expected_null = [False, False]

        assert list(map(bool, xp.is_null(array))) == expected_null
        assert list(map(bool, xp.is_nan(array))) == expected_nan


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
