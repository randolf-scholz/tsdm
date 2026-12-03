import subprocess
import sys
from functools import partial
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


class TestPandasBackend:
    PANDAS_DTYPES = {
        "bool": pd.ArrowDtype(pa.bool_()),
        "int16": pd.ArrowDtype(pa.int16()),
        "uint64": pd.ArrowDtype(pa.uint64()),
        "float32": pd.ArrowDtype(pa.float32()),
        "float64": pd.ArrowDtype(pa.float64()),
        "float16": pd.ArrowDtype(pa.float16()),
    }

    @pytest.mark.parametrize("name", PANDAS_DTYPES)
    def test_pandas_default_dtype(self, name: str) -> None:
        r"""Use the default storage for each kind of pandas numeric dtype."""
        series = pd.Series([1, 2, 3])
        xp = array_namespace(series)
        actual = xp.zeros_like(series, dtype=getattr(xp, name))
        assert actual.dtype == self.PANDAS_DTYPES[name]
        nulls = xp.full_like(actual, None)
        assert nulls.dtype == actual.dtype
        assert list(map(bool, xp.is_null(nulls))) == [True, True, True]

    @pytest.mark.parametrize("dtype", ["float64[pyarrow]", "Float64"])
    def test_pandas_full_like_nan(self, dtype: str) -> None:
        r"""Preserve an explicit NaN fill in nullable floating-point series."""
        series = pd.Series([1.0, 2.0], dtype=dtype)
        xp = array_namespace(series)
        result = xp.full_like(series, nan)
        assert result.dtype == series.dtype
        assert xp.is_nan(result).to_list() == [True, True]
        assert xp.is_null(result).to_list() == [False, False]


class TestNullableFloatTypes:
    _DATA = pa.array([0.0, 2.0, 8.0, float("nan"), -6.0, None], type=pa.float64())
    REDUCTION_ARRAYS = {
        "pandas-arrow": pd.Series(_DATA, dtype="double[pyarrow]"),
        "pandas-numpy": pd.Series(_DATA, dtype="Float64"),
        "polars": pl.Series(_DATA),
        "pyarrow": pa.array(_DATA),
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

    _NULL_DATA = pa.array([0.0, None, float("nan")], type=pa.float64())
    NULLABLE_FLOAT = {
        "pandas-numpy": pd.Series(_NULL_DATA, dtype="Float64"),
        "pandas-arrow": pd.Series(_NULL_DATA, dtype="float64[pyarrow]"),
        "polars": pl.Series(_NULL_DATA, dtype=pl.Float64),
        "pyarrow": pa.array(_NULL_DATA, type=pa.float64()),
    }

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_nullable_data(self, case: str) -> None:
        r"""Nulls and NaNs have separate equality rules."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [False, True, False]
        assert list(map(bool, xp.is_nan(array))) == [False, False, True]

    _NAN_DATA = pa.array([0.0, float("nan")], type=pa.float64())
    NAN_DATA = {
        "pandas": pd.Series(_NAN_DATA, dtype="float64"),
        "pandas-numpy": pd.Series(_NAN_DATA, dtype="Float64"),
        "pandas-arrow": pd.Series(_NAN_DATA, dtype="float64[pyarrow]"),
        "polars": pl.Series(_NAN_DATA, dtype=pl.Float64),
        "pyarrow": pa.array(_NAN_DATA, type=pa.float64()),
        "torch": torch.tensor(_NAN_DATA, dtype=torch.float64),
        "numpy": np.array(_NAN_DATA, dtype=np.float64),
    }

    @pytest.mark.parametrize("case", NAN_DATA)
    def test_floating_nan(self, case: str) -> None:
        array = self.NAN_DATA[case]
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [False, False]
        assert list(map(bool, xp.is_nan(array))) == [False, True]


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


class TestWhereOperator:
    WHERE_ARRAY_FACTORIES = {
        "pandas-numpy-nullable": (
            partial(pd.Series, dtype="boolean"),
            partial(pd.Series, dtype="Float64"),
        ),
        "pandas-arrow-nullable": (
            partial(pd.Series, dtype="bool[pyarrow]"),
            partial(pd.Series, dtype="float64[pyarrow]"),
        ),
        "polars": (
            partial(pl.Series, dtype=pl.Boolean),
            partial(pl.Series, dtype=pl.Float64),
        ),
        "pyarrow": (
            partial(pa.array, type=pa.bool_()),
            partial(pa.array, type=pa.float64()),
        ),
    }

    @pytest.mark.parametrize("case", WHERE_ARRAY_FACTORIES)
    def test_conformance(self, case: str) -> None:
        r"""Select values elementwise and propagate null conditions."""
        make_condition, make_data = self.WHERE_ARRAY_FACTORIES[case]
        condition = make_condition([True, False, None])
        x = make_data([1.0, None, 3.0])
        y = make_data([4.0, 5.0, 6.0])
        xp = array_namespace(condition)

        assert xp.equals(xp.where(condition, x, y), make_data([1.0, 5.0, None]))
        assert xp.equals(xp.where(condition, y, x), make_data([4.0, None, None]))
        assert xp.equals(xp.where(condition, 0.0, y), make_data([0.0, 5.0, None]))
        assert xp.equals(xp.where(condition, x, 0.0), make_data([1.0, 0.0, None]))

    @pytest.mark.parametrize("case", WHERE_ARRAY_FACTORIES)
    def test_scalar_branches(self, case: str) -> None:
        r"""Broadcast both scalar branches to the condition and propagate its null."""
        make_condition, make_data = self.WHERE_ARRAY_FACTORIES[case]
        condition = make_condition([True, False, None])
        if isinstance(condition, pd.Series):
            condition = condition.set_axis(["a", "b", "c"]).rename("condition")

        xp = array_namespace(condition)
        result = xp.where(condition, 1.0, 2.0)

        if isinstance(condition, pd.Series):
            expected = pd.Series(
                [1.0, 2.0, np.nan], index=condition.index, name=condition.name
            )
            pd.testing.assert_series_equal(result, expected)
        else:
            assert xp.equals(result, make_data([1.0, 2.0, None]))

    def test_pandas_aligns_to_series_branch(self) -> None:
        r"""Propagate missing conditions after alignment and retain branch metadata."""
        condition = pd.Series(
            [True, False, pd.NA], index=["c", "d", "a"], dtype="boolean"
        )
        y = pd.Series(
            [1, 2, 3, 4], index=["a", "b", "c", "d"], name="right", dtype="Int16"
        )
        expected = pd.Series(
            [pd.NA, pd.NA, 0, 4], index=y.index, name=y.name, dtype=y.dtype
        )
        xp = array_namespace(y)

        pd.testing.assert_series_equal(xp.where(condition, 0, y), expected)

    def test_pandas_preserves_large_integers(self) -> None:
        r"""Represent a null condition without rounding large integer values."""
        condition = pd.Series([True, pd.NA], dtype="bool[pyarrow]")
        x = pd.Series([2**64 - 1, 1], dtype="uint64")
        expected = pd.Series([2**64 - 1, pd.NA], dtype="UInt64")
        xp = array_namespace(x)

        pd.testing.assert_series_equal(xp.where(condition, x, 0), expected)
