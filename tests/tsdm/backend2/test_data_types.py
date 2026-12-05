__all__ = [
    "TestPandasDataTypes",
    "TestTemporalTypes",
]

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from pandas.api.types import pandas_dtype

from tsdm.backend2 import array_namespace


class TestPandasDataTypes:
    ARROW_DTYPES = {
        "bool": "bool[pyarrow]",
        "int16": "int16[pyarrow]",
        "uint64": "uint64[pyarrow]",
        "float32": "float32[pyarrow]",
        "float64": "float64[pyarrow]",
    }
    NUMPY_DTYPES = {
        "bool": "boolean",
        "int16": "Int16",
        "uint64": "UInt64",
        "float32": "Float32",
        "float64": "Float64",
    }
    PANDAS_DTYPES = {
        "int16": NUMPY_DTYPES,
        "Int16": NUMPY_DTYPES,
        "int16[pyarrow]": ARROW_DTYPES,
    }

    @pytest.mark.parametrize("input_dtype", PANDAS_DTYPES)
    def test_pandas_default_dtypes(self, input_dtype: str) -> None:
        r"""Use the default dtypes for the storage family of the input values."""
        series = pd.Series(
            [1, 2, 3], dtype=input_dtype, index=["a", "b", "c"], name="x"
        )
        xp = array_namespace(series)
        for name, expected_dtype in self.PANDAS_DTYPES[input_dtype].items():
            dtype = getattr(xp.data_types, name)
            assert dtype is getattr(xp, name)
            actual = xp.zeros_like(series, dtype=dtype)
            assert actual.dtype == pandas_dtype(expected_dtype)
            nulls = xp.full_like(actual, None)
            assert nulls.dtype == actual.dtype
            expected = xp.ones_like(series, dtype=xp.bool)
            pd.testing.assert_series_equal(xp.is_null(nulls), expected)

    @pytest.mark.parametrize("input_dtype", PANDAS_DTYPES)
    def test_pandas_nan_mask_dtype(self, input_dtype: str) -> None:
        r"""Preserve labels and use the namespace boolean dtype for NaN masks."""
        series = pd.Series([1], dtype=input_dtype, index=["a"], name="x")
        xp = array_namespace(series)
        expected = xp.zeros_like(series, dtype=xp.bool)
        pd.testing.assert_series_equal(xp.is_nan(series), expected)


class TestTemporalTypes:
    TEMPORAL_DTYPES = {
        "duration_ms": pa.duration("ms"),
        "duration_us": pa.duration("us"),
        "duration_ns": pa.duration("ns"),
        "timestamp_ms": pa.timestamp("ms"),
        "timestamp_us": pa.timestamp("us"),
        "timestamp_ns": pa.timestamp("ns"),
        "timestamp_ms_utc": pa.timestamp("ms", tz="UTC"),
        "timestamp_us_utc": pa.timestamp("us", tz="UTC"),
        "timestamp_ns_utc": pa.timestamp("ns", tz="UTC"),
    }

    @pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
    @pytest.mark.parametrize("name", TEMPORAL_DTYPES)
    def test_temporal_dtype(self, backend: str, name: str) -> None:
        r"""Preserve the unit, timezone, and validity of temporal data."""
        arrow_dtype = self.TEMPORAL_DTYPES[name]
        data = pa.array([1, 0, None], type=arrow_dtype)
        mask = pa.array([True, False, None], type=pa.bool_())
        match backend:
            case "pandas":
                condition = pd.Series(mask, dtype="bool[pyarrow]")
                expected = pd.Series(data, dtype=pd.ArrowDtype(arrow_dtype))
            case "polars":
                condition = pl.Series(mask)
                expected = pl.Series(data)
            case "pyarrow":
                condition = mask
                expected = data
            case _:
                raise ValueError(f"Unknown backend {backend!r}")

        xp = array_namespace(condition)
        dtype = getattr(xp.data_types, name)
        assert dtype is getattr(xp, name)
        expected_dtype = (
            expected.type if isinstance(expected, pa.Array) else expected.dtype
        )
        assert dtype == expected_dtype

        zeros = xp.zeros_like(condition, dtype=dtype)
        ones = xp.ones_like(condition, dtype=dtype)
        assert xp.array_equal(xp.where(condition, ones, zeros), expected)
        nulls = xp.full_like(expected, None, dtype=dtype)
        assert list(map(bool, xp.is_null(nulls))) == [True, True, True]

        assert xp.array_equal(xp.drop_nan(expected), expected)
        assert xp.array_equal(xp.drop_null(expected), expected[:2])
