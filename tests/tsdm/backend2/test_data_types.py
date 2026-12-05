__all__ = [
    "TestPandasDataTypes",
    "TestTemporalTypes",
]

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from tsdm.backend2 import array_namespace


class TestPandasDataTypes:
    PANDAS_DTYPES = {
        "bool": pd.ArrowDtype(pa.bool_()),
        "int16": pd.ArrowDtype(pa.int16()),
        "uint64": pd.ArrowDtype(pa.uint64()),
        "float32": pd.ArrowDtype(pa.float32()),
        "float64": pd.ArrowDtype(pa.float64()),
    }

    @pytest.mark.parametrize("name", PANDAS_DTYPES)
    def test_pandas_default_dtype(self, name: str) -> None:
        r"""Use the default storage for each kind of pandas numeric dtype."""
        series = pd.Series([1, 2, 3])
        xp = array_namespace(series)
        dtype = getattr(xp.data_types, name)
        assert dtype is getattr(xp, name)
        actual = xp.zeros_like(series, dtype=dtype)
        assert actual.dtype == self.PANDAS_DTYPES[name]
        nulls = xp.full_like(actual, None)
        assert nulls.dtype == actual.dtype
        assert list(map(bool, xp.is_null(nulls))) == [True, True, True]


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
                condition = pd.Series(mask, dtype="boolean")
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
