import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from tsdm.backend2 import array_namespace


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
        dtype = getattr(xp, name)
        expected_dtype = (
            expected.type if isinstance(expected, pa.Array) else expected.dtype
        )
        assert dtype == expected_dtype

        ones = xp.ones_like(condition, dtype=dtype)
        zeros = xp.zeros_like(condition, dtype=dtype)
        assert xp.equals(xp.where(condition, ones, zeros), expected)
        nulls = xp.full_like(expected, None, dtype=dtype)
        assert list(map(bool, xp.is_null(nulls))) == [True, True, True]
