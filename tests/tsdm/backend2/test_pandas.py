from math import nan

import pandas as pd
import pyarrow as pa
import pytest

from tsdm.backend2 import array_namespace


class TestPandasBackend:
    PANDAS_DTYPES = {
        "bool": pd.ArrowDtype(pa.bool_()),
        "int16": pd.ArrowDtype(pa.int16()),
        "uint64": pd.ArrowDtype(pa.uint64()),
        "float32": pd.ArrowDtype(pa.float32()),
        "float64": pd.ArrowDtype(pa.float64()),
    }

    @pytest.mark.parametrize("dtype", ["bool", "int64", "int64[pyarrow]"])
    def test_empty_extrema(self, dtype: str) -> None:
        series = pd.Series([], dtype=dtype, name="values")
        xp = array_namespace(series)
        for reduce in (xp.nanmin, xp.nanmax):
            result = reduce(series)
            assert pd.api.types.is_scalar(result)
            assert pd.isna(result)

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

    @pytest.mark.parametrize("dtype", ["float64[pyarrow]", "Float64"])
    def test_pandas_full_like_nan(self, dtype: str) -> None:
        r"""Preserve an explicit NaN fill in nullable floating-point series."""
        series = pd.Series([1.0, 2.0], dtype=dtype)
        xp = array_namespace(series)
        result = xp.full_like(series, nan)
        assert result.dtype == series.dtype
        assert xp.is_nan(result).to_list() == [True, True]
        assert xp.is_null(result).to_list() == [False, False]

    def test_pandas_full_like_dtype_override(self) -> None:
        r"""Use the input dtype by default and honor an explicit dtype."""
        series = pd.Series([1, 2], index=["a", "b"], name="values", dtype="int8")
        xp = array_namespace(series)

        assert xp.full_like(series, 2).dtype == series.dtype
        expected = pd.Series(
            [1.5, 1.5], index=series.index, name=series.name, dtype="Float32"
        )
        actual = xp.full_like(series, 1.5, dtype=pd.Float32Dtype())
        pd.testing.assert_series_equal(actual, expected)

    def test_clip_matches_bounds_by_position(self) -> None:
        r"""Match by position and preserve the index and name of the result."""
        series = pd.Series([1, 9], index=["a", "b"], name="values", dtype="Int16")
        lower = pd.Series([3, 5], index=["b", "a"], dtype="Int16")
        expected = pd.Series(
            [3, 9], index=series.index, name=series.name, dtype="Int16"
        )
        xp = array_namespace(series)

        pd.testing.assert_series_equal(xp.clip(series, min=lower), expected)
        pd.testing.assert_series_equal(
            xp.clip(series.iloc[:1], min=lower), lower.rename(series.name)
        )

    def test_concat_preserves_index_labels(self) -> None:
        r"""Append series without resetting or aligning their indexes."""
        left = pd.Series([1], index=["b"], name="values", dtype="Int16")
        right = pd.Series([2, pd.NA], index=["b", "a"], name="values", dtype="Int16")
        expected = pd.Series(
            [1, 2, pd.NA], index=["b", "b", "a"], name="values", dtype="Int16"
        )
        xp = array_namespace(left)

        pd.testing.assert_series_equal(xp.concat([left, right]), expected)

    def test_drop_nat_in_timezone_aware_series(self) -> None:
        series = pd.Series(
            [pd.NaT, pd.Timestamp("2025-01-01", tz="UTC")],
            dtype="datetime64[ns, UTC]",
        )
        xp = array_namespace(series)

        pd.testing.assert_series_equal(xp.drop_null(series), series)
        pd.testing.assert_series_equal(xp.drop_nan(series), series.iloc[1:])

    def test_remove_outliers_preserves_large_integers_when_masking(self) -> None:
        series = pd.Series(
            [2**64 - 1, 0], index=["keep", "outlier"], name="values", dtype="uint64"
        )
        expected = pd.Series(
            [2**64 - 1, pd.NA], index=series.index, name=series.name, dtype="UInt64"
        )
        xp = array_namespace(series)

        result = xp.remove_outliers(
            series,
            drop=False,
            lower_bound=1,
            upper_bound=None,
            lower_inclusive=True,
            upper_inclusive=None,
        )
        pd.testing.assert_series_equal(result, expected)

    INCOMPATIBLE_FILLS = {
        "numpy-integer-nan": ("int8", nan),
        "numpy-boolean-null": ("bool", None),
        "nullable-integer-fraction": ("Int8", 1.5),
        "arrow-integer-fraction": ("int8[pyarrow]", 1.5),
        "arrow-boolean-out-of-range": ("bool[pyarrow]", 2),
    }

    @pytest.mark.parametrize("case", INCOMPATIBLE_FILLS)
    def test_pandas_full_like_rejects_incompatible_fill(self, case: str) -> None:
        r"""Reject an incompatible scalar even when the result would be empty."""
        dtype, value = self.INCOMPATIBLE_FILLS[case]
        series = pd.Series([1], dtype=dtype)
        xp = array_namespace(series)

        with pytest.raises((TypeError, ValueError)):
            xp.full_like(series, value)
