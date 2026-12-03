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

    INCOMPATIBLE_FILLS = {
        "numpy-integer-nan": ("int8", nan),
        "numpy-boolean-null": ("bool", None),
        "nullable-integer-fraction": ("Int8", 1.5),
        "arrow-integer-fraction": ("int8[pyarrow]", 1.5),
        "arrow-boolean-out-of-range": ("bool[pyarrow]", 2),
    }

    @pytest.mark.parametrize("case", INCOMPATIBLE_FILLS)
    @pytest.mark.parametrize("size", [0, 2])
    def test_pandas_full_like_rejects_incompatible_fill(
        self, case: str, size: int
    ) -> None:
        r"""Reject an incompatible scalar even when the result would be empty."""
        dtype, value = self.INCOMPATIBLE_FILLS[case]
        series = pd.Series([1] * size, dtype=dtype)
        xp = array_namespace(series)

        with pytest.raises((TypeError, ValueError), match=r"Cannot fill|NaN"):
            xp.full_like(series, value)
