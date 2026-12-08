r"""Check native pandas behavior across both dtype namespaces."""

__all__ = ["test_self_comparison"]

import numpy as np
import pandas as pd
import pytest

from tsdm.backend2.pandas import arrow, numpy

from .namespaces import Backend

PANDAS_BACKENDS = {Backend.pandas_arrow: arrow, Backend.pandas_numpy: numpy}
DTYPE_CASES = [
    (backend, name)
    for backend, xp in PANDAS_BACKENDS.items()
    for name in xp.data_types.__all__
    if getattr(xp.data_types, name) is not None
]

EXAMPLE_VALUES = {
    "b": True,
    "c": 1 + 2j,
    "m": pd.Timedelta(seconds=1),
    "M": pd.Timestamp("2020-01-01"),
    "O": "value",
}


@pytest.mark.parametrize(("backend", "name"), DTYPE_CASES)
def test_self_comparison(backend: Backend, name: str) -> None:
    r"""Check the values and dtype pandas produces for Series self-comparison."""
    xp = PANDAS_BACKENDS[backend]
    dtype = xp.get_dtype(name)
    match name:
        case "null":
            value = None
        case _ if name.endswith("_utc"):
            value = pd.Timestamp("2020-01-01", tz="UTC")
        case _:
            value = EXAMPLE_VALUES.get(dtype.kind, 1)

    series = pd.Series([value, None], dtype=dtype)
    assert series.dtype == dtype
    assert series.isna().tolist() == [value is None, True]

    match backend, name:
        case Backend.pandas_arrow, "null":
            expected = pd.Series([False, False], dtype=xp.bool)
        case Backend.pandas_numpy, _ if dtype.kind in "cmM":
            # Missing complex and temporal values are NaN and NaT respectively.
            expected = pd.Series([True, False], dtype=np.dtype("bool"))
        case _:
            expected = pd.Series([True, pd.NA], dtype=xp.bool)

    result = series == series
    assert result.dtype == expected.dtype
    pd.testing.assert_series_equal(result, expected)
