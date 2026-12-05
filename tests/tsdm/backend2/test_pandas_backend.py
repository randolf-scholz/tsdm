r"""Check native pandas behavior across both dtype namespaces."""

__all__ = ["test_self_comparison"]

import numpy as np
import pandas as pd
import pytest

from tsdm.backend2.pandas import arrow, numpy

PANDAS_BACKENDS = {"arrow": arrow, "numpy": numpy}
DTYPE_CASES = [
    (backend, name)
    for backend, xp in PANDAS_BACKENDS.items()
    for name in xp.data_types.__all__
]

EXAMPLE_VALUES = {
    "b": True,
    "m": pd.Timedelta(seconds=1),
    "M": pd.Timestamp("2020-01-01"),
    "O": "value",
}


@pytest.mark.parametrize(("backend", "name"), DTYPE_CASES)
def test_self_comparison(backend: str, name: str) -> None:
    r"""Check the values and dtype pandas produces for Series self-comparison."""
    xp = PANDAS_BACKENDS[backend]
    dtype = getattr(xp.data_types, name)
    value = EXAMPLE_VALUES.get(dtype.kind, 1)
    if name.endswith("_utc"):
        value = pd.Timestamp("2020-01-01", tz="UTC")

    series = pd.Series([value, None], dtype=dtype)
    assert series.dtype == dtype
    assert series.isna().tolist() == [False, True]

    # NumPy-backed temporal comparisons represent NaT equality as false.
    if backend == "numpy" and dtype.kind in "mM":
        expected = pd.Series([True, False], dtype=np.dtype("bool"))
    else:
        expected = pd.Series([True, pd.NA], dtype=xp.bool)

    result = series == series
    assert result.dtype == expected.dtype
    pd.testing.assert_series_equal(result, expected)
