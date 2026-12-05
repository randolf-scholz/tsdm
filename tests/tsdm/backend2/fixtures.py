r"""Shared array factories and input data for backend tests."""

from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch

ARRAY_FACTORIES = {
    "numpy": np.array,
    "pandas": pd.Series,
    "torch": torch.tensor,
    "polars": pl.Series,
    "pyarrow": pa.array,
}

STANDARD_FLOAT_DATA = (0.0, 2.0, 8.0, float("nan"), -6.0)


def _numpy_nullable_float(data: pa.Array, /) -> pd.Series:
    r"""Preserve the Arrow null mask and any unmasked NaNs."""
    values = data.to_numpy(zero_copy_only=False)
    mask = data.is_null().to_numpy(zero_copy_only=False)
    return pd.Series(pd.arrays.FloatingArray(values, mask))


PANDAS_NULLABLE_FLOAT_FACTORIES = {
    "pandas-numpy": _numpy_nullable_float,
    "pandas-arrow": partial(pd.Series, dtype="float64[pyarrow]"),
}
NULLABLE_FLOAT_FACTORIES = {
    **PANDAS_NULLABLE_FLOAT_FACTORIES,
    "polars": partial(pl.Series, dtype=pl.Float64),
    "pyarrow": partial(pa.array, type=pa.float64()),
}

NULLABLE_FLOAT_DATA = pa.array([0.0, None, float("nan")], type=pa.float64())
NULLABLE_REDUCTION_DATA = pa.array([*STANDARD_FLOAT_DATA, None], type=pa.float64())
