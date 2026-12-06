r"""Shared array factories and input data for backend tests."""

from datetime import UTC, datetime, timedelta
from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch

from tsdm.backend2 import polars as pl_backend, pyarrow as pa_backend
from tsdm.backend2.pandas import arrow as pd_arrow_backend, numpy as pd_numpy_backend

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

TABULAR_BACKENDS = {
    "pandas-numpy": pd_numpy_backend,
    "pandas-arrow": pd_arrow_backend,
    "polars": pl_backend,
    "pyarrow": pa_backend,
}

_EPOCH = datetime(1970, 1, 1)
_EPOCH_UTC = _EPOCH.replace(tzinfo=UTC)
_TEMPORAL_OFFSETS = {
    "ms": timedelta(milliseconds=1),
    "us": timedelta(microseconds=1),
    # Polars converts temporal values to Python's microsecond resolution.
    "ns": timedelta(microseconds=1),
}
_TABULAR_DTYPE_VALUES = {
    "null": (None, None),
    "bool": (True, False),
    "string": ("é", ""),
    **{f"int{bits}": (-(2 ** (bits - 1)), 1) for bits in (8, 16, 32, 64, 128)},
    **{f"uint{bits}": (2 ** (bits - 1), 1) for bits in (8, 16, 32, 64, 128)},
    **{f"float{bits}": (-1.25, 2.5) for bits in (16, 32, 64)},
    **{
        f"duration_{unit}": (-offset, offset)
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
    **{
        f"timestamp_{unit}": (_EPOCH - offset, _EPOCH + offset)
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
    **{
        f"timestamp_{unit}_utc": (_EPOCH_UTC - offset, _EPOCH_UTC + offset)
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
}
_NANOSECOND_VALUES = {
    "duration_ns": (pd.Timedelta(-1, unit="ns"), pd.Timedelta(1, unit="ns")),
    "timestamp_ns": (pd.Timestamp(-1, unit="ns"), pd.Timestamp(1, unit="ns")),
    "timestamp_ns_utc": (
        pd.Timestamp(-1, unit="ns", tz=UTC),
        pd.Timestamp(1, unit="ns", tz=UTC),
    ),
}

TABULAR_DTYPE_CASES = {
    f"{backend}-{name}": (
        backend,
        name,
        _NANOSECOND_VALUES[name]
        if backend != "polars" and name in _NANOSECOND_VALUES
        else _TABULAR_DTYPE_VALUES[name],
    )
    for backend, xp in TABULAR_BACKENDS.items()
    for name in xp.data_types.__all__
}
