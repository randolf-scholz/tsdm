r"""Shared array factories and input data for backend tests."""

__all__ = [
    "ARRAY_FACTORIES",
    "NULLABLE_FLOAT_FACTORIES",
    "FLOAT_FACTORIES",
    "INT_FACTORIES",
    "FLOAT_DATA",
    "NULLABLE_FLOAT_DATA",
    "BACKENDS_WITH_NULL",
    "BACKENDS",
]


from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any, Final

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch

from tsdm.backend2 import (
    numpy as np_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as torch_backend,
)
from tsdm.backend2.pandas import arrow as pd_arrow_backend, numpy as pd_numpy_backend
from tsdm.backend2.protocols import ArrayAPI_Extension


def _numpy_nullable_float(data, /) -> pd.Series:
    r"""Preserve the Arrow null mask and any unmasked NaNs."""
    data = pa.array(data, type=pa.float64())
    values = data.to_numpy(zero_copy_only=False)
    mask = data.is_null().to_numpy(zero_copy_only=False)
    return pd.Series(pd.arrays.FloatingArray(values, mask))


PANDAS_NULLABLE_FLOAT_FACTORIES: Final = {
    "pandas-numpy": _numpy_nullable_float,
    "pandas-arrow": partial(pd.Series, dtype="float64[pyarrow]"),
}
NULLABLE_FLOAT_FACTORIES: Final = {
    **PANDAS_NULLABLE_FLOAT_FACTORIES,
    "polars": partial(pl.Series, dtype=pl.Float64),
    "pyarrow": partial(pa.array, type=pa.float64()),
}

FLOAT_FACTORIES: Final = {
    "numpy": partial(np.array, dtype=np.float64),
    "torch": partial(torch.tensor, dtype=torch.float64),
    **NULLABLE_FLOAT_FACTORIES,
}

INT_FACTORIES: Final = {
    "numpy": partial(np.array, dtype=np.int64),
    "torch": partial(torch.tensor, dtype=torch.int64),
    "pandas-numpy": partial(pd.Series, dtype="Int64"),
    "pandas-arrow": partial(pd.Series, dtype="int64[pyarrow]"),
    "polars": partial(pl.Series, dtype=pl.Int64),
    "pyarrow": partial(pa.array, type=pa.int64()),
}


FLOAT_DATA: Final = (0.0, 2.0, 8.0, float("nan"), -6.0)
NULLABLE_FLOAT_DATA: Final = pa.array([0.0, None, float("nan")], type=pa.float64())
NULLABLE_REDUCTION_DATA: Final = pa.array([*FLOAT_DATA, None], type=pa.float64())


BACKENDS_WITH_NULL: Final[dict[str, ArrayAPI_Extension[Any]]] = {
    "pandas-numpy": pd_numpy_backend,
    "pandas-arrow": pd_arrow_backend,
    "polars": pl_backend,
    "pyarrow": pa_backend,
}

BACKENDS: Final[dict[str, ArrayAPI_Extension[Any]]] = {
    "numpy": np_backend,
    "torch": torch_backend,
    **BACKENDS_WITH_NULL,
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
    **{f"complex{bits}": (-1.25 + 2j, 2.5 - 1j) for bits in (64, 128)},
    **{f"i{bits}": (-(2 ** (bits - 1)), 1) for bits in (8, 16, 32, 64, 128)},
    **{f"u{bits}": (2 ** (bits - 1), 1) for bits in (8, 16, 32, 64, 128)},
    **{f"f{bits}": (-1.25, 2.5) for bits in (16, 32, 64)},
    **{f"c{bits}": (-1.25 + 2j, 2.5 - 1j) for bits in (64, 128)},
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

NULLABLE_DATA_TYPES: Final = {
    f"{backend}-{name}": (
        backend,
        name,
        _NANOSECOND_VALUES[name]
        if backend != "polars" and name in _NANOSECOND_VALUES
        else _TABULAR_DTYPE_VALUES[name],
    )
    for backend, xp in BACKENDS_WITH_NULL.items()
    for name in xp.data_types.__all__
    if getattr(xp.data_types, name) is not None
}


ARRAY_FACTORIES = {
    "numpy": np.array,
    "pandas": pd.Series,
    "torch": torch.tensor,
    "polars": pl.Series,
    "pyarrow": pa.array,
}
