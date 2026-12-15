__all__ = [
    "NULLABLE_FLOAT_SAMPLES",
    "RAW_DATA_SAMPLES",
    "SAMPLE_DATA",
    "SAMPLES_WITH_NAT",
    # functions
    "get_sample",
]

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from math import inf, nan
from typing import Final, Literal

import pandas as pd

from tsdm.backend2.abstract import PyScalar

from .backends import Backend
from .dtypes import DTYPE_ALIASES, DtypeName, DTypes, get_dtype

_EPOCH = datetime(1970, 1, 1)
_EPOCH_UTC = _EPOCH.replace(tzinfo=UTC)
_TEMPORAL_OFFSETS: dict[Literal["ms", "us", "ns"], timedelta] = {
    "ms": timedelta(milliseconds=1),
    "us": timedelta(microseconds=1),
    # Polars converts temporal values to Python's microsecond resolution.
    "ns": timedelta(microseconds=1),
}
RAW_DATA_SAMPLES: Final[Mapping[DtypeName | None, list[PyScalar] | None]] = frozendict({
    None: None,  # Unavailable dtype, distinct from the native null dtype.
    "null": [None],
    "bool": [None, True, False],
    "string": [None, "foo", "bar", ""],
    **{
        f"i{bits}": [None, -(2 ** (bits - 1)), 0, 2 ** (bits - 1) - 1]
        for bits in (8, 16, 32, 64)
    },
    "int128": [None, -(2**127), 0, 2**127 - 1],
    **{f"u{bits}": [None, 0, 1, 2**bits - 1] for bits in (8, 16, 32, 64)},
    "uint128": [None, 0, 1, 2**128 - 1],
    **{
        f"f{bits}": [None, 0.0, -0.0, 1.0, 1 / 128, nan, inf, -inf]
        for bits in (16, 32, 64)
    },
    **{
        f"c{bits}": [
            None,
            0j,
            1 + 2j,
            complex(1, inf),
            complex(-inf, 1),
            complex(nan, 1),
            complex(1, nan),
            complex(nan, inf),
            complex(inf, nan),
            complex(nan, nan),
        ]
        for bits in (32, 64, 128)
    },
    **{
        f"duration_{unit}": [None, -offset, timedelta(), offset]
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
    **{
        f"timestamp_{unit}": [None, _EPOCH - offset, _EPOCH, _EPOCH + offset]
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
    **{
        f"timestamp_{unit}_utc": [
            None,
            _EPOCH_UTC - offset,
            _EPOCH_UTC,
            _EPOCH_UTC + offset,
        ]
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
})


def get_sample(backend: Backend, name: DtypeName, /) -> list[PyScalar]:
    r"""Return the raw sample, omitting the leading null for non-nullable dtypes."""
    name = DTYPE_ALIASES.get(name, name)
    values = RAW_DATA_SAMPLES[name]
    dtype = get_dtype(backend, name)
    assert dtype is not None
    assert values is not None
    # NumPy-backed pandas temporal dtypes store missing values as NaT.
    nullable = backend in Backend.ARROW_BASED or (
        isinstance(dtype, pd.api.extensions.ExtensionDtype) and dtype.kind not in "mM"
    )
    return values if nullable else values[1:]


SAMPLE_DATA: Final[Sequence[tuple[Backend, DtypeName]]] = [
    (backend, name)
    for backend in Backend
    for name in DTypes
    if (get_dtype(backend, name)) is not None
]


NULLABLE_FLOAT_SAMPLES: Final[list[tuple[Backend, DtypeName]]] = [
    (backend, dtype) for backend, dtype in SAMPLE_DATA if backend in Backend.NULLABLE
]


SAMPLES_WITH_NAT: Final[dict[tuple[Backend, DtypeName], list[PyScalar]]] = {
    (backend, dtype): values
    for backend in (Backend.numpy, Backend.pandas_numpy_nullable)
    for dtype, values in (
        ("timestamp_ns", [None, datetime(2025, 1, 1)]),
        ("duration_ns", [None, 1]),
    )
}
