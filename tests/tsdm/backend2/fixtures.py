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
    "RAW_DATA_SAMPLES",
    "ARRAY_DATA_SAMPLES",
    "NUMPY_TEMPORAL_ARRAYS",
    "TEMPORAL_ARRAYS",
]

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from enum import Flag, auto
from functools import partial
from math import inf, nan, pi
from typing import Any, Final, NamedTuple
from warnings import catch_warnings, filterwarnings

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
from tsdm.backend2.protocols import ArrayAPI_Extension, PyScalar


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

RAW_DATA_SAMPLES: Final[dict[str | None, list[PyScalar] | None]] = {
    None: None,  # Unavailable dtype, distinct from the native null dtype.
    "null": [None],
    "bool": [None, True, False],
    "string": [None, "foo", "bar", ""],
    **{
        name: [None, -(2 ** (bits - 1)), 0, 2 ** (bits - 1) - 1]
        for bits in (8, 16, 32, 64)
        for name in (f"int{bits}", f"i{bits}")
    },
    **{
        name: [None, 0, 1, 2**bits - 1]
        for bits in (8, 16, 32, 64)
        for name in (f"uint{bits}", f"u{bits}")
    },
    "int128": [None, -(2**127), 0, 2**127 - 1],
    "uint128": [None, 0, 1, 2**128 - 1],
    # Round pi to each dtype first so the Python float round-trips exactly.
    **{
        name: [None, 0.0, -0.0, 1.0, rounded_pi, nan, inf, -inf]
        for bits, rounded_pi in (
            (16, float(np.float16(pi))),
            (32, float(np.float32(pi))),
            (64, pi),
        )
        for name in (f"float{bits}", f"f{bits}")
    },
    **{
        name: [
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
        for name in (f"complex{bits}", f"c{bits}")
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
}


def _make_array_sample(xp: ArrayAPI_Extension[Any], name: str, /) -> Any:
    r"""Build a native array, dropping the leading null for non-nullable dtypes."""
    dtype = getattr(xp.data_types, name)
    values = RAW_DATA_SAMPLES[name if dtype is not None else None]
    if values is None:
        return None
    return xp.asarray(values if xp.supports_null(dtype) else values[1:], dtype=dtype)


with catch_warnings():
    filterwarnings(
        "ignore", message="ComplexHalf support is experimental", category=UserWarning
    )
    ARRAY_DATA_SAMPLES: Final = {
        backend: {name: _make_array_sample(xp, name) for name in xp.data_types.__all__}
        for backend, xp in BACKENDS.items()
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

_DATETIME = np.array(["NaT", "2025-01-01"], dtype="datetime64[ns]")
_TIMEDELTA = np.array(["NaT", 1], dtype="timedelta64[ns]")
NUMPY_TEMPORAL_ARRAYS: Final = {
    "numpy-datetime": _DATETIME,
    "numpy-timedelta": _TIMEDELTA,
}
TEMPORAL_ARRAYS: Final = {
    **NUMPY_TEMPORAL_ARRAYS,
    "pandas-datetime": pd.Series(_DATETIME),
    "pandas-timedelta": pd.Series(_TIMEDELTA),
}
ARRAY_FACTORIES: Final = {
    "numpy": np.array,
    "pandas": pd.Series,
    "torch": torch.tensor,
    "polars": pl.Series,
    "pyarrow": pa.array,
}


class CastingOption(Flag):
    # switches
    UNSIGNED_OVERFLOW = auto()  # flags u16(1000) -> u8(232)
    UNSIGNED_UNDERFLOW = auto()  # flags i8(-1) -> u8(255)
    INTEGER_OVERFLOW = auto()  # flags i32(1000) -> i8(-24)
    INTEGER_UNDERFLOW = auto()  # flags i32(-1000) -> i8(24)
    FLOAT_TRUNCATION = auto()  # flags f32(1.4) -> i32(1)
    FLOAT_OVERFLOW = auto()  # flags f64(1e40) -> INF
    FLOAT_UNDERFLOW = auto()  # flags f64(1e-50) -> f32(0)
    FLOAT_ROUNDING = auto()  # flags f64(1.1) -> f32(1.1)
    COMPLEX_TRUNCATION = auto()  # flags c64(1.0j) -> f32(0.0)
    BOOL_NON_BINARY = auto()  # flags i8(2) -> b1(True)

    SAME_KIND = auto()  # flags x.dtype.kind != y.dtype.kind
    SAME_VALUE = auto()  # flags any(x != y) (up to null/NaN)

    NEVER = 0  # flags nothing

    def resolve(self) -> CastingOption:
        r"""Include the specific rejection rules implied by the generic checks.

        `SAME_KIND` includes losses that always cross dtype kinds. For
        losses that can also occur within one kind, the source and target
        dtypes determine whether that rule applies.
        """
        resolved = self
        if self.SAME_KIND in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
            )
        if self.SAME_VALUE in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
                | self.UNSIGNED_OVERFLOW
                | self.INTEGER_OVERFLOW
                | self.INTEGER_UNDERFLOW
                | self.FLOAT_OVERFLOW
                | self.FLOAT_UNDERFLOW
                | self.FLOAT_ROUNDING
            )
        return resolved


C = CastingOption

ASTYPE_OPTIONS = (
    C.UNSIGNED_OVERFLOW
    | C.UNSIGNED_UNDERFLOW
    | C.INTEGER_OVERFLOW
    | C.INTEGER_UNDERFLOW
    | C.FLOAT_TRUNCATION
    # | C.FLOAT_OVERFLOW
    # | C.FLOAT_UNDERFLOW
    # | C.FLOAT_ROUNDING
    | C.COMPLEX_TRUNCATION
    # | C.BOOL_NON_BINARY
).resolve()

ASARRAY_OPTIONS = ASTYPE_OPTIONS.resolve()


SAFE_CAST = ASTYPE_OPTIONS | C.FLOAT_OVERFLOW | C.FLOAT_UNDERFLOW
SAFE_CAST_SAME_VALUE = (ASTYPE_OPTIONS | C.SAME_VALUE).resolve()


class Case(NamedTuple):
    r"""Typed cast input and the single rule it exercises.

    `NEVER` marks a cast that violates none of the rules.
    """

    value: PyScalar | list[PyScalar]
    source_dtype: str
    target_type: str
    expected: CastingOption

    def materialize(self) -> list:
        values = self.value if isinstance(self.value, list) else [self.value]
        if self.source_dtype == "complex64":
            # Arrow has no native complex64 dtype.
            return np.array(values, dtype=np.complex64).tolist()
        return pa.array(
            values,
            type=pa.type_for_alias(self.source_dtype),
            from_pandas=False,
        ).tolist()


CAST_CASES: Final[Mapping[str, Case]] = frozendict({
    "i32-to-u32-negative": Case(-1, "int32", "uint32", C.UNSIGNED_UNDERFLOW),
    "u16-to-u8-overflow": Case(1000, "uint16", "uint8", C.UNSIGNED_OVERFLOW),
    "i32-to-i8-overflow": Case(128, "int32", "int8", C.INTEGER_OVERFLOW),
    "i32-to-i8-underflow": Case(-129, "int32", "int8", C.INTEGER_UNDERFLOW),
    "u32-to-i32-overflow": Case(2**31, "uint32", "int32", C.INTEGER_OVERFLOW),
    "f64-to-f32-overflow": Case(1e40, "float64", "float32", C.FLOAT_OVERFLOW),
    "f64-to-f32-underflow": Case(1e-50, "float64", "float32", C.FLOAT_UNDERFLOW),
    "i64-to-f64-rounding": Case(2**53 + 1, "int64", "float64", C.FLOAT_ROUNDING),
    "f64-to-f32-rounding": Case(1.1, "float64", "float32", C.FLOAT_ROUNDING),
    "f32-to-i32-truncation": Case(1.5, "float32", "int32", C.FLOAT_TRUNCATION),
    "c64-to-f32-truncation": Case(1 + 2j, "complex64", "float32", C.COMPLEX_TRUNCATION),
    "i8-to-bool-nonbinary": Case(2, "int8", "bool", C.BOOL_NON_BINARY),
    "u8-to-bool-nonbinary": Case(2, "uint8", "bool", C.BOOL_NON_BINARY),
    "f32-to-bool-nonbinary": Case(-0.5, "float32", "bool", C.BOOL_NON_BINARY),
    "c64-to-bool-nonbinary": Case(2j, "complex64", "bool", C.BOOL_NON_BINARY),
    "i64-to-f64-exact": Case(2**53, "int64", "float64", C.SAME_KIND),
    "bool-to-i8": Case(True, "bool", "int8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-u8": Case(True, "bool", "uint8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-f32": Case(True, "bool", "float32", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-c64": Case(True, "bool", "complex64", C.SAME_KIND),  # ruff: ignore[FBT003]
    "i8-to-i16-widening": Case(7, "int8", "int16", C.NEVER),
    "f32-to-f64-nan": Case(nan, "float32", "float64", C.NEVER),
    "f64-to-f32-nan": Case(nan, "float64", "float32", C.NEVER),
})  # fmt: skip
