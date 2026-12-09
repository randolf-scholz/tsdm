__all__ = [
    "ARRAY_FACTORIES",
    "ARRAY_SAMPLES",
    "FLOAT_SAMPLES",
    "NULLABLE_FLOAT_SAMPLES",
    "NUMPY_TEMPORAL_ARRAYS",
    "RAW_DATA_SAMPLES",
    "TABULAR_ROUND_TRIP_SAMPLES",
    "TEMPORAL_ARRAYS",
    "TO_LIST_FACTORIES",
    # functions
    "make_array",
    "compare_py_list",
    "py_is_finite",
    "py_is_inf",
    "py_is_nan",
    "py_is_null",
    "get_sample",
    "to_list",
]

from cmath import isfinite, isinf, isnan
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time, timedelta
from functools import partial
from math import inf, nan
from typing import Final, Literal

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch as pt

from tsdm.backend2.protocols import PyScalar

from .backends import Array, Backend
from .dtypes import DTYPE_ALIASES, NATIVE_DTYPES, DtypeName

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
    assert values is not None
    dtype = NATIVE_DTYPES[backend][name]
    nullable = backend in {Backend.pyarrow, Backend.pandas_arrow, Backend.polars} or (
        isinstance(dtype, pd.api.extensions.ExtensionDtype) and dtype.kind not in "mM"
    )
    return values if nullable else values[1:]


def make_array(
    backend: Backend, values: list[PyScalar], /, *, dtype: DtypeName
) -> Array:
    r"""Construct a typed native array with distinct nulls and NaNs."""
    native_dtype = NATIVE_DTYPES[backend][dtype]
    assert native_dtype is not None
    match backend:
        case Backend.numpy:
            return np.array(values, dtype=native_dtype)
        case Backend.torch:
            return pt.tensor(values, dtype=native_dtype)
        case Backend.pandas_numpy:
            with pd.option_context("future.distinguish_nan_and_na", True):  # noqa: FBT003
                return pd.Series(values, dtype=native_dtype)
        case Backend.pandas_arrow:
            data = pa.array(values, type=native_dtype, from_pandas=False)
            return pd.Series(data, dtype=pd.ArrowDtype(native_dtype))
        case Backend.polars:
            return pl.Series(values, dtype=native_dtype)
        case Backend.pyarrow:
            return pa.array(values, type=native_dtype, from_pandas=False)
        case _:
            raise KeyError(backend)


def _eq(x: PyScalar, y: PyScalar, /) -> bool:
    r"""Compare scalars of the same type, matching NaNs component by component."""
    # assert type(x) is type(y)
    return (
        x == y
        or (isinstance(x, float) and isnan(x) and isnan(y))
        or (isinstance(x, complex) and _eq(x.real, y.real) and _eq(x.imag, y.imag))
    )


def compare_py_list(x: list, y: list, /) -> bool:
    r"""Check that corresponding Python elements have the same type and value."""
    return (
        len(x) == len(y)
        and all(type(value) is type(other) for value, other in zip(x, y, strict=True))
        and all(_eq(value, other) for value, other in zip(x, y, strict=True))
    )


def py_is_nan(arg: list[PyScalar], /) -> list[None | bool]:
    r"""Detect NaNs and NaTs while preserving stored nulls."""
    return [
        None
        if value is None or value is pd.NA
        else value is pd.NaT or (isinstance(value, (float, complex)) and isnan(value))
        for value in arg
    ]


def py_is_null(arg: list[PyScalar], /) -> list[bool]:
    r"""Detect Python None and pandas NA."""
    return [value is None or value is pd.NA for value in arg]


def py_is_finite(arg: list[PyScalar], /) -> list[bool | None]:
    r"""Check finiteness while preserving stored nulls."""
    return [
        None
        if value is None or value is pd.NA
        else value is not pd.NaT
        and (not isinstance(value, (float, complex)) or isfinite(value))
        for value in arg
    ]


def py_is_inf(arg: list[PyScalar], /) -> list[bool | None]:
    r"""Detect infinite real or imaginary components and preserve stored nulls."""
    return [
        None
        if value is None or value is pd.NA
        else isinstance(value, (float, complex)) and isinf(value)
        for value in arg
    ]


ARRAY_FACTORIES: Final[Mapping[Backend, partial[Array]]] = {
    backend: partial(make_array, backend) for backend in Backend
}
TO_LIST_FACTORIES: Final[Mapping[Backend, Callable[[Array], list[PyScalar]]]] = {
    Backend.numpy: np.ndarray.tolist,
    Backend.torch: pt.Tensor.tolist,
    Backend.pandas_numpy: pd.Series.to_list,
    Backend.pandas_arrow: pd.Series.to_list,
    Backend.polars: pl.Series.to_list,
    Backend.pyarrow: pa.Array.to_pylist,
}

_PYTHON_SCALAR_TYPES = frozenset({
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    date,
    datetime,
    time,
    timedelta,
})


def to_list(backend: Backend, array: Array, /) -> list[PyScalar]:
    r"""Convert a rank-one array to validated Python scalars.

    Normalize pandas NA to None and NaT to NaN to preserve the distinction
    between stored nulls and NaN-like values.

    Raises:
        TypeError: If the native result is not a list of supported Python scalars.
    """
    values = TO_LIST_FACTORIES[backend](array)
    if not isinstance(values, list):
        raise TypeError(f"{backend} returned {type(values).__name__}, expected a list.")

    result: list[PyScalar] = []
    for index, native_value in enumerate(values):
        if native_value is pd.NA:
            value = None
        elif native_value is pd.NaT:
            value = nan
        else:
            value = native_value
        if type(value) not in _PYTHON_SCALAR_TYPES:
            raise TypeError(
                f"{backend} returned {type(value).__name__} at index {index}, "
                "expected a Python scalar."
            )
        result.append(value)
    return result


ARRAY_SAMPLES: Final[Mapping[Backend, Mapping[DtypeName, Array]]] = frozendict({
    backend: frozendict({
        name: (
            ARRAY_FACTORIES[backend](get_sample(backend, name), dtype=name)
            if dtype is not None
            else None
        )
        for name, dtype in dtypes.items()
    })
    for backend, dtypes in NATIVE_DTYPES.items()
})


FLOAT_SAMPLES: Final[Mapping[Backend, Array]] = {
    backend: samples["f64"] for backend, samples in ARRAY_SAMPLES.items()
}
NULLABLE_FLOAT_SAMPLES: Final[Mapping[Backend, Array]] = {
    backend: array
    for backend, array in FLOAT_SAMPLES.items()
    if get_sample(backend, "f64")[0] is None
}


_DATETIME = np.array(["NaT", "2025-01-01"], dtype="datetime64[ns]")
_TIMEDELTA = np.array(["NaT", 1], dtype="timedelta64[ns]")
_NANOSECOND_VALUES = {
    "duration_ns": (pd.Timedelta(-1, unit="ns"), pd.Timedelta(1, unit="ns")),
    "timestamp_ns": (pd.Timestamp(-1, unit="ns"), pd.Timestamp(1, unit="ns")),
    "timestamp_ns_utc": (
        pd.Timestamp(-1, unit="ns", tz=UTC),
        pd.Timestamp(1, unit="ns", tz=UTC),
    ),
}
NUMPY_TEMPORAL_ARRAYS: Final[Mapping[str, Array]] = {
    "timestamp_ns": _DATETIME,
    "duration_ns": _TIMEDELTA,
}
TEMPORAL_ARRAYS: Final[Mapping[str, Array]] = {
    **{
        f"{Backend.numpy}-{name}": array
        for name, array in NUMPY_TEMPORAL_ARRAYS.items()
    },
    **{
        f"{Backend.pandas_numpy}-{name}": pd.Series(array)
        for name, array in NUMPY_TEMPORAL_ARRAYS.items()
    },
}


TABULAR_ROUND_TRIP_SAMPLES: Final[Mapping[str, tuple[Backend, DtypeName, Array]]] = {
    f"{backend}-{name}": (
        backend,
        name,
        make_array(backend, [None, *_NANOSECOND_VALUES[name]], dtype=name)
        if backend != Backend.polars and name in _NANOSECOND_VALUES
        else array,
    )
    for backend in NULLABLE_FLOAT_SAMPLES
    for name, array in ARRAY_SAMPLES[backend].items()
    if array is not None
}
