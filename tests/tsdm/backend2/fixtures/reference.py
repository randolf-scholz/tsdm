r"""Reference implementation on python scalar lists."""

__all__ = [
    # reference implementations
    "py_array_equal",
    "py_astype",
    "py_is_nan",
    "py_is_null",
    "py_is_finite",
    "py_is_inf",
    # helpers
    "to_list",
    "make_array",
]

import datetime as dt
from collections.abc import Sequence

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch as pt

from tsdm.backend2.python import (
    Scalar as PyScalar,
    array_equal as py_array_equal,
    astype as py_astype,
    is_finite as py_is_finite,
    is_inf as py_is_inf,
    is_nan as py_is_nan,
    is_null as py_is_null,
)

from .backends import Array, Backend
from .dtypes import DtypeName, get_dtype

_PYTHON_SCALAR_TYPES = frozenset({
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    dt.date,
    dt.datetime,
    dt.time,
    dt.timedelta,
})


def to_list(backend: Backend, array: Array, /) -> list[PyScalar]:
    r"""Convert a rank-one array to validated Python scalars.

    Normalize pandas NA to None and NaT to NaN to preserve the distinction
    between stored nulls and NaN-like values.

    Raises:
        TypeError: If the native result is not a list of supported Python scalars.
    """
    match backend:
        case Backend.pyarrow:
            values = pa.Array.to_pylist(array)
        case Backend.torch:
            values = pt.Tensor.tolist(array)
        case (
            Backend.pandas_pyarrow
            | Backend.pandas_numpy_nullable
            | Backend.pandas_numpy
        ):
            values = pd.Series.to_list(array)
        case Backend.numpy:
            values = np.ndarray.tolist(array)
        case Backend.polars:
            values = pl.Series.to_list(array)
        case _:
            raise ValueError(f"Unsupported backend: {backend}")

    if not isinstance(values, list):
        raise TypeError(f"{backend} returned {type(values).__name__}, expected a list.")

    result: list[PyScalar] = []
    for index, native_value in enumerate(values):
        value = None if native_value is pd.NA else native_value

        if value is pd.NaT:
            raise AssertionError("Unexpected NaT value")

        if (
            type(value) not in _PYTHON_SCALAR_TYPES
            # pandas and pyarrow may return these when values are not expressible
            # as native timedelta / datetime values. (for exampe, nanosecond resolution)
            and not isinstance(value, (pd.Timestamp, pd.Timedelta))
        ):
            raise TypeError(
                f"{backend} returned {type(value).__name__} at index {index}, "
                "expected a Python scalar."
            )
        result.append(value)
    return result


def make_array(
    values: Sequence[PyScalar], /, backend: Backend, *, dtype: DtypeName
) -> Array:
    r"""Construct a typed native array with distinct nulls and NaNs."""
    native_dtype = get_dtype(backend, dtype)
    assert native_dtype is not None
    match backend:
        case Backend.numpy:
            return np.array(values, dtype=native_dtype)
        case Backend.torch:
            return pt.tensor(values, dtype=native_dtype)
        case Backend.pandas_numpy:
            return pd.Series(values, dtype=native_dtype)
        case Backend.pandas_numpy_nullable:
            with pd.option_context("future.distinguish_nan_and_na", True):  # noqa: FBT003
                return pd.Series(values, dtype=native_dtype)
        case Backend.pandas_pyarrow:
            data = pa.array(values, type=native_dtype.pyarrow_dtype, from_pandas=False)
            return pd.Series(data, dtype=native_dtype)
        case Backend.pandas_numpy:
            return pd.Series(values, dtype=native_dtype)
        case Backend.polars:
            return pl.Series(values, dtype=native_dtype)
        case Backend.pyarrow:
            return pa.array(values, type=native_dtype, from_pandas=False)
        case _:
            raise KeyError(backend)
