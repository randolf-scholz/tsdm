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
from cmath import isfinite, isinf, isnan
from collections.abc import Sequence

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch as pt

from tsdm.backend2.abstract import PyScalar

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


def _eq(x: PyScalar, y: PyScalar, /) -> bool:
    r"""Compare scalars of the same type, matching NaNs component by component."""
    # assert type(x) is type(y)
    return (
        x == y
        or (isinstance(x, float) and isnan(x) and isnan(y))
        or (isinstance(x, complex) and _eq(x.real, y.real) and _eq(x.imag, y.imag))
    )


def py_array_equal(x: list, y: list, /) -> bool:
    r"""Check that corresponding Python elements have the same type and value."""
    return (
        len(x) == len(y)
        and all(
            isinstance(value, type(other)) or isinstance(other, type(value))
            for value, other in zip(x, y, strict=True)
        )
        and all(_eq(value, other) for value, other in zip(x, y, strict=True))
    )


def py_astype(values: Sequence[PyScalar], /, *, dtype: DtypeName) -> list[PyScalar]:
    r"""Convert values with the Python scalar constructor for a numeric dtype.

    The array constructor applies the target dtype's width and precision.
    """
    match dtype:
        case "bool":
            convert = bool
        case "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64":
            convert = int
        case "f16" | "f32" | "f64":
            convert = float
        case "c32" | "c64" | "c128":
            convert = complex
        case _:
            raise ValueError(f"Unsupported numeric dtype: {dtype}")
    return [convert(value) for value in values]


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
        case Backend.pandas_arrow | Backend.pandas_numpy:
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
            with pd.option_context("future.distinguish_nan_and_na", True):  # noqa: FBT003
                return pd.Series(values, dtype=native_dtype)
        case Backend.pandas_arrow:
            data = pa.array(values, type=native_dtype.pyarrow_dtype, from_pandas=False)
            return pd.Series(data, dtype=native_dtype)
        case Backend.polars:
            return pl.Series(values, dtype=native_dtype)
        case Backend.pyarrow:
            return pa.array(values, type=native_dtype, from_pandas=False)
        case _:
            raise KeyError(backend)
